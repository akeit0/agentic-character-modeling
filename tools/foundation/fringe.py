"""Build a continuous, open fan from calibrated front and side guide strokes."""

from dataclasses import dataclass

import numpy as np

from tools.portrait.open_comb import OpenComb

# Width of the fibre chart in reflection bands. One comb samples a continuous
# interval. A newly emerging fine hair uses only its parent's margin.
FIBRE_BANDS = 9


def fibre_tone(t, u):
    """Light and dark fibres are indexed by root, never by branch number."""
    a = FIBRE_BANDS * u
    phase = 2 * np.pi * a
    # Vary spacing across the part. Keep the centre of each accent fixed on
    # a material fibre as the neighbouring fibres end.
    warp = phase + 0.27 * np.sin(phase * 1.73) + 0.46 * np.sin(phase * 0.63)
    broad = 0.037 * np.cos(warp * 1.8 - 0.54) - 0.029 * np.cos(2.91 * warp)
    stroke = (
        0.021 * np.sin(5.26 * phase + 0.43)
        - 0.071 * (0.5 + 0.5 * np.cos(4.35 * phase + warp)) ** 5
    )
    glint = 0.032 * (0.5 + 0.5 * np.cos(7.65 * phase - warp)) ** 7
    taper = np.maximum(0, np.sin(np.pi * t)) ** 0.55
    return (0.99 + taper * (0.54 * broad + 0.7 * (stroke + glint)))[..., None]


def fibre_map():
    t, u = np.ogrid[0:1:256j, 0:1:2048j]
    return np.clip(fibre_tone(t, u) * [250, 242, 235], 0, 255)


@dataclass(frozen=True)
class PairedViews:
    x: float
    top: float
    side: float
    scale: float
    side_scale: float
    sign: int = 1

    @classmethod
    def registered(cls, front, side):
        # A profile sample supplies depth only. Independent page scales
        # and crop offsets must not stretch the material cross-section.
        if any(v.get("role") != "fit" for v in (front, side)):
            raise ValueError("A check image cannot supply hair geometry")
        if (
            front["yaw"] != 0
            or abs(side["yaw"]) != 90
            or any(v.get("pitch", 0) or v.get("roll", 0) for v in (front, side))
        ):
            raise ValueError("Use level frontal and profile views")
        return cls(
            *front["origin"],
            side["origin"][0],
            front["scale"],
            side["scale"],
            1 if side["yaw"] > 0 else -1,
        )

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.x, self.top, self.side, self.scale, self.side_scale]
            ).all()
            or min(self.scale, self.side_scale) <= 0
            or self.sign not in (-1, 1)
        ):
            raise ValueError("Invalid hair camera")

    def spatial(self, samples):
        x, y, a = np.asarray(samples, float).T
        return np.stack(
            [
                (x - self.x) / self.scale,
                (y - self.top) / self.scale,
                self.sign * (self.side - a) / self.side_scale,
            ],
            axis=-1,
        )


def ordered_branches(plan):
    """Exactly one parent per interval. Edges can split, never replace a parent."""
    items = plan["branches"]
    lanes = len(plan["borders"]) - 1
    if lanes < 1 or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected distinct hair branch IDs and at least one lane")
    main = [item for item in items if "margin" not in item]
    if any(
        type(item["lane"]) is not int or not 0 <= item["lane"] < lanes for item in items
    ) or sorted(item["lane"] for item in main) != list(range(lanes)):
        raise ValueError("Each root interval needs one primary branch")
    return sorted(main, key=lambda item: item["lane"]) + [
        item for item in items if "margin" in item
    ]


def field(plan, camera):
    rows = np.asarray(plan["stations"], float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 6
        or len(rows) < 3
        or not np.isfinite(rows).all()
    ):
        raise ValueError(
            "Expected at least three finite pairs of front and side strokes"
        )
    y, x, a, r, b, rise = rows.T
    if np.any(x >= r):
        raise ValueError("Crossing edges on a frontal hair strip")
    return OpenComb(
        camera.spatial(np.c_[x, y, a]),
        camera.spatial(np.c_[r, y, b]),
        rise / camera.scale,
        plan["borders"],
        plan["lap"],
        plan.get("crest", 0) / camera.scale,
    )


# Diagonal rays hit both the crown and the upper forehead in head coordinates.
ROOT_AXIS = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)


def root_gap(scalp, roots):
    gap = roots @ ROOT_AXIS - scalp.depth(roots, ROOT_AXIS)
    if not np.isfinite(gap).all():
        raise ValueError("Fringe starts outside the scalp")
    return gap


def fit_outer_arc(branches, outline, envelope):
    """Fit the *outside* of the material to the drawn envelope before meshing.

    A profile that is already too wide cannot be fixed by positive lift alone.
    Solve the least inward travel plus bending for all courses together. Vary
    the travel smoothly with depth to keep overlapping layers in their order.
    """
    from scipy.optimize import nnls

    from tools.portrait.family import ease
    from tools.portrait.open_comb import rebuild

    theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    points = np.vstack(
        [np.vstack([s(s.t, theta).reshape(-1, 3), s.tip]) for s in branches]
    )
    y, z = points[:, 1:].T
    height = np.linspace(y.min(), y.max(), 97)
    cell = np.interp(y, height, np.arange(len(height)))
    excess = z - outline(y)
    if excess.max() <= 0:
        return branches
    # The two ends of an interpolation cell must each support its worst point.
    minimum = np.zeros_like(height)
    for j in (np.floor(cell), np.ceil(cell)):
        np.maximum.at(minimum, j.astype(int), excess)
    eye = np.eye(len(height))
    mat = np.vstack([eye, np.diff(eye, 2, axis=0) * (0.055 * (len(height) - 1)) ** 2])
    travel = minimum + nnls(mat, -mat @ minimum)[0]

    def carry(p):
        v = p.copy()
        h = p[..., 1]
        delta = np.interp(h, height, travel)
        roof = np.asarray(outline(h.reshape(-1))).reshape(h.shape)
        # max derivative of ease is 1.875. A transition wider than
        # 1.875 * delta preserves strict depth ordering at every height.
        width = np.maximum(0.1 * np.ptp(height), 3.2 * delta)
        v[..., 2] -= delta * ease(roof - width, roof - 0.30 * width, p[..., 2])
        return v

    return list(rebuild(branches, carry, envelope))


def implant(branches, scalp, envelope):
    """Attach the entire parent arc before the first split, with a C2 transition."""
    from tools.portrait.open_comb import rebuild

    arc = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    roots = np.vstack([b(b.t[:1], arc)[0] for b in branches])
    width = np.ptp(roots[:, 0])
    depth = max(0.0, float(root_gap(scalp, roots).max() + 0.045 * width))
    if not depth:
        return branches
    # A rising crest can cross the same horizontal plane several times.
    # Its travel along the scalp tangent is independent of the normal
    # offset. Run the transition over two depths (peak slope < 1).
    tangent = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    top = (roots @ tangent).max()
    split = min((b.rails[b.release] @ tangent).min() for b in branches)
    end = min(split, top + 2 * depth)
    if end <= top:
        raise ValueError("Need a common root interval before the first split")

    def carry(p):
        t = np.clip((p @ tangent - top) / (end - top), 0.0, 1.0)
        falloff = 1 - t**3 * (10 + t * (-15 + 6 * t))
        return p - depth * falloff[..., None] * ROOT_AXIS

    return list(rebuild(branches, carry, envelope))


def sheets(plan, camera, envelope, *, face=None, crown=None, outline=None, scalp=None):
    """Rebuild in material order. A draw list does not encode neighbours."""
    items = ordered_branches(plan)
    if face is not None and "anchor" in plan and crown is None:
        raise ValueError("The authored parting requires a crown surface")
    fan = field(plan, camera)
    if crown is not None and "anchor" in plan:
        anchor = plan["anchor"]
        fan.anchor(crown, anchor["run"], anchor["embed"] / camera.scale)
    if face is not None:
        fan.seat(face, plan["out"], plan["clearance"] / camera.scale)
    branches = []
    for item in items:
        height = (item["leave"] - camera.top) / camera.scale
        sheet = fan.branch(
            item["lane"],
            height,
            camera.spatial(item["exit"]),
            camera.spatial(item["tip"]),
            item["lean"],
            item["lift"] / camera.scale,
            envelope,
            margin=item.get("margin"),
        )
        branches.append(sheet)
    if face is not None and "drape" in plan:
        from tools.portrait.open_comb import drape

        options = plan["drape"]
        gap = options["gap"] / camera.scale
        branches = list(
            drape(
                branches, face, gap, envelope, options["softness"], wrap=options["wrap"]
            )
        )
        bases = [
            branch
            for branch, item in zip(branches, items, strict=True)
            if "margin" not in item
        ]
        # Work outwards by generation, not by storage order. A fine
        # offshoot can spring clear of both lower layers.
        for fine, spacing in [(False, "lapGap"), (True, "wispGap")]:
            attached = []
            for i, item in enumerate(items):
                if (
                    "margin" in item
                    and item.get("fine", item.get("part") == "Wisp") == fine
                ):
                    (branches[i],) = drape(
                        [branches[i]],
                        face,
                        options[spacing] / camera.scale,
                        envelope,
                        options["softness"],
                        support=bases,
                        slope=0.0 if fine else 0.32,
                    )
                    attached.append(branches[i])
            bases.extend(attached)
        if outline is not None and "spread" in options:
            from tools.portrait.open_comb import loft_to_outline

            lo = min(b.rails[..., 1].min() for b in branches)
            hi = max(b.rails[..., 1].max() for b in branches)
            height = np.linspace(lo, hi, 89)
            branches = list(
                loft_to_outline(
                    branches,
                    height,
                    outline(height),
                    envelope,
                    gain=options["spread"],
                    primary=len(plan["borders"]) - 1,
                    yaw=options.get("yaw", 40),
                )
            )
    if scalp is not None:
        if outline is not None:
            branches = fit_outer_arc(branches, outline, envelope)
        branches = implant(branches, scalp, envelope)
    # Preserve caller IDs and material batching, even for a shuffled file.
    by_id = {item["id"]: sheet for item, sheet in zip(items, branches, strict=True)}
    for item in plan["branches"]:
        yield item, by_id[item["id"]]


def loft(guide, section, item, color, rank, *, bands=FIBRE_BANDS):
    """Sample the same material rails at either density and close each pointed end."""
    from core.groom import strand
    from core.mesh import Mesh, course, split, unit

    from tools.portrait.hair_stream import point_rails
    from tools.portrait.rail_section import RailSection

    if "sheet" in item:
        sweep = item["sheet"]
        tip = sweep.tip
    else:
        rails, tip = point_rails(guide.t, guide.rails, item.get("point", 0.46))
        sweep = RailSection(
            guide.t,
            rails,
            camber=section.bow,
            radius=section.radius,
            ratio=section.ratio,
        )
    rows, across = item["cost"]
    t = sweep.sampling(2 * rows, 10.0, 0.24)
    center, width, x, b = sweep.frame(t)
    # Fewer transverse intervals at tapering ends. Evaluate every
    # density on the same material spline, including the two side edges.
    counts = (
        (2 * np.ceil(2.0 + width[:, 0] / 6.0))
        .astype(int)
        .clip(6, max(12, 2 * across + 4))
    )
    rings, colors, coords = [], [], []
    for i, n in enumerate(counts):
        a = np.arange(n) * 2 * np.pi / n - np.pi / 2
        ring = sweep(t[i : i + 1], a)
        tint = strand.paint(
            item, t[i : i + 1, None], np.sin(a)[None], ring, np.asarray(color), rank
        )
        rings.append(ring[0])
        colors.append(tint[0])
        coords.append(np.c_[0.5 + 0.5 * np.sin(a), np.full(n, t[i])])
    axis = unit(np.cross(b, x))

    def end(i, j):
        length = min(width[i, 0] * 0.29, np.linalg.norm(center[j] - center[i]) * 0.63)
        return center[i] + np.sign(i - j) * length * axis[i]

    xyz = np.vstack((end(0, 1), *rings, tip))
    uv = np.vstack(([0.5, 0], *coords, [0.5, 1]))
    rgb = np.vstack((colors[0].mean(0), *colors, colors[-1].mean(0)))
    # Put the edge on the actual turned surface. UV now identifies a fibre
    # in the parent comb and no longer runs 0..1 across each daughter.
    rgb *= (1 - 0.084 * (2 * uv[:, 0] - 1) ** 6)[:, None]
    if "sheet" in item:
        chart = item["sheet"]
        uv[:, 0] = chart.material(uv[:, 0], uv[:, 1], item["span"])
    else:
        left, right = item.get("span", (0, 1 / bands))
        uv[:, 0] = left + (right - left) * uv[:, 0]
    q, tri = course([0, *counts, 0], cut=False)
    faces = np.vstack([split(xyz, q, ()), tri])
    depth = np.array([np.ptp(r @ v) for r, v in zip(rings, b, strict=True)])
    metrics = {"rows": len(t), "depthToWidth": float(np.max(depth / width[:, 0]))}
    return Mesh(xyz, faces, rgb, uv=uv, pairs=len(q)), metrics


def build_fan(
    plan,
    views,
    color,
    *,
    face,
    crown=None,
    outline=None,
    envelope=0.205,
    bands=FIBRE_BANDS,
    cost=(29, 10),
):
    """Return closed meshes keyed by guide ID for an independently registered sheet."""
    camera = PairedViews.registered(views["front"], views["side"])
    result = {}
    for item, section in sheets(
        plan,
        camera,
        envelope,
        face=face,
        crown=crown,
        outline=outline,
        scalp=face if crown is None else None,
    ):
        span = np.asarray(section.interval) * min(1, (len(plan["borders"]) - 1) / bands)
        mesh, report = loft(
            section,
            None,
            {"sheet": section, "cost": cost, "span": span},
            color,
            0,
            bands=bands,
        )
        report.update(
            interval=list(section.interval),
            release=float(section.t[section.release]),
            tip=section.tip.tolist(),
            requestedTip=camera.spatial(item["tip"]).tolist(),
        )
        result[item["id"]] = (mesh, report)
    # Island colors must survive JSON reordering as well as mesh changes.
    order = sorted(
        plan["branches"], key=lambda item: ("margin" in item, item["lane"], item["id"])
    )
    for i, item in enumerate(order):
        result[item["id"]][1]["island"] = i
    return {item["id"]: result[item["id"]] for item in order}


def register(plan, book, files, *, complete=False):
    """Authorize each stroke against the two calibrated crops in its own sheet."""
    if plan["sheet"] != book["sheet"] or files.get(book["sheet"]) != plan["sha256"]:
        raise ValueError("The fringe belongs to another drawing")
    front, side = (book["views"][k] for k in ("front", "side"))
    camera = PairedViews.registered(front, side)
    if not complete and ("anchor" in plan or plan.get("mirror")):
        raise ValueError("A crown anchor or mirrored banks require the complete groom")
    field(plan, camera)
    items = ordered_branches(plan)

    def inside(view, points):
        x, y, r, b = view["crop"]
        u, v = np.asarray(points).T
        if not np.all((x <= u) & (u < r) & (y <= v) & (v < b)):
            raise ValueError("Hair stroke outside its fit crop")

    points = [
        [x, y, z] for y, l, a, r, b, _ in plan["stations"] for x, z in ((l, a), (r, b))
    ]
    for item in items:
        points.extend(np.atleast_2d(item["exit"]))
        points.append(item["tip"])
    x, y, z = np.asarray(points, float).T
    inside(front, np.c_[x, y])
    inside(
        side,
        np.c_[
            z, side["origin"][1] + (y - camera.top) * camera.side_scale / camera.scale
        ],
    )
    if "spread" in plan.get("drape", {}):
        vy, vx = np.asarray(plan["outline"], float).T
        inside(side, np.c_[vx, vy])
        if len(vy) < 3 or min(np.diff(vy)) <= 0:
            raise ValueError("Trace the fringe outline from top to bottom")


def root_emergence(scalp, vertices, stations):
    """Measure the outer edge of each ring until the first split."""
    distance = root_gap(scalp, vertices)
    t, index = np.unique(stations, return_inverse=True)
    outside = np.full(len(t), -np.inf)
    np.maximum.at(outside, index, distance)
    visible = outside > 0
    if visible[0] or not visible.any() or (visible[:-1] & ~visible[1:]).any():
        raise ValueError("A root must emerge from the scalp exactly once")
    return {"maxRootGap": float(outside[0]), "emergesAt": float(t[visible][0])}


def outer_error(p, f, levels, outline):
    """Exact largest overshoot of a piecewise-linear profile by a triangle mesh."""
    y, z = p[:, 1:].T
    largest = float((z - outline(y)).max())
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    for h in levels:
        mask = (y[a] < h) & (h < y[b])
        if not mask.any():
            continue
        i, j = a[mask], b[mask]
        depth = z[i] + (z[j] - z[i]) * (h - y[i]) / (y[j] - y[i])
        largest = max(largest, float(depth.max() - outline(np.array([h]))[0]))
    return max(0.0, largest)


def preview(model, rig, views, plan, path):
    """Separate partial fitting. Never add a guessed cap to conceal the roots."""
    from core.face.topology import structure
    from core.glb import export
    from core.groom.fibre_contact import Support

    from tools.foundation.face_checks import decode

    def outline(y):
        side = views["side"]
        camera = PairedViews.registered(views["front"], side)
        h, x = np.asarray(plan["outline"], float).T
        target = y * camera.side_scale + side["origin"][1]
        if target.min() < h[0] or target.max() > h[-1]:
            raise ValueError("Incomplete profile of the fringe")
        return camera.sign * (camera.side - np.interp(target, h, x)) / camera.side_scale

    skin = model.meshes["Skin"]
    scalp = Support([(skin.p, skin.f)])
    fan = build_fan(
        plan,
        views,
        model.palette["hair"],
        face=scalp,
        outline=outline if "outline" in plan else None,
        cost=(29, 10) if model.high else (16, 6),
    )
    parts = [pair[0] for pair in fan.values()]
    model.images["Fibre"] = fibre_map()
    mesh = model.add("Fringe", parts, material="Locks", map="Fibre")
    joint = next(i for i, (key, *_) in enumerate(rig["joints"]) if key == "Head")
    mesh.attrs.update(
        weights=np.tile([1.0, 0.0, 0.0, 0.0], (len(mesh.p), 1)),
        joints=np.tile([joint, 0, 0, 0], (len(mesh.p), 1)),
    )
    rig["profile"].update(fringeIds=list(fan), fibreBands=FIBRE_BANDS)
    export(path, model, rig)
    written, profile = decode(path)
    obj = written["Fringe"]
    stats = structure(obj)
    if stats["components"] != len(fan) or any(
        stats[k]
        for k in (
            "invalidEdges",
            "openEdges",
            "zeroArea",
            "unused",
            "pinches",
            "foldedQuads",
        )
    ):
        raise ValueError(f"Invalid fringe mesh {stats}")
    measurements = {}
    camera = PairedViews.registered(views["front"], views["side"])
    start = 0
    for name, (piece, report) in fan.items():
        end = start + len(piece.p)
        distance = float(np.linalg.norm(obj.p[end - 1] - piece.p[-1]))
        if distance > 1e-3:
            raise ValueError(f"Exported tip moved: {name}")
        t = obj.uv[start:end, 1]
        parent = t <= report["release"]
        emergence = root_emergence(scalp, obj.p[start:end][parent], t[parent])
        pick = np.array(report["requestedTip"])
        tip = obj.p[end - 1]
        visible = np.array([0.0, 0.0, 1.0])
        bed = scalp.depth(np.array([pick, tip]), visible)
        clearance = (np.array([pick[2], tip[2]]) - bed) * camera.side_scale
        delta = (tip - pick) * np.array(
            [camera.scale, camera.scale, -camera.sign * camera.side_scale]
        )
        metrics = {
            "tipDeltaPx": delta.tolist(),
            "pickedClearancePx": float(clearance[0])
            if np.isfinite(clearance[0])
            else None,
            "actualClearancePx": float(clearance[1])
            if np.isfinite(clearance[1])
            else None,
        }
        if "outline" in plan:
            v = obj.p[start:end]
            levels = (
                np.asarray(plan["outline"])[:, 0] - views["side"]["origin"][1]
            ) / camera.side_scale
            faces = obj.f[(obj.f[:, 0] >= start) & (obj.f[:, 0] < end)] - start
            metrics["outsidePx"] = (
                outer_error(v, faces, levels, outline) * camera.side_scale
            )
        measurements[name] = {
            **report,
            "tipExportError": distance,
            **emergence,
            **metrics,
        }
        start = end
    return {
        "islands": profile["fringeIds"],
        "branches": measurements,
        "topology": stats,
    }
