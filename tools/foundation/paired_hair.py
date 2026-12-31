"""Paired low ties. One mirrored crown chart, partitioned once through each gate."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d

from tools.foundation import flow_reference as ref
from tools.foundation import fringe, hair_contact
from tools.portrait.comb_depth import DepthComb
from tools.portrait.comb_sheet import Comb, release_sheet
from tools.portrait.family import ease
from tools.portrait.hair_stream import along
from tools.portrait.rail_section import Profile, fair_samples, norm, unit

TEMPLATE = Path(__file__).with_name("paired-chart.json")
ENVELOPE = 0.205


def prepare(root, book, files, path, out):
    from core.reference import settings, source

    from tools.foundation.first_fit import digest, save

    plan = json.loads(path.read_bytes())
    views = book["views"]
    if "ear" not in views["side"]:
        raise ValueError("Register the side ear for temple contact")
    if (
        set(plan["regions"]) != {"fall", "crown", "part"}
        or set(plan["regions"]["part"]) != {"front"}
        or set(plan["regions"]["crown"]) != {"side", "back"}
    ):
        raise ValueError("Mark front banks and both side and back crown regions")
    if set(plan["knot"]) != {"front", "side", "back"} or set(
        plan["regions"]["fall"]
    ) != {"front", "side", "back"}:
        raise ValueError("Need three unoccluded tie regions")
    for key in ["fringe", "frame"]:
        fringe.register(
            {**plan[key], "sheet": plan["sheet"], "sha256": plan["sha256"]},
            book,
            files,
            complete=True,
        )
    # Exit controls may leave the outline during a curl. Every observation
    # must still be taken within its own fit camera.
    if (
        len({row[0] for row in plan["ends"]}) != len(plan["ends"])
        or len(plan["ends"]) < 4
    ):
        raise ValueError("One named exit per material interval")
    if any(
        len(row) != 9 or not 0 < row[1] < 1 or not np.isfinite(row[1:]).all()
        for row in plan["ends"]
    ):
        raise ValueError("Expected named releases, exit and tip")
    if any(row.get("part", "Fringe") != "Fringe" for row in plan["fringe"]["branches"]):
        raise ValueError("Only the central fringe belongs to the frontal seat")
    if any(
        row.get("part", "Fringe") not in ("Fringe", "Temple", "Wisp", "Curtain")
        for side in ("frame", "fringe")
        for row in plan[side]["branches"]
    ):
        raise ValueError("Unknown face-framing group")
    if len({r["id"] for r in plan["flyaways"]}) != len(plan["flyaways"]) or any(
        not 0 <= r["roots"][0] < r["roots"][1] <= 1 or not 0.02 < r["leave"] < 1
        for r in plan["flyaways"]
    ):
        raise ValueError("Invalid side release or repeated identifier")
    camera = fringe.PairedViews.registered(views["front"], views["side"])
    for points in [
        *[np.vstack([row["exit"], row["tip"]]) for row in plan["flyaways"]],
        np.array([row[3:] for row in plan["ends"]]).reshape(-1, 3),
    ]:
        if not len(points):
            continue
        x, y, z = np.asarray(points).T
        ref.crop_points(views["front"], np.c_[x, y])
        ref.crop_points(
            views["side"],
            np.c_[
                z,
                views["side"]["origin"][1]
                + (y - camera.top) * camera.side_scale / camera.scale,
            ],
        )
    if plan.get("tuft"):
        a = np.asarray(plan["tuft"])
        ref.crop_points(views["front"], a[:, :2])
        ref.crop_points(views["side"], a[:, 2:])
    rgb = source(root, book)
    palette = settings(root, "character")["palette"]
    edge = (
        ref.nape(rgb, views["back"], plan["nape"], palette["hair"])
        if plan.get("nape")
        else None
    )
    raw, lines = ref.lines(rgb, views, plan["regions"], out, edge)
    table, sections = ref.sweep_table(
        rgb, book, plan, lines, settings(root, "character")["palette"]["hair"]
    )
    save(out / "lines.json", raw)
    measured = {}
    for name in ("frame", "fringe"):
        data = lines["part/front"].copy()
        data[:, :2] = data[:, :2] * camera.scale + views["front"]["origin"]
        measured[name] = ref.snap_guide(plan[name]["stations"], data)
    report = {
        "guide": digest(path),
        "template": digest(TEMPLATE),
        "strokes": {k: len(v) for k, v in raw.items()},
        "stations": measured,
        "sections": table,
        "scans": sections,
        "nape": edge,
    }
    save(out / "measurements.json", report)
    return SimpleNamespace(
        plan=plan,
        book=book,
        rgb=rgb,
        lines=lines,
        table=table,
        camera=camera,
        measured=measured,
        report=report,
    )


def shape_template(skin, profile, obs, spec, table):
    """Fit the chart to the actual cranium and the envelope in the two drawings."""
    from core.face.silhouette import sections

    eye = profile["marks"]["pupilL"][1]
    chin = profile["marks"]["chin"][1]
    crown = skin.p[:, 1].min()
    unit = (chin - eye) / 138
    section = next(iter(sections(skin, [eye - 0.41 * (chin - eye)])))
    sw = abs(section[:, 0]).max()
    st = section[:, 2].max()
    sb = -section[:, 2].min()
    xz = np.array([sw, st, sb])
    outer = np.array([182, 192, 190]) * unit
    if obs["canopy"]:
        front = np.asarray(obs["canopy"]["front"])
        side = np.asarray(obs["canopy"]["side"])
        # Stray strands near the silhouettes are not crown radius estimates.
        outer = np.array(
            [
                np.quantile(abs(front[:, 0]), 0.81),
                np.quantile(-side[:, 0], 0.92),
                np.quantile(side[:, 0], 0.92),
            ]
        )
    # Keep the volume in front of the forehead available for the framing
    # layers. The outer contour includes both flyaways and the bangs.
    goal = np.maximum(xz + unit * 9, outer * np.array([0.965, 0.903, 0.982]))
    top = crown - max(0.055 * (eye - crown), 0.05 * (chin - eye))
    base = np.asarray(spec["sections"], float)
    base[:, 1] *= goal[0] / 182
    base[:, 3] *= goal[1] / 192
    base[:, 4] *= goal[2] / 190
    base[:, 2] *= unit
    # The top pole and the terminal latitude at the tie set vertical scale.
    k = table[0, 0]
    spec["crest"] = [top, (k - top) / (1 - np.cos(np.deg2rad(130)))]
    # The maximum girth is a poor predictor of the forehead at the part.
    # Enclose each upper cross section plus a seat for the departing banks.
    ys = top + spec["crest"][1] * (1 - np.cos(np.deg2rad(base[:, 0])))
    fit = np.linspace(crown + 0.11 * (eye - crown), eye - 0.25 * (eye - crown), 31)
    axes = CubicSpline(ys, base[:, 1:], bc_type="natural")(fit)
    required = []
    for sec, (w, z, f, b) in zip(sections(skin, fit), axes, strict=True):
        if not len(sec):
            raise ValueError("Missing upper skull support")
        radii = np.array(
            [np.max(abs(sec[:, 0])), sec[:, 2].max() - z, z - sec[:, 2].min()]
        )
        required.append((radii + unit * 10) / [w, f, b])
    base[:, [1, 3, 4]] *= np.maximum(1, np.max(required, axis=0))
    spec["sections"] = base
    line = np.asarray(spec["line"])
    line[:, 1] = np.interp(line[:, 1], [40, 280, 360, 418], [top, eye, k, chin])
    line[:, [2, 4]] *= unit
    spec["line"] = line
    spec["shape"] = (1.85 * unit * np.ones(len(profile["partitions"]))).tolist()
    return {"section": xz, "outer": outer, "goal": goal, "pole": top, "unit": unit}


def comb_crown(model, rig, obs, g):
    from core.face.silhouette import Surface
    from core.groom import combing, dome
    from core.hair import cap_map

    template = json.loads(TEMPLATE.read_bytes())
    skin = model.meshes["Skin"]
    color = np.asarray(model.palette["hair"])
    bands = len(g.plan["ends"])
    profile = rig["profile"]
    profile["partitions"] = [a[0] for a in g.plan["ends"]]
    shape = shape_template(skin, profile, obs, template, g.table)
    master = dome.cap(template, True, color)
    views = g.book["views"]
    hints = {}
    for name in g.plan["regions"]["crown"]:
        m = g.lines["crown/" + name]
        hints[name] = (views[name], (m[:, :2], m[:, 2:4], m[:, 4]))

    def samples(mesh):
        surface = Surface([mesh])
        return {k: combing.collect(surface, mesh, v, x) for k, (v, x) in hints.items()}

    # Pull the terminal contour INTO the measured knot via one smooth
    # field shared by both sides of the turned edge.
    knot = g.table[0, [1, 0, 2]]

    def patch(cap):
        u, v = cap.uv.T
        on = (v >= 0) & (v <= 1.0001) & (u >= 0) & (u <= 1)
        return LinearNDInterpolator(cap.uv[on], cap.p[on])

    start = patch(master)(0.5, 1.0)
    shift = knot - start

    def gather(scalp):
        x, y, z = scalp.p.T.copy()
        # Repeating a UV displacement on the buried return inverts the rim.
        # Use a monotone transverse mapping in head space on both banks.
        # Sample the middle of the chart only to measure the target shift.
        size = shape["unit"]
        fall = ease(knot[1] - 110 * size, knot[1], y)
        depth = np.exp(-(((z - start[2]) / (0.44 * knot[0])) ** 2))
        limit = max(shape["goal"][0], knot[0] + 0.08 * shape["goal"][0], np.max(x))
        odds = knot[0] * (limit - start[0]) / (start[0] * (limit - knot[0]))
        factor = np.exp(np.log(odds) * fall * depth)
        scalp.p[:, 0] = x * factor / (1 + (factor - 1) * abs(x) / limit)
        scalp.p[:, 2] = z + shift[2] * fall * ease(0.0, start[0], abs(x))
        scalp.p[:, 1] = y + shift[1] * fall * ease(0.0, start[0], abs(x))

    gather(master)
    before = samples(master)
    points = np.vstack(list(before.values()))
    points = points[(abs(points[:, 2]) < 2) & (abs(points[:, 3]) < 0.96)]
    # Constant material coordinates represent seam lines. Solve all
    # observed tangents simultaneously, constrained to a monotone comb.
    field = combing.solve(points, 0.071, minimum=0.46, shape=(10, 10))
    solved = dome.cap(template, True, color, field)
    scalp = dome.cap(template, model.high, color, field, skin)
    gather(solved)
    gather(scalp)
    neckline = fit_nape(scalp, g.report["nape"])
    after = samples(scalp)
    surface = patch(scalp)

    def chart(u, v):
        p = surface(u, v)
        if not np.isfinite(p).all():
            raise ValueError("Unmapped scalp region")
        return p

    # The texture and mesh use the same corrected material labels.
    profile.update(comb=bands, fibreBands=fringe.FIBRE_BANDS)
    model.images["Fibre"] = fringe.fibre_map()
    from core.groom import tones

    # Classify broad light and shade only in the registered hair regions.
    # Highlights and line detail are generated with the surface coordinates.
    visible = Surface([solved])
    colors = [color, color * [0.77, 0.71, 0.72]]
    readings = [
        tones.observations(visible, solved, views[k], poly, g.rgb, colors)
        for k, poly in g.plan["regions"]["crown"].items()
    ]
    dye = tones.boundaries(np.vstack(readings), bands)
    tex = 0.42 * cap_map(bands) + 0.58 * cap_map(bands, dye, colors)
    s, u = np.ogrid[0:1:512j, 0:1:1024j]
    t = abs(2.4 * s - 1.2)
    a = u * 1.16 - 0.08
    contrast = fringe.fibre_tone(t, a * bands / fringe.FIBRE_BANDS)
    fade = ease(0.03, 0.23, t) * (1 - ease(0.92, 1.12, t))
    blur = gaussian_filter1d(tex, 11, axis=1)
    # A single low-frequency value change per band reads from part to
    # nape. Fine lines alone make the crown appear flat beside a thick bank.
    shade = 1 - (
        0.062 * np.cos(2 * np.pi * a * bands) + 0.033 * np.sin(2 * np.pi * a * bands)
    )
    model.images["Combed"] = np.clip(
        blur + fade[..., None] * (tex * contrast * shade[..., None] - blur), 0, 255
    )
    scalp.uv = (scalp.uv + [0.08, 1.2]) / [1.16, 2.4]
    model.add("Cap", scalp, map="Combed")
    report = {
        "before": {k: combing.score(v) for k, v in before.items()},
        "after": {k: combing.score(v) for k, v in after.items()},
        "field": field,
        "nape": neckline,
        "support": shape,
        "gather": shift.tolist(),
    }
    return chart, report, template["bow"]


def stack_angle(table):
    # The median level lies inside the common section, before the
    # outside silhouette starts to describe independent tips.
    i = len(table) // 2
    radius = max(1, len(table) // 6)
    middle = table[i - radius : i + radius + 1]
    t = middle[:, 0] - middle[:, 0].mean()
    slope = (t @ middle[:, 1:3]) / (t @ t)
    sweep = np.ptp(t) * slope / middle[:, 3:5].mean(0)
    if np.linalg.norm(sweep) < 0.055:
        sweep = -table[0, 1:3]
    return np.degrees(np.arctan2(sweep[1], sweep[0])) + np.mean(middle[:, 5])


def tail_paths(g, chart):
    """The comb partitions the whole half-scalp, including its hidden fibres."""
    table = g.table
    records = g.plan["ends"]
    n = len(records)
    edges = np.linspace(0, 1, n + 1)
    cuts = chart(edges[None, :], np.linspace(0.08, 0.84, 55)[:, None])
    mass = np.median(np.linalg.norm(np.diff(cuts, axis=1), axis=2), axis=0)
    comb = Comb(table, mass / mass.sum(), 0.235)
    # Cross the inner chord stack in the direction the whole fall travels.
    # Determine the bearing in the wide part, before the tips turn back.
    inner = DepthComb(comb, 0.84, stack_angle(table))
    positions = g.camera.spatial(
        np.asarray([row[3:] for row in records]).reshape(-1, 3)
    ).reshape(n, 2, 3)
    mean = positions.mean(0)
    t0, t1 = table[[0, -1], 0]
    for j, row in enumerate(records):
        name, leave, lean = row[:3]
        left, right = edges[j : j + 2]
        split = left + 0.49 * (right - left)
        for hidden, span in [(False, (left, split)), (True, (split, right))]:
            control, tip = positions[j]
            height = t0 + leave * (t1 - t0) * (0.9 if hidden else 1)
            if hidden:
                control, tip = inner.ends(j, height, control, tip, *mean, 0.28)
                # A wide interior chord must taper before it rolls over.
                # Derive the exit handle in its own tangent frame. Retain
                # the stroke's lateral bend without reversing at the tip.
                root = inner.bank(np.array([height]), j)[0][0]
                chord = tip - root
                tangent = unit(chord)
                normal = control - root - np.dot(control - root, tangent) * tangent
                reach = 0.22 * np.linalg.norm(chord)
                control = (
                    root
                    + 0.71 * chord
                    + normal * reach / np.hypot(reach, np.linalg.norm(normal))
                )
            else:
                # The same 2-D handle can project beyond the pole when
                # the width or phase changes. Keep the lateral gesture,
                # but make the last Bezier leg advance towards the pole.
                root = comb.bank(np.array([height]), j)[0][0]
                direction = unit(tip - root)
                advance = np.dot(tip - control, direction)
                lateral = np.linalg.norm(np.cross(tip - control, direction))
                reserve = 0.30 * lateral
                if advance < reserve:
                    control = control - direction * (reserve - advance)
            sheet = (inner if hidden else comb).release(
                j, height, control, tip, lean, envelope=ENVELOPE
            )
            # Chords retain the common stack frame. The perimeter strips
            # continue around the turn in their own tangent frame.
            sheet = hair_contact.fair_course(sheet, ENVELOPE, transport=not hidden)
            if hidden:
                # The central chord spans 2R. Equating its elliptical
                # area pi*R*(2R*radius) to pi*R^2/n gives 1/(2n).
                # Restore the thin free edge when the layer separates.
                sheet.packing_radius = min(0.065, 0.5 / n)
            # C1 blend from the terminal chart into the actual gate. The
            # intervening fibres remain inside the opaque clasp.
            track = chart(np.mean(span), np.linspace(0, 1, 73))
            end = sheet.points[0, 8]
            step = np.linalg.norm(track[-1] - end)
            d0 = unit(track[-1] - track[-4]) * step
            d1 = unit(sheet.points[1, 8] - end) * step
            u = np.linspace(0, 1, 15)[1:, None]
            bridge = (1 - u) ** 2 * ((1 + 2 * u) * track[-1] + u * d0) + u**2 * (
                (3 - 2 * u) * end + (u - 1) * d1
            )
            yield (
                ("inside." if hidden else "") + name,
                span,
                sheet,
                np.vstack([track, bridge, sheet.points[1:, 8], sheet.tip]),
            )


def temples(g, chart, bed):
    """Stay on the crown material until the section leaves the temple."""
    for row in sorted(g.plan["flyaways"], key=lambda r: r["roots"][0]):
        u = np.linspace(*row["roots"], 3)
        v = np.linspace(0.02, row["leave"], 65)
        a = chart(u[None, :], v[:, None])
        rails = fair_samples(a.reshape(len(v), -1), 0.075).reshape(a.shape)
        l, m, r = rails.transpose(1, 0, 2)
        wide = r - l
        center = (l + r) * 0.5
        normal = unit(np.cross(wide, np.gradient(center, axis=0)))
        if normal[:, 0].mean() < 0:
            normal = -normal
        arc = along(center)
        origin = (
            center
            + normal
            * ((-3 + 4.5 * ease(0.26, 1, arc / arc[-1])) / g.camera.scale)[:, None]
        )
        bow = m - center + 0.026 * norm(wide) * normal
        tip = g.camera.spatial(row["tip"])
        picks = np.atleast_2d(g.camera.spatial(row["exit"]))
        run = tip[1] - origin[-1, 1]
        if run <= 0:
            raise ValueError("Downward side branch ends above its root")
        # Independently marked extremes can predate the actual parting.
        # They provide a bearing at that level, never a return up the head.
        heights = origin[-1, 1] + run * np.linspace(0.22, 0.78, 3)
        anchors = np.vstack([origin[-1], picks, tip])
        available = np.r_[
            True,
            (picks[:, 1] > origin[-1, 1] + 0.1 * run)
            & (picks[:, 1] < tip[1] - 0.08 * run),
            True,
        ]
        knots = anchors[available]
        if np.min(np.diff(knots[:, 1])) <= 0:
            raise ValueError("Crossing side guide heights")
        from scipy.interpolate import PchipInterpolator

        azimuth = PchipInterpolator(knots[:, 1], np.arctan2(knots[:, 0], knots[:, 2]))(
            heights
        )
        control = hair_contact.meridian(heights, azimuth, bed, g.camera.scale)
        section = release_sheet(
            arc, origin, wide, bow, control, tip, row["lean"], ENVELOPE
        )
        section.interval = row["roots"]
        yield row, section


def cowlick(g, cost, color, bed):
    picks = np.asarray(g.plan["tuft"], float)
    p = g.camera.spatial(picks[:, :3])
    side = g.book["views"]["side"]
    p[:, 1] = (p[:, 1] + (picks[:, 3] - side["origin"][1]) / side["scale"]) * 0.5
    axis = np.array([0.0, -1.0, 0.0])
    seat = -bed.depth(p[:1], axis)[0]
    if not np.isfinite(seat):
        raise ValueError("Cowlick origin outside scalp")
    p[0, 1] = seat + 3 / g.camera.scale
    v = along(p)
    t = np.linspace(0, 1, 81)
    spline = CubicSpline(v / v[-1], p, bc_type="natural")
    path = spline(t)
    tangent = unit(spline(t, 1))
    wide = unit(np.cross(tangent, [0.45, 0, 1]))
    diameter = (
        (0.046 + 0.044 * ease(0, 0.36, t)) * (1 - 0.985 * ease(0.23, 1, t)) * v[-1]
    )
    pair = (
        path[:, None, :]
        + wide[:, None, :]
        * diameter[:, None, None]
        * np.array([-0.5, 0.5])[None, :, None]
    )
    return fringe.loft(
        SimpleNamespace(rails=pair, t=t),
        Profile(0.086, 4, 0.1, envelope=ENVELOPE),
        {"cost": cost, "point": 0.33},
        color,
        0,
    )


def build(model, rig, obs, g):
    from core.clothing import bow, pair
    from core.groom.fibre_contact import Support
    from core.mesh import mirror
    from core.rig import neck_weights

    chart, report, config = comb_crown(model, rig, obs, g)
    guided = {}
    groups = {}
    history = {}
    hairs = np.asarray(model.palette["hair"])
    cost = (27, 10) if model.high else (14, 6)

    def emit(name, part, section, span, *, double=False, shade=1.0, fall=False):
        if not fall:
            section = hair_contact.fair_course(section, ENVELOPE)
        spec = {"cost": cost, "sheet": section, "span": span}
        mesh, stats = fringe.loft(section, None, spec, hairs, 0)
        if fall:
            depth = (mesh.p[:, 1] - g.table[0, 0]) / np.ptp(g.table[:, 0])
            t = mesh.uv[:, 0]
            light = (
                1
                + 0.17 * np.exp(-(((depth - 0.38) / 0.2) ** 2))
                + 0.18
                * np.exp(-(((depth - 0.35 - 0.047 * np.cos(12 * t)) / 0.04) ** 2))
            )
            mesh.rgb *= light[:, None]
        mesh.rgb *= shade

        def record(k, label, obj):
            parts = groups.setdefault(k, [])
            guided[label] = {
                **stats,
                "part": k,
                "island": len(parts),
                "span": list(span),
                "tip": obj.p[-1].tolist(),
                "release": float(section.t[section.release]),
            }
            parts.append(obj)

        record(part, name, mesh)
        if double:
            record("TailR" if fall else part, name + ".R", mirror(mesh))

    scalp = model.meshes["Cap"]
    crown = Support([(scalp.p, scalp.f)])
    skin = model.meshes["Skin"]
    from core.face.ocular import displaced
    from core.groom.inspection import episodes

    # Construct once against the union of the animated eye contours.
    sweep = [
        displaced(model.meshes[k], w)
        for _, w in episodes(rig["profile"])
        for k in ("Lashes", "Kohl", "Brows")
    ]
    face = Support([(skin.p, skin.f), *sweep])

    def outline(y):
        h, x = np.asarray(g.plan["fringe"]["outline"]).T
        v = g.book["views"]["side"]
        return (
            g.camera.sign
            * (g.camera.side - np.interp(y * v["scale"] + v["origin"][1], h, x))
            / v["scale"]
        )

    front_bed = Support(
        [(o.p, o.f) for k, o in model.meshes.items() if k in ("Skin", "Cap", "Ears")]
        + sweep
    )
    for kind in ("fringe", "frame"):
        plan = {**g.plan[kind], "stations": g.measured[kind]}
        rows = list(
            fringe.sheets(
                plan,
                g.camera,
                ENVELOPE,
                face=face,
                crown=crown,
                outline=outline if kind == "fringe" else None,
                scalp=crown if kind == "fringe" else None,
            )
        )
        if kind == "fringe":
            items, sections = zip(*rows, strict=True)
            rows = list(
                zip(items, hair_contact.rise(sections, crown, ENVELOPE), strict=True)
            )
        if kind == "frame":
            items, sections = zip(*rows, strict=True)
            sections = hair_contact.drape_frame(
                sections,
                front_bed,
                [0.24, 0, 1],
                plan["clearance"] / g.camera.scale,
                ENVELOPE,
            )
            under = [
                s
                for item, s in zip(items, sections, strict=True)
                if item.get("part") == "Temple"
            ]
            rows = [
                (
                    item,
                    hair_contact.separate(s, under, 1 / g.camera.scale, ENVELOPE)
                    if item.get("part") == "Curtain"
                    else s,
                )
                for item, s in zip(items, sections, strict=True)
            ]
        for item, s in sorted(
            rows, key=lambda pair: (pair[1].interval[0], pair[0]["id"])
        ):
            span = (
                np.asarray(s.interval) * (len(plan["borders"]) - 1) / fringe.FIBRE_BANDS
            )
            emit(
                kind + "." + item["id"],
                item.get("part", "Fringe"),
                s,
                span,
                double=kind == "frame",
            )
    for row, section in temples(g, chart, crown):
        part = "Wings" if row["roots"][1] - row["roots"][0] > 0.1 else "Wisp"
        section = hair_contact.on_crown(
            section, crown, ENVELOPE, (12 if part == "Wings" else 17) / g.camera.scale
        )
        emit("crown." + row["id"], part, section, section.interval, double=True)
    if g.plan.get("tuft"):
        tuft, stats = cowlick(g, cost, hairs, crown)
        groups["Tuft"] = [tuft]
        guided["tuft"] = {
            **stats,
            "part": "Tuft",
            "island": 0,
            "tip": tuft.p[-1].tolist(),
        }
    for name, span, s, track in tail_paths(g, chart):
        emit(
            "tail." + name,
            "TailL",
            s,
            span,
            double=True,
            fall=True,
            shade=0.85 if name.startswith("inside.") else 1.0,
        )
        history[name] = {
            "path": track,
            "roots": span,
            "gate": s.points[0, 8],
            "free": s.points[s.release, 8],
        }
    for key, objs in groups.items():
        model.add(key, objs, material="Locks", map="Fibre")
    center = g.table[0, [1, 0, 2]]
    unit = report["support"]["unit"]
    for item in config["loops"]:
        for key in ("start", "end"):
            item[key] = (center + unit * np.array(item[key])).tolist()
        item["half"] *= unit
    config.update(
        center=center.tolist(), knot=(unit * np.asarray(config["knot"])).tolist()
    )
    cloth = bow(config, 3 if model.high else 2, np.asarray(model.palette["red"]))
    model.add("Ribbons", pair(cloth), rough=0.54)
    idx = [k for k, _, _ in rig["joints"]].index("Head")
    for key in ["Cap", "Ribbons", *groups]:
        mesh = model.meshes[key]
        mesh.attrs.update(
            weights=np.tile([1.0, 0.0, 0.0, 0.0], (len(mesh.p), 1)),
            joints=np.tile([idx, 0, 0, 0], (len(mesh.p), 1)),
        )
        if key == "Cap":
            t = mesh.attrs["neck"][:, None]
            mesh.attrs["weights"][:, :3] = t * neck_weights(
                mesh.p, model.recipe["head"]["blend"]
            ) + (1 - t) * [0, 0, 1]
            mesh.attrs["joints"][:, :3] = [0, 1, 2]
    rig["profile"].update(
        groom="paired",
        hairPaths={k: [v["part"], v["island"]] for k, v in guided.items()},
    )
    return {
        "scalp": report,
        "components": guided,
        "material": history,
        "knot": center,
        "stackAngle": stack_angle(g.table),
    }


def fit_nape(scalp, edge):
    """Symmetric back outline with a smooth return to the neck and the knots."""
    if edge is None:
        return None
    x, y, z = scalp.p.T.copy()
    a, h = edge.T
    span = max(abs(a))
    # Project edges at the actual columns of the drawing. Near-vertical
    # edges do not need special image bins at either mesh resolution.
    edges = np.concatenate([scalp.f[:, [j, (j + 1) % 3]] for j in range(3)])
    edges = edges[(y[edges].max(1) > min(h) - span) & (z[edges].min(1) < 0)]
    left, right = edges.T
    use = abs(x[left] - x[right]) > 1.0e-6
    left, right = left[use], right[use]
    fraction = (a[:, None] - x[left]) / (x[right] - x[left])

    def extent():
        v = scalp.p[:, 1]
        height = v[left] + fraction * (v[right] - v[left])
        return np.max(
            np.where((fraction >= 0) & (fraction <= 1), height, -np.inf), axis=1
        )

    orig = extent()
    if not np.isfinite(orig).all():
        raise ValueError("Nape outside the cap")

    def radial(u):
        offsets = np.linspace(-1, 1, 7)
        return np.exp(-0.5 * ((u[:, None] / span - offsets) / 0.30) ** 2)

    design = radial(abs(a)) + radial(-abs(a))
    weight = np.ones_like(a)
    for _ in range(4):
        coef = np.linalg.solve(
            (design.T * weight) @ design + np.eye(design.shape[1]) * 0.75,
            (design.T * weight) @ (h - orig),
        )
        weight = 1 / np.hypot(1, (design @ coef - h + orig) / (0.07 * span))
    delta = (radial(x) + radial(-x)) @ coef
    # A vertical displacement rises over at least three times its depth.
    # It is constant across the turning edge, including its underside.
    reach = max(1.55 * span, 3 * np.max(abs(delta)))
    high = np.min(orig)
    scalp.p[:, 1] += (
        delta * ease(high - reach, high, y) * ease(0.45 * span, 1.5 * span, -z)
    )
    return {"before": orig, "after": extent(), "goal": h}
