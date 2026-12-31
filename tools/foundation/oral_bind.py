"""Fit a continuous oral design to the actor, then sample it for export."""

from dataclasses import asdict, replace

import numpy as np

from core.face.silhouette import Surface, sections
from core.mesh import smooth

from .cheek_support import posed_support, upper_pose
from .dentition import bite_levels
from .flesh import design, loading
from .jaw_acting import JawActing, clear_blade
from .motion_review import frontal_aperture, lip_arcs, open_to_corners
from .oral_mechanics import (
    Gesture,
    Rest,
    bend,
    chin_tangent,
    depth_profile,
    lower_drive,
    plan,
    rotation,
    stroke,
)


def measure_skin(skin, teeth, rig, loop):
    marks = rig["marks"]
    origin = np.asarray(marks["mouth"])
    p = skin.p[loop]
    r = 0.5 * np.ptp(p[:, 0])
    outer = p[[p[:, 0].argmin(), p[:, 0].argmax()]]
    eye = np.array([marks[n] for n in ("pupilR", "pupilL")])
    temple = next(sections(skin, [eye[:, 1].mean()]))
    broad = temple[[temple[:, 0].argmin(), temple[:, 0].argmax()]]
    joint = np.array([(eye[:, 1].mean() + marks["nose"][1]) / 2, broad[:, 2].mean()])
    malar = (eye + outer) * 0.5
    malar[:, 0] = (eye[:, 0] + broad[:, 0]) * 0.5
    surf = Surface([skin])
    malar[:, 2] = surf.hit(malar[:, 0], malar[:, 1])
    # Integrate over the measured cheek instead of extending a single
    # frontal depth ray beyond the visible face.
    t = np.linspace(0, 1, 25)[1:]
    x = outer[:, 0, None] + (malar[:, 0] - outer[:, 0])[:, None] * t
    z = surf.hit(x, np.broadcast_to(outer[:, 1, None], x.shape))
    X = ((x - origin[0]) / r) ** 2 - ((outer[:, 0, None] - origin[0]) / r) ** 2
    valid = np.isfinite(z) & (z > origin[2] + (joint[1] - origin[2]))
    if not np.all(np.isfinite(malar)) or min(valid.sum(1)) < 2:
        raise ValueError("No supporting cheek for this mouth")
    coef = np.linalg.lstsq
    slope = np.array(
        [
            coef(v[use, None], (end - q[use]) / r, rcond=None)[0][0]
            for v, q, end, use in zip(X, z, outer[:, 2], valid, strict=True)
        ]
    )
    h, front = bite_levels(teeth)
    a, b = np.split(teeth.p, 2)

    def center(q):
        d = abs(q[:, 0] - origin[0])
        return (q[d <= d.min() + 1.0e-4 * r] - origin) / r

    up, lo = map(center, (a, b))
    low = lo[lo[:, 1].argmin(), 1:]
    root = lo[lo[:, 1].argmax(), 1:]
    bevel = up[:, 2].max() - up[up[:, 1].argmax(), 2]
    return (
        origin,
        r,
        Rest(
            (np.array(marks["chin"])[1:] - origin[1:]) / r,
            (joint - origin[1:]) / r,
            low,
            root,
            (np.c_[h, front] - origin[1:]) / r,
            (outer - origin) / r,
            (malar - origin) / r,
            slope,
            (origin[2] - a[:, 2].max()) / r,
            (origin[2] - b[:, 2].max()) / r,
            bevel,
        ),
    )


def gestures(skin, seam, profile, origin, r, a, settings):
    from .motion_support import OPENING, SMILES

    result = {}
    source = profile["jawActing"].get("upper", {})
    half = abs(a.chin[0])
    for key in sorted(OPENING.intersection(profile["jaw"]["turns"])):
        e = settings.get("expressions", {}).get(key, {})
        # Native controls supply an aperture request only. The source
        # vertices carry no depth command or mandibular trajectory.
        cut = (skin.p[seam] + skin.morph[key][seam] - origin) / r
        w = e.get("width", 0.5 * np.ptp(cut[:, 0]))
        u = e.get("lift", -cut[:, 1].min())
        l = e.get("drop", cut[:, 1].max())
        if key in source:
            ratio, shape = stroke(source[key])
            rise = 2 * w * ratio
        else:
            rise = e.get(
                "rise", u + cut[[cut[:, 0].argmin(), cut[:, 0].argmax()], 1].mean()
            )
            shape = 0.0
        chin = e.get("chin", l * settings["mentalTravel"] / half) * half
        show = e.get("upperShow", max(a.bevel, u + a.crown[:, 0].max()) * 0.5)
        lower_show = e.get("lowerShow", settings.get("lowerShow", 0.0))
        result[key] = Gesture(
            w,
            u,
            l,
            rise,
            shape,
            chin,
            show,
            lower_show,
            key in SMILES,
            e.get("lowerPower"),
            key not in SMILES or key in source or "rise" in e,
        )
    return result


def solve(meshes, rig, loop):
    skin, teeth = meshes["Skin"], meshes["Teeth"]
    cfg = rig["oralAnatomy"]
    if cfg.get("version") != 1 or not 0 <= cfg.get("mentalTravel", -1) <= 1:
        raise ValueError("Expected oralAnatomy version 1 and mentalTravel in [0,1]")
    origin, r, a = measure_skin(skin, teeth, rig, loop)
    a = a.registered(cfg.get("support", {}))
    intent = gestures(skin, loop, rig, origin, r, a, cfg)
    seat, states, report = plan(a, intent, cfg)
    return origin, r, a, intent, seat, states, report


def ribbon(skin, loop, arcs, origin, r, key, state, e, trace, a):
    """Sample two continuous material paths at neutral arc fractions."""
    w, u, b, l, p, d, q, _travel, _glide, lower, chin, chinback = state
    raw = skin.p[loop] + skin.morph[key][loop]
    rest = (skin.p[loop] - origin) / r
    band = rest.copy()
    record = None
    for j, strand in enumerate(arcs):
        old = rest[strand]
        # The station parameter comes from accumulated material distance,
        # never the number of vertices or an index offset around the cut.
        order = strand if old[0, 0] < old[-1, 0] else strand[::-1]
        line = rest[order]
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        mid = np.interp(0, line[:, 0], dist)
        fraction = np.interp(dist, [0, mid, dist[-1]], [-1, 0, 1])
        src = (raw[order] - origin) / r
        grid = np.linspace(-1.0, 1.0, 257)
        if e.spread and j == 0:
            target = -u + b * bend(grid, e.shape)
        elif e.spread and e.lower_power is not None:
            power = e.lower_power
            if not 1 < power < 4:
                raise ValueError("Invalid lower aperture section")
            target = (
                b
                - u
                + (l + u - b) * np.maximum(0, 1 - abs(grid) ** power) ** (1 / power)
            )
        else:
            # Registered frontal phoneme or lower contour. Resample in
            # material order, retaining rounded corners even on vowels.
            target = np.interp(grid, fraction, src[:, 1])
            center = np.interp(0.0, fraction, src[:, 1])
            top = np.interp(grid, [-1.0, 1.0], src[[0, -1], 1])
            target += ((l if j else -u) - center) * (1 - grid**2) + (
                b - u - top
            ) * grid**2
        if e.spread:
            side = w * grid
        else:
            side = np.interp(grid, fraction, src[:, 0])
            side = (side - side[[0, -1]].mean()) * w / (np.ptp(side[[0, -1]]) / 2.0)
        if e.spread and j == 0:
            depth = -depth_profile(bend(grid, e.shape), u, b, l, p, d, lower, q)
        elif e.spread:
            t = (l - target) / (l + u - b)
            depth = -depth_profile(
                1 - t,
                u,
                b,
                l,
                p,
                d,
                lower,
                q,
                True,
                end=chin_tangent(a, l, lower, chin, chinback),
            )
        else:
            depth = np.interp(grid, fraction, line[:, 2]) - (lower if j else p) * (
                1 - grid**2
            )
            depth -= (np.interp(grid, [-1, 1], line[[0, -1], 2]) + d) * grid**2
        points = np.c_[side, target, depth]
        path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        t = np.interp(fraction, [-1, 0, 1], [0, path[len(path) // 2], path[-1]])
        band[order] = np.column_stack([np.interp(t, path, v) for v in points.T])
        if e.spread and not j:
            reg = band[order, :2].copy()
            reg[:, 1] = -e.lift + e.rise * bend(reg[:, 0] / w, e.shape)
            record = dict(
                source="trace" if trace else "registered",
                input=raw[order, :2].tolist(),
                guide=(reg * r + origin[:2]).tolist(),
                line=(band[order, :2] * r + origin[:2]).tolist(),
                strain=float(path[-1] / dist[-1] - 1),
                coordinate="actor",
            )
    return origin + r * band, record


def move(a, gesture, state, rig, teeth, skin, tongue, o, r, tissue, key):
    """One rigid transform. Only the surrounding soft tissue may slip."""
    *_, travel, glide, _lower, chin, chinback = state
    incisor, deep, theta, shift, rigid = lower_drive(a, gesture, travel, glide)
    pivot = a.joint * r + o[1:]
    R = rotation(theta)

    def excursion(p):
        return (p[:, 1:] - pivot) @ (R - np.eye(2)) + shift * r

    n = len(teeth.p) // 2
    delta = teeth.morph[key] = np.zeros_like(teeth.p)
    delta[n:, 1:] = excursion(teeth.p[n:])
    rig["jaw"]["turns"][key] = [float(R[0, 0]), float(R[1, 0])]
    bone = excursion(skin.p)
    # The surface sleeve stretches between molar support, chin and neck.
    # Attenuate the displacement relative to the joint, so the back
    # of the ramus never receives a translation meant for the chin.
    local = (skin.p - o) / r
    ratio = (local[:, 2] - a.joint[1]) / (a.chin[1] - a.joint[1])
    slip = np.array([chin, -chinback]) - rigid
    # A mental slip changes the rotation of the skin about the same
    # joint. A uniform translation would drag the outer cheek forward.
    localAngle = theta * chin / rigid[0] if abs(rigid[0]) > 1.0e-9 else 0.0
    layer = (skin.p[:, 1:] - pivot) @ (rotation(localAngle) - np.eye(2))
    shift_skin = (a.chin - a.joint) @ (R - rotation(localAngle)) + shift + slip
    soft = layer + smooth(0, 1, ratio)[:, None] * shift_skin * r
    # The posterior tongue shares the floor's support; the blade is
    # independently voiced. Do not inherit the old jaw at the root.
    tp = tongue.p
    anterior = smooth(tp[:, 2].min(), tp[:, 2].max(), tp[:, 2])
    root = (tp[:, 1:] - pivot) @ (rotation(localAngle) - np.eye(2))
    support = (tp[:, 2] - pivot[1]) / (a.chin[1] * r + o[2] - pivot[1])
    root += smooth(0, 1, support)[:, None] * shift_skin * r
    voiced = tongue.morph[key][:, 1:]
    voiced += (1 - anterior)[:, None] * (root - voiced)
    j = tissue.chin
    return (
        soft,
        bone[j],
        dict(
            origin=pivot.tolist(),
            turn=[float(np.cos(localAngle)), float(np.sin(localAngle))],
            shift=(shift_skin * r).tolist(),
            incisor=dict(reveal=float(gesture.lower_show * r)),
            jointSlide=(shift * r).tolist(),
            mentalSlip=(slip * r).tolist(),
            bonePoint=(o[1:] + r * deep).tolist(),
            lowerEdge=(o[1:] + r * incisor).tolist(),
        ),
    )


def assemble(meshes, rig, loop, *, fit_tongue):
    from .motion_support import skin_equilibrium

    skin, teeth, tongue = (meshes[n] for n in ("Skin", "Teeth", "Tongue"))
    o, r, a, intent, seat, states, report = solve(meshes, rig, loop)
    setting = JawActing(**rig["jawActing"])
    setting.paint(teeth)
    n = len(teeth.p) // 2
    teeth.p[:n, 1:] -= seat * r
    from tools.portrait.oral_layout import jaw_basis

    # Mixed shapes use the same pivot as the independently solved poses.
    jaw_basis(teeth, slice(n, None), o[1:] + r * a.joint, rig["jaw"])
    tissue = design(skin, loop, rig, teeth)
    # The mental pad attaches from the lower lip towards the symphysis.
    # Behind the cheek the old silhouette mask alone would transport
    # the entire mass with the ramus at the height of the mouth.
    tissue.support *= smooth(-tissue.gap, a.chin[0] * r, skin.p[:, 1] - o[1])
    # The skin attachment follows the measured suborbital route on this actor.
    for route, point in zip(tissue.routes, a.malar, strict=True):
        route["anchor"] = (o + r * point).tolist()
    idx = {int(i): j for j, i in enumerate(loop)}
    arcs = [np.array([idx[int(i)] for i in arc]) for arc in lip_arcs(skin, loop)]
    corners = arcs[0][[0, -1]]
    rest = skin.p[loop]
    results = {}
    for key, state in states.items():
        e = intent[key]
        # Two material arcs share only their anatomical endpoints.
        # A width inferred from the native gesture has the same meaning
        # as one measured on an acting sheet: the visible aperture.
        edge, upper = ribbon(
            skin, loop, arcs, o, r, key, state, e, key in (setting.upper or {}), a
        )
        if e.spread and not open_to_corners(
            frontal_aperture(*[edge[arc] for arc in arcs])
        ):
            raise ValueError("Smile design closes inside the corners / " + key)
        support, actual, command = move(
            a, e, state, rig, teeth, skin, tongue, o, r, tissue, key
        )
        if upper is not None:
            command["upper"] = upper
        layer = {}
        cheeks = None
        reference = skin
        if e.spread:
            band, base = upper_pose(skin, key, rig, loop, r, tissue.gap, tissue, layer)
            cheeks = (a.cheek_slope / r, band, base, a.bevel * r)
            reference = replace(skin, p=base)

        target, paths = loading(tissue, skin.p, loop, support, edge, corners, e.spread)
        predictor, record = skin_equilibrium(
            reference,
            loop,
            edge - reference.p[loop],
            target,
            target[:, 2],
            r,
            tissue.mobility,
            rest[corners],
            tissue.gap,
        )
        solved, status = posed_support(
            skin,
            key,
            rig,
            loop,
            edge,
            arcs,
            tissue,
            predictor,
            support,
            cheeks,
            teeth,
            layer,
        )
        record.update(status)
        skin.morph[key] = solved
        j = tissue.chin
        if e.spread:
            # The ordinary expression channel transports the entire solved
            # patch from rest. Jaw rotation keeps its own rigid basis.
            record["apertureDrive"] = "paired arcs, shared corners only"
            record["rimStages"] = dict(
                rest=rest.tolist(),
                intent=edge.tolist(),
                predicted=(reference.p[loop] + predictor[loop]).tolist(),
                delivered=(reference.p[loop] + solved[loop]).tolist(),
            )
        record.update(
            acting=command,
            oralAtChin=actual.tolist(),
            chinRest=skin.p[j].tolist(),
            chinTravel=solved[j, 1:].tolist(),
            jawAtChin=support[j].tolist(),
            pathRatios=paths,
            control=state.tolist(),
            intent=asdict(e),
        )
        results[key] = record
        if e.spread:
            # Tongue supported by the floor of the mouth. Carry its base
            # with the mandible, allow the free blade to articulate.
            tp = tongue.p
            frac = smooth(tp[:, 2].min(), tp[:, 2].max(), tp[:, 2])
            mid = (edge[:, 1].min() + edge[:, 1].max()) / 2
            pose = tp + tongue.morph[key]
            tongue.morph[key][:, 1] += frac * max(0.0, mid - pose[:, 1].min())
    if fit_tongue:
        clear_blade(tongue, teeth, o, tissue, states)
    skin.n = tongue.n = None
    report.update(
        supportSource=rig["oralAnatomy"].get("support", {}).get("source", "estimated"),
        rest={k: np.asarray(v).tolist() for k, v in asdict(a).items()},
        origin=o.tolist(),
        radius=float(r),
        units="neutral half-width",
        controls=[
            "width",
            "lift",
            "rise",
            "drop",
            "upperDepth",
            "cornerDepth",
            "depthCurve",
            "dentalTravel",
            "glide",
            "lowerDepth",
            "chinDown",
            "chinBack",
        ],
    )
    return dict(
        setback=float(seat[1] * r),
        lift=float(seat[0] * r),
        initialGap=float(a.gap * r),
        spread=[k for k, e in intent.items() if e.spread],
        equilibrium=results,
        tissue=tissue.record(),
        anatomy=report,
    )
