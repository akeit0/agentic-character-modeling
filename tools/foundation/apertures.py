"""Draw the upper lash after the tear duct, with a continuous membrane at its root."""

import numpy as np


def paint_lids(model, root, loops, obs, style):
    from core.face import skindisk
    from core.face.lidpaint import foot, track
    from core.face.makeup import crease, tincture
    from core.mesh import smooth
    from core.reference import settings

    cfg = settings(root, "paint")
    eye = cfg["eye"]
    skin = model.meshes["Skin"]
    ink = model.meshes["Kohl"]
    bare, full = style["bare"], style["ink"]
    if not 0 < bare < full < 0.5:
        raise ValueError("Liner must begin between canthus and mid-lid")
    # Arc distance on the OPEN rim, stored with the moving material. The
    # shared first vertex cannot carry upper-lash ink into the lower wall.
    fields = track(skin, loops["eyes"], corners=True)
    eye["medial"] = []
    front = obs["front"]
    crease_path = obs["features"]["eye"].get("crease")
    # Keep local pigment separate from the shadow due to the folded lid.
    # The latter shortens on a blink and disappears on full extension.
    marks = []
    arc = None
    if crease_path and "crease" in eye:
        points = (np.asarray(crease_path) - front["origin"]) / front["scale"]
        if eye["crease"].get("curve") == "quadratic":
            arc = np.polynomial.Polynomial.fit(*points.T, 2)
        else:
            marks = crease(skin, fields, points, eye["crease"])
    for group in ("upper", "lower", "temporal"):
        for pen in eye[group]:
            for knot in pen["path"]:
                fade = (
                    1
                    if group == "temporal"
                    else smooth(*style["fade"], np.array(knot[0]))
                )
                knot[3] *= float(fade) * style["edgeTint"]

    upper, lower = skin.p[loops["mouth"]]
    # Each texel inherits the distance to the closest point on the lip
    # seam. Do not project a frontal dot onto the turning mouth corners.
    ts, ds = foot(skin.p, upper)
    tb, db = foot(skin.p, lower)
    longitudinal = np.where(ds <= db, ts, tb)
    distance = np.minimum(ds, db)
    cold = tincture(cfg, upper, obs["features"], front, skin)
    size = max(1536, model.images["Paint"].shape[0] if "Paint" in model.images else 0)
    coords = np.c_[skin.p[:, [1, 0, 2]], fields, longitudinal, distance]
    base = np.array(cfg["skin"]["base"], float)
    half = np.ptp(upper[:, 0]) * 0.5

    def paint(y, x, z, *channels):
        from core.mesh import blend, gaussian

        color = cold(y, x, z, *channels[:-2])
        t, d = channels[-2:]
        edge = abs(2 * t - 1)
        # Replace the inherited closed-mouth stroke across its full
        # support, including the halo outside the two commissures.
        a = abs(x) / half
        v = (y - np.interp(x, *upper[:, :2].T)) / half
        region = smooth(1.45, 1.19, a) * smooth(0.66, 0.47, abs(v))
        local = blend(base, style["lipSoft"], 0.16 * gaussian(d, 1.6))
        tone = (0.21 + 0.39 * smooth(0.14, 0.86, edge)) * gaussian(
            d, 0.45 + 0.18 * edge
        )
        local = blend(local, style["lipTone"], tone)
        shine = gaussian(edge, 0.21) * gaussian(v - 0.155, 0.054)
        local = blend(local, [255, 244, 223], shine * 0.42)
        return blend(color, local, region)

    def response(y, x, z, hi, top, lo, bottom, *channels):
        from core.face.lidpaint import strokes
        from core.mesh import gaussian

        t, d = channels[-2:]
        lid = np.zeros_like(top)

        def stroke(color, w):
            np.maximum(
                lid, w * (0.34 if color == eye["crease"]["halo"] else 1.0), out=lid
            )

        strokes(hi, top, marks, stroke)
        lid *= (
            smooth(-0.91, 0.91, abs(bottom) - abs(top))
            * smooth(0.04, 0.23, hi)
            * smooth(0.97, 0.82, hi)
        )
        if arc is not None:
            # Sample in neutral XY, then store in skin UV. The stroke stays
            # attached through a blink without inheriting the polygonal rim.
            u = abs(x)
            sigma = eye["crease"]["width"]
            distance = (y - arc(u)) / np.hypot(1, arc.deriv()(u))
            fade = smooth(0, 0.26, (u - arc.domain[0]) / np.ptp(arc.domain))
            fade *= smooth(0, 0.26, (arc.domain[1] - u) / np.ptp(arc.domain))
            lid = fade * (
                gaussian(distance, sigma) * 0.86
                + gaussian(distance, 2.6 * sigma) * 0.14
            )
            lid *= smooth(0, 80, z)
        root = gaussian(top - 1.6, 2.6) * smooth(0.05, 0.29, hi) * smooth(1.0, 0.84, hi)
        lip = gaussian(d, 0.64) * (0.23 + 0.77 * smooth(0.13, 0.84, abs(2 * t - 1)))
        return np.c_[lid, root, lip] * 255

    model.images["Paint"] = skindisk.bake(skin, coords, paint, size=size, base=base)
    model.images["MobilePigment"] = skindisk.bake(
        skin, coords, response, size=size, base=(0, 0, 0)
    )
    # The contact wall and recess carry their own depth cue. Keep the
    # sclera's stationary radial colour separate from the moving penumbra.
    white = model.meshes["Sclera"]
    white.rgb = np.asarray(eye["white"]) + (white.rgb - eye["white"]) * style["sclera"]
    for side in "LR":
        model.meshes["Overhang" + side].attrs["opacity"] *= style["cast"]
    contact = model.meshes["Contact"]
    contact.rgb = 0.72 * contact.rgb + 0.28 * np.array(style["lipSoft"])

    report = []
    for j, ids in enumerate(loops["eyes"]):
        side = 1 - 2 * j
        p = skin.p[ids[0]]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        arc /= arc[-1]
        select = ink.p[:, 0] * side > 0
        pt = ink.p[select]
        # Both banks roll back. Projecting in the span direction preserves
        # station across the depth of the wall and through a blink.
        station = np.interp(side * pt[:, 0], side * p[:, 0], arc)
        weight = smooth(bare, full, station)[:, None]
        z = np.interp(side * pt[:, 0], side * p[:, 0], p[:, 2])
        inner = smooth(0, 8, z - pt[:, 2])[:, None]
        base = (1 - inner) * np.asarray(cfg["skin"]["base"]) + inner * np.asarray(
            eye["shadow"]
        )
        ink.rgb[select] = base + (ink.rgb[select] - base) * weight
        report.append(
            {"corner": p[0].tolist(), "bareVertices": int(np.sum(station <= bare))}
        )
    return report


def coordinate(model, rig, loops, style):
    """Set gaze from projected globe travel, then move all lid layers together."""
    profile = rig["profile"]
    parts = model.meshes
    skin = parts["Skin"]
    pivots = {key: point for key, _, point in rig["joints"]}
    report = {}
    for side, ids in zip("LR", loops["eyes"], strict=True):
        radius = np.linalg.norm(parts["Iris" + side].p[0] - pivots["Eye" + side])
        stroke = profile["gaze"][side]["stroke"]
        for j, dir in enumerate(("Up", "Down")):
            name = "Look" + dir + side
            move = abs(skin.morph[name][ids[0], 1]).max()
            distance = radius * stroke[j + 1]
            ratio = style["upperFollow"][j] * distance / move
            if not 0 < ratio <= 1:
                raise ValueError("Requested lid travel exceeds calibrated range")
            for mesh in parts.values():
                if name in mesh.morph:
                    mesh.morph[name] *= ratio
            report[name] = {
                "iris": float(distance),
                "lid": float(move * ratio),
                "initial": float(move),
            }
    # Actual width and height of the opening drive the contact ink,
    # including combinations of speech and expression.
    hi, lo = loops["mouth"]
    center = len(hi) // 2

    def aperture(p):
        return np.array([np.ptp(p[hi, 0]), p[lo[center], 1] - p[hi[center], 1]])

    start = aperture(skin.p)
    profile["lipOpening"] = {
        "rest": start.tolist(),
        "deltas": {
            key: (aperture(skin.p + d) - start).tolist()
            for key, d in skin.morph.items()
            if np.any(d[hi]) or np.any(d[lo])
        },
    }
    return report


def seat_optics(model, rig):
    """The complete globe must fit under every fully closed expression.

    Compute the permitted support depth once, including the triangles
    between lid vertices. Keep the iris, sclera, shadow and bone concentric.
    """
    from dataclasses import replace

    from core.expressions import mix
    from core.face.ocular import displaced
    from core.face.silhouette import Surface

    profile = rig["profile"]
    poses = [mix(profile, {}, {}, [1, 1], 0)]
    poses.extend(
        mix(profile, {k: 1}, {}, [0, 0], 0)
        for k, v in profile["expressions"].items()
        if v.get("Blink") == 1
    )
    skin = model.meshes["Skin"]
    lids = [Surface([replace(skin, p=displaced(skin, w)[0])]) for w in poses]
    centers = {k: p for k, _, p in rig["joints"] if k in ("EyeL", "EyeR")}
    retreat = 0.0
    for side, sign in [("L", 1), ("R", -1)]:
        c = centers["Eye" + side]
        radius = np.linalg.norm(model.meshes["Iris" + side].p - c, axis=1).max()
        p = model.meshes["Sclera"].p
        xy = p[sign * p[:, 0] > 0, :2]
        low, high = xy.min(0), xy.max(0)
        x, y = np.meshgrid(
            *(np.arange(a, b, 0.45) for a, b in zip(low, high, strict=True))
        )
        z = c[2] + np.sqrt(np.maximum(0, radius**2 - (x - c[0]) ** 2 - (y - c[1]) ** 2))
        for surface in lids:
            depth = surface.hit(x, y)
            if not np.isfinite(depth).all():
                raise ValueError("Open lid in a fully closed expression")
            retreat = max(retreat, float((z - depth).max()) + 0.004 * radius)
    shift = np.array([0, 0, -retreat])
    for k in ("IrisL", "IrisR", "OverhangL", "OverhangR", "Sclera"):
        model.meshes[k].p += shift
    for side in "LR":
        key = "pupil" + side
        model.marks[key] += shift
        profile["marks"][key] = model.marks[key].tolist()
    rig["joints"] = [
        (k, parent, p + shift if k in centers else p) for k, parent, p in rig["joints"]
    ]
    return retreat
