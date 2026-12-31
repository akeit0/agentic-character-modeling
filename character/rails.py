"""Projected trim curves from cross-sections of the calibrated reference.

Fit the two boundaries independently of the support surface. Unseen widths
use the guide as a prior, never a vote in the observation error.
"""

import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.ndimage import gaussian_filter1d, map_coordinates

from core.groom.fibre_contact import Support
from core.mesh import Mesh, course, split, unit


def spline(s, y, span, weights=None):
    # In physical coordinates, so changing the number of guide points
    # does not change the smoothing length.
    return make_smoothing_spline(s, y, w=weights, lam=span**4 / np.mean(np.diff(s)))(s)


def sample(image, points):
    return map_coordinates(
        image, np.moveaxis(points[..., ::-1], -1, 0), order=1, mode="nearest"
    )


def trace(gray, spec):
    a = np.asarray(spec["guide"], float)
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or len(a) < 2
        or not np.isfinite(a).all()
        or min(a[:, 2]) <= 0
    ):
        raise ValueError("guide rows must be [u,v,full pixel width,z]")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1))]
    if min(np.diff(d)) <= 0:
        raise ValueError("Duplicate guide station")
    s = np.linspace(0, d[-1], max(15, int(d[-1] + 1)))
    x, y, width, z = CubicSpline(d, a, bc_type="natural")(s).T
    p = np.c_[x, y]
    normal = unit(np.gradient(p, axis=0))[:, ::-1] * [-1, 1]
    search = spec.get("search", 0.26)
    scale = spec.get("smooth", float(np.median(width) * 0.45))
    targets = []
    hits = []
    fit = []
    for side in (-1, 1):
        near = np.linspace(0.5 - search, 0.5 + search, 41)
        rays = side * near[None, :, None] * width[:, None, None] * normal[:, None]
        pts = p[:, None] + rays
        arm = side * normal[:, None] * np.clip(width[:, None, None] * 0.052, 1, 2.2)
        contrast = sample(gray, pts + arm) - sample(gray, pts - arm)
        polarity = spec.get("polarity", 1)
        strength = abs(contrast) if not polarity else contrast * polarity
        score = (
            gaussian_filter1d(strength, 1, axis=1) - 24 * ((near - 0.5) / search) ** 2
        )
        i = score.argmax(1)
        strength = strength[np.arange(len(s)), i]
        observed = near[i] * width
        ok = strength >= spec.get("threshold", 24)
        for start, end in spec.get("hidden", []):
            ok &= ~((s / d[-1] >= start) & (s / d[-1] <= end))
        weight = np.where(ok, 1.0, 0.12)
        shift = spline(s, np.where(ok, observed, 0.5 * width), scale, weight)
        targets.append(p + normal * side * observed[:, None])
        hits.append(ok)
        fit.append(p + normal * side * shift[:, None])
    targets = np.stack(targets, 1)
    ok = np.stack(hits, 1)
    left, right = fit
    c = (left + right) / 2
    cent = np.stack([spline(s, v, scale * 0.83) for v in c.T], axis=1)
    norm = unit(np.gradient(cent, axis=0))[:, ::-1] * [-1, 1]
    w = np.linalg.norm(left - right, axis=1) / 2
    curvature = np.gradient(np.unwrap(np.arctan2(norm[:, 1], norm[:, 0])), s)
    if np.any(w * abs(curvature) > 0.91):
        raise ValueError("Folded offset on " + spec["id"])
    pred = (
        cent[:, None]
        + norm[:, None] * w[:, None, None] * np.array([-1.0, 1.0])[None, :, None]
    )
    err = np.linalg.norm(pred - targets, axis=2)[ok]
    if not len(err):
        raise ValueError("No edge evidence for " + spec["id"])
    # Use the same subset of raw edge observations to check the exported rings.
    take = np.unique(np.r_[np.arange(0, len(s), 2), len(s) - 1])
    return dict(
        xy=cent[take].tolist(),
        width=w[take].tolist(),
        z=spline(s, z, scale)[take].tolist(),
        targets=targets[take].round(3).tolist(),
        observed=ok[take].tolist(),
        summary=dict(
            samples=len(err),
            coverage=round(float(ok.mean()), 3),
            meanPx=round(float(err.mean()), 3),
            p95Px=round(float(np.quantile(err, 0.95)), 3),
            minRadiusPx=round(float(1 / max(abs(curvature).max(), 1e-7)), 2),
        ),
    )


def solve(image, book, recipe, dest):
    from PIL import ImageDraw

    gray = np.asarray(image.convert("L"), float)
    board = image.convert("RGB").copy()
    d = ImageDraw.Draw(board)
    origin = book["origin"]
    scale = book["scale"]
    report = {}
    for layer in recipe.get("parts", []):
        for g in layer["geometry"]:
            if "rail" not in g:
                continue
            spec = g["rail"]
            id = spec["id"]
            if id in report:
                raise ValueError("Duplicate curve " + id)
            fit = trace(gray, spec)
            report[id] = fit["summary"]
            fit.update(origin=origin, scale=scale)
            spec["fit"] = fit
            pts = np.asarray(fit["targets"])
            for marks in pts[np.asarray(fit["observed"])]:
                d.point(tuple(marks), fill="#ff5138")
            line = np.asarray(fit["xy"])
            w = np.asarray(fit["width"])
            n = unit(np.gradient(line, axis=0))[:, ::-1] * [-1, 1]
            for sign in (-1, 1):
                d.line(
                    list(map(tuple, line + sign * n * w[:, None])),
                    fill="#009e95",
                    width=1,
                )
    gaps = []
    for guide in recipe.get("clearances", []):
        a = np.asarray(guide["guide"], float)
        y = np.arange(int(a[0, 0]), int(a[-1, 0]) + 1)
        seed = np.interp(y, *a.T[0:2])
        rows = []
        for v, x in zip(y, seed):
            mask = gray[v] >= guide.get("light", 225)
            starts = np.flatnonzero(np.diff(np.r_[False, mask].astype(int)) == 1)
            ends = np.flatnonzero(np.diff(np.r_[mask, False].astype(int)) == -1) + 1
            candidates = [
                (u, t)
                for u, t in zip(starts, ends)
                if 2 <= t - u <= guide.get("maxWidth", 36) and u - 2 <= x <= t + 2
            ]
            if not candidates:
                continue
            l, r = min(candidates, key=lambda v: abs((v[0] + v[1]) / 2 - x))
            rows.append([int(v), int(l), int(r)])
            d.line((l, int(v), r, int(v)), fill="#ffb045")
        if len(rows) < 6:
            raise ValueError("Unresolved negative space " + guide["id"])
        gaps.append(
            dict(
                id=guide["id"],
                toward=guide["toward"],
                side=guide["side"],
                rows=rows,
                scale=scale,
                origin=origin,
            )
        )
    if report or gaps:
        board.save(dest / "curves.png")
        book["curves"] = report
        recipe["clearances"] = gaps


def drape(model, spec, points, s):
    # Sample the width, then bridge concavities under tension. Only
    # depth may change; both measured image edges remain constrained.
    surface = model.meshes[spec["on"]]
    support = Support([(surface.p, surface.f)])
    base = np.c_[points.reshape(-1, 2), np.zeros(points.size // 2)]
    depth = support.depth(base, np.array([0.0, 0.0, 1.0])).reshape(points.shape[:2])
    for j, row in enumerate(depth.T):
        good = np.isfinite(row)
        if good.sum() < 0.5 * len(s):
            raise ValueError("Insufficient support: " + spec["id"])
        row[~good] = np.interp(s[~good], s[good], row[good])

    # Project a taut lengthwise path through the convex envelope. A
    # finite bending length allows it to return to the body after an obstacle.
    def tension(z):
        slope = spec.get("slope", 1.4)
        a = np.maximum.accumulate(z + s * slope) - s * slope
        b = np.maximum.accumulate((z - s * slope)[::-1])[::-1] + s * slope
        return gaussian_filter1d(
            np.maximum(a, b),
            max(1, spec.get("tension", 7) / np.mean(np.diff(s))),
            mode="nearest",
        )

    z = np.array([tension(col) for col in depth.T]).T
    z = gaussian_filter1d(z, 1.35, axis=1, mode="nearest")
    return (
        z
        + np.max(np.maximum(depth - z, 0), axis=1).clip(0, 3)[:, None]
        + spec.get("lift", 3)
    )


def build(model, item, color):
    spec = item["rail"]
    fit = spec["fit"]
    scale = fit["scale"]
    p = (np.array(fit["xy"]) - fit["origin"]) / scale
    s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    w = np.array(fit["width"]) / scale
    normal = unit(np.gradient(p, axis=0))[:, ::-1] * [-1, 1]
    # A rounded section with exact extrema in the projection plane.
    n = 24
    theta = 2 * np.pi * np.arange(n) / n
    u = np.cos(theta)
    v = np.sin(theta)
    across = np.linspace(-1, 1, 11)
    if spec.get("on"):
        probe = p[:, None] + (w[:, None] * normal)[:, None] * across[None, :, None]
        z = drape(model, spec, probe, s)
        center = z[:, len(across) // 2]
        base = np.array([np.interp(u, across, row) for row in z])
        base = gaussian_filter1d(base, 1.6, axis=0)
    else:
        center = np.array(fit["z"])
        base = center[:, None]
    xy = p[:, None] + (w[:, None] * normal)[:, None] * u[None, :, None]
    h = spec["depth"]
    zz = base + v[None, :] * h
    rings = np.concatenate([xy, zz[..., None]], axis=2)
    mid = rings.mean(1)
    lead = 0
    if "returnPath" in spec:
        # Transport the existing end section around the support. There is no
        # second cap at the measured/hidden boundary.
        from scipy.spatial.transform import Rotation

        route = np.vstack([mid[0], spec["returnPath"]])
        dist = np.r_[0, np.linalg.norm(np.diff(route, axis=0), axis=1).cumsum()]
        tangent = unit(mid[0] - mid[min(6, len(mid) - 1)])
        curve = CubicSpline(dist, route, bc_type=((1, tangent), "natural"))
        t = np.linspace(0, dist[-1], int(dist[-1] / 2) + 3)
        spine = curve(t)
        if "returnNeck" in spec:
            from core.mesh import smooth

            neck = model.meshes[spec["on"]]
            support = Support([(neck.p,neck.f)])
            center = np.c_[np.zeros(len(t)),spine[:,1],np.full(len(t),spec["returnNeck"])]
            direction = unit(spine-center)
            hits = support.scene.run((center+direction*1450).astype("f"),(-direction).astype("f"),query="DISTANCE")
            if not np.all((hits>0)&(hits<1450)):
                raise ValueError("Missing neck support")
            surface=center+direction*(gaussian_filter1d(1450-hits,1.5)+spec.get("lift",h))[:,None]
            spine+=(surface-spine)*smooth(0,30,t)[:,None]
        if "returnAround" in spec:
            from core.mesh import smooth

            # Carry the guide around the actual shoulder, through the back.
            # A forward projection would select the chest on both sides.
            cy, cz = spec["returnAround"]
            surface = model.meshes[spec["on"]]
            support = Support([(surface.p, surface.f)])
            center = np.c_[spine[:, 0], np.full(len(t), cy), np.full(len(t), cz)]
            direction = unit(spine - center)
            dist = support.scene.run(
                (center + direction * 1450).astype("f"),
                (-direction).astype("f"),
                query="DISTANCE",
            )
            if not np.all((dist > 0) & (dist < 1450)):
                raise ValueError("No return support on " + spec["id"])
            height = gaussian_filter1d(1450 - dist, 1.5, mode="nearest")
            surface = center + direction * (height + spec.get("lift", h))[:, None]
            weight = smooth(0, 35, t)[:, None]
            spine += (surface - spine) * weight
        key = unit(np.gradient(spine, axis=0))
        key[0] = tangent
        delta = rings[0] - mid[0]
        continuation = []
        for prev, now, x in zip(key, key[1:], spine[1:]):
            vec = np.cross(prev, now)
            angle = np.arctan2(np.linalg.norm(vec), prev @ now)
            delta = Rotation.from_rotvec(
                vec * angle / max(1e-9, np.linalg.norm(vec))
            ).apply(delta)
            continuation.append(x + delta)
        lead = len(continuation)
        rings = np.concatenate([continuation[::-1], rings])
        mid = rings.mean(1)
    points = np.vstack([mid[0], rings.reshape(-1, 3), mid[-1]])
    q, t = course([0] + [n] * len(rings) + [0], cut=False)
    f = np.vstack([split(points, q, ()), t])
    if np.sum(points[f[:, 0]] * np.cross(points[f[:, 1]], points[f[:, 2]])) > 0:
        f = np.vstack([split(points, q[:, ::-1], ()), t[:, ::-1]])
    stops = np.asarray(spec.get("colors", [[-1, 0.72], [0, 1], [1, 0.72]]))
    dye = np.interp(u, stops[:, 0], stops[:, 1])
    albedo = np.r_[1.0, np.tile(dye, len(rings)), 1.0]
    mesh = Mesh(points, f, np.clip(color * albedo[:, None], 0, 255), pairs=len(q))
    mesh.rail = np.arange(n * len(p)).reshape(-1, n)[:, [n // 2, 0]] + 1 + lead * n
    return mesh


def conform(groups, gaps, flow_length=0):
    """A shared transverse section coordinate for the full hair fan."""
    from core.mesh import smooth

    from .fitting import cross

    meshes = [m for group in groups.values() for m in group]
    if not gaps:
        return
    f = np.vstack(
        [m.f + i for i, m in zip(np.cumsum([0] + [len(m.p) for m in meshes]), meshes)]
    )
    p = np.vstack([m.p for m in meshes])
    for gap in gaps:
        sign = gap["side"]
        rows = np.asarray(gap["rows"])
        scale = gap["scale"]
        cx, cy = gap["origin"]
        y = (rows[:, 0] - cy) / scale
        boundary = sign * (rows[:, 1 if sign > 0 else 2] - cx) / scale
        envelope = np.array([(sign * q[:, 0]).max() for q in cross(p, f, 1, y)])
        correction = spline(y, boundary - envelope, 10.0)
        if abs(correction).max() > 0.14 * min(boundary):
            raise ValueError("Clearance incompatible with scalp")
        if flow_length:
            # Ease the shared lateral envelope into and out of its
            # measured span. Continue the slope at the last observation.
            domain = np.arange(np.floor(y.min() - 70), np.ceil(y.max() + 78) + 1)
            window = smooth(y.min() - 70, y.min(), domain) * smooth(
                y.max() + 78, y.max(), domain
            )
            profile = spline(
                domain, np.interp(domain, y, correction) * window, 0.21 * flow_length
            )
        for m in meshes:
            x, v, z = m.p.T
            if flow_length:
                scale = smooth(0.55, 0.99, sign * x / np.interp(v, y, envelope))
                m.p[:, 0] += (
                    sign * scale * np.interp(v, domain, profile, left=0, right=0)
                )
                m.n = None
                continue
            factor = smooth(y.min() - 70, y.min(), v) * smooth(y.max() + 78, y.max(), v)
            factor *= smooth(0.33, 0.95, sign * x / np.interp(v, y, envelope))
            m.p[:, 0] += sign * factor * np.interp(v, y, correction)
            m.n = None


def check(parts, r):
    from .fitting import cross

    result = {}
    for id, entry in r.get("rails", {}).items():
        a = parts[entry["name"]].p[np.array(entry["ids"]), :2]
        xy = a * entry["scale"] + entry["origin"]
        mask = np.array(entry["observed"])
        err = np.linalg.norm(xy - np.array(entry["targets"]), axis=2)[mask]
        result[id] = dict(
            coverage=float(mask.mean()),
            observed=int(mask.sum()),
            meanPx=float(err.mean()),
            p95Px=float(np.percentile(err, 95)),
            maxPx=float(err.max()),
        )
    for gap in r.get("clearances", []):
        sign = gap["side"]
        cx, cy = gap["origin"]
        s = gap["scale"]
        rows = np.array(gap["rows"])
        levels = (rows[:, 0] - cy) / s
        hair = [parts[n] for n in r["roots"]]
        p = np.vstack([m.p for m in hair])
        f = np.vstack(
            [m.f + i for i, m in zip(np.cumsum([0] + [len(m.p) for m in hair]), hair)]
        )
        left = np.array([(q[:, 0] * sign).max() for q in cross(p, f, 1, levels)])
        right = np.full(len(levels), np.inf)
        for k in gap["toward"]:
            record = r["rails"][k]
            x = parts[record["name"]].p[np.array(record["ids"])]
            # Recover both edges, choosing the one facing the hair.
            for edge in x.transpose(1, 0, 2):
                for a, b in zip(edge, edge[1:]):
                    use = (levels >= min(a[1], b[1])) & (levels <= max(a[1], b[1]))
                    if use.any() and abs(b[1] - a[1]) > 1e-7:
                        q = a[0] + (b[0] - a[0]) * (levels[use] - a[1]) / (b[1] - a[1])
                        right[use] = np.minimum(right[use], sign * q)
        if not np.isfinite(right).all():
            raise ValueError("No facing boundary for " + gap["id"])
        wanted = rows[:, 2] - rows[:, 1]
        actual = (right - left) * s
        delta = np.abs(wanted - actual)
        result[gap["id"]] = dict(
            samples=len(rows),
            meanPx=float(delta.mean()),
            p95Px=float(np.percentile(delta, 95)),
            closedRows=int(np.sum(actual <= 0)),
            widths=np.c_[rows[:, 0], wanted, actual].round(2).tolist(),
        )
    return result


def motion(parts, r):
    """Measure attachment of the lower stroke during closure, including half."""
    from copy import copy

    from core.expressions import mix
    from core.face.ocular import displaced

    from .eye_rig import banks

    out = {}
    if not r.get("lashCurves"):
        return out
    eyes = r["eyeContours"]
    lower = iter(r["lashCurves"][2:])
    for side, sign in (("left", -1), ("right", 1)):
        if "lowerInk" not in eyes[side]:
            continue
        ids = np.array(next(lower))
        results = {}
        for value in (0, 0.25, 0.5, 0.75, 1):
            w = mix(r, {}, {}, [value, value], 0)
            skin = copy(parts["Skin"])
            skin.p = displaced(skin, w)[0]
            hi, lo = banks(skin, sign)
            stroke = displaced(parts["Lashes"], w)[0][ids]
            mid = stroke.mean(1)
            x = mid[:, 0] * sign
            # Cover all stations, including the tip. A closed lower ink
            # may nest in the upper stroke instead of following the skin.
            edge = stroke[:, :, 1].max(1)
            gap = np.interp(x, lo[:, 0], lo[:, 1]) - edge
            if value >= 0.75:
                top = displaced(parts["Lashes"], w)[0][r["lashCurves"][int(sign > 0)]]
                nest = np.interp(x, sign * top[:, 0, 0], top[:, :, 1].min(1)) - edge
                gap = np.minimum(gap, nest)
            results[str(value)] = round(
                float(np.maximum(0, gap).max() * eyes["scale"]), 3
            )
        out[side] = results
    return out


def lashes(parts, r):
    """Re-read both the main strokes and the independent tips, including endpoints."""
    from core.expressions import mix
    from core.face.ocular import displaced

    from .section_fit import reversal

    if not r.get("lashCurves"):
        return {}
    eye = r["eyeContours"]
    scale = eye["scale"]
    lashes = parts["Lashes"]
    lower = iter(r["lashCurves"][2:])
    poses = [
        displaced(lashes, mix(r, {}, {}, [v, v], 0))[0] for v in (0, 0.25, 0.5, 0.75, 1)
    ]
    results = {}
    for name, sign in (("left", -1), ("right", 1)):
        spec = eye[name]
        fibres = [q for q in r.get("lashFibres", []) if q["side"] == name]
        tip = root = 0.0
        for q in fibres:
            target = q["target"]
            tip = max(tip, np.linalg.norm(lashes.p[q["end"], :2] - target) * scale)
            for p in poses:
                delta = p[q["start"]] - np.asarray(q["weights"]) @ p[q["anchors"]]
                root = max(root, np.linalg.norm(delta) * scale)
        item = results[name] = dict(
            observed=len(spec["fibres"]) if "fibres" in spec else None,
            upper=sum(q["bank"] == "upper" for q in fibres),
            lower=sum(q["bank"] == "lower" for q in fibres),
            tipMaxPx=float(tip),
            rootMaxPx=float(root),
        )
        if "lowerInk" in spec:
            strip = np.asarray(next(lower))
            center = lashes.p[strip].mean(1)[:, :2] * [sign, 1]
            left, right = spec["lid"][0][0], spec["lid"][-1][0]
            item["overrunPx"] = (
                max(
                    0.0,
                    float(np.max(center[:, 0]) - right),
                    float(left - np.min(center[:, 0])),
                )
                * scale
            )
            item["reentryPx"] = round(reversal(center) * scale, 4)
            item["reversedStations"] = max(
                int((np.diff(p[strip[:, 0], 0] * sign) <= 0).sum()) for p in poses
            )
    return results


def report(folder, parts, r):
    """Same projections in the agent's shape pass and in the reopened export."""
    import json

    from .eye_report import measure
    from .section_fit import audit

    curves = check(parts, r)
    samples = {}
    eye = measure(parts, r["eyeContours"]) if "eyeContours" in r else {}
    info = dict(
        silhouettes=audit(parts, r.get("silhouettes", {}), samples),
        eyeFit=eye,
        curves=curves,
        lowerLashInsetPx=motion(parts, r),
        lashFit=lashes(parts, r),
        unobserved=[key for key, v in curves.items() if v.get("coverage", 1) < 0.8],
        blockedGaps=[key for key, v in curves.items() if v.get("closedRows", 0)],
    )
    if samples:
        (folder / "front-residuals.json").write_text(
            json.dumps(dict(source=r.get("design"), arcs=samples), allow_nan=False), encoding="utf8")
    (folder / "shape.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info
