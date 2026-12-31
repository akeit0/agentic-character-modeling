"""Trace complete silhouettes and transport sections in the calibrated plane."""

import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import lsq_linear

from core.face.mandibular import basis
from core.mesh import smooth


def polar(p, center, axes):
    x, y = ((np.asarray(p) - center) * axes).T
    return np.arctan2(x, y), np.hypot(x, y)


def directions(angle, axes):
    return np.column_stack([np.sin(angle), np.cos(angle)]) * axes


def angles(p, center, axes):
    a, r = polar(p, center, axes)
    if len(a) < 3 or not np.isfinite(p).all() or min(r) < 1 or np.any(np.diff(a) <= 0):
        raise ValueError("Outline stations must advance around their centre")
    return a, r


def radii(p, f, center, axes, a, valid=None):
    """Intersect projected triangle edges, including points between vertices."""
    if valid is not None:
        f = f[valid[f].all(1)]
    edge = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    ab = (p[:, :2] - center)[edge]
    out = np.full(len(a), -np.inf)
    u, v = ab.transpose(1, 0, 2)
    # Only edges crossing a ray can contribute to that angle.
    x0, x1 = polar(u, [0, 0], axes)[0], polar(v, [0, 0], axes)[0]
    low, high = np.minimum(x0, x1), np.maximum(x0, x1)
    for j, n in enumerate(directions(a, axes)):
        ok = (low - 1.0e-8 <= a[j]) & (a[j] <= high + 1.0e-8) & (high - low < np.pi)
        if not ok.any():
            continue
        m = np.array([n[1], -n[0]])
        s = u[ok] @ m
        t = v[ok] @ m
        w = abs(s) / np.maximum(abs(s) + abs(t), 1e-12)
        out[j] = max((1 - w) * (u[ok] @ n) + w * (v[ok] @ n))
    return out


def fair(s, y, width, w=None):
    return make_smoothing_spline(s, y, w=w, lam=width**4 / np.mean(np.diff(s)))(s)


def jaw_arc(points, axis, height, width, weights, fit_height=False):
    # Nonnegative integrated curvature on either side and one tangent at
    # the apex. No joins between independent cheek, chin and neck splines.
    x = points[:, 0] - axis
    knots = np.arange(0, np.max(abs(x)) + width, width)
    K = basis(abs(x), knots)
    A = np.column_stack([K * (x < 0)[:, None], K * (x >= 0)[:, None]])
    penalty = np.diff(np.eye(len(knots)), axis=0)
    from scipy.linalg import block_diag

    Q = block_diag(penalty, penalty)
    # The leading coefficient sets the tip radius, independently of the cheek.
    Q = np.delete(Q, [0, len(knots) - 1], 0)
    w = np.sqrt(weights)
    system = np.vstack([A * w[:, None], 2 * width * Q])
    rhs = np.r_[(height - points[:, 1]) * w, np.zeros(len(Q))]
    if fit_height:
        # Chin in the calibration sets global scale. The visible edge of
        # a thick outline can be displaced from that landmark.
        system = np.c_[system, np.r_[-w, np.zeros(len(Q))]]
        system = np.vstack([system, np.r_[np.zeros(A.shape[1]), 1.0]])
        rhs = np.r_[rhs, 0.0]
        solution = lsq_linear(
            system, rhs, bounds=(np.r_[np.zeros(A.shape[1]), -np.inf], np.inf)
        ).x
        height += solution[-1]
        slope = solution[:-1]
    else:
        slope = lsq_linear(system, rhs, bounds=(0, np.inf)).x
    return np.c_[points[:, 0], height - A @ slope]


def scan(image, book, guides, dest):
    from PIL import ImageDraw

    if not guides:
        return {}
    data = np.asarray(image.convert("RGB"), float)
    scale = book["scale"]
    origin = np.array(book["origin"])
    pic = image.convert("RGB").copy()
    draw = ImageDraw.Draw(pic)
    out = {}
    for key, g in guides.items():
        jaw = key == "jaw"
        if key not in ("jaw", "left", "right"):
            raise ValueError("Unknown body arc " + key)
        axes = [-1 if key == "left" else 1, 1 if jaw else -1]
        center = np.array(g["center"], float)
        u = np.array(g["guide"], float)
        a, r = angles(u, center, axes)
        n = max(15, int(np.ptp(a) * r.mean()))
        t = np.linspace(a[0], a[-1], n)
        ray = directions(t, axes)
        prior = CubicSpline(a, r, bc_type="natural")(t)
        s = (t - t[0]) * r.mean()
        span = float(g.get("range", 12))
        if not np.isfinite(span) or span < 2 or span > min(data.shape[:2]) / 2:
            raise ValueError("Invalid outline search range")
        offset = np.arange(-span, span + 0.1, 0.5)
        v = center + ray[:, None, :] * (prior[:, None] + offset)[..., None]
        px = np.moveaxis(v[..., ::-1], -1, 0)
        # Track cheek pigment through the edge toward hair/neck, or the
        # line between the upper arm and the bright background.
        channel = g.get("channel", 0 if jaw else 1)
        sign = g.get("polarity", 1 if jaw else -1)
        if channel not in (0, 1, 2) or sign not in (-1, 1):
            raise ValueError("Choose RGB channel 0..2 and polarity -1 or 1")
        f = map_coordinates(data[:, :, channel], px, order=1, mode="nearest")
        f = gaussian_filter1d(f, 0.8, axis=1)
        strength = (np.roll(f, 3, 1) - np.roll(f, -3, 1)) * sign
        visible = np.ones(n, bool)
        for start, end in g.get("hidden", []):
            if not 0 <= start < end <= 1:
                raise ValueError("Invalid excluded arc interval")
            visible &= (s / s[-1] < start) | (s / s[-1] > end)
        strength[~visible] = 0
        strength[:, :3] = strength[:, -3:] = -1.0e6
        # Follow one continuous edge. A stronger isolated ear or strap
        # boundary must not capture the next ray of a cheek or shoulder.
        scores = np.minimum(strength, 74) - 28 * (offset / span) ** 2
        prev = scores[0]
        cost = 55 * (offset[:, None] - offset[None, :]) ** 2
        links = []
        for scores_i in scores[1:]:
            value = prev[:, None] - cost
            links.append(value.argmax(0))
            prev = scores_i + np.max(value, axis=0)
        ids = [int(prev.argmax())]
        for row in reversed(links):
            ids.append(row[ids[-1]])
        ids = np.array(ids[::-1])
        evidence = strength[np.arange(n), ids]
        ok = visible & (evidence > g.get("threshold", 23))
        detected = ok.copy()
        # Estimate the peak inside a half-pixel cell, without adding a
        # hand-selected offset to any one contour.
        prev, next_ = strength[np.arange(n), ids - 1], strength[np.arange(n), ids + 1]
        denom = 2 * evidence - prev - next_
        shift = np.divide(
            0.25 * (next_ - prev), denom, out=np.zeros(n), where=denom > 0
        )
        measured = prior + offset[ids] + shift.clip(-0.25, 0.25)
        # Reject isolated shifts to another feature.
        from scipy.ndimage import median_filter

        ok &= abs(measured - median_filter(measured, size=9, mode="nearest")) < 3.5
        if ok.mean() < 0.45:
            raise ValueError("No continuous edge evidence for " + key)
        weights = np.where(ok, 1.0, 0.05)
        raw = center + ray * measured[:, None]
        fit = fair(
            s, np.where(ok, measured, prior), g.get("smooth", 6 * scale), weights
        )
        target = center + ray * fit[:, None]
        if jaw:
            # Smooth under the convex constraint without flattening the
            # tip by pre-smoothing the same measurements twice.
            observed = np.where(ok[:, None], raw, target)
            # At a measured hand-off to an occluder there are no samples
            # beyond the end. Give verified landmarks their own weight.
            if g.get("registeredEnds"):
                if not ok[[0, -1]].all():
                    raise ValueError("Cannot anchor a hidden jaw endpoint")
                weights[[0, -1]] *= 3
            fit = jaw_arc(
                observed, center[0], book["chin"], 8 * scale, weights, fit_height=True
            )
            idx = np.argsort(fit[:, 0])
            target[:, 1] = np.interp(target[:, 0], fit[idx, 0], fit[idx, 1])
            if g.get("registeredEnds"):
                # Preserve the original rays all the way to the endpoints.
                # Clamping x at the last sample loses the very first tangent.
                from scipy.interpolate import PchipInterpolator

                phi, dist = angles(fit[idx], center, axes)
                target = center + ray * PchipInterpolator(phi, dist)(t)[:, None]
        theta, radius = angles(target, center, axes)
        draw.line(list(map(tuple, target)), fill="#008e90", width=2)
        for xy in raw[ok][::3]:
            draw.point(tuple(xy), fill="#f4381f")
        for xy in target[~ok]:
            draw.point(tuple(xy), fill="#ffd35c")
        out[key] = dict(
            center=((center - origin) / scale).tolist(),
            axes=axes,
            scale=scale,
            angles=theta.tolist(),
            radius=(radius / scale).tolist(),
            rays=t.tolist(),
            raw=(measured / scale).tolist(),
            valid=ok.tolist(),
            status=np.select(
                [~visible, ~detected, ~ok],
                ["hidden", "weak", "outlier"],
                default="observed",
            ).tolist(),
            origin=origin.tolist(),
            continuation=g.get("continuation"),
        )
    pic.save(dest / "silhouettes.png")
    return out


def mandible(p):
    # The forward cheek extends to the sides, where the chin depth would
    # remove the very boundary being measured. The throat returns centrally.
    return (p[:, 2] > 86 - 103 * smooth(36, 80, abs(p[:, 0]))) & (p[:, 1] < 435)


def ear_clearance(bridge, levels, guide, sign, visibility):
    """One-sided bounds on a hidden cheek from visible ear in the same view.

    Preserve both end positions and tangents. Two broad bending modes
    cannot trace individual hair notches. Retain any infeasible deficit.
    """
    from numpy.polynomial import Polynomial
    from scipy.optimize import minimize

    v, left, right = np.array(guide["bands"]).T
    x0, y0 = visibility["origin"]
    scale = visibility["scale"]
    heights = (v - y0) / scale
    # A covered pixel represents an interval, including its inner half.
    edge = (sign * ((right if sign < 0 else left) - x0) - 0.5) / scale
    a, b = bridge.x
    use = (heights > a) & (heights < b)
    if not use.any():
        raise ValueError("Ear window outside cheek continuation")
    levels2 = heights[use]
    baseline = bridge(levels2) - edge[use]
    t = Polynomial([0.0, 1.0])
    phi = 16 * t**2 * (1 - t) ** 2

    def modes(h, deriv=0):
        return np.column_stack(
            [
                f.deriv(deriv)((h - a) / (b - a)) / (b - a) ** deriv
                for f in (phi, phi * (2 * t - 1))
            ]
        )

    U = modes(levels2)
    D = modes(levels, 2)

    def objective(x):
        short = np.maximum(0, baseline - U @ x)
        return short @ short + 0.025 * x @ x

    # A registration never gets to introduce a new reverse bend.
    lower = np.minimum(0.0, bridge(levels, 2))
    bound = 0.05 * float(bridge(a))
    solution = minimize(
        objective,
        [0.0, 0.0],
        method="SLSQP",
        bounds=[(0, bound), (-bound, bound)],
        constraints=[{"type": "ineq", "fun": lambda x: 100 * (D @ x - lower)}],
    )
    if not solution.success:
        raise ValueError("Cannot fit smooth temple with ear visibility bounds")
    return bridge(levels) - modes(levels) @ solution.x


def continue_cheek(skin, chart, visibility=None):
    """Join the last observed cheeks to the unposed temples with matched slopes."""
    from scipy.interpolate import CubicHermiteSpline

    from .fitting import cross

    a = np.asarray(chart["angles"])
    r = np.asarray(chart["radius"])
    center, axes = chart["center"], chart["axes"]
    xy = center + directions(a, axes) * r[:, None]
    pieces = []
    for sign, points in [(-1, xy), (1, xy[::-1])]:
        # Measure the position and tangent from the actual temple of this base.
        h = np.arange(190.0, 223.0)
        edge = [
            max(sign * u[:, 0]) for u in cross(skin.p, skin.f, 1, h, mandible(skin.p))
        ]
        x0 = np.polyfit(h - 206, edge, 2)
        x, y = points[0]
        if y < 255 or sign * x < 60:
            raise ValueError("No occluded cheek interval or visible cheek endpoint")
        start = points[(points[:, 1] < y + 14) & (sign * points[:, 0] > 0)]
        slope = np.polyfit(start[:, 1] - y, sign * start[:, 0], 2)[1]
        bridge = CubicHermiteSpline([206, y], [x0[2], sign * x], [x0[1], slope])
        levels = np.linspace(206, y, 145)[:-1]
        if bridge(levels, 2).max() > 0.003:
            raise ValueError(
                "Incompatible cheek tangent. Check occlusion at the last visible point."
            )
        label = "left" if sign < 0 else "right"
        guide = (visibility or {}).get("ears", {}).get(label, {})
        span = bridge(levels)
        if guide.get("behindCheek"):
            span = ear_clearance(bridge, levels, guide, sign, visibility)
        pieces.append(np.c_[sign * span, levels])
    new_a, new_r = angles(np.vstack([pieces[0], xy, pieces[1][::-1]]), center, axes)
    return {**chart, "angles": new_a.tolist(), "radius": new_r.tolist()}


def shape_jaw(meshes, rig, chart, visibility=None):
    skin = meshes["Skin"]
    if chart.get("continuation") == "temple":
        observed = np.array(chart["angles"])[[0, -1]]
        chart = continue_cheek(skin, chart, visibility)
        if visibility and visibility.get("ears"):
            chart["observedLimits"] = observed
    # Solve after the orbital field: its falloff overlaps the upper cheek.
    field = radial_field(skin.p, skin.f, chart, True)

    def warp(q):
        return np.column_stack([q[:, :2] + field(q), q[:, 2]])

    # The tongue root travels with the floor of the mouth during a laugh.
    # The rigid dental arches remain in the unwarped central domain.
    for part in ("Skin", "Tongue", "Contact", "Oral"):
        if part not in meshes:
            continue
        meshes[part].deform(warp, rig["profile"]["parents"])
    marks = rig["profile"]["marks"]
    marks["chin"] = warp(np.array([marks["chin"]]))[0].tolist()
    return chart


def radial_field(p, f, chart, jaw):
    center = np.array(chart["center"])
    axes = chart["axes"]
    a = np.array(chart["angles"])
    radius = np.array(chart["radius"])
    # The returning underside of the neck is not a jaw station.
    valid = mandible(p) if jaw else None
    before = radii(p, f, center, axes, a, valid)
    if not np.isfinite(before).all():
        raise ValueError("Arc leaves its support")
    s = a * radius.mean()
    # The target continuation is already smooth and slope constrained.
    # Filtering the base alone leaves its local dents in the difference.
    filtered = fair(s, before, 3.2)
    if jaw and "observedLimits" in chart:
        left, right = chart["observedLimits"]
        weight = smooth(0, 0.14, np.maximum(left - a, a - right))
        filtered += weight * (before - filtered)
    shift = radius - filtered
    if abs(shift).max() > 0.32 * radius.mean():
        raise ValueError("Unsupported arc displacement")
    curve = CubicSpline(a, shift, bc_type="natural")
    support = CubicSpline(a, before)
    if jaw:
        # Allocate more of the same surface samples to high-curvature
        # portions of the silhouette. Keep both endpoints stationary.
        from scipy.interpolate import PchipInterpolator

        xy = directions(a, axes) * radius[:, None]
        dx, dy = np.gradient(xy, a, axis=0).T
        bend = np.abs(np.diff(np.unwrap(np.arctan2(dy, dx))))
        spacing = np.diff(s)
        metric = np.r_[0, np.cumsum(spacing + 10 * bend)]
        broad = gaussian_filter1d(bend, 12 / spacing.mean())
        coarse = np.r_[0, np.cumsum(spacing + 10 * broad)]
        redistribute = PchipInterpolator(
            a, PchipInterpolator(metric, a)(coarse.clip(0, metric[-1]))
        )
        arc = CubicSpline(a, radius)

    def field(q):
        u, r = polar(q[:, :2], center, axes)
        v = u.clip(a[0], a[-1])
        w = smooth(a[0] - (0.56 if jaw else 0.38), a[0], u) * smooth(
            a[-1] + (0.56 if jaw else 0.5), a[-1], u
        )
        if jaw:
            w *= (
                smooth(-48, 16, q[:, 2])
                * smooth(0.66, 0.965, r / support(v))
                * (
                    smooth(196, 222, q[:, 1])
                    if chart.get("continuation") == "temple"
                    else smooth(240, 304, q[:, 1])
                )
            )
            # Preserve the teeth and lip articulation in the interior.
            w *= 1 - smooth(390, 370, q[:, 1]) * smooth(59, 32, abs(q[:, 0]))
        else:
            w *= smooth(0.15, 0.90, r / support(v)) * smooth(35, 75, axes[0] * q[:, 0])
        if jaw:
            angle = redistribute(v)
            z = r + curve(v) + arc(angle) - arc(v)
            delta = (
                directions(u + angle - v, axes) * z[:, None]
                - directions(u, axes) * r[:, None]
            )
            return delta * w[:, None]
        return directions(u, axes) * (curve(v) * w)[:, None]

    return field


def reversal(curve):
    """Maximum re-entry behind any chord of a sampled silhouette."""
    from scipy.spatial import ConvexHull

    p = np.asarray(curve)
    if len(p) < 5 or not np.isfinite(p).all():
        raise ValueError("Missing projected contour")
    if np.linalg.matrix_rank(p - p[0]) < 2:
        return 0.0
    # This is an ordered arc with the outside to its left in screen space.
    gap = np.zeros(len(p))
    for i, j in ConvexHull(p).simplices:
        lo, hi = sorted((i, j))
        if hi <= lo + 1 or (lo == 0 and hi == len(p) - 1):
            continue
        dx, dy = p[hi] - p[lo]
        normal = np.array([-dy, dx]) / np.hypot(dx, dy)
        gap[lo:hi] = np.maximum(gap[lo:hi], (p[lo] - p[lo:hi]) @ normal)
    return float(gap.max())


def jaw_views(skin):
    # Compare the anterior, visible return below the lip. Avoid measuring
    # the throat and the mouth slit as part of mandibular curvature.
    p = skin.p
    keep = (p[:, 2] > 74) & (p[:, 1] < 435)
    out = {}
    for yaw in [-65, -45, -25, 0, 25, 45, 65]:
        c = np.cos(np.deg2rad(yaw))
        s = abs(np.sin(np.deg2rad(yaw)))
        q = np.c_[p[:, 0] * c * (-1 if yaw < 0 else 1) + s * p[:, 2], p[:, 1]]
        o = [50 * s, 280]
        t = np.linspace(-0.28, 1.16, 151)
        d = radii(q, skin.f, o, [1, 1], t, keep)
        xy = o + directions(t, [1, 1]) * d[:, None]
        i = np.nanargmax(np.where((xy[:, 1] < 432) & np.isfinite(d), xy[:, 1], -np.inf))
        arc = xy[i:]
        bad = np.where((arc[:, 1] < 366) | (~np.isfinite(arc[:, 1])))[0]
        if len(bad):
            arc = arc[: bad[0]]
        out[str(yaw)] = round(reversal(arc), 4)
    return out


def audit(parts, charts, samples=None):
    out = {}
    for name, c in charts.items():
        jaw = name == "jaw"
        m = parts["Skin" if jaw else "Torso"]
        valid = mandible(m.p) if jaw else None
        rays = np.asarray(c["rays"])
        rr = radii(m.p, m.f, c["center"], c["axes"], rays, valid)
        good = np.array(c["valid"])
        if not np.isfinite(rr[good]).all():
            raise ValueError("Missing projected contour " + name)
        gap = abs(rr - np.asarray(c["raw"])) * c["scale"]
        if samples is not None:
            samples[name] = residuals(c, rr)
        out[name] = dict(
            samples=int(good.sum()),
            coverage=float(good.mean()),
            meanPx=float(gap[good].mean()),
            p95Px=float(np.percentile(gap[good], 95)),
            maxPx=float(gap[good].max()),
        )
        if jaw:
            out[name]["reentryPx"] = {
                k: round(v * c["scale"], 3) for k, v in jaw_views(m).items()
            }
        else:
            # Change in tangent over a fixed physical neighbourhood.
            xy = directions(rays, c["axes"]) * rr[:, None]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            y = np.linspace(0, d[-1], int(d[-1] / 4) + 1)
            a, b = np.diff([np.interp(y, d, v) for v in xy.T])
            out[name]["peakTurnDeg"] = float(
                np.max(abs(np.diff(np.unwrap(np.arctan2(b, a))))) * 180 / np.pi
            )
    return out


def residuals(chart, mesh):
    """Intersect the design polyline with the *original* rays, before measuring loss."""
    angles = np.asarray(chart["angles"])
    rays = np.asarray(chart["rays"])
    fit = directions(angles, chart["axes"]) * np.asarray(chart["radius"])[:, None]
    # A fitted endpoint can move off the first/last observed ray. Do not extrapolate.
    j = np.searchsorted(angles, rays).clip(1, len(angles) - 1)
    a, b = fit[j - 1], fit[j]
    d = directions(rays, chart["axes"])
    n = d[:, ::-1] * [1, -1]
    s, t = (a * n).sum(1), (b * n).sum(1)
    w = s / (s - t)
    planned = ((a + w[:, None] * (b - a)) * d).sum(1)
    planned[(w < -1e-7) | (w > 1 + 1e-7)] = np.nan
    raw = np.asarray(chart["raw"])
    scale = chart["scale"]
    states = chart.get(
        "status", ["observed" if v else "unknown" for v in chart["valid"]]
    )
    origin = chart.get("origin")

    def value(x):
        return round(float(x), 4) if np.isfinite(x) else None

    rows = []
    for i, valid in enumerate(chart["valid"]):
        point = None
        if valid and origin is not None:
            point = (
                (origin + scale * (chart["center"] + d[i] * raw[i])).round(4).tolist()
            )
        rows.append(
            [
                states[i],
                point,
                value(rays[i]),
                value(raw[i] * scale) if valid else None,
                value(planned[i] * scale),
                value(mesh[i] * scale),
                value((planned[i] - raw[i]) * scale) if valid else None,
                value((mesh[i] - planned[i]) * scale),
                value((mesh[i] - raw[i]) * scale) if valid else None,
            ]
        )
    return dict(
        columns=[
            "status",
            "sourceXY",
            "rayRad",
            "sourcePx",
            "designPx",
            "meshPx",
            "designMinusSource",
            "meshMinusDesign",
            "meshMinusSource",
        ],
        rows=rows,
    )


def pose_shoulders(p, f, arcs, cuff):
    """Register the large width and height difference before fitting curvature."""
    from .fitting import cross, profile

    x, y, _z = p.T.copy()
    for side, sign in [("left", -1), ("right", 1)]:
        if side not in arcs:
            continue
        section = arcs[side]
        a = np.asarray(section["angles"])
        r = np.asarray(section["radius"])
        cx, cy = section["center"]
        outer = abs(cx) + np.interp(np.pi / 2, a, r)
        top = cy - np.interp(0, a, r)
        # Fit the girdle as a unit. Avoid a translation of just the
        # distal upper arm, which produces a kink at the acromion.
        heights = cy + np.array([15.0, 28.0, 41.0])
        width = np.median([max(q[:, 0] * sign) for q in cross(p, f, 1, heights)])
        dilation = outer / width
        if not 0.55 < dilation < 1.65:
            raise ValueError("Incompatible arm span")
        u = x * sign
        gain = smooth(13, 102, u) * smooth(461, 514, y)
        lateral = 1 - smooth(562, 708, y) * (1 - cuff)
        factor = 1 + (dilation - 1) * gain * lateral * smooth(1050, 825, y)
        p[:, 0] += x * (factor - 1)
        height = profile(p, f, "shoulder", [cx])[0]
        p[:, 1] += (top - height) * gain * smooth(764, 543, y)
    from core.fair import thin_plate

    use = np.where(p[:, 0] > 0, "right" in arcs, "left" in arcs)
    width = 11 * smooth(85, 153, abs(p[:, 0])) * smooth(665, 562, p[:, 1]) * use
    p[:] = thin_plate(p, f, width)
    changes = [
        radial_field(p, f, arcs[k], False)(p) for k in ("left", "right") if k in arcs
    ]
    p[:, :2] += sum(changes)
