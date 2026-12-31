"""Fit the measured outlines from rest using a single displacement field."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from core.fair import operators
from core.mesh import smooth

from .fitting import curve, delta, profile, table
from .section_fit import polar, radial_field


def field(energy, mass, target, fixed, tie=None):
    free = np.flatnonzero(~fixed)
    rows = energy[free]
    d = target.copy()
    d[free] = 0
    lhs = rows[:, free]
    rhs = -(rows @ d)
    if tie is not None:
        w = mass[free] * tie[free]
        lhs = lhs + diags(w)
        rhs += target[free] * w.reshape((-1,) + (1,) * (d.ndim - 1))
    d[free] = spsolve(lhs, rhs)
    if not np.isfinite(d).all():
        raise ValueError("Unsolved body constraints")
    return d


def arm_weights(p, lap, energy, mass):
    x, y, _ = p.T
    # Label the separated limbs below the underarm first.
    ids = np.flatnonzero(y > 770)
    _, labels = connected_components(lap[ids][:, ids], directed=False)
    arm = np.zeros(len(x), bool)
    arm[ids] = np.isin(labels, labels[[x[ids].argmin(), x[ids].argmax()]])
    if np.any(arm & (abs(x) < 60)):
        raise ValueError("Check limb separation")
    core = (abs(x) < 100) | (y < 495) | ((y > 770) & ~arm)
    value = (arm | ((abs(x) > 225) & (y < 770))).astype(float)
    w = field(energy, mass, value, core | (value > 0))
    return np.clip(w, 0, 1)


def guides(p, f, plan, arcs, cuff):
    x, y, _ = p.T
    sign = np.sign(x)
    q = p.copy()
    if "armTurn" in plan:
        ox, oy = plan["shoulderPivot"]
        u, v = abs(x) - ox, y - oy
        a = np.deg2rad(plan["armTurn"]) * cuff
        q[:, 0] = sign * (ox + np.cos(a) * u - np.sin(a) * v)
        q[:, 1] = oy + np.sin(a) * u + np.cos(a) * v
    limb = cuff > 0.64
    if "torso" in plan:
        h, t = table(plan["torso"]).T
        gain = curve(h, t / profile(q, f, "torso", h, ~limb))
        q[:, 0] *= 1 + (gain(y) - 1) * smooth(546, 677, y) * smooth(1075, 850, y) * (
            1 - cuff
        )
    for key, s in [("left", -1), ("right", 1)]:
        if key not in arcs:
            continue
        c = arcs[key]
        cx, cy = c["center"]
        width = abs(cx) + np.interp(np.pi / 2, c["angles"], c["radius"])
        top = cy - np.interp(0, c["angles"], c["radius"])
        from .fitting import cross

        reach = np.mean(
            [max(s * cut[:, 0]) for cut in cross(q, f, 1, cy + np.array([24, 40, 56]))]
        )
        gain = smooth(38, 152, s * x) * smooth(478, 530, y) * smooth(1100, 810, y)
        q[:, 0] += s * (width - reach) * gain * (1 - smooth(590, 716, y) * (1 - cuff))
        q[:, 1] += (
            (top - profile(q, f, "shoulder", [cx])[0]) * gain * smooth(800, 550, y)
        )
    fallback = np.where(x > 0, "right" not in arcs, "left" not in arcs)
    if "shoulder" in plan and fallback.any():
        d = delta(q, f, "shoulder", plan["shoulder"])
        q[:, 1] += (
            fallback * d(abs(q[:, 0])) * smooth(478, 520, y) * smooth(720, 554, y)
        )
    if "arm" in plan and fallback.any():
        d = delta(q, f, "arm", plan["arm"])
        q[:, 0] += (
            fallback
            * sign
            * d(q[:, 1])
            * cuff
            * smooth(491, 580, y)
            * smooth(1130, 842, y)
        )
    for key in ("left", "right"):
        if key in arcs:
            q[:, :2] += radial_field(q, f, arcs[key], False)(q)
    return q


def solve(p, f, plan, arcs):
    x, y, z = p.T
    a = abs(x)
    lap, mass = operators(p, f)
    energy = lap.T @ diags(1 / mass) @ lap
    cuff = arm_weights(p, lap, energy, mass)
    limb = cuff > 0.64
    q = guides(p, f, plan, arcs, cuff)
    # A fixed trunk support and an arm rotating through it cannot occupy
    # the same space. Reserve clearance for the hand below the drawing.
    if "armTurn" in plan:
        from .fitting import cross

        levels = np.arange(940, 1460, 10)
        half = np.array(
            [max(abs(v[:, 0])) if len(v) else 0 for v in cross(q, f, 1, levels, ~limb)]
        )
        for sign in (-1, 1):
            active = limb & (x * sign > 0)
            tip = active & (q[:, 1] > 960)
            if not tip.any():
                continue
            slope = np.max(
                (np.interp(q[tip, 1], levels, half) + 8 - abs(q[tip, 0]))
                / (q[tip, 1] - 800),
                initial=0,
            )
            # Small rigid outward turn around the elbow instead of narrowing fingers.
            t = np.arctan(slope) * smooth(720, 910, q[active, 1])
            xx, yy = q[active, 0] * sign, q[active, 1]
            origin = xx[np.argmin(abs(yy - 800))]
            q[active, 0] = sign * (
                origin + np.cos(t) * (xx - origin) + np.sin(t) * (yy - 800)
            )
            q[active, 1] = 800 + np.cos(t) * (yy - 800) - np.sin(t) * (xx - origin)
    fixed = (y <= y.min() + 1) | (y > 990) | ((y > 810) & limb)
    for key, s in [("left", -1), ("right", 1)]:
        if key in arcs:
            c = arcs[key]
            angle, r = polar(q[:, :2], c["center"], c["axes"])
            edge = np.interp(angle, c["angles"], c["radius"])
            fixed |= (
                (r >= edge - 5)
                & (angle >= min(c["angles"]))
                & (angle <= max(c["angles"]))
                & (s * x > 40)
                & (q[:, 1] > 480)
            )
        elif "shoulder" in plan:
            fixed |= (s * x > 72) & (y < 605) & (abs(z - 15) < 18) & (cuff < 0.96)
    if "torso" in plan:
        fixed |= (cuff < 0.15) & (a > 82) & (abs(z - 20) < 38) & (y > 680)
    tie = np.full(len(p), 1 / 85.0**4)
    xy = p[:, :2] + field(energy, mass, q[:, :2] - p[:, :2], fixed, tie)
    out = np.c_[xy, z]
    # Anchor the neck-to-strap interval when separately measured. The
    # shoulder arc starts lateral to it. Solve in rest coordinates, with
    # unchanged frontal X and with room for the cervical bridge.
    if (
        "shoulder" in plan
        and "left" in arcs
        and "right" in arcs
        and table(plan["shoulder"])[-1, 0]
        <= min(abs(arcs[k]["center"][0]) for k in ("left", "right"))
    ):
        h, t = table(plan["shoulder"]).T
        ox = abs(out[:, 0])
        levels = np.linspace(h[0], h[-1], 32)
        top = profile(out, f, "shoulder", levels)
        shift = curve(levels, curve(h, t)(levels) - top)
        pin = (ox < h[-1]) & (y < 555) & (out[:, 1] <= np.interp(ox, levels, top) + 4)
        dy = out[:, 1] - y
        dy[pin] += shift(ox[pin]) * smooth(h[-1] + 8, h[-1] - 10, ox[pin])
        # Reserve the neck bridge before fitting the inner shoulder. A
        # constant extrapolation of the first shift collapses the gap.
        rim = y <= y.min() + 0.001
        if h[0] > ox[rim].max():
            start = y.min() - 34
            margin = (t[0] - start) * 0.41
            if margin <= 2:
                raise ValueError("Shoulder cannot meet the neck rim at this station")
            # Apply the boundary displacement to the entire proximal
            # support, then fade it out before the first measured shoulder.
            shift0 = start + margin - np.mean((y + dy)[rim])
            dy[pin] += shift0 * smooth(t[0] + 12, start + margin - 2, (y + dy)[pin])
            pin |= rim
        if (y[pin] + dy[pin] < y.min() - 32).any():
            raise ValueError(
                "Inner shoulder crosses the neck joint. Check the guide height."
            )
        out[:, 1] = y + field(energy, mass, dy, fixed | pin, tie)
        xy[:, 1] = out[:, 1]
    # Set inward arm constraints in the same rest-space system.
    if "armTurn" in plan:
        from .fitting import cross

        heights = np.arange(670, 821, 8)
        core = [v for v in cross(out, f, 1, heights, ~limb)]
        arm = [v for v in cross(out, f, 1, heights, limb)]
        width = np.array([max(abs(t[:, 0])) for t in core])
        difference = np.array(
            [w - min(abs(u[:, 0])) if len(u) else 0 for w, u in zip(width, arm)]
        )
        clearance = max(0, difference.max() + 6)
        if clearance > 0:
            inner = (
                limb
                & (cuff > (0.69 if "torso" in plan else 0.94))
                & (abs(out[:, 0]) < np.interp(out[:, 1], heights, width) + 32)
                & (out[:, 1] > 665)
                & (out[:, 1] < 815)
            )
            supports = fixed | inner | ((y > 639) & (cuff < 0.09))
            goal = out[:, 0] - x
            goal[inner & ~fixed] += np.sign(x[inner & ~fixed]) * clearance
            out[:, 0] = x + field(energy, mass, goal, supports, tie)
    if "torso" in plan:
        h, t = table(plan["torso"]).T
        base = profile(out, f, "torso", h, ~limb)
        # low frequency width anchors
        extent = curve(h, t / base)
        weight = (
            smooth(h[0] - 110, h[0], out[:, 1])
            * smooth(h[-1] + 125, h[-1], out[:, 1])
            * smooth(0.96, 0.58, cuff)
        )
        out[:, 0] *= 1 + (extent(out[:, 1]) - 1) * weight
    if "chest" in plan:
        h, t = table(plan["chest"]).T
        d = t - profile(out, f, "chest", h, ~limb)
        vertical = CubicSpline(h, d, bc_type="clamped")
        target = (
            vertical(xy[:, 1].clip(h[0], h[-1]))
            * smooth(460, 610, xy[:, 1])
            * smooth(1040, 800, y)
        )
        front = (~limb) & (z > 85) & (xy[:, 1] > 575) & (xy[:, 1] < 860)
        tie = front.astype(float) / 16.0**4
        fixed = (y < 484) | (y > 1060) | (z < -25) | (limb & (y > 730))
        target[fixed] = 0
        out[:, 2] += field(energy, mass, target, fixed, tie)
    return out, limb
