"""Fit both banks of each opening and transport their entire expression graph."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from core.face.skindisk import loops
from core.mesh import BASIS, smooth, unit

from .eye_design import paint, paired


def banks(skin, sign):
    # Use the real open boundary of the asset. Compact and high can have
    # different samples. Do not keep a table of vertex indices.
    sides = [skin.p[q] for q in loops(skin.f) if np.all(sign * skin.p[q, 0] > 0)]
    if len(sides) != 1:
        raise ValueError("Expected one socket on each side")
    p = sides[0].copy()
    p[:, 0] *= sign
    p = np.roll(p, -p[:, 0].argmin(), axis=0)
    j = p[:, 0].argmax()
    a, b = p[: j + 1], np.vstack([p[0], p[: j - 1 : -1]])
    return (a, b) if a[:, 1].mean() < b[:, 1].mean() else (b, a)


def setup(m, rig, obs, sign, side):
    upper, lower = banks(m["Skin"], sign)
    low, high = upper[0, 0], upper[-1, 0]
    width = high - low
    x, t, b = np.asarray(obs["lid"], float).T
    tfit = t
    start, end = x[0], x[-1]
    stretch = (end - start) / width
    # A vertical coordinate is shared by both banks, including the closed
    # seam. The exponential height is positive regardless of the fit.
    margin = 0.04 + 0.06 * smooth(0.38, 0.52, (b - t).max() / (end - start))
    stations = np.linspace(margin, 1 - margin, 35)
    data = np.array(
        [np.interp(low + stations * width, p[:, 0], p[:, 1]) for p in (upper, lower)]
    )
    desired = np.stack(paired(obs["lid"], start + stations * (end - start)))
    height = np.polynomial.Polynomial.fit(
        stations, np.log((desired[1] - desired[0]) / (data[1] - data[0])), 2
    )
    middle = np.polynomial.Polynomial.fit(stations, data.mean(0), 3)
    offset = np.polynomial.Polynomial.fit(stations, desired.mean(0) - data.mean(0), 3)
    iris = m["Iris" + side]
    old = np.array(next(pos for name, _, pos in rig["joints"] if name == "Eye" + side))
    old[0] *= sign
    radius = np.linalg.norm(iris.p[0] * [sign, 1, 1] - old)
    ix, iy, rx, ry = obs["iris"]
    center = old.copy()
    center[0] = start + (old[0] - low) * stretch
    center[1] = iy + old[1] - iris.p[0, 1]
    R = radius * stretch
    axis = np.array([ix, iy]) - center[:2]
    if (abs(axis[0]) + rx) ** 2 + (abs(axis[1]) + ry) ** 2 >= R**2:
        raise ValueError("Iris exceeds its own spherical socket")
    center[2] = iris.p[0, 2] - np.sqrt(R**2 - axis @ axis)

    def sag(u, v, o, r):
        d = 1 - ((u - o[0]) ** 2 + (v - o[1]) ** 2) / r**2
        # The support is extended tangentially beyond the visible cap.
        return o[2] + r * (
            np.sqrt(np.maximum(d, 0.17)) + np.minimum(d - 0.17, 0) / (0.82462)
        )

    def field(p, planar=False):
        u, v, z = p.T

        def window(a):
            return smooth(-0.55, 0, a) * smooth(1.73, 1, a)

        w = (
            window((u - low) / width)
            * smooth(1.56, 0.55, abs(v - 280) / width)
            * smooth(37, 83, z)
            * smooth(0, low, u)
        )
        f = (u - low) / width
        # Integrate a continuous change of slope through the canthi.
        shoulder = 0.125 + 0.075 * smooth(0.38, 0.52, (b - tfit).max() / (end - start))

        def ramp(s):
            return np.where(
                s < -shoulder,
                0,
                np.where(s > shoulder, s, (s + shoulder) ** 2 / (4 * shoulder)),
            )

        t = ramp(f) - ramp(f - 1)
        dx = start - low + t * ((end - high) - (start - low))
        shift = v - middle(t)
        # Do not squeeze the material beyond the tear duct or eye tail.
        # Outer skin receives the corner translation, not the vanishing
        # aperture ratio at the two end points.
        shape = np.exp(height(0.5 + 0.34 * np.tanh((t - 0.5) / 0.34)))
        # Narrow slits need a near-affine compression across the whole
        # mouth of the socket; preserve its local slope at the contact.
        alpha = smooth(0.38, 0.52, (b - tfit).max() / (end - start))
        dy = (
            offset(t)
            + alpha * (shape - 1) * np.tanh(shift / (width * 0.58)) * width * 0.58
            + (1 - alpha)
            * (np.exp(height(t)) - 1)
            * np.clip(shift, -0.49 * width, 0.49 * width)
        )
        u2 = u + dx * w
        v2 = v + dy * w
        if planar:
            return np.column_stack([u2, v2, z])
        gain = smooth(
            1.28 - 0.20 * alpha,
            0.80 - 0.07 * alpha,
            np.hypot(u - old[0], v - old[1]) / radius,
        )
        z2 = z + (sag(u2, v2, center, R) - sag(u, v, old, radius)) * w * gain
        return np.column_stack([u2, v2, z2])

    return dict(
        old=old,
        new=center,
        R=R,
        r=radius,
        field=field,
        axis=axis,
        sign=sign,
        iris=[ix, iy, rx, ry],
        width=width,
        low=low,
        high=high,
    )


def fit(model, rig, eyes):
    m = model.meshes
    profile = rig["profile"]
    eyes.setdefault("marginColor", [249, 222, 220])
    info = {
        side: setup(m, rig, eyes[name], sign, side)
        for sign, side, name in [(1, "L", "right"), (-1, "R", "left")]
    }

    def field(p, planar=False):
        q = p.copy()
        for entry in info.values():
            sign = entry["sign"]
            w = entry["width"]
            mask = (
                (p[:, 0] * sign > 0)
                & (abs(p[:, 1] - 280) < 1.56 * w)
                & (p[:, 2] > 37)
                & (p[:, 0] * sign < entry["high"] + w * 0.73)
            )
            if mask.any():
                q[mask] = entry["field"](p[mask] * [sign, 1, 1], planar) * [sign, 1, 1]
        return q

    for name in ["Skin", "Lashes", "Kohl"]:
        m[name].deform(lambda p: field(p, True), profile["parents"])
    for name in ["OverhangL", "OverhangR"]:
        m[name].deform(field, profile["parents"])
    white = m["Sclera"]
    white.n = None
    for side, entry in info.items():
        R = entry["R"]
        sign = entry["sign"]
        o = entry["old"]
        c = entry["new"]
        mirror = np.array([sign, 1, 1])
        selected = white.p[:, 0] * sign > 0
        white.p[selected] = (
            c + (white.p[selected] * mirror - o) * (R / entry["r"])
        ) * mirror
        iris = m["Iris" + side]
        ix, iy, rx, ry = entry["iris"]
        p = (iris.uv - 0.5) / 0.499 * [rx, ry] + [ix * sign, iy]
        z = c[2] + np.sqrt(R**2 - np.sum((p - c[:2] * [sign, 1]) ** 2, axis=1))
        iris.p = np.c_[p, z]
        iris.n = unit(iris.p - c * mirror)
        profile["marks"]["pupil" + side] = iris.p[0].tolist()
        profile["gaze"][side]["axis"] = (iris.n[0] * BASIS).tolist()
        previous = np.array(profile["gaze"][side]["stroke"])
        # Express travel in units of the new iris to keep the illuminated
        # disc under both banks in upgaze.
        profile["gaze"][side]["stroke"] = (
            previous * np.array([rx, ry, ry]) / R / [0.31, 0.38, 0.38]
        ).tolist()
        for j, (name, parent, _) in enumerate(rig["joints"]):
            if name == "Eye" + side:
                rig["joints"][j] = (name, parent, (c * mirror).tolist())
    if eyes.get("closure"):
        from .closure import register_closure

        register_closure(m["Skin"], profile["parents"], eyes["closure"])
    model.images["Iris"] = paint(eyes)
    for side in "LR":
        m["Overhang" + side].attrs["opacity"] *= 0.52


def finish_ink(model, profile, eyes):
    if all("ink" in eyes[k] for k in ("left", "right")):
        from .lash import install

        install(model, profile, eyes)
    eyebrows(model.meshes, eyes)
    from .lid_marks import bind_marks

    bind_marks(model, profile, eyes)
    profile["eyeContours"] = eyes


def eyebrows(m, eyes):
    from core.groom.fibre_contact import Support

    skin = m["Skin"]
    sup = Support([(skin.p, skin.f)])
    q = m["Brows"]
    for sign, name in [(-1, "left"), (1, "right")]:
        ids = sign * q.p[:, 0] > 0
        p = q.p[ids]
        x, y, z = p.T
        grid = np.linspace(min(x), max(x), 15)
        mid = np.array([np.median(y[abs(x - u) < np.ptp(x) * 0.06]) for u in grid])
        a, b = np.array(eyes[name]["brow"], float).T
        u = (abs(x) - min(abs(x))) / np.ptp(x)
        xx = a[0] + (a[-1] - a[0]) * u
        yy = PchipInterpolator(a, b)(xx.clip(a[0], a[-1])) + (
            y - np.interp(x, grid, mid)
        ) * eyes.get("browScale", 1)
        w = np.c_[sign * xx, yy, z]
        depth = sup.depth(w, np.array([0.0, 0.0, 1.0]))
        if not np.isfinite(depth).all():
            raise ValueError("Brow outside measured face")
        w[:, 2] = (
            depth
            + 1.7
            + 0.25
            * (
                z
                - np.interp(
                    x, grid, [np.median(z[abs(x - v) < np.ptp(x) * 0.06]) for v in grid]
                )
            )
        )
        q.p[ids] = w
    q.n = None
    q.rgb = 0.2 * q.rgb + 0.8 * np.array(eyes["browColor"])
