"""Author mobile pigment in arc length along each lid and distance across it."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..mesh import blend, gaussian, normals, smooth, unit


def rim_paths(p, r):
    if r.ndim == 2:
        return r
    x = abs(p[r, 0])
    inner, outer = x.argmin(), x.argmax()
    return (
        r[(inner + np.arange((outer - inner) % len(r) + 1)) % len(r)],
        r[(inner - np.arange((inner - outer) % len(r) + 1)) % len(r)],
    )


def arc(p):
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return length / length[-1]


def foot(points, path):
    """Closest point on a polyline, interpolating between its stations."""
    s = arc(path)
    delta = np.diff(path, axis=0)
    near = cKDTree(path).query(points, k=3)[1]
    ids = np.clip(np.hstack([near - 1, near]), 0, len(delta) - 1)
    edge = delta[ids]
    gap = points[:, None] - path[ids]
    v = (edge * gap).sum(2) / (edge * edge).sum(2)
    v = np.clip(v, 0, 1)
    distance = np.linalg.norm(gap - v[..., None] * edge, axis=2)
    i = np.arange(len(points)), distance.argmin(1)
    t = s[ids[i]] + v[i] * np.diff(s)[ids[i]]
    return t, distance[i]


def corner_frame(point, normal, sign, samples):
    """Material coordinates on the tangent plane, continuous past an end."""
    across = unit(np.cross([0.0, 1.0, 0.0], normal))
    down = unit(np.cross(normal, across))
    return (samples - point) @ np.stack([sign * across, down], axis=1)


def track(skin, rims, *, walls=False, corners=False, sockets=None):
    from .margins import rows_at

    p = skin.p
    x, _, z = p.T
    field = np.zeros((len(p), 4))
    field[:, [1, 3]] = 100
    if corners:
        n = normals(p, skin.f)
        local = np.full_like(field, 100.0)
    for j, r in enumerate(rims):
        sign = 1 - 2 * j
        keep = (x * sign > 0) & (z > 15)
        hi, lo = rim_paths(p, r)
        a, d = foot(p[keep], p[hi])
        b, e = foot(p[keep], p[lo])
        field[keep] = np.column_stack([a, d, b, e])
        if corners:
            tips = hi[[0, -1]]
            # A rolled canthus can face back into the socket. Use the
            # corneal tangent there, so ink does not run down the temple.
            directions = n[tips] if sockets is None else unit(p[tips] - sockets["LR"[j]]["center"])
            local[keep] = np.column_stack(
                [
                    corner_frame(p[i], normal, sign, p[keep])
                    for i, normal in zip(tips, directions, strict=True)
                ]
            )
        if walls:
            rows = rows_at(skin.quads, r, sign)
            for bank, index in ((hi, 1), (lo, 3)):
                inside = rows[:2, np.isin(r, bank)].ravel()
                field[inside, index] *= -1
    return np.column_stack([field, local]) if corners else field


def strokes(t, d, pens, apply):
    # Controls store station, offset, transverse sigma and pigment weight.
    for pen in pens:
        at, center, radius, amount = np.asarray(pen["path"]).T
        curve = PchipInterpolator(at, [center, radius, amount], axis=1)
        offset, sigma, power = curve(np.clip(t, at[0], at[-1]))
        apply(pen["ink"], power * gaussian(d - offset, sigma))


def along_lids(color, hi, top, lo, bottom, marks, *corners):
    # Only apply the lid layers to their actual banks.
    active = (abs(top) < 28) | (abs(bottom) < 20)
    if np.any(active):
        paint = color[active]

        def stamp(ink, w):
            nonlocal paint
            paint = blend(paint, ink, np.clip(w, 0, 1))

        # Euclidean distance reaches straight across the open eye. An
        # upper crease would stamp a second, inverted arc under the eye
        # where its nearest point jumps from the duct to the upper bank.
        # Use a soft partition at the bisector. Signed distances still
        # locate the rolled waterline. Corner strokes have their own frame.
        a, b = top[active], bottom[active]
        weight = smooth(-0.91, 0.91, abs(b) - abs(a))
        strokes(hi[active], a, marks["upper"], stamp)
        upper = paint
        paint = color[active]
        strokes(lo[active], b, marks["lower"], stamp)
        paint = blend(paint, upper, weight)
        if corners:
            for u, v, group in zip(
                corners[::2], corners[1::2], ("medial", "temporal"), strict=True
            ):
                strokes(u[active], v[active], marks[group], stamp)
        color[active] = paint
