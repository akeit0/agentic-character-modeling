"""Extract dark hair boundaries from a registered plate, without per-line seeds.

A ridge is a maximum of the second directional derivative across a dark line.
Keep a subpixel centre, join only mutual neighbours with compatible tangents,
and allow short missing intervals. Do not extend a stroke across an occluder.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


def ridges(image, mask, sigma=1.65, contrast=1.4, *, half_pixels=False):
    gray = np.asarray(image, float)
    if gray.ndim == 3:
        gray = gray[:, :, :3].mean(2)
    if not (
        gray.ndim == 2
        and gray.shape == mask.shape
        and 0 < sigma < np.inf
        and contrast > 0
        and np.isfinite(gray).all()
    ):
        raise ValueError("Invalid ridge image or scale")

    def d(order):
        return gaussian_filter(gray, sigma, order=order)

    xx, xy, yy = d((0, 2)), d((1, 1)), d((2, 0))
    # Largest eigenvector points across the valley. Ignore corners.
    disc = np.hypot(xx - yy, 2 * xy)
    high, low = (xx + yy + disc) / 2, (xx + yy - disc) / 2
    response = sigma**2 * (high - np.abs(low))
    y, x = np.nonzero(mask & (response > contrast))
    a = 0.5 * np.arctan2(2 * xy[y, x], xx[y, x] - yy[y, x])
    normal = np.c_[np.cos(a), np.sin(a)]
    p = np.c_[x, y]
    grad = np.c_[d((0, 1))[y, x], d((1, 0))[y, x]]
    offset = -(normal * grad).sum(1) / high[y, x]
    if half_pixels:
        # A symmetric valley of even pixel width has two equal samples.
        # Independent Newton steps can both fall beyond the half-cell, or
        # both get accepted. Give the exact midpoint one owner instead.
        component = np.argmax(abs(normal), axis=1)
        across = np.eye(2, dtype=int)[component]
        directed = np.sign(offset[:, None] * normal).astype(int) * across
        q = p + directed
        inside = ((q >= 0) & (q < gray.shape[::-1])).all(1)
        u, v = np.where(inside[:, None], q, p).T
        mirror = (abs(response[v, u] - response[y, x]) < 1e-9) & (
            abs(gray[v, u] - gray[y, x]) < 1e-9
        )
        tie = (
            inside
            & mirror
            & (abs(normal).max(1) > 1 - 1e-10)
            & (abs(offset) > 0.25)
            & (abs(offset) < 0.75)
        )
        offset[tie] = np.where(directed[tie].sum(1) > 0, 0.5, 1.0) * np.sign(
            offset[tie]
        )
    # Check contrast on both sides to exclude silhouettes and colour steps.
    center = p + normal * offset[:, None]

    def read(q):
        return map_coordinates(gray, q[:, ::-1].T, order=1, mode="nearest")

    wing = normal * 2.25 * sigma
    minimum = read(center)
    dip = np.minimum(read(center + wing), read(center - wing)) - minimum
    use = (abs(offset) * np.abs(normal).max(1) <= 0.5) & (dip > contrast)
    return center[use], normal[use, ::-1] * [-1, 1], response[y[use], x[use]]


def connect(points, axis, weight, reach=5.0, turn=32):
    """Following both directions avoids dependence on the Hessian sign."""
    if not len(points):
        return []
    pairs = cKDTree(points).query_pairs(reach, output_type="ndarray")
    i, j = pairs.T
    delta = points[j] - points[i]
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length[:, None], 1e-9)
    along = (axis[i] * direction).sum(1)
    back = -(axis[j] * direction).sum(1)
    parallel = abs((axis[i] * axis[j]).sum(1))
    valid = (length > 1e-5) & (
        np.minimum(np.minimum(abs(along), abs(back)), parallel)
        > np.cos(np.radians(turn))
    )
    score = length + 9 * (2 - abs(along) - abs(back)) + 5 * (1 - parallel)
    # Prefer a smooth local continuation over jumping to a parallel line.
    links = np.full((len(points), 2), -1, int)
    for k in np.argsort(np.where(valid, score, np.inf))[: valid.sum()]:
        a, b = i[k], j[k]
        u, v = int(along[k] > 0), int(back[k] > 0)
        if links[a, u] < 0 and links[b, v] < 0:
            links[a, u] = b
            links[b, v] = a
    out = []
    seen = set()
    for start in np.flatnonzero((links < 0).any(1)):
        if start in seen:
            continue
        row = []
        k = start
        while k >= 0 and k not in seen:
            seen.add(k)
            row.append(k)
            k = next((ind for ind in links[k] if ind >= 0 and ind not in seen), -1)
        if len(row) >= 4:
            xy = points[row]
            length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
            out.append((float(length), xy, float(np.mean(weight[row]))))
    return sorted(out, key=lambda item: -item[0])
