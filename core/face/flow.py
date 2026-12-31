"""Equalise triangle and quadrilateral corners on a parameterised 3D surface."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix

from ..mesh import unit


def corner_data(groups, p, tangents, active):
    """Gather cyclic neighbours without promoting the triangles to quads.

    The local scale is a corner area. It is the (projected) area of a
    quad, or twice the area of a triangle. Diffuse on the actual edges.
    Keep all corners of a cell that has at least one movable vertex.
    """
    n = len(p)
    i = np.concatenate([c.ravel() for c in groups])
    j = np.concatenate([np.roll(c, 1, axis=1).ravel() for c in groups])
    sizes = []
    for cells in groups:
        a, b, c = cells[:, :3].T
        if cells.shape[1] == 4:
            area = np.cross(p[a] - p[c], p[b] - p[cells[:, 3]]) * 0.5
        else:
            area = np.cross(p[b] - p[a], p[c] - p[a])
        sizes.append(np.repeat(np.linalg.norm(area, axis=1), cells.shape[1]))
    seed = np.bincount(i, weights=np.concatenate(sizes), minlength=n) / np.maximum(
        1, np.bincount(i, minlength=n)
    )
    mat = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    mat = (mat + mat.T).tocsr()
    div = np.maximum(1, mat.sum(1).A1)
    for _ in range(28):
        seed = 0.5 * (seed + mat @ seed / div)
    corners, left, right, target, normal = [], [], [], [], []
    index = 0
    for cells in groups:
        c = cells[active[cells].any(1)]
        order = np.arange(index, index + c.size).reshape(c.shape)
        index += c.size
        corners.append(c.ravel())
        left.append(np.roll(order, 1, axis=1).ravel())
        right.append(np.roll(order, -1, axis=1).ravel())
        target.append(np.repeat(np.maximum(0.02, seed[c].mean(1)), c.shape[1]))
        normal.append(np.repeat(unit(tangents[c].mean(1)), c.shape[1], axis=0))
    return tuple(np.concatenate(v) for v in (corners, left, right, target, normal))


def balance(
    surface,
    uv,
    faces,
    active,
    cycles,
    hold,
    tangent=None,
    turn=None,
    lock_v=None,
    *,
    triangles=None,
):
    # Use the minimum local length scale in steeply curved areas. Only
    # material coordinates are allowed to change. The sculpt stays fixed.
    ids = np.flatnonzero(active)
    if not len(ids) or not cycles:
        return uv
    p, tu, tv = surface(uv)
    groups = [faces] if triangles is None else [faces, triangles]
    corners, left, right, target, normal = corner_data(groups, p, np.cross(tu, tv), active)
    nx, ny, nz = normal.T
    weight = np.bincount(corners, 1 / target, minlength=len(p))
    if np.any(weight[ids] == 0):
        raise ValueError("Active vertices require incident cells")
    area = 4 / weight[ids]
    metric = np.sqrt(
        area[:, None]
        / np.maximum(0.015, np.stack([np.sum(t[ids] ** 2, axis=1) for t in (tu, tv)], 1))
    )
    if lock_v is not None:
        metric[np.isin(ids, lock_v), 1] = 0
    ref = uv[ids]
    if tangent and turn:
        n = tangent(uv)[0]
        # Penalise the fourth power of normal change along each cell
        # side. The reference angle is given in degrees. This term is
        # independent of scale and of the eventual diagonal choice.
        if not 0 < turn < 180:
            raise ValueError("Invalid reference angle")
        k = 0.5 / np.sin(np.radians(turn * 0.5))

    def fn(z):
        verts, du, dv = surface(ref + metric * z.reshape(-1, 2))
        p[ids] = verts
        x, y, w = p[corners].T
        a, b, c = [t[left] - t for t in (x, y, w)]
        d, e, f = [t[right] - t for t in (x, y, w)]
        jac = (b * f - c * e) * nx + (c * d - a * f) * ny + (a * e - b * d) * nz
        eng = 0.5 * (a * a + b * b + c * c + d * d + e * e + f * f)
        floor = 0.28 * target
        inv = 1 / np.maximum(floor, jac)
        factor = inv * (1 + inv * np.maximum(0, floor - jac)) + 0.26 / target
        energy = (eng + 0.26 * target) * factor
        det = -(inv**2) * (eng + 0.26 * target)

        def gather(l, r, m, n):
            u = factor * l + det * m
            v = factor * r + det * n
            d = u[right] - u + v[left] - v
            return np.bincount(corners, d.ravel(), minlength=len(p))[ids]

        gradient = np.stack(
            [
                gather(a, d, e * nz - f * ny, ny * c - nz * b),
                gather(b, e, f * nx - d * nz, nz * a - nx * c),
                gather(c, f, d * ny - e * nx, nx * b - ny * a),
            ],
            axis=1,
        )
        g = np.stack([(gradient * t).sum(1) for t in (du, dv)], 1) * metric
        if tangent and turn:
            n[ids], nu, nv = tangent(ref + metric * z.reshape(-1, 2))
            v = n[corners]
            delta = v - v[left]
            sq = (delta * delta).sum(1)
            energy += k**4 * sq**2
            grad = 4 * k**4 * sq[:, None] * delta
            grad -= grad[right]
            dg = np.stack(
                [np.bincount(corners, t.ravel(), minlength=len(p))[ids] for t in grad.T],
                axis=1,
            )
            g += np.stack([(dg * t).sum(1) for t in (nu, nv)], 1) * metric
        return energy.sum() + hold * (z @ z), g.ravel() + 2 * hold * z

    solved = minimize(
        fn,
        np.zeros(2 * len(ids)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": cycles, "ftol": 2e-10},
    )
    out = uv.copy()
    out[ids] = ref + solved.x.reshape(-1, 2) * metric
    return out


def chart_surface(atlas, field=None):
    data = (atlas.source.p if field is None else field)[atlas.inv]
    w = data.shape[1]
    angle = np.r_[atlas.angle, 180.0]

    def sample(uv):
        x, y = uv.T
        x = (x + 180) % 360 - 180
        j = np.minimum(w - 1, np.searchsorted(angle, x, side="right") - 1)
        h = angle[j + 1] - angle[j]
        t = ((x - angle[j]) / h)[:, None]
        i = np.clip(y.astype(int), 0, atlas.bottom - 1)
        k = i + (i >= atlas.latitude[0]) + (i >= atlas.latitude[1])
        v = (y - i)[:, None]
        j1 = (j + 1) % w
        a, b, c, d = data[k, j], data[k, j1], data[k + 1, j], data[k + 1, j1]
        p = a * (1 - t) + b * t
        q = c * (1 - t) + d * t
        return (
            p * (1 - v) + q * v,
            ((b - a) * (1 - v) + (d - c) * v) / h[:, None],
            q - p,
        )

    return sample


def redistribute(patch, faces, live, fields, symmetric=False):
    """Move vertices along a regular 3D patch and resample every key there.

    Optimise the quad angles and areas on the piecewise bilinear surface.
    Sample the result with cubic interpolation. Apply the same coordinates
    even to residual shape keys so that linear combinations still commute.
    The patch boundary must be fixed.
    """
    from scipy.ndimage import map_coordinates

    h, w = live.shape
    if patch.shape != (h, w, 3) or live[[0, -1]].any() or live[:, [0, -1]].any():
        raise ValueError("Expected a grid with a fixed boundary")

    def surface(uv):
        x, y = uv.T
        i = np.clip(y.astype(int), 0, h - 2)
        j = np.clip(x.astype(int), 0, w - 2)
        t = (x - j)[:, None]
        v = (y - i)[:, None]
        a, b, c, d = patch[i, j], patch[i, j + 1], patch[i + 1, j], patch[i + 1, j + 1]
        top = a + (b - a) * t
        bottom = c + (d - c) * t
        return top + (bottom - top) * v, (b - a) * (1 - v) + (d - c) * v, bottom - top

    uv = np.indices((h, w))[::-1].reshape(2, -1).T.astype(float)
    trial = balance(surface, uv, faces, live.ravel(), 92, 0.035)
    if symmetric:
        if not np.array_equal(live, live[:, ::-1]):
            raise ValueError("Asymmetric movable region")
        shift = (trial - uv).reshape(h, w, 2)
        trial = uv + 0.5 * (shift + shift[:, ::-1] * [-1, 1]).reshape(-1, 2)
    if np.any(trial < 0) or np.any(trial > [w - 1, h - 1]) or not np.isfinite(trial).all():
        raise ValueError("Flow crossed a fixed edge")
    coords = trial[live.ravel(), ::-1].T
    for values in fields:
        values[live] = np.stack(
            [
                map_coordinates(component, coords, mode="nearest")
                for component in values.transpose(2, 0, 1)
            ],
            axis=1,
        )
