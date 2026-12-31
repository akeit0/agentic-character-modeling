"""Relocate edit vertices on and near a registered moving quad cage."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix

from ..mesh import unit


def stencil(p, q, cycles=8):
    a, b, c, d = p[q].transpose(1, 0, 2)
    normal = np.cross(a - c, b - d)
    # Patches compressed nearly to lines still get a length scale, taken
    # from both diagonals. Only use panel edges to diffuse the target size.
    gross = ((a - c) ** 2 + (b - d) ** 2).sum(1) * 0.25
    area = np.maximum(np.linalg.norm(normal, axis=1) * 0.5, 0.36 * gross)
    i, j = q.ravel(), np.roll(q, 1, 1).ravel()
    n = len(p)
    weights = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    weights += weights.T
    scale = np.maximum(1, weights.sum(axis=1).A1)
    degree = np.maximum(1, np.bincount(i, minlength=n))
    average = np.bincount(i, np.repeat(np.log(np.maximum(area, 1e-8)), 4), minlength=n) / degree
    for _ in range(cycles):
        average = (average + weights @ average / scale) * 0.5
    lengths = np.exp(average * 0.5)
    points = np.stack([np.bincount(i, np.repeat(v, 4), minlength=n) for v in normal.T], 1)
    return unit(normal), unit(points), lengths


def objective(points, cells, active, slide, normal, growth=0.07, *, planes=None):
    idx = np.flatnonzero(active)
    v = points.copy()
    face, axis, length = stencil(v, cells)
    if planes is not None:
        face = planes
    local = active[cells].any(1)
    q = cells[local]
    size = length[q].mean(1) ** 2
    order = np.arange(q.size).reshape(q.shape)
    after = np.roll(order, -1, axis=1).ravel()
    before = np.roll(order, 1, axis=1).ravel()
    row = q.ravel()
    nx, ny, nz = np.repeat(face[local], 4, axis=0).T
    target = np.repeat(size, 4)
    lim = target * 0.24
    source = points[idx]
    gain = length[idx, None]
    lateral = np.broadcast_to(slide, (len(v),))[idx, None]
    lift = np.broadcast_to(normal, (len(v),))[idx, None]
    directions = axis[idx]

    def fn(z):
        d = z.reshape(-1, 3)
        v[idx] = source + d * gain
        x, y, w = v[row].T
        a, b, c = [s[after] - s for s in (x, y, w)]
        l, m, n = [s[before] - s for s in (x, y, w)]
        jac = (b * n - c * m) * nx + (c * l - a * n) * ny + (a * m - b * l) * nz
        eng = 0.5 * (a * a + b * b + c * c + l * l + m * m + n * n)
        inv = 1 / np.maximum(lim, jac)
        extra = np.maximum(0, lim - jac) * inv
        factor = inv * (1 + extra + 0.5 * extra**2) + growth / target
        energy = (eng + growth * target) * factor
        e = -(eng + growth * target) * (1 + extra) * inv**2

        def scatter(u, t, cu, ct):
            A = u * factor + cu * e
            B = t * factor + ct * e
            values = A[before] - A + B[after] - B
            return np.bincount(row, values, minlength=len(v))[idx]

        g = np.stack(
            [
                scatter(a, l, m * nz - n * ny, c * ny - b * nz),
                scatter(b, m, n * nx - l * nz, a * nz - c * nx),
                scatter(c, n, l * ny - m * nx, b * nx - a * ny),
            ],
            1,
        )
        dz = (directions * d).sum(1)[:, None]
        hold = lateral * d + (lift - lateral) * dz * directions
        return energy.sum() + (d * hold).sum(), (g * gain + 2 * hold).ravel()

    def unpack(z):
        out = points.copy()
        out[idx] += z.reshape(-1, 3) * gain
        return out

    return fn, unpack


def relax(p, q, active, cycles=25, slide=0.48, normal=14, growth=0.07, **opts):
    if not active.any() or not cycles:
        return p.copy()
    fn, unpack = objective(p, q, active, slide, normal, growth, **opts)
    result = minimize(
        fn,
        np.zeros(3 * int(active.sum())),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": cycles, "ftol": 1e-12, "maxcor": 8},
    )
    return unpack(result.x)
