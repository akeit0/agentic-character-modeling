"""Fit the mandibular arc to both halves of a registered drawing."""

import numpy as np

from ..mesh import smooth


def submental(mesh, curve):
    """Intersect sagittal triangles with depth stations on the return to the throat.

    Return facet IDs and barycentric coordinates so a changing contact may
    constrain the *material* while the next iteration measures the surface.
    """
    z, h = np.transpose(curve)
    p, f = mesh.p, mesh.f
    pick = f[
        (np.min(p[f, 0], 1) <= 0)
        & (np.max(p[f, 0], 1) >= 0)
        & (np.max(p[f, 1], 1) > min(h) - 0.33 * np.ptp(z))
    ]
    xz = p[pick][:, :, [0, 2]]
    system = np.concatenate((xz.transpose(0, 2, 1), np.ones((len(xz), 1, 3))), 1)
    ok = abs(np.linalg.det(system)) > 1e-8
    tri = pick[ok]
    w = np.linalg.inv(system[ok]) @ np.array([0 * z, z, 1 + 0 * z])
    y = np.sum(w * p[tri, 1, None], axis=1)
    rank = np.where((w.min(1) >= -1e-7) & (y > min(h) - 0.33 * np.ptp(z)), y, np.inf)
    ids = rank.argmin(0)
    sample = np.where(np.isfinite(rank.min(0)))[0]
    return sample, tri[ids[sample]], w[ids[sample], :, sample]


def basis(x, knots):
    # Each basis function integrates a unit increase in slope over a
    # finite interval. Non-negative coefficients forbid a second chin
    # corner. Start at zero slope so the opposing curves share a tangent.
    h = knots[1]
    g = np.maximum(0, np.array(x)[:, None] - knots[None, :] + h * 0.5)
    g = np.minimum(g, h) ** 2 * 0.5 / h + np.maximum(g - h, 0)
    g[:, 0] = np.where(x <= h * 0.5, x * x / h, x - h * 0.25)
    return g


def convex_turn(points, mesh, motion, datum, lip, height, nose, unit, stop):
    """Fit a single broad turn under the chin with a smooth displacement.

    An inward saddle here can produce two apparent contours on the same
    continuous mesh. Limit the support to the bone, allowing the profile to
    reverse towards the throat. Move the flesh below the mouth in elevation,
    retaining the measured sagittal depth, the oral margin and exact width.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import ConvexHull

    from ..fair import operators, relax_inward

    shift = motion[datum].mean(0)
    x, y, z = ((points - [0, height, nose] - shift) / unit).T
    end = stop - 0.72 * shift[2] / unit
    region = (y > 0.51) & (y < 1.026) & (z >= end)
    index = np.flatnonzero(region)
    planes = ConvexHull(points[index]).equations
    planes = planes[planes[:, 1] > 0.35]
    projected = (points[index] @ planes[:, :3].T + planes[:, 3]) / planes[:, 1]
    tangent = projected.argmax(1)
    gap = -projected.max(1)
    gain = (
        smooth(0.35, 0.55, planes[tangent, 1])
        * smooth(end, end + 0.09, z[index])
        * smooth(0.65, 0.81, y[index])
    )
    target = np.zeros(len(y))
    target[index] = gain * np.maximum(0, gap)
    available = (
        smooth(0.55, 0.79, y)
        * smooth(1.28, 1.07, y)
        * smooth(end - 0.22, end + 0.05, z)
        * smooth(0.03, -0.21, z)
    )
    available[lip] = 0
    rows = np.flatnonzero(available > 0.01)
    L, mass = operators(points, mesh.f)
    radius = 0.043 * unit
    M = diags(mass[rows] / (radius * available[rows]) ** 4)
    B = L[:, rows]
    lift = spsolve(B.T @ diags(1 / mass) @ B + M, M @ target[rows])
    out = points.copy()
    out[rows, 1] += lift
    # An interpolation of the convex support can still fold across an edge
    # of the delivery mesh. Preserve the measured centre and the jaw return.
    free = (
        smooth(0.63, 0.79, y)
        * smooth(1.20, 1.04, y)
        * smooth(stop - 0.046, stop + 0.084, z)
        * smooth(0.08, -0.15, z)
        * (0.1 + 0.9 * smooth(0.0, 0.14, abs(x)))
    )
    free[lip] = 0
    return relax_inward(out, mesh.f, free, unit)


def fair(mesh, chart, frame, underside):
    """Apply the same rule to rest and articulated forms, rebuilding deltas."""
    if not underside:
        return {}
    x, y, z = mesh.p.T
    unit = frame.crown
    datum = (
        (abs(x) < 0.065 * unit) & (y > frame.jaw - 0.032 * unit) & (z > frame.nose - 0.43 * unit)
    )
    if not datum.any():
        raise ValueError("No anterior chin support")
    stop = (min(t[0] for t in underside) - frame.nose) / unit + 0.046
    cfg = (datum, chart.lips, frame.eye[1], frame.nose, unit, stop)
    moved = {}
    base = mesh.p
    rest = convex_turn(base, mesh, np.zeros_like(base), *cfg)
    stats = {"rest": float(abs(rest - base).max())}
    for name in [*chart.cfg["moods"], *chart.cfg["speech"]]:
        motion = mesh.morph.get(name, np.zeros_like(base))
        q = convex_turn(base + motion, mesh, motion, *cfg)
        stats[name] = float(abs(q - base - motion).max())
        moved[name] = q - rest
    mesh.morph.update(moved)
    mesh.p = rest
    mesh.n = None
    return stats
