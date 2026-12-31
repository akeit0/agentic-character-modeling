"""Fit existing locks without changing topology or moving individual hairs.

For translation along Z, two projected triangles have a common polygon.
The worst depth ordering occurs at a vertex of that polygon. Check both
sets of corners and all edge crossings. This works on coarse ribbons too.
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import cKDTree

from ..face.ocular import displaced
from ..face.shapes import labels
from ..mesh import BASIS, normals
from .inspection import episodes


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def candidates(a, b, gap):
    """Broad phase with projected radii, then one-sided 3-D bounds."""

    def bounds(t):
        lo = t.min(1)
        hi = t.max(1)
        return (hi + lo) / 2, (hi - lo) / 2

    c, r = bounds(a)
    x, h = bounds(b)
    tree = cKDTree(x[:, :2])
    rmax = np.linalg.norm(r[:, :2], axis=1) + np.linalg.norm(h[:, :2], axis=1).max()
    groups = tree.query_ball_point(c[:, :2], rmax)
    ai = np.repeat(np.arange(len(c)), list(map(len, groups)))
    bi = np.concatenate(groups).astype(int)
    d = c[ai] - x[bi]
    width = r[ai] + h[bi]
    mask = (abs(d[:, :2]) <= width[:, :2]).all(1) & (d[:, 2] < width[:, 2] + gap)
    return ai[mask], bi[mask]


def barycentric(tri, p):
    a = tri[:, 0]
    u, v = tri[:, 1] - a, tri[:, 2] - a
    w = p - a
    det = cross(u, v)
    ok = abs(det) > 1e-9
    det = np.where(ok, det, 1)
    x, y = cross(w, v) / det, cross(u, w) / det
    weights = np.stack([1 - x - y, x, y], 1)
    return weights, ok & (weights.min(1) >= -1e-7)


def overlaps(moving, fixed, gap):
    """Return (triangle index, barycentrics, required shift). Front is +Z."""
    i, j = candidates(moving, fixed, gap)
    if not len(i):
        return
    a, b = moving[i], fixed[j]

    def contacts(x, y, ok):
        h = gap + (b[:, :, 2] * y - a[:, :, 2] * x).sum(1)
        valid = ok & (h > 0)
        if valid.any():
            yield i[valid], x[valid], h[valid]

    flat = np.broadcast_to(np.eye(3), (len(i), 3, 3))
    for k in range(3):
        w, ok = barycentric(a, b[:, k])
        yield from contacts(w, flat[:, k], ok)
        w, ok = barycentric(b, a[:, k])
        yield from contacts(flat[:, k], w, ok)
        u = a[:, (k + 1) % 3] - a[:, k]
        for t in range(3):
            v = b[:, (t + 1) % 3] - b[:, t]
            z = b[:, t] - a[:, k]
            det = cross(u, v)
            ok = abs(det) > 1e-9
            det = np.where(ok, det, 1)
            s, r = cross(z, v) / det, cross(z, u) / det
            ok &= (s >= 0) & (s <= 1) & (r >= 0) & (r <= 1)
            w = flat[:, k] + s[:, None] * (flat[:, (k + 1) % 3] - flat[:, k])
            q = flat[:, t] + r[:, None] * (flat[:, (t + 1) % 3] - flat[:, t])
            yield from contacts(w, q, ok)


def cover(meshes, profile, keys, part, sign):
    """Collect each distinct moving support triangle once."""
    bank = []
    for name in keys:
        m = meshes[name]
        for pose, w in episodes(profile):
            p, f = displaced(m, w)
            if pose != "rest":
                f = f[np.any((p != m.p).any(1)[f], axis=1)]
            tri = p[f]
            live = (tri.max(1)[:, :2] >= part.p.min(0)[:2]).all(1) & (
                tri.min(1)[:, :2] <= part.p.max(0)[:2]
            ).all(1)
            if live.any():
                bank.append(tri[live])
    return np.unique(np.vstack(bank), axis=0) * [1, 1, sign] if bank else None


def bend(v, weights, targets):
    """One nonnegative spline per whole lock. Clamp the root and free the tip."""
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 10), np.ones(3)]
    count = len(knots) - 4
    b = BSpline(knots, np.eye(count), 3)(v)
    op = weights @ b[:, 2:]
    # Sum of curvature and amplitude. Solve only for binding constraints.
    d = np.diff(np.eye(count), n=2, axis=0)[:, 2:]
    stiffness = d.T @ d + np.eye(count - 2) * 0.045
    x = np.zeros(count - 2)
    keep = set()
    for _ in range(20):
        lack = targets - op @ x
        if lack.max() < 1.0e-6:
            return b[:, 2:] @ x
        keep.add(int(lack.argmax()))
        index = sorted(keep)
        mat = op[index]
        rhs = targets[index]
        result = minimize(
            lambda q: (q @ stiffness @ q, 2 * stiffness @ q),
            x,
            method="SLSQP",
            jac=True,
            constraints=[LinearConstraint(mat, rhs, np.inf)],
            bounds=[(0, None)] * len(x),
            tol=1.0e-9,
        )
        if not result.success:
            raise ValueError("Hair contact at a fixed root")
        x = result.x
    raise ValueError("Hair contact solve did not converge")


def drape(part, barrier, direction, *, rigid=False, margin=0.6):
    from scipy.sparse import csr_matrix

    p = part.p
    records = list(overlaps(p[part.f] * [1, 1, direction], barrier, margin))
    if not records:
        return np.zeros(len(p)), 0
    rows, w, h = map(np.concatenate, zip(*records, strict=True))
    if rigid:
        return np.full(len(p), direction * h.max()), len(h)
    c = labels(part)
    shift = np.zeros(len(p))
    idx = part.f[rows]
    matrix = csr_matrix(
        (w.ravel(), idx.ravel(), np.arange(len(rows) + 1) * 3), shape=(len(rows), len(p))
    )
    for island in np.unique(c[idx]):
        mask = c == island
        active = mask[idx[:, 0]]
        shift[mask] = bend(part.uv[mask, 1], matrix[active][:, mask], h[active])
    return shift * direction, len(h)


def fit(packet):
    meshes = packet.meshes()
    report = {}
    for name, keys, direction, rigid in [
        ("Fringe", ["Face", "KohlL", "KohlR", "Brows"], 1, False),
        ("Ribbons", ["Ears"], -1, True),
    ]:
        m = meshes[name]
        wall = cover(meshes, packet.profile, keys, m, direction)
        if wall is None:
            continue
        z, active = drape(m, wall, direction, rigid=rigid)
        if active:
            p = next(t for t in packet.doc["meshes"] if t["name"] == name)["primitives"][0]
            attr = p["attributes"]
            xyz = packet.array(attr["POSITION"])
            xyz[:, 2] += z * packet.profile["scale"]
            packet.replace(attr["POSITION"], xyz)
            if not rigid:
                m.p[:, 2] += z
                packet.replace(attr["NORMAL"], normals(m.p, m.f) * BASIS)
        report[name] = {"constraints": active, "max": float(abs(z).max())}
    return report
