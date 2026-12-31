"""Measure four-corner folds in the moving plane of a quad."""

from itertools import combinations

import numpy as np

from .guard import area
from .topology import corner_indices


def panel_indices(f):
    """Recover the four perimeter edges of consistently paired triangles.

    Input comes from the ordered grids in the authoring tools. A successful
    match alone does not imply the triangles were intended as one quad.
    """
    a, b = np.asarray(f).reshape(-1, 2, 3).transpose(1, 0, 2)
    eq = a[:, :, None] == b[:, None, :]
    if not np.all(eq.sum((1, 2)) == 2):
        raise ValueError("Each triangle pair must share one edge")
    aa = (~eq.any(2)).argmax(1)
    bb = (~eq.any(1)).argmax(1)
    rows = np.arange(len(a))
    q = np.column_stack([a[rows, (aa - 1) % 3], a[rows, aa], a[rows, (aa + 1) % 3], b[rows, bb]])
    if not (
        np.array_equal(q[:, 0], b[rows, (bb + 1) % 3])
        and np.array_equal(q[:, 2], b[rows, (bb - 1) % 3])
    ):
        raise ValueError("Inconsistent winding")
    return q


def fields(crosses):
    # Normals of the triangles split at AC are exactly the two
    # corner normals at B and D. Compare those to one another as well.
    mean = crosses.mean(-2, keepdims=True)
    a = np.concatenate([crosses, crosses[..., 1:2, :]], axis=-2)
    b = np.concatenate([np.broadcast_to(mean, crosses.shape), crosses[..., 3:4, :]], axis=-2)
    return a, b


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def cosine(x):
    a, b = fields(area(x))
    return dot(a, b) / np.maximum(1e-20, np.sqrt(dot(a, a) * dot(b, b)))


def polynomial(start, end):
    # A corner cross product under linear interpolation is a quadratic.
    # The degree-four product in the local frame stays positive during
    # a rigid turn, even once the old plane faces away from the camera.
    a0, b0 = fields(area(start))
    a2, b2 = fields(area(end - start))
    a1, b1 = fields(area(end))
    a1 -= a0 + a2
    b1 -= b0 + b2
    return np.stack(
        [
            dot(a0, b0),
            dot(a0, b1) + dot(a1, b0),
            dot(a0, b2) + dot(a1, b1) + dot(a2, b0),
            dot(a1, b2) + dot(a2, b1),
            dot(a2, b2),
        ],
        -1,
    )


def vulnerable(start, end):
    """Return (face, test, blend, value) for every nonpositive minimum."""
    return nonpositive(polynomial(start, end))


def nonpositive(c):
    """Isolate possible extrema and test endpoint and interior values."""
    # The power to Bernstein transform is triangular. Positive
    # coefficients certify the whole interval by the convex hull property.
    degree = c.shape[-1] - 1
    if degree == 4:
        b0 = c[..., 0]
        b1 = b0 + c[..., 1] / 4
        b2 = b0 + c[..., 1] / 2 + c[..., 2] / 6
        b3 = b0 + 0.75 * c[..., 1] + 0.5 * c[..., 2] + 0.25 * c[..., 3]
        b4 = c.sum(-1)
        low = np.minimum.reduce([b0, b1, b2, b3, b4])
    else:
        from math import comb

        # Check in small degree without a large dense matrix product.
        low = c[..., 0].copy()
        for k in range(1, degree + 1):
            b = sum(c[..., i] * (comb(k, i) / comb(degree, i)) for i in range(k + 1))
            np.minimum(low, b, out=low)
    mask = low <= 0
    hits = []
    for i, j in zip(*np.nonzero(mask), strict=True):
        line = c[i, j]
        derivative = line[1:] * np.arange(1, degree + 1)
        roots = np.roots(derivative[::-1])
        candidates = [
            0.0,
            1.0,
            *(v.real for v in roots if abs(v.imag) < 1e-6 and 0 < v.real < 1),
        ]
        values = np.polynomial.polynomial.polyval(candidates, line)
        k = np.argmin(values)
        if values[k] <= np.max(np.abs(line)) * 1e-12:
            hits.append((int(i), int(j), float(candidates[k]), float(values[k])))
    return hits


def animation(mesh, quads, names, parents, limit=5):
    poses = {
        k: mesh.p
        + mesh.morph.get(k, 0)
        + sum(w * mesh.morph.get(t, 0) for t, w in parents.get(k, {}).items())
        for k in names
    }
    active = np.logical_or.reduce([np.any(p != mesh.p, axis=1) for p in poses.values()])
    faces = np.flatnonzero(np.any(active[quads], axis=1))
    if not len(faces):
        raise ValueError("No active quads")
    points = corner_indices(quads[faces])
    samples = {k: p[points] for k, p in poses.items()}
    pairs = {}
    for a, b in combinations(samples, 2):
        hits = vulnerable(samples[a], samples[b])
        if hits:
            pairs[(a or "rest") + "/" + (b or "rest")] = {
                "count": len(hits),
                "examples": [[int(faces[i]), test, t] for i, test, t, _ in hits[:limit]],
            }
    return {
        "active": len(faces),
        "tested": len(names) * (len(names) - 1) // 2,
        "folds": sum(t["count"] for t in pairs.values()),
        "pairs": pairs,
    }


def divide(mesh, poses, threshold=0.08):
    """Select diagonals by their agreement with adjacent moving faces.

    Reassess all affected vertices after each change. Reject candidates
    with a narrow triangle or a turned-back corner on any target.
    """
    from ..mesh import unit
    from .topology import ratio

    p = np.array(poses)
    q = mesh.quads.copy()
    f = mesh.f.copy()

    def grade(f):
        a, b, c = p[:, f].transpose(2, 0, 1, 3)
        raw = np.cross(c - a, b - a)
        n = np.zeros_like(p)
        for i in range(len(p)):
            for j in range(3):
                np.add.at(n[i], f[:, j], raw[i])
        return np.sum(unit(n)[:, f].mean(2) * unit(raw), axis=2).min(0)

    for _ in range(16):
        r = grade(f)
        bad = np.flatnonzero(r < threshold)
        if len(bad) == 0:
            break
        sites = np.isin(q, f[bad]).any(1)

        def loss(s):
            return np.sum(np.maximum(0, threshold - s) ** 2)

        best = loss(r)
        loc = None
        for i in np.flatnonzero(sites):
            alt = np.roll(q[i], 1)
            g = alt[[0, 1, 2, 0, 2, 3]].reshape(2, 3)
            if np.min(cosine(p[:, corner_indices(alt[None])])) < 0.045:
                continue
            if np.max([ratio(u, g) for u in p]) > 9.9:
                continue
            tmp = f.copy()
            tmp[2 * i : 2 * i + 2] = g
            cost = loss(grade(tmp))
            if cost < best - 1e-11:
                loc = i
                best = cost
        if loc is None:
            break
        q[loc] = np.roll(q[loc], 1)
        f[loc * 2 : loc * 2 + 2] = q[loc][[0, 1, 2, 0, 2, 3]].reshape(2, 3)
    mesh.f = f
    mesh.quads = q
    return mesh


def as_panels(m):
    """Mark a designed strip of quads, retaining its original diagonal."""
    m.quads = panel_indices(m.f)
    m.f = m.quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return m


def seat_roll(liner, rims, parents):
    """Find one least-displacement rest placement for a moving rolled edge.

    The common opening, outer lash boundary, key deltas and layout stay
    unchanged. Active constraints include exact interior minima over all
    key pairs, the adjacent triangles and both banks of the lid.
    """

    from .ocular import displaced

    names = ["", *liner.morph]
    p = np.asarray([displaced(liner, {key: 1, **parents.get(key, {})})[0] for key in names])
    q = liner.quads
    # Before extending the outer ink, each eye starts with its waterline.
    locked = np.zeros(len(liner.p), bool)
    for j, rim in enumerate(rims):
        locked[j * (len(liner.p) // 2) + np.arange(rim.size - 2)] = True
        locked[liner.attrs["lashBoundary"][j]] = True
    offset = np.zeros_like(liner.p)
    active = set()
    weights = list(np.eye(len(p)))
    for _ in range(6):
        samples = (p + offset)[:, corner_indices(q)]
        failed = False
        for i, j in combinations(range(len(samples)), 2):
            hits = vulnerable(samples[i], samples[j])
            for f, _, t, _ in hits:
                failed = True
                active.add(f)
                if 0 < t < 1:
                    key = np.zeros(len(p))
                    key[i], key[j] = 1 - t, t
                    weights.append(key)
        if not failed:
            liner.p += offset
            liner.n = None
            return {"panels": len(active), "travel": float(np.linalg.norm(offset, axis=1).max())}
        vertices = np.unique(q[sorted(active)])
        free = vertices[~locked[vertices]]
        if not len(free):
            raise ValueError("Fold confined to fixed waterline")
        _project_roll(p, q, liner.f, offset, free, weights)
    raise ValueError("Roll did not converge between lid poses")


def _project_roll(p, q, faces, offset, free, weights):
    from scipy.optimize import minimize

    # Retain triangles touching the transition between two radial counts.
    local = q[np.isin(q, free).any(1)]
    triangles = faces[np.isin(faces, free).any(1)]
    cells = corner_indices(local)
    shapes = np.unique(np.stack(weights), axis=0) @ p.reshape(len(p), -1)
    shapes = shapes.reshape(-1, *p.shape[1:])
    ref = area(shapes[:, triangles])
    lower = 0.35 * dot(ref, ref)
    origin = shapes[:, cells]
    original = area(origin).mean(2)
    normal = original / np.maximum(dot(original, original)[..., None], 1e-12)

    def margins(x):
        d = np.zeros_like(offset)
        d[free] = x.reshape(-1, 3)
        points = origin + d[cells]
        agreement = cosine(points)
        # A feasible solution cannot collapse the panel for an instant
        # and reappear on the other side of its mean plane.
        area_margin = dot(area(points), normal[:, :, None, :])
        now = area(shapes[:, triangles] + d[triangles])
        return np.r_[
            (agreement - 0.06).ravel(),
            (area_margin - 0.06).ravel(),
            (dot(now, now) / np.maximum(lower, 1e-12) - 1).ravel(),
        ]

    result = minimize(
        lambda x: (x @ x, 2 * x),
        offset[free].ravel(),
        jac=True,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": margins}],
    )
    if not result.success:
        raise ValueError(f"Infeasible roll across lid poses ({result.message})")
    offset[free] = result.x.reshape(-1, 3)
