"""Thin plate fairing in the mesh metric with fixed landmark neighborhoods."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .mesh import smooth


def operators(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mass = np.bincount(f.ravel(), np.repeat(area2 / 6, 3), minlength=len(p))
    face_i, face_j = np.roll(f, 1, axis=1), np.roll(f, -1, axis=1)
    d0 = p[face_i] - p[f]
    d1 = p[face_j] - p[f]
    cot = 0.5 * (d0 * d1).sum(2) / np.maximum(1e-8, area2[:, None])
    matrix = coo_matrix(
        (cot.ravel(), (face_i.ravel(), face_j.ravel())), shape=(len(p), len(p))
    ).tocsr()
    weights = matrix + matrix.T
    return (diags(weights.sum(1).A1) - weights).tocsr(), np.maximum(mass, 0.01)


def thin_plate(p, triangles, width, threshold=0.12, *, hinges=()):
    free = np.flatnonzero(width > threshold)
    if not len(free):
        return p.copy()
    L, mass = operators(p, triangles)
    active = np.unique(L[:, free].nonzero()[0])
    if len(hinges):
        # An open rim fixes its own position but has no exterior triangles
        # from which to estimate the incoming derivative. Leave it free.
        active = np.setdiff1d(active, hinges)
    D = L[active]
    B = D[:, free].T @ diags(1 / mass[active])
    penalty = mass[free] / width[free] ** 4
    step = spsolve(B @ D[:, free] + diags(penalty), -(B @ (D @ p)))
    out = p.copy()
    out[free] += step
    return out


def shared_edges(f, count):
    """One oriented edge and the two opposing vertices for each internal hinge."""
    edges = np.vstack([f, np.roll(f, 1, axis=1), np.roll(f, 2, axis=1)])
    i, j, k = edges.T
    key = np.minimum(i, j).astype("int64") * np.int64(count) + np.maximum(i, j)
    index = np.argsort(key)
    hit = np.flatnonzero(np.diff(key[index]) == 0)
    if np.any(np.diff(hit) == 1):
        raise ValueError("Branched edge in surface")
    left, right = index[hit], index[hit + 1]
    return i[left], j[left], k[left], k[right]


def flexure(x, f):
    # Slopes of a height field jump only in the direction perpendicular
    # to a common edge. The energy of the jumps is zero for any plane,
    # even at the moving lip opening (no ghost boundary or flat tangent).
    a, b, c = x[f].transpose(1, 0, 2)
    e, d = b - a, c - a
    area = e[:, 0] * d[:, 1] - d[:, 0] * e[:, 1]
    if np.min(abs(area)) < 1e-8 or np.any(area * area[0] <= 0):
        raise ValueError("Not a height chart")
    mass = np.bincount(f.ravel(), np.repeat(abs(area) / 6, 3), minlength=len(x))
    i, j, k, t = shared_edges(f, len(x))
    v = x[j] - x[i]
    length = np.linalg.norm(v, axis=1)

    def weights(a):
        delta = x[a] - x[i]
        u = np.sum(delta * v, axis=1) / length**2
        dist = abs(delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / length
        return (u - 1) / dist, -u / dist, 1 / dist, dist

    u, vv, q, h = weights(k)
    w, b, r, g = weights(t)
    ids = np.stack([i, j, k, t], 1)
    values = np.stack([u + w, vv + b, q, r], 1) * np.sqrt(2 * length / (h + g))[:, None]
    H = coo_matrix(
        (values.ravel(), (np.repeat(np.arange(len(ids)), 4), ids.ravel())),
        shape=(len(ids), len(x)),
    ).tocsr()
    return H, mass


def smooth_z(p, f, width, closed=None, *, paired=False):
    """Fair a depth chart, keeping its planar coordinates and any paired seam."""
    free = width > 0.12
    active = np.flatnonzero(free)
    if not len(active):
        return p.copy()
    if paired:
        # A single diagonal direction biases the estimated depth, even
        # when the input is perfectly symmetric. Minimize the mean
        # bending energy of the two complementary triangulations on the
        # same unknowns. Do not assume that a pose should be symmetric.
        from scipy.sparse import vstack

        from .face.topology import restore

        q = restore(f)
        larger = np.zeros(len(p), bool)
        larger[q[np.any(free[q], axis=1)]] = True
        q = q[np.any(larger[q], axis=1)]

        def chart(order):
            return flexure(p[:, :2], q[:, order].reshape(-1, 3))

        left, lm = chart([0, 1, 2, 0, 2, 3])
        right, rm = chart([1, 2, 3, 1, 3, 0])
        H = vstack([left, right], format="csr") * np.sqrt(0.5)
        m = (lm + rm) * 0.5
        if not np.all(larger[free]):
            raise ValueError("Uncovered active vertex in depth chart")
    else:
        subset = np.any(free[f], axis=1)
        larger = np.zeros(len(p), bool)
        larger[f[subset]] = True
        faces = f[np.any(larger[f], axis=1)]
        H, m = flexure(p[:, :2], faces)
    labels = np.arange(len(p))
    if closed is not None:
        if not np.array_equal(free[closed[0]], free[closed[1]]) or not np.allclose(
            p[closed[0]], p[closed[1]]
        ):
            raise ValueError("Mismatched seam for the depth solve")
        labels[closed[1]] = closed[0]
    cols, inv = np.unique(labels[active], return_inverse=True)
    E = coo_matrix((np.ones(len(active)), (active, inv.ravel())), shape=(len(p), len(cols))).tocsr()
    B = H @ E
    penalty = np.bincount(inv.ravel(), weights=m[active] / width[active] ** 4)
    K = B.T @ B + diags(penalty)
    dz = spsolve(K, -(B.T @ (H @ p[:, 2])))[inv.ravel()]
    q = p.copy()
    q[active, 2] += dz
    return q


def settle_lids(skin, chart, spec):
    """Distribute the opening displacement from the rim into the brow/cheek.

    Freeze the actual rim and both image-plane coordinates. Each solution
    is a complete pose before subtracting any corrective's parent shapes.
    """
    x, y, z = skin.p.T
    a = abs(x)
    u, v = skin.p[chart.rims[0]]
    top = np.interp(a, u[:, 0], u[:, 1])
    bottom = np.interp(a, v[:, 0], v[:, 1])
    front = smooth(*spec["depth"], z) * smooth(*spec["outer"], a)

    def strip(region, distance):
        return (
            front
            * smooth(*region["level"], y)
            * smooth(*region["edge"], distance)
            * smooth(*region["inner"], a)
            * region["width"]
        )

    above = strip(spec["above"], top - y)
    below = strip(spec["below"], y - bottom)
    fixed = np.concatenate(chart.rims).ravel()
    above[fixed] = below[fixed] = 0
    layers = {}
    for key, d in skin.morph.items():
        stem = key[:-1] if key.endswith(("L", "R")) else key
        if stem not in spec["layers"]:
            continue
        v = d + sum(w * skin.morph[k] for k, w in chart.parents.get(key, {}).items())
        scale = np.sqrt(min(1.0, np.max(np.abs(v[:, 1])) / spec["travel"]))
        width = (above + below * spec["layers"][stem]) * scale
        if key != stem:
            width[(x > 0) != (key[-1] == "L")] = 0
        # One bilateral corrective shares a single displacement field.
        # Both diagonals must contribute to that symmetric solve. A
        # unilateral key uses only the actual triangles of its own side.
        solved = smooth_z(skin.p + v, skin.f, width, paired=key == stem)
        layers[key] = solved - skin.p
    for key, d in layers.items():
        skin.morph[key] = d - sum(
            w * layers.get(k, skin.morph[k]) for k, w in chart.parents.get(key, {}).items()
        )


def inward(p, f, mask, length):
    """Signed fold about a shared edge with X and Z held fixed.

    A positive tetrahedron volume means the other tip is in front of
    the first triangle. The volume is linear in the four heights. Scale
    it by edge length / product of doubled face areas to recover the sine
    of the rest turn. Use the same scale during displacement.
    """
    cells = np.column_stack(shared_edges(f, len(p)))
    w = mask[cells].min(axis=1)
    cells = cells[w > 0]
    a, b, c, d = p[cells].transpose(1, 0, 2)
    u = np.cross(c - a, b - a)
    v = np.cross(b - a, d - a)
    h = np.cross(d - a, c - a)[:, 1]
    deriv = np.stack([-u[:, 1] - v[:, 1] - h, h, v[:, 1], u[:, 1]], 1)
    A, B = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    if np.any(A * B < 1e-12):
        raise ValueError("Collapsed hinge")
    # No vertical correction on vertical surfaces, or across the throat.
    alignment = np.minimum(u[:, 1] / A, v[:, 1] / B)
    gain = smooth(0.35, 0.51, alignment) * np.sqrt(w[w > 0] * (A + B) / 2)
    use = gain > 0.01
    weights = gain * length * np.linalg.norm(b - a, axis=1) / (A * B)
    data = (weights[:, None] * deriv)[use]
    return coo_matrix(
        (data.ravel(), (np.repeat(np.arange(len(data)), 4), cells[use].ravel())),
        shape=(len(data), len(p)),
    ).tocsr()


def relax_inward(p, f, mask, span):
    """Penalise only inward turns, with a smooth, local displacement."""
    movable = np.flatnonzero(mask > 0.01)
    C = inward(p, f, mask, 0.25 * span)
    if not C.shape[0]:
        return p
    L, mass = operators(p, f)
    L = L[:, movable]
    loss = diags(mass[movable] / mask[movable] ** 2)
    loss += (0.03 * span) ** 4 * (L.T @ diags(1 / mass) @ L)
    base = C @ p[:, 1]
    C = C[:, movable]

    def energy(y):
        residual = np.maximum(0, base + C @ y)
        return residual @ residual + y @ (loss @ y)

    y = np.zeros(len(movable))
    for _ in range(14):
        active = base + C @ y > 0
        B = C[active]
        step = spsolve(loss + B.T @ B, -B.T @ base[active]) - y
        score = energy(y)
        # The active set can change in the middle of a step.
        for _ in range(6):
            if energy(y + step) < score:
                y += step
                break
            step *= 0.5
        else:
            break
        if np.max(abs(step)) < span * 1e-7:
            break
    out = p.copy()
    out[movable, 1] += y
    return out
