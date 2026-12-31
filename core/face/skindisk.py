"""Unfold an animated head without duplicating seams or crossing lid banks."""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from ..mesh import smooth
from .stitches import boundary


def loops(f):
    edges = boundary(f)
    links = dict(edges)
    if len(links) != len(edges):
        raise ValueError("Branched boundary")
    result = []
    while links:
        start = next(iter(links))
        ring = [start]
        current = links.pop(start)
        while current != start:
            ring.append(current)
            current = links.pop(current)
        result.append(np.asarray(ring, dtype=int))
    return sorted(result, key=lambda k: -len(k))


def wedge(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def det(uv, f):
    a, b, c = uv[f].transpose(1, 0, 2)
    return wedge(c - a, b - a)


def quadscale(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1)


def initial(p, f, weight):
    cut = loops(f)
    neck = max(cut, key=lambda a: p[a, 1].mean())
    holes = [hole for hole in cut if hole is not neck]
    neck = np.roll(neck, -np.argmin(p[neck, 2]))
    loop = p[neck]
    delta = np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1)
    theta = 2 * np.pi * (np.cumsum(delta) - delta[0]) / np.sum(delta)
    # Align the weighted first harmonic to the lateral axis.
    r = np.column_stack([-np.sin(theta), -np.cos(theta)])
    x = r.T @ (loop[:, 0] * delta)
    x = x / np.linalg.norm(x)
    ring = r @ np.array([[x[0], -x[1]], [x[1], x[0]]])
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    k = np.roll(f, -1, axis=1).ravel()
    d = p[j] - p[i]
    e = p[k] - p[i]
    u = np.linalg.norm(d, axis=1)
    v = np.linalg.norm(e, axis=1)
    # Positive weights at every corner, independent of obtuse angles.
    dot = (d * e).sum(1)
    t = np.linalg.norm(np.cross(d, e), axis=1) / np.maximum(1.0e-12, u * v + dot)
    edge = [i, i]
    nb = [j, k]
    vals = [t / u, t / v]
    n = len(p)
    fans = []
    for hole in holes:
        ghost = np.full(len(hole), n)
        ds = np.linalg.norm(p[hole] - p[np.roll(hole, 1)], axis=1)
        extent = np.sum(ds) / (2 * np.pi)
        w = 0.7 * (ds + np.roll(ds, -1)) / (2 * extent**2)
        edge.extend([hole, ghost])
        nb.extend([ghost, hole])
        vals.extend([w, w])
        fans.append(np.stack([np.roll(hole, -1), hole, ghost], axis=1))
        n += 1
    W = coo_matrix(
        (np.concatenate(vals), (np.concatenate(edge), np.concatenate(nb))), shape=(n, n)
    ).tocsr()
    free = np.setdiff1d(np.arange(n), neck)
    uv = np.zeros((n, 2))
    uv[neck] = ring
    areas = quadscale(p, f)

    def lump(value):
        return np.bincount(f.ravel(), weights=np.repeat(value, 3), minlength=len(p))

    target = lump(areas) * weight**2
    bias = np.zeros(len(p))
    for _ in range(3):
        # Redistribute samples while preserving a positive weight on
        # both directions of every edge, including temporary closures.
        z = np.r_[bias, [bias[h].mean() for h in holes]]
        diff = z[W.indices] - np.repeat(z, np.diff(W.indptr))
        A = W.copy()
        A.data *= np.exp(np.clip(diff, -2, 2))
        laplace = diags(A.sum(1).A1) - A
        uv[free] = 0
        uv[free] = spsolve(laplace[free, :][:, free], -(laplace[free] @ uv))
        area = det(uv, f)
        if np.any(area <= 0):
            raise ValueError("Expected a disk with non-degenerate skin faces")
        bias += 0.45 * np.log(lump(area) / target)
    return uv, neck, np.vstack([f, *fans])


def frame_map(p, faces, nskin):
    # A tangent basis per triangle. Rows map the three samples
    # to finite derivatives in two orthogonal unit directions.
    f = faces[:nskin]
    a, b, c = p[f].transpose(1, 0, 2)
    x = c - a
    y = b - a
    length = np.linalg.norm(x, axis=1)
    h = np.linalg.norm(np.cross(x, y), axis=1) / length
    base = (y * x).sum(1) / length
    # Virtual closure across eye and mouth. Separate the seals for a
    # true UV loop, even when the tissue borders touch at rest.
    t = faces[nskin:]
    b, a = p[t[:, :2]].transpose(1, 0, 2)
    extra = np.linalg.norm(b - a, axis=1)
    radius = np.bincount(t[:, 2], weights=extra)[t[:, 2]] / (2 * np.pi)
    S = np.zeros((len(faces), 2, 3))
    # uv differential p[c]-p[a] has coordinates (len,0)
    # p[b]-p[a] has coordinates (offset,height).
    # Virtual triangles extend perpendicular to each boundary edge.
    x = S[:nskin]
    x[:, 0, 2] = 1 / length
    x[:, 1, 1] = 1 / h
    x[:, 1, 2] = -base / (length * h)
    ghost = S[nskin:]
    ghost[:, 0, 1] = -1 / extra
    ghost[:, 1, 1] = -0.5 / radius
    ghost[:, 1, 2] = 1 / radius
    S[:, :, 0] = -S[:, :, 1] - S[:, :, 2]
    return S, np.r_[h * length, extra * radius]


def sd_energy(J):
    d = wedge(J[:, 0], J[:, 1])
    return (J * J).sum((1, 2)) * (1 + 1 / d**2)


def optimize(m, u, neck, faces, weight, steps=18):
    free = np.setdiff1d(np.arange(len(u)), neck)
    S, size = frame_map(m.p, faces, len(m.f))
    w = np.r_[weight, np.ones(len(u) - len(weight))]
    caps = faces[len(m.f) :]
    for center in range(len(weight), len(u)):
        w[center] = np.mean(weight[caps[caps[:, 2] == center, 1]])
    rho = w[faces].mean(1)
    rho *= np.sqrt(np.pi * 2 / ((size * rho**2).sum()))
    S /= rho[:, None, None]
    size = size * rho**2
    # Scalar unknowns in each coordinate. Factorize once per step.
    i = np.repeat(faces, 3, axis=1).ravel()
    j = np.tile(faces, (1, 3)).ravel()
    J = S @ u[faces]
    for _ in range(steps):
        U, s, V = np.linalg.svd(J)
        R = U @ V
        inv = 1 / s
        slope = 1 + inv * (1 + inv * (1 + inv))
        W = (U * slope[:, None, :]) @ U.transpose(0, 2, 1)
        tmp = S.transpose(0, 2, 1) @ (size[:, None, None] * W)
        A = coo_matrix(((tmp @ S).ravel(), (i, j)), shape=(len(u), len(u))).tocsr()
        val = (tmp @ (R - J)).reshape(-1, 2)
        g = np.column_stack(
            [np.bincount(faces.ravel(), weights=r, minlength=len(u)) for r in val.T]
        )
        direction = np.zeros_like(u)
        direction[free] = spsolve(A[free][:, free], g[free])
        d = S @ direction[faces]
        old = sd_energy(J) @ size
        alpha = 1.0
        while alpha > 1e-8:
            step = alpha * d
            new = J + step
            # The three Bernstein coefficients of det(J+t*step)
            # must stay positive, including between the two iterates.
            if np.all(wedge(new[:, 0], new[:, 1]) > 0) and np.all(
                wedge(J[:, 0], new[:, 1]) + wedge(new[:, 0], J[:, 1]) > 0
            ):
                value = sd_energy(new) @ size
                if value < old:
                    break
            alpha *= 0.5
        else:
            break
        u += alpha * direction
        J = S @ u[faces]
    return u


def chart(m):
    x, y, z = m.p.T
    face = smooth(40, 95, z) * smooth(410, 354, y) * smooth(145, 228, y)
    front = smooth(30, 103, z)
    eye = front * smooth(80, 10, abs(y - 241)) * smooth(115, 72, abs(x))
    mouth = front * smooth(56, 6, abs(y - 354)) * smooth(81, 29, abs(x))
    weight = 1 + 1.55 * face + 1.2 * (eye + mouth)
    u, neck, faces = initial(m.p, m.f, weight)
    u = optimize(m, u, neck, faces, weight)
    # Certify after quantization and before dropping the virtual fans.
    uv = np.asarray(0.5 + 0.49 * u, dtype="f").astype(float)
    if not np.all(det(uv, faces) > 0):
        raise ValueError("Fold in exported head UV")
    return uv[: len(m.p)]


def bake(m, fields, layer, size=2560, base=(255, 255, 255)):
    """Sample any rest-pose attributes at texel centres on the real surface."""
    scene = EmbreeScene()
    xy = np.column_stack([m.uv * size, np.zeros(len(m.p))])
    _geometry = TriangleMesh(scene, xy.astype("f"), m.f.astype("i"))
    base = np.asarray(base, float)
    result = np.broadcast_to(base, (size, size, 3)).astype("B").copy()
    blank = np.ones((size, size), bool)
    for block in np.array_split(np.arange(size), max(1, size // 64)):
        y, x = np.meshgrid(block, np.arange(size), indexing="ij")
        start = np.column_stack([x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size)]).astype("f")
        rays = np.broadcast_to([0, 0, -1], start.shape).astype("f")
        h = scene.run(start, rays, output=1)
        valid = h["primID"] >= 0
        row, col = y.ravel()[valid], x.ravel()[valid]
        blank[row, col] = False
        ids = m.f[h["primID"][valid]]
        u, v = h["u"][valid], h["v"][valid]
        bary = np.column_stack([1 - u - v, u, v])
        z = np.sum(m.p[ids, 2] * bary, axis=1)
        keep = z > 42
        if not keep.any():
            continue
        q = np.einsum("ij,ijk->ik", bary[keep], fields[ids[keep]])
        pigment = layer(*q.T)
        ink = base + (pigment - base) * smooth(42, 76, z[keep, None])
        result[row[keep], col[keep]] = np.clip(np.rint(ink), 0, 255)
    # Pad the true cut, particularly the thin inner lip and eyelid walls.
    # The nearest valid texel is on the same bank even if the lips touch.
    fill = distance_transform_edt(blank, return_distances=False, return_indices=True)
    result[blank] = result[tuple(fill[:, blank])]
    return result
