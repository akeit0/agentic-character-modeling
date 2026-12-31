"""Shared sweeps in the left handed measurement space. Lengths are in source units."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..mesh import Mesh


def labels(m):
    f = np.concatenate([m.f[:, [0, 1]], m.f[:, [0, 2]]])
    return connected_components(
        coo_matrix((np.ones(len(f)), tuple(f.T)), shape=(len(m.p),) * 2), directed=False
    )[1]


def join(*items):
    starts = np.cumsum([0] + [len(m.p) for m in items[:-1]])

    def cat(k):
        return (
            np.vstack([getattr(m, k) for m in items]) if getattr(items[0], k) is not None else None
        )

    return Mesh(
        cat("p"),
        np.vstack([m.f + i for i, m in zip(starts, items, strict=True)]),
        cat("rgb"),
        n=np.vstack([m.normal() for m in items]),
        uv=cat("uv"),
    )


def join_panels(*pieces):
    group = join(*pieces)
    # Store all recoverable cells before cap and transition triangles.
    if any(g.quads is not None for g in pieces):
        pairs, tail = [], []
        offset = 0
        for g in pieces:
            n = 0 if g.quads is None else 2 * len(g.quads)
            if n:
                pairs.append(g.f[:n] + offset)
            tail.append(g.f[n:] + offset)
            offset += len(g.p)
        from .topology import restore

        group.quads = restore(np.vstack(pairs))
        group.f = np.vstack([*pairs, *tail])
    return group


def grid(h, w, wrap=False):
    ids = np.arange(h * w).reshape(h, w)
    a, b = ids[:-1], ids[1:]
    c, d = [np.roll(i, -1, axis=1) for i in (b, a)]
    out = np.stack([a, b, c, a, c, d], 2)
    return (out if wrap else out[:, :-1]).reshape(-1, 3)


def radial_strips(counts):
    """Stitch ordered circles with changing counts. A pole is one vertex."""
    if len(counts) < 2 or any(n != 1 and n < 3 for n in counts):
        raise ValueError("Incomplete radial surface")
    angles = []
    faces = []
    end = 0
    for row, m in enumerate(counts):
        angles.append(np.arange(m) / m)
        if row:
            n = counts[row - 1]
            left = end - n
            if n == m == 1:
                raise ValueError("Two adjacent poles")
            if n == 1:
                faces.extend((left, end + i, end + (i + 1) % m) for i in range(m))
            elif m == 1:
                faces.extend((left + i, end, left + (i + 1) % n) for i in range(n))
            else:
                # Place each diagonal opposite the shortest angular span.
                i = j = 0
                while i < n or j < m:
                    a, b = left + i % n, end + j % m
                    if i == n or (j < m and (2 * j + 1) * n <= (2 * i + 1) * m):
                        j += 1
                        faces.append((a, b, end + j % m))
                    else:
                        i += 1
                        faces.append((a, b, left + i % n))
        end += m
    return np.concatenate(angles), np.asarray(faces, dtype=np.int32)


def radial_grid(steps, segments):
    # Keep the centre first for gaze calibration and the outer ring
    # intact for attachment. The interior uses nearly constant lengths.
    if steps < 1 or segments < 4:
        raise ValueError("Invalid disk resolution")
    t = np.linspace(0, 1, steps + 1)
    counts = np.minimum(segments, np.maximum(6, np.rint(segments * t))).astype(int)
    counts[0] = 1
    if steps > 1:
        counts[1] = min(counts[1], 8)
    angle, f = radial_strips(counts)
    a = angle * 2 * np.pi
    p = np.stack([np.cos(a), np.sin(a)], 1) * np.repeat(t, counts)[:, None]
    return p, f[:, ::-1]


def subset(m, mask):
    """Reindex whole triangles, their vertex channels and shape keys."""
    ids = np.flatnonzero(mask)
    indices = np.empty(len(m.p), int)
    indices[ids] = np.arange(len(ids))
    f = indices[m.f[np.all(mask[m.f], axis=1)]]

    def take(x):
        return x[ids] if isinstance(x, np.ndarray) else x

    return Mesh(
        m.p[ids],
        f,
        take(m.rgb),
        morph={k: take(t) for k, t in m.morph.items()},
        attrs={k: take(t) for k, t in m.attrs.items()},
        n=take(m.n),
        uv=take(m.uv),
        material=m.material,
    )
