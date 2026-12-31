"""Quadrilateral loop operations independent of the source sculpt."""

import itertools

import numpy as np


def step(faces, ring):
    """Advance across one complete row of quads. Winding picks the side."""
    within = np.isin(faces, ring)
    i, j = np.where(within & np.roll(within, -1, axis=1))
    lookup = {
        (a, b): d
        for a, b, d in zip(faces[i, j], faces[i, (j + 1) % 4], faces[i, (j - 1) % 4], strict=True)
    }
    result = np.array([lookup[(a, b)] for a, b in zip(ring, np.roll(ring, -1), strict=True)])
    if len(np.unique(result)) != len(ring) or np.isin(result, ring).any():
        raise ValueError("Ring terminates at a pole")
    return result


def banks(index):
    """Upper and lower margins share both endpoints of a closed slit."""
    if len(index) < 4 or len(index) % 2:
        raise ValueError("A slit has two equal banks")
    n = len(index) // 2
    return np.stack([index[: n + 1], index[np.arange(2 * n, n - 1, -1) % (2 * n)]])


def fan(outer, rim):
    """Add two flanking quads on each side of each welded corner."""
    n = rim.shape[1] - 1
    if len(outer) != 2 * n + 8:
        raise ValueError("Wrong ring size")
    row = []
    for k in [0, 1]:
        i = k * (n + 4)
        side = rim[k, :: 1 - 2 * k]
        for j in range(n):
            row.append([side[j], side[j + 1], outer[i + j + 1], outer[i + j]])
        for j in [i + n, i + n + 2]:
            row.append([side[-1], outer[(j + 2) % len(outer)], outer[j + 1], outer[j]])
    return np.array(row)


def course(counts, cut=True):
    """Match the ends of neighbouring intervals on their common arc.

    Row sizes count edges. Zero is an apex. A UV cut repeats one column.
    """
    counts = np.asarray(counts, dtype=int)
    lengths = np.maximum(1, counts + int(cut))
    start = np.r_[0, np.cumsum(lengths)]
    quads = []
    tris = []
    for k, (n, m) in enumerate(itertools.pairwise(counts)):
        if n == m == 0:
            raise ValueError("Two adjacent poles")
        # Lay out the denser side. The nearest attachment on the other
        # side is monotonic. Two intervals meeting at one point cost just
        # one triangle, without changing the vertex order on either row.
        reverse = n > m
        if reverse:
            n, m = m, n
        a, b = start[k + int(reverse)], start[k + int(not reverse)]
        v, w = lengths[k + int(reverse)], lengths[k + int(not reverse)]
        for j in range(m):
            i = (2 * j * n + m) // (2 * m)
            h = (2 * (j + 1) * n + m) // (2 * m)
            cell = [a + i % v, b + j % w, b + (j + 1) % w]
            if i != h:
                cell.append(a + h % v)
            if reverse:
                cell.reverse()
            (quads if i != h else tris).append(cell)
    return (
        np.array(quads, dtype=int).reshape(-1, 4),
        np.array(tris, dtype=int).reshape(-1, 3),
    )
