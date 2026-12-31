"""Solve material paths through a branch before constructing the surface."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def through_fork(guides, root, span, branches, length, *, couple=False):
    # One unknown per material sample. A branch is NOT a pinned endpoint.
    # Each outgoing rail shares the incoming derivative term at the fork.
    chains = [(root, np.linspace(0, span, len(root)))]
    for last, band, tip, reach in branches:
        tail = np.vstack(
            [root[-2, last], root[-1, last], band, np.full(len(last), tip)]
        )
        chains.append(
            (tail, np.r_[-span / (len(root) - 1), np.linspace(0, reach, len(band) + 2)])
        )
    rows = []
    weights = []
    for chain, s in chains:
        ds = np.diff(s)
        inv = 1 / ds
        # Nonuniform second difference, including the change of sampling
        # density on leaving the common sheet.
        a = 2 / (ds[1:] + ds[:-1])
        c = np.column_stack([inv[:-1], -inv[:-1] - inv[1:], inv[1:]]) * a[:, None]
        rows.append(
            np.stack([chain[:-2], chain[1:-1], chain[2:]], axis=-1).reshape(-1, 3)
        )
        weights.append(np.repeat(c, chain.shape[1], axis=0))
    rows = np.vstack(rows)
    bend = coo_matrix(
        (
            np.vstack(weights).ravel(),
            (np.repeat(np.arange(len(rows)), 3), rows.ravel()),
        ),
        shape=(len(rows), len(guides)),
    ).tocsr()
    # Measured roots and tips are boundary conditions. Skin and depth
    # observations along the free length are targets, including the fork.
    fixed = np.zeros(len(guides), bool)
    fixed[root[0]] = True
    for _, _, tip, _ in branches:
        fixed[tip] = True
    free = ~fixed
    mass = np.ones(len(guides))
    t = np.linspace(0, 1, len(root))
    mass[root] = (1 + 300 * np.exp(-((t / 0.13) ** 4)))[:, None]
    # The measured profile is reliable once the tips have separated.
    # Concentrate those observations along the descending free lengths.
    for _, band, _, _ in branches:
        mass[band] = 1 + 24 * np.linspace(0, 1, len(band))[:, None] ** 2
    points = guides.copy()
    # Adjacent columns share the change in direction until they split.
    # Penalize differences in displacement, retaining the measured width.
    if couple:
        across = np.column_stack([root[:, :-1].ravel(), root[:, 1:].ravel()])
        diff = coo_matrix(
            (
                np.tile([-1.0, 1.0], len(across)),
                (np.repeat(np.arange(len(across)), 2), across.ravel()),
            ),
            shape=(len(across), len(guides)),
        ).tocsr()
        keep = 24 * (diff.T @ diff)
    for axis, stiffness in [(0, 0.16 * length), (2, 0.23 * length)]:
        a = diags(mass) + stiffness**4 * (bend.T @ bend)
        target = guides[:, 0, axis]
        rhs = mass * target
        if couple:
            a += keep
            rhs += keep @ target
        values = spsolve(
            a[free][:, free], rhs[free] - a[free][:, fixed] @ target[fixed]
        )
        points[free, :, axis] += (values - target[free])[:, None]
    return points
