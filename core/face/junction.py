"""Local topology and deformation of the skin, independent of shading."""

import numpy as np

from ..mesh import unit
from .shapes import labels


def axes(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    q = np.cross(c - a, b - a)
    return unit(q), np.linalg.norm(q, axis=1)


def pinches(edges, idx, sign):
    """One fan per vertex, including interior vertices without open edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # An incident undirected edge is a node of the vertex link. Each
    # triangle contributes one link arc between the two edges at a corner.
    head = 2 * idx.ravel() + (sign < 0)
    tail = 2 * idx.ravel() + (sign > 0)
    prev = np.roll(tail.reshape(-1, 3), 1, axis=1).ravel()
    n = edges.size
    g = coo_matrix((np.ones(len(head), dtype=np.int8), (head, prev)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    first = np.unique(label, return_index=True)[1]
    fans = np.bincount(edges.ravel()[first])
    return np.flatnonzero(fans > 1)


def topology(mesh, *, islands=None):
    f = mesh.f
    e = np.stack([f.ravel(), np.roll(f, -1, axis=1).ravel()], 1)
    edges, idx, counts = np.unique(
        np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    sign = np.where(e[:, 0] < e[:, 1], 1, -1)
    bad = (counts > 2) | ((counts == 2) & (np.bincount(idx.ravel(), weights=sign) != 0))
    boundary = edges[counts == 1]
    b = np.bincount(boundary.ravel(), minlength=len(mesh.p))
    _, area = axes(mesh.p, f)
    corners = mesh.p[np.unique(boundary)]
    split = pinches(edges, idx, sign)
    duplicate = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    return {
        "components": len(np.unique(labels(mesh) if islands is None else islands)),
        "pinches": len(split),
        "pinchExamples": split[:8].tolist(),
        "duplicates": duplicate,
        "invalidEdges": int(np.sum(bad)),
        "zeroArea": int(np.sum(area < 1e-9)),
        "openEdges": len(boundary),
        "branches": int(np.sum((b != 2) & (b != 0))),
        "euler": len(mesh.p) - len(edges) + len(f),
        "boundaryLevel": [float(corners[:, 1].min()), float(corners[:, 1].max())]
        if len(corners)
        else None,
    }
