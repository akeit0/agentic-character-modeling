"""Trace connected assemblies across separate draw calls."""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene


def cross_edges(p, e, q, f, eps=1e-4):
    scene = EmbreeScene()
    _body = TriangleMesh(scene, q.astype("f"), f.astype("i"))
    a, b = p[e].transpose(1, 0, 2)
    direction = b - a
    results = scene.run((a - eps * direction).astype("f"), direction.astype("f"), output=1)
    good = (results["tfar"] <= 1 + eps * 2) & (results["primID"] >= 0)
    return good, results["primID"][good]


def edges(f):
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    return e[e[:, 0] != e[:, 1]]


def crossings(p, f, q, g, e=None, u=None):
    """Return pairs of intersecting edges and faces, from either side."""
    if e is None:
        e = edges(f)
    if u is None:
        u = edges(g)
    h, k = cross_edges(p, e, q, g)
    v, j = cross_edges(q, u, p, f)
    return (e[h], g[k]), (f[j], u[v])
