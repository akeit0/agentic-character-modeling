"""Audit an editable cage and its exact delivery triangulation."""

import numpy as np


def restore(f, expected=None):
    """Only [a,b,c,a,c,d] face pairs deliberately written by our exporter."""
    if len(f) % 2:
        raise ValueError("Odd triangle count")
    pair = np.asarray(f).reshape(-1, 6)
    if not np.array_equal(pair[:, [0, 2]], pair[:, [3, 4]]):
        raise ValueError("Invalid quad pairing")
    quad = pair[:, [0, 1, 2, 5]]
    if np.any(np.diff(np.sort(quad, axis=1), axis=1) == 0):
        raise ValueError("Repeated corner")
    if expected is not None:
        if quad.shape != expected.shape:
            raise ValueError("Different quad counts")
        turns = (expected == quad[:, 0, None]).argmax(1)
        rot = np.take_along_axis(expected, (turns[:, None] + np.arange(4)) % 4, axis=1)
        if not np.array_equal(rot, quad):
            raise ValueError("A delivery triangle cuts across an edit face")
    return quad


def certify(f, quads):
    if not len(quads):
        raise ValueError("Empty quad prefix")
    restore(f[: 2 * len(quads)], quads)
    return True if len(f) == 2 * len(quads) else len(quads)


def ratio(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    length = np.stack([np.sum((v - u) ** 2, axis=1) for u, v in [(a, b), (b, c), (c, a)]])
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.max(length, 0) / np.maximum(area2, 1e-12)


def structure(mesh):
    from collections import Counter

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .junction import topology
    from .shapes import labels

    q = mesh.quads
    patches = [mesh.f]
    if q is not None:
        certify(mesh.f, q)
        patches = [q, mesh.f[len(q) * 2 :]]
    e = np.vstack([np.c_[v.ravel(), np.roll(v, -1, axis=1).ravel()] for v in patches])
    unique, count = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    degree = np.bincount(unique.ravel(), minlength=len(mesh.p))
    opened = unique[count == 1]
    b, inv = np.unique(opened.ravel(), return_inverse=True)
    arcs = inv.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(arcs)), arcs.T), shape=(len(b), len(b)))
    _, group = connected_components(graph, directed=False)
    # Total Euler and rim counts can match even when a hole has disappeared
    # from one component and appeared on another. Count by connected sheet.
    islands = labels(mesh)
    chi = np.bincount(islands)
    chi -= np.bincount(islands[unique[:, 0]], minlength=len(chi))
    for faces in patches:
        chi += np.bincount(islands[faces[:, 0]], minlength=len(chi))
    first = np.unique(group, return_index=True)[1]
    rims = np.bincount(islands[b[first]], minlength=len(chi))
    groups = Counter(zip(chi.tolist(), rims.tolist(), strict=True))
    interior = np.ones(len(degree), bool)
    interior[b] = False
    hist = np.bincount(degree[interior])
    length = ratio(mesh.p, mesh.f)
    fold = np.empty((0,), dtype=int)
    if q is not None:
        from .corners import cosine

        agreement = cosine(mesh.p[corner_indices(q)])
        fold = np.flatnonzero((agreement <= 0).any(1))
    return {
        **topology(mesh, islands=islands),
        "sheets": [
            {"euler": e, "rims": r, "count": count} for (e, r), count in sorted(groups.items())
        ],
        "vertices": len(mesh.p),
        "triangles": len(mesh.f),
        "quads": len(q) if q is not None else 0,
        "foldedQuads": len(fold),
        "foldExamples": fold[:8].tolist(),
        "boundaryLengths": sorted(np.bincount(group).tolist()),
        "maxDegree": int(degree.max()),
        "unused": int(np.sum(degree == 0)),
        "interiorDegree": {str(k): int(n) for k, n in enumerate(hist) if n > 0},
        "maxIncident": int(np.bincount(mesh.f.ravel()).max()),
        "aspectP95": float(np.percentile(length, 95)),
        "aspectMax": float(length.max()),
        "overTen": int(np.sum(length > 10)),
    }


def corner_indices(faces):
    return np.stack((faces, np.roll(faces, -1, axis=1), np.roll(faces, 1, axis=1)), axis=2)


def minimum(mesh, names, parents):
    """Minimum signed area in each quad's rest plane over complete blends."""
    from itertools import combinations

    from ..mesh import unit
    from .guard import area, between, height

    def pose(name):
        return (
            mesh.p
            + mesh.morph.get(name, 0)
            + sum(w * mesh.morph[key] for key, w in parents.get(name, {}).items())
        )

    poses = {name or "rest": pose(name) for name in names}
    live = np.logical_or.reduce([np.any(p != mesh.p, 1) for p in poses.values()])
    cells = mesh.quads[live[mesh.quads].any(1)]
    if not len(cells):
        raise ValueError("No movement in this group")
    corners = corner_indices(cells)
    ref = mesh.p[corners]
    norm = unit(np.sum(area(ref), axis=1))[:, None, :]
    base = height(ref, norm)
    if base.min() <= 1e-10:
        raise ValueError("Inverted quad in rest cage")
    samples = {key: p[corners] for key, p in poses.items()}
    results = []
    for a, b in combinations(samples, 2):
        low, t = between(samples[a], samples[b], norm)
        ratio = low / base
        i, j = np.unravel_index(ratio.argmin(), ratio.shape)
        results.append(
            {
                "from": a,
                "to": b,
                "minimum": float(ratio[i, j]),
                "time": float(t[i, j]),
                "vertex": int(cells[i, j]),
                "failures": int(np.sum(low <= 0)),
            }
        )
    return {
        "pairs": len(results),
        "quads": len(cells),
        "folds": sum(r["failures"] for r in results),
        "worst": min(results, key=lambda r: r["minimum"]),
    }


def silhouette_error(master, mesh, levels):
    from .silhouette import sections

    angles = np.deg2rad(np.arange(0, 360, 7.5))
    axes = np.stack([np.sin(angles), np.cos(angles)])

    def project(s):
        return np.stack([(row[:, [0, 2]] @ axes).max(0) for row in sections(s, levels)])

    err = abs(project(master) - project(mesh))
    j, i = np.unravel_index(err.argmax(), err.shape)
    return {
        "samples": int(err.size),
        "p95": float(np.percentile(err, 95)),
        "maximum": float(err[j, i]),
        "height": float(levels[j]),
        "degrees": float(np.rad2deg(angles[i])),
    }


def shape_quality(corners):
    """Record extreme cells as well as distributions. Input is ordered XYZ quads."""
    edges = np.roll(corners, -1, axis=1) - corners
    lengths = np.linalg.norm(edges, axis=2)
    if np.any(lengths < 1.0e-10):
        raise ValueError("Collapsed quad edge")
    axes = edges / lengths[:, :, None]
    cos = np.sum(axes * np.roll(axes, -1, axis=1), axis=2)
    skew = np.degrees(np.arcsin(np.minimum(1.0, np.max(abs(cos), axis=1))))
    ratio = lengths.max(1) / lengths.min(1)

    def describe(v):
        i = int(np.argmax(v))
        return {
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "maximum": float(v[i]),
            "at": corners[i].mean(0).round(3).tolist(),
        }

    return {"cells": len(corners), "edgeRatio": describe(ratio), "skew": describe(skew)}


def quad_quality(mesh, marks):
    """Compare the same material cells in rest and every mouth extreme."""
    q = restore(mesh.f)
    chin = np.array(marks["chin"])
    height = chin[1] - marks["pupilL"][1]
    x, y, z = ((mesh.p[q].mean(1) - [0, marks["pupilL"][1], marks["nose"][2]]) / height).T
    # Broad bands around features are reproducible samples, not an anatomical partition.
    areas = {
        "head": y < 1.3,
        "orbit": (abs(y) < 0.35) & (z > -0.95) & (abs(x) > 0.11),
        "mouth": (abs(y - 0.55) < 0.20) & (z > -0.55) & (abs(x) < 0.33),
        "chin": (abs(x) < 0.42) & (y > 0.76) & (y < 1.16) & (z > -0.81),
    }
    result = {}
    for pose in ("", "happy", "laugh"):
        if pose and pose not in mesh.morph:
            continue
        shape = mesh.p + mesh.morph.get(pose, 0)
        result[pose or "rest"] = {
            key: shape_quality(shape[q[mask]]) for key, mask in areas.items() if mask.any()
        }
    return result
