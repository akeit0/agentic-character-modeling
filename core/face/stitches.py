"""Track animated cuts across materials, including coincident closed lips."""

import numpy as np
from scipy.spatial import cKDTree


def boundary(f):
    e = np.column_stack([f.ravel(), np.roll(f, -1, axis=1).ravel()])
    _, i, n = np.unique(np.sort(e, axis=1), axis=0, return_index=True, return_counts=True)
    return e[i[n == 1]]


def stitch(a, b, expected, tolerance=1e-4):
    """Find directed edges by their full deformation signature.

    The meshes must share the same morph names and joint table for
    matching motions. Missing morph targets are stationary handles.
    """
    ea, eb = boundary(a.f), boundary(b.f)
    ia, ib = np.unique(ea), np.unique(eb)
    names = sorted(set(a.morph) | set(b.morph))

    def points(m, i):
        return np.hstack(
            [
                m.p[i],
                *(m.morph[k][i] if k in m.morph else np.zeros((len(i), 3)) for k in names),
            ]
        )

    x, y = points(a, ia), points(b, ib)
    dist, idx = cKDTree(y).query(x, k=2, p=np.inf)
    ok = dist[:, 0] <= tolerance
    mapped = ib[idx[ok, 0]]
    if (
        len(mapped) != expected
        or len(np.unique(mapped)) != expected
        or np.any(dist[ok, 1] <= tolerance)
    ):
        raise ValueError(f"Missing or ambiguous boundary {len(mapped)} / {expected}")
    match = np.full(len(a.p), -1)
    match[ia[ok]] = mapped
    pairs = match[ea]
    pairs = pairs[(pairs >= 0).all(1)]
    reverse = eb[np.isin(eb, mapped).all(1), ::-1]
    if len(pairs) != expected or set(map(tuple, pairs)) != set(map(tuple, reverse)):
        raise ValueError("Inconsistent boundary winding")
    if any("joints" in m.attrs for m in (a, b)):

        def weights(m, i):
            return m.attrs["joints"][i], m.attrs["weights"][i]

        (ja, wa), (jb, wb) = weights(a, ia[ok]), weights(b, mapped)
        for j in np.union1d(ja, jb):
            if np.any(abs(((ja == j) * wa).sum(1) - ((jb == j) * wb).sum(1)) > 1e-6):
                raise ValueError(f"Different skinning across a cut at joint {j}")
    return {
        "paired": len(pairs),
        "targets": len(names),
        "maxError": float(dist[ok, 0].max()),
    }


def boundaries(f):
    """Return every ordered boundary. Reject pinched and inconsistently wound seams."""
    edge = boundary(f)
    links = {a: b for a, b in edge}
    if len(links) != len(edge) or set(links.values()) != set(links):
        raise ValueError("Non-cyclic boundary")
    paths = []
    while links:
        seed = next(iter(links))
        path = [seed]
        while (v := links.pop(path[-1])) != seed:
            path.append(v)
        paths.append(np.asarray(path))
    return paths
