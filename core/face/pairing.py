"""Bilateral editing on one continuous sheet, seeded by the eyelid paths."""

from dataclasses import dataclass

import numpy as np

from ..mesh import split
from .meridians import Chart
from .topology import restore

REFLECT = np.array([-1, 1, 1])
LIDS = {
    a: b
    for side, other in ("LR", "RL")
    for a, b in zip(Chart.lid_keys(side), Chart.lid_keys(other), strict=True)
}


@dataclass
class Pairing:
    vertices: np.ndarray
    faces: np.ndarray

    @classmethod
    def trace(cls, quads, count, edges):
        """Traverse the reverse half-edges. Even coincident slit vertices stay distinct."""
        vertices = np.full(count, -1)
        faces = np.full(len(quads), -1)
        table = {}
        for i, q in enumerate(quads.tolist()):
            for j in range(4):
                a, b, c, d = q[j:] + q[:j]
                if (a, b) in table:
                    raise ValueError("Duplicate oriented edge")
                table[a, b] = c, d, i

        def match(index, a, b):
            if index[a] not in (-1, b) or index[b] not in (-1, a):
                raise ValueError("Inconsistent reflected correspondence")
            index[a], index[b] = b, a

        left, right = edges
        for a, b in zip(left, right, strict=True):
            match(vertices, a, b)
        stack = [(left[0], left[1]), (left[1], left[0])]
        while stack:
            a, b = stack.pop()
            cell = table.get((a, b))
            other = table.get((vertices[b], vertices[a]))
            if cell is None or other is None:
                if cell is not other:
                    raise ValueError("Unpaired boundary")
                continue
            c, d, i = cell
            u, v, j = other
            seen = faces[i] != -1
            match(faces, i, j)
            match(vertices, c, v)
            match(vertices, d, u)
            if not seen:
                stack.extend([(c, b), (d, c), (a, d)])
        if np.any(vertices < 0) or np.any(faces < 0):
            raise ValueError("Unreachable faces or vertices")
        if np.any(faces == np.arange(len(faces))):
            raise ValueError("The centre line must follow edges")
        return cls(vertices, faces)

    def balance(self, mesh):
        """Apply the same linear projection to keys and their residuals."""
        ix = self.vertices
        before = np.linalg.norm(mesh.p - mesh.p[ix] * REFLECT, axis=1)
        mesh.p = (mesh.p + mesh.p[ix] * REFLECT) * 0.5
        mesh.morph = {
            key: (d + mesh.morph[LIDS.get(key, key)][ix] * REFLECT) * 0.5
            for key, d in mesh.morph.items()
        }
        mesh.n = None
        return float(before.max())

    def triangulate(self, mesh, parents):
        # Both halves have equal costs. Resolve tied diagonals once per pair
        # before the UV chart and all surface-bound details are computed.
        source = np.flatnonzero(self.faces > np.arange(len(self.faces)))
        q = mesh.quads[source]
        poses = (
            (d + sum(w * mesh.morph[k] for k, w in parents.get(key, {}).items()))
            for key, d in mesh.morph.items()
        )
        cells = restore(split(mesh.p, q, poses))
        ordered = np.empty_like(mesh.quads)
        ordered[source] = cells
        ordered[self.faces[source]] = self.vertices[cells[:, [0, 3, 2, 1]]]
        mesh.f = ordered[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def audit(mesh, loops):
    """Independently recover the pairing from the *decoded* mesh."""
    faces = restore(mesh.f)
    rims = np.asarray(loops["eyes"])
    mouth = np.asarray(loops["mouth"])
    pairs = Pairing.trace(faces, len(mesh.p), rims[:, 0])
    ix = pairs.vertices
    if not np.array_equal(ix[rims], rims[::-1]) or not np.array_equal(ix[mouth], mouth[:, ::-1]):
        raise ValueError("Loop order is not mirrored")
    diagonal = faces[:, [0, 2]]
    flipped = np.any(np.sort(ix[diagonal], 1) != np.sort(diagonal[pairs.faces], 1), 1)

    def error(a, b):
        return float(np.linalg.norm(a - REFLECT * b[ix], axis=1).max())

    return {
        "midline": int(np.sum(ix == np.arange(len(ix)))),
        "vertexPairs": int(np.sum(ix > np.arange(len(ix)))),
        "mismatchedSplits": int(flipped.sum()),
        "rest": error(mesh.p, mesh.p),
        "morphs": max(error(v, mesh.morph[LIDS.get(k, k)]) for k, v in mesh.morph.items()),
        "normal": error(mesh.n, mesh.n),
    }
