"""A connected mouth in neutral space and during articulation.

The neutral pigment, the material seam, the cavity and the dental arch
describe different constraints. Only the shared seams require equality.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from core.face.skindisk import loops
from core.mesh import smooth
from tools.foundation.motion_support import OPENING, articulate


def lip_loop(mesh):
    return max(loops(mesh.f), key=lambda ids: mesh.p[ids, 2].mean())


def signature(mesh, ids):
    # Coincident upper and lower vertices separate in the open poses.
    return np.column_stack(
        [mesh.p[ids], mesh.morph["happy"][ids], mesh.morph["laugh"][ids]]
    )


def correspondence(a, i, b, j):
    gap, index = cKDTree(signature(a, i)).query(signature(b, j))
    if len(i) != len(j) or len(np.unique(index)) != len(i):
        raise ValueError("Ambiguous correspondence along the moving mouth")
    return i[index], gap.max()


def stations(mesh, outer, inner):
    """Walk the axial edges of the quad tube from lip to cavity."""
    if mesh.quads is None:
        raise ValueError("Need ordered mouth quads for material transport")
    neighbours = [set() for _ in mesh.p]
    for face in mesh.quads:
        for i, j in zip(face, np.roll(face, 1), strict=True):
            neighbours[i].add(j)
            neighbours[j].add(i)
    rows = [outer]
    seen = set(outer)
    while len(seen) < len(mesh.p):
        ahead = [neighbours[i] - seen for i in rows[-1]]
        if any(len(a) != 1 for a in ahead):
            raise ValueError("A lining strip was cut or branched")
        row = np.array([a.pop() for a in ahead])
        if len(set(row)) != len(outer):
            raise ValueError("Converging mouth columns")
        rows.append(row)
        seen.update(row)
    if set(rows[-1]) != set(inner):
        raise ValueError("Lining ends short of the cavity")
    return np.asarray(rows)


def transport_wall(lining, rows, keys):
    # Two exact seams leave the wall tangent undetermined. Carry each
    # station's neutral fractional depth along the same material strip,
    # so the first row behind a retracted corner cannot overtake it.
    rest = lining.p[rows, 2]
    thickness = rest[0] - rest[-1]
    if np.any(thickness <= 0):
        raise ValueError("Inverted oral tube")
    distance = np.median((rest[0] - rest) / thickness, axis=1)
    if np.any(np.diff(distance) <= 0):
        raise ValueError("Non-monotone neutral lining")
    for key in keys:
        d = lining.morph[key]
        z = rest + d[rows, 2]
        z_new = z[0] + distance[:, None] * (z[-1] - z[0])
        d[rows[1:-1], 2] = z_new[1:-1] - rest[1:-1]


class Mouth:
    def __init__(self, meshes, profile):
        skin, lining, cavity = (meshes[n] for n in ("Skin", "Contact", "Oral"))
        self.lip = lip_loop(skin)
        outer, inner = sorted(loops(lining.f), key=lambda ids: -lining.p[ids, 2].mean())
        self.skin, a = correspondence(skin, self.lip, lining, outer)
        self.wall, b = correspondence(cavity, lip_loop(cavity), lining, inner)
        if max(a, b) > 0.001:
            raise ValueError("Mouth is disconnected before registration")
        self.rows = stations(lining, outer, inner)
        self.boundary = np.r_[outer, inner]
        self.free = np.setdiff1d(np.arange(len(lining.p)), self.boundary)
        # Harmonic extension in material connectivity. This does not need
        # matching row counts, vertex order, or a non-zero rest aperture.
        u, v = lining.f[:, [0, 1, 2]].ravel(), lining.f[:, [1, 2, 0]].ravel()
        W = coo_matrix((np.ones(len(u)), (u, v)), shape=(len(lining.p),) * 2).tocsr()
        W = W + W.T
        L = diags(W.sum(axis=1).A1) - W
        self.extension = spsolve(
            L[self.free][:, self.free].tocsc(),
            -L[self.free][:, self.boundary].toarray(),
        )
        self.opening = [k for k in profile["jaw"]["turns"] if k in OPENING]
        self.rest = skin.p.copy()
        self.origin = np.asarray(profile["marks"]["mouth"]).copy()
        self.modes = list(profile["jaw"]["turns"])

    def register(self, part, fit, profile):
        # The closed seal is a rest constraint. Measure the finite change
        # in projection from this actor's closed line to their free lip.
        free = {
            k: fit(part.p + part.morph[k], 0) for k in self.opening if k in part.morph
        }
        part.deform(fit, profile["parents"])
        for k, p in free.items():
            part.morph[k] = p - part.p

    def registration(self, skin):
        self.registered = {k: skin.morph[k].copy() for k in self.opening}

    def isolate(self, skin):
        # The eye solver owns orbital closure only.
        x, y, z = skin.p.T
        width = np.ptp(skin.p[self.lip, 0])
        w = (
            smooth(1.28, 0.52, abs(x) / width)
            * smooth(0.83, 0.24, abs(y - np.mean(y[self.lip])) / width)
            * smooth(78, 122, z)
        )
        w[self.lip] = 1
        for name in self.opening:
            d = skin.morph[name]
            d += w[:, None] * (self.registered[name] - d)

    def registration_record(self, skin, profile):
        """Keep actuation and validation separate.

        Pursing and near-closed acting already have a finite material
        displacement from register(). An optical test on a cheek is not
        a selector for the movement of the lips. The other actions take
        the fitted mouth and mandible as inputs to the equilibrium solve.
        """
        p, q = self.rest, skin.p
        if p.shape != q.shape:
            raise ValueError("Register expression material before cutting the neck")
        width = np.ptp(q[self.lip, 0])
        source = np.ptp(p[self.lip, 0])
        my = profile["marks"]["mouth"][1]
        change = (q[self.lip, 1] - my) - (width / source) * (
            p[self.lip, 1] - self.origin[1]
        )
        return dict(
            width=float(width),
            sourceWidth=float(source),
            sealChange=float(abs(change).max()),
            modes=self.modes,
            transports={
                key: "equilibrium" if key in self.opening else "finite"
                for key in self.modes
            },
        )

    def bind(self, meshes):
        skin, lining, cavity = (meshes[n] for n in ("Skin", "Contact", "Oral"))

        def solve(a, b, c):
            target = np.vstack((a[self.skin], c[self.wall]))
            b[self.free] += self.extension @ (target - b[self.boundary])
            b[self.boundary] = target

        solve(skin.p, lining.p, cavity.p)
        # Equality of each basis vector also covers interpolations, speech
        # over expressions and independent blink corrections.
        for key in sorted(set(skin.morph) | set(lining.morph) | set(cavity.morph)):
            s = skin.morph.get(key, np.zeros_like(skin.p))
            c = cavity.morph.get(key, np.zeros_like(cavity.p))
            d = lining.morph.get(key, np.zeros_like(lining.p))
            solve(s, d, c)
            if key in lining.morph or abs(d).max() > 1e-7:
                lining.morph[key] = d
        transport_wall(lining, self.rows, self.opening)
        lining.n = None

    def construct(self, meshes, profile):
        profile["neutralMotion"] = self.registration_record(meshes["Skin"], profile)
        profile["oralSupport"] = articulate(meshes, profile, self.lip)
        self.bind(meshes)
