"""Quasistatic grooming on two material lines per lock, before tessellation.

The two ends of a crossbar are free to rotate together. Edge lengths resist
stretch, the diagonals resist shear, and changes of the unit crossbar resist
twist. Rest curvature is optional. Forces and elastic energies use arc length
quadrature so the model has no dependency on the density of a render mesh.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, diags, eye, kron, vstack
from scipy.sparse.linalg import splu


def norm(v):
    return np.linalg.norm(v, axis=-1)


def arc(rails):
    p = np.asarray(rails, float)
    if p.ndim != 3 or p.shape[1:] != (2, 3) or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Expected two finite rails from root to tip")
    ds = norm(np.diff(p, axis=0))
    width = norm(p[:, 1] - p[:, 0])
    if min(ds.min(), width.min()) < 1e-6:
        raise ValueError("Collapsed rail or crossbar")
    s = np.r_[0, ds.mean(axis=1).cumsum()]
    return s


def sweep_path(samples, span, length, pins=()):
    """Fit direction over physical distance with fixed root and fork.

    Minimise the deviation from the guide plus integrated bending.
    Using a uniform guide grid keeps the result independent of mesh density.
    """
    samples = np.asarray(samples, float)
    if len(samples) < 3 or not 0 < span < np.inf or not 0 < length < np.inf:
        raise ValueError("A sweep requires three stations and positive lengths")
    step = span / (len(samples) - 1)
    bend = np.diff(np.eye(len(samples)), n=2, axis=0) * (length / step) ** 2
    lhs = np.eye(len(samples)) + bend.T @ bend
    out = samples.copy()
    fixed = np.zeros(len(samples), bool)
    fixed[[0, -1, *pins]] = True
    free = ~fixed
    rhs = samples[free] - lhs[free][:, fixed] @ samples[fixed]
    out[free] = np.linalg.solve(lhs[free][:, free], rhs)
    return out


def resample(rails, step):
    """The physical grid is independent of any modelling or output grid."""
    s = arc(rails)
    if not 0 < step < np.inf:
        raise ValueError("Invalid solver spacing")
    samples = np.linspace(0, s[-1], max(5, 1 + int(np.ceil(s[-1] / step))))
    return CubicSpline(s, rails, axis=0, bc_type="natural")(samples)


def rows(i, j, n):
    a, b = i.ravel(), j.ravel()
    index = np.arange(len(a))
    return coo_matrix(
        (
            np.tile([-1.0, 1.0], len(a)),
            (index.repeat(2), np.column_stack([a, b]).ravel()),
        ),
        shape=(len(a), n),
    ).tocsr()


@dataclass(frozen=True)
class Fibre:
    # Lengths and forces in the registered model space. Doubling that
    # space doubles these five quantities, not the relative guide weights.
    bend: float = 16
    twist: float = 13
    stretch: float = 226
    width: float = 250
    shear: float = 60
    gravity: tuple = (0.0, 2.8, 0.0)
    memory: float = 0.0

    def __post_init__(self):
        fields = np.array([self.bend, self.twist, self.stretch, self.width, self.shear])
        force = np.asarray(self.gravity)
        if (
            not np.all(np.isfinite(fields) & (fields > 0))
            or not 0 <= self.memory <= 1
            or force.shape != (3,)
            or not np.isfinite(force).all()
        ):
            raise ValueError("Invalid fibre settings")


class Strip:
    """Assemble the constant terms once. The first crossbar is clamped."""

    def __init__(self, rails, fibre, *, guide=1.0, pin=1):
        self.seed = p = np.asarray(rails, float).copy()
        s = arc(p)
        if not 1 <= pin < len(p):
            raise ValueError("Expected fixed roots and free ends")
        self.pin = 6 * pin
        self.s = s
        step = np.diff(s)
        span = 0.5 * (step[1:] + step[:-1])
        mass = np.r_[0.5 * step[0], span, 0.5 * step[-1]]
        self.mass = mass
        ids = np.arange(len(p) * 2).reshape(-1, 2)
        n = ids.size
        length = rows(ids[:-1], ids[1:], n)
        across = rows(ids[:, 0], ids[:, 1], n)
        diagonal = rows(ids[:-1], ids[1:, ::-1], n)
        self.edges = edges = vstack([length, across, diagonal]).tocsr()
        x0 = p.reshape(n, 3)
        rest = norm(edges @ x0)
        if rest.min() < 1e-7:
            raise ValueError("Degenerate spring")
        self.rest = rest
        width = norm(across @ x0)
        self.weights = np.r_[
            fibre.stretch**2 / step.repeat(2),
            fibre.width**2 * mass / width**2,
            (fibre.shear**2 * step).repeat(2) / rest[-diagonal.shape[0] :] ** 2,
        ]
        targets = np.broadcast_to(guide, (len(p),))
        if not np.isfinite(targets).all() or (targets < 0).any():
            raise ValueError("Invalid guide weights")
        hold = diags((mass * targets).repeat(2))
        # Finite volume bending on non-uniform stations and change of
        # transverse orientation, discounting the designed taper.
        d1 = diags(1 / step.repeat(2)) @ length
        curvature = d1[2:] - d1[:-2]
        curl = diags(fibre.bend**4 / span.repeat(2))
        bar = diags(1 / width) @ across
        twist = bar[1:] - bar[:-1]
        bend = curvature.T @ curl @ curvature + twist.T @ diags(fibre.twist**4 / step) @ twist
        self.base = kron(hold + bend, eye(3), format="csr")
        force = mass.repeat(2)[:, None] * np.asarray(fibre.gravity)
        self.rhs = ((hold + fibre.memory * bend) @ x0 + force).ravel()
        self.bonds = kron(edges, eye(3), format="csr")
        self.free = slice(self.pin, None)

    def strains(self, rails):
        p = np.asarray(rails).reshape(-1, 3)
        strain = abs(norm(self.edges @ p) / self.rest - 1)
        i = 2 * (len(self.seed) - 1)
        j = i + len(self.seed)
        return {
            key: float(item.max())
            for key, item in [
                ("length", strain[:i]),
                ("width", strain[i:j]),
                ("shear", strain[j:]),
            ]
        }

    def relax(self, start=None, *, contact=None, limit=90, tolerance=1e-5, report=None):
        """Minimise potential energy with one-sided contact springs.

        A contact is (C, d, k) for the permitted half-space C @ p >= d.
        Distances can be sampled between stations and at either edge.
        """
        if limit < 1 or not 0 < tolerance < np.inf:
            raise ValueError("Invalid relaxation limits")
        x = self.seed.ravel().copy()
        if start is not None:
            if np.shape(start) != self.seed.shape or not np.isfinite(start).all():
                raise ValueError("Invalid initial state")
            x[self.free] = np.ravel(start)[self.free]
        if contact is not None:
            C, d, k = contact
            if (
                C.shape != (len(d), len(x))
                or np.shape(k) != np.shape(d)
                or not (np.isfinite(d).all() and np.isfinite(k).all() and np.all(k > 0))
            ):
                raise ValueError("Invalid contact constraints")

        def loss(y):
            lengths = norm(self.edges @ y.reshape(-1, 3))
            if lengths.min() < 1e-9:
                return np.inf
            delta = lengths - self.rest
            value = delta @ (self.weights * delta) + y @ (self.base @ y - 2 * self.rhs)
            if contact is not None:
                gap = np.minimum(0, C @ y - d)
                value += gap @ (k * gap)
            return 0.5 * value

        idx = np.arange(len(self.rest))
        start_loss = loss(x)
        energy = start_loss
        for _iteration in range(limit):
            e = self.edges @ x.reshape(-1, 3)
            lengths = norm(e)
            if lengths.min() < 1e-9:
                raise ValueError("Collapsed elastic spring")
            directions = e / lengths[:, None]
            strain = 1 - self.rest / lengths
            # Exact axial stiffness. Drop only the negative transverse
            # eigenvalues of compressed springs before the global solve.
            tangent = np.maximum(strain, 0.0)
            axial = (
                coo_matrix(
                    (directions.ravel(), (idx.repeat(3), np.arange(3 * len(idx)))),
                    shape=(len(idx), 3 * len(idx)),
                ).tocsr()
                @ self.bonds
            )
            H = self.base + axial.T @ diags(self.weights * (1 - tangent)) @ axial
            if tangent.any():
                H += self.bonds.T @ diags((self.weights * tangent).repeat(3)) @ self.bonds
            force = self.rhs - self.base @ x - axial.T @ (self.weights * (lengths - self.rest))
            if contact is not None:
                violation = d - C @ x
                active = violation > 0
                if active.any():
                    J = C[active]
                    H += J.T @ diags(k[active]) @ J
                    force += J.T @ (k[active] * violation[active])
            dx = np.zeros_like(x)
            free = self.free
            dx[free] = splu(H[free, free].tocsc()).solve(force[free])
            change = abs(dx).max()
            if change < tolerance:
                break
            factor = 1.0
            descent = force @ dx
            while factor >= 2**-22:
                trial = x + factor * dx
                trial_loss = loss(trial)
                if trial_loss <= energy - 1e-4 * factor * descent + 1e-12 * max(1, abs(energy)):
                    x = trial
                    energy = trial_loss
                    break
                factor *= 0.5
            else:
                raise ArithmeticError("Elastic solve stalled")
        else:
            raise ArithmeticError(f"Elastic solve did not settle ({change:.4g})")
        p = x.reshape(self.seed.shape)
        if report is not None:
            report.update(
                stations=len(p),
                iterations=_iteration + 1,
                maxStep=float(change),
                energyDrop=float(start_loss - energy),
                peak=float(norm(p - self.seed).max()),
                strain=self.strains(p),
            )
        return p
