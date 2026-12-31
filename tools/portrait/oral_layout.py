"""Oral coordinates shared by the portrait, Fujisuzu and Baker generators.

Head space has Y down and Z forward. Calibrate reach once at rest.
Rigid arches keep the rest origin. A painted enamel band may follow
the moving cut without changing the unit of length.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OralFrame:
    origin: np.ndarray
    reach: float

    @classmethod
    def read(cls, top, reach=None):
        top = np.asarray(top)
        if (
            top.ndim != 2
            or top.shape[1] != 3
            or len(top) < 3
            or len(top) % 2 == 0
            or not np.isfinite(top).all()
        ):
            raise ValueError("Expected an ordered upper lip")
        if reach is None:
            reach = np.ptp(top[:, 0]) * 0.5
        if not np.isfinite(reach) or reach <= 0:
            raise ValueError("Missing neutral lip width")
        return cls(top[len(top) // 2].copy(), float(reach))

    def local(self, p):
        return (p - self.origin) / self.reach

    def world(self, p):
        return self.origin + self.reach * p

    def dental_depth(self, inset, curve=0):
        """An absolute front surface. Both inputs are fractions of neutral reach."""
        return self.origin[2] - self.reach * (inset + curve)

    def place_arch(self, surface, inset, curve=0):
        """Seat a shaped arch by its foremost point, preserving local relief.

        The caller supplies the additional return towards the corners as
        a fraction of reach. The midline keeps the prescribed setback.
        """
        z = surface[..., 2]
        target = self.dental_depth(inset, curve)
        advance = self.dental_depth(inset) - np.max(z)
        z[:] = target + (z - np.max(z))
        return float(advance)

    def tongue_offset(self, upper, tongue, behind):
        """Neutral advance before applying the clearance of each jaw pose."""
        return upper[..., 2].max() - behind * self.reach - tongue[..., 2].max()

    @staticmethod
    def column(top, bottom, fraction, depth):
        """A point behind each matched pair of lip samples, including corners."""
        t = np.broadcast_to(fraction, top.shape[:-1])
        q = top + (bottom - top) * t[..., None]
        q[..., 2] -= depth
        return q

    def tongue_travel(self, tongue, lower, desired, reserve):
        """Move an authored tongue with the bite. Leave its Y motion intact.

        Solve one smooth transverse field for the entire tongue. A
        canine may restrain its own side without dragging the centre back.
        Every depth row at the same X shares an identical displacement.
        """
        x, y, z = tongue.T
        back, gap = arch_space(lower, x, y, reserve * self.reach)
        weight = np.exp(-0.56 * ((x - self.origin[0]) / self.reach) ** 2)
        room = back - z + np.maximum(0, gap - 0.06 * self.reach)
        from scipy.optimize import nnls

        at = (x - self.origin[0]) / self.reach
        if not np.all(np.isfinite(room)):
            raise ValueError("Missing tongue support")
        if np.ptp(at) < 1.0e-6:
            return weight * min(desired, np.min(room / weight))
        # Both endpoints of an interpolation interval must respect the
        # most restrictive sample in that interval. Then any value between
        # them respects the clearance too.
        grid = np.linspace(at.min(), at.max(), 33)
        u = (at - grid[0]) / (grid[1] - grid[0])
        limit = np.full(len(grid), desired, float)
        for j in (np.floor(u), np.ceil(u)):
            np.minimum.at(limit, j.astype(int).clip(0, len(grid) - 1), room / weight)
        eye = np.eye(len(grid))
        bend = np.diff(eye, n=2, axis=0) * (0.17 / (grid[1] - grid[0])) ** 2
        slack = nnls(np.vstack((eye, bend)), np.r_[limit - desired, bend @ limit])[0]
        return weight * np.interp(at, grid, limit - slack)


@dataclass(frozen=True)
class DentalArch:
    """Rigid enamel in rest half-widths. Shape and reveal are independent.

    Trace a course from gum to cutting edge then back up the inside.
    A small lingual return closes the bright hook seen from below. At
    either side the edge dives behind the corner before the mesh ends.
    """

    span: float
    inset: float
    edge: float
    bend: float
    return_height: float
    height: float = 0.4

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or min(self.span, self.inset, self.bend, self.return_height, self.height)
            <= 0
        ):
            raise ValueError("Invalid dental arc")

    def courses(self, columns, *, lower=False):
        if columns < 5 or columns % 2 != 1:
            raise ValueError("An arch needs a central incisor column")
        # A continuous enamel section, in the local normal plane of the
        # dental curve. The inner slope begins on the bevel, with no shelf.
        h, d = np.array(
            [
                [1.000, 0.040],
                [0.710, 0.015],
                [0.440, 0.003],
                [0.245, 0.000],
                [0.117, 0.003],
                [0.046, 0.010],
                [0.009, 0.022],
                [0.000, 0.038],
                [0.040, 0.056],
                [0.154, 0.073],
                [0.455, 0.095],
                [0.795, 0.120],
            ]
        ).T[:, :, None]
        u = np.linspace(-1.0, 1.0, columns)[None, :]
        x = u * self.span
        a = u * u
        cusp = 0.0054 * np.cos(16.9 * x) * np.exp(-0.5 * (x / 0.71) ** 2)
        # The arch turns more sharply beyond the canines. Raise the
        # incisal line into the vault before it turns away from the lip.
        turn = 0.14 if lower else 0.31
        arc = self.bend * a * (1 - turn + turn * a)
        slope = 2 * self.bend / self.span * u * (1 - turn + 2 * turn * a)
        rise = self.return_height * a * (0.38 + 0.62 * a)
        if not lower:
            rise += self.return_height * a**2 * (1.48 - 0.62 * a)
        y = self.edge + (1 if lower else -1) * (self.height * h + rise + cusp)
        # Concentric courses follow the labial surface. A parallel Z
        # extrusion leaves a slab end-on in three-quarter views. Limit
        # the offset by the smallest curvature radius at the midline.
        radius = self.span**2 / (2 * self.bend * (1 + 5 * turn))
        width = d * (1 - 0.32 * a)
        inset = width / (1 + (width / (0.88 * radius)) ** 4) ** 0.25
        normal = inset / np.hypot(1, slope)
        depth = arc + normal + 0.5 * cusp
        if lower:
            depth += 0.165 * h
        z = -self.inset - (depth - depth.min())
        return np.stack((x - slope * normal, y, z), axis=-1), h

    def pose(self, frame, columns, *, lower=False):
        points, h = self.courses(columns, lower=lower)
        return frame.world(points), h


def enamel_shade(h, lower=False):
    """Use signed distance up the return, independent of tessellation."""
    gum = np.clip((h - 0.1) / 0.77, 0, 1)
    inside = np.arange(len(h))[:, None] > np.argmin(h[:, 0])
    bounce = np.where(inside, 1 - np.exp(-8 * h**0.62), 0)
    shade = 1 - (1 - 0.58 * gum**1.4) * (1 - 0.98 * bounce)
    return np.clip(shade + (0.16 if lower else 0), 0, 1)


def tongue_depth(lower, x, y, t, reserve=0.13):
    """Roll a tongue from the floor towards the crest behind each canine.

    The biting edge separates the part that must stay inside the jaw
    from the part allowed to rise above it. Distances are normalized.
    """
    back, gap = arch_space(lower, x, y, reserve)
    r = np.clip((gap + 0.04) / 0.27, 0, 1)
    crown = r * r * (3 - 2 * r)
    # The upper margin returns inside the mouth so it never reads as
    # a separate oval hovering in front of the throat.
    return (
        back
        + 0.285 * crown * np.sin(2.5 * t + 0.21)
        + 0.056 * np.sin(4 * t)
        - 0.19 * (1 - t) ** 6
    )


def roll_tongue(points, t, reach):
    """Loft an open tongue guide back under the roof.

    The authored meridians are Bernstein controls for a smooth turn
    from the crest down to the jaw. Retain the final course, the
    ordering of each column, and the height set for each vowel.
    """
    from scipy.special import comb

    if points.ndim != 3 or points.shape[-1] != 3 or len(points) < 3 or reach <= 0:
        raise ValueError("Expected a tongue grid and rest half-width")
    if (np.diff(points[:, :, 1], axis=0) <= 0).any():
        raise ValueError("Tongue meridians must descend towards the floor")
    n = len(points) - 1
    index = np.arange(n + 1)
    # Approach the top on a nearly horizontal tangent. A long, flat
    # cut at the front edge of the mouth would show in a low camera.
    u = np.asarray(t)[:, None]
    s = u * u * (2 - u)
    basis = comb(n, index) * s**index * (1 - s) ** (n - index)
    q = np.einsum("ij,jkl->ikl", basis, points)
    q[..., 2] -= 0.6 * reach * (1 - u) ** 8
    return q, basis


def rebind_lower(teeth, jaw, advance):
    """Recreate rigid lower targets about the repositioned incisor.

    Keep the existing paths of the incisor, including mandibular sliding.
    Transport the new depth offset with the jaw instead of adding it to Z
    after the rotation. The upper teeth stay fixed across all poses.
    """
    half = len(teeth.p) // 2
    lower = teeth.p[half:]
    pivot = lower[np.argmax(lower[:, 2])].copy()
    relative = lower[:, 1:] - pivot[1:]
    index = half + np.argmax(lower[:, 2])
    lower[:, 2] += advance
    for name, (c, s) in jaw["turns"].items():
        delta = teeth.morph.get(name)
        if delta is None:
            if not np.allclose((c, s), (1, 0)):
                raise ValueError(f"Missing jaw pose {name}")
            continue
        glide = delta[index, 1:].copy() + advance * np.array([s, c - 1])
        delta[:half] = 0
        delta[half:, 0] = 0
        delta[half:, 1:] = glide + relative @ np.array([[c - 1, -s], [s, c - 1]])
    jaw_basis(teeth, slice(half, None), pivot[1:] + [0, advance], jaw)


def seat_tongue(frame, teeth, tongue, *, reserve, behind=0.58):
    """Retain the voiced lifts; seat every pose behind its own moving arch."""
    half = len(teeth.p) // 2
    # Find the row break using geometry, independently of triangulation.
    breaks = np.flatnonzero(np.diff(teeth.p[half:, 0]) <= 0)
    if not len(breaks):
        raise ValueError("Expected multiple lower dental rows")
    columns = int(breaks[0]) + 1
    if len(teeth.p) % 2 or columns < 3 or half % columns:
        raise ValueError("Expected two dental grids")
    desired = frame.tongue_offset(teeth.p[:half], tongue.p, behind)
    shifts = {}
    for key in ["rest", *tongue.morph]:
        shape = tongue.p + tongue.morph.get(key, 0.0)
        jaw = teeth.p + teeth.morph.get(key, 0.0)
        lower = jaw[half:].reshape(-1, columns, 3)
        shifts[key] = frame.tongue_travel(shape, lower, desired, reserve)
    tongue.p[:, 2] += shifts["rest"]
    for key, delta in tongue.morph.items():
        delta[:, 2] += shifts[key] - shifts["rest"]
    return {k: float(v[np.argmax(abs(v))]) for k, v in shifts.items()}


def jaw_basis(teeth, lower, pivot, arc):
    """Restore the missing radial component of blended jaw rotations."""
    basis = np.zeros_like(teeth.p)
    basis[lower, 1:] = arc["amplitude"] * (teeth.p[lower, 1:] - pivot)
    teeth.morph[arc["target"]] = basis


def arch_space(lower, x, y, reserve=0):
    """Rear surface and height above the biting edge at a tongue coordinate."""
    if lower.ndim != 3 or lower.shape[2] != 3 or len(lower) < 2:
        raise ValueError("Expected the lower dental courses")
    if not np.all(np.diff(lower[..., 0], axis=1) > 0):
        raise ValueError("Lower arch must be ordered left to right")

    # A normal section changes X with depth. Intersect each course at
    # the tongue sample before reducing over the arch.
    def envelope(axis):
        return np.minimum.reduce(
            [np.interp(x, row[:, 0], row[:, axis]) for row in lower]
        )

    back = envelope(2)
    gap = envelope(1) - y
    return back - reserve, gap
