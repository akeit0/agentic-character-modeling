"""Generate whole locks and smaller wisps from load-bearing hair guides."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline

from .elastic import Fibre, Strip, norm, resample
from .fibre_contact import drape


def unit(v):
    d = norm(v)
    if d.min() < 1e-8:
        raise ValueError("Singular hair frame")
    return v / d[..., None]


def base(rails, camber, fraction):
    """A curved sheet between two material rails, evaluated across its width."""
    lo, hi = rails.transpose(1, 0, 2)
    axis = hi - lo
    cross = np.cross(unit(axis), unit(np.gradient(rails.mean(axis=1), axis=0)))
    if norm(cross).min() < 0.05:
        raise ValueError("Hair rail folded longitudinally")
    rise = unit(cross) * np.broadcast_to(camber, (len(axis),))[:, None]
    u = np.asarray(fraction)[None, :, None]
    points = lo[:, None] + u * axis[:, None] + 4 * u * (1 - u) * rise[:, None]
    tangent = axis[:, None] + 4 * (1 - 2 * u) * rise[:, None]
    return points, unit(np.cross(tangent, np.gradient(points, axis=0)))


@dataclass(frozen=True)
class Section:
    # Sag as a fraction of span and a saturating half thickness.
    bow: float = 0.085
    radius: float = 2.55
    ratio: float = 0.105

    def __post_init__(self):
        if not (0 <= self.bow < 0.5 and 0 < self.radius < np.inf and 0 < self.ratio < 1):
            raise ValueError("Invalid hair section")

    def __call__(self, rails, angles, side=1):
        if side not in (-1, 1):
            raise ValueError("Expected a handedness")
        span = norm(rails[:, 1] - rails[:, 0])
        mid, normal = base(rails, side * self.bow * span, (1 + np.sin(angles)) * 0.5)
        radius = self.radius * np.tanh(self.ratio * span / self.radius)
        # Keep a tiny, rounded edge at a tapered tip.
        radius = np.maximum(radius, np.minimum(0.105, span * 0.32))
        return mid + side * normal * radius[:, None, None] * np.cos(angles)[None, :, None]


class Guide:
    """A material curve independent of output density. t runs along the lock."""

    def __init__(self, lines, s):
        self.rails = np.asarray(lines, float)
        material = s
        self.length = material[-1]
        self.t = material / self.length
        self.curve = CubicSpline(self.t, self.rails, axis=0, bc_type="natural")

    def __call__(self, t):
        return self.curve(t)


def peak_turn(values):
    direction = unit(values)
    dots = (direction[:-1] * direction[1:]).sum(axis=-1)
    return float(np.degrees(np.arccos(dots.min().clip(-1, 1))))


def shape(p):
    """Reject a doubled-back edge or local frame flip even on unlit guides."""
    axis = unit(p[:, 1] - p[:, 0])
    step = np.diff(p, axis=0)
    turn = peak_turn(step)
    roll = peak_turn(axis)
    # Up to a right angle can be ordinary taper at a cut, but the
    # two sides cannot turn longitudinally back through the same cell.
    if max(turn, roll) >= 90 or np.any((step[:, 0] * step[:, 1]).sum(axis=1) <= 0):
        raise ValueError(f"Reversal on hair guide (turn {turn:.2f}, roll {roll:.2f})")
    return {"turn": turn, "roll": roll}


def grow(
    rails,
    section,
    *,
    side=1,
    step=6.0,
    fibre=None,
    layers=(),
    guide=None,
    limit=None,
    report=None,
):
    """Clamp the root and take-off direction, then solve in material space."""
    seed = resample(rails, step)
    shape(seed)
    phase = np.linspace(0, 1, len(seed))
    if guide is None:
        guide = (
            0.95
            + 18 * np.exp(-(((phase - 1) / 0.046) ** 2))
            + 6.7 * np.exp(-((phase / 0.128) ** 2))
        )
    material = fibre or Fibre()
    angle = np.linspace(-np.pi, np.pi, 41)
    if limit is not None and not 0 < limit < 1:
        raise ValueError("Invalid relative strain limit")
    for attempt in range(4):
        model = Strip(seed, material, guide=guide, pin=2)
        state = {}
        solved = drape(
            model,
            lambda p, t: section(p, angle, side),
            0.5 + 0.5 * np.sin(angle),
            layers,
            report=state,
        )
        result = Guide(solved, model.s)
        state.update(shape(result(np.linspace(0, 1, 4 * len(seed) + 1))))
        error = max(state["strain"]["length"], state["strain"]["width"])
        if limit is None or error <= limit:
            if report is not None:
                report.update(state, retries=attempt)
            return result
        # Re-solve from the same rest material. Iterating directly on
        # stretched edges would quietly make the drift permanent.
        material = replace(material, stretch=material.stretch * 2, width=material.width * 2)
    raise ArithmeticError(f"Excessive strain {error:.4g} for limit {limit:.4g}")
