"""Distribute a tied fan through its cross section using area coordinates."""

import numpy as np
from scipy.optimize import brentq

from tools.portrait.comb_sheet import release_sheet
from tools.portrait.rail_section import norm, unit


def levels(shares):
    """Invert the area of a circular segment at the centre of each band."""
    mass = np.asarray(shares, float)
    if mass.ndim != 1 or not np.isclose(mass.sum(), 1) or min(mass) <= 0:
        raise ValueError("Expected positive shares of one section")

    def cumulative(x):
        return 0.5 + (np.arcsin(x) + x * np.sqrt(max(0, 1 - x * x))) / np.pi

    return np.array(
        [
            brentq(lambda v, target=s: cumulative(v) - target, -1, 1)
            for s in np.cumsum(mass) - mass * 0.5
        ]
    )


class DepthComb:
    """Material from the underside of each scalp band passes through
    the knot in layers. Sort by the component along the fall normal once.
    At each height the chords follow the same twist and radii as the curl.
    """

    def __init__(self, comb, radius, angle):
        if not 0.2 < radius < 1:
            raise ValueError("Expected chords inside the outer comb")
        self.comb = comb
        self.radius = radius
        self.angle = np.deg2rad(angle)
        cuts = comb.divisions(comb.start)[0]
        normal = np.sin(
            0.5 * (cuts[:-1] + cuts[1:])
            - np.deg2rad(comb.chart(comb.start)[4])
            + self.angle
        )
        order = np.argsort(normal)
        self.level = np.empty_like(normal)
        self.level[order] = levels(np.diff(comb.mass)[order])

    def bank(self, h, i):
        x, z, rx, rz, phase, _ = self.comb.chart(h).T
        angle = self.angle - np.deg2rad(phase)
        normal = np.c_[rx * np.cos(angle), np.zeros_like(x), rz * np.sin(angle)]
        tangent = np.c_[rx * np.sin(angle), np.zeros_like(x), -rz * np.cos(angle)]
        v = self.level[i]
        # Turn through the section from the inner bend to the outer
        # bend as the hair falls. The map fixes +/-1, with derivative
        # >= 1-2*drift, so the ordering survives the sweep.
        fraction = (h - self.comb.start) / (self.comb.stop - self.comb.start)
        offset = -0.24 * np.sin(2 * np.pi * fraction)
        depth = v + offset * (1 - v * v)
        center = np.c_[x, h, z] + self.radius * depth[:, None] * normal
        across = 2 * self.radius * np.sqrt(1 - depth[:, None] ** 2) * tangent
        # One continuous parabolic roll across the stack, fading at the
        # perimeter so neighbouring fibres cannot trade places.
        arch = 0.046 * norm(across) * unit(normal) * (1 - v * v)
        return center, across, arch

    def ends(self, i, height, control, tip, fall, end, share):
        """Transport the layer order into the free curl. Keep a fraction
        of the individual gesture around the shared terminal direction."""
        v = self.level[i]
        _, _, rx, rz, phase, _ = self.comb.chart(height)
        angle = self.angle - np.deg2rad(phase)
        across = np.array([rx * np.cos(angle), 0, rz * np.sin(angle)])
        bend = fall + share * (control - fall) + 0.63 * v * across
        # Roll the ends back under the outer curl. The shorter arc on
        # either side of a chord ends progressively earlier than the middle.
        end = end + share * (tip - end) + 0.39 * v * across
        end[1] -= min(rx, rz) * (0.026 + 0.25 * v * v)
        # Use the section at the height of the *end*. The departing
        # chord is still broad where the outer curl has already narrowed.
        # A smooth radial map keeps the terminal fibres inside that curl.
        x, z, rx, rz, _, _ = self.comb.chart(np.clip(end[1], height, self.comb.stop))
        axis = np.array([x, end[1], z])
        rho = np.hypot((end[0] - x) / rx, (end[2] - z) / rz) / self.radius
        end = axis + (end - axis) / (1 + rho**4) ** 0.25
        return bend, end

    def release(self, i, height, control, tip, lean, envelope):
        h = np.linspace(self.comb.start, height, 73)
        return release_sheet(h, *self.bank(h, i), control, tip, lean, envelope)
