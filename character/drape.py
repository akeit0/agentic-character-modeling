"""Drape a forked sheet using both material edges and a moving face envelope."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from core.expressions import mix
from core.face.ocular import displaced
from core.groom.elastic import Fibre, Strip, sweep_path
from core.groom.fibre_contact import Support
from core.mesh import smooth


class Drape:
    def __init__(self, meshes, profile, spec, flow_length=0):
        self.flow_length = flow_length
        self.start, self.end = spec["approach"]
        self.share = spec["share"]
        if not 0 <= spec["lateralTravel"] <= self.end - self.start:
            raise ValueError("Invalid lateral travel")
        self.radius = spec["roundness"]
        self.gap = spec["clearance"]
        if not (
            0 < self.share <= 1
            and 0 < self.start < self.end
            and 0 < self.radius < 0.5
            and self.gap > 0
        ):
            raise ValueError("Invalid approach to forehead")
        self.fibre = Fibre(bend=spec["bend"], twist=spec["twist"], gravity=(0, 0.65, 0))
        self.reports = []
        # In projected coordinates the socket is a hole. Support the lock
        # over the eye, including the swept volume of the lash tips.
        obstacles = []
        for mood in ["", *profile["expressions"]]:
            for blink in (0, 0.5, 1):
                w = mix(profile, {mood: 1}, {}, [blink, blink], 0)
                for name in ("Skin", "Lashes", "Brows", "Fold"):
                    if name in meshes:
                        p, f = displaced(meshes[name], w)
                        keep = (p[:, 2] > 10) & (p[:, 1] < 405)
                        faces = f[keep[f].any(1)]
                        obstacles.append((p, faces))
        y, x = np.mgrid[:440, -210:211]
        xy = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        support = Support(obstacles)
        z = support.depth(xy, np.array([0.0, 0.0, 1.0])).reshape(x.shape)
        z = np.maximum(z, 0)
        # Follow the highest nearby feature with a smooth continuous envelope.
        near = maximum_filter(z, 7)
        # Continue the surface over socket openings and past the temple.
        # Estimate the transverse curvature on the forehead. The support
        # in the free span must not follow individual lashes or the nose.
        keep = (abs(x) < 118) & (y > 120) & (y < 226) & (z > 70)
        lateral = np.polyfit(x[keep], (z - z[:, 210, None])[keep], 2)[0]
        vault = np.quantile(
            near[:, 130:291] - lateral * x[:, 130:291] ** 2, 0.7, axis=1
        )
        vault = gaussian_filter(vault, 13.0)
        vault[y[:, 0] > 280] = vault[280]
        field = vault[:, None] + lateral * x**2
        excess = np.maximum(near - field, 0)
        excess[(y > 290) & (abs(x) < 65)] = 0
        self.depth = field + gaussian_filter(maximum_filter(excess, (27, 23)), (13, 11))

        # A front-axis offset alone loses clearance on a steep temple.
        # Leave one material sample for the lateral fit of the band.
        slope = np.gradient(self.depth, axis=1)
        self.depth += self.gap * (np.hypot(1, slope) - 1) + spec["lateralTravel"] * abs(
            slope
        )

    def guide(self, x, y, z, role):
        if role not in ("front", "temple"):
            return np.zeros_like(z)
        floor = map_coordinates(
            self.depth, [y.ravel(), (x + 210).ravel()], order=3, mode="nearest"
        ).reshape(x.shape)
        weight = smooth(self.start, self.end, y) * smooth(423, 296, y)
        weight *= smooth(180, 123, abs(x))
        # The cheek lock continues into a free end, outside the support.
        target = floor + self.gap
        return weight * (
            self.share * np.minimum(0, target - z) + np.maximum(0, target - z)
        )

    def shape(self, both, role, u, local, release, root, support_mode=None):
        if support_mode not in (None, "under") and (
            role != "temple"
            or support_mode not in ("cheek", "fall")
            or not self.flow_length
        ):
            raise ValueError("Separate cheek and falling locks require a temple sweep")
        mid = both.mean(axis=2)
        contact = 1.0
        if role in ("front", "temple"):
            shift = self.guide(*np.moveaxis(mid, -1, 0), role)
            if role == "temple" and self.flow_length and support_mode != "cheek":
                # The lateral seam meets the unshifted side locks.
                inward = u if mid[-1, :, 0].mean() < 0 else 1 - u
                contact = smooth(0, 0.55, inward)
                shift *= contact
            both[:, :, :, 2] += shift[:, :, None]
        if root and role in ("front", "temple") and self.flow_length:
            # Lift the unsupported middle of the sheet with its own
            # longitudinal rails. Only the face edge follows the socket.
            z = both[:, :, :, 2].mean(axis=2)
            span = np.linalg.norm(np.diff(mid, axis=0), axis=-1).mean(axis=1).sum()
            curve = sweep_path(z, span, 0.78 * self.flow_length)
            if support_mode == "fall":
                # Continue the long lock past the socket along its own
                # longitudinal guide. Keep the seam with the side sheet.
                lift = (
                    (curve - z) * smooth(self.start, self.end, mid[:, :, 1]) * contact
                )
            else:
                lift = np.maximum(curve - z, 0) * np.sin(np.pi * u)
            both[:, :, :, 2] += lift[:, :, None]
        # Two rails, in arc length. Clamp the entry/tangent of each split
        # and keep the measured exit. Remove high frequency residuals from
        # the interior as well as from both boundaries.
        seed = both[:, [0, -1]].mean(axis=2)
        if len(seed) >= 5:
            stats = {}
            weights = np.ones(len(seed)) * (3 if role in ("front", "temple") else 0.7)
            weights[-1] = 1e5
            strip = Strip(seed, self.fibre, guide=weights, pin=2)
            result = strip.relax(report=stats)
            self.reports.append(stats)
            v = (u - u[0]) / (u[-1] - u[0])
            delta = result - seed
            # Keep the station heights of the two sides identical.
            delta[:, :, 1] = 0
            shift = delta[:, 0:1] * (1 - v[:, None]) + delta[:, 1:] * v[:, None]
            both += shift[:, :, None]
        if role in ("front", "temple"):
            # The same convex section enters the fork, then two arches
            # develop. Never extrude just the back of a selected strand.
            width = abs(mid[:, -1, 0] - mid[:, 0, 0])[:, None]
            width0 = width / (u[-1] - u[0]) if not root else width
            arch = (1 - release) * width0 * np.sin(
                np.pi * u
            ) + release * width * np.sin(np.pi * local)
            if support_mode == "under":
                arch *= 0.63
            height = self.radius * arch * smooth(self.start, self.end, mid[:, :, 1])
            both[:, :, 0, 2] += height
