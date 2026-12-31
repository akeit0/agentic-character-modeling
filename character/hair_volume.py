"""Build the underside of the same locks from scalp and ear clearances."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from core.groom.fibre_contact import Support
from core.mesh import smooth


class Undercoat:
    """Shared polar envelope sampled at one degree and one head unit."""

    def __init__(self, meshes, profile, spec):
        self.spec = spec
        if not 0 < spec["share"] < 1 or not 0 < spec["maxDepth"] < 100:
            raise ValueError("Check the interior hair envelope")
        self.start, self.full = spec["onset"]
        if self.start >= self.full:
            raise ValueError("Hair volume needs a root and a full station")
        from core.expressions import mix
        from core.face.ocular import displaced

        parts = [
            meshes[k]
            for k in ("Skin", "Ears", "Torso", "Kohl", "Brows", "Lashes")
            if k in meshes
        ]
        obstacles = [(m.p, m.f) for m in parts]
        for m in parts:
            if m is meshes.get("Lashes"):
                for key in ("", *profile["expressions"]):
                    for blink in (0, 0.5, 1):
                        obstacles.append(
                            displaced(m, mix(profile, {key: 1}, {}, [blink, blink], 0))
                        )
        support = Support(obstacles)
        a, y = np.meshgrid(np.deg2rad(np.arange(360)), np.arange(541))
        n = np.column_stack([np.sin(a.ravel()), np.zeros(a.size), np.cos(a.ravel())])
        start = n * 500
        start[:, 1] = y.ravel()
        radius = 500 - support.scene.run(
            start.astype("f"), (-n).astype("f"), query="DISTANCE"
        ).reshape(y.shape)
        radius[~np.isfinite(radius) | (radius < 0)] = 0
        enlarged = maximum_filter(radius, (19, 13), mode=("nearest", "wrap"))
        self.radius = gaussian_filter(enlarged, (5, 3), mode=("nearest", "wrap"))

    def shape(self, both, role, progress, ridge):
        # The outer surface, fork, tip and existing side faces remain shared.
        inside = both[:, :, 1]
        x, y, z = np.moveaxis(inside, -1, 0)
        a = np.rad2deg(np.arctan2(x, z)) % 360
        h = map_coordinates(
            self.radius, [y.clip(0, len(self.radius) - 1), a], order=1, mode="grid-wrap"
        )
        distance = np.hypot(x, z)
        gap = np.maximum(0, distance - h - 5)
        t = smooth(self.start, self.full, y) * (1 - progress**1.55)
        width = np.minimum(self.spec["share"] * gap, self.spec["maxDepth"]) * t
        width *= 0.78 + 0.22 * ridge**2
        v = width / np.maximum(distance, 1)
        if role == "temple":
            x -= x * v * smooth(0, 34, abs(x) - abs(x).min(axis=1, keepdims=True))
        else:
            x -= x * v
        z -= z * v
