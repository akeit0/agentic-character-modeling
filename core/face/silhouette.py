"""Horizontal support and visibility in an orthographic camera."""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene


def sections(mesh, heights):
    p, f = mesh.p, mesh.f
    a = p[f.ravel()]
    b = p[np.roll(f, -1, axis=1).ravel()]
    # A consistently wound closed region crosses each edge twice in
    # opposing directions. Retain the two orientations for open rims.
    lo = np.minimum(a[:, 1], b[:, 1])
    hi = np.maximum(a[:, 1], b[:, 1])
    use = (hi > lo) & (lo <= np.max(heights)) & (hi > np.min(heights))
    a, b, lo, hi = [v[use] for v in (a, b, lo, hi)]
    for h in heights:
        cut = (lo <= h) & (hi > h)
        start = a[cut]
        d = b[cut] - start
        yield start + d * ((h - start[:, 1]) / d[:, 1])[:, None]


def supports(mesh, heights, angles):
    """Positive yaw makes the actor's left eye the near eye."""
    a = np.deg2rad(angles)
    directions = np.stack([np.cos(a) * np.where(a > 0, -1, 1), np.zeros_like(a), abs(np.sin(a))])
    values = []
    for h, points in zip(heights, sections(mesh, heights), strict=True):
        if not len(points):
            raise ValueError(f"No surface at height {h}")
        values.append(np.max(points @ directions, axis=0))
    return np.stack(values)


class Surface:
    def __init__(self, meshes):
        self.scene = EmbreeScene()
        self.items = [TriangleMesh(self.scene, m.p.astype("f"), m.f.astype("i")) for m in meshes]

    def project(self, trial, normals, distance):
        """Project a pattern to its finished support along its design normal."""
        start = trial.reshape(-1, 3)
        n = normals.reshape(-1, 3)
        result = self.scene.run(
            (start + distance * n).astype("f"), (-n).astype("f"), query="DISTANCE"
        )
        if not np.all((result >= 0) & (result < 2 * distance)):
            raise ValueError("No backing surface in the specified interval")
        return (start + (distance - result[:, None]) * n).reshape(trial.shape)

    @staticmethod
    def rays(x, y, yaw=0):
        x, y = np.broadcast_arrays(x, y)
        a = np.deg2rad(yaw)
        sight = np.array([np.sin(a), 0, np.cos(a)])
        origin = np.stack([x * np.cos(a), y, -x * np.sin(a)], -1).reshape(-1, 3) + sight * 500
        direction = np.broadcast_to(-sight, origin.shape)
        return origin.astype("f"), direction.astype("f")

    def hit(self, x, y, yaw=0):
        r = self.scene.run(*self.rays(x, y, yaw), query="DISTANCE")
        return np.where(r > 1000, np.nan, 500 - r).reshape(np.broadcast(x, y).shape)
