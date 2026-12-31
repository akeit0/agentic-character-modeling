"""Fit an orbit from active eyelid loops and seat a rotating polar cap inside it."""

import numpy as np

from ..mesh import Mesh, unit
from .shapes import radial_grid

UV_RADIUS = 0.499


def polar(center, radius, direction, ru, rv, steps=16, count=104):
    xy, f = radial_grid(steps, count)
    ex = unit(np.cross([0.0, 1.0, 0.0], direction))
    ey = np.cross(direction, ex)
    u, v = (xy * [ru / radius, rv / radius]).T
    w = np.sqrt(np.maximum(0, 1 - u * u - v * v))
    n = u[:, None] * ex + v[:, None] * ey + w[:, None] * direction
    return Mesh(center + n * radius, f, None, n=n, uv=xy * UV_RADIUS + 0.5)
