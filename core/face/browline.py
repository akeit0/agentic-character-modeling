"""A tapered, editable brush with an independently controlled centre and width."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


def layout(points, rows, cols, *, focus=0.9, power=0.86, cubic=False):
    x, axis, width = np.asarray(points, float).T
    if width.min() < 0 or width.max() <= 0:
        raise ValueError("Bad brow thickness")
    t = np.linspace(0, 1, rows)
    t -= focus * np.sin(2 * np.pi * t) / (2 * np.pi)
    a = x[0] + t * np.ptp(x)
    # Shape-preserving interpolation keeps a taper monotone even at the
    # turning point of the centreline. Collapse just the terminal columns.
    h = PchipInterpolator(x, width)(a).clip(min=0)
    curve = CubicSpline(x, axis, bc_type="natural") if cubic else PchipInterpolator(x, axis)
    counts = np.maximum(1, np.rint(cols * (h / h.max()) ** power)).astype(int)
    counts[[0, -1]] = 0
    v = np.concatenate([np.linspace(-0.5, 0.5, n + 1) if n else [0] for n in counts])
    return counts, v, *(np.repeat(p, counts + 1) for p in (t, a, curve(a), h))
