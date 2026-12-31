"""Quintic easing with zero first and second derivatives at both endpoints."""

import numpy as np


def ease(a, b, x):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s**3 * (10 + s * (6 * s - 15))
