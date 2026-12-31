"""Limit folds on a deforming triangulation."""

import numpy as np


def area(p):
    return np.cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :])


def height(q, n):
    return np.einsum("...i,...i->...", area(q), n)


def between(a, b, n):
    # f(t) = f(0) + Bt + Ct² for the projected area under a linear blend.
    start = height(a, n)
    end = height(b, n)
    quad = height(b - a, n)
    t = np.where(end < start, 1.0, 0.0)
    t = np.where(
        quad > 1e-12,
        np.clip(0.5 + 0.5 * (start - end) / np.maximum(quad, 1e-12), 0, 1),
        t,
    )
    return (1 - t) * start + t * end - t * (1 - t) * quad, t
