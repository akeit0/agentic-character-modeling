"""Resample a combed surface in sections, with regular loops between tapers."""

import numpy as np

from ..mesh import split
from .loops import course
from .topology import restore


def bounded_spacing(points, arc, count, error=None):
    """Indices after the first knot, preserving the last. Keep a curved cross-section.

    Both the source and its reconstruction are piecewise affine in arc.
    The norm of the residual is convex between successive knots of their
    union. It vanishes at each new sample, so testing old knots suffices.
    """
    n = len(arc)
    if not 0 < count < n or not np.all(np.diff(arc) > 0):
        raise ValueError("Invalid section spacing")
    if error is not None and (not np.isfinite(error) or error < 0):
        raise ValueError("Invalid section error")
    for k in range(count, n):
        grid = np.linspace(arc[0], arc[-1], k + 1)
        ids = np.interp(grid, arc, np.arange(n))
        if error is None:
            return ids[1:]
        fitted = [np.interp(arc, grid, np.interp(grid, arc, v)) for v in points.T]
        if np.linalg.norm(np.column_stack(fitted) - points, axis=1).max() <= error:
            return ids[1:]
    # An evenly spaced track may miss a sharp turn even at the input resolution.
    return np.arange(1, n, dtype=float)


def panels(p, counts, reverse=False, cut=True):
    q, t = course(counts, cut)
    if reverse:
        t = t[:, ::-1]
        q = q[:, ::-1]
    if not len(q):
        return t, None
    f = split(p, q, [])
    return np.vstack([f, t]), restore(f, q)
