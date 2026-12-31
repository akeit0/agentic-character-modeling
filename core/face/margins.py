"""Maintain clearance between the two banks of an animated opening."""

import numpy as np

from .loops import step


def rows_at(quads, rim, sign):
    """Include the two rows turned inward and three on the exterior."""
    rows = [rim[::sign]]
    for _ in range(3):
        rows.append(step(quads, rows[-1]))
    for _ in range(2):
        rows.insert(0, step(quads, rows[0][::-1])[::-1])
    return np.array(rows)[:, ::sign]
