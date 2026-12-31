"""Measure extra lateral travel during lock generation, in physical units."""

import json

import numpy as np


def reversal(x):
    """Distance travelled against the better of a single peak or a single trough."""
    x = np.asarray(x)
    total = np.abs(np.diff(x, axis=0)).sum(axis=0)
    single = np.max(np.abs(x - x[0]) + np.abs(x[-1] - x), axis=0)
    return np.maximum(0, (total - single) * 0.5)


def band(path, lo, hi):
    # Interpolate both cut planes, so changing tessellation does not
    # change which portion of the strand is included.
    y = path[:, 1].copy()
    y[np.abs(y - hi) < 1e-7] = hi
    y[np.abs(y - lo) < 1e-7] = lo
    a = np.flatnonzero((y[1:] > lo) & (y[:-1] <= lo))
    b = np.flatnonzero((y[1:] >= hi) & (y[:-1] < hi))
    if not len(a) or not len(b) or a[-1] >= b[0]:
        return None
    i, j = a[-1], b[0]

    def cut(i, v):
        return path[i] + (path[i + 1] - path[i]) * ((v - y[i]) / (y[i + 1] - y[i]))

    return np.vstack([cut(i, lo), path[i + 1 : j + 1], cut(j, hi)])


class Flow:
    """Sample the same material rails while each construction step runs."""

    def __init__(self, low, high):
        self.limits = low, high
        self.yaw = np.arange(-90, 91)
        a = np.radians(self.yaw)
        self.basis = np.array([np.cos(a), np.zeros_like(a), -np.sin(a)])
        self.steps = {}
        self.joins = {}

    def record(self, k, stage, grid):
        # No render or visibility test. Even a covered edge can turn back.
        n = grid.shape[1]
        rails = (grid[:, 0], grid[:, (n - 1) // 2 : n // 2 + 1].mean(1), grid[:, -1])
        result = {}
        for name, rail in zip(("left", "middle", "right"), rails, strict=True):
            co = band(rail, *self.limits)
            if co is None:
                continue
            travel = reversal(co @ self.basis)
            result[name] = {
                "points": co.round(5).tolist(),
                "returnTravel": travel.round(5).tolist(),
            }
        if result:
            self.steps.setdefault(int(k), {})[stage] = result

    def forks(self, k, stage, points, root, branches):
        # Record the real incoming and outgoing segments. A deliberate
        # change of direction near a tip is not a failure criterion.
        data = []
        for columns, band, _, _ in branches:
            a, b, c = (
                points[root[-2, columns], 0],
                points[root[-1, columns], 0],
                points[band[0], 0],
            )
            data.append(np.stack([a, b, c], axis=1).round(5).tolist())
        self.joins.setdefault(int(k), {})[stage] = data

    def sheets(self, groups, layout, stage):
        for key, parts in groups.items():
            for mesh, r in zip(parts, layout[key], strict=True):
                n = len(r["rootRow"])
                end = r["tips"][0]["rows"][0][0]
                self.record(
                    r["index"], stage, mesh.p[r["rootOffset"] : end].reshape(-1, n, 3)
                )

    def save(self, path):
        path.write_text(
            json.dumps(
                {
                    "band": self.limits,
                    "yaw": self.yaw.tolist(),
                    "locks": self.steps,
                    "joins": self.joins,
                }
            ),
            encoding="utf8",
        )
