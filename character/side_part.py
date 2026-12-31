"""Use the same descending edge to design both sides of a parting."""

import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from core.mesh import smooth


def read_map(spec, folder):
    data = json.loads((folder / spec.pop("map")).read_bytes())
    front = next(v for v in data["views"] if v["id"] == "front")
    spec["samples"] = {
        key: front["samples"][key] for _, _, key in spec["banks"] + spec["cuts"]
    }


class SidePart:
    def __init__(self, head, spec):
        self.length = head.flow_length
        self.overlap = spec["underlap"]
        self.leaders = {
            k: np.asarray(v["trunk"])
            for k, v in head.ribbons.items()
            if v.get("support") == "fall"
        }
        self.joins = {}
        for k, a in self.leaders.items():
            for edge in (0, -1):
                branch = head.ribbons[k]["branches"][edge]
                self.joins[k, edge] = (branch[0][2 + edge] - a[-1, 1]) / (
                    a[-1, 2] - a[-1, 1]
                )
        self.rails = {}
        self.count = len(head.angles[0]) - 1
        self.banks = spec["banks"]
        self.cuts = spec["cuts"]
        self.lines = {k: np.asarray(v) for k, v in spec["samples"].items()}

    def trace(self, k, grid, u):
        guide = grid[:, :, 0]
        offset = np.zeros_like(guide)
        for root, edge, key in self.banks:
            if k != root:
                continue
            line = self.lines[key]
            sign = np.sign(line[-1, 0])
            # Use a diagonal station. The arch can be horizontal at
            # its crest and vertical further down.
            v = np.array([sign, 1.0])
            s = line @ v
            xy = guide[:, edge, :2]
            t = xy @ v
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            fit = PchipInterpolator(s, line, axis=0)(np.clip(t, *s[[0, -1]]))
            delta = fit - xy
            weight = (
                smooth(0, 0.34 * self.length, along)
                * smooth(s[0] - 0.25 * self.length, s[0], t)
                * smooth(s[-1] + 0.45 * self.length, s[-1], t)
            )
            delta = (
                gaussian_filter1d(
                    delta * weight[:, None],
                    0.12 * self.length / np.mean(np.diff(along)),
                    axis=0,
                )
                * smooth(0, 0.23 * self.length, along)[:, None]
            )
            share = u if edge else 1 - u
            offset[:, :, :2] += delta[:, None, :] * share[None, :, None]
            offset[:, :, 2] += (0.65 * (delta[:, 1] - sign * delta[:, 0]))[
                :, None
            ] * share
        grid += offset[:, :, None, :]

    def divide(self, k, grid, u, span):
        trunk = self.leaders[k]
        y = grid[:, :, 0, 1]
        x = PchipInterpolator(trunk[:, 0], trunk[:, 1:], axis=0)(
            np.clip(y, trunk[0, 0], trunk[-1, 0])
        )
        goal = x[..., 0] * (1 - u) + x[..., 1] * u
        entry = smooth(0, self.length, np.linspace(0, span, len(grid)))[
            :, None
        ] * smooth(trunk[0, 0] - 0.25 * self.length, trunk[0, 0] + 0.8 * self.length, y)
        for root, edge, key in self.cuts:
            if k != root:
                continue
            path = self.lines[key]
            join = self.joins[k, edge]
            yy = y[:, 0]
            # The faint edge is a material line, not a slit in the surface.
            point = PchipInterpolator(path[:, 1], path[:, 0])(
                yy.clip(path[0, 1], path[-1, 1])
            )
            shift = point - ((1 - join) * x[:, 0, 0] + join * x[:, 0, 1])
            shape = np.minimum(u / join, (1 - u) / (1 - join))
            goal += (smooth(path[0, 1] - 0.45 * self.length, path[0, 1], yy) * shift)[
                :, None
            ] * shape
        dx = (goal - grid[:, :, 0, 0]) * entry
        grid[:, :, :, 0] += dx[:, :, None]
        grid[:, :, :, 2] -= 0.7 * np.sign(trunk[-1, 1]) * dx[:, :, None]

    def plant(self, k, points, root, chains, span):
        sign = 1 if self.leaders[k][-1, 1] > 0 else -1
        edge = -1 if sign > 0 else 0
        band = chains[edge][1]
        t = np.linspace(0, span, len(root))
        band_line = points[band[:, edge], 0]
        line = np.vstack([points[root[:, edge], 0], band_line])
        s = np.r_[t, span + band_line[:, 1] - line[len(root) - 1, 1]]
        self.rails[k + sign] = sign, PchipInterpolator(s, line, axis=0), False
        inner = -1 - edge
        self.rails[(k - sign) % self.count] = (
            sign,
            PchipInterpolator(t, points[root[:, inner], 0], axis=0),
            True,
        )

    def bank(self, k, grid, u, span, points, chains):
        sign, curve, wing = self.rails[k]
        index = 0 if sign > 0 else -1
        t = np.linspace(0, span, len(grid))
        line = curve(np.minimum(t, curve.x[-1]))
        weight = smooth(0, (0.6 if wing else 1) * self.length, t)
        if wing:
            weight *= smooth(span, span - self.length, t)
            index = -1 - index
            width = u if sign > 0 else 1 - u
            line[:, 0] += sign * self.overlap * 1.5
            line[:, 2] -= self.overlap * 1.7
            delta = line - grid[:, index, 0]
            grid += (weight[:, None] * width)[:, :, None, None] * delta[
                :, None, None, :
            ]
            for cols, band, tip, reach in chains:
                v = np.linspace(0, 1, len(band) + 2)[1:-1]
                points[band, :, 2] -= (
                    self.overlap * (smooth(0, 1, v)[:, None] * width[cols])[:, :, None]
                )
                points[tip, :, 2] -= self.overlap * width[cols].mean()
            return
        down = smooth(0, 2 * self.length, t)
        line[:, 0] -= sign * self.overlap * 1.6 * down
        line[:, 1] += 1.0 - down
        line[:, 2] += self.overlap * (1 - 0.45 * down)
        delta = line - grid[:, index, 0]
        width = (1 - u if sign > 0 else u) ** 2
        grid += (weight[:, None] * width)[:, :, None, None] * delta[:, None, None, :]
        for cols, band, tip, reach in chains:
            v = np.linspace(0, 1, len(band) + 2)[1:-1]
            gain = smooth(1, 0, v)
            points[band] += (gain[:, None] * width[cols])[:, :, None, None] * delta[-1]
