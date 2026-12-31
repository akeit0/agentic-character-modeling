"""Fitted panels, gathered sleeves and folded ribbon strips."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .mesh import (
    Mesh,
    course,
    ellipsoid,
    gaussian,
    grid,
    join,
    mirror,
    smooth,
    split,
    table,
    unit,
    vec,
)


def turn(p, offset, yaw):
    t = np.deg2rad(yaw)
    c, s = np.cos(t), np.sin(t)
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) + offset


def pair(panel):
    return [panel, mirror(panel)]


def loop(length, width, slope, n, color):
    """A doubled loop with a rounded turn and a crease pinched at the knot."""
    if not length > 0 or not width > 0:
        raise ValueError("A loop needs positive length and half height")
    v = np.linspace(-1, 1, 4 * n + 1)[None, :]
    # Coordinate stations include the entire end turn at both resolutions.
    controls = np.array(
        [
            [0, 0, 0.09, 0.32],
            [0.16, 0.32, 0.65, 0.63],
            [0.38, 0.86, 0.64, 0.99],
            [0.45, 0.98, 0.47, 1],
            [0.5, 1, 0.03, 1],
            [0.55, 0.99, -0.36, 1],
            [0.64, 0.78, -0.51, 0.92],
            [0.82, 0.33, -0.5, 0.55],
            [1, 0, -0.21, 0.29],
        ]
    )
    s = np.linspace(0, 1, 10 * n + 1)
    x, z, w = PchipInterpolator(controls[:, 0], controls[:, 1:].T, axis=1)(s)
    scale = x[:, None]
    y = w[:, None] * v * width - 4 * np.sin(scale * np.pi)
    fold = gaussian(v, 0.25) * gaussian(scale - 0.36, 0.24)
    z = (z[:, None] + 0.16 * (1 - v * v) - 0.32 * fold) * width
    alpha = np.arctan(slope)
    c, b = np.cos(alpha), np.sin(alpha)
    X, Y = scale * length * c - y * b, scale * length * b + y * c
    p = vec(X * (1 - 0.068 * v * v), Y, z)
    tint = (
        0.89
        + 0.13 * gaussian(scale - 0.62, 0.36)
        - 0.3 * fold
        - 0.22 * abs(v) ** 4
        - 0.17 * smooth(0.53, 0.62, s[:, None])
    )
    return grid(p, reverse=True, color=tint[..., None] * color, uv=vec(s[:, None], (1 + v) / 2))


def gathered(cfg, n, color):
    center = np.asarray(cfg["center"], float)
    size = np.asarray(cfg["knot"], float)
    loft = cfg.get("loft", 1.0)
    if not cfg["loops"] or not np.all(size > 0) or not loft > 0:
        raise ValueError("Expected a knot with at least one loop and positive dimensions")
    panels = []
    for item in cfg["loops"]:
        # Shear both sides of a folded loop together. The outside direction
        # can be reversed without exchanging the two faces of the cloth.
        start = np.array(item.get("start", center))
        x, y, z = np.array(item["end"]) - start
        length = np.hypot(x, z)
        yaw = np.degrees(np.arctan2(-z, x))
        side = item.get("face", 1)
        if side not in (-1, 1):
            raise ValueError("Expected either side of the ribbon")
        part = loop(length, item["half"], 0, n, color)
        a = part.p[:, 0] / length
        part.p[:, 1] += y * a
        part.p[:, 2] *= loft
        part.p[:, 2] += item.get("lift", 0) * 4 * a * (1 - a)
        if side == -1:
            part = mirror(part)
            yaw += 180
        rise = part.p[:, 1] - y * a
        part.p = turn(part.p, start, yaw)
        if "lean" in item:
            part.p[:, [0, 2]] += rise[:, None] * np.asarray(item["lean"])
        panels.append(part)
    knot = ellipsoid([0, 0, 0], [1, 1, 1], 5 * n, 10 * n, color * 1.04)
    knot.uv = (knot.p[:, :2] + 1) * 0.5
    knot.rgb *= (1 - 0.164 * abs(knot.p[:, 1]) ** 4)[:, None]
    knot.p = center + np.sign(knot.p) * np.abs(knot.p) ** 0.695 * size
    knot.n = None
    return join([*panels, knot])


def bow(cfg, n, color):
    if "loops" in cfg:
        return gathered(cfg, n, color)
    wing = loop(cfg["width"], cfg["height"], cfg.get("slope", 0.0), n, color)
    # Rounded knot pinches both loops. Its cylindrical wrap is visible
    # from the other side of the ribbon, too.
    stations = np.linspace(-1, 1, 4 * n + 1)[:, None]
    a = np.linspace(0, 2 * np.pi, 8 * n, endpoint=False)[None]
    bulge = np.cos(stations * np.pi * 0.72) ** 2
    p = vec(10.75 * stations, (10.8 + bulge) * np.sin(a), (13.7 + 1.3 * bulge) * np.cos(a))
    knot = grid(
        p,
        wrap=True,
        reverse=True,
        color=(1.04 - 0.23 * stations**6)[..., None] * color,
        uv=vec(stations * 0.5 + 0.5, np.sin(a)),
    )
    result = join([wing, mirror(wing), knot])
    yaw = cfg.get("yaw", 0)
    # The knot tilts together with both wings.
    slope = np.arctan(cfg.get("tilt", 0.0))
    c, b = np.cos(slope), np.sin(slope)
    result.p[:, :2] = result.p[:, :2] @ np.array([[c, b], [-b, c]])
    result.n = None
    result.p = turn(result.p, cfg["center"], yaw)
    return result


class Blouse:
    """A material coordinate runs from neckline to hem along each meridian.

    Patterns refer to this surface before triangles are allocated. Angles
    are zero at the centre front and pi at the centre back.
    """

    def __init__(self, spec):
        self.spec = spec
        rows = np.asarray(spec["body"], float)
        self.end = len(rows) - 1
        self.block = PchipInterpolator(np.arange(len(rows)), rows.T, axis=1)
        self.sleeve = table(spec["sleeve"])

    def point(self, row, theta, *, grain=False):
        w, front, back, yf, ys, yb = self.block(row)
        c, s = np.cos(theta), np.sin(theta)
        # The neckline plunges in front. The outer courses spread
        # horizontally as the pattern approaches the cut at the bottom.
        power = 2 + 1.75 * smooth(3.1, 0, row)
        notch = 0.69 * smooth(3.0, 0, row) * smooth(0.9, 0.2, abs(s)) * abs(s)
        y = ys + np.where(c >= 0, (yf - ys) * (1 - notch), yb - ys) * abs(c) ** power
        t = smooth(2.5, 6.8, row)
        seam = abs(s)
        folds = (
            (
                0.026 * np.sin(28 * c + row * 0.25) * gaussian(seam - 0.92, 0.071)
                + 0.034 * gaussian(0.23 - seam + 0.036 * (row - 7), 0.045)
                - 0.024 * gaussian(0.33 - seam + 0.033 * (row - 7), 0.04)
            )
            * t
            * smooth(10, 8, row)
            if grain
            else 0
        )
        x = w * s
        z = (front + back) / 2 + (front - back) * c * (1 + folds) / 2
        return vec(x, y, z)

    def surface(self, row, theta, offset):
        h = 0.001
        across = self.point(row, theta + h) - self.point(row, theta - h)
        along = self.point(row + h, theta) - self.point(row - h, theta)
        n = unit(np.cross(across, along))
        return self.point(row, theta) + n * np.asarray(offset)[..., None]

    def front(self, x, y):
        lo = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
        hi = np.full_like(lo, self.end)
        for _ in range(17):
            row = (lo + hi) / 2
            u = np.arcsin(np.clip(x / self.block(row)[0], -1, 1))
            near = self.point(row, u)[..., 1] < y
            lo, hi = np.where(near, row, lo), np.where(near, hi, row)
        return self.point(hi, np.arcsin(np.clip(x / self.block(hi)[0], -1, 1)))[..., 2]

    def shell(self, n):
        row = np.linspace(0, self.end, self.end * n + 1)[:, None]
        u = np.linspace(-np.pi, np.pi, 28 * n, endpoint=False)[None]
        p = self.point(row, u, grain=True)
        seam = 0.1 * gaussian(row - 3.2, 1.4)
        tint = 0.996 - seam - 0.039 * abs(np.sin(u)) - 0.02 * np.cos(18 * u) * gaussian(row - 6, 1)
        return grid(
            p, wrap=True, color=tint[..., None] * 255, uv=vec(p[..., 0] / 128, p[..., 1] / 128)
        )

    def sleeves(self, n):
        # Each sleeve starts at one buried point. Spaced pleats open out
        # from the shoulder seam and return at the bottom of the puff.
        y = np.interp(
            np.arange((len(self.sleeve.x) - 1) * n + 1) / n,
            np.arange(len(self.sleeve.x)),
            self.sleeve.x,
        )
        x, z, w, d = self.sleeve(y)
        count = np.full(len(y), 18 * n)
        count[: n + 1] = 10 * n
        count[0] = 0
        row = np.repeat(np.arange(len(y)), np.maximum(count, 1))
        u = np.concatenate([np.arange(max(k, 1)) * np.pi * 2 / max(k, 1) for k in count])
        t = (y[row] - y[0]) / (y[-1] - y[0])
        # A phase shift between the gathers avoids straight ridges.
        wave = 7 * u + 2 * t + 0.55 * np.cos(3 * u)
        pleat = 0.088 * np.sin(wave) * gaussian(t - 0.13, 0.19)
        pleat += 0.045 * np.sin(5 * u - 3 * t) * gaussian(t - 1, 0.31)
        p = vec(
            x[row] + w[row] * np.sin(u) * (1 + pleat),
            y[row],
            z[row] + d[row] * np.cos(u) * (1 + pleat),
        )
        tint = 0.982 + pleat * 0.89 - 0.13 * smooth(-0.38, -0.98, np.sin(u))
        rgb = np.broadcast_to(255 * tint[:, None], p.shape).copy()
        q, tri = course(count, cut=False)
        return Mesh(
            p,
            np.vstack([split(p, q, ()), tri]),
            rgb,
            uv=vec(p[:, 0] / 128, p[:, 1] / 128),
            pairs=len(q),
        )

    def collar(self, n):
        # One continuous pattern at the back, two separate tips in front.
        a = np.linspace(0, 2 * np.pi, 44 * n + 1)[None]
        front = np.minimum(a, 2 * np.pi - a)
        tail = table(self.spec["collar"])(np.degrees(front))[0]
        s = np.linspace(0, 1, 5 * n + 1)[:, None]
        off = -1.1 + 7.8 * smooth(0, 0.3, s) + 2.75 * np.sin(np.pi * s)
        angle = a + np.sign(np.pi - a) * (0.014 + 0.075 * s) * smooth(0.67, 0, front)
        p = self.surface(s * tail, angle, off)
        shade = 1 - 0.12 * gaussian(s, 0.09) - 0.21 * gaussian(s - 1, 0.048)
        return grid(p, color=255 * shade[..., None], uv=vec(p[..., 0] / 128, p[..., 1] / 128))

    def strap(self, n):
        # Solve where the two banks meet at the top of the shoulder.
        center = table(self.spec["straps"])
        u = np.linspace(-1, 1, 4 * n + 1)[None]
        t = np.linspace(-1, 1, 24 * n + 1)[:, None]
        dx = u * self.spec["width"] / 2
        row = np.linspace(0, self.end, 513)
        gap = self.block(row)[0] - center(row)[0]
        peak = np.argmax(gap)
        if np.any(np.diff(gap[:peak]) <= 0) or gap[peak] < dx.max():
            raise ValueError("Strap cannot cross shoulder")
        top = np.interp(dx, gap[: peak + 1], row[: peak + 1])
        end = np.where(t > 0, self.end - 0.97, self.end)
        station = top + (end - top) * abs(t) ** 1.57
        x = center(station)[0] + dx
        ratio = x / self.block(station)[0]
        a = np.arccos(np.clip(ratio, 0, 1))
        angle = np.pi / 2 - np.sign(t) * a
        lift = 4.15 - 1.4 * abs(u) ** 4 - 4.3 * smooth(0.955, 1, t)
        p = self.surface(station, angle, lift)
        # Keep the cut across back panels continuous.
        p[..., 1] = np.minimum(p[..., 1], self.spec["body"][-1][-1])
        tint = 0.995 - 0.195 * abs(u) ** 5 - 0.082 * gaussian(t, 0.28)
        return grid(p, color=tint[..., None] * 255, uv=vec(u * 0.125, t * 2.7))

    def bib(self, n):
        cfg = self.spec["bib"]
        v = np.r_[-1.0, np.linspace(0, 1, 3 * n + 1)][:, None]
        u = np.linspace(-1, 1, 18 * n + 1)[None]
        x = (cfg["width"] + 6 * v) * np.sin(1.12 * u) / np.sin(1.12)
        start = v < 0
        v = np.maximum(0, v)
        y = (cfg["y"] + cfg["curve"] * u * u) * (1 - v) + self.spec["body"][-1][-1] * v
        z = self.front(x, y) + 7.3 - 1.7 * abs(u) ** 8 - start * 9.5
        y += start * 2.5
        tint = 1.01 - 0.11 * u * u - 0.22 * gaussian(v, 0.07)
        return grid(vec(x, y, z), color=tint[..., None] * 255, uv=vec(x / 128, y / 128))


def brooch(model, torso, cfg, n, fabric):
    center = np.array([*cfg["center"], 0.0], float)
    center[2] = torso.front(*center[:2]) + 17
    model.marks["bow"] = center
    cloth = bow({**cfg, "center": center}, n, fabric)
    x, y, z = cloth.p.T
    z[:] = (
        torso.front(x, y)
        + 15
        + np.minimum(1, (x / cfg["width"]) ** 2) * 20
        + (z - center[2]) * 0.87
    )
    cloth.n = None

    s = np.linspace(0, 1, 10 * n + 1)[:, None]
    v = np.linspace(-1, 1, 4 * n + 1)[None]
    y = center[1] + s * (cfg["drop"] - 6 * v)
    x = center[0] + 4 + 40 * s + 3 * np.sin(s * np.pi) + v * (8 + 13 * s)
    z = torso.front(x, y) + 11 + 1.3 * s + 3 * (1 - v * v) + 4 * s * np.cos(v * 4 + 1.8 * s)
    tint = 1.01 - 0.19 * v * v - 0.29 * gaussian(s - 0.27, 0.18)
    veil = grid(
        vec(x, y, z), color=tint[..., None] * fabric, reverse=False, uv=vec(x / 128, y / 128)
    )
    model.add("Bow", [cloth, *pair(veil)], joint="Chest", rough=0.53)

    # A shank through the collar, a rolled rim and a polished boss.
    button = [
        ellipsoid(center + [0, 0, -3.9], [5.8, 5.8, 16.6], 4 * n, 6 * n, [128, 59, 33]),
        ellipsoid(center + [0, 0, 10], [12.5, 12.5, 5], 5 * n, 12 * n, [181, 109, 53]),
        ellipsoid(center + [0, 0, 12], [10, 10, 7], 5 * n, 12 * n, [255, 207, 106]),
    ]
    model.add("Button", button, metal=0.48, rough=0.255, joint="Chest")


def linen():
    """Tileable one-over-one weave at the same scale on bib and straps."""
    y, x = np.mgrid[:256, :256] / 256.0
    # Leave space for low-frequency irregularities at normal viewing distance.
    from scipy.ndimage import gaussian_filter

    random = np.random.default_rng(23)
    u = 42 * x + 0.06 * np.sin(y * np.pi * 6)
    v = 42 * y + 0.04 * np.sin(x * np.pi * 10)
    warp = np.cos(2 * np.pi * u)
    weft = np.cos(2 * np.pi * v)
    mask = 0.5 + 0.5 * np.cos(np.pi * u) * np.cos(np.pi * v)
    body = 240 + 9 * (mask * warp + (1 - mask) * weft)
    noise = gaussian_filter(random.standard_normal(body.shape), 1.7, mode="wrap")
    body += noise * (6 / noise.std()) + 2.6 * random.standard_normal(body.shape)
    return np.broadcast_to(body[..., None], (*body.shape, 3))


def costume(model, spec):
    n = 2 if model.high else 1
    torso = Blouse(spec)
    model.add("Blouse", torso.shell(n), "cloth", joint="Chest")
    model.add("Sleeves", pair(torso.sleeves(n)), "cloth", joint="Chest")
    model.add("Collar", torso.collar(n), "cloth", joint="Chest")
    model.images["Linen"] = linen()
    model.add(
        "Apron",
        [torso.bib(n), *pair(torso.strap(n))],
        (np.array(model.palette["apron"]) * (255 / 240)).tolist(),
        joint="Chest",
        map="Linen",
        rough=0.9,
    )
    fabric = np.asarray(model.palette["red"])
    brooch(model, torso, spec["bow"], n, fabric)
    if "ties" in spec:
        model.add("Ribbons", pair(bow(spec["ties"], n, fabric)), rough=0.53)
        pivot = np.asarray(model.recipe["swings"]["TieL"])
        cinch = ellipsoid(pivot, [23, 13, 24], 5 * n, 10 * n, 0.78 * fabric)
        model.add("Band", pair(cinch))
