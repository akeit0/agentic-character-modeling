"""A continuous control net from the temples to the root of the neck."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from ..fair import thin_plate
from ..mesh import Mesh, blend, gaussian, normals, smooth
from .shapes import grid


def bilateral(angles, points, query):
    # One derivative through the middle of the chin, another through
    # the nape. At each seam width is odd, height and depth are even.
    assert angles[0] == 0 and angles[-1] == 180
    u = np.r_[-np.array(angles)[:0:-1], angles]
    twin = points[:, :0:-1] * [-1, 1, 1]
    p = np.concatenate([twin, points], axis=1)
    return CubicSpline(u, p, axis=1, bc_type="periodic")(query)


class Junction:
    def __init__(self, cfg, block, chart):
        self.cfg = cfg
        self.angles = np.degrees(chart.angle)
        self.width = len(chart.angle)
        self.frame = cfg["join"]
        self.girth = PchipInterpolator(cfg["sectors"], cfg["meridian"])
        ring = self.girth(abs(self.angles))
        self.azimuth = np.where(self.angles >= 0, 180 - ring, ring - 180)
        s = np.asarray(cfg["stations"])
        top = bilateral(cfg["sectors"], np.asarray(cfg["rails"]), self.angles)
        base = block.support(self.azimuth, np.asarray(cfg["neck"])[:, None])
        self.cage = CubicSpline(s, np.concatenate([top, base]), axis=0, bc_type="natural")
        levels = np.array(cfg["levels"])
        first, last = levels[0], levels[-1]
        turn = s[len(levels) - 1]
        # The chin pole is a turning point in y. Keep a regular speed
        # along the meridian when the sign of its vertical velocity flips.
        inverse = PchipInterpolator(-np.sqrt(last - levels), s[: len(levels)])
        self.t = inverse(-np.sqrt(last - np.clip(chart.rows, first, last)))
        self.extra = np.linspace(turn, s[-2], cfg["under"] + 1)[1:]
        self.seam = np.mod(ring * np.sign(self.angles), 360)
        if cfg["neck"][-2] != self.frame or not np.all(np.diff(chart.angle) > 0):
            raise ValueError("Collar must reach the torso along an ordered ring")

    def extend(self, chart, mesh):
        u = abs(self.angles)[None, :]
        v = chart.rows[:, None]
        turn = self.cage(self.t)
        side = smooth(31, 73, u) * smooth(261, 304, v)
        occiput = smooth(91, 134, u) * smooth(247, 263, v)
        weight = np.maximum(np.maximum(side, occiput), smooth(345, 382, v))
        # A separate midline keeps the exact lip and nasal profiles
        # and fades before the submental return.
        weight *= 1 - smooth(28, 3, u) * smooth(self.cfg["levels"][-1], 379, v)
        p = mesh.p[chart.inv]
        selected = blend(p, turn, weight)
        throat = self.cage(self.extra)
        surface = np.concatenate([selected, throat])
        n = len(mesh.p)
        w = self.width
        m = len(throat) * w
        ids = np.r_[chart.inv[-1], np.arange(n, n + m)]
        # Continue the same open annulus through the throat.
        faces = np.vstack([mesh.f, ids[grid(len(throat) + 1, w, True)]])
        vec = np.r_[chart.active, np.arange(selected.size // 3, surface.size // 3)]
        points = surface.reshape(-1, 3)[vec]
        # Extend aperture motion only. Articulate the lower face on
        # the finished continuous mesh, after fitting the neutral chin.
        morph = {}
        tail = np.zeros_like(throat)
        for key, field in mesh.morph.items():
            old = field[chart.inv] * (1 - weight[..., None])
            morph[key] = np.concatenate([old, tail]).reshape(-1, 3)[vec]
        return Mesh(points, faces, None, morph)

    def strip(self, n, m):
        # Connect two different angular samplings without stepping on
        # either set of vertices. Sweep increasing unwrapped azimuth.
        w = self.width
        a = n - w + np.roll(np.arange(w), -(w // 2))
        b = n + (-np.arange(m)) % m
        ua = self.seam[a - (n - w)]
        ub = np.arange(m) * 360 / m
        triangles = []
        i = j = 0
        while i < w or j < m:
            x, y = a[i % w], b[j % m]
            right = i < w and (
                j == m
                or (ua[i] + (ua[i + 1] if i + 1 < w else 360))
                < (ub[j] + (ub[j + 1] if j + 1 < m else 360))
            )
            if right:
                i += 1
                triangles.append([x, y, a[i % w]])
            else:
                j += 1
                triangles.append([x, y, b[j % m]])
        return np.array(triangles)

    def weld(self, skin, body):
        # Solid geometry, including the ring between different resolutions.
        n = len(skin.p)
        m = int(np.sum(body.p[:, 1] == body.p[0, 1]))
        if not self.frame < body.p[0, 1] < self.frame + 6:
            raise ValueError("Unexpected start of the torso")
        points = np.vstack([skin.p, body.p])
        faces = np.vstack([skin.f, self.strip(n, m), n + body.f])
        morph = {
            k: np.vstack(
                [
                    skin.morph.get(k, np.zeros_like(skin.p)),
                    body.morph.get(k, np.zeros_like(body.p)),
                ]
            )
            for k in dict.fromkeys([*skin.morph, *body.morph])
        }
        return Mesh(points, faces, None, morph)


def influences(p, patches):
    """Blend smoothing lengths at the named landmarks of a control net."""
    x, y, z = p.T
    axes = {"side": abs(x), "height": y, "depth": z}
    out = np.zeros(len(p))
    for patch in patches:
        width = patch["width"]
        for key, a, b in patch["bounds"]:
            width = width * smooth(a, b, axes[key])
        out = np.maximum(out, width)
    return out


def relief(mesh, cfg):
    # A soft ridge travels from the mastoid behind each ear towards
    # the inner clavicle. Use distances in 3D to keep it off the jaw.
    x, y, z = mesh.p.T
    k = abs(x)
    path = np.array(cfg["scm"])
    xx, zz, a = CubicSpline(path[:, 0], path[:, 1:], axis=0, bc_type="clamped")(
        np.clip(y, *path[[0, -1], 0])
    ).T
    radial = np.hypot(k - xx, z - zz)
    sub = a * gaussian(radial, 8.92)
    belly = a * gaussian(radial, 5.74)
    neck = smooth(path[0, 0], path[2, 0], y) * smooth(path[-2, 0], path[-4, 0], y)
    back = smooth(-4, -38, z)
    trapezoid = back * (gaussian(k - 26, 13) - 0.55 * gaussian(x, 10)) * neck * cfg["trapezius"]
    front = smooth(14, 44, z)

    def eminence(location):
        level, width, span, amount = location
        return front * gaussian(x, width) * gaussian(y - level, span) * amount

    offset = (
        0.64 * sub + 0.36 * belly + trapezoid + eminence(cfg["larynx"]) + eminence(cfg["notch"])
    )
    mesh.p += normals(mesh.p, mesh.f) * offset[:, None]


def continuous(chart, block, cfg):
    junction = Junction(cfg, block, chart)
    upper = junction.extend(chart, chart.sculpt())
    body = block.body()
    mesh = junction.weld(upper, body)
    mesh.p = thin_plate(mesh.p, mesh.f, influences(mesh.p, cfg["fair"]))
    relief(mesh, cfg)
    from .retopology import Atlas

    columns = int(np.sum(body.p[:, 1] == body.p[0, 1]))
    return Atlas(chart, mesh, len(junction.extra), columns, junction.seam)
