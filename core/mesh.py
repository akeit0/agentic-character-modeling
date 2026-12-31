"""Small working mesh in the reference camera's pixel coordinates.

Keep the screen convention (+x actor left, +y down, +z forward) until
serialization. Position deltas, normals and points have different units.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

BASIS = np.array([1.0, -1.0, 1.0])


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gaussian(x, sigma):
    return np.exp(-0.5 * (x / sigma) ** 2)


def blend(a, b, w):
    return a + (np.asarray(b) - a) * np.asarray(w)[..., None]


def linear(x):
    t = np.maximum(0, np.asarray(x) / 255)
    return np.where(t < 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)


def srgb(x):
    t = np.maximum(0, x)
    return 255 * np.where(t < 0.0031308, t * 12.92, 1.055 * t ** (1 / 2.4) - 0.055)


def normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    v = np.cross(c - a, b - a)
    n = np.stack(
        [np.bincount(f.ravel(), weights=np.repeat(axis, 3), minlength=len(p)) for axis in v.T],
        1,
    )
    return unit(n)


@dataclass
class Mesh:
    p: np.ndarray
    f: np.ndarray
    rgb: np.ndarray
    morph: dict = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)
    n: np.ndarray | None = None
    uv: np.ndarray | None = None
    material: str | None = None
    pairs: int = 0
    quads: np.ndarray | None = None

    def normal(self):
        if self.n is None:
            self.n = normals(self.p, self.f)
        return self.n

    def deform(self, fn, parents=None):
        """Push complete poses through a nonlinear map, then recover residual keys."""
        old = self.p
        self.p = fn(old)
        base = self.morph
        parents = parents or {}
        mapped, stack = {}, set()

        def key(name):
            if name in mapped:
                return mapped[name]
            if name in stack:
                raise ValueError(f"Cyclic corrective {name}")
            stack.add(name)
            pose = base[name].copy()
            ancestor = np.zeros_like(old)
            for parent, amount in parents.get(name, {}).items():
                if parent in base:
                    pose += amount * base[parent]
                    ancestor += amount * key(parent)
            active = np.max(abs(pose), axis=1) > 1e-7
            delta = -ancestor
            delta[active] += fn(old[active] + pose[active]) - self.p[active]
            mapped[name] = delta
            stack.remove(name)
            return delta

        self.morph = {k: key(k) for k in base}
        self.n = None


def corners(q):
    # Evaluate both triangulations, not just a preferred diagonal at rest.
    edge = np.roll(q, -1, axis=1) - q
    other = -np.roll(edge, 1, axis=1)
    area = np.cross(other, edge)
    norm = np.linalg.norm(area, axis=2)
    length = np.sum(edge * edge, axis=2)
    ratio = np.maximum(
        np.maximum(length, np.roll(length, 1, axis=1)),
        np.sum((edge - other) ** 2, axis=2),
    ) / np.maximum(norm, 1e-12)
    return area, norm, ratio


def triangles(q, choice):
    a = q[:, [0, 1, 2, 0, 2, 3]]
    a[choice] = q[choice][:, [1, 2, 3, 1, 3, 0]]
    return a.reshape(-1, 3)


def split(p, faces, poses):
    area, size, cost = corners(p[faces])
    normal = area.sum(1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-15)

    def test(n, s, q):
        dot = np.sum(n * normal[:, None], axis=2) / np.maximum(s, 1e-13)
        return q + 1e5 * np.maximum(0, 0.08 - dot)

    worst = test(area, size, cost)
    for d in poses:
        moving = np.any(d[faces], axis=(1, 2))
        if not np.any(moving):
            continue
        a, b, c = corners((p + d)[faces[moving]])
        dot = np.sum(a * area[moving], axis=2) / np.maximum(b * size[moving], 1e-13)
        worst[moving] = np.maximum(worst[moving], c + 1e5 * np.maximum(0, 0.08 - dot))
    # A quad split 0-to-2 contains corners 1 and 3.
    cost = worst.reshape(-1, 2, 2).max(axis=1)
    return triangles(faces, cost[:, 0] < cost[:, 1])


def cells(ids, wrap=False):
    """Quads from a table. Left-to-right, top-to-bottom faces the camera."""
    row = np.asarray(ids)
    if wrap:
        row = np.c_[row, row[:, 0]]
    return np.stack([row[:-1, :-1], row[1:, :-1], row[1:, 1:], row[:-1, 1:]], -1).reshape(-1, 4)


def grid(p, *, wrap=False, reverse=False, color=None, uv=None, morph=None, normals=None):
    p = np.asarray(p, dtype=float)
    rows, cols, _ = p.shape
    q = cells(np.arange(rows * cols).reshape(rows, cols), wrap)
    if reverse:
        q = q[:, ::-1]
    pp = p.reshape(-1, 3)
    rgba = None if color is None else np.broadcast_to(color, p.shape).reshape(-1, 3).copy()
    coords = None if uv is None else np.asarray(uv).reshape(-1, 2)
    deltas = {
        k: np.broadcast_to(v, p.shape).reshape(-1, 3).copy() for k, v in (morph or {}).items()
    }
    return Mesh(
        pp,
        split(pp, q, deltas.values()),
        rgba,
        deltas,
        uv=coords,
        n=None if normals is None else normals.reshape(-1, 3),
        pairs=len(q),
    )


def join(parts):
    """Keep all paired faces first for lossless quad recovery, even across islands."""
    if not parts:
        raise ValueError("Need at least one panel")
    if len(parts) == 1:
        return parts[0]
    groups = [[], []]
    n = 0
    for part in parts:
        k = part.pairs * 2
        groups[0].append(n + part.f[:k])
        groups[1].append(n + part.f[k:])
        n += len(part.p)

    def combine(key, default):
        items = [getattr(m, key) for m in parts]
        if all(v is None for v in items):
            return None
        return np.concatenate(
            [v if v is not None else default(m) for m, v in zip(parts, items, strict=True)]
        )

    if any(p.uv is None for p in parts) and any(p.uv is not None for p in parts):
        raise ValueError("Cannot mix texture coordinates with missing coordinates")
    return Mesh(
        np.concatenate([m.p for m in parts]),
        np.concatenate(groups[0] + groups[1]),
        combine("rgb", lambda m: np.full_like(m.p, 255)),
        {
            k: np.concatenate([m.morph.get(k, np.zeros_like(m.p)) for m in parts])
            for k in dict.fromkeys(k for m in parts for k in m.morph)
        },
        n=combine("n", lambda m: m.normal()),
        uv=combine("uv", lambda m: None),
        pairs=sum(m.pairs for m in parts),
    )


def mirror(mesh):
    """Reflect vertices and winding; retain the chosen diagonals and UVs."""
    sign = [-1, 1, 1]
    f = mesh.f[:, [0, 2, 1]].copy()
    paired = f[: mesh.pairs * 2].reshape(-1, 2, 3)
    paired[:] = paired[:, ::-1].copy()
    return Mesh(
        mesh.p * sign,
        f,
        mesh.rgb,
        {k: d * sign for k, d in mesh.morph.items()},
        n=None if mesh.n is None else mesh.n * sign,
        uv=mesh.uv,
        pairs=mesh.pairs,
    )


def ellipsoid(center, radii, rows, cols, color=None, axes=None):
    """A closed volume with single poles. Local Y runs from top to bottom."""
    t = np.arange(cols) * 2 * np.pi / cols
    a = np.arange(1, rows) * np.pi / rows
    ring = np.stack([np.sin(t), 0 * t, np.cos(t)], -1)
    xyz = ring[None] * np.sin(a[:, None, None])
    xyz[:, :, 1] = -np.cos(a[:, None])
    v = np.vstack([[0, -1, 0], xyz.reshape(-1, 3), [0, 1, 0]])
    axes = np.eye(3) if axes is None else np.asarray(axes)
    p = (v * radii) @ axes + center
    ids = np.arange(1, len(v) - 1).reshape(-1, cols)
    q = cells(ids, True)
    caps = []
    for pole, line in ((0, ids[0]), (len(v) - 1, ids[-1, ::-1])):
        caps.append(np.stack([np.full(cols, pole), line, np.roll(line, -1)], 1))
    f = np.vstack([split(p, q, ()), *caps])
    rgb = None if color is None else np.broadcast_to(color, p.shape).copy()
    return Mesh(p, f, rgb, n=unit(v / np.asarray(radii) @ axes), pairs=len(q))


class Model:
    """Parts share a drawing scale; dimensions become metres only at export."""

    def __init__(self, recipe, quality):
        self.recipe = recipe
        self.high = quality == "high"
        self.meshes = {}
        self.images = {}
        self.materials = {}
        self.attachments = {}
        self.origin = np.array([0, recipe["base"], 0])
        self.scale = recipe["metresPerUnit"]
        self.palette = recipe["palette"]
        self.marks = {}

    def add(self, name, part, color=None, *, joint="Head", material=None, **options):
        if name in self.meshes:
            raise ValueError(f"Duplicate part {name}")
        if isinstance(part, list):
            part = join(part)
        if isinstance(color, str):
            color = self.palette[color]
        if color is not None:
            options["color"] = color
        mat = material or name
        if mat in self.materials and options and self.materials[mat] != options:
            raise ValueError(f"Conflicting material {mat}")
        self.materials.setdefault(mat, options)
        part.material = mat
        self.meshes[name] = part
        self.attachments[name] = joint
        return part


def barycentric(points, triangles):
    a, b, c = triangles[:, :, :2].transpose(1, 0, 2)

    def cross(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    area = cross(b - a, c - a)
    valid = abs(area) > 1e-6
    divisor = np.where(valid, area, 1)
    u = cross(points - a, c - a) / divisor
    v = cross(b - a, points - a) / divisor
    return np.stack([1 - u - v, u, v], 1), valid


def table(a):
    from scipy.interpolate import PchipInterpolator

    x, *y = np.array(a).T
    return PchipInterpolator(x, y, axis=1)


def vec(*a):
    return np.stack(np.broadcast_arrays(*a), axis=-1)


def course(counts, cut=True):
    """Match the ends of neighbouring intervals on their common arc.

    Row sizes count edges. Zero is an apex. A UV cut repeats one column.
    """
    counts = np.asarray(counts, dtype=int)
    lengths = np.maximum(1, counts + int(cut))
    start = np.r_[0, np.cumsum(lengths)]
    quads = []
    tris = []
    for k, (n, m) in enumerate(itertools.pairwise(counts)):
        if n == m == 0:
            raise ValueError("Two adjacent poles")
        # Lay out the denser side. The nearest attachment on the other
        # side is monotonic. Two intervals meeting at one point cost just
        # one triangle, without changing the vertex order on either row.
        reverse = n > m
        if reverse:
            n, m = m, n
        a, b = start[k + int(reverse)], start[k + int(not reverse)]
        v, w = lengths[k + int(reverse)], lengths[k + int(not reverse)]
        for j in range(m):
            i = (2 * j * n + m) // (2 * m)
            h = (2 * (j + 1) * n + m) // (2 * m)
            cell = [a + i % v, b + j % w, b + (j + 1) % w]
            if i != h:
                cell.append(a + h % v)
            if reverse:
                cell.reverse()
            (quads if i != h else tris).append(cell)
    return (
        np.array(quads, dtype=int).reshape(-1, 4),
        np.array(tris, dtype=int).reshape(-1, 3),
    )
