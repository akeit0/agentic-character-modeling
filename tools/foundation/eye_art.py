"""Fit drawn strokes to a registered rig without changing the lid contact seam."""

from dataclasses import replace
from functools import cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


def rest_and_keys(mesh, poses, parents):
    """Reconstruct corrective deltas from complete poses, including half closure."""
    mesh.p = poses[""]

    @cache
    def residual(key):
        return (
            poses[key]
            - mesh.p
            - sum(
                w * residual(k) for k, w in parents.get(key, {}).items() if k in poses
            )
        )

    mesh.morph = {key: residual(key) for key in poses if key}
    mesh.n = None


def resize(mesh, f, rgb):
    mesh.f = f
    mesh.rgb = rgb
    mesh.pairs = 0
    mesh.quads = None
    mesh.attrs = {
        k: np.repeat(v[:1], len(rgb), axis=0)
        for k, v in mesh.attrs.items()
        if k in ("weights", "joints")
    }


def arch(mesh, skin, points, color, parents):
    from core.face.ocular import displaced
    from core.face.silhouette import Surface

    # Sample the width perpendicular to the measured axis, including the tail.
    x, y, width = points.T
    curve = PchipInterpolator(x, y)
    a = np.linspace(x[0], x[-1], 73)
    slope = curve.derivative()(a)
    r = 0.5 * PchipInterpolator(x, width)(a) / np.hypot(1, slope)
    line = np.repeat(np.c_[a, curve(a)], 2, axis=0)
    across = np.c_[-slope, np.ones_like(a)] * r[:, None]
    line[::2] -= across
    line[1::2] += across
    t = np.repeat((a - a[0]) / np.ptp(a), 2)
    faces = []
    for sign in [1, -1]:
        j = np.arange(len(a) - 1) * 2 + len(faces) * len(line)
        f = np.vstack([np.c_[j, j + 1, j + 2], np.c_[j + 2, j + 1, j + 3]])
        faces.append(f if sign > 0 else f[:, ::-1])
    poses = {}
    for key in ["", *mesh.morph]:
        w = {key: 1, **parents.get(key, {})}
        surface = Surface([replace(skin, p=displaced(skin, w)[0])])
        delta = displaced(mesh, w)[0] - mesh.p
        sides = []
        for sign in [1, -1]:
            ids = np.flatnonzero(mesh.p[:, 0] * sign > 0)
            u = abs(mesh.p[ids, 0])
            u = (u - u.min()) / np.ptp(u)
            # Keep the expression, discard the template's silhouette.
            weights = np.exp(-(((u[None, :] - t[:, None]) / 0.08) ** 2))
            xy = line * [sign, 1] + weights @ delta[ids, :2] / weights.sum(
                1, keepdims=True
            )
            z = surface.hit(*xy.T)
            if not np.isfinite(z).all():
                raise ValueError("Brow leaves forehead")
            sides.append(np.c_[xy, z + 0.64])
        poses[key] = np.vstack(sides)
    rest_and_keys(mesh, poses, parents)
    resize(mesh, np.vstack(faces), np.tile(color, (len(mesh.p), 1)))


def margin(mesh, front, eye, spec, rig, skin, side_view):
    """Move the free rail, feather across its width and leave both wet edges fixed."""
    from core.face.ocular import displaced
    from core.face.silhouette import Surface

    ink = {k: np.array(value) for k, value in spec["ink"].items()}
    glint, spread = spec["glint"]
    origin = np.array(front["origin"])
    scale = front["scale"]
    rail = np.array(rig["outerRail"])
    n = rig["sideVertices"]
    count = rig["wingVertices"]
    if len(mesh.p) != 2 * (n + count):
        raise ValueError("Wrong liner topology")
    x, y = np.array(eye["pigment"]).T
    columns = np.asarray(spec["railX"])
    edge = np.c_[columns, PchipInterpolator(x, y)(columns)]
    for station, value in spec["railY"].items():
        edge[int(station), 1] = value
    for j, sign in enumerate([1, -1]):
        start = j * n
        ids = rail + start
        target = (edge - origin) / scale * [sign, 1]
        shifts = np.zeros_like(mesh.p)
        # A lash rooted below the temple can look detached even though its
        # root still touches the liner. Check raised lids as well as rest.
        side = "LR"[j]
        strokes = spec["sweeps"][("imageRight", "imageLeft")[j]]
        support = np.zeros(len(ids))
        clearance = np.zeros(len(ids))
        for stroke in strokes:
            if not stroke.get("inset"):
                root = abs(stroke["path"][0][0] - origin[0])
                distance = abs(columns - origin[0] - root)
                weight = np.exp(-((np.maximum(0, distance - 4) / 7) ** 2))
                support = np.maximum(support, weight)
                # The raised lid sweeps the whole root section over the skin.
                clearance = np.maximum(
                    clearance, weight * stroke["width"] / (2 * scale)
                )
        lift = np.zeros(len(ids))
        for key in ("", "Wide" + side, "LookUp" + side):
            surface = Surface([replace(skin, p=displaced(skin, {key: 1})[0])])
            row = displaced(mesh, {key: 1})[0][ids].copy()
            change = target - mesh.p[ids, :2]
            row[:, :2] += change
            row[:, 2] -= 0.44 * sign * change[:, 0]
            clear = row[:, 2] - surface.hit(*row[:, :2].T)
            lift = np.fmax(lift, clearance - clear)
        lift = np.maximum(lift, gaussian_filter1d(lift, 1.0)) * support
        for i, k in enumerate(ids):
            first = rail[i - 1] + 1 if i else rail[i]
            row = np.arange(start + first, k + 1)
            s = np.arange(1, len(row) + 1) / len(row)
            shifts[row, :2] = s[:, None] * (target[i] - mesh.p[k, :2])
            # Follow the depth slope of the temple but retain some raised ink.
            shifts[row, 2] = -0.44 * sign * shifts[row, 0] + lift[i] * s
            if i > 1:
                glow = np.exp(-(((s - 0.51) / 0.24) ** 2))
                tone = ink["upper"] + (ink["outer"] - ink["upper"]) * max(
                    0, (i - 19) / 6
                )
                bright = np.exp(-(((columns[i] - glint) / spread) ** 2))
                tone = (
                    tone
                    + glow[:, None] * ink["shine"]
                    + bright * glow[:, None] * ink["spark"]
                )
                hue = np.clip((i - 2) / 5, 0, 1)
                mesh.rgb[row] = hue * tone + (1 - hue) * ink["inner"]
                shifts[row, 2] += max(0, 1 - abs(i - 4) / 3) * s * 3
        wing = np.arange(2 * n + j * count, 2 * n + (j + 1) * count)
        xy = (np.array(spec["wing"]) - origin) / scale * [sign, 1]
        if sign < 0:
            xy[-1] = (spec["leftTip"] - origin) / scale
        shifts[wing, :2] = xy - mesh.p[wing, :2]
        # The front drawing fixes height. Use the profile for depth only,
        # preserving the outer lid's curvature where the wing joins it.
        depth = (side_view["origin"][0] - eye["wingSide"][0]) / side_view["scale"]
        shifts[wing, 2] = np.linspace(-1, depth - mesh.p[wing[-1], 2], count)
        mesh.rgb[wing] = np.linspace(*ink["wing"], count)
        mesh.rgb[wing[2::2]] += ink["rim"]
        mesh.rgb[wing[1]] += ink["shine"]
        for k in range(rail[-1] + 1, rig["lowerEnd"] + 1):
            idx = start + k
            fade = np.clip((k - rail[-1] - 1) / 9, 0, 1)
            # Taper the underside continuously from the wing into the lower lid.
            across = ((k - rail[-1] - 1) % 3 + 1) / 3
            shifts[idx, 0] = sign * (1 - fade) * 1.5
            shifts[idx, 1] = -across * (1 - fade) * 4.5
            shifts[idx, 2] = across * (1 - fade) * 2.5
            mesh.rgb[idx] = (1 - fade) * ink["lower"] + fade * np.asarray(
                spec["lowerColor"]
            )
        mesh.p += shifts
        # The original closure rail already tracks the two lid banks.
        mesh.morph["Blink" + "LR"[j]] -= shifts
    mesh.n = None


def fans(lash, liner, front, spec, rig, parents):
    from core.face.aperture import closure
    from core.face.lashfan import blade
    from core.face.ocular import displaced
    from core.face.stations import panels

    scale = front["scale"]
    origin = np.asarray(front["origin"])
    rail = np.asarray(rig["outerRail"])
    poses = {}
    faces = []
    colors = []
    for key in ["", *liner.morph]:
        points = []
        offset = 0
        moved = displaced(liner, {key: 1, **parents.get(key, {})})[0]
        for j, sign in enumerate([1, -1]):
            ids = rail + rig["sideVertices"] * j
            edge = liner.p[ids]
            for stroke in spec["sweeps"][("imageRight", "imageLeft")[j]]:
                path = (np.asarray(stroke["path"]) - origin) / scale * [sign, 1]
                root = path[0, 0]
                i = np.searchsorted(sign * edge[:, 0], root)
                if not 0 < i < len(ids):
                    raise ValueError("Lash root outside the upper margin")
                pair = ids[i - 1 : i + 1] - stroke.get("inset", 0)
                a, b = sign * liner.p[pair, 0]
                t = (root - a) / (b - a)
                anchor = (1 - t) * moved[pair[0]] + t * moved[pair[1]]
                # Coordinates after the anchor are absolute marks on the
                # drawing. Do not offset the tip by the entire root depth.
                path[0, 1] = (1 - t) * liner.p[pair[0], 1] + t * liner.p[pair[1], 1]
                path = np.c_[path, np.linspace(0, stroke.get("depth", 3.5), len(path))]
                shape = {"path": path, "breadth": stroke["width"] / scale}
                blink = closure(j, key, parents)
                if stroke.get("inner") and blink:
                    # The inner taper spans two moving landmarks. Rotating it
                    # from its root alone leaves a spur across the closed lid.
                    tip = moved[ids[0]] - anchor
                    tip[0] = path[-1, 0] - root
                    tip[1] -= 2
                    tip[2] += 2
                    delta = path - path[0]
                    chord = np.linspace(0, 1, 4)[:, None]
                    bend = delta - chord * delta[-1]
                    shape["path"] = path[0] + chord * tip + (1 - blink) * bend
                    blink = 0
                p, u, counts = blade(edge, sign, root, shape, blink, 15, 8)
                p += anchor - p[0]
                points.append(p)
                if not key:
                    f, _ = panels(p, counts, reverse=sign > 0, cut=False)
                    faces.append(f + offset)
                    base = (1 - t) * liner.rgb[pair[0]] + t * liner.rgb[pair[1]]
                    colors.append(base + u[:, None] * (spec["ink"]["tip"] - base))
                offset += len(p)
        poses[key] = np.vstack(points)
    rest_and_keys(lash, poses, parents)
    resize(lash, np.vstack(faces), np.vstack(colors))


def fit(meshes, obs, spec, rig, parents):
    front = obs["front"]
    eye = obs["features"]["eye"]
    points = np.asarray(eye["brow"], float)
    points[:, :2] -= front["origin"]
    arch(
        meshes["Brows"],
        meshes["Skin"],
        points / front["scale"],
        spec["browColor"],
        parents,
    )
    margin(meshes["Kohl"], front, eye, spec, rig, meshes["Skin"], obs["side"])
    fans(meshes["Lashes"], meshes["Kohl"], front, spec, rig, parents)
    return {
        "brow": eye["brow"],
        "wingTips": [spec["wing"][-1], spec["leftTip"]],
        "lashTips": {
            side: [s["path"][-1] for s in strokes]
            for side, strokes in spec["sweeps"].items()
        },
    }
