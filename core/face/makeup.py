"""Pale skin, a traced mobile lip line, and individually posed brows."""

import numpy as np

from ..mesh import Mesh, blend, gaussian, smooth
from .browline import layout
from .brows import features, fit
from .lidpaint import along_lids, track


def crease(skin, coordinates, points, settings):
    """Bind the drawn crease to the real upper lid in arc and normal distance."""
    from ..mesh import barycentric

    tri = skin.p[skin.f]
    path = []
    for point in points:
        w, valid = barycentric(point, tri)
        ids = np.flatnonzero(valid & (w.min(1) >= -1e-8))
        if not len(ids):
            raise ValueError("Crease falls outside the head")
        i = ids[np.argmax((tri[ids, :, 2] * w[ids]).sum(1))]
        station, distance = w[i] @ coordinates[skin.f[i], :2]
        path.append([station, distance])
    t, d = np.transpose(path)
    if not np.all(np.diff(t) > 0) or min(d) < 0 or max(d) > 30:
        raise ValueError("Place the crease on the upper lid, from inner to outer")
    near = min(0.1, t[0])
    far = min(0.09, 1 - t[-1])
    knots = np.r_[t[0] - near, t, t[-1] + far]
    height = np.r_[d[0], d, d[-1]]
    w = np.r_[0, 0.61, np.ones(len(d) - 2), 0.57, 0]
    return [
        {
            "ink": settings[color],
            "path": np.column_stack(
                [knots, height, settings["width"] * size * (0.69 + 0.31 * w), power * w]
            ).tolist(),
        }
        for color, size, power in [("halo", 3.7, 0.53), ("ink", 1.0, 0.95)]
    ]


def tincture(cfg, margin, features, front, skin):
    spec = cfg["skin"]
    cheek = features.get("blush")
    nose = features.get("noseInk")
    shift = front["origin"]
    scale = front["scale"]
    half = np.ptp(margin[:, 0]) * 0.5

    if nose:
        from .silhouette import Surface

        # On a steep bridge, the frontal ellipse can extend over twice as
        # far in depth. Bound the mark in space around its visible centre.
        x0, y0, *_ = nose["light"]
        px, py = (np.array([x0, y0]) - shift) / scale
        z0 = float(Surface([skin]).hit(px, py))
        if not np.isfinite(z0):
            raise ValueError("The bridge mark misses the front of the nose")

    def layer(y, x, z, hi, top, lo, bottom, *corners):
        a = abs(x)
        temp = np.broadcast_to(spec["base"], (*x.shape, 3)).astype(float).copy()

        def dye(color, w):
            nonlocal temp
            temp = blend(temp, color, np.clip(w, 0, 1))

        # Store the pigments on the final surface once. The same UV unfolds
        # with the lip banks, cheeks and lids in every expression.
        u, v = a * scale + shift[0], y * scale + shift[1]
        if cheek:
            cx, cy = cheek["center"]
            sx, sy = cheek["sigma"]
            dye(spec["blush"], 0.29 * gaussian(u - cx, sx) * gaussian(v - cy, sy))
            for x0, y0, x1, y1 in cheek["marks"]:
                t = np.clip((v - y0) / (y1 - y0), 0, 1)
                tilt = x0 + (x1 - x0) * t
                radius = 0.49 + 0.21 * np.sin(np.pi * t)
                dye(
                    spec["hatch"],
                    0.81
                    * gaussian(u - tilt, radius)
                    * smooth(y0 - 0.95, y0 + 1.1, v)
                    * smooth(y1 + 0.72, y1 - 1.12, v),
                )
        if nose:
            for tag, ink, strength in [
                ("light", [255, 244, 227], 0.75),
                ("dot", spec["ink"], 0.89),
            ]:
                cx, cy, sx, sy = nose[tag]
                r = np.hypot((x * scale + shift[0] - cx) / sx, (v - cy) / sy)
                if tag == "light":
                    r = np.hypot(r, (z - z0) * scale / np.hypot(sx, sy))
                dye(ink, strength * smooth(1.16, 0.82, r))
        along_lids(temp, hi, top, lo, bottom, cfg["eye"], *corners)
        t = a / half
        v = (y - np.interp(x, *margin[:, :2].T)) / half
        gate = smooth(1.12, 0.87, t)
        dye(spec["soft"], gaussian(v, 0.116) * gate * 0.17)
        dye([255, 247, 229], gaussian(t, 0.21) * gaussian(v - 0.144, 0.044) * 0.85)
        edge = smooth(0.17, 0.94, t)
        thickness = 0.014 + 0.042 * edge
        ink = blend(np.array(spec["soft"]), spec["ink"], edge)
        dye(ink, smooth(thickness + 0.026, thickness - 0.019, abs(v)) * smooth(1.026, 0.93, t))
        dye(spec["ink"], gaussian(t - 0.94, 0.059) * gaussian(v, 0.054) * 0.74)
        return temp

    return layer


def eyebrows(chart, cfg, rows, cols):
    points = chart.cfg["eye"]["brow"]
    from .shapes import join_panels
    from .stations import panels

    counts, v, t, a, axis, thickness = layout(points, rows, cols)

    def pose(key):
        parts = []
        for j, sign in enumerate((1, -1)):
            rows = cfg["brows"][key]
            start, mid, tail, pinch = rows[j] if isinstance(rows[0], list) else rows
            y = axis + (1 - t) ** 2 * start + 2 * t * (1 - t) * mid + t**2 * tail
            b = thickness * (v + 0.005 * np.sin(v * 16 + a * 2.01))
            y = y + b
            taper = smooth(0, 1.8, thickness)
            x = sign * (a + pinch * (1 - t) ** 2 + v * 0.67 * taper)
            z = 0.68 - 0.56 * v * v * taper
            p = np.stack([x, y, z], axis=-1)
            w = (
                smooth(0.12, 0.5, abs(v)) * 0.36
                + 0.061 * np.sin(3.23 * b - a * 0.41)
                + smooth(0.19, 0, t) * 0.29
            )
            color = blend(np.array(cfg["eye"]["brow"]), [174, 117, 112], w)
            f, q = panels(p, counts, reverse=sign > 0)
            parts.append(Mesh(p, f, color, quads=q))
        return join_panels(*parts)

    out = pose("rest")
    for name in chart.cfg["moods"]:
        out.morph[name + "Upper"] = pose(name).p - out.p
    return out


def cosmetics(model, chart, frame, obs, cfg, layout):
    """Place brows and pigment on the finished head in measured coordinates."""
    from . import skindisk

    m, materials = model.meshes, model.materials
    skin = m["Skin"]
    front = obs["front"]
    coords = track(skin, chart.rims, corners=True)
    crease_path = obs["features"]["eye"].get("crease")
    if crease_path and "crease" in cfg["eye"]:
        points = (np.array(crease_path) - front["origin"]) / front["scale"]
        cfg["eye"]["upper"] += crease(skin, coords, points, cfg["eye"]["crease"])
    model.images["Paint"] = skindisk.bake(
        skin,
        np.column_stack([skin.p[:, [1, 0, 2]], coords]),
        tincture(cfg, skin.p[chart.lips[0]], obs["features"], front, skin),
        size=layout["texels"],
        base=cfg["skin"]["base"],
    )
    materials["Skin"] = {"map": "Paint", "specular": 0.04, "rough": 0.84, "twoSided": False}
    skin.rgb = None
    skin.n = None
    arch = eyebrows(chart, cfg, *layout["brow"])
    arch.p[:, :2] = frame.origin[:2] + frame.scale * arch.p[:, :2]
    for d in arch.morph.values():
        d[:, :2] *= frame.scale
    fit(skin, arch, features(chart), interval=[0.12, 1.38])
    m["Brows"] = arch
    model.attachments["Brows"] = "Head"
    materials["Brows"] = {"unlit": True}
