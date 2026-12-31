"""Measure both irises in their fitted optical coordinates, sharing a palette."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import label

from ..mesh import gaussian, smooth
from ..reference import project
from .silhouette import Surface


def sample(mesh, image, front, blockers):
    """Map visible pixels to the curved insert. Exclude hair, liner and white."""
    xy = project(mesh.p, front)
    lo, hi = np.floor(xy.min(0)).astype(int), np.ceil(xy.max(0)).astype(int)
    if np.any(lo < 0) or np.any(hi > image.shape[1::-1]):
        raise ValueError("Keep the irises inside the camera")
    y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
    q = np.stack([x + 0.5, y + 0.5], -1)
    u, v = np.moveaxis(LinearNDInterpolator(xy, mesh.uv * 2 - 1)(q), -1, 0)
    xx, yy = np.moveaxis((q - front["origin"]) / front["scale"], -1, 0)
    visible = Surface([mesh]).hit(xx, yy) > np.nan_to_num(blockers.hit(xx, yy), nan=-np.inf)
    keep = visible & (u * u + v * v < 0.953**2)
    return u, v, image[y, x], keep


def glint(u, v, rgb, keep):
    # Fit a subpixel ellipse from the moments of the main reflection.
    patches, n = label(keep & (abs(u) < 0.50) & (v < -0.24) & (np.min(rgb, 2) > 178))
    if not n:
        return None
    ids = np.argmax(np.bincount(patches.ravel())[1:]) + 1
    x, y = u[patches == ids], v[patches == ids]
    if len(x) < 5:
        return None
    return np.array([np.mean(x), np.mean(y), 2 * np.std(x), 2 * np.std(y)])


def layers(x, y, cfg):
    """One weight per tone. All curves live on the moving eye, not on a camera."""
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    h = y - 0.37 * x * x + 0.009 * np.sin(16 * a) * smooth(0.2, 0.45, r)
    # Soft bands, a continuous reflected arch and restrained facets below it.
    masks = [
        np.ones_like(x),
        smooth(-0.86, -0.21, h),
        smooth(-0.38, 0.13, h),
        0.58 * smooth(-0.06, 0.015, h) + 0.42 * smooth(-0.13, 0.24, h),
        smooth(0.1, 0.86, h),
    ]

    def oval(mark):
        dx, dy, sx, sy = mark
        return np.hypot((x - dx) / sx, (y - dy) / sy)

    # A reflected pool and two small streaks follow the limbus.
    glow = oval(cfg["pool"])
    speck = np.maximum.reduce(
        [np.zeros_like(x), *[smooth(1.25, 0.74, oval(mark)) for mark in cfg["flecks"]]]
    )
    masks += [
        np.maximum(smooth(1.05, 0.94, glow), speck * 0.83),
        0.58 * gaussian(r - 0.688, 0.028) * smooth(0.11, 0.43, y),
    ]
    reflected = smooth(-0.363, -0.453, h) * smooth(1, 0.74, oval([0, -0.508, 0.825, 0.39]))
    inner = oval([0.012, 0.056, 0.555, 0.61])
    masks += [reflected * 0.69, gaussian(inner - 1, 0.031) * 0.38 * smooth(0.53, 0.18, abs(y))]
    masks += [smooth(0.65, 0.94, r) * 0.59, smooth(0.884, 0.938, r)]
    pupil = oval(cfg["pupil"])
    masks += [smooth(1.116, 0.91, pupil), 0.80 * gaussian(pupil - 0.88, 0.124)]
    for dx, dy, sx, sy in cfg["glints"]:
        t = oval([dx, dy, sx, sy])
        masks += [smooth(1.10, 0.88, t) + 0.1 * gaussian(t - 1.16, 0.37) * smooth(0.93, 1.18, t)]
    trans = 1.0
    out = []
    for w in reversed(masks):
        out.append(w * trans)
        trans = trans * (1 - w)
    return np.stack(out[::-1], axis=-1)


def enamel(meshes, image, front, settings, size=384):
    """Robust linear fit with authored fallbacks for small or hidden regions."""
    cfg = {**settings, "glints": [list(v) for v in settings["glints"]]}
    blockers = Surface([meshes[k] for k in ("Skin", "Kohl", "Lashes", "Sclera")])
    rows = []
    glints = []
    for side in "LR":
        u, v, col, seen = sample(meshes["Iris" + side], image, front, blockers)
        spot = glint(u, v, col, seen)
        if spot is not None:
            glints.append(spot)
        rows.append(np.c_[u[seen], v[seen], col[seen]])
    if glints and cfg["glints"]:
        cfg["glints"][0] = np.mean(glints, axis=0).tolist()
    x, y, *rgb = np.vstack(rows).T
    rgb = np.stack(rgb, axis=1)
    design = layers(x, y, cfg)
    prior = np.array(cfg["tones"], float)
    if len(prior) != design.shape[1]:
        raise ValueError("Provide one pigment per layer, including the reflections")
    # IRLS suppresses stray highlights, crossing locks and antialiasing at the rim.
    weight = np.eye(len(prior)) * max(1.0, 0.003 * len(x))
    # A one-pixel rim receives light from the white on both sides.
    # Preserve the art direction at the limbus and pupil boundary.
    weight[[10, 12], [10, 12]] *= 12
    tones = prior
    for _ in range(6):
        err = np.linalg.norm(design @ tones - rgb, axis=1)
        w = 1 / np.sqrt(1 + (err / 23) ** 2)
        a = design.T * w
        tones = np.linalg.solve(a @ design + weight, a @ rgb + weight @ prior).clip(0, 255)
    t = (np.arange(size) + 0.5) * 2 / size - 1
    image = layers(*np.meshgrid(t, t), cfg) @ tones

    def mae(c):
        return float(np.mean(abs(design @ c - rgb)))

    return image, {
        "samples": len(x),
        "glints": glints,
        "tones": tones.round(2),
        "priorMAE": mae(prior),
        "fittedMAE": mae(tones),
    }
