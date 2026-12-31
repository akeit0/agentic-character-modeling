"""Partition a band through each pupil into visible iris and temporal white."""

import numpy as np

from ..reference import axes, load_book, source
from .ocular import Rays
from .review import calibrated_views


def witness(rgb, pixel, side, recipe, width):
    """Seven rows of pigment, then shadowed white, ending at dark ink.

    These thresholds belong to a specific colour script. Never assume
    that an arbitrary illustration has dark pupils or light sclerae.
    """
    x, y = np.rint(pixel).astype(int)
    rows = np.arange(-3, 4)
    if not (3 <= y < len(rgb) - 3 and width <= x < rgb.shape[1] - width):
        raise ValueError("Eye witness outside sheet")
    columns = np.arange(-width, width + 1) * (1 if side == "L" else -1)
    patch = rgb[y + rows[:, None], x + columns]
    low, high = patch.min(2), patch.max(2)
    pale = (low > recipe["whiteAbove"]) & (low >= recipe["whiteness"] * high)
    dark = (low < recipe["irisBelow"]) & ~pale
    out = []
    for iris, white in zip(dark, pale, strict=True):
        a = b = width
        while a and iris[a - 1]:
            a -= 1
        while b < len(iris) and iris[b]:
            b += 1
        k = b
        while k < len(white) and white[k]:
            k += 1
        if a > 0 and k < len(white) and a < width < b:
            out.append([b - a, k - b])
    if len(out) < 5:
        raise ValueError("Pupil mark or colour separation not supported by the sheet")
    return np.array(out)


def bands(m, center, side, frame, scale, width, cover, step=0.2):
    """Measure in three stages so that a given occluder can be named."""
    sign = 1 if side == "L" else -1
    x = np.arange(-width + step / 2, width, step)
    y = np.arange(-3, 4) / scale
    xy = np.stack(np.meshgrid(x * sign, y), -1)
    rays = Rays(center, xy.reshape(-1, 2), frame)

    def depth(*names):
        return rays.depth([(m[k].p, m[k].f) for k in names])

    iris = depth("Iris" + side)
    shell = m["Sclera"]
    own = shell.f[np.mean(shell.p[shell.f, 0], 1) * sign > 0]
    white = rays.depth([(shell.p, own)])

    def lengths(stop):
        a = ((iris < white) & (iris < stop)).reshape(len(y), -1)
        b = ((white <= iris) & (white < stop)).reshape(len(y), -1)
        if not np.all(a.any(1)):
            return None
        # Count the white itself. A span between its extrema includes
        # gaps where a lash passes across the middle of the band.
        edge = np.where(a, x, -np.inf).max(1)
        return np.c_[a.sum(1), (b & (x > edge[:, None])).sum(1)] * step

    base = depth("Skin", "Kohl")
    lashes = np.minimum(base, depth("Lashes"))
    hair = np.minimum(lashes, depth(*cover)) if cover else lashes
    return {"lid": lengths(base), "lashes": lengths(lashes), "hair": lengths(hair)}


def inspect(root, meshes, marks, hair):
    book = load_book(root)
    recipe = book.get("eyeBand")
    if recipe is None:
        return {}
    width = 0.5 * (marks["pupilL"][0] - marks["pupilR"][0])
    report = {}
    for page in [book, *([book["support"]] if "support" in book else [])]:
        rgb = source(root, page)
        views = report[page["sheet"]] = {}
        for name in ("front", "side", "angle"):
            view = page["views"].get(name)
            if view is None:
                continue
            scale = view["scale"]
            if "guide" in view:
                _, rotation, _, _ = next(calibrated_views(view, marks))
                frame = axes(*rotation)
            else:
                frame = axes(view["yaw"])
            points = view.get("points") or {
                k: v[name] for k, v in page["marks"].items() if name in v
            }
            eyes = views[name] = {}
            for key, pixel in points.items():
                if not key.startswith("pupil"):
                    continue
                # The near eye follows the camera in a true profile.
                side = ("L" if view["yaw"] > 0 else "R") if name == "side" else key[-1]
                trace = witness(rgb, pixel, side, recipe, int(np.ceil(scale * width))) / scale
                measured = bands(meshes, marks["pupil" + side], side, frame, scale, width, hair)
                eyes[side] = {
                    "target": np.median(trace, 0).round(2).tolist(),
                    "spread": np.ptp(trace, 0).round(2).tolist(),
                    "rows": len(trace),
                    **{
                        k: np.median(v, 0).round(2).tolist() if v is not None else None
                        for k, v in measured.items()
                    },
                }
    return report
