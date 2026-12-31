"""Compare one painted colour to the visible triangles of an accessory."""

import numpy as np
from PIL import Image
from scipy.ndimage import label

from .face.review import camera
from .face.silhouette import Surface
from .reference import load_book, source


def swatch(pixels, hue, saturation, value, min_area):
    """Hue in degrees. A red range can wrap from 360 back to 0."""
    h, s, v = (
        np.asarray(Image.fromarray(pixels.astype("uint8")).convert("HSV")).transpose(2, 0, 1)
        / 255.0
    )
    a, b = hue
    match = (h * 360 >= a) & (h * 360 <= b) if a <= b else (h * 360 >= a) | (h * 360 <= b)
    lo, hi = value if np.ndim(value) else (value, 1.0)
    objects, _ = label(match & (s >= saturation) & (v >= lo) & (v <= hi))
    return (objects > 0) & (np.bincount(objects.ravel())[objects] >= min_area)


class View:
    def __init__(self, view, rgb, rule, scene, stride):
        self.yaw = view["yaw"]
        if view.get("pitch", 0) or view.get("roll", 0):
            raise ValueError("Colour regions need upright views")
        x, y, w, h = view["crop"]
        a, d = view["origin"]
        self.scale = s = view["scale"]
        self.edge = rule.get("bottom", False)
        if "columns" in rule:
            left, right = rule["columns"]
            x = max(x, round(a + s * left))
            w = min(w, round(a + s * right))
        low, high = rule["rows"]
        y = max(y, round(d + s * low))
        h = min(h, round(d + s * high))
        if h - y <= stride or w <= x or stride < 1:
            raise ValueError("Empty colour region or invalid stride")
        self.u = ((np.arange(x, w, stride) + 0.5 - a) / s)[None, :]
        self.v = ((np.arange(y, h, stride) + 0.5 - d) / s)[:, None]
        self.goal = swatch(rgb[y:h, x:w], **rule["hsv"])[::stride, ::stride]
        self.depth = np.nan_to_num(scene.hit(self.u, self.v, self.yaw), nan=-np.inf)

    def project(self, part):
        depth = part.hit(self.u, self.v, self.yaw)
        return depth > self.depth, np.isfinite(depth)

    def measure(self, part):
        visible, full = self.project(part)
        use = self.goal
        shared = int((visible & use).sum())
        total = int((visible | use).sum())
        result = {
            "iou": shared / total if total else None,
            "drawn": int(use.sum()),
            "matched": shared,
            "missing": int(use.sum() - shared),
            "extra": int(visible.sum() - shared),
            "hidden": int((full & ~visible).sum()),
        }
        if self.edge:
            result["bottom"] = self.bottom(visible)
        return result

    def bottom(self, visible):
        """Last visible row in each column. Record clipping separately."""
        valid = self.goal.any(0) & ~self.goal[-1]
        keep = valid & visible.any(0) & ~visible[-1]
        offset = (np.argmax(self.goal[::-1], 0) - np.argmax(visible[::-1], 0))[keep]
        delta = offset * (self.v[1, 0] - self.v[0, 0])
        return {
            "columns": len(valid),
            "reference": int(valid.sum()),
            "measured": len(delta),
            "mean": float(np.abs(delta).mean()) if len(delta) else None,
            "max": float(np.abs(delta).max()) if len(delta) else None,
            "signed": delta.round(3).tolist(),
            "x": self.u[0, keep].round(3).tolist(),
        }


def samples(root, meshes, marks, rule, *, fit=False, stride=1):
    """Restrict fitting to marked views on the primary drawing. Never use check cameras."""
    scene = Surface([v for k, v in meshes.items() if k not in rule["parts"]])
    book = load_book(root)
    for sheet in [book, None if fit else book.get("support")]:
        if sheet is None:
            continue
        rgb = source(root, sheet)
        for name, v in sheet["views"].items():
            if "views" in rule and name not in rule["views"]:
                continue
            if fit and (v["role"] not in ("fit", "contour") or name not in rule.get("fit", [])):
                continue
            if "guide" in v:
                v = {**v, **camera(v, marks)}
            yield sheet["sheet"] + "#" + name, View(v, rgb, rule, scene, stride)


def inspect(root, meshes, marks):
    results = {}
    for name, rule in load_book(root).get("regions", {}).items():
        part = Surface([meshes[k] for k in rule["parts"]])
        results[name] = {k: view.measure(part) for k, view in samples(root, meshes, marks, rule)}
    return results
