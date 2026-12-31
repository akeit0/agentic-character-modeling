"""Silhouette differences of the dressed mesh, including gaps between locks.

The border of a cropped sheet is not a contour. All distances use the
construction view's unit, even on the larger independent drawing.
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label

from .face.review import camera
from .face.silhouette import Surface
from .mesh import Mesh
from .reference import axes, load_book, settings, source


def foreground(image, background, area, threshold=16):
    """Key a flat backdrop. Reject tiny enclosed colour matches but keep openings."""
    mask = np.linalg.norm(image - background, axis=2) > threshold
    for target in (True, False):
        ids, _ = label(mask == target)
        keep = np.bincount(ids.ravel()) >= area
        keep[np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]])] = True
        mask[~keep[ids]] = not target
    return mask


def boundary(mask):
    return mask & ~binary_erosion(mask, border_value=1)


def masks(root, meshes, marks, registrations=None):
    book = load_book(root)
    surface = Surface(meshes.values())
    base = settings(root, "character")["base"]
    size = marks["pupilL"][0] - marks["pupilR"][0]
    for sheet in (book, book.get("support")):
        if sheet is None:
            continue
        rgb = source(root, sheet)
        for name, v in sheet["views"].items():
            view = camera(v, marks) if "guide" in v else v
            key = f"{sheet['sheet']}#{name}"
            target = (registrations or {}).get(key, {}).get("inclined")
            if target:
                view = target["camera"]
            x, y, r, b = v["crop"]
            a, d = view["origin"]
            s = view["scale"]
            # Stop above the deliberately open cut at the base of a bust.
            b = min(b, int(d + s * base))
            h = (np.arange(y, b)[:, None] + 0.5 - d) / s
            u = (np.arange(x, r)[None] + 0.5 - a) / s
            if target:
                turn = axes(view["yaw"], view["pitch"], view["roll"])
                rotated = Surface([Mesh(m.p @ turn.T, m.f, None) for m in meshes.values()])
                obj = np.isfinite(rotated.hit(u, h))
                h = (
                    h
                    - turn[1] @ (0.5 * (np.asarray(marks["pupilL"]) + marks["pupilR"]))
                    + marks["pupilL"][1]
                )
            else:
                obj = np.isfinite(surface.hit(u, h, view["yaw"]))
            art = foreground(rgb[y:b, x:r], sheet["background"], (0.032 * size * s) ** 2)
            yield key, s, h, obj, art


def compare(obj, art, scale, bands):
    """Mask overlap and nearest boundary distances *in both directions*."""
    if obj.shape != art.shape or not (obj.any() and art.any()):
        raise ValueError("Missing or mismatched projection")
    a, b = boundary(obj), boundary(art)
    if not (a.any() and b.any()):
        raise ValueError("No contour in crop")
    dst = distance_transform_edt(~b)[a] / scale
    src = distance_transform_edt(~a)[b] / scale
    table = {}
    for title, window in bands.items():
        keep = np.broadcast_to(window, obj.shape)
        total = ((art | obj) & keep).sum()
        x = dst[keep[a]]
        y = src[keep[b]]
        delta = np.r_[x, y]
        table[title] = {
            "iou": float(((art & obj) & keep).sum() / total) if total else None,
            "extra": int((obj & ~art & keep).sum()),
            "missing": int((art & ~obj & keep).sum()),
            "edges": [len(x), len(y)],
            "mean": float(np.mean(delta)) if len(delta) else None,
            "p95": float(np.percentile(delta, 95)) if len(delta) else None,
        }
    return table


def inspect(root, meshes, marks):
    eye, chin = marks["pupilL"][1], marks["chin"][1]
    span = chin - eye
    a, b, c = eye - span, eye + 0.4 * span, chin + 0.53 * span
    return {
        name: compare(
            obj,
            art,
            scale,
            {
                "total": True,
                "crown": y < a,
                "middle": (y >= a) & (y < b),
                "ties": (y >= b) & (y < c),
                "clothes": y >= c,
            },
        )
        for name, scale, y, obj, art in masks(root, meshes, marks)
    }


def scalp(root, skin, marks, registrations):
    """The upper part of a bare head, well clear of ears and eyebrows."""
    eye = marks["pupilL"][1]
    limit = eye - 0.30 * (marks["chin"][1] - eye)
    return {
        key: compare(obj, art, s, {"skull": y < limit})["skull"]
        for key, s, y, obj, art in masks(root, {"Skin": skin}, marks, registrations)
    }
