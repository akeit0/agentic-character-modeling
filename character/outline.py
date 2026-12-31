"""Project the actual construction mesh over fit and held drawings before rig export."""

import cv2
import json
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from .design import plate
from .fitting import profile, table, cross


def distances(parts, rig):
    results = {}
    for key, guide in rig.get("proportions", {}).items():
        if key not in ("jaw", "nose", "shoulder", "chest", "torso", "arm", "back"):
            continue
        m = parts["Skin" if key in ("jaw", "nose") else "Torso"]
        mask = None
        if key == "torso":
            mask = np.ones(len(m.p), bool)
            mask[rig["armIndices"]] = False
        x, target = table(guide).T
        pred = profile(m.p, m.f, key, x, mask)
        error = abs(pred - target)
        results[key] = dict(
            maximum=float(max(error)),
            mean=float(error.mean()),
            rows=np.c_[x, target, pred, error].round(3).tolist(),
        )
    if rig.get("observations"):
        entries = rig["roots"]
        objects = [parts[name] for name in entries]
        points = np.vstack([m.p for m in objects])
        faces = np.vstack(
            [
                m.f + offset
                for m, offset in zip(
                    objects, np.cumsum([0] + [len(o.p) for o in objects])
                )
            ]
        )
        for key, rows in rig["observations"].items():
            if key not in ("hairWidth", "hairFront", "hairBack", "rearEdge", "fringe"):
                raise ValueError("Unknown hair observation " + key)
            x, target = table(rows).T
            samples = []
            p, f = (
                (parts["Fringe"].p, parts["Fringe"].f)
                if key == "fringe" and "Fringe" in entries
                else (points, faces)
            )
            for q in cross(p, f, int(key not in ("rearEdge", "fringe")), x):
                if key == "rearEdge":
                    val = q[q[:, 2] < 0, 1]
                elif key == "fringe":
                    val = q[q[:, 2] > 80, 1]
                elif key == "hairFront":
                    val = q[:, 2]
                elif key == "hairBack":
                    val = -q[:, 2]
                else:
                    val = np.abs(q[:, 0])
                samples.append(float(val.max()) if len(val) else np.nan)
            error = abs(samples - target)
            valid = np.isfinite(error)
            results[key] = dict(
                maximum=float(max(error[valid])) if valid.any() else None,
                mean=float(error[valid].mean()) if valid.any() else None,
                missing=x[~valid].tolist(),
                rows=np.c_[x, target, samples, error][valid].round(3).tolist(),
            )
    return results


def contour(canvas, meshes, sign, color):
    mask = np.zeros((canvas.height, canvas.width), np.uint8)
    for m in meshes:
        p = np.int32(
            np.rint(
                m.p[:, [0 if sign == 0 else 2, 1]] * ([1, 1] if not sign else [sign, 1])
                + [320, 80]
            )
        )
        for tri in p[m.f]:
            cv2.fillConvexPoly(mask, tri, 255)
    edges = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    draw = ImageDraw.Draw(canvas)
    for edge in edges:
        v = list(map(tuple, edge[:, 0]))
        if len(v) > 2:
            draw.line(v + [v[0]], fill=color, width=2)

    return mask


def inspect(path, folder, model, rig):
    r = rig["profile"]
    book = json.loads((folder / "measurements.json").read_text(encoding="utf8"))
    rgba = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im = Image.new("RGB", rgba.size, "white")
    im.paste(rgba, mask=rgba.getchannel("A"))
    if book.get("crop"):
        im = im.crop(book["crop"])
    views = [(0, 0)]
    if book["views"] == 8:
        views.append((6, -1))
    panel = Image.new("RGB", (640 * len(views), 960), "white")
    p = model.meshes
    from .survey import silhouette
    from .rails import report as shape_report

    shape_report(folder, p, r)

    visible = {}
    for i, (tile, side) in enumerate(views):
        pic = plate(im, book, tile)
        rendered = contour(pic, [p["Torso"]], side, "#097858")
        rendered |= contour(pic, [p["Skin"]], side, "#0160c3")
        if r.get("roots"):
            rendered |= contour(pic, [p[name] for name in r["roots"]], side, "#a90057")
        if r["attachments"]:
            rendered |= contour(
                pic, [p[name] for name in r["attachments"]], side, "#ab5b0b"
            )
        visible["side" if side else "front"] = silhouette(im, book, tile, rendered)
        d = ImageDraw.Draw(pic)
        for key, rows in r.get("proportions", {}).items():
            if side and key in ("nose", "chest"):
                pts = [(-z, y) for y, z in rows]
            elif not side and key in ("arm", "torso"):
                pts = [(x, y) for y, x in rows]
            elif not side and key in ("jaw", "shoulder"):
                pts = rows
            else:
                continue
            for x, y in pts:
                d.ellipse(
                    (x + 317, y + 77, x + 323, y + 83), fill="white", outline="#263543"
                )
        panel.paste(pic, (640 * i, 0))
    panel.save(folder / "outline.png")
    (folder / "observed.json").write_text(
        json.dumps(
            dict(
                source=book["sha256"],
                silhouette=visible,
                review="pending",
                unobserved=book["inferred"],
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    (folder / "fit.json").write_text(
        json.dumps(distances(model.meshes, r), indent=2), encoding="utf8"
    )
