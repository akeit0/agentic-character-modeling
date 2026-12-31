"""Visibility of registered lock regions after GLB export."""

import json
from pathlib import Path

import numpy as np

from core.face.shapes import subset
from core.face.silhouette import Surface
from tools.foundation.face_checks import decode
from tools.foundation.first_fit import save

from .hair_map import outline
from .hair_map_check import coverage, polyline


def check(source, folder):
    spec = json.loads(source.read_bytes())
    root = source.parent
    data = json.loads((root / spec["map"]).read_bytes())
    front = next(v for v in data["views"] if v["id"] == "front")
    book = json.loads((root / spec["registration"]).read_bytes())
    cam = book["views"]["front"]
    m, _ = decode(folder / "groom.glb")
    report = json.loads((folder / "flow.json").read_bytes())
    pieces = []
    keys = []
    remaining = {k: np.ones(len(o.p), bool) for k, o in m.items()}
    for key, row in report["locks"].items():
        slot = row["slot"]
        mask = np.zeros_like(remaining[slot])
        mask[row["indices"]] = True
        remaining[slot][mask] = False
        pieces.append(subset(m[slot], mask))
        keys.append(spec["banks"][key]["region"])
    for name, mask in remaining.items():
        if mask.any():
            pieces.append(subset(m[name], mask) if not mask.all() else m[name])
            keys.append(spec.get("retained", {}).get(name, name))
    scene = Surface(pieces).scene
    x0, y0, w, h = front["box"]
    yy, xx = np.mgrid[:h, :w]
    xy = (np.c_[xx.ravel() + x0 + 0.5, yy.ravel() + y0 + 0.5] - cam["origin"]) / cam[
        "scale"
    ]
    rays = np.c_[xy, np.full(len(xy), 900)].astype("f")
    d = np.zeros_like(rays)
    d[:, 2] = -1
    labels = scene.run(rays, d, output=1)["geomID"]
    values = np.array(keys + ["background"])[
        np.where(labels >= len(keys), -1, labels)
    ].reshape(h, w)
    result = {}
    shield = np.zeros((h, w), bool)
    for contour in front.get("masks", []):
        shield |= coverage(polyline(contour), front["box"])
    for region, chains in front["faces"].items():
        area = np.zeros_like(shield)
        for chain in [chains] if isinstance(chains, str) else chains:
            area |= coverage(polyline(outline(front["edges"], chain)), front["box"])
        area &= np.logical_not(shield)
        ids, counts = np.unique(values[area], return_counts=True)
        counts = dict(zip(ids.tolist(), counts.tolist(), strict=True))
        match = counts.pop(region, 0)
        result[region] = {"pixels": int(area.sum()), "same": match, "other": counts}
        print(
            region,
            round(100 * match / area.sum(), 1) if area.any() else None,
            sorted(counts.items(), key=lambda r: -r[1])[:4],
        )
    save(folder / "visibility.json", result)


def references(book, cams):
    """Find the old render by projection, independent of sheet ordering and names."""
    from tools.foundation.sheet_review import pose_camera

    result = []
    labels = {"front": "Front", "side": "Profile", "back": "Back"}
    views = book["views"]
    main = ["front", "side", "back", *(k for k in views if k not in labels)]
    candidates = [(key, False, views[key]) for key in main if key in views]
    candidates.extend(
        (key, True, v)
        for key, v in book.get("support", {}).get("views", {}).items()
        if v.get("role") == "check"
    )
    for key, support, view in candidates:
        target = pose_camera(view)["view"]
        old = next(
            (k for k, c in cams.items() if k.startswith("ref") and c["view"] == target),
            None,
        )
        if not old and key == "front" and not support:
            raise ValueError("Paired groom has a different front camera")
        if old or (not support and view.get("role") == "contour"):
            result.append(
                {
                    "key": key,
                    "old": old,
                    "support": support,
                    "camera": target,
                    "crop": view["crop"],
                    "label": labels.get(key, f"Oblique {view['yaw']}°"),
                }
            )
    return result


def comparison(source, design, folder):
    import os

    from .hair_map import compile_view

    spec = json.loads(design.read_bytes())
    book = json.loads((design.parent / spec["registration"]).read_bytes())
    data = json.loads((design.parent / spec["map"]).read_bytes())
    front = next(v for v in data["views"] if v["id"] == "front")
    result = json.loads((folder / "visibility.json").read_bytes())

    def relative(path):
        return Path(os.path.relpath(path, folder)).as_posix()

    refs = references(
        book, json.loads(source.with_name("groom-cameras.json").read_bytes())
    )
    for ref in refs:
        page = book["support"] if ref["support"] else book
        ref.update(image=relative(design.parent / page["sheet"]), size=page["size"])
    x, y, r, b = refs[0]["crop"]
    size = max(r - x, b - y)
    x, y = x + (r - x - size) / 2, y + (b - y - size) / 2
    payload = {
        "title": data["title"],
        "old": relative(source.parent) + "/",
        "refs": refs,
        "viewBox": f"{x} {y} {size} {size}",
        "svg": compile_view(front, data["groups"], folder)["svg"],
        "rows": [
            [data["groups"][key][0], row["same"], row["pixels"]]
            for key, row in result.items()
        ],
    }
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    for name in ["matched", "projection"]:
        (folder / (name + ".html")).write_text(
            html.replace(
                "/*DATA*/",
                json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"),
            ),
            encoding="utf8",
        )


if __name__ == "__main__":
    import sys

    check(*map(Path, sys.argv[1:]))
