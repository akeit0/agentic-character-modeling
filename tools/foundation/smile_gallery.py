"""Combine the same-camera oral comparisons, with independently projected lip edges."""

import argparse
import hashlib
import html
import json
import os
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import numpy as np

from core.expressions import mix
from core.face.ocular import displaced
from core.face.silhouette import Surface

from .face_checks import decode
from .motion_review import frontal_aperture, lip_arcs, lip_loop, sample_strips
from .oral_compare import PASSES


def tracks(asset, mood, cameras):
    file = Path(asset["path"])
    with file.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != asset["sha256"]:
            raise ValueError(f"Render again after changing {file}")
    parts, profile = decode(file)
    skin = parts["Skin"]
    top, bottom = lip_arcs(skin, lip_loop(skin))
    radius = profile["oralSupport"]["anatomy"]["radius"]
    mm = profile["scale"] * 1000
    rows = {}
    for name, (_, strength, normal) in PASSES.items():
        if normal:
            continue
        camera = cameras[name + "-front"]
        view = camera["view"]
        side = cameras[name + "-side"]
        if (
            camera["mood"] != mood
            or camera["expressionLevel"] != strength
            or view["yaw"] != 0
            or side["view"] != {**view, "yaw": 90}
            or side["expressionLevel"] != strength
            or side["mood"] != mood
            or view["pitch"] != 0
        ):
            raise ValueError("Unexpected mouth camera or strength")
        p = displaced(skin, mix(profile, {mood: strength}, {}, [0, 0], 0))[0]
        rims = [p[top], p[bottom]]
        opening = frontal_aperture(*rims)
        width = opening["contactWidths"]
        centers = []
        for q in rims:
            if q[0, 0] > q[-1, 0]:
                q = q[::-1]
            x = q[[0, -1], 0].mean()
            centers.append([x, *(np.interp(x, q[:, 0], a) for a in q.T[1:])])
        strips = sample_strips(
            np.array(centers),
            np.array([[0, -1], [0, 1]]),
            radius,
            Surface([replace(skin, p=p)]),
        )
        # Project only the two bounding arcs and the central skin strips.
        # The complete section at each Y can belong to a different X.
        projected = [(q - view["at"]) / view["frame"] for q in [*rims, *strips]]
        rows[name] = dict(
            contact=None if width is None else [round(x * mm, 2) for x in width],
            span=round(opening["cornerWidth"] * mm, 2),
            height=round(opening["peakHeight"] * mm, 2),
            curves=[q.round(6).tolist() for q in projected],
        )
    return rows


def build(folders, out, models):
    if not folders:
        raise ValueError("Need at least one oral comparison")
    rows = {}
    options = []
    out = out.resolve()

    def relative(path):
        return quote(Path(os.path.relpath(path.resolve(), out.parent)).as_posix())

    for folder in folders:
        spec = json.loads((folder / "source.json").read_bytes())
        cameras = json.loads((folder / "cameras.json").read_bytes())
        path = relative(folder)
        if path in rows:
            raise ValueError(f"Duplicate comparison {folder}")
        options.append(
            f'<option value="{html.escape(path)}">{html.escape(spec["label"])}</option>'
        )
        rows[path] = [tracks(item, spec["mood"], cameras) for item in spec["assets"]]
        for k in rows[path][0]:
            for tag in ("previous", "current"):
                for angle in ("front", "left", "right", "side"):
                    im = folder / f"{tag}-{k}-{angle}.png"
                    if not im.is_file():
                        raise FileNotFoundError(im)
    links = []
    for title, file in models:
        file, _, view = file.partition("#")
        if not Path(file).is_file():
            raise FileNotFoundError(file)
        suffix = "#" + quote(view, safe="@") if view else ""
        links.append(
            f'<a href="{relative(Path(file))}{suffix}">{html.escape(title)}</a>'
        )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(rows, allow_nan=False, separators=(",", ":"))
    page = (
        template.replace("GALLERY_DATA", payload)
        .replace("GALLERY_CASES", "".join(options))
        .replace("GALLERY_LINKS", "".join(links))
    )
    out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument(
        "--model", nargs=2, metavar=("TITLE", "HTML"), action="append", default=[]
    )
    args = cli.parse_args()
    build(args.folders, args.out, args.model)
