"""Compare the upper aperture of a reloaded actor with a traced expression."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from core.expressions import mix
from core.face.ocular import displaced
from tools.foundation.face_checks import decode
from tools.foundation.jaw_acting import measured_upper
from tools.foundation.motion_review import lip_arcs, lip_loop
from tools.foundation.smile_trace import compare_strokes, ordered
from tools.foundation.smile_trace import measure as trace_plan


def projection(file):
    parts, g = decode(file)
    s = parts["Skin"]
    idx = lip_arcs(s, lip_loop(s))[0]
    return {
        key: displaced(s, mix(g, {key: 1}, {}, [0, 0], 0))[0][idx, :2]
        for key in ("happy", "laugh")
    }, 1000 * g["scale"]


def crop(path, rect, folder, caption, dots=()):
    rel = quote(Path(os.path.relpath(path, folder)).as_posix())
    with Image.open(path) as image:
        w, h = image.size
    box = " ".join(map(str, rect))
    trace = "".join(
        f'<circle cx="{x + 0.5}" cy="{y + 0.5}" r=".48" fill="#009789"/>'
        for x, y in dots
    )
    return f'<figure><figcaption>{caption}</figcaption><svg viewBox="{box}"><image href="{rel}" width="{w}" height="{h}"/>{trace}</svg></figure>'


def overlay(lines, mm):
    first = lines["guide"]
    a = first[0, 0]
    b = first[-1, 0]
    factor = 500 / (b - a)
    top = first[:, 1].min()

    def path(q, color, pattern):
        points = " ".join(
            f"{10 + (x - a) * factor:.2f},{20 + (y - top) * factor:.2f}" for x, y in q
        )
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.6" stroke-dasharray="{pattern}" points="{points}"/>'

    grid = "".join(
        f'<path d="M10 {i}h500" stroke="#e7e2d9"/>'
        for i in np.arange(20, 125, factor / mm)
    )
    grid += "".join(
        f'<path d="M{x} 0v125" stroke="#dfd8ce" stroke-dasharray="3 4"/>'
        for x in range(10, 511, 125)
    )
    return (
        '<svg viewBox="0 0 520 125">'
        + grid
        + path(lines["guide"], "#087977", "none")
        + path(lines["line"], "#b26326", "5 5")
        + path(lines["glb"], "#652f8e", "none")
        + "</svg>"
    )


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(folder, plan, previous=None):
    data = trace_plan(plan)
    source = data["source"]
    sheet = plan.parent / source["image"]
    f = folder / "model.glb"
    current, mm = projection(f)
    states = json.loads((folder / "relations.json").read_bytes())["support"][
        "equilibrium"
    ]
    report = dict(sha256=sha(f), measurements=data, expressions={})
    old = {}
    if previous is not None:
        pair = json.loads((folder / "comparison.json").read_bytes())
        if pair["after"]["sha256"] != sha(f) or pair["before"]["sha256"] != sha(
            previous
        ):
            raise ValueError("Comparison is stale")
        old, other_mm = projection(previous)
        if mm != other_mm:
            raise ValueError("Scale changed")
        report["previous"] = sha(previous)
    sections = ""
    for key, samples in data["upper"].items():
        path = states[key]["acting"]["upper"]
        target = np.array(path["guide"])
        original = np.array(path["input"])
        if path.get("coordinate") == "actor":
            from tools.foundation.oral_mechanics import bend, stroke

            ratio, shape = stroke(samples)
            act = states[key]["intent"]
            if not np.allclose(
                [ratio, shape], [act["rise"] / (2 * act["width"]), act["shape"]]
            ):
                raise ValueError("Measured shape or span does not match this actor")
            t = 2 * (target[:, 0] - target[:, 0].min()) / np.ptp(target[:, 0]) - 1
            expected = target[:, 1].min() + np.ptp(target[:, 1]) * bend(t, shape)
        else:
            expected = measured_upper(original, samples)
        if path["source"] != "trace" or not np.allclose(
            target[:, 1], expected, rtol=0, atol=0.0001
        ):
            raise ValueError("Expression guide does not match the drawing")
        lines = {part: ordered(path[part]) for part in ("input", "guide", "line")}
        lines["glb"] = ordered(current[key])
        if key in old:
            lines["previous"] = ordered(old[key])
        info = compare_strokes(lines, mm)
        report["expressions"][key] = info
        quality = data["quality"][key]
        a, b, c = quality["coefficients"]
        title = {"happy": "Smile", "laugh": "Laugh"}[key]
        cols = [
            crop(
                sheet,
                [(samples[0][0] + samples[-1][0]) / 2 - 68, a - 25, 136, 118],
                folder,
                "Expression concept and traces",
                samples + quality.get("lower", {}).get("samples", []),
            )
        ]
        views = source.get("review", {}).get(key, [])
        cols.extend(
            crop(sheet, box, folder, cap)
            for box, cap in zip(views, ["Oblique concept for comparison", "Profile concept for comparison"])
        )
        for which, label in [("before", "Before"), ("after", "Current model")]:
            png = folder / f"{which}-lower{key.title()}.png"
            if png.is_file() and (which == "after" or previous is not None):
                with Image.open(png) as im:
                    w, h = im.size
                cols.append(
                    crop(
                        png,
                        [w * 0.27, h * 0.36, w * 0.46, h * 0.46 * 118 / 136],
                        folder,
                        label,
                    )
                )
        rows = f"<tr><td>Drawing fit</td><td>{quality['riseToWidth']:.1%}</td><td>{(0.25 * b + 0.0625 * c) / (b + c):.1%}</td><td>—</td></tr>"
        for k, label in [
            ("guide", "Registered arc"),
            ("line", "After support solve"),
            ("glb", "Reloaded"),
            ("previous", "Before"),
        ]:
            if k not in info:
                continue
            e = info[k]
            rows += f'<tr class="{k}"><td>{label}</td><td>{e["ratio"]:.1%}</td><td>{e["fraction"][1]:.1%}</td><td>{e["rmsMm"]:.2f} mm</td></tr>'
        sections += f"""<section><h2>{title}</h2><span>{len(samples)} columns sampled. RMS error against a symmetric curve  {quality["rmsPx"]:.2f} px</span>
        <div class="strip">{"".join(cols)}</div><div class="pair"><div>{overlay(lines, mm)}
        <p><b class="guide">Green, registered arc</b> <b class="line">Dashed, solved support</b> <b class="glb">Purple, reloaded</b></p></div>
        <table><tr><th>Stage</th><th>Height / width</th><th>Quarter-width drop</th><th>Registration error</th></tr>{rows}</table></div></section>"""
    (folder / "smile.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    home = quote(Path(os.path.relpath(sheet, folder)).as_posix())
    (folder / "smile.html").write_text(
        PAGE.replace("SHEET", home).replace("SECTIONS", sections), encoding="utf8"
    )


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trace the upper smile edge</title>
<style>
body{background:#f7f5f1;color:#24212d;max-width:1200px;margin:auto;padding:26px;font:15px/1.6 'Yu Gothic UI',sans-serif}header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between}a{color:#4a4277;text-decoration-thickness:1px;text-underline-offset:5px}h1,h2{font-weight:650;margin:0}h1{font-size:25px}h2{font-size:20px;display:inline;margin-right:18px}
section{background:white;border-radius:14px;padding:16px 23px;margin-top:16px}span,figcaption,p{color:#635d63;font-size:14px}p{margin:7px 0}
.strip,.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-top:10px}.pair{grid-template-columns:1.15fr 1fr;gap:26px;align-items:center}
figure{margin:0}svg{display:block;width:100%;border-radius:7px}figcaption{margin-bottom:5px}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}td,th{padding:4px;text-align:right;border-bottom:1px solid #ebe9e4}td:first-child,th:first-child{text-align:left}th{font-weight:500;color:#635d63}.glb{color:#652f8e;font-weight:bold}.guide{color:#087977}.line{color:#a55217}@media(max-width:900px){.pair{grid-template-columns:1fr;gap:8px}body{padding:12px}section{padding:12px}table{font-size:12px}}
</style>
<header><h1>Trace the inner upper lip to the corners</h1>
<nav><a href="SHEET">Full expression concept</a> <a href="overview.html">Profile and normals</a> <a href="acting.html">Lower lip and teeth</a> <a href="model.html#laugh">Rotate model</a></nav></header>
<p>Take frontal arc curvature from the generated expression concept and width and opening from this character in motion. Check the result with dental and cheek support. Avoid forcing an exaggerated profile opening into the geometry.</p>
SECTIONS
<p>Grid spacing is a quarter mouth width horizontally and 1 mm vertically. Arc height runs from average corner height to center. Quarter-width drop divides the average fall one quarter width either side of center by arc height. Higher means an earlier drop. Registration error is RMS height difference at matched horizontal coordinates. Values describe shape without setting acceptance thresholds.<a href="smile.json">Samples and errors</a></p></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    build(args.folder, args.plan, args.previous)
