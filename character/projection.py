"""Registered drawing overlays and independent checks of reloaded geometry."""

import argparse
import base64
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np

from tools.foundation.face_checks import decode

from .base import ROOT
from .body_review import foundation, intersections
from .fitting import cross, profile
from .section_fit import directions, mandible


def calibrated(view, points):
    scale = np.array(view["pxPerUnit"])
    if (
        scale.shape != (2,)
        or not np.all(np.isfinite(scale))
        or scale[1] <= 0
        or not scale[0]
    ):
        raise ValueError("Invalid profile registration")
    z, y = ((np.asarray(points) - view["origin"]) / scale).T
    if not np.isfinite(z + y).all() or np.any(np.diff(y) <= 0):
        raise ValueError("Profile points must descend from bridge to chin")
    return np.c_[y, z]


def measured_profile(view):
    """Keep the original stations when the new trace cannot resolve a difference."""
    from scipy.interpolate import PchipInterpolator

    from .fitting import table

    observed = calibrated(view, view["nose"])
    if "prior" not in view:
        return observed
    if view.get("priorSource") != view["sha256"]:
        raise ValueError("Depth guide from another drawing")
    a, b = observed.T
    h, z = table(view["prior"]).T
    if (
        h[0] < a[0] - 0.5 / view["pxPerUnit"][1]
        or h[-1] > a[-1] + 0.5 / view["pxPerUnit"][1]
    ):
        raise ValueError("Prior extends beyond the measured profile")
    pixel = 1 / abs(view["pxPerUnit"][0])
    support = PchipInterpolator(a, b)(h.clip(a[0], a[-1]))
    depth = np.clip(z, support - 0.5 * pixel, support + 0.5 * pixel)
    estimate = PchipInterpolator(h, depth)(a.clip(h[0], h[-1]))
    add = abs(estimate - b) > pixel
    inserted = b[add] + np.sign(estimate[add] - b[add]) * 0.5 * pixel
    return table(sorted(np.c_[h, depth].tolist() + np.c_[a[add], inserted].tolist()))


def verify(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unregistered drawing {path}")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def limits(mesh, levels, mask=None):
    p, f = mesh
    return np.array(
        [
            [q[:, 0].min(), q[:, 0].max()] if len(q) else [np.nan] * 2
            for q in cross(p, f, 1, levels, mask)
        ]
    )


def distance_to_line(points, line):
    a, b = line[:-1], line[1:]
    offset = np.asarray(points)[:, None, :] - a
    delta = b - a
    t = (offset * delta).sum(2) / np.maximum((delta * delta).sum(1), 1e-10)
    return np.linalg.norm(offset - t.clip(0, 1)[:, :, None] * delta, axis=2).min(1)


def comparison(data):
    """Return individual changes. A lower average cannot clear a regression."""
    rows = list(data.values())[1:]
    if len(rows) < 2:
        return []
    before, after = rows[-2:]
    changes = []
    for key in before.keys() & after.keys():
        if not key.endswith(
            ("Px", "Deg", "Area", "Count", "Step", "Dip", "GapMm", "ToLashDepth")
        ):
            continue
        old = np.asarray(before[key]).flatten()
        new = np.asarray(after[key]).flatten()
        if old.size == 0 or old.shape != new.shape:
            raise ValueError("Unmatched evidence for " + key)
        a, b = [float(np.max(np.abs(v))) for v in [old, new]]
        changes.append(
            (
                key,
                a,
                b,
                ("Increase" if b > a else "Decrease")
                if key.endswith(("Deg", "Step")) and abs(b - a) > 0.0005
                else "Worse"
                if b > a + 0.0005
                else "Better"
                if a > b + 0.0005
                else "Unchanged",
            )
        )
    return sorted(changes)


def profile_difference(side):
    """Compare registered drawings alone. Never return constraints to the fit."""
    from scipy.interpolate import PchipInterpolator

    other = side["holdout"]
    y, z = calibrated(side, side["nose"]).T
    heights, depth = calibrated(other, other["nose"]).T
    valid = (heights >= y[0]) & (heights <= y[-1])
    diff = (PchipInterpolator(y, z)(heights[valid]) - depth[valid]) * abs(
        other["pxPerUnit"][0]
    )
    return {
        "y": heights[valid].round(4).tolist(),
        "drawingDifferencePx": diff.round(4).tolist(),
        "outside": int((~valid).sum()),
        "total": len(valid),
    }


def compare_profiles(side, folder):
    result = profile_difference(side)
    (folder / "profile-difference.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    delta = result["drawingDifferencePx"]
    if not delta:
        return "<p>No shared heights in profile samples. Check scale and origin.</p>"
    peak = max(map(abs, delta))
    return f"""<details><summary>Reference difference at  {len(delta)}  shared heights, maximum  {peak:.2f} px</summary>
<p>Compare only the two registered profiles. Interpolate fit depths at check heights and express differences in check pixels. Positive means the fit is closer. Out of range  {result["outside"]}  points. Differences include origin, direction, tracing and artwork. Investigate before moving the model. Keep check drawings out of generation.</p>
<a href="profile-difference.json">Reference differences by sample</a></details>"""


def write_board(front, recipe, folder, models, preview=False, assembly=None):
    spec = recipe.get("projection", {})
    if not spec:
        return
    chart = recipe["silhouettes"]["jaw"]
    o = np.array(chart["origin"])
    s = chart["scale"]
    side = spec.get("profile")
    views = {}
    if side:
        views["side"] = side
        if "holdout" in side:
            views["check"] = side["holdout"]
    image = verify(front, recipe["source"])
    sheet = verify(front.with_name(side["file"]), side["sha256"]) if side else None
    from PIL import Image

    wh = Image.open(front).size
    sw = Image.open(front.with_name(side["file"])).size if side else None
    groups = {"front": {}, "side": {}, "check": {}}
    data = {}
    profiles = {}
    visibility = spec.get("visibility", {})

    def line(key, points, kind="obs", width=1.55, view="front", topic=""):
        if kind.startswith("previous"):
            return
        topic = topic or str(key)
        points = np.asarray(points)
        pieces = np.split(points, np.flatnonzero(~np.isfinite(points).all(1)))
        for p in pieces:
            xy = " ".join(f"{x:.2f},{y:.2f}" for x, y in p if np.isfinite([x, y]).all())
            if xy:
                groups[view].setdefault((kind, topic), []).append(
                    f'<polyline points="{xy}" vector-effect="non-scaling-stroke" stroke-width="1.55" stroke-linejoin="round"><title>{escape(str(key))}</title></polyline>'
                )

    def draw_trace(label, rows, style):
        for group in np.split(
            np.asarray(rows),
            np.where(np.diff(np.asarray(rows)[:, 0]) > 1)[0] + 1
            if style != "obs"
            else [],
        ):
            for j in (1, 2):
                points = group[:, [0, j]] if label == "choker" else group[:, [j, 0]]
                line(label, points, style, 1.15)

    for k, guide in visibility.get("ears", {}).items():
        draw_trace(k + "Ear", guide["bands"], "obs")
    probes = recipe.get("verification", {}).get("probes", {})
    if "seal" in probes:
        line("Corners and center", probes["seal"])
    for item in probes.get("stripes", []):
        x = item["line"][0]
        for a, b in item["intervals"]:
            line("Dark pixels in column", [[x, a], [x, b]])
    for spec_ in (recipe.get("hair") or {}).get("ribbons", []):
        for trace in [spec_["trunk"], *spec_["branches"]]:
            for j in [1, 2]:
                line("Both hair edges", np.asarray(trace)[:, [j, 0]] * s + o, "obs layer")
    if "choker" in visibility:
        draw_trace("choker", visibility["choker"]["bands"], "obs")
    if "fringe" in visibility:
        draw_trace("fringe", visibility["fringe"], "obs")
    for k, c in recipe["silhouettes"].items():
        xy = (
            np.array(c["center"])
            + directions(np.array(c["rays"]), c["axes"]) * np.array(c["raw"])[:, None]
        ) * s + o
        xy[~np.array(c["valid"])] = np.nan
        line(k, xy)
    neck = spec.get("neck")
    for name in ["left", "right"] if neck else []:
        q = np.array(neck[name])
        h = np.arange(q[0, 1], q[-1, 1] + 1)
        visible = np.c_[np.interp(h, q[:, 1], q[:, 0]), h].astype(float)
        line("Neck-to-shoulder interpolation", visible, "hidden")
        for a, b in neck["hidden"]:
            visible[(h >= a) & (h <= b)] = np.nan
        line("Neck to shoulder", visible)
    for layer in recipe.get("parts", []):
        for part in layer["geometry"]:
            if "shell" in part:
                for k in ("outer", "inner"):
                    loop = np.array(part["shell"][k])
                    line(k, loop)
                    line("Attachment", [loop[-1], loop[0]], "hidden")
                    if part.get("mirror"):
                        mirror = loop.copy()
                        mirror[:, 0] = 2 * o[0] - loop[:, 0]
                        line(k, mirror, "hidden")
    for key, v in views.items():
        line("Profile", v["nose"], "obs", 0.36, key)
        for x, y in v.get("irisVisible", []):
            line(
                "Visible iris",
                [[x - 0.28, y], [x + 0.28, y]],
                "obs",
                0.4,
                key,
                topic="eye",
            )
        if "iris" in v and "irisVisible" not in v:
            x, y = v["iris"]
            line("Iris", [[x, y - 3], [x, y + 3]], "obs", 0.4, key)
    rest = decode(ROOT / "assets/base/high.glb")[0]["Skin"]
    entries = [("rest", (rest.p, rest.f), foundation(recipe["body"], 1), {})]
    for path in models:
        m, r = decode(path)
        if r["design"] != recipe["source"]:
            raise ValueError("Different reference drawing")
        source = r.get("silhouettes", {}).get("jaw")
        if source and (
            not np.allclose(source["origin"], o) or not np.isclose(source["scale"], s)
        ):
            raise ValueError("Front origin or scale changed")
        profiles[str(path)] = r
        entries.append(
            (str(path), (m["Skin"].p, m["Skin"].f), (m["Torso"].p, m["Torso"].f), m)
        )
    if preview or assembly is not None:
        from copy import deepcopy

        from tools.foundation.face_checks import bite, poses

        from .base import portrait
        from .body import attach

        if assembly is None:
            plan = deepcopy(recipe)
            model, rig = portrait(plan, "high")
            attach(model, rig, plan)
            if visibility or recipe.get("verification", {}).get("probes"):
                from .hair import plant
                from .wear import dress

                rig["profile"]["clearances"] = plan.get("clearances", [])
                plant(model, rig, plan.get("hair"))
                rig["profile"]["attachments"] = dress(model, plan, rig["profile"])
        else:
            model, rig = assembly
        t = model.meshes["Torso"]
        profiles["preview"] = rig["profile"]
        m = model.meshes
        entries.append(("preview", (m["Skin"].p, m["Skin"].f), (t.p, t.f), m))
    from tools.foundation.surface_review import (
        GRIDS,
        Review,
        cheek_turns,
        cheek_windows,
    )

    windows = [cheek_windows(parts["Skin"]) for _, _, _, parts in entries if parts]
    common = {}
    for label in ("left", "right"):
        if windows and all(label in w for w in windows):
            bounds = np.array([w[label] for w in windows])
            common[label] = np.r_[bounds[:, :2].max(0), bounds[:, 2:].min(0)].tolist()
    for idx, (name, skin, body, parts) in enumerate(entries):
        kind = "rest" if not idx else "fit" if idx == len(entries) - 1 else "previous"
        row = data[name] = {}
        y = np.arange(226.0, 418.0, 1)
        x = limits(skin, y, mandible(skin[0]))
        row["cheekReentryPx"] = []
        for j, sign in enumerate([-1, 1]):
            q = np.c_[x[:, j], y]
            line(name, q * s + o, kind, 1.35, topic="jaw")
            arc = q[(y >= 235) & (y <= 375)]
            # Outer sag against the chord envelope at every sample.
            from scipy.spatial import ConvexHull

            h = ConvexHull(arc)
            sag = 0.0
            for i, k in h.simplices:
                a, b = sorted([i, k])
                if b - a <= 1:
                    continue
                z = np.linspace(arc[a, 0], arc[b, 0], b - a + 1)
                sag = max(sag, float(np.max(sign * (z - arc[a : b + 1, 0]))))
            row["cheekReentryPx"].append(round(sag * s, 3))
        y = np.arange(398.0, 711.0, 1)
        x = limits(skin, y)
        torso = limits(body, y)
        both = np.where(np.isfinite(torso), torso, x)
        for j in (0, 1):
            line(name, np.c_[both[:, j], y] * s + o, kind, 1.35, topic="neck")
        if parts:
            from .section_fit import audit

            probes = recipe.get("verification", {}).get("probes")
            if probes:
                from .balance import inspect

                row["relationships"] = inspect(parts, profiles[name], chart, probes)
                row.update(row["relationships"]["metrics"])
                for probe in probes.get("stripes", []):
                    x = probe["line"][0]
                    for a, b in row["relationships"]["observed"][probe["id"]]:
                        line("Main stroke and branches", [[x, a], [x, b]], kind)
                if "seal" in probes:
                    from core.face.skindisk import loops

                    lip = parts["Contact"]
                    seal = max(
                        [lip.p[t] for t in loops(lip.f)],
                        key=lambda pts: pts[:, 2].mean(),
                    )
                    line("Lip contact line", seal[:, :2] * s + o, kind)

            if visibility:
                from .visibility import measure

                check = measure(parts, profiles[name], visibility)
                row["visibility"] = check
                row.update(check["metrics"])
                for k, trace in check["traces"].items():
                    if trace:
                        draw_trace(k, trace, kind)

            review = Review()
            review.add("common", "Skin", parts["Skin"])
            row["normalBounds"] = common
            for label, box in common.items():
                result = cheek_turns(
                    review.arrays["Skin_common_z"],
                    review.arrays["Skin_common_normal"],
                    box,
                    GRIDS["Skin"],
                )
                for sample in result["samples"]:
                    if sample.get("p95Deg") is not None:
                        row[f"{label}Normal{sample['axis']}{sample['radius']}Deg"] = (
                            sample["p95Deg"]
                        )
            for eye in ("IrisL", "IrisR"):
                if eye in parts and "Lashes" in parts:
                    x0, y0, z0 = parts[eye].p[0]
                    lash = parts["Lashes"].p
                    use = (abs(lash[:, 0] - x0) < 4) & (lash[:, 1] < y0)
                    if use.any():
                        row[eye + "ToLashDepth"] = float(np.median(lash[use, 2]) - z0)

            for k, measure in audit(parts, recipe["silhouettes"]).items():
                row[k + "MaxPx"] = round(measure["maxPx"], 3)
                for angle, v in measure.get("reentryPx", {}).items():
                    row["jaw" + angle + "ReentryPx"] = v
            row["bodyIntersections"] = intersections(*body)
            for region in ("upper", "handsAndHips", "below"):
                row[region + "CrossingCount"] = row["bodyIntersections"][region]
            if name == "preview":
                row["oralHits"] = len(bite(parts, rig["profile"])["hits"])
                row["skinFolds"] = sum(poses(parts["Skin"], rig["profile"]).values())
            for j, label in enumerate(["left", "right"] if neck else []):
                q = np.array(neck[label])
                seen = np.array(
                    [not any(a <= yy <= b for a, b in neck["hidden"]) for xx, yy in q]
                )
                xx, yy = q[seen].T
                curve = np.c_[both[:, j], y] * s + o
                curve = curve[np.isfinite(curve).all(1)]
                row[label + "NeckDistancePx"] = (
                    distance_to_line(q[seen], curve).round(2).tolist()
                )
                row[label + "NeckDxPx"] = (
                    (np.interp(yy, y * s + o[1], both[:, j] * s + o[0]) - xx)
                    .round(2)
                    .tolist()
                )
            for k in [
                "Bridge",
                "Webbing",
                "Temple",
                "Fringe",
                "Ears",
                "Lashes",
                "IrisL",
                "IrisR",
            ]:
                if k not in parts:
                    continue
                part = parts[k]
                # Connected components keep the headband and ear separate.
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components

                edges = part.f[:, [0, 1, 1, 2]].reshape(-1, 2)
                count, ids = connected_components(
                    coo_matrix(
                        (np.ones(len(edges)), edges.T), shape=(len(part.p),) * 2
                    ),
                    directed=False,
                )
                for j in range(count):
                    active = ids == j
                    cloud = part.p[active]
                    if len(cloud) < 30:
                        continue
                    lo, hi = cloud[:, 1].min(), cloud[:, 1].max()
                    yy = np.linspace(lo + 0.01, hi - 0.01, max(16, int(hi - lo)))
                    xx = limits((part.p, part.f[active[part.f[:, 0]]]), yy)
                    for col in xx.T:
                        line(k, np.c_[col, yy] * s + o, kind + " layer", 1.0)
        for key, v in views.items():
            levels, goal = calibrated(v, v["nose"]).T
            scale = v["pxPerUnit"]
            center = v["origin"]
            actual = profile(*skin, "nose", levels)
            row[key + "DxPx"] = ((actual - goal) * scale[0]).round(3).tolist()
            row[key + "RelativeToTipPx"] = (
                (((actual - goal) - (actual - goal)[np.argmax(goal)]) * scale[0])
                .round(3)
                .tolist()
            )
            yy = np.arange(258, 418)
            line(
                name,
                np.c_[profile(*skin, "nose", yy), yy] * scale + center,
                kind,
                0.31,
                key,
            )
            if parts:
                if "irisVisible" in v:
                    from .visibility import side_iris

                    check = side_iris(parts, v)
                    row[key + "IrisVisibility"] = check
                    row[key + "IrisMissingCount"] = len(check["missing"])
                    for item in check["missing"]:
                        x, y = item["xy"]
                        line(
                            "Front is " + item["assembled"],
                            [[x, y - 0.35], [x, y + 0.35]],
                            kind,
                            0.4,
                            key,
                            topic="eye",
                        )
                for k in ["IrisL", "IrisR", "Lashes"]:
                    p = parts[k].p
                    if k.startswith("Iris"):
                        u = p[0, 2] * scale[0] + center[0]
                        if "iris" in v:
                            row[k + "DxPx"] = round(float(u - v["iris"][0]), 3)
                        if "irisVisible" in v:
                            continue
                        line(
                            k,
                            [
                                [u, center[1] + scale[1] * p[0, 1] - 2],
                                [u, center[1] + scale[1] * p[0, 1] + 2],
                            ],
                            kind,
                            0.4,
                            key,
                        )
                    else:
                        for sign in [-1, 1]:
                            w = p[p[:, 0] * sign > 0]
                            bins = np.arange(243, 313, 1)
                            z = [
                                max(w[abs(w[:, 1] - b) < 1, 2], default=np.nan)
                                for b in bins
                            ]
                            line(k, np.c_[z, bins] * scale + center, kind, 0.27, key)
    folder.mkdir(exist_ok=True, parents=True)
    if len(entries) > 2:
        from .balance import changes

        row["whole"] = changes(entries[-2][-1], entries[-1][-1], folder / "changes.png")
    (folder / "projection-review.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    page = """<!doctype html><meta charset=utf-8><title>Projection and occlusion</title><style>
    body{margin:0;background:#f3f2ef;color:#193139;font:15px system-ui}main,header{max-width:1260px;margin:auto;padding:16px}
    header{position:sticky;top:0;background:#fff;z-index:2}label{padding:6px;display:inline-block;font-weight:600}
    section{display:grid;grid-template-columns:1.65fr 1fr;gap:16px}svg{background:white;display:block;width:100%}
    polyline{fill:none}h3{margin:15px 0 7px}p{line-height:1.7} .layer{opacity:.68} @media(max-width:740px){section{display:block}}
    </style><header><b>Projection and occlusion </b>"""
    for cls, color, label in [
        ("obs", "#008663", "Measured"),
        ("hidden", "#9e6900", "Estimated"),
        ("rest", "#5963bb", "Base mesh"),
        ("fit", "#e6321a", "Comparison"),
        ("layer", "#555", "Hair, clothing and accessories"),
    ]:
        checked = "" if cls in ("layer", "rest", "hidden") else "checked"
        page += (
            f"<style>.{cls}{{stroke:{color}}} body.no-{cls} .{cls}{{display:none}}</style>"
            if cls != "layer"
            else "<style>body.no-layer .layer{display:none}</style>"
        )
        picker = (
            f'<input type="color" value="{color}" aria-label="{label} color">'
            if cls != "layer"
            else ""
        )
        attr = f'data-layer="{cls}"' if picker else ""
        page += f"""<label {attr} style="color:{color}"><input type="checkbox" {checked} onchange="document.body.classList.toggle('no-{cls}',!this.checked)">{label}{picker}</label>"""
    page += Path(__file__).with_name("projection-tools.html").read_text(encoding="utf8")
    page += "</header><main><p>Shape pending review. Decide whether each trace follows skin or an occluding ear or lock. Show the base and hidden lines as needed. Check the neck joint and garment thickness separately.</p>"

    page += "<p>Double-click to zoom, drag to pan or use Shift + wheel to zoom. Grid units are reference pixels. Vertical lines cross dark columns at the inner eye. The mouth line marks contact.</p>"
    page += '<svg width="0" height="0" style="position:absolute"><defs><pattern id="ticks" patternUnits="userSpaceOnUse" width="10" height="10"><path id="rule" stroke="#2b526a" opacity=".62" fill="none"/></pattern>'
    page += f'<image id="frontSource" width="{wh[0]}" height="{wh[1]}" href="{image}"/>'
    if sheet:
        page += (
            f'<image id="sideSource" width="{sw[0]}" height="{sw[1]}" href="{sheet}"/>'
        )
    layers = {}
    for key, items in groups.items():
        layers[key] = []
        for i, ((kind, topic), paths) in enumerate(items.items()):
            page += f'<g id="lines-{key}-{i}">{"".join(paths)}</g>'
            layers[key].append(
                (topic, f'<use class="{kind}" href="#lines-{key}-{i}"/>')
            )
    page += "</defs></svg>"

    def panel(label, box, key="front", topics=None):
        selected = "".join(
            mark for topic, mark in layers[key] if not topics or topic in topics
        )
        w, h = wh if key == "front" else sw
        source = "frontSource" if key == "front" else "sideSource"
        return f'<div><h3>{escape(label)} </h3><svg class="scope" viewBox="{box}"><use class="picture" href="#{source}"/><rect class="grid" width="{w}" height="{h}" fill="url(#ticks)"/><g class="paths">{selected}</g></svg></div>'

    page += (
        "<section><div>"
        + panel("Front, skin and occluders", f"0 0 {wh[0]} {wh[1]}")
        + panel(
            "Neck and shoulders",
            f"{o[0] - 280 * s} {o[1] + 382 * s} {560 * s} {190 * s}",
            topics={"neck", "Neck to shoulder", "Neck-to-shoulder interpolation", "left", "right"},
        )
        + "</div><div>"
    )
    page += panel(
        "Cheek to chin",
        f"{o[0] - 170 * s} {o[1] + 237 * s} {340 * s} {195 * s}",
        topics={"jaw"},
    )
    for k, guide in visibility.get("ears", {}).items():
        y, x, z = np.array(guide["bands"]).T
        w, h = x.min() - 14, y.min() - 14
        page += panel(
            ("Screen left" if k == "left" else "Screen right") + " ear, visible region",
            f"{w} {h} {z.max() - w + 14} {y.max() - h + 14}",
            topics={k + "Ear"},
        )
    if "choker" in visibility:
        x, y, z = np.array(visibility["choker"]["bands"]).T
        page += panel(
            "Neck band edges excluding hardware and crossed ties",
            f"{x.min() - 15} {y.min() - 14} {np.ptp(x) + 30} {z.max() - y.min() + 28}",
            topics={"choker"},
        )
    for key, view in views.items():
        title = "Side, fit" if key == "side" else "Opposite side, check only"
        u, v = view["origin"]
        dx, dy = view["pxPerUnit"]
        page += panel(title, f"{u + 127 * dx - 36} {v + 236 * dy} 72 {203 * dy}", key)
        if "irisVisible" in view:
            x, y = np.mean(view["irisVisible"], axis=0)
            page += panel(
                title + " iris exposure", f"{x - 10} {y - 8} 20 16", key, topics={"eye"}
            )
            if key + "IrisVisibility" in row:
                probe = row[key + "IrisVisibility"]
                page += f"<p>Horizontal ticks mark reference visibility. Vertical ticks mark currently hidden samples. Of {probe['tested']} samples, {len(probe['missing'])} are hidden.</p>"
    page += "</div></section>"
    if "check" in views:
        page += compare_profiles(side, folder)
    if (folder / "review-plan.json").is_file():
        plan = json.loads((folder / "review-plan.json").read_bytes())
        page += '<p><a href="review-plan.md">Initial decisions and controls</a> <a href="preflight.md">Missed details</a></p>'
        for item in plan["observations"]:
            if item["state"] != "unresolved" or not item.get("points"):
                continue
            xy = np.asarray(item["points"])
            start = xy.min(0) - 16
            size = np.ptp(xy, axis=0) + 32
            page += (
                "<details><summary>Zoom "
                + escape(item["feature"])
                + "</summary><p>"
                + escape(item["reason"])
                + "</p>"
            )
            page += (
                panel(item["area"], " ".join(map(str, [*start, *size]))) + "</details>"
            )
    page += "<details><summary>Separate report on changes and measurements</summary>" + "".join(
        f"<p>{escape(k)}</p>" for k in data
    )
    if row.get("whole"):
        page += '<h3>Where the model changed</h3><p>Orange marks removed silhouette, blue marks additions, purple marks a new frontmost part and teal marks depth changes over 0.5 drawing units on the same part. Gray indicates no detected change. Sampling steps are 2 units for front, oblique, profile and rear views and 5 for full body. Color changes are excluded.</p><a href="changes.png"><img alt="Change locations" style="width:100%" src="changes.png"></a>'
    diff = comparison(data)
    if visibility:
        page += "<h3>Occlusion comparison</h3><p>Green marks the observation window and red the frontmost visible region. Area counts excess or missing ear pixels or exposed scalp in the fringe. Step is the second difference of hair radius. Dip measures inward cheek depth from a chord about 20 units long. ToLashDepth measures depth from iris center to the upper lash at the same horizontal position. Inspect increases with eyes open and closed. Distances use model drawing units. Check highlights and color transitions separately.</p>"
        for name, record in data.items():
            if "visibility" in record:
                flags = record["visibility"]["review"]
                page += f"<p>{escape(name)} Check {escape(' / '.join(flags)) if flags else 'No measured limits exceeded. Visual review pending.'}</p>"
    if diff:
        page += "<h3>Changes under identical measurements</h3><p>Px  gives the maximum reference difference. Deg is the 95th percentile of cheek normal variation in the common region. Inspect changes in normals. Horizontal neck errors grow on shallow slopes. Check distance to the line as well.</p>"
        page += "<table cellpadding=5><tr><th>Item</th><th>Previous</th><th>Current</th><th>Change</th></tr>"
        for k, a, b, label in diff:
            page += f"<tr><td>{escape(k)}</td><td>{a:.3f}</td><td>{b:.3f}</td><td>{label}</td></tr>"
        page += "</table>"
    page += "</details>"
    flags = [k for k, a, b, label in diff if label == "Worse"]
    for key in views:
        if row.get(key + "IrisMissingCount"):
            flags.append(key + ".irisVisibility")
    flags.extend("missing." + k for k in row.get("whole", {}).get("missingParts", []))
    flags.extend(row.get("visibility", {}).get("review", []))
    flags.extend(row.get("relationships", {}).get("review", []))
    # Prior questions stay in review-plan.json. They are not new measurements.
    if preview or assembly is not None:
        hits = row["bodyIntersections"]
        for k, count in (
            ("upper", hits["upper"]),
            ("handsAndHips", hits["handsAndHips"]),
            ("skinFolds", row["skinFolds"]),
            ("oralHits", row["oralHits"]),
        ):
            if count:
                flags.append(k)
    if flags:
        summary = (
            '<details style="background:#ffe1d8;padding:12px"><summary><b>Projection check</b> Show measurement differences and pending checks</summary>'
            + escape(" / ".join(flags))
            + "</details>"
        )
        page = page.replace("<main>", "<main>" + summary, 1)
    page += """<script>document.body.classList.add('no-layer','no-rest','no-hidden')</script></main>"""
    (folder / "projection.html").write_text(page, encoding="utf8")
    if len(entries) > 1:
        gate = {
            "status": "review" if flags else "pending",
            "review": flags,
            "comparisons": diff,
        }
        (folder / "review-status.json").write_text(
            json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf8"
        )
        if flags:
            print("REVIEW  " + ", ".join(flags), flush=True)
            if preview:
                raise ValueError("Hold for review before export: " + ", ".join(flags))
        return gate


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("front", type=Path)
    arg.add_argument("recipe", type=Path)
    arg.add_argument("models", type=Path, nargs="*")
    arg.add_argument(
        "--preview",
        action="store_true",
        help="verify the design including registered occluders before creating the GLB",
    )
    arg.add_argument("--out", type=Path, required=True)
    args = arg.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write_board(
        args.front,
        json.loads(args.recipe.read_bytes()),
        args.out,
        args.models,
        args.preview,
    )
