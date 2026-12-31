"""Compare corresponding hinges and in-plane stretches, invariant to arm rotation."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.asset import Asset
from core.fair import shared_edges
from core.mesh import BASIS, unit

from .body import ROOT, neck, refine


def bends(p, index):
    i, j, k, l = index
    e = unit(p[j] - p[i])
    a = unit(np.cross(e, p[k] - p[i]))
    b = unit(np.cross(p[l] - p[i], e))
    return np.arctan2((np.cross(a, b) * e).sum(1), (a * b).sum(1))


def self_hits(p, f):
    """Nonincident edge/triangle crossings, excluding near-endpoint hits."""
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    from core.face.contact import edges

    e = edges(f)
    scene = EmbreeScene()
    _surface = TriangleMesh(scene, p.astype("f"), f.astype("i"))
    a, b = p[e].transpose(1, 0, 2)
    v = b - a
    hit = scene.run((a + 0.001 * v).astype("f"), v.astype("f"), output=1)
    t = hit["tfar"]
    idx = hit["primID"]
    ok = (idx >= 0) & (t > 0) & (t < 0.998)
    i = np.flatnonzero(ok)
    incident = (f[idx[i], :, None] == e[i, None, :]).any((1, 2))
    return (a + t[:, None].clip(0, 1) * v)[i[~incident]]


def intersections(p, f):
    hits = self_hits(p, f)
    return {
        "upper": int((hits[:, 1] < 940).sum()),
        "handsAndHips": int(((hits[:, 1] >= 940) & (hits[:, 1] < 1600)).sum()),
        "below": int((hits[:, 1] >= 1600).sum()),
        "samples": hits[:12].round(3).tolist(),
    }


def compare(rest, p, f):
    if rest.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Need finite corresponding vertices")
    index = shared_edges(f, len(p))
    i, j = index[:2]
    angle = bends(p, index) - bends(rest, index)
    bend = abs(np.degrees(np.arctan2(np.sin(angle), np.cos(angle))))
    length = np.linalg.norm(rest[i] - rest[j], axis=1)
    ratio = np.linalg.norm(p[i] - p[j], axis=1) / np.maximum(length, 1e-9)
    x, y, z = ((rest[i] + rest[j]) / 2).T
    x = abs(x)
    masks = {
        "neck": (y < 550) & (x < 72),
        "collar": (y < 619) & (x >= 72) & (x < 153) & (z > 0),
        "shoulder": (y < 620) & (x >= 153),
        "axilla": (y >= 620) & (y < 708) & (x > 110) & (x < 210),
        "arm": (y >= 620) & (y < 900) & (x >= 210),
        "chest": (y >= 619) & (y < 800) & (x <= 145) & (z > 0),
        "abdomen": (y >= 800) & (y < 1000) & (x <= 145) & (z > 0),
        "back": (y >= 550) & (y < 900) & (x < 145) & (z <= 0),
        "lower": (y >= 1000),
    }
    result = {}
    for key, mask in masks.items():
        ids = np.flatnonzero(mask & (length > 1e-5))
        if not len(ids):
            continue
        peak = ids[bend[ids].argmax()]
        result[key] = {
            "edges": len(ids),
            "bendP95": round(float(np.percentile(bend[ids], 95)), 3),
            "peakDeg": round(float(bend[peak]), 3),
            "peakXYZ": ((p[i[peak]] + p[j[peak]]) / 2).round(2).tolist(),
            "stretchP01P99": np.percentile(ratio[ids], [1, 99]).round(4).tolist(),
            "over30": int((bend[ids] > 30).sum()),
        }
    return result


@lru_cache(None)
def foundation(source, level, height=478.0, width=0.0, depth=0.0):
    d = np.load(ROOT / "assets/body" / f"GEO-body_{source}.npz")
    p, f, b, cut = neck(d["p"], d["f"], d["center"][0, 1])
    center = (p[b].min(0) + p[b].max(0)) / 2
    scale = 1720 / (cut - p[:, 1].min())
    p = (p - center) * [scale, -scale, scale]
    p[:, 1] += 478
    if level == 2:
        from core.mesh import smooth

        support = p.copy()
        support[:, [0, 2]] *= 1 + smooth(570, 478, p[:, 1])[:, None] * (
            np.array([width, depth]) * 1.08 / np.ptp(p[b], axis=0)[[0, 2]] - 1
        )
        support, _ = refine(support, f)
    if level:
        p, f = refine(p, f)
    if level == 2:
        p, f = refine(
            p, f, (abs(support[:, 0]) > 100) & (support[:, 1] + height - 478 < 702)
        )
    return p, f


def archive(root, folder):
    rows = []
    seen = {}
    counts = {}
    for path in sorted(root.glob("*/model.glb")):
        item = {"path": str(path)}
        rows.append(item)
        asset = Asset(path)
        rig = asset.doc["extras"]["portrait"]
        meta = rig.get("body")
        if not meta:
            item["skip"] = "no registered body"
            continue
        attrs = next(m for m in asset.doc["meshes"] if m["name"] == "Torso")[
            "primitives"
        ][0]
        p = (
            asset.array(attrs["attributes"]["POSITION"]) * BASIS / rig["scale"]
            + rig["origin"]
        )
        f = asset.array(attrs["indices"]).reshape(-1, 3)
        source = meta["source"]
        item.update(source=source, vertices=len(p), drawing=rig.get("design"))
        for level in range(3):
            if level == 2:
                skin = next(m for m in asset.doc["meshes"] if m["name"] == "Skin")[
                    "primitives"
                ][0]
                u = (
                    asset.array(skin["attributes"]["POSITION"])[meta["join"][0]]
                    * BASIS
                    / rig["scale"]
                    + rig["origin"]
                )
                base, tri = foundation(
                    source,
                    level,
                    round(float(u[:, 1].mean() + 34), 4),
                    *np.ptp(u, axis=0)[[0, 2]].round(4),
                )
            else:
                base, tri = foundation(source, level)
            if np.array_equal(f[: len(tri)], tri):
                break
        else:
            item["skip"] = "topology mismatch"
            continue
        fitted = p[: len(base)]
        digest = hashlib.sha256(fitted.tobytes()).hexdigest()
        item.update(level=level, bodyID=digest)
        if digest not in seen:
            seen[digest] = compare(base, fitted, tri)
            counts[digest] = intersections(fitted, tri)
        item["zones"] = seen[digest]
        item["crossings"] = counts[digest]
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "history.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    keys = [
        "neck",
        "collar",
        "shoulder",
        "axilla",
        "arm",
        "chest",
        "abdomen",
        "back",
        "lower",
    ]
    lines = [
        "# Base mesh comparison",
        "",
        "Change in dihedral angles between adjacent triangles. Each cell gives the 95th percentile and maximum absolute change in degrees. Identical IDs share the same body. Compare only within a resolution.",
        "",
        "|Output|Base mesh|Resolution|ID|" + "|".join(keys) + "|",
        "|---|---|---|---|" + "---|" * len(keys),
    ]
    for item in rows:
        name = Path(item["path"]).parent.name
        if "skip" in item:
            lines.append(f"|{name}|{item['skip']}|")
            continue
        z = item["zones"]
        vals = [
            f"{z[k]['bendP95']:.1f} / {z[k]['peakDeg']:.1f}" if k in z else "—"
            for k in keys
        ]
        lines.append(
            f"|{name}|{item['source']}|{item['level']}|{item['bodyID'][:8]}|"
            + "|".join(vals)
            + "|"
        )
    lines += [
        "",
        "## Potential intersections between edges and faces with no shared vertex",
        "",
        "Each shape appears once. Upper body covers heights below 940, hands and hips cover 940 to 1600 exclusive, and the lower region includes inherited foot intersections. Counts refer to edges. Several can belong to one defect.",
        "",
        "|ID|Upper body|Hands and hips|Lower body|",
        "|---|---|---|---|",
    ]
    for key, hit in counts.items():
        lines.append(f"|{key[:8]}|{hit['upper']}|{hit['handsAndHips']}|{hit['below']}|")
    (folder / "history.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(len(rows), len(seen), [i["path"] for i in rows if "skip" in i])


def replay(recipe):
    """Cumulative legacy ablation and current fit on one mounted high mesh."""
    from .base import portrait
    from .body import prepared
    from .fitting import legacy_body, pose_body

    model, _ = portrait(recipe, "high")
    rest, f, *_ = prepared(model, recipe)
    full = recipe.get("proportions", {})
    arcs = recipe.get("silhouettes", {})
    entries = {}
    plan = {}
    for name, fields in [
        ("rest", ()),
        ("turn", ("armTurn", "shoulderPivot")),
        ("width", ("torso",)),
        ("shoulder", ("shoulder",)),
        ("depth", ("chest",)),
        ("arm", ("arm",)),
        ("outline", ()),
        ("current", ()),
    ]:
        if fields and fields[0] not in full:
            continue
        if name == "outline" and not {"left", "right"} & arcs.keys():
            continue
        plan.update({k: full[k] for k in fields if k in full})
        q = rest.copy()
        if name == "current":
            pose_body(q, f, full, arcs)
        elif name != "rest":
            legacy_body(q, f, plan, arcs if name == "outline" else {})
        entries[name] = {"zones": compare(rest, q, f), "hits": intersections(q, f)}
    return entries


def review_runs(paths, folder, chart=None):
    """Re-measure assembled GLBs with one registration, or replay old recipes."""
    from tools.foundation.face_checks import decode

    from .section_fit import audit

    rows = {}
    reference = json.loads(chart.read_bytes()) if chart else None
    for path in paths:
        recipe = json.loads((path / "recipe.json").read_bytes())
        if reference is None:
            if recipe["body"] == "asuka_cc0":
                raise ValueError("No historical fitter for asuka_cc0. Use --chart.")
            rows[str(path)] = replay(recipe)
        else:
            if not reference.get("source") or reference["source"] != recipe.get(
                "source"
            ):
                raise ValueError(f"Different registration: {path}")
            meshes, _ = decode(path / "model.glb")
            t = meshes["Torso"]
            samples = {}
            rows[str(path)] = {
                "chart": str(chart),
                "errors": audit(meshes, reference["silhouettes"], samples),
                "hits": intersections(t.p, t.f),
                "samples": samples,
            }
    folder.mkdir(parents=True, exist_ok=False)
    name = "projection.json" if chart else "stages.json"
    (folder / name).write_text(
        json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--stages", action="store_true", help="replay legacy output directories"
    )
    choice.add_argument(
        "--chart", type=Path, help="apply one recipe.json to all output directories"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.chart or args.stages:
        review_runs(args.paths, args.out, args.chart)
    elif len(args.paths) == 1:
        archive(args.paths[0], args.out)
    else:
        parser.error("archive takes a single root directory")
