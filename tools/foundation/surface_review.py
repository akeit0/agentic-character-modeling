"""Neutral, unpainted surfaces. All coordinates are in the 138-unit eye/chin frame."""

import hashlib
import json

if __name__ == "__main__":
    import sys
    from pathlib import Path

    project = Path(__file__).resolve().parents[2] / "research/character-creation"
    if project.is_dir():
        sys.path.insert(0, str(project))

import numpy as np
from PIL import Image, ImageDraw

from core.asset import Asset
from core.face.silhouette import Surface, sections
from core.mesh import BASIS, normals, unit

# Front sampling grid, retained in drawing units even when source resolution changes.
GRIDS = {"Skin": (-160, 180, 320, 280, 1), "Torso": (-360, 416, 360, 260, 2)}


def normal_difference(mesh, stored, seam=()):
    n = normals(mesh.p, mesh.f)
    length = np.linalg.norm(stored, axis=1)
    if not np.isfinite(length).all() or (length == 0).any():
        raise ValueError("Invalid stored surface normal")
    angle = np.degrees(np.arccos(np.clip((n * unit(stored)).sum(1), -1, 1)))
    joint = np.zeros(len(n), bool)
    joint[list(seam)] = True
    out = {}
    for name, use in (("surface", ~joint), ("join", joint)):
        if not use.any():
            continue
        i = int(np.where(use, angle, -1).argmax())
        out[name] = dict(
            count=int(use.sum()),
            maxDeg=float(angle[i]),
            p99Deg=float(np.percentile(angle[use], 99)),
            at=mesh.p[i].tolist(),
        )
    return out


def camera(scene, n, f, grid, yaw):
    x0, y0, width, height, step = grid
    y, x = np.mgrid[:height, :width]
    a = np.deg2rad(yaw)
    # Turn around the face, not around the forward tip of the nose.
    center = 80 if step == 1 else 0
    rays = scene.rays(x0 + x * step - center * np.sin(a), y0 + y * step, yaw)
    hits = scene.scene.run(*rays, query="INTERSECT", output=1)
    mask = hits["geomID"] == 0
    u, v = hits["u"][mask], hits["v"][mask]
    tri = f[hits["primID"][mask]]
    g = unit(np.einsum("ij,ijk->ik", np.c_[1 - u - v, u, v], n[tri]))
    c, s = np.cos(a), np.sin(a)
    view = np.array([[c, 0, s], [0, -1, 0], [-s, 0, c]])
    vectors = np.full((len(mask), 3), np.nan)
    vectors[mask] = g @ view
    return vectors.reshape(height, width, 3)


def swatch(n, light=None):
    ok = np.isfinite(n).all(2)
    rgb = np.full(n.shape, [242, 242, 238], dtype=np.uint8)
    if light is None:
        rgb[ok] = np.clip(127.5 + 127.5 * n[ok], 0, 255)
    else:
        tone = 0.25 + 0.74 * np.maximum(0, n[ok] @ unit(np.asarray(light)))
        rgb[ok] = tone[:, None] * [242, 229, 213]
    return Image.fromarray(rgb)


def profile(mesh, scene):
    # Keep all rows and both sides. A visible maximum can switch features.
    levels = np.arange(280, 419)
    x = np.array([-30, 0, 30])
    z = scene.hit(x[None, :], levels[:, None])
    rows = []
    for y, line, cut in zip(levels, z, sections(mesh, levels), strict=True):
        peak = cut[np.argmax(cut[:, 2])] if len(cut) else None
        rows.append(
            [
                int(y),
                *[round(float(v), 4) if np.isfinite(v) else None for v in line],
                *([None, None] if peak is None else peak[[0, 2]].round(4).tolist()),
            ]
        )
    return dict(
        columns=["y", "zLeft30", "zCenter", "zRight30", "peakX", "peakZ"], rows=rows
    )


def cheek_windows(mesh):
    """Use the aperture and lip boundaries of this asset, in camera space."""
    from core.face.skindisk import loops

    rings = [mesh.p[q] for q in loops(mesh.f)]
    lips = [
        p
        for p in rings
        if p[:, 0].min() < 0 < p[:, 0].max()
        and p[:, 2].min() > 0
        and p[:, 1].max() < 418
    ]
    if len(lips) != 1:
        return {}
    bottom = int(np.floor(lips[0][:, 1].min())) - 1
    boxes = {}
    for side, sign in [("left", -1), ("right", 1)]:
        rims = [
            p for p in rings if (p[:, 0] * sign > 0).all() and p[:, 1].max() < bottom
        ]
        if len(rims) != 1:
            continue
        x, y, _ = rims[0].T
        boxes[side] = [
            int(np.ceil(x.min())),
            int(np.ceil(y.max())) + 1,
            int(np.floor(x.max())),
            bottom,
        ]
    return boxes


def cheek_turns(depth, normal, box, grid):
    """Across a chord, report changes of normal and signed departure in depth."""
    left, top, right, bottom = box
    x0, y0, w, h, step = grid
    result = {"bounds": box, "samples": []}
    for radius in (4, 10):
        y, x = np.mgrid[
            max(radius, top - y0 + radius) : min(h - radius, bottom - y0 - radius + 1),
            max(radius, left - x0 + radius) : min(w - radius, right - x0 - radius + 1),
        ]
        for axis, dx, dy in [("x", radius, 0), ("y", 0, radius)]:
            a, b = (y - dy, x - dx), (y + dy, x + dx)
            valid = (
                (normal[a][..., 2] > 0)
                & (normal[b][..., 2] > 0)
                & (normal[y, x, 2] > 0)
            )
            sag = depth[y, x] - (depth[a] + depth[b]) / 2
            angle = np.degrees(
                np.arccos(np.clip(np.sum(normal[a] * normal[b], axis=-1), -1, 1))
            )
            valid &= np.isfinite(angle) & np.isfinite(sag)
            row = {
                "axis": axis,
                "radius": radius,
                "valid": int(valid.sum()),
                "total": int(valid.size),
            }
            result["samples"].append(row)
            if valid.any():
                turns = angle[valid]
                j = turns.argmax()
                row.update(
                    p95Deg=round(float(np.percentile(turns, 95)), 3),
                    maxDeg=round(float(turns[j]), 3),
                    peakXY=[int(x[valid][j] + x0), int(y[valid][j] + y0)],
                    sagRange=[round(float(f(sag[valid])), 4) for f in [np.min, np.max]],
                )
    return result


class Review:
    def __init__(self):
        self.panels = []
        self.arrays = {}
        self.rows = {}
        self.reference = {}

    def add(self, stage, part, mesh, stored=None, seam=()):
        grid = GRIDS[part]
        x, y, w, h, step = grid
        key = part + "_" + stage
        scene = Surface([mesh])
        n = normals(mesh.p, mesh.f)
        front = camera(scene, n, mesh.f, grid, 0)
        depth = scene.hit(x + step * np.arange(w), y + step * np.arange(h)[:, None])
        self.arrays[key + "_z"] = depth
        self.arrays[key + "_normal"] = front.astype("f")
        stats = dict(
            gridXYWidthHeightStep=grid, hitPixels=int(np.isfinite(depth).sum())
        )
        if part == "Skin":
            stats["cheeks"] = {
                side: cheek_turns(depth, front, box, grid)
                for side, box in cheek_windows(mesh).items()
            }
            stats["horizontal"] = profile(mesh, scene)
            reference = self.reference.setdefault(part, stats["horizontal"]["rows"])
            stats["newForwardFlanks"] = forward_flanks(
                reference, stats["horizontal"]["rows"]
            )
        if stored is not None:
            stats["normalDifference"] = normal_difference(mesh, stored, seam)
        self.rows[key] = stats
        tiles = [
            swatch(front),
            swatch(front, [-1, 0.35, 0.48]),
            swatch(front, [1, 0.35, 0.48]),
        ]
        for yaw in (-45, 45):
            tiles.append(swatch(camera(scene, n, mesh.f, grid, yaw)))
        self.panels.append((key, tiles))

    def read(self, path, stage="export", *, skin_only=False):
        from tools.foundation.face_checks import decode

        parts, rig = decode(path)
        asset = Asset(path)
        entries = {m["name"]: m["primitives"][0] for m in asset.doc["meshes"]}
        for i, part in enumerate(GRIDS):
            if part not in parts or (skin_only and part != "Skin"):
                continue
            seam = rig.get("body", {}).get("join", [[], []])[i]
            stored = asset.attribute(entries[part]["attributes"]["NORMAL"]) * BASIS
            self.add(stage, part, parts[part], stored, seam)
            self.rows[part + "_" + stage].update(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                mmPerUnit=rig["scale"] * 1000,
            )
        return parts, rig

    def save(self, folder):
        width = max(tiles[0].width for _, tiles in self.panels)
        height = sum(tiles[0].height + 23 for _, tiles in self.panels)
        image = Image.new("RGB", (5 * width, height), "#f2f2ee")
        draw = ImageDraw.Draw(image)
        y = 0
        for key, tiles in self.panels:
            for i, (tile, mode) in enumerate(
                zip(
                    tiles,
                    ["normal", "light L", "light R", "normal -45", "normal +45"],
                    strict=True,
                )
            ):
                draw.text(
                    (i * width + 8, y + 4), key + "   /   " + mode, fill="#283649"
                )
                image.paste(tile, (i * width + (width - tile.width) // 2, y + 23))
            y += tiles[0].height + 23
        image.save(folder / "surfaces.png")
        # One camera and identical lighting for every cheek, including the
        # foundation. The reference grid is independent of aperture sizes.
        keys = [k for k in self.rows if k.startswith("Skin_")]
        if keys:
            panel = Image.new("RGB", (3 * 256, 160 * len(keys)), "#f2f2ee")
            draw = ImageDraw.Draw(panel)
            for i, k in enumerate(keys):
                n = self.arrays[k + "_normal"][75:213, 32:288]
                for j, light in enumerate((None, [-1, 0.35, 0.48], [1, 0.35, 0.48])):
                    draw.text(
                        (256 * j + 7, 160 * i + 4),
                        k[5:] + "   /   " + ("normal", "light L", "light R")[j],
                        fill="#283649",
                    )
                    panel.paste(swatch(n, light), (256 * j, 160 * i + 22))
            panel.save(folder / "cheeks.png")
        np.savez_compressed(folder / "surfaces.npz", **self.arrays)
        (folder / "surfaces.json").write_text(
            json.dumps(self.rows, indent=2, allow_nan=False), encoding="utf8"
        )
        summarize(folder)
        return dict(
            report="surfaces.json", visualReview="pending", stages=list(self.rows)
        )


def summarize(folder):
    """Expose local losses and missing evidence even when geometry checks pass."""
    data = json.loads((folder / "surfaces.json").read_bytes())
    lines = [
        "# Shape pending review",
        "",
        "[Normals and raking light by stage](surfaces.png)  /  [Sections and normal differences](surfaces.json)",
        "",
    ]
    if (folder / "preflight.md").is_file():
        lines += ["[Unresolved reference issues and checks](preflight.md)", ""]
    if (folder / "cheeks.png").is_file():
        lines += ["[Cheek close-ups](cheeks.png)", ""]
    for key, item in data.items():
        if "input" in item:
            lines += [f"- {key} `{item['input']}`"]
    lines.append("")
    path = folder / "front-residuals.json"

    def fmt(v):
        return "Missing" if v is None else f"{v:+.3f}"

    if path.is_file():
        lines += [
            "## Location of largest frontal error",
            "",
            "[All samples](front-residuals.json) In reference pixels, positive outward. Check each column even when errors cancel.",
            "",
            "|Region|Used / total|Reference location|Design − reference|Mesh − design|Mesh − reference|",
            "|---|---|---|---|---|---|",
        ]
        for name, entry in json.loads(path.read_bytes())["arcs"].items():
            rows = entry["rows"]
            ok = [r for r in rows if r[-1] is not None]
            if not ok:
                lines.append(f"|{name}|0 / {len(rows)}|Missing|Missing|Missing|Missing|")
                continue
            peak = max(ok, key=lambda r: abs(r[-1]))
            at = peak[1] or "Origin missing"
            lines.append(
                f"|{name}|{len(ok)} / {len(rows)}|{at}|{fmt(peak[-3])}|{fmt(peak[-2])}|{fmt(peak[-1])}|"
            )
        lines.append("")
    torso = data.get("Torso_fit", {})
    if "zones" in torso:
        lines += [
            "## Body deformation",
            "",
            "Change in adjacent face angles and edge length ratios from base. Pure shoulder rotation gives zero angle change. Positions use deformed drawing coordinates.",
            "",
            "|Region|95 percentile|Maximum|Location|Edge ratio 1st–99th percentiles|",
            "|---|---|---|---|---|",
        ]
        for k, row in torso["zones"].items():
            lines.append(
                f"|{k}|{row['bendP95']}°|{row['peakDeg']}°|{row['peakXYZ']}|{row['stretchP01P99']}|"
            )
        lines += [
            "",
            "Possible intersections between edges and faces without shared vertices, ordered by upper body, hands and waist, lower body. Tangencies and small overlaps may escape detection.",
            "",
        ]
        for stage in ("Torso_base", "Torso_fit"):
            h = data[stage]["crossings"]
            lines.append(
                f"- {stage} {h['upper']} / {h['handsAndHips']} / {h['below']}"
            )
        lines.append("")
    lines += [
        "## Depth order and normals",
        "",
        "New samples 30 units either side leading the midline relative to initial skin. Peaks use drawing coordinates. Candidates include openings, occlusion and intentional forms. Stored normal differences exclude the shared neck loop.",
        "",
        "|Stage|New leading samples|Peak location and midline offset|Maximum stored normal error|",
        "|---|---|---|---|",
    ]
    for key, item in data.items():
        changes = item.get("newForwardFlanks")
        n = item.get("normalDifference", {}).get("surface")
        error = f"{n['maxDeg']:.5f}°" if n else "Unmeasured"
        at = "—"
        if changes:
            p = max(changes, key=lambda v: v["after"])
            at = f"({p['x']}, {p['y']}) {fmt(p['after'])}"
        count = len(changes) if changes is not None else "Out of scope"
        lines.append(f"|{key}|{count}|{at}|{error}|")
    lines += [
        "",
        "## Cheek normal variation",
        "",
        "From each lower eye to upper mouth, in screen coordinates. Values are 95th percentile angles in degrees between normals at chord ends. See cheeks in surfaces.json for coordinates, peak angle, chord depth and valid count. Compare matching regions when ranges differ.",
        "",
        "|Stage|Side|Horizontal ±4|Vertical ±4|Horizontal ±10|Vertical ±10|",
        "|---|---|---|---|---|---|",
    ]
    for key, item in data.items():
        for side, entry in item.get("cheeks", {}).items():
            cells = [str(row.get("p95Deg", "Missing")) for row in entry["samples"]]
            lines.append("|" + "|".join([key, side, *cells]) + "|")
    lines += [
        "",
        "Matching normals can hide relief. Check frontal inner lines, bare and clothed views, reserved angles and moving contacts separately.",
    ]
    (folder / "review-needed.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def compare(paths, folder, foundation=None):
    """Compare archived outputs without modifying their directories."""
    review = Review()
    reference = None
    if foundation is not None:
        review.read(foundation, "base", skin_only=True)
        review.rows["Skin_base"]["input"] = str(foundation)
    for i, path in enumerate(paths):
        stage = f"v{i + 1}"
        _, rig = review.read(path, stage, skin_only=foundation is not None)
        key = "Skin_" + stage
        identity = rig.get("design")
        review.rows[key]["input"] = str(path)
        review.rows[key]["source"] = identity
        if i == 0:
            reference = identity
        elif reference != identity:
            raise ValueError("Different sources. Compare one registration at a time.")
    folder.mkdir(parents=True, exist_ok=False)
    review.save(folder)


def forward_flanks(before, after):
    """Flag sign changes, not anatomical defects. Missing samples never vote."""
    changes = []
    for old, new in zip(before, after, strict=True):
        if old[0] != new[0]:
            raise ValueError("Mismatched section heights")
        for j, x in ((1, -30), (3, 30)):
            if None in (old[j], old[2], new[j], new[2]):
                continue
            if old[j] <= old[2] and new[j] > new[2]:
                changes.append(
                    {
                        "x": x,
                        "y": new[0],
                        "before": round(old[j] - old[2], 4),
                        "after": round(new[j] - new[2], 4),
                    }
                )
    return changes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument(
        "--foundation",
        type=Path,
        help="Compare skin only, relative to this calibrated base GLB",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    compare(args.models, args.out, args.foundation)
