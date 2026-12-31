"""Plan and build mapped locks, a continuous mass, or branched sections."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.foundation.first_fit import digest, save

from .hair_map import build as draw
from .hair_map import outline
from .hair_map_check import audit, coverage, polyline

ROOT = Path(__file__).resolve().parents[1]


def init(drawing, dest, box=None):
    """Create only the registration. No borrowed contours or depth values."""
    with Image.open(drawing) as im:
        w, h = im.size
    x, y, width, height = box or [0, 0, w, h]
    if not (0 <= x < x + width <= w and 0 <= y < y + height <= h):
        raise ValueError("The front box must be inside the drawing")
    data = {
        "title": dest.parent.name,
        "groups": {},
        "views": [
            {
                "id": "front",
                "name": "Front",
                "file": drawing.resolve().relative_to(dest.parent.resolve()).as_posix(),
                "box": [x, y, width, height],
                "note": "Trace both edges to the part. Record occlusions and inferred segments.",
                "edges": {},
                "faces": {},
                "detail": [],
                "hidden": [],
                "masks": [],
                "samples": {},
                "sampleSource": "",
            }
        ],
    }
    with dest.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def spans(view):
    """Unoccluded horizontal runs. Never infer a fork, a root or a Z from a fill."""
    x, y, w, h = view["box"]
    mask = np.zeros((h, w), bool)
    for d in view.get("masks", []):
        mask |= coverage(polyline(d), view["box"])
    result = {}
    for name, chains in view["faces"].items():
        area = np.zeros_like(mask)
        visible = {}
        for chain in [chains] if isinstance(chains, str) else chains:
            area |= coverage(polyline(outline(view["edges"], chain)), view["box"])
            for key in chain.split():
                edge = key.lstrip("-")
                if not edge.startswith(("_", "~")):
                    visible[edge] = True
        area &= np.logical_not(mask)
        rows = []
        for i, row in enumerate(area):
            bounds = np.flatnonzero(np.diff(np.r_[False, row, False]))
            if len(bounds):
                rows.append([int(y + i), *list((x + bounds).tolist())])
        result[name] = {"edges": list(visible), "rows": rows}
    return result


def check_order(rules, names):
    for label, near, far, angles, start, end in rules:
        if (
            not near
            or not far
            or not angles
            or start >= end
            or set(near) & set(far)
            or not set(near + far) <= set(names)
        ):
            raise ValueError(f"Invalid overlap rule: {label}")


def mapped_plan(spec, view, book):
    cam = book["views"]["front"]
    if cam["role"] != "fit" or any(cam.get(a, 0) for a in ("yaw", "pitch", "roll")):
        raise ValueError("Use a level front fit camera")
    banks = spec["banks"]
    if not banks:
        raise ValueError("No mapped banks")
    from .mapped_locks import bank_order, stations

    appends = {}
    traces = {}
    for name, item in bank_order(banks):
        if item["region"] not in view["faces"]:
            raise ValueError(f"{name}: no matching front region")
        if len(item["rails"]) != 2:
            raise ValueError(f"{name}: supply two banks")
        for rail in item["rails"]:
            for edge in rail.split():
                edge = edge.removeprefix("-")
                if edge.startswith(("_", "~")) or edge not in view["edges"]:
                    raise ValueError(f"{name}: expected a visible rail, got {edge}")
        rows = stations(item, view["edges"])
        traces[name] = {
            "region": item["region"],
            "rails": item["rails"],
            "rows": rows,
            "source": "depths" if "depths" in item else "rows",
        }
        if (
            len(rows) < 3
            or len(rows[-1]) != 3
            or any(len(row) != 6 for row in rows[:-1])
            or not np.isfinite(np.concatenate(rows).astype(float)).all()
        ):
            raise ValueError(f"{name}: expected paired XYZ stations and one tip")
        if "fork" in item:
            lo, hi = item["fork"]
            if not (0 <= lo < hi <= 1 and item.get("parent") in banks):
                raise ValueError(f"{name}: invalid parent span")
        slot = item["slot"]
        if slot not in (
            "Fringe",
            "Wisp",
            "Wings",
            "Tuft",
            "Curtain",
            "Temple",
            "TailL",
            "TailR",
        ):
            raise ValueError(f"{name}: invalid hair slot {slot}")
        append = item.get("append", False)
        if appends.setdefault(slot, append) != append:
            raise ValueError(f"{slot}: cannot both replace and append")
    check_order(spec["order"], banks)
    return {
        "locks": len(banks),
        "parents": sum("parent" not in v for v in banks.values()),
        "stations": traces,
        "forks": sum("fork" in v for v in banks.values()),
        "slots": list(appends),
    }


def branch_plan(design, branches, flow):
    from .mass_flow import paths

    grids = paths(flow, 5)
    names = []
    if sorted(group["patch"] for group in branches["groups"]) != list(
        range(len(grids))
    ):
        raise ValueError("Each mass patch needs one branch group")
    for group in branches["groups"]:
        patch = grids[group["patch"]]
        start = 0
        for lock in group["locks"]:
            name, end, fork = lock[:3]
            if end <= start or (
                fork is not None and (len(lock) != 6 or not 0 < fork < len(patch))
            ):
                raise ValueError(f"Invalid columns or fork: {name}")
            start = end
            names.append(name)
        if start != 4 * (patch.shape[1] - 1):
            raise ValueError("The branch group must cover the parent width")
    children = [
        child for parent in design["parents"].values() for child in parent[3].split()
    ]
    if len(set(names)) != len(names) or Counter(children) != Counter(names):
        raise ValueError("Each lock needs exactly one parent")
    check_order(branches["order"] + design["order"], names)
    return {"parents": len(design["parents"]), "locks": len(names)}


def prepare(mode, guide, folder, expected=None, registration=None):
    inputs = {}

    def track(path):
        path = path.resolve(strict=True)
        inputs[str(path)] = digest(path)
        return path

    def load(path):
        return json.loads(track(path).read_bytes())

    design = load(guide)
    plan = {"method": mode, "inputs": inputs}
    if mode == "map":
        path = guide
    elif mode == "mapped":
        path = guide.parent / design["map"]
        register = guide.parent / design["registration"]
        book = load(register)
        if registration and inputs[str(register.resolve())] != digest(registration):
            raise ValueError("The paired base and locks use different registrations")
    else:
        parent = guide
        if mode == "locks":
            branches = load(guide.parent / design["source"])
            parent = guide.parent / branches["parent"]
        flow = load(parent)
        path = parent.parent / flow["map"]
        plan.update(mass=str(parent.resolve()), omittedParts=flow["omit"])
    data = load(path)
    view = next((v for v in data["views"] if v["id"] == "front"), None)
    if not view or not view.get("faces"):
        raise ValueError(
            "Trace the front drawing first: groups, edges and closed faces"
        )
    for v in data["views"]:
        image = (path.parent / v["file"]).resolve()
        if not image.is_relative_to(path.parent.resolve()):
            raise ValueError("Use a local character drawing")
        with Image.open(track(image)) as im:
            x, y, w, h = v["box"]
            if not (0 <= x < x + w <= im.width and 0 <= y < y + h <= im.height):
                raise ValueError(f"Invalid crop for {v['id']}")
    stamp = inputs[str((path.parent / view["file"]).resolve())]
    if expected and digest(expected) != stamp:
        raise ValueError("The selected front drawing does not match the map")
    plan.update(map=str(path.resolve()), frontSHA256=stamp)
    if mode == "mapped":
        if (
            stamp != design["sheetSHA256"]
            or view["file"] != book["sheet"]
            or digest(guide.parent / book["sheet"]) != stamp
        ):
            raise ValueError("The registration, map and locks need the same sheet")
        plan.update(mapped_plan(design, view, book))
        plan["sheet"] = book["sheet"]
    elif mode in ("mass", "locks"):
        from .mass_flow import sample_edges

        selected = sample_edges(flow, view)
        plan["sampleEdges"] = {
            k: flow.get("sampleEdges", {}).get(k, k) for k in selected
        }
        plan["usedSamples"] = sum(len(x) // 2 for x in selected.values())
        plan["stations"] = selected
        plan["sampleCounts"] = flow.get("sampleCounts", {})
        if mode == "locks":
            plan.update(branch_plan(design, branches, flow))
    folder.mkdir(parents=True, exist_ok=False)
    draw(path, folder)
    plan["audit"] = audit(view)
    save(folder / "front-spans.json", spans(view))
    save(folder / "plan.json", plan)
    return plan


def build(mode, guide, source, out, plan):
    env = dict(os.environ, OUTPUT_DIR=str(out / "high"), CHARACTER_ROOT=str(ROOT))

    def run(*args):
        subprocess.run(args, env=env, cwd=ROOT, check=True)

    if mode == "mapped":
        run(
            sys.executable,
            "-m",
            "character.mapped_locks",
            source,
            guide,
            "--out",
            out / "high",
        )
        model = out / "high/groom.glb"
    else:
        if json.loads(source.read_bytes())["source"] != plan["frontSHA256"]:
            raise ValueError("The registered recipe uses another front drawing")
        mass = out / ("mass" if mode == "locks" else "high")
        run(
            sys.executable,
            "-m",
            "character.mass_flow",
            source,
            plan["mass"],
            "--out",
            mass,
        )
        if mode == "locks":
            run(
                sys.executable,
                "-m",
                "character.lock_sections",
                source,
                mass,
                guide,
                "--out",
                out / "high",
            )
        run("node", "tools/view/pack.js", "model")
        run("node", "tools/view/pack-mass.js")
        model = out / "high/model.glb"
    if any(digest(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Hair inputs changed during construction")
    return {"file": model.relative_to(out).as_posix(), "sha256": digest(model)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="mode", required=True)
    for mode in ("init", "map", "mapped", "mass", "locks"):
        cmd = stages.add_parser(mode)
        cmd.add_argument(
            "input",
            type=Path,
            help="Drawing for init, map for map, solver guide otherwise",
        )
        cmd.add_argument("--out", type=Path, required=True)
        if mode == "init":
            cmd.add_argument(
                "--box", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT")
            )
        if mode in ("mapped", "mass", "locks"):
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument(
                "--plan",
                action="store_true",
                help="Check inputs without constructing meshes",
            )
            group.add_argument(
                "--source",
                type=Path,
                help="Registered paired groom.glb or design recipe.json",
            )
            cmd.add_argument(
                "--registration" if mode == "mapped" else "--front", type=Path
            )
    args = parser.parse_args()
    mode = args.mode
    guide = args.input.resolve(strict=True)
    out = args.out.resolve()
    if mode == "init":
        init(guide, out, args.box)
        print(out)
        return
    if any((out / sub).exists() for sub in ("high", "mass", "hair-map")):
        parser.error("Use a new output directory")
    plan = prepare(
        mode,
        guide,
        out / "hair-map",
        getattr(args, "front", None),
        getattr(args, "registration", None),
    )
    print(out / "hair-map/index.html", flush=True)
    report = plan["audit"]
    print(
        "regions",
        report["regions"],
        "overlap px",
        report["overlappingPixels"],
        "crossings",
        len(report["crossings"]),
        flush=True,
    )
    if mode == "map" or args.plan:
        return
    source = args.source.resolve(strict=True)
    plan["inputs"][str(source)] = digest(source)
    if mode == "mapped":
        cams = source.with_name("groom-cameras.json")
        plan["inputs"][str(cams)] = digest(cams)
        runfile = source.parent.parent / "run.json"
        if not runfile.exists() and source.parent.parent == out / "paired":
            runfile = out / "run.json"
        if runfile.exists():
            run = json.loads(runfile.read_bytes())
            if run["inputs"].get(plan["sheet"]) != plan["frontSHA256"] or run["builds"][
                source.parent.name
            ]["groom"]["sha256"] != digest(source):
                raise ValueError(
                    "Paired groom does not match its registered sheet or build"
                )
    plan["model"] = build(mode, guide, source, out, plan)
    save(out / "hair-map/plan.json", plan)


if __name__ == "__main__":
    main()
