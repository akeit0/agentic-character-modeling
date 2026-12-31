"""Solve painted banks in the front camera of a registered paired groom."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import factorized

from core.asset import Asset
from core.face.ocular import displaced
from core.face.shapes import labels as components
from core.groom.fibre_contact import Support
from core.groom.inspection import clearance, episodes
from core.mesh import BASIS, linear, smooth, unit
from tools.foundation.face_checks import decode
from tools.foundation.first_fit import digest, save

from .body_review import self_hits
from .hair_branches import branch, order, regions
from .hair_map_check import polyline, sample_rail
from .lock_sections import build, cover
from .mass_flow import elastic, registry


def stations(item, edges):
    """Manual banks for interrupted contours, or XYZ sampled from two traced edges."""
    if ("rows" in item) == ("depths" in item):
        raise ValueError("Choose either rows or depths")
    if "rows" in item:
        return item["rows"]
    depths = item["depths"]
    if (
        len(depths) < 3
        or any(len(pair) != 2 for pair in depths[:-1])
        or len(depths[-1]) != 1
    ):
        raise ValueError("Use depth pairs followed by one tip depth")
    left, right = [sample_rail(edges, chain, len(depths)) for chain in item["rails"]]
    if not np.array_equal(left[-1], right[-1]):
        raise ValueError(
            "Rails must meet at the tip. Use rows for an interrupted contour."
        )
    return [
        [*a, z, *b, w]
        for a, b, (z, w) in zip(left[:-1], right[:-1], depths[:-1], strict=True)
    ] + [[*left[-1], *depths[-1]]]


def guide(item, edges, front, spec):
    rows = stations(item, edges)
    # A pair of rails, in order along the lock, even when the end turns up.
    banks = np.array([*rows[:-1], rows[-1] * 2], float).reshape(-1, 2, 3)
    for j, rail in enumerate(item["rails"]):
        if not rail or "depths" in item:
            continue
        candidates = np.vstack(
            [polyline(edges[k.removeprefix("-")]) for k in rail.split()]
        )
        for xy in banks[1:-1, j, :2]:
            delta = candidates - xy
            d = np.linalg.norm(delta, axis=1)
            if min(d) < 4:
                xy += delta[d.argmin()]
    banks[:, :, :2] = (banks[:, :, :2] - front["origin"]) / front["scale"]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(banks, axis=0), axis=2).mean(1))]
    n = max(18, round(t[-1] / spec["step"]))
    rails = CubicSpline(t, banks, bc_type="natural")(np.linspace(0, t[-1], n + 1))
    sheet = np.linspace(rails[:, 0], rails[:, 1], 9, axis=1)
    sheet[-1] = banks[-1, 0]
    return sheet


def split_from(parent, sheet, span):
    # Take the hidden start and velocity from the solved parent's material
    # columns. The painted bank resumes control as the child becomes visible.
    start = sheet[0].mean(axis=0)
    pitch = np.linspace(*span, sheet.shape[1])
    lanes = CubicSpline(np.linspace(0, 1, parent.shape[1]), parent, axis=1)(pitch)
    k = max(1, int(np.argmin(np.linalg.norm(lanes.mean(1)[:, :2] - start[:2], axis=1))))
    lanes = lanes.copy()
    lanes[:, :, 2] -= 3
    end = min(len(sheet) - 1, 11)
    tip = sheet[end].mean(0)
    if (
        tip[1] <= lanes[k, :, 1].max()
        or np.min(lanes[k, :, 1] - lanes[k - 1, :, 1]) <= 0
    ):
        raise ValueError("Move fork to a descending part of the parent")
    free, _, _ = branch(
        lanes,
        np.ones(lanes.shape[:2]),
        k,
        tip,
        (sheet[end - 2].mean(0) - tip) * 1.6,
        0.94,
        0.5,
    )
    path = free[k:]
    t = np.linspace(0, 1, end + 1)
    carried = CubicSpline(np.linspace(0, 1, len(path)), path)(t)
    sheet[: end + 1] += (carried - sheet[: end + 1]) * smooth(0.83, 0.06, t)[
        :, None, None
    ]
    return sheet


def relax(sheet, reach, bed, thickness):
    # Same bending, twist and metric terms as mass_flow.solve. Here the rails
    # constrain the camera plane and the contact projection acts in depth.
    seed, grids = registry([sheet])
    idx = grids[0]
    a, b, e, weights = elastic(seed, grids, reach)
    rest = np.linalg.norm(e @ seed, axis=1)
    metric = diags(weights) @ e
    base = a.T @ a + b.T @ b + e.T @ metric
    pins = np.ones(len(seed))
    pins[idx[:, [0, -1]]] = 9
    pins[idx[[0, -1]]] = 95
    xy_solve = factorized((base + diags(pins)).tocsc())
    p = seed.copy()
    load = pins[:, None] * seed
    for iteration in range(14):
        rhs = load + metric.T @ (unit(e @ p) * rest[:, None])
        q = np.column_stack([xy_solve(col) for col in rhs.T])
        if bed:
            minz = bed.depth(q, np.array([0.0, 0.0, 1.0])) + thickness + 2.6
            active = minz > q[:, 2]
            if active.any():
                force = np.where(active, minz, 0)
                z_solve = factorized((base + diags(pins + active * 65)).tocsc())
                q[:, 2] = z_solve(rhs[:, 2] + 65 * force)
        move = np.linalg.norm(q - p, axis=1).max()
        p = q
        if move < 0.002:
            break
    result = p[idx]
    # When a turning tip is tangent to one bank, the rails can pass one
    # another before the end. Release both from the last open section.
    tip = result[-1, 0].copy()

    def positive(a):
        h = np.diff(a, axis=1)[:-1]
        d = np.diff(a, axis=0)
        for v in [d[:, :-1], d[:, 1:]]:
            if np.any(h[:, :, 0] * v[:, :, 1] - h[:, :, 1] * v[:, :, 0] <= 1e-7):
                return False
        return True

    for alpha in [0.25, 0.5, 0.75, 1.0]:
        if positive(result):
            break
        result[:, :, :2] = p[idx][:, :, :2] * (1 - alpha) + sheet[:, :, :2] * alpha
    if not positive(result):
        for k in range(len(result) - 3, 2, -1):
            if positive(np.concatenate([result[: k + 1], result[-1:]])):
                result[k:] = np.linspace(
                    result[k], np.broadcast_to(tip, result[k].shape), len(result) - k
                )
                break
        else:
            raise ValueError("Fold in the parent guide")
    return result


def section(name, sheet, item, spec):
    points, (grid,) = registry([sheet])
    width = np.linalg.norm(sheet[:, 0] - sheet[:, -1], axis=1)
    depth = np.zeros(len(points))
    depth[grid] = (0.5 + spec["thickness"] * item.get("thin", 1) * np.tanh(width / 21))[
        :, None
    ]
    flow = {"points": points, "depth": depth, name: grid}
    design = {
        "parents": {name: [0, 1, 0, name]},
        "rise": [0, 7],
        "branch": 0,
        "round": item.get("round", spec["round"]),
        "over": 0,
    }

    def forward(p):
        return np.broadcast_to([0.0, 0.0, 1.0], p.shape)

    top, under = cover(flow, design, direction=forward)[name]
    # Preserve the two material edges exactly in projection. A cubic
    # transverse interpolation can curl past a narrow turning section.
    xy = np.linspace(sheet[:, 0, :2], sheet[:, -1, :2], top.shape[1], axis=1)
    top[:, :, :2] = under[:, :, :2] = xy
    # Rounded return across the underside, tapering to a fine sealed rim.
    u = np.linspace(0, 1, top.shape[1])[None, :]
    arch = np.sin(np.pi * u) ** 0.68
    thick = top[:, :, 2] - under[:, :, 2]
    under[:, :, 2] = top[:, :, 2] - (0.38 + (thick - 0.38) * arch)
    under[-1] = under[-1, 0]
    top[-1] = top[-1, 0]
    return top, under


def paint(mesh, ids, items, spec):
    n = len(mesh.p) // 2
    uv = np.zeros((n, 2))
    rgb = np.zeros((n, 3))
    for g, item in zip(ids, items, strict=True):
        v, u = np.mgrid[0 : 1 : complex(len(g)), 0 : 1 : complex(g.shape[1])]
        span = np.linalg.norm(mesh.p[g[:, 0]] - mesh.p[g[:, -1]], axis=1).max()
        uv[g] = np.stack([u * np.clip(span / 155, 0.09, 0.46), v], -1)
        z = mesh.p[g, 1]
        light = 1 - 0.16 * (2 * u - 1) ** 6 - 0.11 * np.exp(-v * 12)
        light += 0.085 * np.exp(-(((z - 124) / 40) ** 2))
        light += 0.1 * np.exp(
            -(((z - 134 - 4 * np.sin(u * 9) - 3 * np.sin(u * 16)) / 11) ** 2)
        )
        light += 0.05 * np.sin(u * 13 + v * 0.6) * np.sin(v * np.pi)
        rgb[g] = light[..., None] * np.asarray(spec["color"]) * item.get("shine", 1)
    mesh.rgb = np.vstack((rgb, rgb * 0.82))
    mesh.uv = np.vstack((uv, uv))


def write_slot(asset, key, mesh, append):
    obj = next(o for o in asset.doc["meshes"] if o["name"] == key)
    profile = asset.doc["extras"]["portrait"]
    prim = obj["primitives"][0]
    attr = prim["attributes"]
    joint = asset.array(attr["JOINTS_0"])[0]
    n = len(mesh.p)
    arrays = {
        "POSITION": (mesh.p - profile["origin"]) * BASIS * profile["scale"],
        "NORMAL": mesh.normal() * BASIS,
        "TEXCOORD_0": mesh.uv,
        "COLOR_0": np.c_[np.clip(linear(mesh.rgb), 0, 1), np.ones(n)],
        "JOINTS_0": np.tile(joint, (n, 1)),
        "WEIGHTS_0": np.tile([1.0, 0, 0, 0], (n, 1)),
    }
    faces = mesh.f.ravel()
    if append:
        offset = len(asset.array(attr["POSITION"]))
        faces = np.r_[asset.array(prim["indices"]).ravel(), faces + offset]
        arrays = {
            k: np.vstack((asset.attribute(attr[k]), v)) for k, v in arrays.items()
        }
    else:
        obj.pop("extras", None)

    def put(index, data, *args, **kw):
        asset.accessor(data, *args, **kw)
        asset.doc["accessors"][index] = asset.doc["accessors"].pop()

    put(prim["indices"], faces, "<H" if faces.max() < 65536 else "<I", 34963)
    for k, v in arrays.items():
        if k == "COLOR_0":
            put(attr[k], np.rint(v * 65535), "<H", normalized=True)
        elif k == "JOINTS_0":
            put(attr[k], v, "<B")
        else:
            put(attr[k], v, bounds=k == "POSITION")
    return offset if append else 0


def bank_order(banks):
    """Resolve hidden fork starts independently of JSON object order."""
    done = set()
    active = set()

    def visit(name):
        if name in done:
            return
        if name in active or name not in banks:
            raise ValueError(f"Missing parent or cycle: {name}")
        item = banks[name]
        active.add(name)
        if ("parent" in item) != ("fork" in item):
            raise ValueError(f"{name}: specify parent and fork together")
        if "fork" in item:
            yield from visit(item["parent"])
        active.remove(name)
        done.add(name)
        yield name, item

    for name in banks:
        yield from visit(name)


def make(source, design, folder):
    folder.mkdir(parents=True, exist_ok=False)
    spec = json.loads(design.read_bytes())
    root = design.parent
    book = json.loads((root / spec["registration"]).read_bytes())
    data = json.loads((root / spec["map"]).read_bytes())
    view = next(v for v in data["views"] if v["id"] == "front")
    if (
        view["file"] != book["sheet"]
        or digest(root / view["file"]) != spec["sheetSHA256"]
    ):
        raise ValueError("The map and the registration must use the same drawing")
    asset = Asset(source)
    parts, profile = decode(source)
    baseline = [
        displaced(parts[k], w)
        for _, w in episodes(profile)
        for k in ("Skin", "Kohl", "Lashes", "Brows")
    ]
    bed = Support([*baseline, (parts["Ears"].p, parts["Ears"].f)])
    banks = spec["banks"]
    sheets = {}
    slots = {}
    for name, item in bank_order(banks):
        if item["region"] not in view["faces"]:
            raise ValueError(name)
        grid = guide(item, view["edges"], book["views"]["front"], spec)
        if "fork" in item:
            grid = split_from(sheets[item["parent"]], grid, item["fork"])
        sheets[name] = relax(
            grid,
            spec["reach"],
            None if item.get("append") else bed,
            spec["thickness"] * item.get("thin", 1),
        )
        slots.setdefault(item["slot"], []).append(name)
    np.savez(folder / "mass.npz", **sheets)
    solids = {k: section(k, grid, banks[k], spec) for k, grid in sheets.items()}
    names = list(solids)
    whole, ids = build(solids, names, spec["color"])
    faces, labels = regions(whole, ids)
    on_disk = np.empty_like(whole.p)
    report = {
        "source": digest(source),
        "design": digest(design),
        "map": digest(root / spec["map"]),
        "locks": {},
    }
    paths = {
        k: v
        for k, v in profile.get("hairPaths", {}).items()
        if v[0] not in slots or banks[slots[v[0]][0]].get("append")
    }
    buffers = {}
    for key, group in slots.items():
        mesh, indices = build(solids, group, spec["color"])
        items = [banks[k] for k in group]
        paint(mesh, indices, items, spec)
        offset = write_slot(asset, key, mesh, items[0].get("append", False))
        first = int(components(parts[key]).max() + 1) if offset else 0
        island = components(mesh)
        n = len(mesh.p) // 2
        for name, g in zip(group, indices, strict=True):
            paths[name] = [key, first + int(island[g[0, 0]])]
            top, _ = solids[name]
            buffers[name] = g + offset

            report["locks"][name] = {
                "slot": key,
                "parent": banks[name].get("parent", name),
                "tip": top[-1, 0],
                "path": top[:, top.shape[1] // 2],
                "indices": np.unique(np.r_[g, g + n]) + offset,
            }
    asset.doc["extras"]["portrait"]["hairPaths"] = paths
    out = folder / "groom.glb"
    asset.save(out)
    exported, pose = decode(out)
    from core.face.shapes import subset

    for key, g in zip(names, ids, strict=True):
        record = report["locks"][key]
        disk = exported[record["slot"]]
        on_disk[g] = disk.p[buffers[key]]
        mask = np.zeros(len(disk.p), bool)
        mask[record["indices"]] = True
        part = subset(disk, mask)
        hits = self_hits(part.p, part.f)
        record.update(self=len(hits), examples=hits[:2])
    report["order"] = order(on_disk, faces, labels, names, spec["order"])
    report["sha256"] = digest(out)
    report["through"] = clearance(exported, list(slots), pose)
    from core.face.topology import structure
    from core.groom.inspection import paths as connections

    report["detached"] = connections(exported, ["Cap", *slots, "Ribbons"], ["Cap"])[
        "detached"
    ]
    print("detached", report["detached"])
    report["topology"] = {
        k: {
            t: v
            for t, v in structure(exported[k]).items()
            if t
            in (
                "components",
                "openEdges",
                "invalidEdges",
                "zeroArea",
                "unused",
                "pinches",
            )
        }
        for k in slots
    }
    for key, mesh in parts.items():
        if key not in slots:
            copy = exported[key]
            if not (
                np.array_equal(mesh.p, copy.p)
                and np.array_equal(mesh.f, copy.f)
                and mesh.morph.keys() == copy.morph.keys()
                and all(np.array_equal(d, copy.morph[k]) for k, d in mesh.morph.items())
            ):
                raise ValueError("Unexpected geometry change: " + key)
    report["unchanged"] = [k for k in parts if k not in slots]
    report["issues"] = {
        "order": [
            k
            for k, (count, violations) in report["order"].items()
            if not count or violations
        ],
        "contact": [k for k, r in report["through"].items() if r],
        "self": [k for k, r in report["locks"].items() if r["self"]],
        "detached": report["detached"],
        "topology": [
            k
            for k, row in report["topology"].items()
            if any(v for key, v in row.items() if key != "components")
        ],
    }
    save(folder / "flow.json", report)
    save(folder / "design.json", spec)
    from .mapped_review import check, comparison, references

    check(design, folder)
    print("self", {k: v["self"] for k, v in report["locks"].items() if v["self"]})
    print("order", report["order"])
    print("contact", next((v for v in report["through"].values() if v), {}), flush=True)
    cams = json.loads(source.with_name("groom-cameras.json").read_bytes())
    cameras = {k: cams[k] for k in ("v4", "v2", "v6")}
    refs = references(book, cams)
    for index, ref in enumerate(refs):
        cameras[f"ref{index}"] = {"view": ref["camera"], "size": 896}
    cameras["idsref0"] = {**cameras["ref0"], "mode": "hair"}
    for name, params in {
        "side": {"yaw": 90},
        "left": {"yaw": -35},
        "right": {"yaw": 35},
        "low": {"yaw": 30, "pitch": 25},
        "top": {"yaw": -24, "pitch": -28},
    }.items():
        cameras[name] = {
            "size": 650,
            "view": {**cams["v0"]["view"], **params},
        }
    for name, params in {
        "blink": {"blink": 1},
        "half": {"blink": 0.5},
        "happy": {"mood": "happy"},
        "laugh": {"mood": "laugh"},
        "bare": {"mode": "clay"},
        "normal": {"mode": "recompute"},
    }.items():
        cameras[name] = {**cameras["ref0"], "size": 600, **params}
    save(folder / "cameras.json", cameras)
    env = dict(os.environ, OUTPUT_DIR=str(folder.resolve()))
    for cmd in (
        ["validate.js", "groom"],
        ["pack.js", "groom"],
        ["render.js", "groom", str((folder / "cameras.json").resolve())],
    ):
        subprocess.run(["node", "tools/view/" + cmd[0], *cmd[1:]], env=env, check=True)
    comparison(source, design, folder)
    if any(report["issues"].values()):
        raise ValueError(f"Review the saved geometry: {report['issues']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    make(args.source, args.design, args.out)
