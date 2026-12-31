"""Closed, overlapping lock sections on the material paths of a solved groom."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from core.mesh import Mesh, cells, smooth, split

from .body import boundary
from .mass_flow import inspect_shell, radial


def interpolate(p, t):
    u = t * (p.shape[1] - 1)
    # Piecewise cubic evaluation at different transverse stations on each row.
    spline = CubicSpline(np.arange(p.shape[1]), p, axis=1, bc_type="natural")
    j = np.floor(u).astype(int).clip(0, p.shape[1] - 2)
    a, b, c, d = spline.c[:, j, np.arange(len(p))[:, None]]
    x = (u - j)[..., None]
    return ((a * x + b) * x + c) * x + d


def layout(flow, design):
    """Classify each boundary as a shared fork or a pair of overlapping parents."""
    p = flow["points"]
    width = {
        name: np.linalg.norm(p[g[:, -1]] - p[g[:, 0]], axis=1)
        for name, g in flow.items()
        if name not in ("points", "depth")
    }
    order = {}
    intervals = {}
    for parent, (rank, scale, start, children) in design["parents"].items():
        names = children.split()
        total = sum(flow[n].shape[1] - 1 for n in names)
        col = 0
        # A shared transverse coordinate even where widths differ.
        size = sum(width[n].max() for n in names)
        for name in names:
            end = col + flow[name].shape[1] - 1
            if name in order:
                raise ValueError(name)
            intervals[name] = (parent, col / total, end / total, size * scale, start)
            order[name] = rank
            col = end
    names = list(order)
    if set(names) != set(width):
        raise ValueError("Each branch needs one parent")
    banks = {}
    for name in names:
        g = flow[name]
        for side in (0, -1):
            key = tuple(g[1:4, side])
            banks.setdefault(key, []).append((name, side))
    # Locate both sides of each seam on the parent, before separating
    # any vertices. A bank can be shared for only part of its length.
    seams = {}
    joined = {}
    for pair in banks.values():
        if len(pair) > 2:
            raise ValueError("Ambiguous shared edge")
        if len(pair) == 1:
            continue
        (i, u), (j, v) = sorted(pair, key=lambda q: order[q[0]], reverse=True)
        a, b = flow[i][:, u], flow[j][:, v]
        n = min(len(a), len(b))
        fork = np.flatnonzero(a[:n] != b[:n])
        k = int(fork[0]) if len(fork) else n
        if intervals[i][0] != intervals[j][0]:
            if order[i] == order[j]:
                raise ValueError(f"Missing order between {i} and {j}")
            seams[i, u] = (j, v, k)
        else:
            if (
                u == v
                or intervals[i][1 if u == 0 else 2] != intervals[j][1 if v == 0 else 2]
            ):
                raise ValueError("Non-contiguous family")
            joined[i, u] = joined[j, v] = k
    return intervals, width, seams, joined


def rims(intervals, width, seams, joined, design):
    # Lift the whole parent toward the visible rim. Confine that lift to
    # the outermost child only once the branch rolls away from the others.
    shoulders = {}
    edges = {}
    for (name, side), (other, _, k) in seams.items():
        w = width[name]
        s = np.arange(len(w))
        fall = smooth(*design["rise"], s)
        taper = fall * smooth(k - 4, k - 1 - design["release"], s)
        pre = smooth(1, 5, s) * smooth(k - 1, k - 5, s)
        span = np.zeros(len(w))
        span[:k] = np.minimum(w[:k], width[other][:k])
        parent = intervals[name][0]
        over, clearance, lip = design.get("seating", {}).get(
            parent, [design["over"], 0.18, 0.047]
        )
        lift = span * clearance * taper + 1.52 * pre + lip * w * fall
        edges[name, side] = (lift, pre, span * over * taper / (w + 0.01))
        first = min(
            [k]
            + [j for (child, _), j in joined.items() if intervals[child][0] == parent]
        )
        shoulders[parent, side] = lift * smooth(
            first - 3, min(first - 10, intervals[name][-1]), s
        )
    return edges, shoulders


def cover(flow, design, *, direction=radial):
    """Evaluate both skins. The parent crown uses u, each free end uses t."""
    intervals, width, seams, joined = layout(flow, design)
    edges, shoulders = rims(intervals, width, seams, joined, design)
    p, h = flow["points"], flow["depth"]
    solids = {}
    for name in intervals:
        g = flow[name]
        guide = p[g]
        rows = len(g)
        s = np.arange(rows)
        w = width[name]
        fall = smooth(*design["rise"], s)
        parent, lo, hi, span0, start = intervals[name]
        split_at = min(joined.get((name, side), rows) for side in [0, -1])
        height = design["branch"] * w * smooth(start, split_at + 4, s)
        # The base surface is the reference for both skins. The outside
        # crowns, while the return skin turns up over the next lock.
        r = np.linspace(0, 1, max(17, g.shape[1]))
        t = (
            r[None, :]
            + fall[:, None] * 0.62 * (0.5 - 0.5 * np.cos(np.pi * r) - r)[None, :]
        )
        margin = 0.04 / (0.6 + w)
        q = t.copy()
        for side in [0, -1]:
            if (name, side) not in joined:
                q += (1 - t if not side else -t) * margin[:, None]
        ramp = np.zeros((rows, len(r)))
        support = np.zeros((rows, len(r)))
        edge = np.zeros_like(support)
        for side in [0, -1]:
            if (name, side) not in seams:
                continue
            lift, pre, reach = edges[name, side]
            portion = t if side else 1 - t
            q += (1 if side else -1) * reach[:, None] * portion
            edge += lift[:, None] * portion**1.32
            support = np.maximum(
                support,
                pre[:, None]
                * smooth(0.88 - reach[:, None], 0.993 - reach[:, None], portion),
            )
            ramp = np.maximum(
                ramp,
                ((portion - 1) * (1 + reach[:, None]) + reach[:, None])
                / (reach[:, None] + 0.001),
            )
        base = interpolate(np.dstack((guide, h[g])), q)
        # Sample the adjacent sheet, rather than extrapolating near a crease.
        for side in [0, -1]:
            if (name, side) not in seams:
                continue
            other, bank, k = seams[name, side]
            ng = flow[other][:k]
            outside = q[:k] - 1 if side else -q[:k]
            mask = outside > 0
            ratio = outside * w[:k, None] / (width[other][:k, None] + 0.01)
            sample = interpolate(
                np.dstack((p[ng], h[ng])), np.clip(1 - ratio if bank else ratio, 0, 1)
            )
            base[:k][mask] = sample[mask]
        pos = base[:, :, :3]
        depth = base[:, :, 3]
        arch = (4 * t * (1 - t)) ** 0.66
        u = lo + (hi - lo) * t
        # The branch fades out of its parent only after leaving its siblings.
        end = np.array([joined.get((name, side), split_at) for side in [0, -1]])
        fork = end[0] * (1 - t) + end[1] * t
        crown = 14 * np.tanh(design["round"] * span0 / 14)
        carry = 1 - 0.36 * smooth(fork - 19, fork + 7, s[:, None])
        if split_at == rows:
            # A parent with just one end carries its own width to the point.
            main = (
                14
                * np.tanh(design["round"] * span0 / 14 * w[:, None] / w.max())
                * arch
                * fall[:, None]
            )
            height = np.zeros_like(height)
        else:
            main = (
                crown
                * (4 * u * (1 - u)) ** 0.71
                * fall[:, None]
                * carry
                * (1 - smooth(fork, rows - 1, s[:, None]))
            )
        slope = np.zeros_like(main)
        for side in [0, -1]:
            if (parent, side) not in shoulders:
                continue
            shoulder = shoulders[parent, side][:rows]
            m = len(shoulder)
            global_u = u if side else 1 - u
            slope[:m] += shoulder[:, None] * global_u[:m]
            if (name, side) in seams:
                slope[:m] -= shoulder[:, None] * (t[:m] if side else 1 - t[:m]) ** 1.32
        main += slope
        lift = edge + main + height[:, None] * arch
        # Tuck the lower surface under the crown before it crosses a bank.
        inner = np.minimum(
            lift - 0.32,
            -depth * (1 - support)
            + (edge - 0.47) * (0.62 + 0.38 * ramp**0.55) * support,
        )
        inner += 0.89 * main * (1 - support)
        vec = direction(pos.reshape(-1, 3)).reshape(pos.shape)
        front = pos + lift[..., None] * vec
        back = pos + inner[..., None] * vec
        for a in (front, back):
            a[0] = (
                a[0] * 0.997 + a[1] * 0.003 if w[0] > 0.1 else a[0] * 0.7 + a[1] * 0.3
            )
        solids[name] = (front, back)
    return solids


def build(solids, names, color):
    from .mass_flow import registry

    packed, indices = registry([np.dstack(solids[name]) for name in names])
    n = len(packed)
    xyz = np.vstack([packed[:, :3], packed[:, 3:]])
    triangles = []
    inward = xyz[n:] - xyz[:n]
    for g in indices:
        if np.ptp(g[-1]) != 0:
            raise ValueError("Expected one vertex at the tip")
        triangles.append(split(xyz[:n], cells(g[:-1]), [inward]))
        triangles.append(cells(g[-2:])[:, [0, 1, 3]])
    f = np.vstack(triangles)
    a, b = boundary(f).T
    faces = np.vstack([f, n + f[:, ::-1], np.c_[b, a, n + a], np.c_[b, n + a, n + b]])
    return Mesh(xyz, faces, np.broadcast_to(color, xyz.shape).copy()), indices


def guides(base, spec, camera):
    from .hair_branches import divide

    # Reuse tip controls, without baking the study's approximate ridges
    # into a second set of sections.
    source = dict(np.load(base / "flow.npz"))
    grids = [source[f"patch{i}"] for i in range(6)]
    plain = {**spec, "groups": [dict(group, ridges=[]) for group in spec["groups"]]}
    points, ids, depth, names, _ = divide(
        source["points"], grids, source["depth"], plain, camera
    )
    return dict(points=points, depth=depth, **dict(zip(names, ids, strict=True))), names


def mount_parts(parts, skip, mounts):
    """Restore selected fittings after the hair-only study, using its final surface."""
    result = []
    if set(mounts) - set(skip) or set(mounts) - {p["id"] for p in parts}:
        raise ValueError("Only omitted fittings can be restored")
    for part in parts:
        key = part["id"]
        if key not in skip:
            result.append(part)
        elif key in mounts:
            source = part["geometry"]
            ids = [i for entry in mounts[key].values() for i in entry["pieces"]]
            if sorted(ids) != list(range(len(source))):
                raise ValueError("Assign each fitting piece once")
            for name, entry in mounts[key].items():
                geometry = []
                for index in entry["pieces"]:
                    item = dict(source[index])
                    if "surface" in entry:
                        item["on"] = [entry["surface"], item["on"][1]]
                    geometry.append(item)
                result.append(dict(part, id=name, geometry=geometry))
    return result


def make(model, rig, recipe, base, specfile, folder, mounts=None):
    from core.glb import export

    from .base import bind
    from .hair_branches import order, regions
    from .wear import dress

    design = json.loads(specfile.read_bytes())
    spec = json.loads((specfile.parent / design["source"]).read_bytes())
    flow, names = guides(base, spec, recipe["hair"]["comb"])
    solids = cover(flow, design)
    mesh, ids = build(solids, names, recipe["colors"]["hair"])
    model.add("Fringe", mesh, material="Under")
    profile = rig["profile"]
    profile.update(
        groom="paths",
        groomSurface="locks",
        roots={"Fringe": []},
        design=recipe["source"],
        silhouettes=recipe.get("silhouettes", {}),
    )
    skip = json.loads((specfile.parent / spec["parent"]).read_bytes())["omit"]
    recipe = {
        **recipe,
        "parts": mount_parts(recipe["parts"], skip, mounts or {}),
    }
    profile["attachments"] = dress(model, recipe, profile)
    bind(model, rig)
    export(folder / "model.glb", model, rig, [])
    lines = [[] for _ in spec["groups"]]
    owner = {it[0]: group["patch"] for group in spec["groups"] for it in group["locks"]}
    for name, g in zip(names, ids, strict=True):
        lines[owner[name]].append(g[:, g.shape[1] // 2].tolist())
    np.savez(folder / "flow.npz", points=mesh.p, **dict(zip(names, ids, strict=True)))
    hair, tests = inspect_shell(folder, len(design["parents"]))
    faces, labels = regions(hair, ids)
    result = order(hair.p, faces, labels, names, spec["order"] + design["order"])
    tests["occlusion"] = {k: v for k, v in result.items() if v[1]}
    tests["missingOverlaps"] = [
        key
        for key, *_ in design["order"]
        if not any(v[0] for k, v in result.items() if k.startswith(key + "/"))
    ]
    families = {
        name: i
        for i, (_, _, _, members) in enumerate(design["parents"].values())
        for name in members.split()
    }
    report = {
        "parents": list(design["parents"]),
        "paths": lines,
        "locks": names,
        "colors": design["colors"],
        "families": [families[n] for n in names],
        "regions": base64.b64encode(labels.astype("u1")).decode("ascii"),
        "orderColumns": ["both", "reversed"],
        "order": result,
        "checks": tests,
    }
    (folder / "flow.json").write_text(json.dumps(report), encoding="utf8")
    if any(tests.values()):
        raise ValueError(f"Invalid solids: {tests}")


def main():
    from .base import portrait
    from .body import attach

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("--mounts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_bytes())
    args.out.mkdir(parents=True)
    model, rig = portrait(recipe, "high")
    attach(model, rig, recipe, None)
    mounts = json.loads(args.mounts.read_bytes()) if args.mounts else None
    make(model, rig, recipe, args.source, args.design, args.out, mounts)


if __name__ == "__main__":
    main()
