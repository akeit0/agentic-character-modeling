"""Fork a solved sheet along material columns. Each child owns its free end."""

import argparse
import base64
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import LinearConstraint, minimize

from core.glb import export
from core.mesh import smooth

from .base import bind, portrait
from .body import attach
from .mass_flow import envelope, inspect_shell, radial, registry
from .wear import dress


def divide(points, grids, depth, spec, camera):
    patches, layers, labels, paths = [], [], [], []
    for group in spec["groups"]:
        index = group["patch"]
        source = grids[index]
        reverse = group.get("reverse", False)
        if reverse:
            source = source[:, ::-1]
        base = points[source].copy()
        # Vary the section across the flow. All ridges die at shared banks.
        for start, end, lift, enter, full in group["ridges"]:
            block = base[:, start : end + 1]
            rise = smooth(enter, full, np.arange(len(base)))[:, None]
            u = np.linspace(0, 1, end - start + 1)[None, :]
            arch = 4 * u * (1 - u)
            span = np.linalg.norm(block[:, 0] - block[:, -1], axis=1)
            height = lift * rise * arch * np.tanh(span[:, None] / (4 * lift))
            block += height[:, :, None] * radial(block.reshape(-1, 3)).reshape(
                block.shape
            )
        first = 0
        strips = []
        for item in group["locks"]:
            name, last, fork = item[:3]
            if not first < last < source.shape[1]:
                raise ValueError(name)
            sl = slice(first, last + 1)
            strand = base[:, sl]
            if "spread" in group and first >= group["spread"][0]:
                # Long locks inherit a larger share of the parent width as
                # the short lock leaves. Resample on the same parent sheet.
                cut, start, end, share = group["spread"]
                width = source.shape[1] - 1
                u = np.arange(first, last + 1)
                col = u[None, :] - share * smooth(start, end, np.arange(len(base)))[
                    :, None
                ] * (width - u[None, :]) / (width - cut)
                strand = np.asarray(
                    [
                        CubicSpline(np.arange(len(row)), row)(t)
                        for row, t in zip(base, col, strict=True)
                    ]
                )
                strand[: start + 1] = base[: start + 1, sl]
                if last == width:
                    strand[:, -1] = base[:, -1]
            thick = depth[source[:, sl]]
            if fork is None:
                q, h = strand, thick
                weight = np.zeros(len(q))
            else:
                aim, handle, breadth = item[3:]
                aim = np.array(aim, dtype=float)
                if group.get("image"):
                    aim[:2] = (aim[:2] - camera["origin"]) / camera["scale"]
                handle = np.array(handle, dtype=float)
                q, h, weight = branch(
                    strand, thick, fork, aim, handle, breadth, spec["tip"]
                )
            strips.append((q, h, weight))
            labels.append(name)
            paths.append(index)
            first = last
        if first != source.shape[1] - 1:
            raise ValueError("Incomplete bank")
        direction = -1 if reverse else 1
        offsets = np.zeros((len(strips), 2, 3))
        for j, (left, right) in enumerate(itertools.pairwise(strips)):
            offsets[j, 1], offsets[j + 1, 0] = opening(left, right, direction)
        for (q, h, w), (l, r) in zip(strips, offsets, strict=True):
            q = q + w[:, None, None] * np.linspace(l, r, q.shape[1])[None]
            if reverse:
                q, h = q[:, ::-1], h[:, ::-1]
            patches.append(q)
            layers.append(h)
    p, ids = registry(patches)
    h = np.zeros(len(p))
    for g, d in zip(ids, layers, strict=True):
        h[g] = d
    return p, ids, h, labels, paths


def branch(q, h, k, tip, handle, breadth, rim):
    # Cubic Hermite extension in 3D. The incoming tangents come from
    # the parent. The terminal control section determines the spread of
    # directions that meet at the tip.
    a = q[k]
    slope = (a - q[k - 1]) / (a - q[k - 1])[:, 1, None]
    length = tip[1] - a[:, 1, None]
    if length.min() <= 0:
        raise ValueError("tip above fork")
    b = a + slope * length / 3
    offset = a - a.mean(axis=0)
    if isinstance(breadth, list):
        # Projected spread of the terminal section. A side lock turns
        # across the silhouette as it leaves the mass.
        breadth, roll = breadth
        offset[:, 0] += roll * offset[:, 2]
    c = tip + handle + breadth * offset
    # The last control in a direction with little net travel is poorly
    # constrained. Keep the guide between the incoming handle and the tip.
    guide = b.mean(0)
    for dim in [0, 2]:
        travel = tip[dim] - guide[dim]
        start = guide[dim] - a[:, dim].mean()
        if start * travel < 0:
            # A single return is natural when the parent arcs around the skull.
            continue
        target = c[:, dim].mean()
        if (tip[dim] - target) * travel < 0 or (target - guide[dim]) * travel < 0:
            c[:, dim] += (guide[dim] + tip[dim]) * 0.5 - target
    t = np.linspace(0, 1, max(12, int(length.max() / 3)) + 1)[1:, None, None]
    s = 1 - t
    root = s**3 * a + 3 * s * s * t * b + 3 * s * t * t * c + t**3 * tip
    layer = rim + (h[k] - rim) * smooth(1, 0, t[:, :, 0])
    return (
        np.vstack([q[: k + 1], root]),
        np.vstack([h[: k + 1], layer]),
        np.r_[np.zeros(k + 1), (3 * s * t * (t + 0.32 * s)).ravel()],
    )


def opening(left, right, sign):
    """Solve the two terminal handles together. At fixed heights, angular
    clearance is linear in both handles. Never translate a solved root."""
    a, _, u = left
    b, _, v = right
    a = a[:, -1]
    b = b[:, 0]
    n = min(len(a), len(b))
    split = np.flatnonzero((u[:n] + v[:n]) > 0)
    if not len(split):
        return np.zeros((2, 3))
    k = split[0] - 1
    a, b = a[k:], b[k:]
    if np.any(np.diff(a[:, 1]) <= 0) or np.any(np.diff(b[:, 1]) <= 0):
        raise ValueError("A free bank must descend to solve its opening")
    y = np.unique(np.r_[a[1:, 1], b[1:, 1]])
    y = y[y <= min(a[-1, 1], b[-1, 1])]

    def at(path):
        return np.column_stack([np.interp(y, path[:, 1], path[:, j]) for j in [0, 2]])

    x, z = a[0, 0], a[0, 2] + 12
    axis = sign * np.array([z, -x]) / np.hypot(x, z)
    da = np.interp(y, a[:, 1], u[k:])
    db = np.interp(y, b[:, 1], v[k:])
    required = 0.38 * smooth(0, 25, y - a[0, 1]) - ((at(b) - at(a)) @ axis)
    enabled = (da + db) > 1e-8
    if not np.any(required[enabled] > 0):
        return np.zeros((2, 3))
    # Project the origin onto the intersection of half planes.
    mat = np.c_[da, db][enabled]
    opt = minimize(
        lambda x: 0.5 * x @ x,
        np.zeros(2),
        jac=lambda x: x,
        constraints=LinearConstraint(mat, required[enabled], np.inf),
        method="SLSQP",
    )
    if not opt.success:
        raise ValueError(opt.message)
    return np.array([-opt.x[0], opt.x[1]])[:, None] * np.array([axis[0], 0, axis[1]])


def make(model, rig, recipe, base, specfile, folder):
    spec = json.loads(specfile.read_bytes())
    flow = np.load(base / "flow.npz")
    grids = [flow[f"patch{i}"] for i in range(6)]
    a, ids, h, names, ix = divide(
        flow["points"], grids, flow["depth"], spec, recipe["hair"]["comb"]
    )
    mesh = envelope(a, ids, h, recipe["colors"]["hair"])
    model.add("Fringe", mesh, material="Under")
    profile = rig["profile"]
    profile.update(
        groom="paths",
        groomSurface="continuous",
        roots={"Fringe": []},
        design=recipe["source"],
        silhouettes=recipe.get("silhouettes", {}),
    )
    skip = json.loads((specfile.parent / spec["parent"]).read_bytes())["omit"]
    recipe = {
        **recipe,
        "parts": [item for item in recipe["parts"] if item["id"] not in skip],
    }
    profile["attachments"] = dress(model, recipe, profile)
    bind(model, rig)
    export(folder / "model.glb", model, rig, [])
    lines = [[] for _ in range(6)]
    for g, i in zip(ids, ix, strict=True):
        count = max(1, round((g.shape[1] - 1) / 4))
        pick = np.floor((np.arange(count) + 0.5) * (g.shape[1] - 1) / count).astype(int)
        lines[i].extend(g[:, pick].T.tolist())
    np.savez(
        folder / "flow.npz", points=a, depth=h, **dict(zip(names, ids, strict=True))
    )
    hair, tests = inspect_shell(folder)
    faces, labels = regions(hair, ids)
    result = order(hair.p, faces, labels, names, spec["order"])
    tests["occlusion"] = {k: v for k, v in result.items() if v[1]}
    colors = [color for group in spec["groups"] for color in group["colors"]]
    if len(colors) != len(names):
        raise ValueError("Missing review color")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate lock name")
    from .flow_review import reversal

    # Record travel that a single arc cannot explain, in head units.
    # Only free ends participate. Intentional turns around the head are upstream.
    turns = {}
    items = [item for group in spec["groups"] for item in group["locks"]]
    for g, (name, _, start, *_) in zip(ids, items, strict=True):
        if start is None:
            continue
        guide = a[g[start - 1 :]].mean(axis=1)
        turns[name] = reversal(guide[:, [0, 2]]).round(5).tolist()
    info = {
        "extraTravelXZ": turns,
        "paths": lines,
        "locks": names,
        "colors": colors,
        "regions": base64.b64encode(labels.astype("u1")).decode("ascii"),
        "orderColumns": ["both", "reversed"],
        "order": result,
        "checks": tests,
    }
    (folder / "flow.json").write_text(json.dumps(info), encoding="utf8")
    if any(tests.values()):
        raise ValueError(f"Invalid branches: {tests}")


def regions(mesh, ids):
    n = len(mesh.p) // 2
    f = mesh.f[mesh.f.max(1) < n]
    labels = np.full(len(f), -1)
    for i, g in enumerate(ids):
        labels[np.isin(f, g).all(1)] = i
    if (labels < 0).any():
        raise ValueError("Unassigned triangle")
    return f, labels


def order(points, faces, labels, names, rules):
    from core.groom.fibre_contact import Support

    results = {}
    for label, near, far, angles, start, end in rules:
        queries = []
        for group in [near, far]:
            f = faces[np.isin(labels, [names.index(k) for k in group])]
            indices, inv = np.unique(f, return_inverse=True)
            queries.append(Support([(points[indices], inv.reshape(-1, 3))]))
        for yaw in angles:
            y, x = np.mgrid[start:end:2, -250:250:0.35]
            a = np.radians(yaw)
            rays = x.ravel()[:, None] * np.array([np.cos(a), 0, -np.sin(a)])
            rays[:, 1] = y.ravel()
            axis = np.array([np.sin(a), 0, np.cos(a)])
            front, back = (scene.depth(rays, axis) for scene in queries)
            both = np.isfinite(front) & np.isfinite(back)
            results[f"{label}/{yaw}"] = [
                int(both.sum()),
                int((both & (front < back - 1e-3)).sum()),
            ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("source", type=Path, help="Solved mass directory with flow.npz")
    parser.add_argument("branches", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_bytes())
    args.out.mkdir(parents=True)
    model, rig = portrait(recipe, "high")
    attach(model, rig, recipe, None)
    make(model, rig, recipe, args.source, args.branches, args.out)


if __name__ == "__main__":
    main()
