"""Sweep a measured short bob around a fitted head, preserving its original GLB."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .first_fit import PROJECT, digest, save


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def courses(spec):
    for item in spec["strands"]:
        for sign in [1, -1] if item.get("pair") else [1]:
            path = np.array(item["path"], float)
            path[:, 0] *= sign
            yield item["name"] + ("R" if sign < 0 else ""), sign * item["angle"], path
    m = spec["mantle"]
    for theta in m["innerAngles"]:
        for sign in [1, -1]:
            y, rx, rz, z, depth = np.array(m["inner"], float).T
            tip = np.clip((y - 325) / 109, 0, 1) ** 2
            t = np.deg2rad(sign * (theta + 6 * tip))
            width = 0.31 * rx * np.clip((y - y[0]) / 70, 0, 1) * (1 - tip**2)
            y += 5 * np.cos(theta) * tip
            path = np.c_[rx * np.sin(t), y, z + rz * np.cos(t), width, depth]
            yield "inner" + str(sign * theta), theta * sign, path
    for group in ["fans", "overlays"]:
        for theta, ratio, sweep, turn, dy, gain in m[group]:
            for sign in [1, -1] if theta < 180 else [1]:
                y, rx, rz, z, weight, depth = np.array(m["rings"], float).T
                tip = np.clip((y - 265) / 169, 0, 1) ** 2
                t = np.deg2rad(
                    sign
                    * (
                        theta
                        + sweep * np.sin(np.pi * np.clip(y / 430, 0, 1))
                        + turn * tip
                    )
                )
                scale = 1 + (gain - 1) * tip
                if group == "overlays":
                    # A shorter outer leaf samples the envelope at its own
                    # height. Scaling the tip radius folds the return back.
                    level = y + dy * np.clip((y - 104) / 330, 0, 1)
                    rx, rz, z = PchipInterpolator(y[1:], np.c_[rx, rz, z][1:])(level).T
                    rx[0], rz[0], z[0] = 3, 3, 14
                    scale = 1 + np.clip((y + 10) / 155, 0, 1) * gain
                    scale += tip * m["tipLift"]
                    depth *= 0.46
                    y = level
                    weight *= 1 - tip * 0.45
                else:
                    y += dy * tip
                path = np.c_[
                    rx * scale * np.sin(t),
                    y,
                    z + rz * scale * np.cos(t),
                    rx * ratio * weight,
                    depth,
                ]
                yield group + str(sign * theta), theta * sign, path


def loft(path, angle, rows=69, cols=32):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1))]
    arc /= arc[-1]
    curve = CubicSpline(arc, path[:, :3], bc_type="natural")
    t = np.linspace(0, 1, rows)
    p = curve(t)
    tangent = unit(curve(t, 1))
    width, depth = PchipInterpolator(arc, path[:, 3:])(t).T
    # Keep the frame continuous as a returning tip becomes horizontal.
    phi = np.deg2rad(angle)
    axis = np.array([np.cos(phi), 0, -np.sin(phi)])
    w = np.empty_like(tangent)
    mid = rows // 2
    w[mid] = unit(axis - tangent[mid] * (axis @ tangent[mid]))
    for step in (-1, 1):
        for j in range(mid + step, rows if step > 0 else -1, step):
            v = tangent[j]
            side = w[j - step]
            w[j] = unit(side - v * (side @ v))
    n = np.cross(w, tangent)
    a = np.arange(cols) * np.pi * 2 / cols
    u, b = np.sin(a), np.cos(a)
    surface = (
        p[:, None, :]
        + (width[:, None] * u)[..., None] * w[:, None, :]
        + (depth[:, None] * b)[..., None] * n[:, None, :]
    )
    # Use a single pole at each end and a wrapped ring between them.
    surface[0] = p[0]
    surface[-1] = p[-1]
    ids = np.zeros((rows, cols), int)
    ids[1:-1] = np.arange((rows - 2) * cols).reshape(-1, cols) + 1
    ids[-1] = ids[-2, -1] + 1
    left, right = ids[:-1], np.roll(ids[:-1], -1, axis=1)
    down, diag = ids[1:], np.roll(ids[1:], -1, axis=1)
    tri = np.concatenate(
        [np.stack([left, right, down], -1)[1:], np.stack([right, diag, down], -1)[:-1]]
    ).reshape(-1, 3)
    idx = np.r_[0, np.arange(cols, (rows - 1) * cols), (rows - 1) * cols]
    xyz = surface.reshape(-1, 3)[idx]
    uv = np.stack(np.broadcast_arrays(u, t[:, None]), axis=-1).reshape(-1, 2)[idx]
    return xyz, tri, uv, np.tile(b, rows)[idx], p


def rgb(value):
    return np.array(list(bytes.fromhex(value)), float)


def paint(spec, p, uv, outer, i):
    palette = {k: rgb(v) for k, v in spec["palette"].items()}
    u, t = uv.T
    y = p[:, 1]
    tone = np.clip(
        0.35 + 0.61 * outer + 0.12 * np.sin(4 * u + i) - 0.32 * np.cos(5 * t), 0, 1
    )
    color = palette["shade"] + (palette["base"] - palette["shade"]) * tone[:, None]
    light = 0.24 * np.cos(u * 4 + i * 0.7) ** 4 + 0.48 * t**3
    color += (palette["light"] - color) * light[:, None]
    # Broad reflected ribbon shared by the locks. Split into smaller glints.
    v = (y - 104 - 13 * np.cos(p[:, 0] / 90) - 6 * np.cos(7 * u + i)) / 13
    g = np.exp(-v * v) * np.clip(outer, 0, 1) * (0.3 + 0.7 * np.cos(u * 4 + i) ** 4)
    color += (palette["shine"] - color) * g[:, None]
    c = np.clip(color / 255, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_glb(source, out, parts, paths, spec):
    from core.asset import Asset

    asset = Asset(source)
    doc = asset.doc
    append = asset.accessor
    profile = doc["extras"]["portrait"]
    nodes = doc["nodes"]
    head = next(i for i, n in enumerate(nodes) if n["name"] == "Head")
    parents = {j: i for i, n in enumerate(nodes) for j in n.get("children", [])}
    rel = np.zeros(3)
    node = head
    while node is not None:
        rel += nodes[node].get("translation", [0] * 3)
        node = parents.get(node)
    doc["materials"].append(
        {
            "name": "Bob",
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.6},
            "extensions": {"KHR_materials_unlit": {}},
        }
    )
    pos = []
    faces = []
    colors = []
    tex = []
    offset = 0
    for p, f, c, uv in parts:
        pos.append((p - profile["origin"]) * [1, -1, 1] * profile["scale"] - rel)
        faces.append(f[:, ::-1] + offset)
        colors.append(c)
        tex.append(uv)
        offset += len(p)
    p = np.vstack(pos)
    f = np.vstack(faces)
    a, b, c = p[f].transpose(1, 0, 2)
    normal = np.zeros_like(p)
    np.add.at(normal, f, np.cross(b - a, c - a)[:, None, :])
    attrs = {
        "POSITION": append(p, bounds=True),
        "NORMAL": append(unit(normal)),
        "COLOR_0": append(np.vstack(colors)),
        "TEXCOORD_0": append(np.vstack(tex)),
    }
    primitive = {
        "attributes": attrs,
        "indices": append(f.ravel(), "<I", 34963),
        "material": len(doc["materials"]) - 1,
    }
    # Separate cheek clearance on each side. Keep the roots fixed and let the
    # short locks slide over the cheeks as pressure builds in the player.
    primitive["targets"] = []
    for sign in [1, -1]:
        delta = []
        for (xyz, tri, _, uv), row in zip(parts, paths, strict=True):
            lift = spec["cheekLift"].get(row["name"].removesuffix("R"))
            d = np.zeros_like(xyz)
            if lift and sign * xyz[-1, 0] > 0:
                start, end, x, z = lift
                t = np.clip((uv[:, 1] - start) / (end - start), 0, 1)
                d = (t * t * (3 - 2 * t))[:, None] * [x * sign, 0, z]
                for amount in (0.5, 1):
                    if check_surface(xyz + amount * d, tri):
                        raise ValueError(f"Cheek lift folds {row['name']}")
            delta.append(d)
        primitive["targets"].append(
            {
                "POSITION": append(
                    np.vstack(delta) * profile["scale"], bounds=True, sparse=True
                )
            }
        )
    doc["meshes"].append(
        {
            "name": "Bob",
            "primitives": [primitive],
            "weights": [0, 0],
            "extras": {"targetNames": ["CheekLiftL", "CheekLiftR"]},
        }
    )
    nodes[head].setdefault("children", []).append(len(nodes))
    nodes.append(
        {
            "name": "Bob",
            "mesh": len(doc["meshes"]) - 1,
            "extras": {
                "lockVertices": len(parts[0][0]),
                "ink": "#" + spec["palette"]["line"],
            },
        }
    )
    asset.save(out)


def check_surface(p, f):
    """Each swept lock must close around both poles without folding back."""
    a, b, c = p[f].transpose(1, 0, 2)
    raw = np.cross(b - a, c - a)
    if np.min(np.linalg.norm(raw, axis=1)) < 1e-8:
        raise ValueError("Collapsed lock triangle")
    normals = unit(raw)
    edges = np.sort(np.stack([f, np.roll(f, 1, 1)], 2).reshape(-1, 2), 1)
    key = edges[:, 0].astype(np.int64) * len(p) + edges[:, 1]
    order = np.argsort(key).reshape(-1, 2)
    if not np.array_equal(key[order[:, 0]], key[order[:, 1]]) or len(
        np.unique(key)
    ) != len(order):
        raise ValueError("Open or non-manifold lock")
    left, right = normals[order // 3].transpose(1, 0, 2)
    return int(np.sum(np.sum(left * right, axis=1) <= 0))


def contacts(source, parts, paths):
    from core.expressions import mix
    from core.face.contact import cross_edges, crossings, edges
    from core.face.ocular import displaced

    from .face_checks import decode

    meshes, profile = decode(source)
    keys = ["Skin", "Ears", "Kohl", "Lashes", "Brows", "Sclera", "IrisL", "IrisR"]
    verts = np.vstack([p for p, *_ in parts])
    faces = np.vstack([f + i * len(p) for i, (p, f, *_) in enumerate(parts)])
    # Reuse the same topology for all expressions. Hair is rigid in head space.
    indices = edges(faces)
    # A lock can start within a larger one, but must join the rest of the
    # volume. Build the graph from actual edge/triangle crossings.
    count = len(parts[0][0])
    owners = faces[:, 0] // count
    linked = [set() for _ in parts]
    for i, (p, tri, *_) in enumerate(parts):
        other = owners != i
        _, hits = cross_edges(p, edges(tri), verts, faces[other])
        for j in np.unique(owners[other][hits]):
            linked[i].add(j)
            linked[j].add(i)
    seen = set()
    todo = [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(linked[i] - seen)
    if len(seen) != len(parts):
        raise ValueError(
            f"Detached locks: {[row['name'] for i, row in enumerate(paths) if i not in seen]}"
        )
    report = {}
    for key in keys:
        mesh = meshes[key]
        other = edges(mesh.f)
        tested = set()
        for mood in ["neutral", *profile["expressions"]]:
            for blink in [0, 0.5, 1]:
                weights = mix(profile, {mood: 1}, {}, [blink, blink], 0)
                signature = tuple(weights.get(k, 0) for k in mesh.morph)
                if signature in tested:
                    continue
                tested.add(signature)
                pos, _ = displaced(mesh, weights)
                (e, _), (g, _) = crossings(verts, faces, pos, mesh.f, indices, other)
                if len(e) + len(g):
                    locks = np.unique(np.r_[e[:, 0], g[:, 0]] // len(parts[0][0]))
                    raise ValueError(
                        (key, mood, blink, [paths[i]["name"] for i in locks])
                    )
        report[key] = len(tested)
    return report


def build(root, folder):
    spec = json.loads((root / "bob.json").read_text(encoding="utf-8-sig"))
    book = json.loads((root / "views.json").read_bytes())
    if digest(root / book["sheet"]) != spec["sheetSha256"]:
        raise ValueError("Re-register the hair paths against this sheet")
    sys.path.insert(0, str(PROJECT))
    parts = []
    paths = []
    for i, (name, angle, path) in enumerate(courses(spec)):
        p, f, uv, b, guide = loft(path, angle)
        if check_surface(p, f):
            raise ValueError(f"Fold in {name}")
        colors = paint(spec, p, uv, b, i)
        paths.append(
            {"name": name, "guide": guide.round(3), "vertices": len(p), "faces": len(f)}
        )
        parts.append((p, f, colors, uv))
    source = folder / "head.glb"
    tested = contacts(source, parts, paths)
    save(
        folder / "groom-checks.json",
        {
            "locks": len(parts),
            "connected": True,
            "folds": 0,
            "faceCrossings": 0,
            "uniqueMorphStates": tested,
        },
    )
    write_glb(source, folder / "groom.glb", parts, paths, spec)
    save(
        folder / "groom.json",
        {
            "sha256": digest(folder / "groom.glb"),
            "head": digest(source),
            "spec": digest(root / "bob.json"),
            "paths": paths,
            "fit": spec["fit"],
            "check": spec["check"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("person", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.person, args.folder)
