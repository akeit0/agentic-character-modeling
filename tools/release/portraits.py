"""Build expression-preserving portrait GLBs. All coordinates are in metres."""

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from core.asset import DTYPES, Asset
from core.glb import extend, write

HERE = Path(__file__).resolve().parent
PROFILES = json.loads((HERE / "layers.json").read_bytes())
LAYERS = ("base", "hair", "accessories")


def topology(xyz, faces):
    a, b, c = xyz[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = len(xyz)
    if not len(area) or area.min() <= 1e-15:
        raise ValueError("Degenerate triangle")
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("Repeated face")
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    lo, hi = np.sort(edges, axis=1).T
    ids, rev, counts = np.unique(lo * n + hi, return_inverse=True, return_counts=True)
    sense = np.bincount(rev.ravel(), np.where(edges[:, 0] == lo, 1, -1))
    if counts.max() > 2 or np.any(abs(sense) > 1):
        raise ValueError("Non-manifold edge or inconsistent winding")
    graph = coo_matrix((np.ones(len(lo)), (lo, hi)), shape=(n, n))
    used = len(np.unique(faces))
    islands = connected_components(graph, directed=False, return_labels=False) - (
        n - used
    )
    return {
        "islands": int(islands),
        "boundary": int(sum(counts == 1)),
        "euler": int(used - len(ids) + len(faces)),
    }


def clip(attrs, faces, level):
    """Clip at the bust. Interpolate a crossing edge only once for both faces."""
    p = attrs["POSITION"]
    side = p[:, 1] >= level
    keep = side[faces]
    result = faces[keep.all(1)].tolist()
    edges = {}

    def cross(i, j):
        if p[i, 1] == level:
            return i
        if p[j, 1] == level:
            return j
        edge = tuple(sorted((i, j)))
        return edges.setdefault(edge, len(p) + len(edges))

    for tri in faces[keep.any(1) & ~keep.all(1)]:
        polygon = []
        for i, j in zip(tri, np.roll(tri, -1), strict=True):
            if side[i]:
                polygon.append(i)
            if side[i] != side[j]:
                polygon.append(cross(i, j))
        polygon = list(dict.fromkeys(polygon))
        for k in range(2, len(polygon)):
            result.append([polygon[0], polygon[k - 1], polygon[k]])
    if edges:
        i, j = np.array(list(edges)).T
        t = ((level - p[i, 1]) / (p[j, 1] - p[i, 1]))[:, None]
        for key, arr in attrs.items():
            if key == "JOINTS_0" and not np.array_equal(arr[i], arr[j]):
                raise ValueError("Choose a hem inside one joint palette")
            x = arr[i] * (1 - t) + arr[j] * t
            if key == "NORMAL":
                x /= np.linalg.norm(x, axis=1, keepdims=True)
            if arr.dtype.kind != "f":
                x = np.rint(x)
            attrs[key] = np.concatenate([arr, x.astype(arr.dtype)])
    if not result:
        raise ValueError("Layer below the hem")
    return np.array(result, dtype=np.int64)


def reduce_shell(attrs, f, budget):
    from scipy.spatial import cKDTree

    from character.body_review import self_hits

    p = attrs["POSITION"]
    before = topology(p, f)
    locked = np.zeros(len(p), dtype="<u4")
    original_hits = len(self_hits(p * 1000, f))
    while budget < len(f):
        payload = b"".join(
            [
                np.array([len(attrs["POSITION"]), budget], "<u4").tobytes(),
                attrs["POSITION"].astype("<f4").tobytes(),
                attrs["NORMAL"].astype("<f4").tobytes(),
                locked.tobytes(),
                f.astype("<u4").tobytes(),
            ]
        )
        raw = subprocess.run(
            ["node", HERE / "simplify.mjs"],
            input=payload,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        trial = np.frombuffer(raw, dtype="<u4").astype(np.int64).reshape(-1, 3)
        try:
            after = topology(attrs["POSITION"], trial)
            if before == after:
                hits = self_hits(p * 1000, trial)
                if len(hits) <= original_hits:
                    return trial
                locked[cKDTree(p).query(hits / 1000, k=min(len(p), 12))[1]] = 1
        except ValueError:
            edges = np.sort(np.vstack([trial[:, [i, i - 1]] for i in range(3)]), axis=1)
            pairs, counts = np.unique(edges, axis=0, return_counts=True)
            hot = pairs[counts > 2].ravel()
            tri, counts = np.unique(np.sort(trial, axis=1), axis=0, return_counts=True)
            hot = np.union1d(hot, tri[counts > 1].ravel())
            # Protect the whole one-ring, including the point which disappeared.
            locked[f[np.isin(f, hot).any(axis=1)]] = 1
        budget = round(1.2 * budget) + 1
    return f


def cushion(attrs, settings):
    """A monotone compression on both sides, with a soft edge at the ear cup."""
    p = attrs["POSITION"]

    def fit(points):
        x = points[:, 0]
        radial = np.linalg.norm(
            (points[:, 1:] - settings["centerYZ"]) / settings["radiusYZ"], axis=1
        )
        t = np.clip((radial - 0.92) / 0.69, 0, 1)
        falloff = 1 - t * t * (3 - 2 * t)
        extra = 0.002 * np.logaddexp(0, (abs(x) - settings["insideX"]) / 0.002)
        return x - np.sign(x) * settings["compression"] * falloff * extra

    step = 1e-6
    dx = np.column_stack(
        [(fit(p + e) - fit(p - e)) / (2 * step) for e in step * np.eye(3)]
    )
    if dx[:, 0].min() <= 0:
        raise ValueError("Inverted pad support")
    # Covectors transform by the inverse transpose of the local Jacobian.
    n = attrs["NORMAL"]
    n[:, 0] /= dx[:, 0]
    n[:, 1:] -= dx[:, 1:] * n[:, 0, None]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    p[:, 0] = fit(p)


def geometry(src, m, profile):
    name = m["name"]
    (q,) = m["primitives"]
    f = src.array(q["indices"]).reshape(-1, 3)
    size = len(f)
    attrs = {k: src.array(v) for k, v in q["attributes"].items()}
    changed = False
    if name == profile.get("earPad", {}).get("mesh"):
        if q.get("targets"):
            raise ValueError("Do not compress a morph surface")
        cushion(attrs, profile["earPad"])
        changed = True
    if "cut" in profile and attrs["POSITION"][:, 1].min() < profile["cut"]:
        if q.get("targets"):
            raise ValueError("Do not trim a morph surface")
        f = clip(attrs, f, profile["cut"])
        changed = True
    before = topology(attrs["POSITION"], f)
    budget = profile.get("budget", {}).get(name, len(f))
    if budget < len(f):
        if q.get("targets"):
            raise ValueError("Do not decimate a morph surface")
        # Each physical lock gets a separate budget. Tiny pieces must survive.
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]]])
        n = len(attrs["POSITION"])
        graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        chunks = []
        ids = labels[f[:, 0]]
        for region in np.unique(ids):
            group = f[ids == region]
            index, local = np.unique(group, return_inverse=True)
            subset = {k: v[index] for k, v in attrs.items()}
            want = max(80, round(budget * len(group) / len(f)))
            chunks.append(index[reduce_shell(subset, local.reshape(-1, 3), want)])
        f = np.vstack(chunks)
        changed = True
        if before != topology(attrs["POSITION"], f):
            raise ValueError("Surface topology changed")
    used, inverse = np.unique(f, return_inverse=True)
    if len(used) != len(attrs["POSITION"]):
        if q.get("targets"):
            raise ValueError("Morph vertex mismatch")
        attrs = {k: v[used] for k, v in attrs.items()}
        f = inverse.reshape(-1, 3)
        changed = True
    return (attrs, f) if changed else None, dict(
        source=size, triangles=len(f), vertices=len(used), **before
    )


def subset(src, groups, geometry, layer, path, *, generator="Agentic Character Modeling"):
    """Trace only live dependencies. Keep the same bind matrices on every layer."""
    d = src.doc
    out = {
        "asset": {
            "version": "2.0",
            "generator": generator,
            "copyright": "CC0-1.0",
        },
        "scene": 0,
        "scenes": [{"nodes": []}],
        "buffers": [{}],
        "skins": deepcopy(d["skins"]),
    }
    binary = bytearray()
    put, _view, accessor = extend(out, binary)
    lookup = {}

    def copy(key, index):
        if (key, index) in lookup:
            return lookup[key, index]
        value = deepcopy(d[key][index])
        if key == "bufferViews":
            value["byteOffset"] = len(binary)
            viewdata = src.block(index)
            binary.extend(viewdata)
            binary.extend(bytes(-len(binary) % 4))
        elif key == "accessors":
            items = [value]
            if "sparse" in value:
                items.extend([value["sparse"]["indices"], value["sparse"]["values"]])
            for a in items:
                if "bufferView" in a:
                    a["bufferView"] = copy("bufferViews", a["bufferView"])
        elif key == "images":
            value["bufferView"] = copy("bufferViews", value["bufferView"])
        elif key == "textures":
            value["source"] = copy("images", value["source"])
            if "sampler" in value:
                value["sampler"] = copy("samplers", value["sampler"])
        elif key == "materials":

            def textures(obj):
                for k, v in obj.items():
                    if not isinstance(v, dict):
                        continue
                    if k.endswith("Texture"):
                        v["index"] = copy("textures", v["index"])
                    else:
                        textures(v)

            textures(value)
        elif key == "meshes":
            name = value["name"]
            value.setdefault("extras", {})["layer"] = groups[name]
            (q,) = value["primitives"]
            q["material"] = copy("materials", q["material"])
            if geometry.get(name) is None:
                q["indices"] = copy("accessors", q["indices"])
                for data in [q["attributes"], *q.get("targets", [])]:
                    for k, idx in data.items():
                        data[k] = copy("accessors", idx)
            else:
                value["extras"].pop("quadPairs", None)
                attrs, f = geometry[name]
                q["indices"] = accessor(
                    f.ravel(), "<u2" if f.max() < 65536 else "<u4", 34963
                )
                for k, idx in q["attributes"].items():
                    orig = d["accessors"][idx]
                    q["attributes"][k] = accessor(
                        attrs[k],
                        DTYPES[orig["componentType"]],
                        bounds=k == "POSITION",
                        normalized=orig.get("normalized", False),
                    )
        result = put(key, value)
        lookup[key, index] = result
        return result

    nodes = {}
    for i, node in enumerate(d["nodes"]):
        n = deepcopy(node)
        if "mesh" in n:
            name = d["meshes"][n["mesh"]]["name"]
            if layer != "portrait" and groups[name] != layer:
                continue
            n["mesh"] = copy("meshes", n["mesh"])
            n["name"] = groups[name].title() + "_" + name
            n["extras"] = {"layer": groups[name]}
        nodes[i] = put("nodes", n)
    for n in out["nodes"]:
        if "children" in n:
            ids = [nodes[j] for j in n.pop("children") if j in nodes]
            if ids:
                n["children"] = ids
    out["scenes"][0]["nodes"] = [
        nodes[i] for i in d["scenes"][d["scene"]]["nodes"] if i in nodes
    ]
    for s in out["skins"]:
        s["joints"] = [nodes[j] for j in s["joints"]]
        if "skeleton" in s:
            s["skeleton"] = nodes[s["skeleton"]]
        s["inverseBindMatrices"] = copy("accessors", s["inverseBindMatrices"])
    extensions = sorted({k for m in out["materials"] for k in m.get("extensions", {})})
    if extensions:
        out["extensionsUsed"] = extensions
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, out, binary)
    return verify(src, path)


def verify(src, path):
    model = Asset(path)
    original = {m["name"]: m for m in src.doc["meshes"]}
    total = 0
    for m in model.doc["meshes"]:
        (q,) = m["primitives"]
        f = model.array(q["indices"]).reshape(-1, 3)
        p = model.array(q["attributes"]["POSITION"])
        if len(np.unique(f)) != len(p):
            raise ValueError("Unused vertices")
        total += len(f)
        old = original[m["name"]]["primitives"][0]
        if old.get("targets"):
            for a, b in zip(
                [old["attributes"], *old["targets"]],
                [q["attributes"], *q["targets"]],
                strict=True,
            ):
                for k, i in a.items():
                    if not np.array_equal(src.array(i), model.array(b[k])):
                        raise ValueError("Changed acting data")
    return {"bytes": path.stat().st_size, "triangles": total, "sha256": model.sha}


def make(key, source, dest, split=True):
    profile = PROFILES[key]
    src = Asset(source)
    layers = [g for g in (*LAYERS, "headphones") if g in profile]
    groups = {name: g for g in layers for name in profile[g].split()}
    meshes = src.doc["meshes"]
    if set(groups) != {m["name"] for m in meshes} or len(groups) != sum(
        len(profile[g].split()) for g in layers
    ):
        raise ValueError("Assign each mesh to exactly one layer")
    geometry_map = {}
    report = {}
    for m in meshes:
        name = m["name"]
        try:
            geometry_map[name], report[name] = geometry(src, m, profile)
        except Exception as e:
            raise ValueError(key + "/" + name) from e
    stats = {}
    for part in ["portrait", *layers] if split else ["portrait"]:
        stats[part] = subset(src, groups, geometry_map, part, dest / (part + ".glb"))
    data = {"id": key, "sourceSHA256": src.sha, "meshes": report, "files": stats}
    (dest / "report.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(key, stats["portrait"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", choices=PROFILES)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    make(args.character, args.source, args.out)
