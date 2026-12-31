"""Pack meshes, sparse shape keys, textures and a common skeleton in glTF 2."""

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .mesh import BASIS, linear, normals, unit


def targets(mesh, base, parents, lit, scale):
    """Sparse position and normal deltas for the same physical pose.

    A residual such as half closure only makes sense on its parents.
    Evaluate the triangle normals on that complete surface. Subtract
    the parent normals as they will actually be stored, including the
    sparsity threshold, independently of dictionary order.
    """
    positions = {}
    for key, displacement in mesh.morph.items():
        dp = displacement * BASIS * scale
        moving = np.max(abs(dp), axis=1) > 2e-7
        if moving.any():
            dp[~moving] = 0
            positions[key] = dp

    if lit and positions:
        n0 = normals(mesh.p, mesh.f)
        gain = mesh.attrs.get("normalGain", 1)
    pending = set()
    done = {}

    def evaluate(key):
        if key in done:
            return done[key]
        if key in pending:
            raise ValueError(f"Cyclic shape parent for {key}")
        pending.add(key)
        dp = positions[key].copy()
        parent_delta = 0.0
        for parent, weight in parents.get(key, {}).items():
            if parent in positions:
                dp += weight * positions[parent]
                parent_delta += weight * evaluate(parent)
        posed = normals(mesh.p + dp * BASIS / scale, mesh.f)
        new = unit(base + gain * (posed - n0))
        d = (new - base) * BASIS - parent_delta
        d[np.max(abs(d), axis=1) < 0.001] = 0
        pending.remove(key)
        done[key] = d
        return d

    for k, v in positions.items():
        yield k, v, evaluate(k) if lit else None


def container(license_id):
    doc = {
        "asset": {
            "version": "2.0",
            "generator": "agentic-character-modeling",
        },
        "buffers": [{}],
        "scene": 0,
        "scenes": [{"nodes": []}],
        **{k: [] for k in ["bufferViews", "accessors", "nodes"]},
    }
    binary = bytearray()
    if license_id:
        doc["asset"]["copyright"] = license_id
    return doc, binary, *extend(doc, binary)


def extend(doc, binary):
    """Append new data to an empty container or an imported model."""

    def put(key, value):
        bucket = doc.setdefault(key, [])
        bucket.append(value)
        return len(bucket) - 1

    def view(data, target=None):
        row = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target:
            row["target"] = target
        binary.extend(data)
        binary.extend(bytes(-len(binary) % 4))
        return put("bufferViews", row)

    def accessor(src, dtype="<f", target=34962, bounds=False, normalized=False, sparse=False):
        v = np.asarray(src, dtype=dtype)
        if not np.isfinite(v).all():
            raise ValueError("Non-finite accessor")
        n = len(v)
        width = v.size // n
        entry = {
            "count": n,
            "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[width],
            "componentType": {"f": 5126, "B": 5121, "H": 5123, "I": 5125}[v.dtype.char],
        }
        if bounds:
            entry.update(
                min=v.reshape(n, -1).min(0).tolist(),
                max=v.reshape(n, -1).max(0).tolist(),
            )
        if normalized:
            entry["normalized"] = True
        if sparse:
            ids = np.where(np.any(v != 0, 1))[0]
            if len(ids) == 0:
                return put("accessors", entry)
            if len(ids) < 0.72 * n:
                small = ids.max() < 65536
                ind = view(ids.astype("<H" if small else "<I").tobytes())
                data = view(v[ids].tobytes())
                entry["sparse"] = {
                    "count": len(ids),
                    "indices": {
                        "bufferView": ind,
                        "componentType": 5123 if small else 5125,
                    },
                    "values": {"bufferView": data},
                }
                return put("accessors", entry)
        entry["bufferView"] = view(v.tobytes(), target)
        return put("accessors", entry)

    return put, view, accessor


def write(filename, doc, binary):
    doc["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with Path(filename).open("wb") as f:
        f.write(
            struct.pack(
                "<4sIII4s",
                b"glTF",
                2,
                len(header) + len(binary) + 28,
                len(header),
                b"JSON",
            )
        )
        f.write(header)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        f.write(binary)


def export(filename, model, rig, performances=()):
    meshes, materials, images = model.meshes, model.materials, model.images
    scale = model.scale

    def world(p):
        return (p - model.origin) * BASIS * scale

    doc, binary, put, view, accessor = container(model.recipe.get("license"))
    textures = {}
    for name, img in (images or {}).items():
        b = io.BytesIO()
        Image.fromarray(np.clip(np.rint(img), 0, 255).astype("B")).save(b, format="PNG")
        index = put(
            "images",
            {"name": name, "bufferView": view(b.getvalue()), "mimeType": "image/png"},
        )
        textures[name] = put("textures", {"source": index})
    extensions = set()
    mat = {}
    for name, params in materials.items():
        m = {"name": name, "doubleSided": params.get("twoSided", True)}
        pbr = m["pbrMetallicRoughness"] = {
            "metallicFactor": params.get("metal", 0.0),
            "roughnessFactor": params.get("rough", 0.76),
        }
        if params.get("color"):
            pbr["baseColorFactor"] = [
                *linear(params["color"]).tolist(),
                params.get("alpha", 1.0),
            ]
        if "map" in params:
            pbr["baseColorTexture"] = {"index": textures[params["map"]]}
        if "surface" in params:
            pbr["metallicRoughnessTexture"] = {"index": textures[params["surface"]]}
        if "normal" in params:
            m["normalTexture"] = {
                "index": textures[params["normal"]],
                "scale": params.get("amount", 0.3),
            }
        if "emissive" in params:
            m["emissiveFactor"] = params.get("glow", [0.15] * 3)
            m["emissiveTexture"] = {"index": textures[params["emissive"]]}
        if "alpha" in params:
            m["alphaMode"] = "BLEND"
        ext = {}
        if params.get("unlit"):
            ext["KHR_materials_unlit"] = {}
        if "specular" in params:
            ext["KHR_materials_specular"] = {"specularFactor": params["specular"]}
        if "anisotropy" in params:
            ext["KHR_materials_anisotropy"] = {
                "anisotropyStrength": params["anisotropy"],
                "anisotropyRotation": params.get("angle", 0),
            }
        if "sheen" in params:
            ext["KHR_materials_sheen"] = {
                "sheenColorFactor": params["sheen"],
                "sheenRoughnessFactor": params.get("fuzz", 0.52),
            }
        if ext:
            extensions.update(ext)
            m["extensions"] = ext
        mat[name] = put("materials", m)
    if extensions:
        doc["extensionsUsed"] = sorted(extensions)

    roots = doc["scenes"][0]["nodes"]
    if rig:
        nodes = {}
        points = {}
        bind = []
        for name, parent, position in rig["joints"]:
            v = world(np.array(position))
            points[name] = v
            q = v - points[parent] if parent else v
            node = put("nodes", {"name": name, "translation": q.tolist()})
            nodes[name] = node
            if parent:
                doc["nodes"][nodes[parent]].setdefault("children", []).append(node)
            else:
                roots.append(node)
            matrix = np.eye(4)
            matrix[3, :3] = -v
            bind.append(matrix.ravel())
        doc["skins"] = [
            {
                "joints": list(nodes.values()),
                "skeleton": roots[0],
                "inverseBindMatrices": accessor(bind, target=None),
            }
        ]
        doc["extras"] = {"portrait": rig["profile"]}
    for name, m in meshes.items():
        p = m.p
        n = unit(m.normal())
        n[np.linalg.norm(n, axis=1) < 0.5] = [0, 0, 1]
        attr = {
            "POSITION": accessor(world(p), bounds=True),
            "NORMAL": accessor(n * BASIS),
        }
        if m.rgb is not None:
            # 16-bit linear colors preserve fine variations in dark fabric.
            attr["COLOR_0"] = accessor(
                np.rint(
                    np.column_stack(
                        [
                            np.clip(linear(m.rgb), 0, 1),
                            m.attrs.get("opacity", np.ones(len(p))),
                        ]
                    )
                    * 65535
                ),
                "<H",
                normalized=True,
            )
        if m.uv is not None:
            attr["TEXCOORD_0"] = accessor(m.uv)
        if "tangent" in m.attrs:
            attr["TANGENT"] = accessor(m.attrs["tangent"])
        primitive = {
            "attributes": attr,
            "indices": accessor(m.f.ravel(), "<H" if len(p) < 65536 else "<I", 34963),
            "material": mat[m.material or name],
        }
        obj = {"name": name, "primitives": [primitive]}
        pairs = len(m.quads) if m.quads is not None else m.pairs
        if pairs:
            obj["extras"] = {"quadPairs": pairs}
        node = {"name": name, "mesh": put("meshes", obj)}
        if rig:
            weights = m.attrs["weights"]
            joints = m.attrs["joints"]
            if np.max(abs(weights.sum(1) - 1)) > 1e-5:
                raise ValueError(name + " weights")
            attr["JOINTS_0"] = accessor(
                np.where(weights > 0, joints, 0), "<B" if len(nodes) < 256 else "<H"
            )
            attr["WEIGHTS_0"] = accessor(weights)
            node["skin"] = 0
        roots.append(put("nodes", node))
        keys = []
        lit = not materials[m.material or name].get("unlit")
        parents = rig["profile"].get("parents", {})
        for key, dp, delta in targets(m, n, parents, lit, scale):
            target = {"POSITION": accessor(dp, bounds=True, sparse=True)}
            if delta is not None and np.any(delta):
                target["NORMAL"] = accessor(delta, sparse=True)
            primitive.setdefault("targets", []).append(target)
            keys.append(key)
        if keys:
            obj["weights"] = [0] * len(keys)
            obj.setdefault("extras", {})["targetNames"] = keys

    if performances:
        from .motion import bake

        for motion in performances:
            bake(doc, accessor, motion)
    write(filename, doc, binary)
    print(
        filename,
        sum(len(m.f) for m in meshes.values()),
        "tri",
        round(len(binary) / 1e6, 2),
        "MB",
    )
