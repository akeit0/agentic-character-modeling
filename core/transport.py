"""Carry mesh attributes and the rest rig through the same change of shape.

Positions move as points. A corrective is the residual *after its parents*.
Normals transform as covectors. Never add a point displacement to a delta.
"""

import numpy as np

from .mesh import unit


def jacobian(field, p, step=0.035):
    # Central differences are evaluated in the same registered units on every rig.
    return np.stack([(field(p + d) - field(p - d)) / (2 * step) for d in step * np.eye(3)], axis=-1)


def covectors(j, n):
    # J^-T n, with no assumption that J is a rotation.
    return unit(np.linalg.solve(j.transpose(0, 2, 1), n[:, :, None])[:, :, 0])


def rest_matrices(doc):
    from scipy.spatial.transform import Rotation

    matrices = []
    parents = {}
    for i, n in enumerate(doc["nodes"]):
        if "matrix" in n:
            mat = np.array(n["matrix"], float).reshape(4, 4).T
        else:
            mat = np.eye(4)
            mat[:3, 3] = n.get("translation", [0, 0, 0])
            mat[:3, :3] = Rotation.from_quat(n.get("rotation", [0, 0, 0, 1])).as_matrix() * n.get(
                "scale", [1, 1, 1]
            )
        matrices.append(mat)
        for j in n.get("children", []):
            if j in parents:
                raise ValueError("A joint has multiple parents")
            parents[j] = i
    world = {}

    def pose(i, chain):
        if i in chain:
            raise ValueError("Cycle in joint hierarchy")
        if i not in world:
            world[i] = pose(parents[i], chain | {i}) @ matrices[i] if i in parents else matrices[i]
        return world[i]

    return np.stack([pose(i, set()) for i in range(len(matrices))]), parents


def move_bind(asset, frame, field):
    d = asset.doc
    rest, parents = rest_matrices(d)
    changed = np.zeros((len(rest), 3))
    joints = np.unique([i for sk in d["skins"] for i in sk["joints"]])
    p = frame.local(rest[joints, :3, 3])
    mapped = (
        field.joints(p, [d["nodes"][i].get("name", "") for i in joints])
        if hasattr(field, "joints")
        else field(p)
    )
    changed[joints] = (mapped - p) * frame.basis * frame.scale
    local = {}
    for i in joints:
        parent = parents.get(i)
        offset = changed[i].copy()
        if parent is not None:
            offset = np.linalg.solve(rest[parent, :3, :3], offset - changed[parent])
        if not offset.any():
            continue
        node = d["nodes"][i]
        if "matrix" in node:
            node["matrix"][12:15] = (node["matrix"][12:15] + offset).tolist()
        else:
            node["translation"] = (node.get("translation", [0, 0, 0]) + offset).tolist()
        local[int(i)] = offset
    done = {}
    for sk in d["skins"]:
        index = sk["inverseBindMatrices"]
        if index in done:
            if done[index] != sk["joints"]:
                raise ValueError("Shared inverse bind matrices with distinct joint sets")
            continue
        done[index] = sk["joints"]
        inv = asset.array(index).reshape(-1, 4, 4).transpose(0, 2, 1)
        inv[:, :3, 3] -= np.einsum("ijk,ik->ij", inv[:, :3, :3], changed[sk["joints"]])
        asset.replace(index, inv.transpose(0, 2, 1).reshape(-1, 16))
    handled = {}
    for animation in d.get("animations", []):
        for ch in animation["channels"]:
            target = ch["target"]
            if target["path"] != "translation":
                continue
            entry = animation["samplers"][ch["sampler"]]
            idx = entry["output"]
            drift = local.get(target["node"], np.zeros(3))
            if idx in handled and not np.array_equal(handled[idx], drift):
                raise ValueError("Split translation tracks shared by different pivots first")
            if idx not in handled and drift.any():
                values = asset.array(idx)
                if entry.get("interpolation") == "CUBICSPLINE":
                    values[1::3] += drift
                else:
                    values += drift
                asset.replace(idx, values)
            handled[idx] = drift
    return {d["nodes"][i]["name"]: float(np.linalg.norm(changed[i]) * 1000) for i in local}


def targets(asset, field, frame, names, entries, parents, p, n, q, m):
    # Deltas are read before any writes so input order need not match the
    # dependency graph. A shape key may depend on other corrective keys.
    source = {}
    for k, t in zip(names, entries, strict=True):
        source[k] = (
            asset.array(t["POSITION"]) * frame.basis / frame.scale,
            asset.array(t["NORMAL"]) * frame.basis if "NORMAL" in t else np.zeros_like(p),
        )
    result = {}

    def carry(k, trail):
        if k in result:
            return result[k]
        if k in trail:
            raise ValueError(f"Cyclic corrective {k}")
        deps = {a: b for a, b in parents.get(k, {}).items() if a in source}
        dp, dn = (x.copy() for x in source[k])
        base = q.copy()
        normals = m.copy()
        mask = dp.any(1) | dn.any(1)
        for other, w in deps.items():
            dp += w * source[other][0]
            dn += w * source[other][1]
            a, b = carry(other, trail | {k})
            base += w * a
            normals += w * b
        # Keep the support of the authored corrective. Where its own value
        # is zero the parent(s) have already supplied the complete result.
        out = np.zeros_like(p)
        normal = np.zeros_like(p)
        if mask.any():
            pos = (p + dp)[mask]
            out[mask] = field(pos) - base[mask]
            normal[mask] = covectors(jacobian(field, pos), (n + dn)[mask]) - normals[mask]
            out[~source[k][0].any(1)] = 0
        result[k] = (out, normal)
        return result[k]

    for k, t in zip(names, entries, strict=True):
        dx, dn = carry(k, set())
        asset.replace(t["POSITION"], dx * frame.basis * frame.scale)
        if "NORMAL" in t:
            asset.replace(t["NORMAL"], dn * frame.basis)


def apply(asset, source, field):
    """Update the existing streams, handling shared VRM attributes just once."""
    d = asset.doc
    frame = source.frame
    profile = d.get("extras", {}).get("portrait", {})
    parents = profile.get("parents", {})
    matrices, _ = rest_matrices(d)
    for i, node in enumerate(d["nodes"]):
        if "mesh" in node and not np.allclose(matrices[i], np.eye(4), atol=1e-6):
            raise ValueError("Apply object transforms before fitting a head")
    seen = {}
    health = {}
    for i, _, part in asset.primitives():
        name = d["meshes"][i]["name"]
        attr = part["attributes"]
        idx = attr["POSITION"]
        signature = (attr.get("NORMAL"), part.get("targets", []))
        if idx in seen:
            if seen[idx] != signature:
                raise ValueError("Split shared positions with independent morph streams")
            continue
        seen[idx] = signature
        p = frame.local(asset.array(idx))
        n = asset.array(attr["NORMAL"]) * frame.basis
        # A rigid jaw correction remains rigid under a change of origin.
        # Avoid scaling the two dental arches independently in a blend.
        if name == "Teeth" and "jaw" in profile:
            pivot = source.marks["mouth"][None]
            delta = field(pivot) - pivot
            asset.replace(idx, frame.world(p + delta))
            continue
        q = field(p)
        j = jacobian(field, p)
        sv = np.linalg.svd(j, compute_uv=False)
        health[name] = {
            "minDet": float(np.linalg.det(j).min()),
            "minScale": float(sv.min()),
            "maxScale": float(sv.max()),
        }
        m = covectors(j, n)
        asset.replace(idx, frame.world(q))
        asset.replace(attr["NORMAL"], m * frame.basis)
        if "TANGENT" in attr:
            tangent = asset.array(attr["TANGENT"])
            tangent[:, :3] = (
                unit(np.einsum("ijk,ik->ij", j, tangent[:, :3] * frame.basis)) * frame.basis
            )
            asset.replace(attr["TANGENT"], tangent)
        targets(asset, field, frame, asset.names(i), part.get("targets", []), parents, p, n, q, m)
    bones = move_bind(asset, frame, field)
    if "marks" in profile:
        for k, v in profile["marks"].items():
            profile["marks"][k] = field(np.array([v], float))[0].tolist()
    return {"jacobian": health, "pivotTravelMm": bones}
