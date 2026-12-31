"""Mount an existing hair and clothing rig on a registered head.

Both assets keep their own authoring space. Only the wardrobe crosses
between them. A bare support in the wardrobe is used for seating, not drawn.
"""

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve

from .delivery import Packet
from .face.stitches import boundaries
from .mesh import BASIS, Mesh, join, normals
from .parts import copy_parts
from .replay import seat
from .source import Frame
from .transport import rest_matrices


def space(a):
    return Frame(a.profile["scale"], np.asarray(a.profile["origin"]), BASIS)


def item(a, name):
    (m,) = [m for m in a.doc["meshes"] if m["name"] == name]
    (b,) = m["primitives"]
    p = space(a).local(a.array(b["attributes"]["POSITION"]))
    return Mesh(p, a.array(b["indices"]).reshape(-1, 3), None)


def end_under_collar(a, hem):
    """Shorten a regular hidden body strip at an existing loop, never across the face."""
    shirt = item(a, "Throat")
    rings = boundaries(shirt.f)
    counts = list(map(len, rings))
    if len(counts) != 2 or counts[0] != counts[1] or len(shirt.p) % counts[0]:
        raise ValueError("No complete strip below the neck")
    stride = counts[0]
    levels = shirt.p[:, 1].reshape(-1, stride)
    idx = np.flatnonzero(levels.min(1) > hem)
    if not len(idx):
        return 0
    n = (idx[0] + 1) * stride
    if n == len(shirt.p):
        return 0
    k = int(2 * (n - stride))
    if (shirt.f[:k] >= n).any() or np.any((shirt.f[k:] < n).all(1)):
        raise ValueError("Cut is not a complete edge loop")
    m = next(m for m in a.doc["meshes"] if m["name"] == "Throat")
    b = m["primitives"][0]
    if b.get("targets"):
        raise ValueError("Cannot crop an animated mouth or throat")
    for key, x in {**b["attributes"], "indices": b["indices"]}.items():
        entry = a.doc["accessors"][x]
        if "sparse" in entry:
            raise ValueError("Packed strip required")
        entry["count"] = int(k * 3 if key == "indices" else n)
        if "min" in entry:
            values = a.array(x)
            entry.update(min=values.min(0).tolist(), max=values.max(0).tolist())
    return len(shirt.f) - k


def skin_groups(meshes):
    return ["Face", "Throat"] if "Face" in meshes else ["Skin"]


def influences(m):
    w = np.zeros((len(m.p), 3))
    active = m.attrs["weights"] > 0
    i, j = np.nonzero(active)
    np.add.at(w, (i, m.attrs["joints"][i, j]), m.attrs["weights"][i, j])
    return w


def extend_roots(mesh, ids, values):
    """Damped harmonic extension, with prescribed displacement on the hairline."""
    i, j = np.roll(mesh.f, -1, axis=1).ravel(), mesh.f.ravel()
    w = 1 / np.maximum(np.linalg.norm(mesh.p[i] - mesh.p[j], axis=1), 1e-6)
    links = coo_matrix((w, (i, j)), shape=(len(mesh.p),) * 2).tocsr()
    from scipy.sparse import diags

    lap = eye(len(mesh.p), format="csr") - diags(1 / links.sum(1).A1) @ links
    mat = lap.T @ lap + 0.08 * eye(len(mesh.p))
    free = np.setdiff1d(np.arange(len(mesh.p)), ids)
    x = np.empty((len(mesh.p), values.shape[1]))
    x[ids] = values
    x[free] = spsolve(mat[free][:, free].tocsc(), -(mat[free][:, ids] @ values))
    return x


def hairline(kit, meshes):
    """Transfer the authored inset and sample weights on the new supporting triangle."""
    cap = item(kit, "Cap")
    guide = item(kit, "Skin")
    pieces = [meshes[name] for name in skin_groups(meshes)]
    skin = join(pieces)
    _, _, _, depth = seat(cap, guide)
    ids, tri, bary, _ = seat(cap, skin)
    q = np.einsum("ij,ijk->ik", bary, skin.p[tri])
    axis = cap.p[ids] * [1, 0, 1]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    offset = q - depth[:, None] * axis - cap.p[ids]
    b = next(m for m in kit.doc["meshes"] if m["name"] == "Cap")["primitives"][0]
    attr = b["attributes"]
    cap.attrs = {"joints": kit.array(attr["JOINTS_0"]), "weights": kit.attribute(attr["WEIGHTS_0"])}
    w = influences(cap)
    attach = np.vstack([influences(piece) for piece in pieces])
    delta = np.einsum("ij,ijk->ik", bary, attach[tri]) - w[ids]
    change = extend_roots(cap, ids, np.c_[offset, delta])
    cap.p += change[:, :3]
    w = np.clip(w + change[:, 3:], 0, 1)
    w /= w.sum(1, keepdims=True)
    attributes = {
        "POSITION": cap.p,
        "NORMAL": normals(cap.p, cap.f) * BASIS,
        "WEIGHTS_0": np.c_[w, np.zeros(len(w))],
        "JOINTS_0": np.where(np.c_[w, np.zeros(len(w))] > 0, [0, 1, 2, 0], 0),
    }
    return attributes, {
        "count": len(ids),
        "maxMove": float(np.linalg.norm(offset, axis=1).max()),
        "inset": float(np.median(depth)),
    }


def joints(asset, kit):
    """The eye-bone slots can be missing. Append the two hair pivots by name."""
    d = asset.doc
    (sk,) = d["skins"]
    dst = space(asset)
    origin, _ = rest_matrices(d)
    slots = {d["nodes"][i]["name"]: slot for slot, i in enumerate(sk["joints"])}
    parent = sk["joints"][slots["Head"]]
    original = asset.array(sk["inverseBindMatrices"])
    more = []
    src, _ = rest_matrices(kit.doc)
    names = []
    for j in kit.doc["skins"][0]["joints"]:
        name = kit.doc["nodes"][j]["name"]
        names.append(name)
        if name not in ("TieL", "TieR"):
            continue
        if name in slots:
            raise ValueError(f"Duplicate pivot {name}")
        pivot = dst.world(space(kit).local(src[j, :3, 3]))
        local = pivot - origin[parent, :3, 3]
        idx = asset.put("nodes", {"name": name, "translation": local.tolist()})
        d["nodes"][parent].setdefault("children", []).append(idx)
        slots[name] = len(sk["joints"])
        sk["joints"].append(idx)
        ib = np.eye(4)
        ib[3, :3] = -pivot
        more.append(ib.ravel())
    idx = asset.accessor(np.vstack([original, *more]), target=None)
    d["accessors"][sk["inverseBindMatrices"]] = d["accessors"].pop(idx)
    return np.array([slots.get(n, -1) for n in names])


def dress(asset, path):
    kit = Packet(path)
    names = [m["name"] for m in kit.doc["meshes"] if m["name"] != "Skin"]
    d = asset.doc
    if set(names) & {m["name"] for m in d["meshes"]}:
        raise ValueError("An attached part already has this name")
    if "vowels" not in asset.profile:
        raise ValueError("This collar requires the detachable throat")
    trimmed = end_under_collar(asset, item(kit, "Collar").p[:, 1].max())
    cap, info = hairline(kit, asset.meshes())
    mapping = joints(asset, kit)

    def convert(name, k, i):
        values = cap.get(k) if name == "Cap" else None
        if k == "POSITION":
            p = values if values is not None else space(kit).local(kit.array(i))
            return space(asset).world(p)
        if k == "JOINTS_0":
            result = mapping[kit.array(i) if values is None else values]
            if np.any(result < 0):
                raise ValueError("A dress joint has no matching bone")
            return result
        return values

    new, ext = copy_parts(kit, names, asset.put, asset.view, asset.accessor, convert=convert)
    if ext:
        d["extensionsUsed"] = sorted(set(d.get("extensionsUsed", [])) | ext)
    root = d["scenes"][d["scene"]]["nodes"]
    for name, i in new.items():
        root.append(asset.put("nodes", {"name": name, "mesh": i, "skin": 0}))
    asset.profile["comb"] = kit.profile["comb"]
    asset.profile["marks"]["bow"] = kit.profile["marks"]["bow"]
    return {"source": kit.sha, "parts": len(new), "trimmed": trimmed, "hairline": info}
