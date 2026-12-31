"""Check the samples in a delivered performance using its actual inverse binds."""

import numpy as np
from scipy.spatial.transform import Rotation

from .mesh import BASIS


class Take:
    """Read the shared time axis and precompute skinning transforms in drawing units."""

    def __init__(self, packet, meshes, animation):
        doc = packet.doc
        self.name = animation["name"]
        self.meshes = meshes
        self.weights = {}
        self.time = None
        self.loop = animation["extras"]["loop"]
        self.rotation = {}

        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            target = channel["target"]
            node = doc["nodes"][target["node"]]
            name = node["name"]
            t = packet.array(sampler["input"]).ravel()
            if self.time is None:
                if t[0] != 0 or (np.diff(t) <= 0).any():
                    raise ValueError("Unordered performance")
                self.time = t
            if not np.array_equal(self.time, t) or sampler["interpolation"] != "LINEAR":
                raise ValueError("Inconsistent sampling")
            value = packet.array(sampler["output"]).reshape(len(t), -1)
            if self.loop and np.max(abs(value[0] - value[-1])) > 1e-5:
                raise ValueError(f"Seam in {self.name}/{name}")
            if target["path"] == "rotation":
                if np.max(abs(np.linalg.norm(value, axis=1) - 1)) > 1e-5:
                    raise ValueError(f"Invalid quaternion in {self.name}/{name}")
                self.rotation[name] = Rotation.from_quat(value).as_matrix()
            elif target["path"] == "weights":
                if value.shape[1] != len(meshes[name].morph):
                    raise ValueError("Weight count differs from stored morph order")
                self.weights[name] = value
            else:
                raise ValueError(f"Unexpected track {target['path']}")
        expected = {k for k, m in meshes.items() if m.morph}
        if expected != self.weights.keys():
            raise ValueError("Missing or spurious weight channel")

        (rig,) = doc["skins"]
        parent = {
            child: i for i, obj in enumerate(doc["nodes"]) for child in obj.get("children", [])
        }
        bind = packet.array(rig["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        if len(bind) != len(rig["joints"]):
            raise ValueError("Mismatched inverse binds")
        origin = packet.profile["origin"]
        scale = packet.profile["scale"]
        drawing = np.diag([*BASIS, 1.0])
        drawing[:3, 3] = origin
        drawing[:3, :3] /= scale
        world = np.linalg.inv(drawing)
        global_ = {}
        final = []
        self.joints = []
        for i, j in enumerate(rig["joints"]):
            node = doc["nodes"][j]
            name = node["name"]
            self.joints.append(name)
            local = np.broadcast_to(np.eye(4), (len(self.time), 4, 4)).copy()
            local[:, :3, :3] = self.rotation[name]
            local[:, :3, 3] = node["translation"]
            global_[j] = global_[parent[j]] @ local if j in parent else local
            final.append((drawing @ global_[j] @ bind[i] @ world)[:, :3, :])
        self.frame = np.stack(final, axis=1)

    def pose(self, name, samples=slice(None), indices=slice(None), relative=None):
        """Batch selected points. Leave out zero influences instead of allocating NxVx4x4."""
        m = self.meshes[name]
        frame = self.frame[samples]
        if relative is not None:
            ref = frame[:, self.joints.index(relative)]
            inv = ref[:, None, :, :3].transpose(0, 1, 3, 2)
            frame = frame.copy()
            frame[:, :, :, 3:] -= ref[:, None, :, 3:]
            frame = inv @ frame
        p = m.p[indices]
        shape = (len(frame), *p.shape)
        position = np.broadcast_to(p, shape)
        if m.morph:
            deltas = np.array([d[indices] for d in m.morph.values()])
            position = position + (
                self.weights[name][samples] @ deltas.reshape(len(deltas), -1)
            ).reshape(shape)
        out = np.zeros(shape)
        joints = m.attrs["joints"][indices]
        weights = m.attrs["weights"][indices]
        for joint in np.unique(joints[weights > 0]):
            w = np.where(joints == joint, weights, 0).sum(axis=1)
            active = w > 0
            matrix = frame[:, joint]
            v = position[:, active] @ matrix[:, :, :3].transpose(0, 2, 1) + matrix[:, None, :, 3]
            out[:, active] += v * w[None, active, None]
        return out


def seat(cap, skin):
    """Rebuild the scalp anchors from the two exported meshes alone.

    Hairline vertices are inset radially. Identify the triangle under each
    one once, then carry the same material point throughout the animation.
    """
    from .face.silhouette import Surface
    from .mesh import unit

    f = cap.f
    edge = np.sort(np.stack([f, np.roll(f, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    e, n = np.unique(edge, axis=0, return_counts=True)
    ids = np.unique(e[n == 1])
    if not len(ids):
        raise ValueError("Missing cap rim")
    roots = cap.p[ids]
    axes = unit(roots * [1, 0, 1])
    hit = Surface([skin]).scene.run(
        (axes * 270 + roots * [0, 1, 0]).astype("f"), (-axes).astype("f"), output=1
    )
    if np.any(hit["primID"] < 0):
        raise ValueError("Hairline over an opening")
    triangles = skin.f[hit["primID"]]
    weights = np.c_[1 - hit["u"] - hit["v"], hit["u"], hit["v"]].astype(float)
    distance = np.linalg.norm(roots - np.einsum("ij,ijk->ik", weights, skin.p[triangles]), axis=-1)
    return ids, triangles, weights, distance


def hairline(take, anchors):
    """Signed distance to the transported face, not distance to any point on the head."""
    from .mesh import unit

    ids, triangles, weights, start = anchors
    k, j = np.unique(triangles.ravel(), return_inverse=True)
    skin = take.pose("Skin", indices=k, relative="Head")[:, j.reshape(-1, 3)]
    roots = take.pose("Cap", indices=ids, relative="Head")
    # The drawing coordinate system has a downward vertical axis.
    normal = unit(np.cross(skin[:, :, 2] - skin[:, :, 0], skin[:, :, 1] - skin[:, :, 0]))
    offset = roots - np.einsum("vt,bvtc->bvc", weights, skin)
    dist = np.sum(offset * normal, axis=2)
    i, j = np.unravel_index(dist.argmax(), dist.shape)
    return {
        "roots": len(ids),
        "outside": int((dist >= 0).sum()),
        "maxSigned": float(dist[i, j]),
        "vertex": int(ids[j]),
        "time": float(take.time[i]),
        "maxDrift": float(np.max(np.abs(np.linalg.norm(offset, axis=-1) - start))),
        "turn": bending(take, "Cap", "Head"),
    }


def bending(take, part, frame):
    """Check face orientation and area on the neck after combined skinning."""
    skin = take.meshes[part]
    ids = skin.attrs["joints"]
    weight = skin.attrs["weights"]
    movable = np.any((ids != take.joints.index("Head")) & (weight > 0), axis=1)
    faces = skin.f[movable[skin.f].any(axis=1)]
    if not len(faces):
        return {"minimum": 1.0, "time": 0.0, "face": None}
    index, f = np.unique(faces.ravel(), return_inverse=True)
    f = f.reshape(-1, 3)

    def area(p):
        a, b, c = (p[..., s, :] for s in f.T)
        return np.cross(b - a, c - a)

    before = area(skin.p[index])
    length = np.sum(before**2, axis=1)
    smallest = np.inf
    worst = None
    for start in range(0, len(take.time), 32):
        p = take.pose(part, slice(start, start + 32), index, frame)
        signed = np.sum(before * area(p), axis=-1) / length
        if signed.min() < smallest:
            i, j = np.unravel_index(signed.argmin(), signed.shape)
            smallest = float(signed[i, j])
            worst = {
                "minimum": smallest,
                "time": float(take.time[i + start]),
                "face": faces[j].tolist(),
            }
    return worst


def articulation(take, lips):
    from .face.contact import edges

    cut = np.r_[lips[0], lips[1, -2:0:-1]]
    outside = take.pose("Skin", indices=cut)
    inside = take.pose("Contact", indices=np.arange(len(cut)))
    enamel = take.pose("Teeth", relative="Head")
    i, j = edges(take.meshes["Teeth"].f).T
    length = np.linalg.norm(enamel[:, i] - enamel[:, j], axis=2)
    return {
        "seam": float(abs(outside - inside).max()),
        "stretch": float(np.ptp(length, axis=0).max()),
    }


def inspect(packet, meshes, lips, rules):
    from .groom.swing import Swing

    guard = Swing.from_delivery(packet, meshes, rules) if rules else None
    results = {}
    anchors = seat(meshes["Cap"], meshes["Skin"]) if "Cap" in meshes else None
    for animation in packet.doc.get("animations", []):
        take = Take(packet, meshes, animation)
        results[take.name] = {
            "samples": len(take.time),
            "neck": bending(take, "Skin", "Chest"),
            "hairline": hairline(take, anchors) if anchors is not None else None,
            "separation": {k: guard.bound(take, k) for k in guard.arms} if guard else {},
            **articulation(take, lips),
        }
    return results
