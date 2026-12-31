"""Skinning attachments. Bones and gaze use the same construction axes as the mesh."""

import numpy as np

from .mesh import smooth


def neck_weights(points, config):
    """Hold the chin on the skull. Let the nape bend higher than the throat."""
    y, z = points[..., 1], points[..., 2]
    front = smooth(*config["jaw"], z)
    a, b = config["head"]
    u, v = config["offset"]
    mobile = smooth(a + u * front, b + v * front, y)
    torso = smooth(*config["base"], y) * mobile
    return np.stack([torso, mobile - torso, 1 - mobile], -1)


def bind(model, profile, sockets):
    opts = model.recipe["head"]
    joints = [
        ("Chest", None, [0, model.origin[1], 0]),
        ("Neck", "Chest", opts["neck"]),
        ("Head", "Neck", opts["pivot"]),
    ]
    for side in "LR":
        joints.append(("Eye" + side, "Head", np.asarray(sockets[side]["center"])))
    for name, pivot in model.recipe.get("swings", {}).items():
        joints.append((name, "Head", pivot))
    index = {n: i for i, (n, *_) in enumerate(joints)}
    for name, m in model.meshes.items():
        ids = np.zeros((len(m.p), 4), int)
        weight = np.zeros((len(m.p), 4))
        joint = model.attachments[name]
        if joint == "neckBlend" or "neck" in m.attrs:
            fraction = np.broadcast_to(np.asarray(m.attrs.get("neck", 1.0)), (len(m.p),))[:, None]
            weight[:, :3] = fraction * neck_weights(m.p, opts["blend"]) + (1.0 - fraction) * [
                0,
                0,
                1,
            ]
            ids[:, :3] = [index[k] for k in ("Chest", "Neck", "Head")]
        else:
            ids[:, 0] = index[joint]
            weight[:, 0] = 1
        m.attrs.update(weights=weight, joints=ids)
    return {
        "joints": joints,
        "profile": {
            "id": model.recipe["id"],
            "neckFraction": opts["fraction"],
            "scale": model.scale,
            "origin": model.origin.tolist(),
            "marks": {k: np.asarray(v).tolist() for k, v in model.marks.items()},
            **profile,
        },
    }
