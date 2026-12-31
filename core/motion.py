"""Meaning-based performance tracks shared by glTF and VRM Animation."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .expressions import mix
from .mesh import smooth, unit

VISEMES = ("aa", "ih", "ou", "ee", "oh", "shut")


def timeline(s, fps):
    if not 1 <= fps <= 240:
        raise ValueError("Sampling frequency must be in [1, 240]")
    if s["format"] != "performance/1" or not 0 < s["duration"] <= 90:
        raise ValueError("Expected performance/1 with duration in (0,90] s")
    stop = s["duration"]
    times = [*np.arange(0, stop, 1 / fps), stop]
    for name in ("body", "head", "gaze", "face", "mouth"):
        keys = s[name]
        if not keys and name == "mouth":
            continue
        if (
            len(keys) < 2
            or keys[0][0] != 0
            or keys[-1][0] != stop
            or any(a[0] >= b[0] for a, b in pairwise(keys))
        ):
            raise ValueError(f"{name} keys must increase from 0 to duration")
        if s["loop"] and keys[0][1:] != keys[-1][1:]:
            raise ValueError(f"Jump at the loop boundary of {name}")
        times.extend(k[0] for k in keys)
    for t, a, b, c, v, side in s["blink"]:
        if (
            t < 0
            or t + a + b + c > stop
            or min(a, c) <= 0
            or b < 0
            or side not in ("left", "right", "both")
            or not 0 <= v <= 1
        ):
            raise ValueError("Invalid blink pulse")
        times.extend([t, t + a, t + a + b, t + a + b + c])
    # Keep author events as well as regular samples. Merge coincident instants
    # before casting to the single precision timestamps used by glTF.
    times = np.unique(np.round(times, 6))
    return times[np.r_[np.diff(times.astype(np.float32)) > 0, True]]


def curves(keys, time):
    t, *v = np.asarray(keys).T
    return PchipInterpolator(t, np.array(v).T)(time)


def labels(keys, names, rest, time):
    out = {k: np.zeros_like(time) for k in names}
    if not keys:
        return out
    for _, name, w in keys:
        if (name not in names and name != rest) or not 0 <= w <= 1:
            raise ValueError(name)
    i = np.minimum(np.searchsorted([r[0] for r in keys], time, side="right") - 1, len(keys) - 2)
    for j, ((a, l, x), (b, r, y)) in enumerate(pairwise(keys)):
        active = i == j
        u = smooth(a, b, time[active])
        if l != rest:
            out[l][active] += x * (1 - u)
        if r != rest:
            out[r][active] += y * u
    return out


def attitude(angle):
    yaw, up, tilt = angle.T
    return Rotation.from_euler("YXZ", np.stack([yaw, -up, tilt], 1), degrees=True)


def lag(t, driver, side, loop):
    """Fixed-step damped response sampled at any requested frame rate."""
    n = int(np.ceil(t[-1] * 120))
    dt = t[-1] / n
    base = np.linspace(0, t[-1], n + 1)
    orientation = PchipInterpolator(t, driver, axis=0)(base)
    turn = np.gradient(orientation, dt, axis=0)
    target = turn * [-0.095, -0.083, 0.068] + orientation * [-0.07, -0.13, -0.29]
    target[:, 2] += side * 0.036 * turn[:, 1]
    freq = 17.5 + side * 0.45
    x = np.zeros(3)
    v = np.zeros(3)
    response = np.zeros_like(target)
    for _ in range(2 if loop else 1):
        response[0] = x
        for j in range(1, len(base)):
            v += dt * (freq * freq * (target[j] - x) - 1.18 * freq * v)
            x += dt * v
            response[j] = x
    if loop:
        response[-1] = response[0]
    return attitude(8 * np.tanh(PchipInterpolator(base, response, axis=0)(t) / 8))


@dataclass
class Clip:
    score: dict
    time: np.ndarray
    rotations: dict
    weights: dict
    portable: dict


def eye_rotation(spec, x, y):
    # Gaze controls denote a projected travel, not a shared
    # rotation of two radial axes which already diverge at rest.
    axis = np.array(spec["axis"])
    h, up, down = spec["stroke"]
    a = axis[0] + x * h
    b = axis[1] + y * np.where(y > 0, up, down)
    c = 1 - a * a - b * b
    if np.any(c <= 0):
        raise ValueError("Look outside fitted sphere")
    target = np.column_stack([a, b, np.sqrt(c)])
    return Rotation.from_quat(unit(np.c_[np.cross(axis, target), 1 + target @ axis]))


def solve(score, profile, fps=30):
    time = timeline(score, fps)
    face = labels(score["face"], profile["expressions"], "neutral", time)
    lips = labels(score["mouth"], VISEMES, "rest", time)
    lids = {s: np.zeros(len(time)) for s in ["left", "right"]}
    for t, close, hold, opening, strength, side in score["blink"]:
        end = t + close + hold
        pulse = strength * smooth(t, t + close, time) * smooth(end + opening, end, time)
        for k, current in lids.items():
            if side in ("both", k):
                lids[k] = np.maximum(current, pulse)
    head = curves(score["head"], time)
    body = curves(score["body"], time)
    gaze = curves(score["gaze"], time)
    # Orientations of the chest and head are world-space directions.
    # Recover the relative rotation only after factoring out the parent.
    trunk = attitude(body)
    target = attitude(head)
    relative = (trunk.inv() * target).as_rotvec()
    share = profile["neckFraction"]
    neck = Rotation.from_rotvec(relative * share)
    skull = Rotation.from_rotvec(relative * (1 - share))
    aim = attitude(np.c_[gaze, np.zeros_like(time)])
    local = (target.inv() * aim).apply([0, 0, 1])
    yaw = 12 * np.tanh(np.degrees(np.arctan2(local[:, 0], local[:, 2])) / 13.5)
    up = 9 * np.tanh(np.degrees(np.arcsin(np.clip(local[:, 1], -1, 1))) / 10)
    look = attitude(np.c_[yaw, up, np.zeros_like(up)])
    rot = {
        "Chest": trunk,
        "Neck": neck,
        "Head": skull,
        "LookAt": look,
        **{"Eye" + k: eye_rotation(v, yaw / 12, up / 9) for k, v in profile["gaze"].items()},
        "TieL": lag(time, head, 1, score["loop"]),
        "TieR": lag(time, head, -1, score["loop"]),
    }
    laugh = face["laugh"]
    weights = mix(profile, face, lips, [lids["left"], lids["right"]], up / 9, yaw / 12)
    std = {k: face[k] for k in ["happy", "relaxed", "sad", "angry", "surprised"]}
    std["happy"] = std["happy"] + laugh
    std.update({k: lips[k] for k in VISEMES if k != "shut"})
    std.update(
        blinkLeft=weights["BlinkL"] + weights.get("Joy", 0),
        blinkRight=weights["BlinkR"] + weights.get("Joy", 0),
    )
    for k in ("RaiseL", "RaiseR", "Smile"):
        weights.setdefault(k, np.zeros_like(time))
    return Clip(score, time, {k: r.as_quat() for k, r in rot.items()}, weights, std)


def bake(doc, accessor, clip, portable=False):
    """Write glTF channels. One shared time sampler per performance."""
    anim = {
        "name": clip.score["id"],
        "channels": [],
        "samplers": [],
        "extras": {
            "title": clip.score["title"],
            "cues": clip.score["cues"],
            "loop": clip.score["loop"],
        },
    }
    times = accessor(clip.time, target=None, bounds=True)

    def track(i, path, v):
        index = len(anim["samplers"])
        value = accessor(v, target=None)
        anim["samplers"].append({"input": times, "output": value, "interpolation": "LINEAR"})
        anim["channels"].append({"sampler": index, "target": {"node": i, "path": path}})

    for i, node in enumerate(doc["nodes"]):
        key = node["name"]
        if portable:
            key = {"chest": "Chest", "neck": "Neck", "head": "Head", "lookAt": "LookAt"}.get(
                key, key
            )
            if key.startswith("expression_"):
                x = clip.portable[key[11:]]
                track(i, "translation", np.stack([x, x * 0, x * 0], 1))
        if key in clip.rotations:
            track(i, "rotation", clip.rotations[key])
        if "mesh" not in node:
            continue
        tags = doc["meshes"][node["mesh"]].get("extras", {}).get("targetNames", [])
        if tags:
            track(i, "weights", np.stack([clip.weights[k] for k in tags], 1).ravel())
    doc.setdefault("animations", []).append(anim)


def vrma(file, clip, license_id=None):
    """Portable motion on a neutral VRM T-pose. Only the upper chain moves."""
    from .glb import container, write

    doc, binary, put, _, accessor = container(license_id)
    roots = doc["scenes"][0]["nodes"]
    bones = {}

    def node(name, translation=None, parent=None):
        index = put("nodes", {"name": name})
        if translation is not None:
            doc["nodes"][index]["translation"] = translation
        if parent is None:
            roots.append(index)
        else:
            doc["nodes"][bones[parent]["node"]].setdefault("children", []).append(index)
        return {"node": index}

    def joint(name, pos, parent=None):
        bones[name] = node(name, pos, parent)

    joint("hips", [0, 0.8, 0])
    joint("spine", [0, 0.125, 0], "hips")
    joint("chest", [0, 0.175, 0], "spine")
    joint("neck", [0, 0.15, 0], "chest")
    joint("head", [0, 0.05, 0.008], "neck")
    for side, s in [("left", 1), ("right", -1)]:
        joint(side + "Shoulder", [s * 0.076, 0.072, 0], "chest")
        joint(side + "UpperArm", [s * 0.072, 0, 0], side + "Shoulder")
        joint(side + "LowerArm", [s * 0.237, 0, 0], side + "UpperArm")
        joint(side + "Hand", [s * 0.209, 0, 0], side + "LowerArm")
        joint(side + "UpperLeg", [s * 0.073, -0.03, 0], "hips")
        joint(side + "LowerLeg", [s * 0.001, -0.345, 0.011], side + "UpperLeg")
        joint(side + "Foot", [s * 0.001, -0.35, -0.019], side + "LowerLeg")
    preset = {k: node("expression_" + k) for k in clip.portable}
    doc["extensionsUsed"] = ["VRMC_vrm_animation"]
    doc["extensions"] = {
        "VRMC_vrm_animation": {
            "specVersion": "1.0",
            "humanoid": {"humanBones": bones},
            "expressions": {"preset": preset},
            "lookAt": {**node("lookAt"), "offsetFromHeadBone": [0, 0.06, 0.044]},
        }
    }
    bake(doc, accessor, clip, portable=True)
    write(file, doc, binary)
