"""Couple expression, speech and gaze to the same effective lid targets."""

import numpy as np


def mix(profile, face, mouth, blink, vertical, horizontal=0):
    if "vowels" in profile:
        return lens_mix(profile, face, mouth, blink, vertical, horizontal)

    amount = np.clip(sum(mouth.values()), 0, 1)
    weights = {}
    squint = wide = closing = 0
    for name, value in face.items():
        if name not in profile["expressions"]:
            continue
        move = profile["expressions"][name]
        weights[name + "Upper"] = value
        weights[name] = (1 - amount) * value
        squint += move.get("Squint", 0) * value
        wide += move.get("Wide", 0) * value
        closing += move.get("Blink", 0) * value
    for name in profile["speech"]:
        weights[name] = mouth.get(name, 0)
    for side, shut in zip("LR", blink, strict=True):
        opened = np.clip((1 - closing) * (1 - shut), 0, 1)
        weights["Blink" + side] = 1 - opened
        weights["Half" + side] = 4 * (1 - opened) * opened
        weights["Squint" + side] = squint * opened
        weights["Wide" + side] = wide * opened
        weights["LookUp" + side] = np.maximum(0, vertical) * opened * (1 - wide)
        weights["LookDown" + side] = np.maximum(0, -vertical) * opened * (1 - squint)
    # LaughArc was solved at 50% laugh with both lids halfway closed.
    # An independent full blink must not reintroduce that midpoint.
    laugh = face.get("laugh", 0)
    weights["LaughArc"] = 4 * laugh * (1 - laugh) * (1 - 0.5 * (blink[0] + blink[1]))
    if "jaw" in profile:
        arc = profile["jaw"]
        weights[arc["target"]] = jaw_correction(arc, weights)
        if profile.get("lipPaths"):
            from tools.foundation.smile_path import sample_path

            sample_path(profile, weights)
    return weights


def jaw_correction(arc, weights):
    """Restore the length of a vector interpolated between mandibular turns."""
    x, y = 1, 0
    for name, (c, s) in arc["turns"].items():
        v = weights.get(name, 0)
        x = x + (c - 1) * v
        y = y + s * v
    return (np.sqrt(np.maximum(0, 1 - y * y)) - x) / arc["amplitude"]


def lens_mix(profile, face, mouth, blink, vertical, horizontal):
    """Shared lid budget, independent blinks and four directional iris shapes."""
    active = np.clip(sum(mouth.values()), 0, 1)
    w = {}
    for label, v in face.items():
        for key, value in profile["expressions"].get(label, {}).items():
            part = v * value
            if key in profile["mouthKeys"]:
                part = part * (1 - active)
            w[key] = w.get(key, 0) + part
    for label, key in zip(profile["speech"], profile["vowels"], strict=True):
        w[key] = mouth.get(label, 0)
    available = 1 - np.maximum(*blink)
    w["Joy"] = np.minimum(w.get("Joy", 0), available)
    moods = ("Soft", "Glare", "Wide", "Worried")
    fraction = np.minimum(
        1, (available - w["Joy"]) / np.maximum(1.0e-12, sum(w.get(k, 0) for k in moods))
    )
    for k in moods:
        w[k] = w.get(k, 0) * fraction
    for pos, neg, v in [
        ("Up", "Down", vertical - w.get("LookDown", 0)),
        ("Left", "Right", horizontal),
    ]:
        w["Look" + pos] = np.clip(v, 0, 1)
        w["Look" + neg] = np.clip(-v, 0, 1)
    for s, b in zip("LR", blink, strict=True):
        w["Blink" + s] = b
        for d in ("Up", "Down"):
            w["Follow" + d + s] = w["Look" + d] * (1 - b - w["Joy"])
    return w
