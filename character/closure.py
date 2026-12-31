"""Construct one contact arc per closed pose, shared by skin and ink."""

import numpy as np

from core.face.skindisk import loops


def arc(x, corners, design):
    (x0, y0), (x1, y1) = corners
    t = (x - x0) / (x1 - x0)
    return y0 + (y1 - y0) * t - design["rise"] * (x1 - x0) * 4 * t * (1 - t)


def register_closure(skin, parents, closure):
    """Set the common boundary before the surrounding skin and globe are solved."""
    for sign, side in ((-1, "R"), (1, "L")):
        ids = next(q for q in loops(skin.f) if (sign * skin.p[q, 0] > 0).all())
        for target, spec in sorted(closure.items(), key=lambda kv: kv[0] != "blink"):
            key = "Blink" + side if target == "blink" else target
            delta = skin.morph[key]
            p = skin.p[ids] + delta[ids]
            for k, scale in parents.get(key, {}).items():
                p += scale * skin.morph[k][ids]
            x = sign * p[:, 0]
            ends = [x.argmin(), x.argmax()]
            corners = np.c_[x, p[:, 1]][ends]
            delta[ids, 1] += arc(x, corners, spec) - p[:, 1]


def stroke(x, corners, spec, domain):
    """The lower rim lands on the closed seam. Only the wing leaves it."""
    start, tip = domain
    outer = corners[-1, 0]
    span = outer - start
    u = np.clip((x - start) / span, 0, 1)
    wing = np.clip((x - outer) / max(tip - outer, 1e-6), 0, 1)
    thickness = spec["breadth"] * span
    width = thickness * (1 - (1 - u) ** 3) * (1 - wing**1.6)
    base = arc(np.minimum(x, outer), corners, spec)
    # Blend into the flick: the descending blink continues upwards,
    # while a smiling corner has a short return after the main arc.
    sweep = 0.60 * thickness
    if spec["rise"] < 0:
        slope = (corners[1, 1] - corners[0, 1]) / (
            corners[1, 0] - corners[0, 0]
        ) + 4 * spec["rise"]
        sweep = -slope * (tip - outer) * (1 - 0.42 * wing)
    bottom = base + 0.16 * width - sweep * wing
    return bottom - width, bottom


def seat_shadow(parts, rig):
    """The iris shadow follows the fitted globe inside both closed lids."""
    parents = rig["profile"]["parents"]
    for side in "LR":
        center = np.asarray(next(c for k, _, c in rig["joints"] if k == "Eye" + side))
        radius = np.linalg.norm(parts["Iris" + side].p[0] - center)
        shade = parts["Overhang" + side]
        for key in ("Blink" + side, "laughUpper"):
            if key not in shade.morph:
                continue
            p = shade.p + shade.morph[key]
            for ancestor, weight in parents.get(key, {}).items():
                if ancestor in shade.morph:
                    p += weight * shade.morph[ancestor]
            cap = (radius * 1.002) ** 2 - np.sum((p[:, :2] - center[:2]) ** 2, axis=1)
            shade.morph[key][:, 2] += center[2] + np.sqrt(np.maximum(cap, 0)) - p[:, 2]
