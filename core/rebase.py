"""Use the rig's own variation before asking a volume to stretch it."""

import numpy as np
from scipy.optimize import minimize_scalar

from .mesh import unit


def solve_neutral(source, obs):
    """Estimate fixed offsets from measured openings. Leave travel for acting."""
    asset = source.asset
    i, j = source.binding["skin"]
    names = asset.names(i)
    key = "WideL" if "WideL" in names else "Wide"
    if key not in names:
        return {}
    part = asset.doc["meshes"][i]["primitives"][j]

    def change(key):
        index = part["targets"][names.index(key)]["POSITION"]
        return asset.array(index) * source.frame.basis / source.frame.scale

    eye = obs["features"]["eye"]
    span = np.ptp(np.vstack([eye["upper"], eye["lower"]])[:, 1]) / obs["front"]["scale"]
    ii = source.rims["L"]
    rim = source.skin.p[ii, 1]
    slope = change(key)[ii, 1]
    # Compare remaining log stretch to the fraction of the key consumed.
    # A globe with an eye-bone cannot stretch vertically with the lids.
    reserve = 0.035 if key == "WideL" else 0.24

    def energy(t):
        return np.log(np.ptp(rim + t * slope) / span) ** 2 + (reserve * t) ** 2

    def optimum(fn):
        sol = minimize_scalar(fn, bounds=(0, 1), method="bounded")
        return float(min([0, 1, sol.x], key=fn))

    offsets = {"wide": optimum(energy)}
    if "Smile" in names:
        q = source.rims["mouth"]
        lip = source.skin.p[q]
        d = change("Smile")[q]
        marks = np.asarray(obs["features"]["lips"])
        reach = 0.5 * np.ptp(marks[:, 0]) / obs["front"]["scale"]
        rise = obs["stroke"]["rise"] / obs["front"]["scale"]

        def lip_cost(t):
            p = lip + t * d
            a = abs(p[:, 0])
            lift = np.mean(p[a < a.max() * 0.08, 1]) - np.mean(p[a > a.max() * 0.96, 1])
            return (lift - rise) ** 2 + (a.max() - reach) ** 2

        offsets["smile"] = optimum(lip_cost)
    return offsets


def rebase(source, offsets):
    """Change rest and subtract the same contribution at absolute endpoints.

    A unilateral blink replaces the wide state on its side alone. HalfL/R
    are residuals relative to half of a blink. The lower face has a
    separate speech budget. The two changes do not cancel one another.
    """
    asset = source.asset
    profile = asset.doc["extras"]["portrait"]
    oral = set(profile.get("mouthKeys", []) + profile.get("vowels", []))
    split = "vowels" in profile
    for i, _, part in asset.primitives():
        names = asset.names(i)
        if not names:
            continue
        a = part["attributes"]
        left = asset.array(a["POSITION"])[:, 0, None] > 0
        for field in ("POSITION", "NORMAL"):
            data = {
                k: asset.array(t[field])
                for k, t in zip(names, part["targets"], strict=True)
                if field in t
            }
            if not data:
                continue
            p = asset.array(a[field])
            q = p.copy()
            keys = {k: np.zeros_like(p) for k in data}

            def offset(k, v, keys=keys):
                if k in keys:
                    keys[k] += v

            if "Smile" in data:
                d = data["Smile"] * offsets["smile"]
                q += d
                for k in oral:
                    offset(k, d)
            if split and "Wide" in data:
                d = data["Wide"] * offsets["wide"]
                q += d
                for k in ("Wide", "Soft", "Glare", "Worried", "Joy"):
                    offset(k, d)
                offset("BlinkL", d * left)
                offset("BlinkR", d * ~left)
            if not split:
                for side in "LR":
                    if "Wide" + side not in data:
                        continue
                    d = data["Wide" + side] * offsets["wide"]
                    q += d
                    for k in ("Wide", "Squint", "Blink"):
                        offset(k + side, d)
                    offset("Half" + side, 0.5 * d)
            if np.array_equal(p, q):
                continue
            if field == "NORMAL":
                corrected = unit(q)
                for value in keys.values():
                    # A full replacement should still reach its authored normal.
                    use = value.any(1)
                    value[use] += (corrected - q)[use]
                q = corrected
            asset.replace(a[field], q)
            for k, t in zip(names, part["targets"], strict=True):
                if k in keys and keys[k].any():
                    asset.replace(t[field], data[k] - keys[k])
    profile["restOffsets"] = offsets
