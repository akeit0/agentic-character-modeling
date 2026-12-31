"""Positive relief and unintended depressions need separate measurements."""

import numpy as np

from core.mesh import smooth

from .fitting import cross


def deviation(y, x):
    """Signed distance in the horizontal direction from the endpoint chord."""
    if len(y) < 3 or not np.isfinite([y, x]).all() or np.any(np.diff(y) <= 0):
        raise ValueError("Need a continuous visible arc with increasing heights")
    return x - np.interp(y, [y[0], y[-1]], [x[0], x[-1]])


def arc(guide):
    y, x = np.asarray(guide["visible"], float).T
    if (
        guide["sign"] not in (-1, 1)
        or not 20 <= guide["yaw"] <= 55
        or len(guide["scale"]) != 2
        or not np.isfinite([guide["originX"], guide["originY"], *guide["scale"]]).all()
        or min(guide["scale"]) <= 0
    ):
        raise ValueError("Invalid oblique registration")
    heights = (y - guide["originY"]) / guide["scale"][1]
    return heights, deviation(y, x * guide["sign"])


def validate(spec):
    for key in ("fit", "check"):
        arc(spec[key])
    if spec["fit"]["sign"] == spec["check"]["sign"]:
        raise ValueError("Register the opposite cheek as a separate check")
    if not np.isfinite(spec["tolerancePx"]) or spec["tolerancePx"] <= 0:
        raise ValueError("Set the oblique tolerance in drawing pixels")
    if not 0 < spec["share"] <= 1 or not 0 <= spec["retainVault"] <= 1:
        raise ValueError("Check cheek and vault weights")


def cameras(results):
    return sorted({results["fit"]["yaw"], results["check"]["yaw"], 55})


def cheek_support(p, mouth, spec):
    """A soft prior from the exposed cheek arc. Never fit hair, or pin its peak."""
    h, ref = arc(spec["fit"])
    camera = spec["fit"]
    share = spec["share"]
    if not 0 < share <= 1 or h[0] < 285 or h[-1] > 415:
        raise ValueError("Check the measured opening, chin and oblique camera")
    # Only part of the relief belongs to depth. Frontal width and uncertain
    # head rotation also contribute. Use a broad region rather than one pixel.
    relief = (
        np.percentile(ref, 75)
        * share
        / (camera["scale"][0] * np.sin(np.deg2rad(camera["yaw"])))
    )
    if not 0 < relief <= 0.15 * 138:
        raise ValueError("Unsupported cheek arc. Check occlusion, scale and yaw.")
    x, y, z = p.T
    top = h[0]
    end = min(h[-1], mouth + 16)
    if end - top < 40:
        raise ValueError("Too little of the cheek is visible")
    centre = top + 0.62 * (end - top)
    arch = (
        smooth(11, 80, abs(x))
        * smooth(18, 75, z)
        * smooth(top, centre, y)
        * smooth(end, centre, y)
    )
    return relief * arch


def bounded_support(p, mouth, spec, rings):
    """Protect the measured apertures in the target as well as in the solve."""
    relief = cheek_support(p, mouth, spec)
    lip = max(rings, key=lambda ids: p[ids, 2].mean())
    x, y, _ = p.T
    if not x[lip].min() < 0 < x[lip].max() or abs(np.median(y[lip]) - mouth) > 8:
        raise ValueError("Cannot locate the measured mouth seam")
    # Exclude the contact loop and its immediate neighbours. This includes
    # the corners even on a face whose opening differs from the foundation.
    end = abs(x[lip]).max() + 2
    relief *= 1 - smooth(mouth - 12, mouth - 5, y) * smooth(end + 8, end, abs(x))
    relief[np.concatenate(rings)] = 0
    return relief


def retain_vault(field, amount):
    """Attenuate extrapolation above the observed profile, within the frontal vault."""
    if not 0 <= amount <= 1:
        raise ValueError("Vault retention must be within zero and one")

    def support(p):
        q = field(p)
        _x, y, z = p.T
        # End above the upper lash of this foundation. A forehead change
        # cannot be allowed to translate the lash line with respect to the eye.
        weight = amount * smooth(102, 184, y) * smooth(243, 178, y) * smooth(32, 93, z)
        q[:, 2] += weight * (z - q[:, 2])
        return q

    return support


def silhouette(cuts, yaw, sign):
    a = np.deg2rad(yaw)
    return np.array(
        [(sign * q[:, 0] * np.cos(a) + q[:, 2] * np.sin(a)).max() for q in cuts]
    )


def support_line(skin, levels, yaw, sign):
    cuts = cross(skin.p, skin.f, 1, levels)
    return silhouette(cuts, yaw, sign)


def measure_volume(skin, spec):
    data = {}
    metrics = {}
    for name in ("fit", "check"):
        item = spec[name]
        h, ref = arc(item)
        cuts = list(cross(skin.p, skin.f, 1, h))

        def projected(angle, cuts=cuts, item=item, h=h):
            line = silhouette(cuts, angle, item["sign"]) * item["scale"][0]
            return deviation(h, line)

        q = projected(item["yaw"])
        data[name] = {
            "yaw": -item["sign"] * item["yaw"],
            "peakAtYawMinusPlus5": [
                round(float(projected(item["yaw"] + step).max()), 3) for step in (-5, 5)
            ],
            "reference": ref.round(3).tolist(),
            "model": q.round(3).tolist(),
            "heights": h.round(3).tolist(),
            "peak": round(float(q.max()), 3),
            "goal": round(float(ref.max()), 3),
        }
        metrics[name + "CheekArcErrorPx"] = round(
            float(np.sqrt(np.mean((q - ref) ** 2))), 4
        )
    h = np.arange(120, 281, 5)
    data["vault"] = {}
    for side, sign in [("left", -1), ("right", 1)]:
        q = deviation(h, support_line(skin, h, 45, sign))
        data["vault"][side] = round(float(q.max()), 3)
    return data, metrics
