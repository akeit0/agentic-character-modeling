"""Estimate the turn around the dental arch without a camera-dependent mouth."""

import numpy as np

from ..mesh import smooth


def wrap_lips(p, ids, nose, target, margin, turn=None):
    """Keep the sagittal relief. Use one symmetric degree of freedom for each pose.

    The visible stroke in a profile need not reach the midline. Give the
    drawing and the registered cheek equal weight rather than forcing the
    entire projected distance into a narrow crease at the commissure.
    """
    rim = p[ids]
    upper, lower = rim[:, len(ids[0]) // 2]
    corner = rim[0, [0, -1]].mean(0)
    half = np.ptp(rim[0, :, 0]) / 2
    before = upper[2] - corner[2]
    goal = 0.5 * (target + before)
    if turn is not None:
        # Both banks share the corner. Let it follow the mean of their
        # midpoints plus the roundness of the closed arch at the new width.
        limit = 0.5 * (upper[2] - lower[2]) + turn * half
        goal = min(goal, max(before, limit))
    shift = goal - before
    # Horizontal falloff of a broad pair of lobes. Zero slope at the centre.
    # A three-half-width envelope carries the movement into the lower cheek.
    x, y, z = p.T
    r = (x / half) ** 2
    w = (-np.expm1(-r) / -np.expm1(-1)) * np.exp((1 - r) / 9)
    if corner[1] <= nose:
        raise ValueError("Mouth corner above the nose")
    w *= smooth(nose, corner[1], y)
    # The widening of a smile should not extend its support down the jaw.
    # Keep the height below the moving lower lip tied to the rest face.
    w *= smooth(lower[1] + margin, corner[1], y)
    w *= smooth(upper[2] - 4 * half, upper[2] - 2 * half, z)
    p[:, 2] -= shift * w
    return {
        "target": float(target),
        "before": float(before),
        "after": float(upper[2] - p[ids[0, [0, -1]], 2].mean()),
    }


def fit(skin, lips, obs):
    """Use the rest and open profile lengths for the observed smile range."""
    strokes = [v["length"] for v in obs["stroke"]["profiles"]]
    if not strokes:
        return {}
    target = float(np.median(strokes))
    nose = obs["landmarks"]["nose"][1]
    raw = skin.p.copy()
    margin = (obs["landmarks"]["chin"][1] - raw[lips[0, len(lips[0]) // 2], 1]) / 2
    result = {"rest": wrap_lips(skin.p, lips, nose, target, margin)}
    mouths = obs["acting"].get("mouths", {})
    samples = [
        (value["height"], value["profile"]["corner"])
        for value in mouths.values()
        if "corner" in value.get("profile", {})
    ]
    if samples:
        turn = result["rest"]["after"] / (0.5 * np.ptp(skin.p[lips[0], 0]))
        chart = np.asarray(sorted([(0.0, target), *samples]))
        for name, data in mouths.items():
            if name not in skin.morph:
                continue
            distance = np.interp(data["height"], *chart.T)
            posed = raw + skin.morph[name]
            result[name] = wrap_lips(posed, lips, nose, distance, margin, turn)
            skin.morph[name] = posed - skin.p
    skin.n = None
    return result
