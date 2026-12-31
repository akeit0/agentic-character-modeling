"""Sample the same solver used to bake motion, including intermediate closure."""

from ..expressions import mix


def snapshots(rig, name):
    if name not in ("eyelids", "anchors"):
        raise ValueError(name)
    profile = rig["profile"]
    return [
        {
            "label": {"action": action, "vertical": v, "amount": b},
            "weights": mix(profile, {action: 1}, {}, [b, b], v),
        }
        for action in ("", *profile["expressions"])
        for v in (-1, 0, 1)
        for b in (0, 0.25, 0.5, 0.75, 1)
    ]
