"""Read previously exported lip paths and sample expression intervals."""

import numpy as np


def sample_path(profile, weights):
    """Reconstruct barycentric weights on a nonuniform path for a single
    pose or an entire clip. The teeth, jaw and tongue keep their own drives.
    """
    paths = profile.get("lipPaths", {})
    if not paths:
        return
    total = sum(np.maximum(0.0, weights.get(k, 0.0)) for k in profile["jaw"]["turns"])
    active = (total > 0) & (total < 1)
    if not np.any(active):
        return
    for key, path in paths.items():
        share = np.divide(
            np.maximum(0.0, weights.get(key, 0.0)),
            total,
            out=np.zeros_like(total),
            where=active,
        )
        ordered = sorted(path, key=path.get)
        times = [0.0, *[path[k] for k in ordered], 1.0]
        for i, name in enumerate(ordered, 1):
            before, at, after = times[i - 1 : i + 2]
            w = share * np.maximum(
                0.0,
                np.minimum(
                    (total - before) / (at - before), (after - total) / (after - at)
                ),
            )
            if np.any(w > 0):
                weights[name] = float(w) if np.ndim(w) == 0 else w


def intervals(path, subdivisions=2):
    """Sample within each interval. Keep the contact events themselves."""
    if subdivisions < 2:
        raise ValueError("Need at least the midpoint between two lip poses")
    t = np.r_[0.0, sorted(path.values()), 1.0]
    if not np.all(np.diff(t) > 0):
        raise ValueError("Invalid contact timing")
    return (
        np.linspace(t[:-1], t[1:], subdivisions, endpoint=False).T.ravel()[1:].tolist()
    )
