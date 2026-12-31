"""A swept underlayer and a fan of attached, closed curls sharing one pivot."""

import numpy as np
from scipy.interpolate import CubicSpline

from ..mesh import Mesh, course, gaussian, join, mirror, smooth, split, vec
from .strand import simulate, tessellate


def underlayer(guide, high, color):
    # Circular courses, winding in material space. Close the gathering
    # point and the bottom turn with single poles.
    data = np.array(guide)
    rows = np.linspace(0, len(data) - 1, 23 if high else 10)
    y, x, z, w, d, angle = CubicSpline(np.arange(len(data)), data)(rows).T
    counts = np.rint(w / (3 if high else 6.2) + (7 if high else 4)).astype(int) * 2
    counts[0] = counts[-1] = 0
    ids = np.repeat(np.arange(len(y)), np.maximum(1, counts))
    phase = np.concatenate([np.arange(max(n, 1)) * 2 * np.pi / max(n, 1) for n in counts])
    theta = phase + np.deg2rad(angle[ids])
    cut = np.cos(phase * 6)
    height = 1 - 0.031 * cut
    p = vec(
        x[ids] + w[ids] * np.sin(theta) * height, y[ids], z[ids] + d[ids] * np.cos(theta) * height
    )
    tint = 0.82 - 0.072 * cut + 0.052 * gaussian(p[:, 1] - 415, 23)
    rgb = tint[:, None] * color
    q, tri = course(counts, cut=False)
    return Mesh(p, np.vstack([split(p, q, ()), tri]), rgb, pairs=len(q))


def gather(model, spec):
    color = np.asarray(model.palette["hair"])
    under = underlayer(spec["sections"], model.high, color)
    locks = []
    report = {}
    for i, item in enumerate(spec["locks"]):
        try:
            curve, section, stats = simulate(item, {})
            lock = tessellate(curve, section, item, model.high, color, i)
        except (ValueError, ArithmeticError) as e:
            raise ValueError(item["name"] + ": " + str(e)) from e
        t = lock.uv[:, 1]
        lock.rgb *= (1.03 + 0.139 * gaussian(t - 0.42, 0.18) - 0.11 * smooth(0.61, 0.99, t))[
            :, None
        ]
        locks.append(lock)
        report[item["name"]] = stats
    body = join(locks)
    if "cinch" in spec:
        from scipy.interpolate import PchipInterpolator

        # The underside and every visible lock pass through the same
        # elastic. Work in the joint frame so an animated tie stays seated.
        depth, ratio = np.asarray(spec["cinch"], float).T
        if not np.all(ratio > 0):
            raise ValueError("Gathering must preserve positive width")
        root = np.asarray(spec["root"])
        taper = PchipInterpolator(depth, ratio)
        for section in (under, body):
            x, y, z = (section.p - root).T
            w = taper(np.clip(y, *depth[[0, -1]]))
            section.p[:, 0] += x * (w - 1)
            section.p[:, 2] += z * (w - 1)
            section.n = None
    model.recipe["swings"] = {}
    model.recipe["contact"] = {}
    for side, sign in [("L", 1), ("R", -1)]:
        joint = "Tie" + side
        model.recipe["swings"][joint] = (np.array(spec["root"]) * [sign, 1, 1]).tolist()
        if "contact" in spec:
            rule = spec["contact"]
            x, y, z = rule["axis"]
            model.recipe["contact"][joint] = {**rule, "axis": [x, y, z * sign]}
        model.add(
            "Volume" + side, under if sign > 0 else mirror(under), joint=joint, material="Under"
        )
        model.add("Tail" + side, body if sign > 0 else mirror(body), joint=joint, material="Locks")
    return report
