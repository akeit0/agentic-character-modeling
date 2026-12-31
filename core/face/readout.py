"""Ray and surface tests of expression transfer over the complete head rig."""

import numpy as np

from .contact import crossings, edges
from .ocular import Plate, displaced, tilt
from .shapes import subset


def blink(m, actions, sockets, measurements, step=0.16):
    """Detect exposed sclera and iris including oblique views of the far eye."""
    p = m["Skin"].p
    eye = m["IrisL"].p[0, 1]
    shells = [
        subset(m["Skin"], (p[:, 1] > eye - 135) & (p[:, 1] < eye + 100) & (p[:, 2] > 3)),
        m["Kohl"],
        m["Lashes"],
    ]
    white = m["Sclera"]
    looks = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    # Grazing rays pass underneath the lash at a corner even when
    # separate yaw and pitch tests both report a perfect seal.
    angles = [
        (0, 0),
        (42, 0),
        (66, 0),
        (-42, 0),
        (-60, 0),
        (0, 20),
        (0, -20),
        (15, -32),
        (-15, -32),
        (-45, -25),
        (65, -25),
        (-50, -21),
        (23, 22),
        (33, -43),
    ]
    leaks = []
    out = {}
    moving = ["Iris"]
    if "CorneaL" in m or "CorneaR" in m:
        moving.append("Cornea")
    for side in "LR":
        iris = m["Iris" + side]
        travel = measurements[side]["travel"]
        irises = [
            (
                tilt(
                    m[layer + side].p,
                    sockets[side],
                    x * travel[0],
                    -y * travel[1 if y >= 0 else 2],
                ),
                m[layer + side].f,
            )
            for layer in moving
            for x, y in looks
        ]
        rows = []
        for a, b in angles:
            plate = Plate(iris.p[0], 96, 80, step, a if side == "L" else -a, b)
            eye = plate.depth([(white.p, white.f), *irises])
            values = []
            for name in ["", *actions]:
                w = {"BlinkL": 1, "BlinkR": 1, name + "Upper": 1}
                lid = plate.depth([displaced(i, w) for i in shells])
                # Conservatively include even fully transparent corners
                # of the moving shadow patch in the closure test.
                overhang = plate.depth([displaced(m["Overhang" + side], w)])
                front = np.minimum(eye, overhang)
                gap = front < lid
                values.append(int(gap.sum()))
                if gap.any():
                    # Keep the exposed points in model coordinates, so the
                    # same defect can be located in profiles and morph keys.
                    p = plate.origin[gap] + plate.ray[gap] * front[gap, None]
                    leaks.append(
                        {
                            "side": side,
                            "yaw": a if side == "L" else -a,
                            "elevation": b,
                            "pose": name or "rest",
                            "rays": len(p),
                            "bounds": [p.min(0).tolist(), p.max(0).tolist()],
                        }
                    )
            rows.append(values)
        out[side] = rows
    return {
        "step": step,
        "looks": len(looks),
        "overhang": True,
        "moving": moving,
        "poses": ["rest", *actions],
        "angles": angles,
        "exposed": out,
        "leaks": leaks,
    }


def oral(m, poses, lips, step=0.2):
    """Size the sampling plate over all lip poses and test both moving arches."""
    full = m["Skin"]
    rim = np.concatenate([displaced(full, {k: 1})[0][lips.ravel()] for k in poses])
    span = np.ptp(rim, axis=0)
    center = (np.min(rim, axis=0) + np.max(rim, axis=0)) * 0.5
    radius = max(span)
    x, y, z = ((full.p - center) / radius).T
    skin = subset(full, (abs(x) < 1.9) & (abs(y) < 1.7) & (z > -1.8))
    shells = [skin, *[m[k] for k in ("Contact", "Teeth", "Tongue", "Oral")]]
    areas = {}
    for a in (0, 32, -32):
        plate = Plate(center, 1.6 * radius, 1.6 * radius, step, a, 0)
        for name in poses:
            w = {name: 1, name + "Upper": 1}
            depth = np.stack([plate.depth([displaced(i, w)]) for i in shells])
            label = depth.argmin(0)
            valid = (label >= 2) & (np.min(depth, 0) < 399)
            occupied = max(1, valid.sum())
            areas.setdefault(name or "rest", []).append(
                [
                    float(valid.sum() * step**2),
                    *[float(((label == i) & valid).sum() / occupied) for i in [2, 3, 4]],
                ]
            )
    teeth = m["Teeth"]
    row = np.arange(len(teeth.p)) >= len(teeth.p) // 2
    border = edges(skin.f)
    hits = {}
    for lower, arch in [(False, "upper"), (True, "lower")]:
        part = subset(teeth, row == lower)
        outline = edges(part.f)
        count = {}
        for key in poses:
            w = {key: 1}
            (a, _), (b, _) = crossings(*displaced(skin, w), *displaced(part, w), border, outline)
            count[key or "rest"] = len(a) + len(b)
        hits[arch] = count
    return {"step": step, "angles": [0, 32, -32], "areas": areas, "incisors": hits}


def recess(mesh, lip, names, spec):
    """Largest two-sided valley up to the moving lip margin."""
    from ..mesh import Mesh
    from .silhouette import Surface

    a, b = spec["x"]
    c, d = spec["y"]
    step = spec["step"]
    half = np.arange(a, b + step / 2, step)
    x = np.r_[-half[::-1], half]
    y = np.arange(c, d + step / 2, step)
    records = {}
    for name in names:
        p = displaced(mesh, {name: 1})[0]
        margin = p[lip]
        if np.any(np.diff(margin[:, 0]) <= 0):
            raise ValueError(f"Lip margin reverses in {name}")
        stop = np.interp(x, margin[:, 0], margin[:, 1]) - spec["gap"]
        keep = y[:, None] <= stop
        if keep.sum(0).min() < 2:
            raise ValueError("Insufficient section above upper lip")
        z = Surface([Mesh(p, mesh.f, None)]).hit(x[None, :], y[:, None])
        if not np.isfinite(z[keep]).all() or np.min(z[keep]) < spec["front"]:
            raise ValueError(f"Missed anterior lip surface in {name}")
        # An ascending cheek clipped by the box can mimic a dent.
        # Require both a descent AND a recovery, on the same section.
        z = np.where(keep, z, -np.inf)
        before = np.maximum.accumulate(z, axis=0)
        after = np.maximum.accumulate(z[::-1], axis=0)[::-1]
        relief = np.minimum(before, after) - np.where(keep, z, 0)
        i, j = np.unravel_index(relief.argmax(), relief.shape)
        k = z[: i + 1, j].argmax()
        l = z[i:, j].argmax() + i
        records[name or "rest"] = {
            "depth": float(relief[i, j]),
            "at": [float(x[j]), float(y[k]), float(y[i]), float(y[l])],
            "count": int(keep.sum()),
        }
    return records


def bilateral(mesh, names, spec):
    """Compare matching positions on the two visible sides of a neutral or symmetric action."""
    from ..mesh import Mesh
    from .silhouette import Surface

    lo, hi = spec["levels"]
    step = spec["step"]
    width = spec["width"]
    xx, yy = np.meshgrid(
        np.arange(0, width + 0.5 * step, step), np.arange(lo, hi + 0.5 * step, step)
    )
    result = {}
    for name in names:
        p = mesh.p + mesh.morph.get(name, 0)
        depths = Surface([Mesh(p, mesh.f, None)]).hit(np.stack([xx, -xx]), yy)
        visible = np.isfinite(depths) & (depths >= spec["front"])
        both = visible.all(axis=0)
        if np.mean(both) < 0.4:
            raise ValueError("Missing face in the symmetry sample")
        delta = np.where(both, abs(depths[0] - depths[1]), 0)
        idx = np.unravel_index(delta.argmax(), delta.shape)
        result[name or "rest"] = {
            "max": float(delta[idx]),
            "at": [float(xx[idx]), float(yy[idx])],
            "samples": int(both.sum()),
            "miss": int(np.sum(visible[0] != visible[1])),
        }
    return result


def attachments(m, parents, *, supports=("Kohl", "Skin")):
    """Every independent row of lashes must intersect the lid or the skin."""
    from .shapes import labels

    t = m["Lashes"]
    label = labels(t)
    strands = np.unique(label[t.f])
    detached = {}
    for key in ["", *t.morph]:
        w = {key: 1, **parents.get(key, {})}
        touching = set()
        for part in supports:
            (a, _), (b, _) = crossings(*displaced(t, w), *displaced(m[part], w))
            touching.update(label[np.r_[a.ravel(), b.ravel()]])
        missing = sorted(set(strands) - touching)
        if missing:
            detached[key or "rest"] = list(map(int, missing))
    return {"count": len(strands), "poses": len(t.morph) + 1, "detached": detached}


def bite(m, arc, lip, marks):
    """Re-test registered arches on the exported mesh, not the input tooth recipe."""
    from dataclasses import replace
    from itertools import combinations

    from ..expressions import jaw_correction
    from .silhouette import sections

    teeth, tongue, skin = (m[k] for k in ["Teeth", "Tongue", "Skin"])
    e, f = edges(teeth.f), edges(tongue.f)
    half = len(teeth.p) // 2
    plate = replace(teeth, f=teeth.f[(teeth.f < half).all(1)])
    # Include the last visible row just short of the biting edge.
    y = teeth.p[:half, 1]
    levels = np.linspace(y.min(), y.max(), 26)[1:-1]
    front = [row[:, 2].max() for row in sections(plate, levels)]
    keys = ["", *arc["turns"]]
    eye = marks["pupilL"]
    height = marks["chin"][1] - eye[1]
    region = (skin.p[:, 1] < marks["chin"][1] + 0.25 * height) & (
        skin.p[:, 2] > marks["chin"][2] - 0.23 * height
    )
    rest = skin.p[region, 1].max()
    margin = {}
    for name in keys:
        p = skin.p + skin.morph.get(name, 0)
        pose = replace(skin, p=p)
        envelope = [row[:, 2].max() for row in sections(pose, levels)]
        top = p[lip[len(lip) // 2]]
        margin[name or "rest"] = {
            "toothInset": float(np.min(np.subtract(envelope, front))),
            "lipBehindNose": float(p[:, 2].max() - top[2]),
            "upperLipY": float(top[1]),
            "chinDrop": float(p[region, 1].max() - rest),
        }

    def lengths(p):
        return np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)

    maximum = 0.0
    base = lengths(teeth.p)
    faults = []
    samples = [(k, k, 1.0) for k in keys]
    samples.extend((a, b, i / 10) for a, b in combinations(keys, 2) for i in range(1, 10))
    for a, b, t in samples:
        w = {a: 1 - t, b: t}
        w[arc["target"]] = jaw_correction(arc, w)
        p, g = displaced(teeth, w)
        maximum = max(maximum, float(np.max(abs(lengths(p) - base))))
        (u, _), (v, _) = crossings(p, g, *displaced(tongue, w), e, f)
        if len(u) + len(v):
            faults.append([a or "rest", b, t, len(u) + len(v)])
    return {"margin": margin, "samples": len(samples), "archStretch": maximum, "contact": faults}
