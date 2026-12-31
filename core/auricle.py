"""Register one closed pinna using the portions visible in the drawings."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .ear import layout, orientation, sculpt
from .face.review import camera
from .face.silhouette import Surface
from .mesh import unit
from .reference import load_book, source


def projections(root, marks):
    book = load_book(root)
    for sheet in [book, book.get("support")]:
        if sheet is None:
            continue
        for name, view in sheet["views"].items():
            if "ear" not in view:
                continue
            if "guide" in view:
                cam = camera(view, marks)
            else:
                cam = view.copy()
            sign = -1 if view["yaw"] < 0 else 1
            angle = np.deg2rad(abs(view["yaw"]))
            matrix = np.array([[sign * np.cos(angle), 0, -sign * np.sin(angle)], [0, 1, 0]])
            yield sheet, name, cam, matrix


def outline(image, guide, sign):
    trace = np.asarray(guide, float)
    normal = unit(np.gradient(trace, axis=0)[:, ::-1] * [1, -1]) * sign
    # Take differences just outside the ink line. Large colour changes
    # outrank small internal marks in the cartilage.
    t = np.linspace(-6, 6, 49)
    rays = trace[:, None] + normal[:, None] * t[None, :, None]
    grey = image.mean(2)
    color = map_coordinates(grey, rays[..., ::-1].transpose(2, 0, 1) - 0.5, order=1)
    diff = color[:, :-8] - color[:, 8:]
    i = np.argmax(diff - abs(t[4:-4]) * 3, 1)
    corrected = trace + t[4 + i, None] * normal
    confidence = np.clip(diff[np.arange(len(i)), i] / 84, 0, 1)
    return corrected, confidence


def measures(root, marks):
    output = []
    for sheet, name, cam, matrix in projections(root, marks):
        s = cam["scale"]
        guide = sheet["views"][name]["ear"]["contour"]
        points, confidence = outline(source(root, sheet), guide, -1 if cam["yaw"] < 0 else 1)
        pts = (points - cam["origin"]) / s
        a = np.linspace(-1.4, 1.18, 25)
        sign = -1 if cam["yaw"] < 0 else 1
        rays = np.c_[sign * np.cos(a), np.sin(a)]
        score = pts @ rays.T
        best = score.argmax(0)
        keep = (best > 0) & (best < len(pts) - 1) & (confidence[best] > 0.15)
        if name == "front":
            keep &= abs(a) < 0.47
        target = np.max(score[:, keep], 0)
        output.append(
            (sheet["sheet"] + "#" + name, rays[keep] @ matrix, target, confidence[best[keep]], name)
        )
    return output


def register_ear(settings, root, model):
    placement = settings["placement"]
    preset = np.array(
        [*placement["origin"], placement["yaw"], placement["pitch"], placement["scale"], 1.0]
    )
    controls = {**settings, "layout": {"segments": 48, "bowl": 9, "rim": 6, "back": 8}}
    master = sculpt(controls)
    xy, *_, end, _, _ = layout(controls)
    side = Surface([model.meshes["Skin"]])
    anchor = cKDTree(xy[end:]).query(settings["root"]["seat"])[1] + end
    local = (master.points - preset[:3]) @ orientation(placement).T / preset[5]
    observations = measures(root, model.marks)
    if not any(len(v[2]) and v[-1] == "side" for v in observations):
        raise ValueError("Add an exposed ear contour to a profile view")

    def points(p):
        xyz = local * [p[6], 1, 1]
        return p[:3] + p[5] * xyz @ orientation({"yaw": p[3], "pitch": p[4]})

    def score(p):
        v = points(p)
        return {k: (v @ w.T).max(0) - target for k, w, target, _, _ in observations}

    extent = preset[5] * np.ptp(local[:, 1])

    def residual(p):
        r = score(p)
        # Express the pose prior in the same units as contour distances.
        values = [
            (p - preset)
            / [0.13 * extent, 0.1 * extent, 0.55 * extent, 9, 8, 0.08, 0.085]
            * (extent / 80)
        ]
        for k, _n, t, w, kind in observations:
            if len(t) and kind in {"front", "side"}:
                values.append(r[k] * np.sqrt(w / len(t)) * (0.88 if kind == "side" else 1.0))
        x, y, z = points(p)[anchor].T
        gap = x - side.hit(-z, y, 90)
        values.append(np.maximum(0, np.nan_to_num(gap, nan=extent) + extent * 0.04))
        return np.concatenate(values)

    result = least_squares(
        residual,
        preset,
        x_scale="jac",
        bounds=(
            np.r_[preset[:3] - extent, 22, -32, 0.6, 0.78],
            np.r_[preset[:3] + extent, 82, 32, 1.55, 1.35],
        ),
        diff_step=0.0001,
        max_nfev=120,
    )
    if not result.success:
        raise ValueError("Ear registration failed")
    p = result.x
    ear = points(p)
    gap = ear[:, 0] - side.hit(-ear[:, 2], ear[:, 1], 90)
    if not np.all(gap[anchor] < 0):
        raise ValueError("Some pinna roots miss the temple. Check the profile and seat guides")
    before, after = score(preset), score(p)
    pose = {
        "origin": p[:3].tolist(),
        "scale": float(p[5]),
        "yaw": float(p[3]),
        "pitch": float(p[4]),
        "span": float(p[6]),
    }
    return pose, {
        "placement": pose,
        "inserted": float(np.mean(gap < 0)),
        "gaps": gap[anchor].round(2).tolist(),
        "support": {
            k: [float(np.mean(abs(v))) for v in (before[k], after[k])]
            for k in before
            if len(before[k])
        },
    }


def exposed(root, model):
    """Score the visible section independently of the exposed contour of the ear itself."""
    from .face.shapes import subset

    e = model.meshes["Ears"]
    side = Surface([subset(e, e.p[:, 0] > 0)])
    scalp = Surface([model.meshes["Skin"]])
    shells = Surface([m for k, m in model.meshes.items() if k != "Ears"])
    score = {}
    for sheet, name, cam, _ in projections(root, model.marks):
        rows = sheet["views"][name]["ear"]["rows"]
        sign = -1 if cam["yaw"] < 0 else 1
        # For a left-facing actor measure the near ear. Hair can be asymmetric.
        ear = side if sign > 0 else Surface([subset(e, e.p[:, 0] < 0)])
        score[sheet["sheet"] + "#" + name] = row_overlap(cam, rows, ear, scalp, shells)
    return score


def row_overlap(cam, rows, ear, scalp, shells):
    yaw = cam["yaw"]
    s = cam["scale"]
    roi = np.concatenate([row[1:] for row in rows])
    x = np.arange(min(roi) - s * 55, max(roi) + s * 55, 0.5)
    y = np.array([line[0] for line in rows])
    goal = np.zeros((len(y), len(x)), bool)
    for g, (_, *ranges) in zip(goal, rows, strict=True):
        for lo, hi in np.array(ranges).reshape(-1, 2):
            g |= (x >= lo) & (x < hi)

    def depth(scene):
        return np.nan_to_num(
            scene.hit(
                (x[None, :] - cam["origin"][0]) / s, (y[:, None] - cam["origin"][1]) / s, yaw
            ),
            nan=-np.inf,
        )

    z = depth(ear)
    raw = z > depth(scalp)
    seen = z > depth(shells)

    def iou(mask):
        return float(np.count_nonzero(goal & mask) / max(1, np.count_nonzero(goal | mask)))

    def runs(mask):
        edge = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        return np.round(x[0] + 0.5 * edge, 2).tolist()

    return {
        "rawIoU": iou(raw),
        "visibleIoU": iou(seen),
        "missedByEar": int(np.count_nonzero(goal & ~raw)),
        "covered": int(np.count_nonzero(goal & raw & ~seen)),
        "visible": [[float(h), *runs(v)] for h, v in zip(y, seen, strict=True)],
    }


def check_seat(model, poses):
    """Test the delivered resolutions, including the back of both lobes."""
    from dataclasses import replace

    from .face.contact import crossings, edges
    from .face.topology import restore, structure

    ear = model.meshes["Ears"]
    skin = model.meshes["Skin"]
    topo = structure(replace(ear, quads=restore(ear.f[: ear.pairs * 2])))
    contact = {}
    e, u = edges(ear.f), edges(skin.f)
    for name in poses:
        (a, _), (b, _) = crossings(ear.p, ear.f, skin.p + skin.morph.get(name, 0.0), skin.f, e, u)
        ix = np.unique(np.r_[a.ravel(), b.ravel()])
        spans = {}
        for side, sign in [("L", 1), ("R", -1)]:
            y = ear.p[ix[sign * ear.p[ix, 0] > 0], 1]
            spans[side] = {
                "count": len(y),
                "verticalRange": float(np.ptp(y) / np.ptp(ear.p[:, 1])) if len(y) else 0.0,
            }
        contact[name or "rest"] = spans
    return {"topology": topo, "contact": contact}


def register_mesh(packet, root):
    """Fit the existing pinnae as attached parts. Keep concha and helix together."""
    from scipy.spatial.transform import Rotation

    from .mesh import BASIS
    from .mount import space

    m = packet.meshes()
    skin = m["Skin"] if "Skin" in m else m["Face"]
    pinna = m["Ears"]
    left = pinna.p[:, 0] > 0
    cloud = pinna.p[left]
    origin = cloud.mean(0)
    extent = np.ptp(cloud[:, 1])
    scene = Surface([skin])
    samples = measures(root, packet.profile["marks"])
    if not samples:
        return None

    def clearance(p):
        return p[:, 0] - scene.hit(-p[:, 2], p[:, 1], 90)

    initial = clearance(cloud)
    roots = np.flatnonzero(initial < -0.02 * extent)
    if not len(roots):
        roots = np.argsort(initial)[:4]
    rows = [e for e in samples if e[-1] in ("front", "side") and len(e[2])]

    def matrix(x):
        return Rotation.from_rotvec(x[3:6]).as_matrix() * x[6]

    def points(x):
        return origin + x[:3] + (cloud - origin) @ matrix(x).T

    def residual(x):
        p = points(x)
        terms = [
            (x - np.r_[np.zeros(6), 1])
            / [0.25 * extent, 0.18 * extent, 0.6 * extent, 0.28, 0.28, 0.28, 0.13]
        ]
        for _, n, t, w, _kind in rows:
            terms.append(((p @ n.T).max(0) - t) * np.sqrt(w / len(t)))
        gap = clearance(p[roots])
        terms.append(
            2 * np.maximum(0, np.nan_to_num(gap, nan=extent) + extent * 0.015) / np.sqrt(len(gap))
        )
        return np.concatenate(terms)

    fit = least_squares(
        residual,
        np.r_[np.zeros(6), 1],
        bounds=([-extent] * 3 + [-0.65] * 3 + [0.74], [extent] * 3 + [0.65] * 3 + [1.32]),
        diff_step=1e-4,
    )
    if not fit.success:
        raise ValueError("Cannot fit original ears")
    x = fit.x

    def support(p):
        return {
            name: float(abs((p @ n.T).max(0) - t).mean()) for name, n, t, _, _ in samples if len(t)
        }

    sign = np.where(left[:, None], 1.0, [-1.0, 1, 1])
    p = (origin + x[:3] + (pinna.p * sign - origin) @ matrix(x).T) * sign
    n = unit((pinna.n * sign) @ matrix(x).T) * sign
    b = next(v for v in packet.doc["meshes"] if v["name"] == "Ears")["primitives"][0]
    if b.get("targets"):
        raise ValueError("Reorient ear morphs before registration")
    packet.replace(b["attributes"]["POSITION"], space(packet).world(p))
    packet.replace(b["attributes"]["NORMAL"], n * BASIS)
    return {
        "before": support(cloud),
        "after": support(p[left]),
        "inset": float(np.mean(clearance(p[left]) < 0)),
        "translation": x[:3].tolist(),
        "rotation": x[3:6].tolist(),
        "scale": float(x[6]),
    }
