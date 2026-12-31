"""Measure both registered and held-out views against the same finished surface."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import least_squares

from ..mesh import Mesh
from ..reference import axes, inclination, ink, load_book, project, source
from .contour import nose_angle
from .silhouette import Surface


def track(depth, line, step):
    """Prefer the foreground break and follow it from ray to ray.

    At the transition from empty background to neck, a second silhouette
    can be both closer to the ink and steeper. Compare the entry depths
    and favour candidates supported by the neighbouring rays. Never
    replace a missing measurement with the local prediction.
    """
    d = gaussian_filter1d(np.nan_to_num(depth, nan=-300.0), 0.68 / step, axis=1)
    slope = -np.gradient(d, step, axis=1)
    peak = (slope == maximum_filter1d(slope, 7, axis=1)) & (slope >= 1.0)
    # A fold in the continuously visible cheek can be closer to the
    # camera. Do not equate a weak slope there with a silhouette.
    quality = np.clip(slope / 9.0, 0, 1.0)
    peak &= quality >= 0.5 * np.max(quality, axis=1, keepdims=True)
    width = max(1, round(1.0 / step))
    entry = maximum_filter1d(d, size=2 * width + 1, axis=1)
    front = np.max(np.where(peak, entry, -np.inf), axis=1)
    gap = np.maximum(0.0, front[:, None] - entry)
    weight = quality * np.exp(-abs(line) / 6.0 - gap / max(step, np.ptp(line) / 2.0))
    rank = np.where(peak, weight, -1.0)
    primary = rank.argmax(1)
    present = peak.any(1)
    neighbour = np.where(present, line[primary], np.nan)
    spans = np.lib.stride_tricks.sliding_window_view(np.pad(neighbour, 2, mode="edge"), 5)
    use = np.count_nonzero(np.isfinite(spans), axis=1) >= 3
    centre = np.zeros(len(spans))
    centre[use] = np.nanmedian(spans[use], axis=1)
    follow = np.exp(-np.abs(line - centre[:, None]) * use[:, None] / 6.0)
    pick = np.where(peak, rank * follow, -1).argmax(1)
    return line[pick], present


def tip_interval(xy, height):
    """Width of the connected silhouette within 1% of its lowest point.

    Smooth both polylines equally in sampling order. A cropped stroke,
    missing support or an unresolved peak gives no estimate.
    """
    points = np.asarray(xy, float)
    if len(points) < 5 or not np.isfinite(points).all():
        return None
    x, y = gaussian_filter1d(points, 1.15, axis=0).T
    k = int(np.argmax(y))
    floor = y[k] - 0.01 * height
    left = np.flatnonzero(y[:k] < floor)
    right = np.flatnonzero(y[k:] < floor)
    if not len(left) or not len(right):
        return None
    i = left[-1]
    j = k + right[0]
    lo = np.interp(floor, y[i : i + 2], x[i : i + 2])
    hi = np.interp(floor, y[j - 1 : j + 1][::-1], x[j - 1 : j + 1][::-1])
    if not lo < x[k] < hi:
        return None
    return {"at": [float(x[k]), float(y[k])], "width": float(hi - lo)}


def displacement(normals, distances):
    """First-order diagnostic. A shared shift is not a new camera.

    A screen translation t contributes normal @ t to the observed
    distances. Leave the measured samples untouched in the report.
    """
    errors = np.asarray(distances, float)
    use = np.isfinite(errors)
    if use.sum() < 5:
        return None
    a = normals[use]
    b = errors[use]
    shift, _, rank, _ = np.linalg.lstsq(a, b, rcond=0.03)
    if rank < 2:
        return None
    shape = np.abs(b - a @ shift)
    return {"shift": shift.tolist(), "mean": float(shape.mean()), "maximum": float(shape.max())}


def tip_report(points, normal, row, height):
    s = row["camera"]["scale"]
    ref = tip_interval(points, height * s)
    e = np.asarray(row["direct"]["distances"], float)
    mesh = tip_interval(points + normal * e[:, None], height * s)
    if ref is None or mesh is None:
        return {"reference": ref, "model": mesh}
    # Coordinates stay in the source sheet. Widths and offsets are
    # also reported in the common authoring unit for comparisons.
    return {
        "reference": ref,
        "model": mesh,
        "widths": [ref["width"] / s, mesh["width"] / s],
        "offset": ((np.array(mesh["at"]) - ref["at"]) / s).round(3).tolist(),
    }


def compare(scene, yaw, points, normal, scale, contrast, radius=27, step=0.25):
    """Search the nearest depth break on a ray. A neck behind the jaw is valid."""
    line = np.arange(-radius, radius + 0.1 * step, step)
    x, y = (points[:, None] + normal[:, None] * line[None, :, None]).transpose(2, 0, 1)
    depth = scene.hit(x, y, yaw)
    gap, keep = track(depth, line, step)
    seen = (contrast >= 19) & keep
    e = gap * scale

    def stats(func):
        return float(func(np.abs(e[seen]))) if seen.any() else None

    return {
        "detected": int(seen.sum()),
        "total": len(seen),
        "mean": stats(np.mean),
        "maximum": stats(np.max),
        "distances": [float(q) if ok else None for q, ok in zip(e, seen, strict=True)],
    }


def camera(view, anchors):
    """Hold scale and yaw fixed. Translate the camera with both pupils together."""
    guide = view["guide"]
    delta = np.mean(
        [np.array(view["points"][name]) - project(anchors[name], view) for name in guide], axis=0
    )
    return {"scale": view["scale"], "yaw": view["yaw"], "origin": (view["origin"] + delta).tolist()}


def calibrated_views(view, marks):
    """Registration alternatives that exclude the jaw, mouth or trace.

    Keep the input scale. Infer pitch using the same rule as the cage. Then
    allow roll and yaw to vary, using the tip of the nose as a third point.
    Do not pick the camera that minimises contour error.
    """
    keys = ["pupilR", "pupilL", "nose"]
    if any(k not in marks or k not in view["points"] for k in keys):
        return
    src = np.array([marks[k] for k in keys])
    dst = np.array([view["points"][k] for k in keys])
    scale = view["scale"]
    yaw = view["yaw"]
    pitch = inclination(yaw, dst, scale, src[1, 0] - src[0, 0])
    eye = src[:2].mean(0)
    at = dst[:2].mean(0)

    def errors(v):
        return (((src - eye) @ axes(*v)[:2].T) * scale - (dst - at)).ravel()

    start = np.array([yaw, pitch, 0])
    yield "inclined", start, at, eye
    other = nose_angle(dst[:2], dst[2], scale, src[2, 2] - eye[2])
    if other is not None and other * yaw > 0:
        elevation = inclination(other, dst, scale, src[1, 0] - src[0, 0])
        yield "noseAngle", np.array([other, elevation, 0.0]), at, eye
    fit = least_squares(errors, start, bounds=(start - [15, 15, 15], start + [15, 15, 15]))
    if not fit.success:
        raise ValueError("Oblique camera calibration failed")
    yield "threePoints", fit.x, at, eye


def alternatives(view, mesh, marks, points, normals, confidence):
    out = {}
    for key, angles, at, eye in calibrated_views(view, marks):
        R = axes(*angles)
        s = view["scale"]
        candidate = {
            "yaw": float(angles[0]),
            "pitch": float(angles[1]),
            "roll": float(angles[2]),
            "scale": s,
            "origin": (at - s * R[:2] @ eye).tolist(),
        }
        rotated = Surface([Mesh(mesh.p @ R.T, mesh.f, None)])
        uv = (points - candidate["origin"]) / s
        diff = {
            k: (project(marks[k], candidate) - v).round(3).tolist()
            for k, v in view["points"].items()
            if k in marks
        }
        out[key] = {
            "camera": candidate,
            "residuals": diff,
            "direct": compare(rotated, 0, uv, normals, s, confidence),
        }
    return out


def flank(mesh, image, view, camera):
    """Bound the skin at the far eye and measure only the unobscured cheek.

    A bright skin pixel bordering hair is an interior witness. The actual
    outline can be *behind* the hair. The primary cheek can also supply measurements for the fit.
    """
    from scipy.ndimage import map_coordinates

    from .silhouette import supports

    side = -np.sign(camera["yaw"])
    R = axes(camera["yaw"], camera.get("pitch", 0), camera.get("roll", 0))
    q = (mesh.p @ R.T) * camera["scale"]
    q[:, :2] += camera["origin"]
    q[:, 0] *= side
    rotated = Mesh(q, mesh.f, None)
    result = {}
    if "inside" in view:
        xy = np.array(view["inside"], float) + 0.5
        gap = side * xy[:, 0] - supports(rotated, xy[:, 1], [0])[:, 0]
        result["inside"] = {
            "outside": int(np.sum(gap > 0)),
            "total": len(gap),
            "meanShortfall": float(np.maximum(0, gap).mean()),
            "worstShortfall": float(np.maximum(0, gap).max()),
            "clearances": (-gap).round(3).tolist(),
        }
    if "clearCheek" in view:
        x, y = np.asarray(view["clearCheek"]).T
        h = np.arange(y[0], y[-1] + 1, dtype=float) + 0.5
        dx = np.arange(-5, 5.1, 0.25)
        samples = np.interp(h, y, x)[:, None] + side * dx
        Y = np.broadcast_to(h[:, None], samples.shape)
        grey = map_coordinates(image.mean(2), [Y - 0.5, samples - 0.5], order=1)
        delta = grey[:, :-8] - grey[:, 8:]
        k = np.argmax(delta - 4 * abs(dx[4:-4]), axis=1)
        i = np.arange(len(h))
        found = delta[i, k] >= 19
        distance = supports(rotated, h, [0])[:, 0] - side * samples[i, k + 4]
        result["cheek"] = {
            "detected": int(found.sum()),
            "total": len(h),
            "mean": float(abs(distance[found]).mean()) if found.any() else None,
            "maximum": float(abs(distance[found]).max()) if found.any() else None,
            "distances": [
                round(float(v), 3) if ok else None for v, ok in zip(distance, found, strict=True)
            ],
        }
    return result


def signed_bow(points, yaw):
    """Signed perpendicular offset from the projected nose–chin segment."""
    nose, mouth, chin = np.asarray(points)
    d = chin - nose
    if np.linalg.norm(d) <= 1e-8 or abs(np.sin(np.deg2rad(yaw))) < 1e-4:
        raise ValueError("Cannot assess sagittal curvature from this camera")
    return float(np.sign(yaw) * (mouth - nose) @ [-d[1], d[0]] / np.linalg.norm(d))


def mouth_views(view, camera, marks, lip):
    """Separate the sagittal material point and the midpoint of the projected corners."""
    keys = ("nose", "mouth", "chin")
    ref = np.asarray([view["points"][key] for key in keys])
    pred = project([marks[key] for key in keys], camera)
    corner = project(lip[[0, -1]], camera).mean(0)
    return {
        "cornerMidpointX": float(corner[0] - ref[1, 0]),
        "sagittalX": float(pred[1, 0] - ref[1, 0]),
        "drawnBow": signed_bow(ref, camera["yaw"]),
        "projectedBow": signed_bow(pred, camera["yaw"]),
    }


def lip_trace(obs, lip):
    x, y = np.asarray(obs["stroke"]["pixels"]).T
    projected = project(lip, obs["front"])
    error = np.interp(x, *projected.T) - y
    return {"samples": len(x), "mean": float(abs(error).mean()), "max": float(abs(error).max())}


def jaw_views(root, mesh, marks, lip):
    book = load_book(root)
    scene = Surface([mesh])
    out = {}
    for sheet in [book, book.get("support")]:
        if sheet is None:
            continue
        for name, v in sheet["views"].items():
            if v["role"] not in {"check", "contour"} or "ink" not in v:
                continue
            image = source(root, sheet)
            points, n, c = ink(image, v["ink"])
            view = camera(v, marks)
            s = view["scale"]
            pts = (points - view["origin"]) / s
            diff = {k: project(marks[k], view) - v["points"][k] for k in v["points"] if k in marks}
            at_chin = pts + diff["chin"] / s
            entry = out[sheet["sheet"] + "#" + name] = {
                "role": v["role"],
                "camera": view,
                "residuals": {k: v.round(3).tolist() for k, v in diff.items()},
                "ink": points.round(2).tolist(),
                "contrast": c.round(1).tolist(),
                "direct": compare(scene, view["yaw"], pts, n, s, c),
                "atChin": compare(scene, view["yaw"], at_chin, n, s, c),
                **alternatives(v, mesh, marks, points, n, c),
            }
            for camera_row in [entry] + [
                entry[k] for k in ("inclined", "noseAngle", "threePoints") if k in entry
            ]:
                camera_row["arc"] = displacement(n, camera_row["direct"]["distances"])
                if {"chin", "pupilL"} <= marks.keys():
                    camera_row["tip"] = tip_report(
                        points, n, camera_row, marks["chin"][1] - marks["pupilL"][1]
                    )
                camera_row["flank"] = flank(mesh, image, v, camera_row["camera"])
                if {"nose", "mouth", "chin"} <= v["points"].keys():
                    camera_row["mouth"] = mouth_views(v, camera_row["camera"], marks, lip)
    return out


def landmarks(mesh, eye, lip, left, right):
    """Mark the forward turn under the chin without picking the throat."""
    x, y, z = mesh.p.T
    half = eye[0]
    m = np.median(lip, axis=0)
    mouth = lip[np.argmin(abs(lip[:, 0]))]
    nose = np.argmax(np.where((y > eye[1]) & (y < m[1]), z, -np.inf))
    centre = abs(x) < 0.03 * half
    chin = np.where(centre & (z > z[nose] - 1.3 * half) & (y > m[1]), y, -np.inf)
    band = np.where(chin > np.max(chin) - 0.26)[0]
    tip = (mesh.p[band].min(0) + mesh.p[band].max(0)) * 0.5
    tip[0] = 0
    return {"pupilL": left, "pupilR": right, "nose": mesh.p[nose], "chin": tip, "mouth": mouth}


def eye_views(m, obs, marks, step=0.25):
    """Measure the silhouette of exposed pigment. A pole is not the visual centre."""
    from .ocular import Plate

    center = marks["pupilL"]
    globe = m["IrisL"]
    shells = [(m[k].p, m[k].f) for k in ("Skin", "Kohl", "Lashes", "Sclera")]
    out = {}
    for angle in [0, 45, 90]:
        plate = Plate(center, 2 * center[0], 1.8 * center[0], step, angle)
        visible = plate.depth([(globe.p, globe.f)]) < plate.depth(shells)
        if not visible.any():
            raise ValueError(f"Missing iris at {angle} degrees")
        x, y = plate.xy[visible].T
        a = np.deg2rad(angle)
        horizontal = np.array([np.cos(a), 0, -np.sin(a)])
        X = x + center @ horizontal
        lead = 0.5 * (X.min() + X.max())
        row = {
            "width": float(np.ptp(X) + step),
            "height": float(np.ptp(y) + step),
            "centre": float(lead),
            "area": float(visible.sum() * step * step),
        }
        if angle == 90:
            setback = lead - marks["nose"] @ horizontal
            row.update(
                setback=float(setback), errors=[float(setback - v) for v in obs["irisSetback"]]
            )
        out[str(angle)] = row
    return out
