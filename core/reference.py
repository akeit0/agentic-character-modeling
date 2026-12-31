"""Ortho cameras, manually identified landmarks and confidence-limited measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .mesh import smooth, unit


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


PORTRAIT = Path(__file__).resolve().parents[1] / "templates" / "portrait"


def settings(root, name):
    """Inherit shared styles and rig defaults. A list replaces an entire curve."""

    def merged(base, custom):
        return {
            **base,
            **{
                key: merged(base.get(key, {}), value) if isinstance(value, dict) else value
                for key, value in custom.items()
            },
        }

    path = root / (name + ".json")
    base = read(PORTRAIT / (name + ".json"))
    if name in {"paint", "ear"} and not path.exists():
        return base
    return merged(base, read(path))


def axes(yaw, pitch=0.0, roll=0.0):
    """Orthographic screen frame in Y-down coordinates. Positive pitch looks up."""
    a, b, r = np.deg2rad([yaw, pitch, roll])
    horizontal = np.array([np.cos(a), 0, -np.sin(a)])
    sight = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    vertical = np.cross(sight, horizontal)
    return np.array(
        [
            np.cos(r) * horizontal - np.sin(r) * vertical,
            np.sin(r) * horizontal + np.cos(r) * vertical,
            sight,
        ]
    )


def inclination(yaw, pupils, scale, span):
    """Attribute the pupil height difference to pitch alone, with a small-tilt prior."""
    rise = pupils[1][1] - pupils[0][1]
    baseline = -scale * span * np.sin(np.deg2rad(yaw))
    if abs(baseline) < 1e-5:
        raise ValueError("Cannot infer pitch from a frontal pupil pair")
    return float(np.degrees(np.arcsin(np.clip(rise / baseline, -0.18, 0.18))))


def project(p, view):
    """Positive yaw turns the nose to screen left."""
    frame = axes(view["yaw"], view.get("pitch", 0.0), view.get("roll", 0.0))
    return np.asarray(p, float) @ frame[:2].T * view["scale"] + view["origin"]


def fit_point(observations, views):
    system = []
    heights = []
    for name, xy in observations.items():
        camera = views[name]
        if camera["role"] != "fit":
            raise ValueError(f"Do not fit a comparison camera ({name})")
        a = np.deg2rad(camera["yaw"])
        u, v = (np.array(xy) - camera["origin"]) / camera["scale"]
        heights.append(v)
        system.append([np.cos(a), -np.sin(a), u])
    a, b = np.split(np.array(system), [2], axis=1)
    if np.linalg.matrix_rank(a) < 2:
        return None
    x, z = np.linalg.lstsq(a, b[:, 0], rcond=None)[0]
    return np.array([x, np.median(heights), z])


def trace(rgb, settings):
    """Trace a skin/background boundary only over the user-confirmed clear interval."""
    camera = settings["views"]["side"]
    y0, y1, x0, x1 = settings["profileTrace"]
    if camera["role"] != "fit" or camera["yaw"] != 90:
        raise ValueError("Trace requires a left-facing profile in the construction set")
    delta = np.linalg.norm(rgb[y0:y1, x0:x1] - settings["background"], axis=2)
    # A coherent run is more reliable than the first isolated foreground pixel.
    mask = delta > 30
    visible = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
    if not visible.any(axis=1).all() or mask[:, 0].any():
        raise ValueError("Profile missing or clipped. Check the trace region.")
    y = np.arange(y0, y1)
    x = gaussian_filter1d(visible.argmax(axis=1).astype(float), 1.35) + x0
    ox, oy = camera["origin"]
    return np.c_[y - oy, ox - x] / camera["scale"]


def source(root, book):
    manifest = read(root / "provenance.json")
    path = root / book["sheet"]
    row = next((r for r in manifest["sources"] if r["file"] == book["sheet"]), None)
    if row is None:
        raise ValueError("Register the source in provenance.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("The image changed. Register the new sheet and measurements together.")
    with Image.open(path) as pic:
        if list(pic.size) != book["size"]:
            raise ValueError("Landmarks were recorded at a different resolution")
        return np.asarray(pic.convert("RGB"), float)


def jawline(rgb, book):
    """Follow the first sustained light-to-dark transition below the cheek."""

    v = book["views"]["front"]
    line = book["features"]["jaw"]
    if v["role"] != "fit" or v["yaw"] != 0:
        raise ValueError("Jaw requires a frontal construction camera")
    x = np.arange(line["start"], line["end"] + 0.01, 1.0)
    y = np.interp(x, *np.transpose(line["window"]))
    r = line["radius"]
    h = y[:, None] + np.arange(-r, r + 0.01, 0.25)
    records = []
    for s in [-1, 1]:
        xx, yy = np.broadcast_arrays(
            v["origin"][0] + s * x[:, None] * v["scale"], h * v["scale"] + v["origin"][1]
        )
        intensity = map_coordinates(rgb.mean(2), [yy - 0.5, xx - 0.5], order=1)
        light = intensity[:, :-8]
        contrast = light - intensity[:, 8:] + 0.46 * (light - 200)
        best = contrast.argmax(1)
        for j, k in enumerate(best):
            if contrast[j, k] > line["gradient"]:
                records.append([s * x[j], h[j, k + 4], round(float(contrast[j, k]), 1)])
    if len(records) < len(x):
        raise ValueError("Insufficient jaw support")
    return records


def underside(rgb, book, chin):
    """Digitize the return from the chin, including the turn towards the throat.

    Follow the centre of the stroke on a quarter-pixel grid. Its line
    width varies over the midline, neck shadow, shirt and hair.
    """

    side = book["views"]["side"]
    if side["role"] != "fit" or side["yaw"] != 90:
        raise ValueError("Underside requires a registered profile")
    xs, ys = np.transpose(book["features"]["underJaw"])
    x = np.arange(xs[0], xs[-1] + 0.1)
    y = np.interp(x, xs, ys)
    steps = np.arange(-6, 6.1, 0.25)
    xx, yy = np.broadcast_arrays(x[:, None], y[:, None] + steps)
    grey = map_coordinates(rgb.mean(2), [yy - 0.5, xx - 0.5], order=1)
    contrast = grey[:, :-12] - grey[:, 12:]
    score = contrast - 5 * abs(steps[6:-6])
    peak = score.argmax(1)
    strength = np.max(contrast, axis=1)
    good = strength > 35
    if not good.mean() > 0.75:
        raise ValueError("Too little jaw to throat contrast")
    trace = y + steps[peak + 6]
    row = gaussian_filter1d(np.interp(x, x[good], trace[good]), 2.1)
    z = (side["origin"][0] - x) / side["scale"]
    # The profile and front drawing can disagree in elevation. Match the
    # common chin height, then preserve the contour and slope behind it.
    h = chin[1] + (row - max(row)) / side["scale"]
    return np.c_[z, h][::-1].round(3).tolist()


def canopy(rgb, book, view):
    """Follow the main hair mass radially. Ignore separated strands."""
    from scipy.ndimage import median_filter

    camera = book["views"][view]
    if camera["role"] != "fit":
        raise ValueError("Comparison image used as a construction camera")
    cfg = book["features"]["crown"]
    _, y, depth = cfg["centre"]
    yaw = camera["yaw"]
    angles = np.deg2rad(np.arange(-116, 117, 0.5))
    r = np.arange(*cfg["radii"], 0.5)
    axis = np.stack([np.sin(angles), -np.cos(angles)], axis=-1)
    c = project([0, y, depth], camera)
    uv = c + axis[:, None] * r[None, :, None] * camera["scale"]
    delta = np.linalg.norm(rgb - book["background"], axis=-1)
    background = (
        map_coordinates(
            delta, uv[..., ::-1].transpose(2, 0, 1) - 0.5, order=1, mode="constant", cval=0
        )
        < 24
    )
    coherent = background[:, :-4] & background[:, 2:-2] & background[:, 4:]
    if not coherent.any(axis=1).all() or coherent[:, 0].any():
        raise ValueError(f"Check hair samples in {view}")
    edge = r[coherent.argmax(axis=1)]
    main = gaussian_filter1d(median_filter(edge, 19), 3.0)
    return (
        (np.array([0.0, y]) + main[:, None] * axis - [depth * np.sin(np.deg2rad(yaw)), 0.0])[::4]
        .round(2)
        .tolist()
    )


def expressions(rgb, features):
    """Measure a band relative to its own corners, independently on each side."""
    left, right = features["columns"]
    xs = np.arange(left, right + 1)
    t = (xs - left) / (right - left)
    a = np.stack([1 - t, t, np.sin(np.pi * t) ** 1.18], axis=1)
    sx, sy = features["scale"]
    lids = {}
    for key, (centre, top, bottom) in features["closed"].items():
        edges = []
        for sign in [-1, 1]:
            trace = rgb[top:bottom, centre + sign * xs].mean(2)
            line = []
            for col in trace.T:
                hits = np.flatnonzero(col < features["density"])
                if not len(hits):
                    raise ValueError(f"Missing {key} lash margin")
                streak = max(np.split(hits, np.where(np.diff(hits) > 1)[0] + 1), key=len)
                line.append([streak.min() + top, streak.max() + top + 1])
            edges.append(np.asarray(line))
        mark = np.mean(edges, axis=0)
        arch = np.linalg.lstsq(a, mark[:, 1], rcond=None)[0]
        lids[key] = {
            "rise": float(arch[-1] / sy),
            "width": float(np.median(np.diff(mark, axis=1)[(t > 0.28) & (t < 0.72)]) / sy),
        }
    mouths = {}
    for name, (l, u, r, d) in features["mouths"].items():
        mouths[name] = {
            "width": (r[0] - l[0]) / sx,
            "height": (d[1] - u[1]) / sy,
            "turn": ((r[1] + l[1]) / 2 - u[1]) / sy,
        }
    if "noseMouth" in features:
        # Heights of the ink mark below the nose and the biting edge.
        # Use the closed drawing as the denominator, preserving local scale.
        levels = features["noseMouth"]
        nose, lip = levels["rest"]
        for name, m in mouths.items():
            top = features["mouths"][name][1][1]
            n, enamel = levels[name]
            m["exposure"] = (enamel - top) / sy
            m["upperFraction"] = (top - n) / (lip - nose)
    if "sideMotion" in features:
        # Measure the relative setback of the lower lip after removing
        # head pitch and scale. Nose and ear anchors move with the skull.
        shot = features["sideMotion"]
        a, b, lip = (np.asarray(shot[k], float) for k in ("bind", "pose", "rim"))
        A, B = a - a.mean(0), b - b.mean(0)
        U, s, Vh = np.linalg.svd(B.T @ A)
        rotation = U @ Vh
        if np.linalg.det(rotation) < 0:
            raise ValueError("Mirrored lip study")
        similarity = rotation * s.sum() / (B * B).sum()
        dx, dy = (lip[1] - lip[0]) @ similarity
        if dy <= 0 or dx < 0:
            raise ValueError("Expected an open, left-facing profile")
        mouths[shot["key"]]["profile"] = {
            "pitch": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
            "rms": float(np.sqrt(np.mean(np.sum((B @ similarity - A) ** 2, axis=1)))),
            "setback": float(dx),
            "gap": float(dy),
            "behindNose": float(((lip[0] - b[0]) @ similarity)[0] / sy),
            "ratio": float(dx / dy),
        }
        if "corner" in shot:
            run = ((np.asarray(shot["corner"]) - lip[0]) @ similarity)[0]
            mouths[shot["key"]]["profile"]["corner"] = float(run / sx)
        if "chin" in shot:
            u, v = np.asarray(shot["chin"])
            delta = (v - b[0]) @ similarity - (u - a[0])
            mouths[shot["key"]]["profile"]["chinTravel"] = (delta / sy).tolist()
    return {"closed": lids, "mouths": mouths}


def ink(image, guide, extension=None, yaw=None):
    """Search perpendicular to the hand trace. Retain contrast and missing rays."""
    raw = np.asarray(guide, float)
    if np.any(np.diff(raw[:, 0]) <= 0):
        raise ValueError("Record the jaw from left to right")
    if extension is not None:
        # Continue a contiguous exposed cheek in the direction of the stroke.
        # Its final annotated row shares the endpoint with the lower curve.
        cheek = np.array(extension, float)
        if not yaw or not np.all(np.diff(cheek[:, 1]) > 0):
            raise ValueError("Specify an oblique camera and trace the cheek from top to bottom")
        edge = raw[-1 if yaw < 0 else 0]
        if np.linalg.norm(cheek[-1] - edge) > np.median(
            np.linalg.norm(np.diff(raw, axis=0), axis=1)
        ):
            raise ValueError("Only join a continuous, visible stroke")
        raw = np.vstack((raw, cheek[-2::-1])) if yaw < 0 else np.vstack((cheek[:-1], raw))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    line = CubicSpline(arc, raw, bc_type="natural")
    t = np.arange(0, arc[-1] + 0.01, 2.0)
    pts = line(t)
    tangent = unit(line(t, 1))
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    step = np.arange(-7, 7.01, 0.25)
    p = pts[:, None] + normal[:, None] * step[None, :, None]
    trace = map_coordinates(image.mean(2), p[..., ::-1].transpose(2, 0, 1) - 0.5, order=1)
    g = trace[:, :-8] - trace[:, 8:]
    i = (g - abs(step[4:-4]) * 4).argmax(1)
    return pts + step[i + 4, None] * normal, normal, g[np.arange(len(t)), i]


def lip_stroke(image, anchors):
    """Fit the closed seam in the front drawing, including faint central pixels."""
    from scipy.optimize import least_squares

    a, c, b = np.asarray(anchors, float)
    x = np.arange(int(np.ceil(a[0])), int(b[0]))
    u = abs((x + 0.5 - 0.5 * (a[0] + b[0])) / (0.5 * (b[0] - a[0])))
    pad = max(3, int(0.10 * len(x)))
    lo, hi = int(min(a[1], b[1], c[1])) - pad, int(max(a[1], b[1], c[1])) + pad
    # Suppress broad colour changes by using the local background on each column.
    values = image[lo:hi, x, 1]
    floor = np.maximum(values[:2].mean(0), values[-2:].mean(0))
    mass = np.maximum(floor - values - 8, 0)
    y = np.arange(lo, hi) + 0.5
    support = mass.sum(0)
    good = support > 0.05 * support.max()
    if good.sum() < 0.6 * len(x):
        raise ValueError("Insufficient contrast along the closed mouth")
    height = ((y @ mass) / np.maximum(1, support))[good]

    def errors(params):
        level, rise, power = params
        return level - rise * u[good] ** power - height

    turn = c[1] - 0.5 * (a[1] + b[1])
    fit = least_squares(
        errors,
        [c[1], turn, 2],
        loss="soft_l1",
        bounds=([c[1] - pad, turn - pad, 1.2], [c[1] + pad, turn + pad, 4.5]),
    )
    return {
        "height": float(fit.x[0]),
        "rise": float(fit.x[1]),
        "power": float(fit.x[2]),
        "pixels": np.c_[x[good] + 0.5, height].round(3).tolist(),
        "error": float(abs(fit.fun).mean()),
    }


def lip_profile(line, eye, front, back, chin):
    """Pair the heights of corresponding lips before sampling profile depth."""
    from scipy.interpolate import PchipInterpolator

    y, z = line.T
    nose = y[z.argmax()]
    if not eye < nose < min(front, back) <= max(front, back) < chin:
        raise ValueError("The mouth must be between nose and chin")
    remap = PchipInterpolator([eye, nose, back, chin], [eye, nose, front, chin])
    h = np.where((y > nose) & (y <= chin), remap(y), y)
    if np.any(np.diff(h) <= 0):
        raise ValueError("Crossed facial landmarks")
    # The image filter above works in source rows. After registration the
    # spacing changes. Fair the small lip arc in anatomical units, at a
    # constant bandwidth, without moving the tip of the nose or the chin.
    length = front - nose
    stations = np.linspace(h[0], h[-1], 4 * len(h))
    profile = np.interp(stations, h, z)
    sigma = length * 0.10 / (stations[1] - stations[0])
    eased = np.interp(h, stations, gaussian_filter1d(profile, sigma))
    gain = smooth(nose, nose + length / 3, h) * smooth(min(chin, front + length), front, h)
    return np.c_[h, z + gain * (eased - z)]


def neck_trace(rgb, view, anchors):
    """Refine two edge witnesses across adjacent scan lines."""
    if isinstance(anchors, dict):
        pair = np.asarray(anchors.get("inferred"), dtype=float)
        if (
            pair.shape != (2, 2)
            or not np.isfinite(pair).all()
            or pair[0, 1] != pair[1, 1]
            or pair[0, 0] >= pair[1, 0]
            or view["yaw"] not in (0, 90)
            or not anchors.get("reason")
        ):
            raise ValueError("Document two ordered, level endpoints for the hidden neck")
        (a, height), (b, _) = (pair - view["origin"]) / view["scale"]
        if view["yaw"] == 90:
            a, b = -b, -a
        return [[float(height), float(a), float(b)]]

    pair = np.asarray(sorted(anchors))
    if pair.shape != (2, 2) or pair[0, 1] != pair[1, 1] or view["yaw"] not in (0, 90):
        raise ValueError("Supply level endpoints in a front or side view")
    pair = np.rint(pair).astype(int)
    if np.any(pair < [5, 4]) or np.any(pair >= [rgb.shape[1] - 5, rgb.shape[0] - 4]):
        raise ValueError("Neck witnesses must clear image bounds")
    first, last = pair
    y = np.arange(first[1] - 4, first[1] + 5)
    cols = []
    for x, _ in (first, last):
        dx = np.arange(-5, 6)
        grey = rgb[y[:, None], x + dx].mean(2)
        # Search for the centre of dark ink. A nearby dark background
        # alone is not a boundary, so require a local dip.
        score = grey[:, 1:-1] + 2 * abs(dx[1:-1])
        pos = score.argmin(1) + 1
        i = np.arange(len(y))
        v = grey[i, pos]
        left, right = grey[i, pos - 1], grey[i, pos + 1]
        valid = (v <= left) & (v <= right) & (np.ptp(grey, axis=1) > 32) & (left + right > 2 * v)
        adjust = np.clip(0.5 * (left - right) / np.maximum(0.01, left + right - 2 * v), -0.5, 0.5)
        cols.append(np.where(valid, x + dx[pos] + 0.5 + adjust, np.nan))
    data = np.c_[cols[0], cols[1]]
    keep = np.isfinite(data).all(1)
    if keep.sum() < 5:
        raise ValueError("Not enough clear neck rows")
    a = (data[keep] - view["origin"][0]) / view["scale"]
    if view["yaw"] == 90:
        a = -a[:, ::-1]
    levels = (y[keep] + 0.5 - view["origin"][1]) / view["scale"]
    return np.c_[levels, a].round(3).tolist()


def neck_rows(rgb, book, offset=0.0):
    features = book["features"]
    front = neck_trace(rgb, book["views"]["front"], features["neck"])
    side = np.asarray(neck_trace(rgb, book["views"]["side"], features["throat"]))
    side[:, 1:] += offset
    return {"sheet": book["sheet"], "front": front, "side": side.round(3).tolist()}


def calibrate(book):
    """Register pixel marks in the base head frame without using the check jaw.

    The vertical unit is the eye-to-chin span. Its absolute size is a rig
    convention, not a limit on the relative sizes of the features.
    """
    marks = book["marks"]
    views = book["views"]
    xp = np.array([marks["pupil" + s]["front"] for s in "RL"])
    front = xp.mean(0)
    side = np.mean(
        [p["side"] for k, p in marks.items() if k.startswith("pupil") and "side" in p], axis=0
    )
    fs = (marks["chin"]["front"][1] - front[1]) / 138
    ss = (marks["chin"]["side"][1] - side[1]) / 138
    span = np.diff(xp[:, 0])[0] / fs if fs > 0 else 0
    nose = marks["nose"]["side"][0]
    if min(fs, ss, span, side[0] - nose) <= 0:
        raise ValueError("Expected upright frontal landmarks and a left-facing profile")
    views["front"].update(
        scale=float(fs), yaw=0, origin=[float(front[0]), float(front[1] - 280 * fs)]
    )
    views["side"].update(
        scale=float(ss), yaw=90, origin=[float(nose + 187 * ss), float(side[1] - 280 * ss)]
    )
    for view in views.values():
        if view["role"] not in ("contour", "check"):
            continue
        pts = view["points"]
        a, b = (np.array(pts["pupil" + s]) for s in "RL")
        center = (a + b) * 0.5
        # Two independent distances recover magnification*cos(yaw) and
        # magnification*sin(yaw). A frontal nose can be off the midplane.
        c = (b[0] - a[0]) / span
        dx = (marks["nose"]["front"][0] - front[0]) / fs
        s = (center[0] - pts["nose"][0] + c * dx) * ss / (side[0] - nose)
        factor = np.hypot(c, s)
        if c <= 0 or abs(s) < 1e-5:
            raise ValueError("The 3/4 camera needs two ordered pupils and visible nose setback")
        view.update(
            yaw=float(np.degrees(np.arctan2(s, c))),
            scale=float(factor),
            origin=(center + [s * (187 - (side[0] - nose) / ss), -280 * factor]).tolist(),
            guide=["pupilR", "pupilL"],
        )
    jaw = book["features"]["jaw"]
    # The author traces one side from chin to cheek in source pixels.
    if "pixels" in jaw:
        xy = (np.asarray(jaw["pixels"]) - views["front"]["origin"]) / fs
        xy[:, 0] = np.abs(xy[:, 0])
        if np.any(np.diff(xy[:, 0]) <= 0):
            raise ValueError("Trace the jaw outwards from the chin")
        jaw.update(window=xy.tolist(), start=0, end=float(xy[-1, 0]))


def load_book(root):
    book = read(root / "views.json")
    if book.get("normalize", False):
        calibrate(book)
    return book


def measure(root):
    book = load_book(root)
    views = book["views"]
    rgb = source(root, book)
    for name, v in views.items():
        if v["role"] not in {"fit", "check", "contour"} or v["scale"] <= 0:
            raise ValueError(f"Invalid camera {name}")
    anchors = {k: fit_point(points, views) for k, points in book["marks"].items()}
    colors = {
        k: np.median(rgb[y - 2 : y + 3, x - 2 : x + 3], axis=(0, 1)).tolist()
        for k, (x, y) in book.get("swatches", {}).items()
    }
    x = (
        np.array([book["marks"]["pupil" + s]["front"] for s in "LR"]) - views["front"]["origin"]
    ) / views["front"]["scale"]
    origin = list(anchors["pupilR"])
    origin[0] = float(np.mean(np.abs(x[:, 0])))
    origin[1] = float(np.mean(x[:, 1]))
    f = book["features"]
    margin = f["eye"]

    def chord(c):
        return float(np.hypot(c[2] - c[0], c[3] - c[1]))

    def spans(plates, iris, side, height):
        return [
            np.mean([chord(c) for c in iris]) / plates["front"]["scale"],
            -chord(side) / plates["side"]["scale"],
            chord(height) / plates["front"]["scale"],
        ]

    diameter = [spans(views, book["iris"], f["sideIris"], margin["irisVertical"])]

    def setback(camera, nose, iris):
        # The closest point of a spherical iris is ahead of its pigment chord.
        # Record the endpoints, with the nose as the common datum in side views.
        return float((0.5 * (iris[0] + iris[2]) - nose[0]) / camera["scale"])

    recess = [setback(views["side"], book["marks"]["nose"]["side"], f["sideIris"])]
    profiles = [trace(rgb, book)]
    additional = []
    neck = [neck_rows(rgb, book)]
    apertures = [
        (views["side"], f, lambda y: (y - views["side"]["origin"][1]) / views["side"]["scale"])
    ]
    if "support" in book:
        aux = book["support"]
        extra = aux["features"]
        other = aux["views"]
        extra_rgb = source(root, aux)
        q = trace(extra_rgb, aux)
        # Register the portrait study to the design via two vertical landmarks.
        # Preserve the spread at all other stations for the validation report.
        pupil, chin = [other["side"]["points"][k][1] for k in ["pupilL", "chin"]]

        def local(y):
            return origin[1] + (y - pupil) * (anchors["chin"][1] - origin[1]) / (chin - pupil)

        q[:, 0] = local(q[:, 0] * other["side"]["scale"] + other["side"]["origin"][1])
        apertures.append((other["side"], extra, local))
        offset = anchors["nose"][2] - q[:, 1].max()
        q[:, 1] += offset
        if {"neck", "throat"} <= extra.keys():
            neck.append(neck_rows(extra_rgb, aux, offset))
        if "underJaw" in extra:
            line = np.asarray(underside(extra_rgb, aux, anchors["chin"]))
            line[:, 0] += offset
            side = other["side"]
            z = (side["origin"][0] - side["points"]["chin"][0]) / side["scale"] + offset
            additional.append({"trace": line.round(3).tolist(), "depth": float(z)})
        recess.append(setback(other["side"], other["side"]["points"]["nose"], extra["sideIris"]))
        profiles.append(q)
        diameter.append(spans(other, extra["iris"], extra["sideIris"], extra["irisVertical"]))
    stroke = lip_stroke(rgb, f["lips"])
    seam = (stroke["height"] - views["front"]["origin"][1]) / views["front"]["scale"]
    stroke["profiles"] = []
    for j, (camera, features, level) in enumerate(apertures):
        if "lipSide" not in features:
            continue
        start, mark, end = np.asarray(features["lipSide"])
        before = level(mark[1])
        stroke["profiles"].append(
            {
                "station": float(before),
                "mapped": float(seam),
                "length": float((end[0] - start[0]) / camera["scale"]),
            }
        )
        profiles[j] = lip_profile(profiles[j], origin[1], seam, before, anchors["chin"][1])
    guides = []
    for camera in views.values():
        if camera["role"] == "contour":
            pts, _, confidence = ink(rgb, camera["ink"], camera.get("clearCheek"), camera["yaw"])
            guides.append(
                {
                    "yaw": camera["yaw"],
                    "scale": camera["scale"],
                    "pupils": [camera["points"][k] for k in ("pupilR", "pupilL")],
                    "nose": camera["points"].get("nose"),
                    "trace": pts[confidence > 18].round(3).tolist(),
                }
            )
    vault = {}
    crown = f.get("crown")
    if crown and crown["clearance"] == 0:
        from .face.vault import scan

        aperture = (
            np.ptp(np.vstack([margin["upper"], margin["lower"]])[:, 1]) / views["front"]["scale"]
        )
        vault = scan(rgb, book, origin[1], anchors["chin"][1], aperture)
    return {
        "vault": vault,
        "cameras": {
            k: {field: v[field] for field in ("origin", "scale", "yaw")} for k, v in views.items()
        },
        "oblique": guides,
        "underProfiles": additional,
        "neckRows": neck,
        "stroke": stroke,
        "acting": expressions(source(root, book["acting"]), book["acting"]["features"])
        if "acting" in book
        else {},
        "profiles": [m.round(3).tolist() for m in profiles],
        "colors": colors,
        "diameters": np.round(diameter, 3).tolist(),
        "irisSetback": recess,
        "eye": origin,
        "features": f,
        "jaw": jawline(rgb, book),
        "underJaw": underside(rgb, book, anchors["chin"]) if "underJaw" in f else [],
        "canopy": {k: canopy(rgb, book, k) for k in ("front", "side")}
        if crown and not vault
        else {},
        "front": views["front"],
        "side": views["side"],
        "landmarks": {k: v.tolist() if v is not None else None for k, v in anchors.items()},
    }
