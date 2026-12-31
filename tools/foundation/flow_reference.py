"""Estimate material directions, visible ridges and tied sections from registered sheets."""

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from tools.foundation.fringe import PairedViews
from tools.portrait.ridgelines import connect, ridges


def crop_points(view, xy):
    if view["role"] != "fit" or view.get("pitch", 0) or view.get("roll", 0):
        raise ValueError("Expected a level fit view, never a comparison view")
    points = np.asarray(xy, float)
    x, y, w, h = view["crop"]
    if not (
        np.isfinite(points).all()
        and (points >= [x, y]).all()
        and (points < [w, h]).all()
    ):
        raise ValueError("Guide outside its construction crop")
    return (points - view["origin"]) / view["scale"]


def traces(rgb, view, polygon):
    crop_points(view, polygon)
    a, b = np.array(polygon).min(0).astype(int)
    c, d = np.array(polygon).max(0).astype(int) + 1
    mask = np.zeros((d - b, c - a), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.asarray(polygon) - [a, b])], 1)
    scale = view["scale"]
    img = rgb[b:d, a:c, :3]
    # Only use the approved crop. Contrast is relative to the local drawing.
    p, axis, w = ridges(
        img,
        mask,
        sigma=max(0.88, 1.38 * scale),
        contrast=max(1.1, 0.01 * np.ptp(img)),
        half_pixels=True,
    )
    paths = connect(p + [a, b], axis, w, reach=4.8 * scale)
    kept = [xy for length, xy, _ in paths if length >= 10 * scale]
    if not kept:
        raise ValueError("No connected dark hair strokes in the supplied region")
    samples = []
    for xy in kept:
        curve = (xy - view["origin"]) / scale
        tangent = np.gradient(curve, axis=0)
        norm = np.linalg.norm(tangent, axis=1)
        ok = norm > 1.0e-5
        samples.append(np.c_[curve[ok], tangent[ok] / norm[ok, None], norm[ok]])
    return kept, np.vstack(samples)


def lines(rgb, views, regions, folder, nape_edge=None):
    """Record the subpixel evidence. Discard all non-fitting pixels in the plates."""
    from PIL import Image, ImageDraw

    result = {}
    plots = []
    raw = {}
    for name, view in views.items():
        active = [k for k, r in regions.items() if name in r]
        if not active:
            continue
        x, y, r, b = view["crop"]
        img = Image.fromarray(rgb[y:b, x:r].astype("uint8"))
        draw = ImageDraw.Draw(img)
        for part in active:
            paths, data = traces(rgb, view, regions[part][name])
            key = part + "/" + name
            raw[key] = [p.round(3).tolist() for p in paths]
            result[key] = data
            for xy in paths:
                draw.line(
                    [tuple(i) for i in xy - [x, y]],
                    fill={"crown": "#32f5e3", "fall": "#ffd151", "part": "#aeff51"}[
                        part
                    ],
                    width=2,
                )
        if name == "back" and nape_edge is not None:
            pixels = (
                nape_edge * [-view["scale"], view["scale"]] + view["origin"] - [x, y]
            )
            draw.line([tuple(p) for p in pixels], fill="#feaad2", width=3)
        img.thumbnail((480, 480))
        plots.append(img)
    canvas = Image.new(
        "RGB", (sum(im.width for im in plots), max(im.height for im in plots)), "white"
    )
    x = 0
    for im in plots:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.save(folder / "lines.png")
    return raw, result


def snap_guide(stations, points):
    """Snap both banks together to connected, near-vertical strokes.

    Broad shape changes come from the sheet. Penalise curvature of the
    measurement residual, so a gap in the ink never generates a new corner.
    """
    table = np.array(stations, float)
    y = table[:, 0]
    width = table[:, 3] - table[:, 1]
    if np.any(width <= 0) or np.min(np.diff(y)) <= 0:
        raise ValueError("Unordered bank stations")
    x, py, _dx, dy, w = points.T
    radius = np.median(width) * 0.135
    candidates = (py >= y.min()) & (py <= y.max()) & (abs(dy) > 0.42)
    design = np.array([np.interp(py, y, b) for b in np.eye(len(y))]).T
    d2 = np.diff(np.eye(len(y)), axis=0, n=2)
    moves = []
    for k in (1, 3):
        delta = x - design @ table[:, k]
        weight = w * dy**2 * np.exp(-0.5 * (delta / radius) ** 2) * candidates
        normal = design.T * weight
        move = np.linalg.solve(
            normal @ design + 2 * np.eye(len(y)) + 5 * d2.T @ d2, normal @ delta
        )
        moves.append(move)
    # Use a common translation and positive width scale at each station.
    left, right = moves
    scale = np.exp((right - left) / width)
    mid = (table[:, 1] + table[:, 3] + left + right) * 0.5
    table[:, 1] = mid - 0.5 * width * scale
    table[:, 3] = mid + 0.5 * width * scale
    return table


def intervals(mask, coords, center):
    # Ignore thin flyaways when determining the main volume.
    jumps = np.diff(np.r_[0, mask.astype(int), 0])
    spans = np.c_[np.where(jumps == 1)[0], np.where(jumps == -1)[0] - 1]
    if not len(spans):
        return None
    ends = coords[spans]
    widths = abs(ends[:, 1] - ends[:, 0])
    i = np.argmax(widths - 0.35 * abs(ends.mean(1) - center))
    return sorted(ends[i])


def banks(rgb, v, polygon, knot, base):
    """Measure the dominant hair run below the bow in this camera."""
    poly = crop_points(v, polygon)
    x, y, r, b = v["crop"]
    a = np.array(rgb[y:b, x:r], np.uint8)
    area = np.zeros(a.shape[:2], np.uint8)
    cv2.fillPoly(area, [np.int32(np.asarray(polygon) - [x, y])], 1)
    # Separate chroma from brightness. Allow both shine and shadows.
    ref = np.float64(base)
    ratio = ref / ref.sum()
    f = a.astype(float)
    color = f / (f.sum(2, keepdims=True) + 1.0e-6)
    hair = (np.linalg.norm(color - ratio, axis=2) < 0.097) & (
        f.mean(2) < 1.39 * ref.mean()
    )
    extent = max(3, int(np.ceil(0.052 * np.ptp(poly[:, 0]) * v["scale"])))
    m = cv2.morphologyEx(
        np.uint8(hair & area.astype(bool)),
        cv2.MORPH_CLOSE,
        np.ones((3, extent), np.uint8),
    )
    u = (np.arange(r - x) + x - v["origin"][0]) / v["scale"]
    result = []
    for j in np.flatnonzero(m.any(axis=1)):
        h = (j + y - v["origin"][1]) / v["scale"]
        bounds = intervals(m[j], u, knot[0])
        if h > knot[1] and bounds is not None:
            result.append([h, *bounds])
    if len(result) < 8:
        raise ValueError("No fall below the knot")
    row = np.array(result)
    width = np.diff(row[:, 1:], axis=1).ravel()
    ok = width > 0.25 * np.quantile(width, 0.87)
    if ok.sum() < 6:
        raise ValueError("Missing tied hair contour")
    return row[ok]


def sweep_table(rgb, book, plan, strokes, base):
    """Infer centre, projected radii and twist from the three hair silhouettes."""
    views = book["views"]
    camera = PairedViews.registered(views["front"], views["side"])
    if abs(views["back"]["yaw"]) != 180:
        raise ValueError("Back camera required for gathering at the nape")
    picks = {k: crop_points(views[k], v) for k, v in plan["knot"].items()}
    knot = np.array(
        [
            (picks["front"][0] - picks["back"][0]) / 2,
            np.median([p[1] for p in picks.values()]),
            -camera.sign * picks["side"][0],
        ]
    )
    if knot[0] <= 0:
        raise ValueError("Register the knot on the positive head-X side")
    rows = {}
    for k, poly in plan["regions"]["fall"].items():
        rows[k] = banks(rgb, views[k], poly, picks[k], base)
    length = np.median([r[-1, 0] - knot[1] for r in rows.values()])
    u = np.linspace(0, 1, 13)
    y = knot[1] + length * u
    measures = {}
    for name, a in rows.items():
        h, l, r = a.T
        mass = np.exp(-0.5 * ((h[:, None] - y) / (0.075 * length)) ** 2)
        mass *= np.maximum(0, r - l)[:, None]
        mass /= mass.sum(0)
        sign = {"front": 1, "back": -1, "side": -camera.sign}[name]
        measures[name] = np.c_[sign * (l + r) * 0.5, (r - l) * 0.5].T @ mass
    x, rx = (measures["front"] + measures["back"]) * 0.5
    z, rz = measures["side"]
    # Tie radius and fall radius are inferred at the same physical levels.
    from tools.portrait.family import ease

    blend = ease(0, 0.49, u)
    # Fall with a rounded shoulder. The cuff conceals the first rows of
    # the actual hair. Extrapolate through this region from the free width.
    # End the narrow throat at the first broad section visible in the
    # drawings. Its width must not be scaled down a second time.
    shoulder = []
    for scan in rows.values():
        widths = scan[:, 2] - scan[:, 1]
        full = np.flatnonzero(widths >= 0.9 * np.quantile(widths, 0.95))
        shoulder.append((scan[full[0], 0] - knot[1]) / length)
    throat = max(2 / (len(u) - 1), np.median(shoulder))
    gather = 0.15 + 0.85 * np.sin(0.5 * np.pi * np.minimum(1, u / throat))
    x = knot[0] + blend * (x - knot[0])
    z = knot[2] + blend * (z - knot[2])
    rx *= gather
    rz *= gather
    # A common C2 centreline and smoothly varying radii. Interpolating
    # raw silhouette noise here produces the same kink on every fibre.
    from tools.portrait.rail_section import fair_samples

    x, z, rx, rz = fair_samples(np.c_[x, z, rx, rz], 0.135).T
    # In a frontal projection of a circular sweep, transverse velocity
    # near the centre equals radius times angular velocity. Fit signed
    # slopes on three views, with the centreline motion subtracted.
    samples = []
    for name in rows:
        a, h, dx, dy, w = strokes["fall/" + name].T
        sign = {"front": 1, "back": -1, "side": -camera.sign}[name]
        qx, qr = (z, rz) if name == "side" else (x, rx)
        c = PchipInterpolator(u, qx)
        rad = PchipInterpolator(u, qr)
        t = (h - knot[1]) / length
        take = (t > 0.15) & (t < 0.93) & (abs(dy) > 0.38)
        t = t[take]
        rel = (a[take] * sign - c(t)) / rad(t)
        slope = length * sign * dx[take] / dy[take] - c(t, 1) - rel * rad(t, 1)
        velocity = slope / np.maximum(rad(t), 1)
        if name == "side":
            velocity *= -1
        samples.extend(
            zip(
                t,
                velocity,
                w[take] * dy[take] ** 2 * np.maximum(0, 1 - rel**2),
                strict=True,
            )
        )
    t, velocity, w = np.asarray(samples).T
    # A quadratic angular velocity prevents small creases from producing waves.
    w *= t**2 * (1 - t) ** 0.5
    A = np.c_[np.ones_like(t), t, t * t]
    C = np.c_[np.ones_like(u), u, u * u]
    beta = np.zeros(3)
    for _ in range(5):
        wt = w / np.hypot(1, (A @ beta - velocity) / 0.82)
        beta = np.linalg.solve(
            A.T @ (A * wt[:, None]) + np.diag([0.16, 0.7, 1.2]), (A.T * wt) @ velocity
        )
    omega = C @ beta
    phase = plan["phase"] + np.degrees(
        np.cumsum(np.r_[0, 0.5 * (omega[1:] + omega[:-1]) * np.diff(u)])
    )
    phase -= phase[len(phase) // 2] - plan["phase"]
    bend = -16 * ease(0.3, 1, u)
    return np.c_[y, x, z, rx, rz, phase, bend], rows


def nape(rgb, back, window, base):
    """Visible underside of the main back bank between the two tied falls."""
    if abs(back["yaw"]) != 180:
        raise ValueError("Register the nape from behind")
    (l, t), (r, b) = window
    crop_points(back, window)
    box = rgb[t : b + 1, l : r + 1, :3].astype(float)
    dye = np.asarray(base, float)
    chroma = box / (1 + box.sum(2, keepdims=True))
    mask = (np.linalg.norm(chroma - dye / dye.sum(), axis=2) < 0.085) & (
        box.mean(2) < 1.13 * dye.mean()
    )
    width = max(1, round(back["scale"] * 2))
    m = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((width + 1, width), np.uint8)
    )
    p = []
    for x, col in enumerate(m.T):
        jumps = np.diff(np.r_[0, col.astype(int), 0])
        lo, hi = np.where(jumps == 1)[0], np.where(jumps == -1)[0]
        if len(hi):
            i = np.argmax(hi - lo)
            if hi[i] - lo[i] > 0.22 * len(col) and hi[i] < len(col):
                p.append([l + x, t + hi[i] - 1])
    if len(p) < 0.5 * (r - l):
        raise ValueError("Insufficient visible hair above the neck")
    return crop_points(back, p) * [-1, 1]
