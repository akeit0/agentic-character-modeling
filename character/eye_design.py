"""Image-plane contour observations, iris pigments and orbit-independent checks."""

from copy import deepcopy
import numpy as np
from scipy.interpolate import PchipInterpolator
from PIL import ImageDraw, Image
from .design import plate


def normalize(eyes, book):
    """Allow image pixel observations as well as drawing coordinates."""
    if not eyes or eyes.get("space", "drawing") == "drawing":
        return eyes
    if eyes["space"] != "source":
        raise ValueError("Expected drawing or source space")
    x0, y0 = book["origin"]
    scale = book["scale"]
    out = deepcopy(eyes)
    del out["space"]
    if "creaseWidth" in out:
        out["creaseWidth"] /= scale
    for name, sign in (("left", -1), ("right", 1)):
        e = out[name]
        for key in ("lid", "ink", "brow", "lowerInk", "innerInk", "crease"):
            if key not in e:
                continue
            for r in e[key]:
                r[:] = [(r[0] - x0) * sign / scale, *[(y - y0) / scale for y in r[1:]]]

        def lateral(h):
            return sign * (h - x0) / scale

        if "corner" in e:
            e["corner"] = [lateral(h) for h in e["corner"]]
        if "fibres" in e:
            e["fibres"] = [
                [
                    bank,
                    lateral(root),
                    lateral(tip),
                    (height - y0) / scale,
                    width / scale,
                ]
                for bank, root, tip, height, width in e["fibres"]
            ]
        cx, cy, rx, ry = e["iris"]
        e["iris"] = [
            (cx - x0) * sign / scale,
            (cy - y0) / scale,
            rx / scale,
            ry / scale,
        ]
    return out


def paired(data, x):
    # Independent splines for the two edges can cross close to the tip.
    u, t, b = np.asarray(data, float).T
    mid = PchipInterpolator(u, (t + b) / 2)(x)
    h = PchipInterpolator(u, (b - t) / 2)(x)
    return mid - h, mid + h


def lash_curves(stations, x, lower=False):
    # A single stroke has a small number of control points. High-frequency
    # observations do not add knots. Fit a centre and a nonnegative breadth.
    from scipy.special import comb
    from scipy.optimize import nnls

    a, u, v = np.asarray(stations, float).T
    if lower:
        # The lower bank is a thin line with a tapered return at the canthus.
        # A high-order polynomial here would overshoot the white of the eye.
        return paired(stations, x)
    n = 4

    def basis(q):
        t = ((q - a[0]) / (a[-1] - a[0]))[..., None]
        i = np.arange(n + 1)
        return comb(n, i) * t**i * (1 - t) ** (n - i)

    B = basis(a)
    end = np.array([u[0], u[-1]])
    rhs = (u + v) * 0.5 - B[:, [0, -1]] @ end
    inside = B[:, 1:-1]
    middle = np.linalg.lstsq(inside, rhs, rcond=None)[0]
    widths = nnls(inside, (v - u) * 0.5)[0]
    A = basis(x)
    center = A @ np.r_[end[0], middle, end[1]]
    half = A[:, 1:-1] @ widths
    return center - half, center + half


def problems(eyes):
    if not eyes:
        return []
    errors = []
    if "closure" in eyes:
        guide = eyes["closure"]
        if (
            not isinstance(guide, dict)
            or set(guide) != {"blink", "laughUpper"}
            or any(
                not isinstance(pose, dict)
                or any(
                    not isinstance(pose.get(key), (float, int))
                    or not np.isfinite(pose[key])
                    for key in ("rise", "breadth")
                )
                or pose["breadth"] <= 0
                for pose in guide.values()
            )
        ):
            errors.append(
                "eyes.closure: blink and laughUpper need signed rise and positive breadth relative to eye width"
            )
    for name in ("liner", "browColor"):
        a = eyes.get(name)
        if (
            not isinstance(a, list)
            or len(a) != 3
            or not all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in a)
        ):
            errors.append(f"eyes.{name}: expected RGB")
    for side in ("left", "right"):
        try:
            item = eyes[side]
            ring = np.asarray(item["lid"], float)
            if (
                ring.ndim != 2
                or ring.shape[1] != 3
                or len(ring) < 5
                or not np.isfinite(ring).all()
            ):
                raise ValueError("need 5+ [distance,upper,lower] stations")
            x, u, l = ring.T
            if x[0] <= 0 or np.any(np.diff(x) <= 0):
                raise ValueError("unordered corners")
            if not np.allclose(u[[0, -1]], l[[0, -1]]) or (u[1:-1] >= l[1:-1]).any():
                raise ValueError("upper and lower must meet only at both corners")
            ix, iy, rx, ry = item["iris"]
            if not (
                x[0] < ix < x[-1]
                and 0 < rx < x[-1] - x[0]
                and ry > 0
                and np.interp(ix, x, u) < iy < np.interp(ix, x, l)
            ):
                raise ValueError("iris axis is outside the aperture")
            if not np.isfinite([ix, iy, rx, ry]).all():
                raise ValueError("invalid iris")
            if "ink" not in item:
                raise ValueError("missing lash silhouette")
            for key in ("ink", "lowerInk", "innerInk"):
                if key not in item:
                    continue
                a = np.asarray(item[key], float)
                if (
                    a.ndim != 2
                    or not np.isfinite(a).all()
                    or a.shape[1] != 3
                    or len(a) < 4
                    or (np.diff(a[:, 0]) <= 0).any()
                    or (a[1:-1, 1] >= a[1:-1, 2]).any()
                    or not np.allclose(a[[0, -1], 1], a[[0, -1], 2])
                ):
                    raise ValueError("invalid lash silhouette")
            if "innerInk" in item:
                branch = np.asarray(item["innerInk"])
                if (
                    not item["ink"][0][0]
                    < branch[0, 0]
                    < branch[-1, 0]
                    < item["ink"][-1][0]
                ):
                    raise ValueError("innerInk must lie within the upper stroke")
            if "lowerInk" in item:
                lo = np.asarray(item["lowerInk"])
                if lo[0, 0] < x[0] or lo[-1, 0] > x[-1]:
                    raise ValueError(
                        "lowerInk leaves lid. End the thin bank before the canthus and measure corner on ink separately"
                    )
                if "corner" in item:
                    i, j = item["corner"]
                    if not (
                        max(lo[-1, 0], item["ink"][0][0]) < i < j < item["ink"][-1][0]
                    ):
                        raise ValueError(
                            "corner needs two ordered anchors on upper ink beyond lowerInk"
                        )
            elif "corner" in item:
                raise ValueError("corner needs lowerInk")
            for bank, root, tx, ty, breadth in item.get("fibres", []):
                host = item[{"upper": "ink", "lower": "lowerInk"}[bank]]
                if (
                    not np.isfinite([root, tx, ty, breadth]).all()
                    or breadth <= 0
                    or not host[0][0] < root < host[-1][0]
                ):
                    raise ValueError(
                        "fibre needs positive breadth and an interior ink root"
                    )
            if "crease" in item:
                fold = np.asarray(item["crease"], float)
                if (
                    fold.ndim != 2
                    or fold.shape[1] != 2
                    or len(fold) < 3
                    or not np.isfinite(fold).all()
                    or np.any(np.diff(fold[:, 0]) <= 0)
                    or not 0 < eyes["creaseWidth"] < np.ptp(fold[:, 0])
                    or not 0 <= eyes.get("creaseFollow", 1) <= 1
                    or np.shape(eyes["creaseColor"]) != (3,)
                    or not all(0 <= c <= 255 for c in eyes["creaseColor"])
                    or not all(0 <= w <= 1 for w in eyes.get("creaseArch", {}).values())
                ):
                    raise ValueError("Invalid crease from inner to outer lid")
            top = np.asarray(item["brow"], float)
            if (
                top.ndim != 2
                or not np.isfinite(top).all()
                or len(top) < 3
                or top.shape[1] != 2
                or np.any(np.diff(top[:, 0]) <= 0)
            ):
                raise ValueError("unordered brow")
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"eyes.{side}: {exc}")
    return errors


def trace(image, book, eyes, folder):
    """Read a small number of colour bands, never copy the source onto a lid."""
    errors = problems(eyes)
    if errors:
        raise ValueError(", ".join(errors))
    im = plate(image, book)
    data = np.array(im, float)
    y, x = np.indices(data.shape[:2])
    x = x - 320 + 0.5
    y = y - 80 + 0.5
    observations = deepcopy(eyes)
    panels = []
    for sign, name in [(-1, "left"), (1, "right")]:
        e = observations[name]
        cx, cy, rx, ry = e["iris"]
        a, u, l = np.array(e["lid"]).T
        v = (y - cy) / ry
        w = (x - sign * cx) / rx
        keep = (
            (w * w + v * v < 0.83)
            & (y > np.interp(sign * x, a, u) + 0.5)
            & (y < np.interp(sign * x, a, l) - 0.5)
        )
        contours = []
        for level in [-0.78, -0.54, -0.23, 0.09, 0.37, 0.62, 0.83]:
            ok = keep & (abs(v - level) < 0.155) & (abs(w) > 0.25)
            if ok.sum() >= 4:
                contours.append(
                    [level, *np.median(data[ok], 0).round().astype(int).tolist()]
                )
        if len(contours) < 2:
            raise ValueError("Insufficient exposed iris in " + name)
        pupil = keep & (w * w + v * v < 0.11)
        spot = keep & (abs(w) < 0.64) & (v < 0.12)
        if not spot.any():
            raise ValueError("Cannot measure catchlight region")
        bright = spot & (data.min(2) > max(130, np.percentile(data[spot].min(1), 92)))
        if not np.any(pupil):
            raise ValueError("Iris too small to measure")
        if not np.any(bright):
            highlight = None
        else:
            import cv2

            count, labels, stats, centers = cv2.connectedComponentsWithStats(
                bright.astype("B")
            )
            i = 1 + stats[1:, 4].argmax()
            target = labels == i
            highlight = [
                float(w[target].mean()),
                float(v[target].mean()),
                float(np.sqrt(target.sum() / np.pi / (rx * ry))),
            ]
        e["pigment"] = dict(
            bands=contours,
            highlight=highlight,
            pupil=np.quantile(data[pupil], 0.2, axis=0).round().astype(int).tolist(),
            samples=int(keep.sum()),
        )
        # A sparse field in iris coordinates. Exclude the eye wall, lids
        # and the primary moving highlight rather than pasting eye pixels.
        a, _, b = np.array(e["ink"]).T
        core = keep & (y > np.interp(sign * x, a, b) + 1.5) & (w * w + v * v < 0.79)
        if highlight:
            ux, uy, h = highlight
            core &= np.hypot(w - ux, v - uy) > h * 1.1
        n = 27
        iy, ix = [
            np.minimum(n - 1, np.floor((arr[core] + 1) * n * 0.5).astype(int))
            for arr in (v, w)
        ]
        count = np.zeros((n, n))
        sums = np.zeros((n, n, 3))
        np.add.at(count, (iy, ix), 1)
        np.add.at(sums, (iy, ix), data[core])
        e["pigment"]["field"] = [
            [int(i), int(j), *(sums[i, j] / count[i, j]).round().astype(int).tolist()]
            for i, j in zip(*np.nonzero(count))
        ]
    # Observe the same iris under the two exposures. Conserve the difference
    # between pigment, catchlight and the shadow of the moving upper lid.
    for i in range(2):
        pic = im.crop((175, 254, 465, 415)).resize(
            (1160, 644), Image.Resampling.LANCZOS
        )
        if i:
            d = ImageDraw.Draw(pic, "RGBA")
            for sign, name in [(-1, "left"), (1, "right")]:

                def pt(x, y):
                    return (580 + sign * x * 4, 4 * (y - 174))

                e = observations[name]
                a, u, l = np.array(e["lid"]).T
                for row in (u, l):
                    d.line([pt(j, h) for j, h in zip(a, row)], fill="#13a9a5", width=3)
                    for j, h in zip(a, row):
                        X, Y = pt(j, h)
                        d.ellipse(
                            (X - 4, Y - 4, X + 4, Y + 4),
                            fill="#eeebbc",
                            outline="#066254",
                        )
                cx, cy, rx, ry = e["iris"]
                X, Y = pt(cx, cy)
                d.ellipse(
                    (X - 4 * rx, Y - 4 * ry, X + 4 * rx, Y + 4 * ry),
                    outline="#bb396f",
                    width=3,
                )
                ax, au, al = np.array(e["ink"]).T
                for row in (au, al):
                    d.line([pt(j, h) for j, h in zip(ax, row)], fill="#8b54c1", width=2)
                if "lowerInk" in e:
                    h = np.array(e["lowerInk"])
                    d.line(
                        [pt(j, (a + b) / 2) for j, a, b in h], fill="#c13064", width=3
                    )
                    for j in e.get("corner", []):
                        d.line(
                            [pt(h[-1, 0], h[-1, 1]), pt(j, np.interp(j, ax, al))],
                            fill="#d86c12",
                            width=2,
                        )
                for bank, root, tx, ty, _ in e.get("fibres", []):
                    h = np.array(e["ink" if bank == "upper" else "lowerInk"])
                    d.line(
                        [pt(root, np.interp(root, h[:, 0], h[:, 1])), pt(tx, ty)],
                        fill="#156134",
                        width=4,
                    )
                d.line([pt(x, y) for x, y in e["brow"]], fill="#2568a3", width=4)
        panels.append(pic)
    board = Image.new("RGB", (1160, 1288))
    for i, p in enumerate(panels):
        board.paste(p, (0, i * 644))
    board.save(folder / "eye-targets.png")
    from .eye_report import drawing

    drawing(im, observations, paint(observations), folder)
    return observations


def paint(eyes):
    # Elliptic iris UV uses the same screen orientation for both eyes.
    y, x = (np.indices((512, 512), float) + 0.5) / 256 - 1
    r = np.hypot(x, y)
    from core.mesh import smooth

    e = [eyes[s]["pigment"] for s in ("left", "right")]

    def colors(entry):
        a = np.array(entry["bands"])
        return np.stack([np.interp(y, a[:, 0], v) for v in a.T[1:]], -1)

    base = np.mean([colors(g) for g in e], axis=0)
    pigment = np.mean([g["pupil"] for g in e], axis=0)
    line = smooth(0.78, 0.995, r)
    # Vary pigment toward the backlit lower edge. The lashes provide their
    # own shadow. Nothing from the surrounding skin is stored in this map.
    base *= (
        1.04
        + 0.01
        * np.sin(42 * np.arctan2(y, x))[..., None]
        * smooth(0.26, 0.75, r)[..., None]
    )
    base *= 1 - (0.54 - 0.34 * smooth(0.1, 0.90, y))[..., None] * line[..., None]
    p, q = eyes.get("pupilRadii", [0.245, 0.36])
    center = 1 - smooth(0.72, 1.18, np.hypot(x / p, (y + 0.025) / q))
    base = base * (1 - center[..., None]) + center[..., None] * pigment * 0.82
    if all(g.get("field") for g in e):
        import cv2

        n = 27
        colors = np.zeros((n, n, 3))
        count = np.zeros((n, n, 1))
        for g in e:
            for i, j, r1, g1, b1 in g["field"]:
                colors[i, j] += [r1, g1, b1]
                count[i, j] += 1

        def grid(data):
            return cv2.resize(
                cv2.GaussianBlur(data, (3, 3), 0.58),
                (512, 512),
                interpolation=cv2.INTER_LINEAR,
            )

        support = grid(count)[..., None]
        observed = grid(colors) / np.maximum(support, 0.01)
        weight = (
            0.68
            * smooth(0.04, 1.5, support)
            * (1 - smooth(0.73, 0.93, r))[..., None]
            * (1 - 0.85 * center[..., None])
        )
        base += (observed - base) * weight
    # Retain tonal variation in the pupil rather than treating it as a flat dot.
    base += (
        center[..., None] * smooth(-0.25, 0.36, y)[..., None] * np.array([39, 26, 37])
    )
    spots = [g["highlight"] for g in e if g["highlight"] is not None]
    if spots:
        u, v, size = np.median(spots, axis=0)
        rr = np.hypot(x - u, y - v)
        weight = (1 - smooth(0.65 * size, 1.28 * size, rr)) * 0.93
        base = base * (1 - weight[..., None]) + weight[..., None] * 255
    return np.uint8(np.clip(base, 0, 255))
