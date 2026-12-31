"""Compare an independent plane drawing with the exported 3D eye rim."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw


def boundaries(stations):
    a = np.asarray(stations, float)
    x = np.linspace(a[0, 0], a[-1, 0], 420)
    from .eye_design import paired

    y = (
        np.stack(paired(a, x), axis=1)
        if a.shape[1] == 3
        else PchipInterpolator(a[:, 0], a[:, 1:])(x)
    )
    return [np.c_[x, row] for row in y.T]


def drawing(im, eyes, texture, folder):
    # One common projection and crop, no local translations on either side.
    ref = im.crop((170, 267, 470, 387)).resize((1200, 480), Image.Resampling.LANCZOS)
    paper = Image.new("RGB", ref.size, "#ffe5dd")
    for name, sign in [("left", -1), ("right", 1)]:
        e = eyes[name]

        def screen(c):
            return list(map(tuple, 4 * (c * [sign, 1] + [150, -187])))

        def perimeter(key):
            if key in ("ink", "lowerInk"):
                from .eye_design import lash_curves

                h = e[key]
                x = np.linspace(h[0][0], h[-1][0], 300)
                a, b = [np.c_[x, row] for row in lash_curves(h, x, key == "lowerInk")]
            else:
                a, b = boundaries(e[key])
            return screen(np.vstack([a, b[::-1]]))

        mask = Image.new("L", ref.size)
        ImageDraw.Draw(mask).polygon(perimeter("lid"), 255)
        white = Image.new("RGB", ref.size, "#fffafb")
        cx, cy, rx, ry = e["iris"]
        xy = (round((150 + sign * cx - rx) * 4), round((cy - 187 - ry) * 4))
        size = (round(rx * 8), round(ry * 8))
        pupil = Image.fromarray(texture).resize(size, Image.Resampling.LANCZOS)
        disc = Image.new("L", size)
        ImageDraw.Draw(disc).ellipse((0, 0, size[0] - 1, size[1] - 1), 255)
        white.paste(pupil, xy, disc)
        paper.paste(white, mask=mask)
        d = ImageDraw.Draw(paper)
        if "lowerInk" not in e:
            d.line(
                screen(boundaries(e["lid"])[1]), fill=tuple(eyes["browColor"]), width=3
            )
        if "lowerInk" in e:
            d.polygon(perimeter("lowerInk"), tuple(eyes["browColor"]))
        from .eye_design import lash_curves

        if "corner" in e:
            h = np.array(e["lowerInk"])[-1, :2]
            x = np.array(e["corner"])
            bottom = lash_curves(e["ink"], x)[1]
            d.polygon(screen(np.vstack([np.c_[x, bottom], h])), tuple(eyes["liner"]))
        if "crease" in e:
            d.line(
                screen(np.asarray(e["crease"])),
                fill=tuple(eyes["creaseColor"]),
                width=max(1, round(4 * eyes["creaseWidth"])),
            )
        d.polygon(perimeter("ink"), tuple(eyes["liner"]))
        for bank, root, tx, ty, width in e.get("fibres", []):
            upper = bank == "upper"
            key = "ink" if upper else "lowerInk"
            x = np.array([root - width / 2, root + width / 2])
            y, z = lash_curves(e[key], x, not upper)
            pts = np.vstack([np.c_[x, y * 0.72 + z * 0.28], [tx, ty]])
            d.polygon(screen(pts), tuple(eyes["liner"] if upper else eyes["browColor"]))
        d.line(
            screen(boundaries(e["brow"])[0]),
            fill=tuple(eyes["browColor"]),
            width=round(18 * eyes.get("browScale", 1)),
        )
    out = Image.new("RGB", (1200, 960))
    out.paste(ref)
    out.paste(paper, (0, 480))
    out.save(folder / "eye-drawing.png")


def resample(p):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, s[-1], 500), s, v) for v in p.T])


def measure(parts, eyes):
    from .eye_rig import banks

    scale = eyes["scale"]
    result = {}
    for sign, k, name in [(-1, "R", "left"), (1, "L", "right")]:
        error = []
        e = eyes[name]
        for real, goal in zip(banks(parts["Skin"], sign), boundaries(e["lid"])):
            a, b = resample(real[:, :2]), resample(goal)
            error.extend([cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]])
        err = np.concatenate(error) * scale
        iris = parts["Iris" + k].p[:, :2] * [sign, 1]
        actual = np.r_[iris[0], np.ptp(iris, axis=0) / 2]
        diff = (actual - e["iris"]) * scale
        result[name] = dict(
            rimMeanPx=float(err.mean()),
            rimP95Px=float(np.percentile(err, 95)),
            rimMaxPx=float(err.max()),
            irisCenterPx=float(np.linalg.norm(diff[:2])),
            irisRadiiDeltaPx=diff[2:].tolist(),
        )
    return result


def compare_eyes(image, book, folder):
    """Render camera and source share one orthographic frame through all poses."""
    x, y = book["origin"]
    s = book["scale"]
    ref = image.transform(
        (900, 270),
        Image.Transform.AFFINE,
        (s / 3, 0, x - s * 150, 0, s / 3, y + s * 222),
        resample=Image.Resampling.BICUBIC,
    )
    board = Image.new("RGB", (900, 5 * 270), "#f5f1e9")
    board.paste(ref)
    for i, name in enumerate(["Front", "Half", "Closed", "Up"], 1):
        im = Image.open(folder / ("model-eye" + name + ".png"))
        board.paste(im.crop((0, 315, 900, 585)), (0, 270 * i))
    board.save(folder / "eyes-compare.png")
