"""Register a measured bare skull, preserving the intermediate section shapes."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..mesh import smooth


def temple_trace(view):
    """A visible skin/ear line in the front view measures *skin* half width.

    Only use an explicitly marked junction. On a dressed actor, the inner
    boundary of the visible ear may be a strand, not a cheek.
    """
    guide = view.get("ear", {})
    if guide.get("inner") != "skin":
        return []
    rows = np.asarray(guide["rows"], float)
    if rows.ndim != 2 or rows.shape[1] != 3 or len(rows) < 2 or np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError("A skin junction needs ordered rows of y, left edge, right edge")
    x, y = view["origin"]
    if np.any((rows[:, 1] - x) * (rows[:, 2] - x) <= 0) or np.any(np.diff(rows[:, 1:]) <= 0):
        raise ValueError("Ear edges must be on the same side and in left-to-right order")
    inner = np.min(abs(rows[:, 1:] - x), 1)
    return (np.c_[rows[:, 0] - y, inner] / view["scale"]).round(3).tolist()


def scan(rgb, book, eye, jaw, aperture):
    """Take only the visible portion of the bare skull from each drawing.

    The ears can take over the frontal silhouette. Do not use the width
    through the ears as a cranial diameter. The side view observes the
    posterior contour independently down to the start of the neck.
    """
    traces = {}
    for name in ("front", "side"):
        view = book["views"][name]
        x0, y0, x1, y1 = view["crop"]
        scale = view["scale"]
        u, v = view["origin"]
        end = min(y1, round(v + scale * jaw))
        delta = np.linalg.norm(rgb[y0:end, x0:x1] - book["background"], axis=-1)
        fg = delta > 30
        inside = fg[:, :-2] & fg[:, 1:-1] & fg[:, 2:]
        rows = np.flatnonzero(inside.any(1))
        if not len(rows) or rows[0] == 0 or not np.all(np.diff(rows) == 1):
            raise ValueError(f"Incomplete scalp ({name})")
        a = inside[rows].argmax(1) + x0
        b = x1 - inside[rows, ::-1].argmax(1)
        if np.any((a <= x0) | (b >= x1)):
            raise ValueError(f"Clipped scalp ({name})")
        ordinate = (rows + y0 + 0.5 - v) / scale
        top = (rows[0] + y0 - v) / scale
        if name == "front":
            width = gaussian_filter1d((b - a) / (2 * scale), 1.5 * scale)
            use = ordinate < eye - 0.65 * aperture
            line = np.c_[ordinate, width][use]
        else:
            bounds = gaussian_filter1d((u - np.stack([a, b], 1)) / scale, 1.5 * scale, axis=0)
            line = np.c_[ordinate, bounds]
        if len(line) < 10:
            raise ValueError(f"No cranial span above the eyes ({name})")
        traces[name] = {"top": float(top), "rows": line.round(3).tolist()}
        if name == "front" and (seam := temple_trace(view)):
            traces[name]["junction"] = seam
    return traces


def resize(H, radians, width, front, rear):
    """Affine transport of the support function of each transverse section.

    For p' = A(p-c) + d the new support at n comes from A^T n, which is
    generally a different direction. Retain the shape between the drawings.
    """
    cosine = np.cos(radians)
    old = (H[:, 0] - H[:, -1]) * 0.5
    span = H[:, 0] + H[:, -1]
    half = H[:, np.argmin(abs(radians - np.pi / 2))]
    if np.any((front <= rear) | (width <= 0) | (half <= 0) | (span <= 0)):
        raise ValueError("Reversed cranial envelope")
    x = (width / half)[:, None] * np.sin(radians)
    z = ((front - rear) / span)[:, None] * cosine
    shape = H - old[:, None] * cosine
    # A symmetric head has a horizontal derivative at both midlines.
    query = np.arctan2(x, z)
    values = np.array(
        [CubicSpline(radians, h, bc_type="clamped")(q) for h, q in zip(shape, query, strict=True)]
    )
    return np.hypot(x, z) * values + 0.5 * (front + rear)[:, None] * cosine


def adapt(frame, obs, template):
    """A single registered prior is used by the fit and the orbital arch."""
    traces = obs.get("vault")
    if not traces:
        return template
    levels = np.asarray(template["heights"], float)
    radians = np.deg2rad(template["angles"])
    h = np.array(template["support"], float)
    eye = frame.eye[1]
    unit = frame.crown / 100
    y = levels * unit
    y = np.where(y < 0, y * frame.vault_ratio, y)
    world = y + eye
    front, side = traces["front"], traces["side"]

    def sample(page):
        # Match the pole and the eye line before comparing the slices.
        return world + np.minimum(0, y) * (page["top"] - frame.top) / (frame.top - eye)

    sy, face, back = np.array(side["rows"]).T
    fy, width = np.array(front["rows"]).T
    # Bridge the obscured ear interval to the start of the visible jaw.
    jaw = np.asarray(obs["jaw"])
    outer = abs(jaw[:, 0])
    far = outer.max()
    last = np.median(jaw[outer >= far - 1, 1])
    if last <= fy[-1]:
        raise ValueError("Check jaw and crown levels")
    # A seam at the base of the ear observes the missing width. Keep
    # that information separate from the posterior depth, which loses
    # reliability at the nape. Avoid a jump back to adult proportions.
    seam = front.get("junction")
    if seam:
        cy, cw = np.asarray(seam).T
        between = (cy > fy[-1]) & (cy < last)
        if not between.any():
            raise ValueError("Ear junction misses the interval between scalp and jaw")
        fy, width = np.r_[fy, cy[between]], np.r_[width, cw[between]]
    ours = PchipInterpolator(np.r_[fy, last], np.r_[width, far])
    half = ours(np.clip(sample(front), fy[0], last))
    low = np.interp(sample(side), sy, back)
    high = np.interp(sample(side), sy, face)
    # The neck and lower face have their own controls. Blend back before
    # the support direction can switch from the skull to the throat.
    t = smooth(last, eye, world)
    active = t > 0
    current = h[active] * unit + frame.nose * np.cos(radians)
    fitted = resize(current, radians, half[active], high[active], low[active])
    h[active] += t[active, None] * (fitted - current) / unit
    if seam:
        # Match the frontal span below the eyes even where the profile
        # is a mix of cheek and neck. Fade behind the visible jaw.
        live = (world >= eye) & (world < frame.jaw)
        shape = h[live] * unit + frame.nose * np.cos(radians)
        old = shape[:, np.argmin(abs(radians - np.pi / 2))]
        weight = smooth(frame.jaw, last, world[live])
        scale = far / np.interp(last, world[live], old)
        target = np.where(world[live] <= last, half[live], old * (1 + (scale - 1) * weight))
        h[live] += (resize(shape, radians, target, shape[:, 0], -shape[:, -1]) - shape) / unit
    return {**template, "heights": (y / unit).tolist(), "support": h.tolist()}
