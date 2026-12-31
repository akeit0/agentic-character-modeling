"""Transfer broad facial planes, retaining the target's articulated margins."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

from ..mesh import gaussian, smooth


class SectionOffsets:
    """Offset the width and turn of the section together before meshing."""

    def __init__(self, cfg, section):
        self.source = section
        y, w, z = np.array(cfg["width"]).T
        self.offset = CubicSpline(y, [w, z], axis=1, bc_type="clamped")

    def __call__(self, y):
        t = self.offset.x
        dw, dz = self.offset(np.clip(y, t[0], t[-1]))
        w, z, f, r, e = self.source(y)
        return np.stack([w + dw, z + dz, f, r, e])


def reference_depth(cfg, heights, angles):
    """Map a symmetric, measured depth field into the template's working space."""
    from scipy.interpolate import PchipInterpolator, RectBivariateSpline

    sample = cfg["planes"]
    level, target = np.array(cfg["register"]).T
    if not np.all(np.diff(level) > 0) or not np.all(np.diff(target) > 0):
        raise ValueError("Facial guides must run from crown to chin")
    y = PchipInterpolator(target, level)(np.clip(heights, *target[[0, -1]]))
    lat = sample["latitude"]
    depth = RectBivariateSpline(sample["height"], lat, sample["depth"])
    u = np.clip(np.degrees(angles), lat[0], lat[-1])
    scale, zero = cfg["depth"]
    return zero + scale * depth(y, u)


def grid(cfg):
    step, w = cfg["sample"]
    begin, _, _, stop = cfg["latitude"]
    return np.arange(begin - 10 * step, stop + 8 * step, step, dtype=float), np.linspace(
        0, np.pi / 2, w
    )


def bending(h, w):
    def diff(n, order):
        a = [1.0, -2.0, 1.0] if order == 2 else [-1.0, 1.0]
        return diags(a, np.arange(order + 1), shape=(n - order, n))

    U = kron(eye(h), diff(w, 2))
    V = kron(diff(h, 2), eye(w))
    UV = kron(diff(h, 1), diff(w, 1))
    return U.T @ U + V.T @ V + 2 * UV.T @ UV


def feather(x, limits):
    a, b, c, d = limits
    return smooth(a, b, x) * smooth(d, c, x)


def protection(chart, x, y, a, cfg):
    # Use the same lid evaluator as the final rig. Estimate its swept
    # area on a fixed x-grid, then extend into the skin by one cell.
    probes = np.linspace(chart.inner, chart.outer, 181)
    margins = np.array([chart.lids(probes, 1, k)[:2] for k in chart.lid_keys("L")])
    upper = np.interp(x, probes, margins.min(axis=(0, 1)))
    lower = np.interp(x, probes, margins.max(axis=(0, 1)))
    dist = np.maximum(
        np.maximum(upper - y, y - lower), np.maximum(chart.inner - x, x - chart.outer)
    )
    pin = smooth(4.0, 0.9, dist)
    pin = np.maximum(pin, smooth(0.913, 0.993, a / (np.pi / 2)))
    for region in cfg["protect"]:
        pin = np.maximum(pin, smooth(*region["x"], x) * feather(y, region["y"]))
    return pin


def temple(chart, x, y, angle, draft, target):
    """Continue the globe's tangent to the turn at the temple.

    Work in section angle, where the vertical tangent at the side of
    the head is regular. A Hermite interval joins the lateral canthus
    to the side without reversing the direction of depth.
    """
    girth, side, front, _, power = chart.section(y)
    cx, cy, cz = chart.center
    dx = chart.outer - cx
    sweep = np.arccos(np.clip(chart.outer / girth, 0, 1))
    span = np.sqrt(np.maximum(0, girth**2 - chart.outer**2))
    radial = np.sqrt(np.maximum(0, chart.radius**2 - dx**2))
    height = min(radial * 0.84, chart.outer - chart.inner)
    offset = np.clip(y - cy, -height, height)
    depth = np.sqrt(np.maximum(1e-8, radial**2 - offset**2))
    slope = dx * span / depth
    terminal = (front - side) * np.sqrt(power / 2)
    t = np.minimum(1, (np.pi / 2 - angle) / np.maximum(1e-6, sweep))
    curve = (
        side
        + t**2 * (3 - 2 * t) * (cz + depth - side)
        + sweep * t * (1 - t) * (terminal * (1 - t) - slope * t)
    )
    band = smooth(1.24 * radial, 0.4 * radial, abs(y - cy))
    draft += band * (x >= chart.outer) * (curve - draft)
    target += band * smooth(chart.outer - 2, chart.outer + 3, x) * (draft - target)


class Form:
    """Biharmonic fairing with positional constraints in material space."""

    def __init__(self, chart, cfg):
        step, w = cfg["sample"]
        begin, fade, end, stop = cfg["latitude"]
        start = begin - 10 * step
        heights, a = grid(cfg)
        h = len(heights)
        y = np.broadcast_to(heights[:, None], (h, w))
        x = chart.section(y)[0] * np.sin(a)
        draft = chart.surface(x, y)
        guide = reference_depth(cfg, heights, a)
        weight = feather(y, [begin, fade, end, stop]) * smooth(*cfg["lateral"][::-1], np.sin(a))
        target = draft + (guide - draft) * weight
        temple(chart, x, y, a, draft, target)
        seam = protection(chart, x, y, a, cfg)
        seam = np.maximum(
            seam,
            1 - feather(y, [start + 2 * step, begin, stop - 5 * step, stop + 3 * step]),
        )
        bias = 86 * seam**2
        # Impose bilateral symmetry on the bending energy too. Two
        # independent half plates have a free edge and can meet at an
        # arbitrary slope, even if their central positions coincide.
        even = np.abs(np.arange(1 - w, w))
        B = diags(1 + bias[:, even].ravel()) + (cfg["smooth"] / step) ** 4 * bending(h, len(even))
        rhs = (target + bias * draft)[:, even].ravel()
        solved = spsolve(B.tocsc(), rhs).reshape(h, len(even))[:, w - 1 :]
        delta = solved - draft

        # A turned iris reaches under the brow beyond the open slit.
        # Bound the entire swept cap, including the ring under the shadow.
        # The projection of a spherical shell is independent of the gaze.
        spec = chart.cfg["eye"]
        clearance = spec["inset"] - spec["separation"]
        if clearance <= 0:
            raise ValueError("The iris must be recessed under the lid")
        cx, cy, cz = chart.center
        inside = (chart.radius - 0.44 * clearance) ** 2 - (x - cx) ** 2 - (y - cy) ** 2
        floor = cz + np.sqrt(np.maximum(inside, 0))
        # The orbital support keeps the template footprint. The optical
        # insert is sized separately so the nasal bridge cannot follow it.
        ru, rv = spec["iris"]
        rim = np.asarray(spec["rim"])
        height = np.max(rim[:, 2] - rim[:, 1])
        dx, up, down = np.array(spec["stroke"]) * np.array(
            [chart.outer - chart.inner, height, height]
        )
        sx, sy = spec["pupil"]
        region = smooth(ru + 1.5 * dx + 5, ru + dx + 2, abs(x - sx)) * smooth(
            rv + max(up, down) + 8, rv + max(up, down) + 2, abs(y - sy)
        )
        soft = 0.11 * clearance
        delta += (1 - seam) * region * soft * np.logaddexp(0, (floor - draft - delta) / soft)
        self.row = start
        self.pitch = step
        self.columns = (w - 1) / (np.pi / 2)
        self.extent = [start + 2 * step, begin, stop - 5 * step, stop + 3 * step]
        self.foundation = spline_filter(draft + delta, mode="mirror")
        self.relief = cfg.get("relief")
        if self.relief:
            # The central silhouette constrains a curve only. Store its
            # residual separately so the mouth carries its own relief.
            levels = np.linspace(heights[0], heights[-1], 16 * (h - 1) + 1)
            axis = np.zeros_like(levels)
            profile = chart.surface(axis, levels)
            self.residual = CubicSpline(levels, profile - self.sample(axis, levels))

    def sample(self, radius, y):
        x = np.arcsin(np.clip(radius, 0, 1)) * self.columns
        t = (y - self.row) / self.pitch
        return map_coordinates(
            self.foundation, np.stack([t, x]), order=3, prefilter=False, mode="mirror"
        )

    def apply(self, draft, x, radius, y, lip_ref):
        # Resolve one absolute surface. A second positional pin after
        # the solve can fold the surface just outside the constraint.
        angle = np.arcsin(radius) / (np.pi / 2)
        fade = feather(y, self.extent) * smooth(0.999, 0.933, angle)
        active = fade > 0
        levels = np.broadcast_to(y, draft.shape)[active]
        plane = self.sample(radius[active], levels)
        cfg = self.relief
        if cfg:
            weight = feather(levels, cfg["vertical"]) * smooth(
                *cfg["lateral"][::-1], radius[active]
            )
            if lip_ref is not None:
                v = np.broadcast_to(lip_ref, draft.shape)[active]
                levels = levels + (v - levels) * feather(v, cfg["carry"])
            nose, lip = cfg["span"]
            width = nose + (lip - nose) * smooth(*cfg["transition"], levels)
            plane += weight * self.residual(levels) * gaussian(x[active], width)
        out = draft.copy()
        out[active] += fade[active] * (plane - out[active])
        return out
