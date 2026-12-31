"""Establish layer order on the scalp before constructing any strand mesh."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import nnls

from tools.portrait.family import ease


def support_curve(parameter, lower, scale=0.09):
    """Convex minimum bending lift subject to the full thickness of each course."""
    n = 81
    x = np.linspace(0, 1, n)
    targets = np.zeros(n)
    coordinate = parameter.clip(0, 1) * (n - 1)
    for k in [np.ceil(coordinate), np.floor(coordinate)]:
        np.maximum.at(targets, k.astype(int), lower)
    I = np.eye(n)
    A = np.vstack([I, np.diff(I, axis=0, n=2) * (scale * (n - 1)) ** 2])
    delta = targets + nnls(A, -A @ targets)[0]
    return CubicSpline(x, delta, bc_type="natural")


def drape_frame(sheets, surface, direction, gap, envelope):
    """Fit the turned margins of each bank before transporting its loose tip."""
    from tools.portrait.comb_sheet import Sheet

    axis = np.array(direction, float)
    axis /= np.linalg.norm(axis)
    a = np.linspace(0, np.pi * 2, 20, endpoint=False)
    result = []
    for s in sheets:
        p = s(s.t, a)
        outer = surface.depth(p.reshape(-1, 3), axis).reshape(p.shape[:2])
        room = outer - p @ axis
        # Let the edges dive into the part, while the broad face rolls
        # onto the outside. At a free end the central pick stays independent.
        need = np.quantile(np.maximum(room, -1e4), 0.8, axis=1) + gap
        need = np.maximum(need, 0.0)
        move = support_curve(s.t, need, 0.06)(s.t)
        delta = axis * (move * ease(0, 0.14, s.t))[:, None]
        mid = s.rails.mean(1)
        strip = Sheet(
            mid + delta,
            s.rails[:, 1] - s.rails[:, 0],
            s.points[:, 8] - mid,
            s.tip + delta[-1],
            np.ptp(s.labels, axis=1) * 0.5,
            s.labels[:, [0, -1]].mean(1),
            s.release,
            envelope,
        )
        strip.interval = s.interval
        result.append(strip)
    return result


def meridian(y, angles, bed, scale):
    points = []
    for h, angle in zip(y, angles, strict=True):
        ray = np.array([np.sin(angle), 0, np.cos(angle)])
        origin = np.array([[0.0, h, 0.0]])
        depth = bed.depth(origin, ray)[0]
        if not np.isfinite(depth):
            raise ValueError("Side guide outside the measured cap")
        points.append(origin[0] + ray * (depth + 10 / scale))
    return np.array(points)


def on_crown(sheet, bed, envelope, clearance):
    """Pull the free arc onto polar sections of its own receiving surface.

    A pair of independent side/front extrema often describes a point outside
    the head diagonal. Carry azimuth, then solve the radius along that ray.
    """
    points = sheet.points[:, 8]
    angle = np.arctan2(points[:, 0], points[:, 2])
    phi = np.linspace(0, np.pi, 81)
    nearest = np.rint(angle * 80 / np.pi).astype(int).clip(0, 80)
    normal = np.c_[np.sin(angle), np.zeros(len(points)), np.cos(angle)]
    radius = np.zeros(len(points))
    for j in np.unique(nearest):
        select = nearest == j
        v = np.array([np.sin(phi[j]), 0.0, np.cos(phi[j])])
        radius[select] = bed.depth(
            np.c_[np.zeros(select.sum()), points[select, 1], np.zeros(select.sum())], v
        )
    ok = np.isfinite(radius)
    if not ok.any():
        raise ValueError("No surface below side curl")
    radius = np.interp(sheet.t, sheet.t[ok], radius[ok])
    from scipy.ndimage import gaussian_filter1d

    reach = sheet.t[sheet.release]
    h = (sheet.t - reach) / (1 - reach)
    desired = radius + clearance * (0.44 + np.sin(np.pi * h))
    cost = gaussian_filter1d(desired - (normal * points).sum(1), 4)
    from tools.portrait.rail_section import fair_samples

    delta = normal * (cost * ease(-0.18, 0.32, h))[:, None]
    # Meet the departing surface without inheriting the local curvature
    # of every crest under the free part of the stroke.
    time = np.linspace(0.0, 1.0, 129)
    natural = CubicSpline(sheet.t, points + delta)(time)
    smooth = CubicSpline(time, fair_samples(natural, 0.082))(sheet.t)
    delta += (smooth - points - delta) * ease(-0.33, 0.22, h)[:, None]
    from tools.portrait.comb_sheet import Sheet

    p = sheet.rails.mean(1)
    wide = sheet.rails[:, 1] - sheet.rails[:, 0]
    bow = points - p
    s = Sheet(
        p + delta,
        wide,
        bow,
        sheet.tip + delta[-1],
        np.ptp(sheet.labels, axis=1) / 2,
        sheet.labels[:, [0, -1]].mean(1),
        sheet.release,
        envelope,
    )
    s.interval = sheet.interval
    return s


def fair_course(section, envelope, *, transport=False):
    """Distribute a change of tangent over physical length, not index steps."""
    from tools.portrait.comb_sheet import Sheet
    from tools.portrait.rail_section import fair_samples

    path = section.rails.mean(1)
    end = np.linalg.norm(section.tip - path[-1])
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.r_[distance, distance[-1] + end]
    t /= t[-1]
    grid = np.linspace(0.0, 1.0, 129)
    data = CubicSpline(t, np.vstack([path, section.tip]), bc_type="natural")(grid)
    center = CubicSpline(grid, fair_samples(data, 1 / 20), bc_type="natural")(t[:-1])
    span = section.rails[:, 1] - section.rails[:, 0]
    bow = section.points[:, 8] - path
    if transport:
        from tools.portrait.hair_stream import parallel
        from tools.portrait.rail_section import norm, unit

        # Transport a new transverse frame on the faired path, seeded by
        # the roll of the last attached row, preserving its material width.
        root = section.release
        u = (t[:-1] - t[root]) / (1 - t[root])
        tangent = unit(np.gradient(center, distance, axis=0))
        direction, normal = parallel(center, np.cross(span[root], tangent[root]), root)
        w = norm(span)
        blend = ease(0.0, 0.68, u)[:, None]
        span = w * unit(unit(span) * (1 - blend) + direction * blend)
        bow = bow * (1 - blend) + normal * blend * (normal * bow).sum(1, keepdims=True)
    out = Sheet(
        center,
        span,
        bow,
        section.tip,
        np.ptp(section.labels, axis=1) / 2,
        section.labels[:, [0, -1]].mean(1),
        section.release,
        envelope,
    )
    out.interval = getattr(section, "interval", (0, 1))
    return out


def separate(front, behind, gap, envelope):
    """The broad face-framing strip rolls over the temple bank as one course."""
    from core.groom.fibre_contact import Support
    from core.mesh import grid

    from tools.portrait.comb_sheet import Sheet

    if not behind:
        return front
    ring = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    shells = [grid(s(s.t, ring), wrap=True) for s in behind]
    surface = Support([(m.p, m.f) for m in shells])
    axis = np.array([0.8, 0, 0.6])
    pts = front(front.t, ring)
    depth = surface.depth(pts.reshape(-1, 3), axis).reshape(pts.shape[:2])
    needs = (depth - pts @ axis + gap).max(1)
    weight = ease(0, 0.26, front.t)
    shift = support_curve(front.t, np.maximum(0, needs) * weight, 0.072)(front.t)
    move = axis * (shift * weight)[:, None]
    mid = front.rails.mean(1)
    out = Sheet(
        mid + move,
        front.rails[:, 1] - front.rails[:, 0],
        front.points[:, 8] - mid,
        front.tip + move[-1],
        np.ptp(front.labels, axis=1) * 0.5,
        front.labels[:, [0, -1]].mean(1),
        front.release,
        envelope,
    )
    out.interval = front.interval
    return out


def rise(sheets, cap, envelope):
    """Roll the fringe as one course over the crown up to the hairline."""
    from tools.foundation.fringe import ROOT_AXIS
    from tools.portrait.open_comb import rebuild

    normal = ROOT_AXIS
    tangent = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    root = max((s.rails[0] @ tangent).max() for s in sheets)
    points = np.vstack([s.points[:, 8] for s in sheets])
    length = np.max(points @ tangent) - root
    # At each arc position keep half of the fan bedded in the scalp.
    # Forcing the deepest inner rail above the cap leaves a window in
    # profile between the entire fringe and the hairline.
    at = np.linspace(0, 0.55, 65)
    samples = []
    for s in sheets:
        p = s.points[:, 8]
        u = (p @ tangent - root) / length
        d = cap.depth(p, normal) - p @ normal
        ok = (u >= -0.08) & (u < 0.62) & (abs(d) < 0.19 * length)
        if ok.sum() > 2:
            order = np.argsort(u[ok])
            samples.append(np.interp(at, u[ok][order], d[ok][order], right=0.0))
    if not samples:
        raise ValueError("No crown under registered fringe")
    buried = np.median(samples, axis=0)
    depth = support_curve(at, np.maximum(0, buried), 0.095)
    until = at[buried > 0].max(initial=0.18)

    def carry(p):
        f = (p @ tangent - root) / length
        weight = ease(0, 0.24, f) * (1 - ease(until * 0.56, until, f))
        return p + (depth(f.clip(0, 1)) * weight)[..., None] * normal

    return list(rebuild(sheets, carry, envelope))
