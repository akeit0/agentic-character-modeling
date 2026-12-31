"""Material paths through a comb and free-hanging ends, in model coordinates."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from tools.portrait.family import ease
from tools.portrait.rail_section import fair_samples, unit


def along(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if len(points) < 3 or not np.isfinite(points).all() or min(lengths) < 1e-7:
        raise ValueError("Non-regular hair path")
    return np.r_[0, lengths.cumsum()]


def parallel(path, out, anchor=None):
    """Transport a transverse frame from the broad arc or a known branch."""
    tangent = unit(np.gradient(path, axis=0))
    i = len(path) // 2 if anchor is None else anchor
    x = np.empty_like(path, dtype=float)
    x[i] = unit(np.cross(tangent[i], out))
    for sign in (-1, 1):
        for j in range(i + sign, -1 if sign < 0 else len(path), sign):
            old, new = tangent[j - sign], tangent[j]
            if old @ new < -0.99:
                raise ValueError("Hairpin cusp")
            r = x[j - sign]
            x[j] = r - (r @ new) * (old + new) / (1 + old @ new)
    return x, unit(np.cross(x, tangent))


def point_rails(t, rails, slope):
    """Use remaining arc length as a tip width budget. Leave a final
    nondegenerate ring, then connect its two faces to one terminal vertex.
    """
    if not 0 < slope < 1:
        raise ValueError("Expected full-width taper per unit length")
    mid = rails.mean(1)
    arc = along(mid)
    span = rails[:, 1] - rails[:, 0]
    width = np.linalg.norm(span, axis=1)
    if min(width) <= 1e-8:
        raise ValueError("Zero-width station")
    inset = min(0.48, 0.17 * width.max(), 0.008 * arc[-1])
    distance = arc[-1] - arc + inset
    # Smooth p-norm intersection, strictly positive at every regular row.
    w = width / (1 + (width / (slope * distance)) ** 6) ** (1 / 6)
    x = unit(span)
    at = arc[-1] - arc
    # At a pinched tip the bevel axis must be transverse to the
    # terminal tangent. Otherwise the shorter rail turns inside out.
    tangent = unit(CubicSpline(t, mid, bc_type="natural")(t, 1))
    fade = 1 - ease(0, max(2, 0.1 * arc[-1]), at)
    x = unit(x - (fade * np.sum(x * tangent, axis=1))[:, None] * tangent)
    pair = (
        mid[:, None]
        + x[:, None] * w[:, None, None] * np.array([-0.5, 0.5])[None, :, None]
    )
    return pair, mid[-1] + inset * tangent[-1]


def draw_in(t, s, marks):
    """Ordered transport across the crown. The same material s is kept
    at every narrowing. Intermediate knots describe the local density.
    """
    q = np.asarray(marks, float)
    if (
        q.ndim != 2
        or len(q) < 2
        or np.any(np.diff(q, axis=1) <= 0)
        or np.any(q[:, 0] != 0)
        or np.any(q[:, -1] != 1)
    ):
        raise ValueError("Crossed or incomplete comb")
    a = np.linspace(0, 1, q.shape[1])
    if not np.all(np.diff(s) > 0) or s[0] < 0 or s[-1] > 1:
        raise ValueError("Invalid fibre order")
    v = PchipInterpolator(a, q, axis=1)(s)
    time = t * (len(v) - 1)
    i = np.minimum(time.astype(int), len(v) - 2)
    return v[i] + ease(0, 1, time - i)[:, None] * (v[i + 1] - v[i])


def shed(t, exit_length):
    """Fraction of the material still present. Each fibre stops on its
    own clock. A terminal fibre neither folds back nor bunches at a pole.
    """
    q = np.asarray(exit_length)
    if not 0 < q <= 1:
        raise ValueError("Invalid length of shed region")
    r = np.clip((1 - t) / q, 0, 1)
    return r + r * r * (1 - r)


def sweep_fibres(knots, normal, stations, diameters, release, lean):
    """A continuum of fibres with staggered termination across the span.

    Half-width at the last surviving station is proportional to distance
    from the tip. The surviving interval migrates across the original
    parting, which gives a swept rather than a symmetric spear point.
    """
    arc = along(knots)
    s = arc / arc[-1]
    if not -1 < lean < 1:
        raise ValueError("Tip fibre must belong to the original lock")
    curve = CubicSpline(s, knots, bc_type="natural")
    dense = np.linspace(0, 1, 129)
    track = curve(dense)
    distance = along(track)
    t = stations
    path = curve(np.interp(t, distance / distance[-1], dense))
    x, b = parallel(path, normal)
    width = PchipInterpolator(*np.asarray(diameters).T)(t)
    # A convex ribbon must fit on the inside of a turn. Propagate
    # curvature demand over neighbouring stations before tapering.
    speed = np.linalg.norm(np.gradient(path, axis=0), axis=1)
    turn = np.gradient(unit(np.gradient(path, axis=0)), axis=0) / speed[:, None]
    demand = width * (abs((turn * x).sum(1)) + 0.25 * abs((turn * b).sum(1)))
    spread = np.exp(-(((t[:, None] - t[None, :]) / 0.065) ** 2))
    width = width / (1 + (np.max(spread * demand, axis=1) / 1.38) ** 4) ** 0.25
    width = fair_samples(width, 0.026)
    remain = shed(t, release)
    drift = (1 - remain) * lean
    # Material labels stay ordered as the outer hairs run out.
    u = np.linspace(-1, 1, 17)
    labels = drift[:, None] + remain[:, None] * u
    # The end pick is the last surviving fibre. Offset the reference
    # axis before it gets there so neither its endpoint nor its tangent
    # drifts when we change the shed side or the parent width.
    anchor = drift * ease(1 - 0.62 * release, 1 - 0.08 * release, t)
    pts = (
        path[:, None]
        + (0.5 * width[:, None] * (labels - anchor[:, None]))[..., None] * x[:, None]
    )
    if min(width) <= 0 or np.any(np.diff(labels, axis=1) <= 0):
        raise ValueError("Invalid stream width or material ordering")
    return pts, labels, b
