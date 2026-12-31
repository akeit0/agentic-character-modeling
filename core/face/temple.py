"""Carry the measured three-quarter section around a rigid, moving aperture."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from ..fair import thin_plate
from ..mesh import Mesh, smooth
from .finish import Seat
from .silhouette import supports


def widen(skin, chart, frame, globe, reference):
    """Restore the lateral arch that can disappear when fitting the eye sphere.

    Tangency to an open edge of the eyelid is not tangency to the skull.
    Use the first support direction of the prior between that edge and
    the side. One gain moves both temples. The independent drawing of
    the far corner is only used afterwards, to evaluate the result.
    """
    center, radius, _ = globe
    seat = Seat(frame, {"L": {"center": center, "radius": radius}}, chart)
    rest = seat(skin.p) + frame.relax
    fixed = np.unique(np.ravel(chart.rims))
    x, y, z = rest.T
    angle = np.rad2deg(np.arctan2(abs(x), z - frame.z0))
    rim = angle[fixed].max()
    span = 90 - rim
    if span <= 0:
        raise ValueError("The eyelid extends past the side of the head")
    angle_grid = np.asarray(reference["angles"])
    k = np.argmin(abs(angle_grid - (rim + span / 3)))
    yaw = 90 - angle_grid[k]
    levels = np.asarray(reference["heights"])
    # The orbital height is obtained from the actual fitted aperture.
    eye = frame.eye[1]
    unit = frame.crown / 100
    r = np.ptp(y[fixed]) / unit * 0.5
    h = (y - eye) / unit
    d = cKDTree(rest[fixed]).query(rest)[0] / unit
    lo, hi = rim - 0.2 * span, rim + 0.25 * span
    u = np.maximum(0, angle - lo) / (hi - lo)
    a = (1 - np.exp(-2 * u * u)) * smooth(0, 0.6 * r, d)
    a *= smooth(-4 * r, -1.4 * r, h) * smooth(2.8 * r, 0.7 * r, h)
    a *= 1 + smooth(0, r, h) / 3

    def taper(end):
        tail = (angle - hi + 0.2 * span) / (end - hi)
        return smooth(end + span / 3, end - span * 0.5, angle) * np.exp(
            -0.8 * np.maximum(tail, 0) ** 2
        )

    # Advance the upper cheek more than the side. Taper the lateral and
    # sagittal components separately so the nape cannot follow the orbit.
    b = np.deg2rad(yaw)
    shift = (
        a[:, None]
        * np.c_[np.sign(x) * np.sin(b) * taper(90), 0 * y, np.cos(b) * taper(90 + 0.75 * span)]
    )
    width = (
        0.55 * r * unit * smooth(rim * 0.5, rim * 1.1, angle) * smooth(90 + 0.75 * span, 90, angle)
    )
    width *= smooth(-4.5 * r, -1.8 * r, h) * smooth(4 * r, 1.4 * r, h)
    width[fixed] = 0

    def fair(gain):
        p = rest + gain * shift
        return thin_plate(p, skin.f, width, hinges=fixed)

    active = abs(levels) <= 0.5 * r
    target = unit * np.asarray(reference["support"])[active, k] + frame.nose * np.sin(b)

    def measured(p):
        row = supports(Mesh(p, skin.f, None), eye + unit * levels[active], [yaw, -yaw])
        return row.mean(axis=1)

    def error(gain):
        return np.mean(measured(fair(gain)) - target)

    # Do not invent a hollow if the contour is already supported. Keep
    # extrapolation inside a single half aperture even with another style.
    before = measured(rest) - target
    limit = 0.5 * np.ptp(rest[chart.rims[0], 0])
    gain = 0.0
    if np.mean(before) < 0 and error(0) < 0:
        gain = limit if error(limit) < 0 else brentq(error, 0, limit, xtol=0.005 * unit)
    final = fair(gain) if gain else rest
    frame.relax += final - rest
    from .forehead import register

    arch = register(skin, chart, frame, seat)
    return {
        "brow": arch,
        "yaw": float(yaw),
        "heights": levels[active].tolist(),
        "before": before.tolist(),
        "after": (measured(final) - target).tolist(),
        "gain": float(gain),
        "limit": float(limit),
        "rimMotion": float(np.linalg.norm((final - rest)[fixed], axis=1).max()),
    }
