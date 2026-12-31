"""Recover the chin return from exposed portions of a jaw in several views."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..reference import axes, inclination


def nose_angle(pupils, nose, scale, setback):
    """An independent yaw estimate from the setback of the irises."""
    if nose is None or setback <= 0:
        return None
    delta = (np.mean(pupils, axis=0)[0] - nose[0]) / scale
    if abs(delta) >= setback:
        return None
    return float(np.degrees(np.arcsin(delta / setback)))


def cameras(frame, guide):
    pupils = np.array(guide["pupils"])
    scale = guide["scale"]
    fixed = guide["yaw"]
    angles = [fixed]
    other = nose_angle(pupils, guide.get("nose"), scale, frame.nose - frame.optics["selected"])
    if other is not None and other * fixed > 0:
        angles.append(other)
    return [(yaw, inclination(yaw, pupils, scale, frame.eye[0] * 2)) for yaw in angles]


def required(z, depth, trace, scale, yaw, pitch):
    """How far above the tip must the centre plane be at each depth?

    The unknown translation cancels at the peak. The change in the two
    projected coordinates is (R02*dz, R12*dz - R11*rise). A sagittal point
    must not fall below the outline, even if another point makes contact.
    """
    R = axes(yaw, pitch)
    line = gaussian_filter1d(np.asarray(trace, float), 1.15, axis=0)
    top = int(line[:, 1].argmax())
    if top in {0, len(line) - 1}:
        raise ValueError("An oblique jaw trace must bracket the chin")
    x, y = line[top]
    line = line[: top + 1] if R[0, 2] > 0 else line[top:]
    if np.any(np.diff(line[:, 0]) <= 0):
        raise ValueError("Trace the underside left to right without overlaps")
    dz = z - depth
    u = x + scale * R[0, 2] * dz
    # The exposed stroke may be incomplete at one end.
    seen = (u >= line[0, 0]) & (u <= line[-1, 0]) & (dz < 0)
    y1 = np.interp(u, line[:, 0], line[:, 1])
    return np.where(seen, ((y - y1) / scale + R[1, 2] * dz) / R[1, 1], 0.0)


def throat(frame, obs):
    """Retain the profile turn into the throat past the rising chin."""
    if not obs["underJaw"]:
        return [], np.empty(0)
    z, y = np.array(obs["underJaw"], float).T
    if len(z) < 3 or np.any(np.diff(z) <= 0):
        raise ValueError("Supply an increasing under-jaw depth profile")
    marks = [obs["landmarks"]["chin"][2]]
    values = [y]
    for sheet in obs.get("underProfiles", []):
        x, h = np.asarray(sheet["trace"]).T
        extra = np.interp(z, x, h, left=np.nan, right=np.nan)
        if not np.isfinite(extra).any():
            raise ValueError("Profile does not overlap primary jaw in depth")
        values.append(extra)
        marks.append(sheet["depth"])
    # At a flat, inked tip a single marked column can be several pixels
    # from the centre of the contact. Use the observations and the
    # centres of their low arcs, measured within 0.5% of the face height.
    precision = 0.005 * frame.crown
    for h in values:
        floor = np.nanmax(h) - precision
        marks.append(np.median(z[h >= floor]))
    depth = np.median(marks)
    # A disagreement between independent profiles lowers the confidence
    # of a station. A single observed profile still carries some weight.
    spread = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
    spread[np.isfinite(values).sum(0) == 1] = precision
    strength = 6 / np.hypot(1.0, spread / precision)
    lift = frame.jaw - np.nanmean(values, axis=0)
    start = np.argmax(lift)
    need = lift.copy()
    for guide in obs.get("oblique", []):
        yaw, pitch = cameras(frame, guide)[0]
        low = required(z, depth, guide["trace"], guide["scale"], yaw, pitch)
        need = np.maximum(need, low)
    delta = need - lift
    # Carry the last displacement along the return. Extending the bound
    # itself across the throat would straighten its attachment to the neck.
    delta[:start] = delta[start]
    sigma = 0.029 * frame.crown / np.median(np.diff(z))
    adjusted = lift + gaussian_filter1d(delta, sigma)
    return np.c_[z, frame.jaw - adjusted].round(4).tolist(), strength
