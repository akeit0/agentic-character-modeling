"""Register the arch between the bridge, upper lid and temple before fitting liner."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..fair import thin_plate
from ..mesh import Mesh, smooth
from .silhouette import Surface, sections


def deficit(x, depth):
    """Positive distance below the least concave majorant of one depth row."""
    edge = []
    for i in range(len(x)):
        while len(edge) >= 2:
            a, b = edge[-2:]
            if (depth[b] - depth[a]) * (x[i] - x[b]) > (depth[i] - depth[b]) * (x[b] - x[a]):
                break
            edge.pop()
        edge.append(i)
    return np.interp(x, x[edge], depth[edge]) - depth


def widths(rest, eye, span, height, nose):
    x, y, z = rest.T
    coverage = smooth(eye - 3 * height, eye - 1.4 * height, y)
    coverage *= smooth(eye + 0.33 * height, eye - 0.9 * height, y)
    coverage *= smooth(nose - 1.84 * span, nose - 1.15 * span, z)
    return span * 0.28 * coverage * smooth(0.09 * span, 0.225 * span, abs(x))


def register(skin, chart, frame, seat):
    """Fair the forehead and let the actual upper margin support its lower edge.

    A moving eyelid can meet the standard forehead without a tangent
    discontinuity yet leave a hollow over the medial half. Sample the
    last continuous upper cross section. Transfer its correction in the
    eye chart to all poses before generating the shared liner and lashes.
    """
    rest = seat(skin.p) + frame.relax
    fixed = np.unique(chart.rims)
    upper, lower = rest[chart.rims[0]]
    height = np.ptp(np.r_[upper[:, 1], lower[:, 1]])
    eye, span = frame.eye[1], np.ptp(upper[:, 0])
    width = widths(rest, eye, span, height, frame.nose)
    width[fixed] = 0
    top = rest[fixed, 1].min() - span * 0.001
    cut = next(sections(Mesh(rest, skin.f, None), [top]))
    half = min(upper[-1, 0] + 0.2 * span, np.max(abs(cut[:, 0])) * 0.86)
    axis = np.linspace(-half, half, 201)
    field = np.zeros(len(axis))

    def lift(p):
        l, v, d = seat.rigid(p).T
        t = smooth(top - 0.65 * height, top, v) * smooth(eye + 0.24 * height, top, v)
        t *= smooth(frame.nose - 1.58 * span, frame.nose - 0.95 * span, d)
        return np.interp(l, axis, field, left=0, right=0) * t

    def apply(p):
        q = p.copy()
        q[:, 2] += lift(p) / frame.scale
        return q

    # The arch blends back into the fitted cranium. No change to the
    # projected eye opening or the centre and radius of the gaze sphere.
    history = []
    for step in range(5):
        p = rest.copy()
        p[:, 2] += lift(skin.p)
        p[fixed] = seat(apply(skin.p[fixed]))
        target = thin_plate(p, skin.f, width, hinges=fixed)
        depth = Surface([Mesh(target, skin.f, None)]).hit(axis, top)
        if not np.isfinite(depth).all():
            raise ValueError("No continuous skin above the upper eyelid")
        gap = deficit(axis, 0.5 * (depth + depth[::-1]))
        history.append(float(gap.max()))
        if step == 4 or gap.max() < 0.005 * span:
            break
        field += gaussian_filter1d(gap, 0.05 * span / (axis[1] - axis[0]))

    # Keep the unfaired positions here. In malar.fair the complete set
    # of poses, including neutral, goes through the same plate solve.
    skin.deform(apply, chart.parents)
    frame.relax = p - seat(skin.p)
    return {
        "span": float(span),
        "height": float(top),
        "depth": history,
        "advance": float(field.max()),
    }


def sweep(mesh):
    """Depth below the horizontal convex envelope, in eye-to-chin units.

    A row must be uninterrupted and on the front half of the skull.
    In particular, never bridge the aperture of a raised eyelid.
    """
    x = np.arange(-76.0, 77.0)
    y = np.arange(-108.0, -21.0)
    depth = Surface([mesh]).hit(x, y[:, None])
    valid = (np.isfinite(depth) & (depth > -90)).all(1)
    if not valid.any():
        return {"rows": 0}
    gap = np.array([deficit(x, row) for row in depth[valid]])
    iy, ix = np.unravel_index(gap.argmax(), gap.shape)
    return {
        "rows": int(valid.sum()),
        "maximum": float(gap[iy, ix]),
        "at": [float(x[ix]), float(y[valid][iy])],
        "mean": float(gap.mean()),
    }


def audit(skin, marks):
    from .ocular import displaced

    y = marks["pupilL"][1]
    unit = (marks["chin"][1] - y) / 100
    origin = [0, y, marks["nose"][2]]
    closed = {"BlinkL": 1, "BlinkR": 1}
    poses = {
        "rest": {},
        "blink": closed,
        "half": {"BlinkL": 0.5, "BlinkR": 0.5, "HalfL": 1, "HalfR": 1},
        "laugh": {**closed, "laughUpper": 1, "laugh": 1},
        **{key: {key + "L": 1, key + "R": 1} for key in ("Squint", "Wide", "LookUp", "LookDown")},
    }
    out = {}
    for name, w in poses.items():
        if w.keys() <= skin.morph.keys():
            p, f = displaced(skin, w)
            out[name] = sweep(Mesh((p - origin) / unit, f, None))
    return out
