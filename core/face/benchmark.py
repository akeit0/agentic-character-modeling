"""Compare neutral controls and fitted portraits independent of materials."""

import numpy as np

from ..mesh import Mesh
from .silhouette import Surface, sections, supports


def side_points(mesh):
    # The highest skin sample at a lateral distance, over the shoulders.
    # Include both sides and ignore the ears above chin height.
    rotated = Mesh(mesh.p[:, [1, 0, 2]], mesh.f, None)

    def measure(u):
        sides = []
        for cut in sections(rotated, [u, -u]):
            q = cut[cut[:, 0] > 103]
            if len(q):
                sides.append(q[:, 0].min())
        return float(np.mean(sides)) if len(sides) == 2 else None

    return [measure(a) for a in (80, 108, 137)]


def span(cut):
    if not len(cut):
        return None
    x, _y, z = cut.T
    return [np.ptp(x), np.ptp(z), -0.5 * (np.max(z) + np.min(z))]


def evaluate(mesh, angles):
    _x, y, z = mesh.p.T
    height = np.arange(-64, 96.01, 1.0)
    p = supports(mesh, height, angles)
    n = supports(mesh, height, [-a for a in angles])
    mean = (p + n) * 0.5

    def at(k):
        return mean[k + 64]

    skin = Surface([mesh])
    nose = np.argmax(np.where((y > 16) & (y < 57), z, -np.inf))
    neck, base, jaw, chin, temple = sections(mesh, [109, 131, 68, 88, -42])

    def jaw_width(cut):
        # Reject posterior points on the nape at the same height.
        line = cut[cut[:, 2] > -65]
        return np.ptp(line[:, 0]) if len(line) > 1 else None

    under = -skin.hit([0.0, 0.0, 0.0], [98, 106, 120])
    slope = at(0) - at(20)
    return {
        "crown": -y.min(),
        "back": -z[y < 40].min(),
        "temple": span(temple),
        "noseHeight": y[nose],
        "jaw": [jaw_width(jaw), jaw_width(chin)],
        "below": under,
        "neck": span(neck),
        "base": span(base),
        "shoulder": side_points(mesh),
        "forehead": at(-42) - at(0),
        "cheek": slope,
        "eye": at(0) - 0.5 * (at(-16) + at(16)),
        "brow": at(-40) - 0.5 * (at(-58) + at(-22)),
        "traces": mean.T,
        "asymmetry": abs(p - n).max(0),
    }


def together(*objs):
    p = []
    f = []
    off = 0
    for m in objs:
        f.append(m.f.astype(int) + off)
        off += len(m.p)
        p.append(m.p)
    return Mesh(np.vstack(p), np.vstack(f), None)


def envelope(mesh):
    """Use the outer point of each section, never an ear, lash or hair vertex."""
    from scipy.ndimage import gaussian_filter1d

    y = np.arange(-164.0, 138.0)
    degrees = np.arange(0, 181, 15)
    a = np.deg2rad(degrees)
    rays = np.array([np.sin(a), np.zeros_like(a), np.cos(a)])
    rows = []
    for c in sections(mesh, y):
        if not len(c):
            rows.append(np.full(len(degrees), np.nan))
            continue
        front = c @ rays
        rear = c @ (rays * np.array([[1], [-1], [-1]]))
        rows.append(0.5 * (front.max(0) - rear.min(0)))
    # Do not invent a crown or torso outside the actual cuts.
    rows = np.asarray(rows)
    seen = np.isfinite(rows[:, 0])
    support = gaussian_filter1d(np.nan_to_num(rows), 2.6, axis=0)
    norm = gaussian_filter1d(seen.astype(float), 2.6)
    support /= np.maximum(1e-8, norm[:, None])
    indices = [*range(4, 264, 5), *range(268, len(y) - 2, 5)]
    return {
        "angles": degrees.tolist(),
        "heights": y[indices].tolist(),
        "support": [support[i].round(3).tolist() if seen[i] else None for i in indices],
    }


def control(meshes, marks, standard):
    """Compare like sections of the exported head and the measured base."""
    pieces = ["Skin", "Sclera", "IrisL", "IrisR"]
    head = together(*(meshes[name] for name in pieces))
    eye = (np.asarray(marks["pupilL"]) + marks["pupilR"]) * 0.5
    unit = (marks["chin"][1] - eye[1]) / 100
    origin = [float(eye[0]), float(eye[1]), float(marks["nose"][2])]
    head.p = (head.p - origin) / unit
    actual = envelope(head)
    if any(actual[k] != standard[k] for k in ("angles", "heights")):
        raise ValueError("Use the same stations for the control and portrait")
    return {
        **actual,
        "base": standard["support"],
        "pieces": pieces,
        "origin": origin,
        "unit": float(unit),
    }


def neck_error(mesh, rows):
    """Compare actual front and profile intersections against each source sheet."""
    report = {}
    for block in rows:
        line = report[block["sheet"]] = {}
        for name, k in (("front", 0), ("side", 2)):
            y, low, high = np.asarray(block[name]).T
            samples = [cut[:, k] for cut in sections(mesh, y)]
            measured = np.c_[[v.min() for v in samples], [v.max() for v in samples]]
            target = np.c_[low, high]
            line[name] = {
                "rows": len(y),
                "reference": float(np.median(high - low)),
                "width": float(np.median(np.ptp(measured, axis=1))),
                "mean": float(np.mean(abs(measured - target))),
                "shift": float(np.mean(measured - target)),
            }
    return report
