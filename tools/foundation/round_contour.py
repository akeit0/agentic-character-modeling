"""Separate the visible jaw stroke from hidden cranial support."""

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import map_coordinates


def directions(angles):
    a = np.radians(angles)
    return np.stack([np.sin(a), np.cos(a)], axis=-1)


def measure(image, front, spec):
    from core.mesh import smooth

    center = np.asarray(spec["center"])
    samples = []
    for sign, name in [(-1, "left"), (1, "right")]:
        guides = np.asarray(spec[name]) - center
        theta = np.degrees(np.arctan2(sign * guides[:, 0], guides[:, 1]))
        if not np.all(np.diff(theta) > 0):
            raise ValueError("Trace from chin to cheek in order")
        angles = np.arange(0, np.floor(theta[-1]) + 1)
        initial = np.interp(angles, theta, np.linalg.norm(guides, axis=1))
        steps = np.arange(-4, 4.01, 0.25)
        rays = directions(sign * angles)
        points = center + (initial[:, None] + steps)[..., None] * rays[:, None]
        rgb = np.stack(
            [
                map_coordinates(c, points[..., ::-1].transpose(2, 0, 1) - 0.5, order=1)
                for c in image.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        r, g, b = rgb.transpose(2, 0, 1)
        ink = np.maximum(195 - g, 0) * smooth(65, 26, b - r) * smooth(225, 207, b)
        # Keep the first contour. At the jaw / neck junction the neck
        # ink continues behind the chin beyond the normal stroke width.
        ink *= smooth(3.0, 1.25, abs(steps))
        if np.any(ink.sum(1) < 10):
            raise ValueError(f"Missing jaw ink on {name}")
        radius = initial + (ink @ steps) / ink.sum(1)
        samples.append(np.c_[angles * sign, radius / front["scale"]])
    return np.vstack(samples)


def contour(mesh, center, angles):
    """Intersect projected edges with each radial line, excluding the neck."""
    edges = np.stack([mesh.f.ravel(), np.roll(mesh.f, -1, axis=1).ravel()], axis=1)
    edges = edges[(mesh.p[edges, 1].max(1) < 429) & (mesh.p[edges, 2].max(1) > 85)]
    a, b = (mesh.p[edges, :2] - center).transpose(1, 0, 2)
    out = []
    for ray in directions(angles):
        x = a[:, 0] * ray[1] - a[:, 1] * ray[0]
        y = b[:, 0] * ray[1] - b[:, 1] * ray[0]
        hit = (x * y <= 0) & (x != y)
        q = a[hit] + (b[hit] - a[hit]) * (x[hit] / (x[hit] - y[hit]))[:, None]
        out.append(np.max(q @ ray))
    return np.array(out)


def fit_jaw(mesh, front, spec, image, rim):
    from core.mesh import smooth

    center = (spec["center"] - np.asarray(front["origin"])) / front["scale"]
    samples = measure(image, front, spec)
    angles, radius = samples.T
    before = contour(mesh, center, angles)
    # Share the symmetric component. Preserve the two separate measurements
    # for residuals. Extend tangentially into the hidden part of the cheek.
    unique = np.unique(abs(angles))
    offsets = np.array([np.mean((radius - before)[abs(angles) == a]) for a in unique])
    signed = np.r_[-unique[:0:-1], unique]
    curve = UnivariateSpline(
        signed, np.r_[offsets[:0:-1], offsets], s=len(signed) * 0.28
    )
    xy = mesh.p[:, :2] - center
    r = np.linalg.norm(xy, axis=1)
    phi = np.degrees(np.arctan2(abs(xy[:, 0]), xy[:, 1]))
    end = unique[-1]
    d = curve(np.minimum(phi, end)) + curve.derivative()(end) * np.clip(phi - end, 0, 6)
    w = (
        smooth(end + 23, end, phi)
        * smooth(91, 136, r)
        * smooth(33, 91, mesh.p[:, 2])
        * smooth(318, 355, mesh.p[:, 1])
        * smooth(459, 416, mesh.p[:, 1])
    )
    mesh.p[:, :2] += xy * (w * d / np.maximum(r, 1))[:, None]
    crown = round_temples(mesh, center, rim, samples)
    after = contour(mesh, center, angles)
    px = front["scale"]
    return dict(
        temples=crown,
        columns=["angle", "inkRadiusPx", "beforeMinusInkPx", "afterMinusInkPx"],
        rows=np.c_[angles, radius * px, (before - radius) * px, (after - radius) * px]
        .round(3)
        .tolist(),
    )


def convex_width(raw, spacing):
    """Penalize changes of curvature, with no inward notch in the silhouette."""
    from scipy.optimize import lsq_linear

    n = len(raw)
    x = np.arange(n)
    # Parameterize by intercept, initial slope and nonnegative slope losses.
    basis = np.column_stack([np.ones(n), x, -np.maximum(x[:, None] - x[None, 1:-1], 0)])
    penalty = np.diff(np.eye(n), 3, axis=0) @ basis
    a = np.vstack([basis, (9 / spacing) ** 3 * penalty])
    b = np.r_[raw, np.zeros(n - 3)]
    result = lsq_linear(
        a, b, bounds=(np.r_[-np.inf, -np.inf, np.zeros(n - 2)], np.inf), method="bvls"
    )
    if not result.success:
        raise ValueError("Could not fit a convex temple")
    return basis @ result.x


def round_temples(mesh, center, rim, samples):
    from core.face.silhouette import sections
    from core.mesh import smooth
    from scipy.interpolate import CubicSpline

    levels = np.arange(center[1] - 152, center[1] + 121, 4.0)

    def widths():
        return np.array([cut[:, 0].max() for cut in sections(mesh, levels)])

    old = widths()
    # The end of the temple and the beginning of the jaw occupy the
    # same sections. Solve them together in width space. Use the mean
    # of both observed flanks, never the neck stroke below the jaw.
    flanks = []
    for side in [-1, 1]:
        angle, radius = samples[samples[:, 0] * side > 24].T
        if len(angle) < 7:
            raise ValueError("Trace both cheeks at least 31 degrees from the chin")
        dx, dy = (directions(abs(angle)) * radius[:, None]).T
        dx, dy = dx[::-1], dy[::-1]
        tangent = (dx[6] - dx[0]) / (dy[6] - dy[0])
        row = levels - center[1]
        flanks.append(np.interp(row, dy, dx) + tangent * np.minimum(0, row - dy[0]))
    weight = smooth(center[1] + 38, center[1] + 68, levels)
    measured = np.mean(flanks, axis=0)
    target = convex_width(old + weight * (measured - old), 4)
    x, y, z = mesh.p.T
    shift = CubicSpline(levels, target - old)(np.clip(y, *levels[[0, -1]]))
    from scipy.spatial import cKDTree

    free = smooth(5, 28, cKDTree(rim).query(mesh.p)[0])
    blend = smooth(levels[0] - 22, levels[0], y) * smooth(
        levels[-1], levels[-1] - 20, y
    )
    mesh.p[:, 0] += np.sign(x) * smooth(62, 93, abs(x)) * shift * free * blend
    return np.c_[levels, old, target, widths()].round(3).tolist()
