"""Correct combing directions without changing the boundaries of a hair patch.

t follows the locks, q crosses them. Paint constant values of q + C(t,q)
as the new strand guides. C vanishes at both sides.
The roots and ends can slide along their edges so the average direction in
a gathered patch is allowed to change.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import convolve1d, gaussian_filter
from scipy.optimize import isotonic_regression
from scipy.special import comb as binomial


def basis(x, degree):
    """Bernstein basis and its first derivative on [0, 1]."""
    x = np.asarray(x, float)[..., None]
    i = np.arange(degree + 1)
    b = binomial(degree, i) * x**i * (1 - x) ** (degree - i)
    j = i[:-1]
    d = degree * binomial(degree - 1, j) * x**j * (1 - x) ** (degree - 1 - j)
    z = np.zeros_like(x)
    return b, np.concatenate([z, d], -1) - np.concatenate([d, z], -1)


def coefficients(field):
    c = np.asarray(field, float)
    if c.ndim != 2 or min(c.shape) < 1 or not np.isfinite(c).all():
        raise ValueError("Expected a finite 2-D table of interior handles")
    c = np.pad(c, ((0, 0), (1, 1)))
    # The derivative is a convex blend of adjacent differences. Checking
    # the control net protects even the intervals between sampled columns.
    if np.min(1 + (c.shape[1] - 1) * np.diff(c, axis=1)) <= 0:
        raise ValueError("Crossing comb guides")
    return c


def inverse(field, v, u):
    c = coefficients(field)
    x = np.linspace(0, 1, 512)
    lut = x + basis(v, c.shape[0] - 1)[0] @ c @ basis(x, c.shape[1] - 1)[0].T
    return np.stack([np.interp(u, line, x) for line in lut])


def solve(
    samples,
    regularity,
    shape=(8, 6),
    *,
    minimum=0.4,
    cutoff=0.29,
    marks=None,
    gain=6.0,
):
    """Robust least squares on visible chart tangents (t,q,dt,dq,weight).

    A tangent to a strand satisfies dt*C_t + dq*(1+C_q) = 0. Its sign
    is immaterial. A second-difference penalty discourages tight bends.
    """
    data = np.asarray(samples, float)
    if (
        data.ndim != 2
        or data.shape[1] != 5
        or len(data) < np.prod(shape)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Insufficient finite guide observations")
    if not 0 < regularity < np.inf or not 0 < minimum <= 1 or not 0 < cutoff <= 1:
        raise ValueError("Invalid guide fit settings")
    t, q, dt, dq, w = data.T
    if (data[:, :2] < -1e-6).any() or (data[:, :2] > 1 + 1e-6).any() or (w <= 0).any():
        raise ValueError("Expected chart positions and positive weights")
    w = w / w.sum()
    u, du = basis(t, shape[0] - 1)
    v, dv = basis(q, shape[1] + 1)
    a = (dt[:, None] * du)[:, :, None] * v[:, None, :] + (dq[:, None] * u)[:, :, None] * dv[
        :, None, :
    ]
    a = a[:, :, 1:-1].reshape(len(t), -1)
    identity = np.eye(np.prod(shape))
    grid = np.pad(identity.reshape(len(identity), *shape), [(0, 0), (0, 0), (1, 1)])
    penalty = identity * 0.45
    for axis in (1, 2):
        d = np.diff(grid, n=2, axis=axis).reshape(len(grid), -1)
        penalty += d @ d.T
    if marks is not None:
        if not np.isfinite(marks).all() or not len(marks) or np.min(marks[:, 3]) <= 0:
            raise ValueError("Invalid partings")
        t, q, target, scale = marks.T
        h = basis(t, shape[0] - 1)[0]
        k = basis(q, shape[1] + 1)[0][:, 1:-1]
        design = (h[:, :, None] * k[:, None, :]).reshape(len(t), -1)
        scale = scale / np.median(scale) * gain
        a = np.vstack([a, scale[:, None] * design])
        dq = np.r_[dq, scale * (q - target)]
        w = np.r_[w, np.full(len(t), 1.0 / len(t))]
    beta = np.zeros(len(identity))
    limit = 1 - minimum
    lower = limit * np.linspace(0, 1, shape[1] + 2)[1:-1]
    for _ in range(5):
        # Bound the influence of a crossing strand, highlight or trim.
        weight = w / np.maximum(1, abs(a @ beta + dq) / cutoff) ** 2
        left = a.T * weight
        field = np.linalg.solve(left @ a + regularity**2 * penalty, -left @ dq).reshape(shape)
        # Project each row to ordered controls with a guaranteed spacing.
        for row in field:
            row[:] = np.clip(isotonic_regression(row + lower).x, 0, limit) - lower
        beta = field.ravel()
    return np.round(field, 6).tolist()


def transport(verts, uv, local, angle, direction, weight):
    """Pull a screen-space line into a triangle's UV coordinates.

    Normalise by the length of the transverse gradient. The uncorrected
    residual is the sine of the angle between the projected lock and
    the reference. Avoid grazing faces and almost perpendicular edges.
    """
    s, c = angle
    edges = verts[:, 1:] - verts[:, 0:1]
    normal = np.cross(edges[:, 0], edges[:, 1])
    projected = edges @ np.array([[c, 0], [0, 1], [-s, 0]])
    deriv = uv[:, 1:] - uv[:, 0:1]
    incidence = abs(normal @ np.array([s, 0, c])) / np.maximum(
        1e-20, np.linalg.norm(normal, axis=1)
    )
    ok = incidence > 0.31
    jac = np.linalg.solve(projected[ok], deriv[ok])
    param = uv[ok, 0] + local[ok, 0, None] * deriv[ok, 0] + local[ok, 1, None] * deriv[ok, 1]
    slope = (
        np.einsum("ij,ijk->ik", direction[ok], jac)
        / np.maximum(1e-7, np.linalg.norm(jac[:, :, 1], axis=1))[:, None]
    )
    return np.c_[param, slope, (weight[ok] * incidence[ok])]


def axes(grey, sigma=3.4):
    """Unoriented line from the structure tensor. Scharr central difference."""
    a = gaussian_filter(grey.astype("f"), 0.82)

    def scharr(axis):
        return convolve1d(convolve1d(a, [1, 0, -1], axis), [3, 10, 3], 1 - axis) / 32

    x, y = scharr(1), scharr(0)
    moments = np.stack([y * y - x * x, -2 * x * y, x * x + y * y])
    u, v, trace = gaussian_filter(moments, (0, sigma, sigma))
    return 0.5 * np.arctan2(v, u), np.hypot(u, v) / np.maximum(trace, 1e-6), np.sqrt(trace)


def sample(rgb, view, polygon, step=2):
    """Collect directional observations over an annotated image region."""
    x0, y0 = np.min(polygon, 0)
    x1, y1 = np.max(polygon, 0)
    image = rgb[y0:y1, x0:x1]
    mask = Image.new("L", (x1 - x0, y1 - y0))
    xy = (np.array(polygon) - [x0, y0]).ravel()
    ImageDraw.Draw(mask).polygon(xy.tolist(), fill=1)
    angle, coherent, contrast = axes(image.mean(2))
    keep = (coherent > 0.56) & (contrast > 1.22) & (np.asarray(mask) > 0)
    y, x = np.array(np.where(keep[::step, ::step])) * step
    w = coherent[y, x] ** 2 * np.clip(contrast[y, x] / 3, 0.3, 1.4)
    xy = (np.c_[x + x0, y + y0] + 0.5 - view["origin"]) / view["scale"]
    a = angle[y, x]
    return xy, np.c_[np.cos(a), np.sin(a)], w


def collect(surface, mesh, view, hints):
    xy, axis, w = hints
    if len(w) == 0:
        raise ValueError("Check strand guide polygon")
    a = np.radians(view["yaw"])
    s, c = np.sin(a), np.cos(a)
    sight = np.array([s, 0, c])
    origin = np.c_[c * xy[:, 0], xy[:, 1], -s * xy[:, 0]] + sight * 600
    result = surface.scene.run(
        origin.astype("f"), np.broadcast_to(-sight, origin.shape).astype("f"), output=1
    )
    ok = (result["geomID"] == 0) & (result["primID"] >= 0)
    ids = mesh.f[result["primID"][ok]]
    loc = np.c_[result["u"][ok], result["v"][ok]]
    uv = np.abs(mesh.uv[ids][..., ::-1])
    return transport(mesh.p[ids], uv, loc, (s, c), axis[ok], w[ok])


def score(data):
    angle = np.degrees(np.arcsin(np.clip(np.abs(data[:, 3]), 0, 1)))
    return {
        "angle": float(np.average(angle, weights=data[:, 4])),
        "samples": len(data),
        "within20": float(np.average(angle <= 20, weights=data[:, 4])),
    }


def measure(root, regions):
    from ..reference import load_book, source

    book = load_book(root)
    rgb = source(root, book)
    hints = {}
    for name, region in regions.items():
        view = book["views"][name]
        if view["role"] != "fit":
            raise ValueError("Only construction views can comb a surface")
        hints[name] = (view, sample(rgb, view, region))
    return hints


def observations(mesh, hints):
    from ..face.silhouette import Surface

    surface = Surface([mesh])
    return {name: collect(surface, mesh, view, data) for name, (view, data) in hints.items()}


def seams(mesh, views, guides, bands):
    """Transport a few identifiable partings as well as the line directions.

    Return t, q, target q and screen pixels per unit q, measured in the
    direction perpendicular to each projected guide on the original patch.
    """
    from ..face.silhouette import Surface

    surface = Surface([mesh])
    result = []
    for name, paths in guides.items():
        if name not in views or views[name][0]["role"] != "fit":
            raise ValueError("Only construction views can place a parting")
        view, _ = views[name]
        a = np.radians(view["yaw"])
        projection = np.array([[np.cos(a), 0], [0, 1], [-np.sin(a), 0]])
        for key, landmarks in paths.items():
            target = int(key) / bands
            if not 0 < target < 1:
                raise ValueError("Invalid comb parting")
            x, y = ((np.array(landmarks, float) - view["origin"]) / view["scale"]).T
            hit = surface.scene.run(*surface.rays(x, y, view["yaw"]), output=1)
            ok = hit["primID"] >= 0
            if not ok.all():
                raise ValueError(f"Missed scalp on {name} seam {key}")
            f = mesh.f[hit["primID"]]
            p, uv = mesh.p[f], mesh.uv[f]
            r, s = hit["u"], hit["v"]
            q, t = np.einsum("ntc,nt->nc", uv, np.c_[1 - r - s, r, s]).T
            edges = p[:, 1:] - p[:, :1]
            jac = np.linalg.solve(edges @ projection, uv[:, 1:] - uv[:, :1])
            spacing = 1.0 / np.linalg.norm(jac[:, :, 0], axis=1)
            result.append(np.c_[abs(t), q, np.full(len(t), target), spacing])
    return np.vstack(result)


def mismatch(data):
    _, q, target, spacing = data.T
    d = abs(q - target) * spacing
    return {"mean": float(d.mean()), "p90": float(np.percentile(d, 90))}
