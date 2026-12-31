"""Construct a depth chart from profile support and calibrated rest-space bending."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve

from core.face.silhouette import Surface
from core.face.skindisk import loops
from core.fair import operators
from core.mesh import smooth

from .fitting import profile
from .projection import calibrated


def chords(scene, skin, centers, axis, step):
    """Linear second differences at visible triangle samples in the image plane."""
    points = centers[:, None, :] + np.array([-step, 0, step])[None, :, None] * (
        np.eye(2)[axis] if np.isscalar(axis) else axis
    )
    points = points[(abs(points[:, :, 0]).min(axis=1) > 21)]
    hits = scene.scene.run(*scene.rays(*np.moveaxis(points, -1, 0)), output=1)
    valid = ((hits["geomID"] == 0) & (hits["tfar"] < 431)).reshape(-1, 3).all(1)
    faces = skin.f[hits["primID"][valid.repeat(3)]].reshape(-1, 3, 3)
    u, v = [hits[j].reshape(-1, 3)[valid] for j in ("u", "v")]
    bary = np.stack([1 - u - v, u, v], axis=2)
    weights = bary * np.array([1, -2, 1])[None, :, None] / step**2
    rows = np.repeat(np.arange(len(u)), 9)
    return coo_matrix(
        (weights.ravel(), (rows, faces.ravel())), shape=(len(u), len(skin.p))
    ).tocsr()


def nasal_section(x, y, h, t, mouth, height):
    # Expand the narrow bridge towards the tip, return below the lobule.
    # The reference supplies depth only at the centre. Estimate transverse
    # relief above a chord from the radix to the subnasal support.
    mid = PchipInterpolator(h, t)
    if not h[0] < mouth or height <= 0:
        raise ValueError("Profile must include the nose above the mouth")
    k = int(t[h < mouth].argmax())
    root = h[: k + 1][np.argmin(t[: k + 1])]
    tip = h[k]
    if root >= tip or not tip < mouth or h[-1] < tip + 0.59 * (mouth - tip):
        raise ValueError("Profile must capture the root, tip and upper lip in order")
    foot = tip + (mouth - tip) * 0.59
    size = height / 100
    at = np.clip(y, root, foot)
    u = (at - root) / (tip - root)
    v = (at - tip) / (foot - tip)
    base = mid(root) + (mid(foot) - mid(root)) * (at - root) / (foot - root)
    rise = mid(at) - base
    rise = np.maximum(rise, 0)
    # Lengths in hundredths of eye-chin distance, not drawing pixels.
    spread = (4.5 + 0.95 * smooth(0.54, 0.98, u) - 1.8 * smooth(0.10, 0.91, v)) * size
    ridge = rise * (1 - np.exp(-0.5 * (x / spread) ** 2))
    fall = (0.27 + 0.095 * smooth(0.28, 1, u)) * (np.hypot(x, 5 * size) - 5 * size)
    alar = (
        0.28
        * rise
        * np.exp(-0.5 * ((x / size - 9.0) / 2.45) ** 2)
        * np.exp(-0.5 * ((v - 0.46) / 0.22) ** 2)
    )
    drop = ridge + fall - alar
    strength = smooth(root, root + (tip - root) * 0.60, y) * smooth(foot, foot - 7, y)
    return mid(at) - drop, strength * smooth(23 * size, 9 * size, x)


def support_rows(p, f, mouth, full_cheek=False):
    # Local oblique supports of the chin. Intersect the edges with horizontal
    # planes. Each support is affine in Z while that edge stays foremost.
    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    y = p[:, 1]
    edges = edges[(y[edges].max(1) > mouth - 5) & (y[edges].min(1) < mouth + 50)]
    a, b = edges.T
    yaw = np.deg2rad([15, 22, 30, 38, 48, 56, 63, 71])
    if full_cheek:
        # The front-to-side transition is particularly sensitive to the
        # extra cheek support as it fades below the corner of the mouth.
        yaw = np.sort(np.r_[yaw, np.deg2rad(25)])
    cx = np.r_[np.cos(yaw), -np.cos(yaw)]
    sz = np.tile(np.sin(yaw), 2)
    values = []
    ids = []
    xp = []
    for h in np.arange(mouth - 4, mouth + 49):
        valid = (y[a] < h) != (y[b] < h)
        i, j = a[valid], b[valid]
        t = (h - y[i]) / (y[j] - y[i])
        x, _, z = (p[i] * (1 - t[:, None]) + p[j] * t[:, None]).T
        if not np.any(z >= 63):
            break
        support = x[:, None] * cx + z[:, None] * sz
        support[z < 63] = -np.inf
        own = np.argmax(support, axis=0)
        xp.append(cx * x[own])
        values.extend(np.c_[1 - t[own], t[own]] * sz[:, None])
        ids.extend(np.c_[i[own], j[own]])
    if len(xp) < 29:
        raise ValueError("Too little jaw below the mouth to estimate oblique support")
    D = coo_matrix(
        (np.ravel(values), (np.repeat(np.arange(len(ids)), 2), np.ravel(ids))),
        shape=(len(ids), len(y)),
    ).tocsr()
    offset = np.ravel(xp)
    blocks = []
    for step in (5, 9, 14):
        j = step * len(cx)
        block = (D[: -2 * j] - 2 * D[j:-j] + D[2 * j :]) / step**2
        constant = (offset[: -2 * j] - 2 * offset[j:-j] + offset[2 * j :]) / step**2
        blocks.append((block, constant))
    return vstack([b[0] for b in blocks], format="csr"), np.concatenate(
        [b[1] for b in blocks]
    )


def construct_depth(skin, rest, support, view, mouth):
    """One neutral solution. Fixed XY, open seams, oral seal and measured ridge.

    On the common head template, sample slopes across and below the eye.
    A positive second difference is an inward dip in our +Z camera.
    Work in material coordinates, never project posed lip vertices again.
    """
    from dataclasses import replace

    p = support.copy()
    x, y, z = p.T
    a = abs(x)
    h, t = calibrated(view, view["nose"]).T
    # The exact tip can lie between the old section stations. Match the
    # slope of the trace right up to it, with no change at the lip seal.
    target = PchipInterpolator(h, t)
    levels = np.unique(np.r_[h, np.linspace(h.min(), h.max(), 128)])
    delta = PchipInterpolator(
        levels, target(levels) - profile(p, skin.f, "nose", levels)
    )
    gain = smooth(h[0] - 9, h[0] + 4, y) * smooth(mouth - 1, mouth - 18, y)
    gain *= smooth(20, 2, a) * smooth(72, 130, z)
    goal = z + delta(y.clip(h[0], h[-1])) * gain
    # The foundation is registered at y=280, chin y=418. Keep this
    # prior in its units across scans, independent of reference resolution.
    nose, regional = nasal_section(a, y, h, t, mouth, 138)
    regional *= smooth(85, 132, z)
    goal = goal * (1 - regional) + nose * regional
    # At a tip between rows of the cage, linear interpolation cuts the
    # apex off. Set the support so the *edge* passes through the trace.
    tip = h[t[h < mouth].argmax()]
    q = p.copy()
    q[:, 2] = goal
    undershoot = target(tip) - profile(q, skin.f, "nose", np.array([tip]))[0]
    goal += undershoot * smooth(10, 4, abs(y - tip)) * smooth(13, 2, a) * regional
    rings = loops(skin.f)
    if "volume" in view:
        from .volume import bounded_support

        goal += bounded_support(p, mouth, view["volume"], rings)
    # Unknowns in the frontal chart. Keep a soft tie to source depth,
    # with a hard boundary at the aperture, inside the lips and on the rim.
    weight = (
        smooth(28, 86, z)
        * smooth(245, 305, y)
        * smooth(mouth + 40, mouth - 7, y)
        * smooth(2, 15, a)
    )
    weight *= 1 - smooth(mouth - 20, mouth - 7, y) * smooth(42, 27, a)
    rim = np.concatenate(rings)
    weight[rim] = 0.0
    weight *= 1 - 0.90 * regional
    free = np.flatnonzero(weight > 0.015)
    lap, mass = operators(rest.p, skin.f)
    interior = np.setdiff1d(np.arange(len(p)), rim)
    d = lap[interior]
    L = d[:, free].T @ diags(1 / mass[interior]) @ d
    centers = []
    whole = []
    for sign in (-1, 1):
        apertures = [p[q] for q in rings if (p[q, 0] * sign > 0).all()]
        if len(apertures) != 1:
            raise ValueError("Cannot locate cheek under the eye")
        eye = apertures[0]
        lo, hi = sorted(np.abs([eye[:, 0].min(), eye[:, 0].max()]))
        u, v = np.meshgrid(
            np.arange(max(lo - 5, 21), hi - 4, 2),
            np.arange(eye[:, 1].max() + 1.0, mouth + 6, 2),
        )
        centers.append(np.c_[u.ravel() * sign, v.ravel()])
        # Only complete chords have a strong one-sided constraint. Trace
        # their endpoints from this aperture, including the medial cheek
        # on narrow faces. Do not ask the nasal wing or lip to be convex.
        for angle in np.arange(0, 180, 22.5):
            d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            xw, yw = abs(d) * 10
            cx, cy = np.meshgrid(
                np.arange(np.ceil(max(lo - 5, 21)) + xw, hi - 3 - xw, 1),
                np.arange(np.ceil(eye[:, 1].max()) + 2 + yw, mouth - yw, 1),
            )
            if cx.size:
                whole.append((np.c_[cx.ravel() * sign, cy.ravel()], d))
    centers = np.vstack(centers)
    scene = Surface([replace(skin, p=p)])
    vertical = vstack(
        [chords(scene, skin, centers, 1, k) for k in (6, 12)], format="csr"
    )
    horizontal = vstack(
        [chords(scene, skin, centers, 0, k) for k in (7, 12, 17)], format="csr"
    )
    diagonals = vstack(
        [
            chords(scene, skin, centers, np.array([np.cos(a), np.sin(a)]), k)
            for a in np.deg2rad([-65, -45, -24, 24, 45, 65])
            for k in [8, 14]
        ],
        format="csr",
    )
    H = vstack(
        [horizontal, vertical, diagonals],
        format="csr",
    )
    margin = np.r_[
        np.full(horizontal.shape[0], 0.00135),
        np.full(vertical.shape[0], 0.0004),
        np.full(diagonals.shape[0], 0.00065),
    ]
    if not whole:
        raise ValueError("Missing complete cheek chords")
    extra = vstack([chords(scene, skin, c, d, 10) for c, d in whole])
    H = vstack([H, extra * 3], format="csr")
    margin = np.r_[margin, np.full(extra.shape[0], 0.0003) * 3]
    jaw, bc = support_rows(p, skin.f, mouth, "volume" in view)
    jaw_weight = 6 if "volume" in view else 2
    H = vstack([H, jaw * jaw_weight], format="csr")
    margin = np.r_[margin, bc * jaw_weight]
    if not horizontal.shape[0] or not vertical.shape[0]:
        raise ValueError("Missing cheek coverage")
    L += 8 * (vertical[:, free].T @ vertical)
    K = L[:, free] + diags(mass[free] / (20 * weight[free]) ** 4)
    rhs = -(L @ goal)
    p[:, 2] = goal
    p[free, 2] += spsolve(K, rhs)
    # Recompute the active inequality set, always from the same rest
    # and profile objective, without accumulating displacements.
    active = None
    for _ in range(24):
        now = H @ p[:, 2] + margin > 0
        if np.array_equal(now, active):
            break
        active = now
        B = H[active]
        constraint = 900 * (B[:, free].T @ B)
        dz = spsolve(
            K + constraint[:, free],
            rhs - constraint @ goal - 900 * (B[:, free].T @ margin[active]),
        )
        p[free, 2] = goal[free] + dz
    else:
        if not np.array_equal(H @ p[:, 2] + margin > 0, active):
            raise ValueError("Inconsistent depth constraints at the cheek and jaw")
    if not np.isfinite(p).all() or np.max(abs(p[:, 2] - support[:, 2])) > 15:
        raise ValueError("Incompatible eye, cheek or profile constraints")
    return p
