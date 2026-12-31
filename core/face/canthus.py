"""Extend the upper liner at its own boundary, away from the moving slit."""

from itertools import combinations

import numpy as np

from ..mesh import Mesh, blend, split
from .ocular import displaced
from .silhouette import Surface
from .topology import restore


def measure(obs):
    """Both tips describe strokes relative to a corner, not two socket depths."""
    eye = obs["features"]["eye"]
    if "wing" not in eye:
        return None
    front, side = obs["front"], obs["side"]
    ink = (np.array(eye["pigment"]) - front["origin"]) / front["scale"]
    width, drop = (np.array(eye["wing"]) - eye["outer"]) / front["scale"]
    setback, other = (np.array(eye["wingSide"]) - eye["cornerDepth"]) / side["scale"]
    if width <= 0 or np.any(np.diff(ink[:, 0]) <= 0):
        raise ValueError("Expected a lateral flick and ordered pigment in features.eye")
    return ink, np.array([width, (drop + other) / 2, -setback])


def bend(root, end, ink):
    """Fit curvature in the drawing. Constrain every posed rail to turn outward.

    The projected Jacobian of a ruled fan divided by (1-t) is linear in
    (1-2t). Test both extrema. The tip is the only allowed singularity.
    """
    a = root[0, 0]
    span = end[0] - a[0]
    u = (ink[:, 0] - a[0]) / span
    use = (u > 0) & (u < 1)
    y = ink[use, 1] - a[1] - u[use] * (end[1] - a[1])
    height = root[:, -1, 1] - root[:, 0, 1]
    f = height[0] * u[use] * (1 - u[use])
    ideal = (y @ f) / max(f @ f, 1e-9)
    x, y = np.moveaxis(root[:, :-1, :2], -1, 0)
    dx, dy = np.moveaxis(np.diff(root[:, :, :2], axis=1), -1, 0)
    det = dy * (end[0] - x) - dx * (end[1] - y)
    if np.min(det) <= 0:
        raise ValueError("Wing crosses posed upper lid. Check outer, wing and pigment marks")
    # Keep the lower edge straight. Each upper rail has a different
    # ordinate. Intersect the two endpoint half-spaces over all poses.
    lever = dx * (root[:, -1:, 1] - y)
    slopes = np.stack([-lever, lever - dy * (end[0] - x)])
    bounds = det / np.maximum(abs(slopes), 1e-8)
    lo = np.min(bounds, where=slopes > 0, initial=1.0)
    hi = np.min(bounds, where=slopes < 0, initial=1.0)
    return np.clip(ideal, -0.9 * lo, 0.9 * hi)


def drape(surfaces, points, q, tri, fixed, gap):
    """One shared displacement per station. Test both possible diagonals."""
    from scipy.optimize import LinearConstraint, minimize

    n = points.shape[2]
    eye = np.eye(n)
    edges = np.vstack(
        [rows[:, [a, b]] for rows in (q, tri) for a, b in combinations(range(rows.shape[1]), 2)]
    )
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    B = np.vstack([eye, (eye[a] + eye[b]) / 2, eye[q].mean(1), eye[tri].mean(1)])
    x, y, z = np.moveaxis(B @ points, -1, 0)
    floor = np.array([f.hit(xx, yy) for f, xx, yy in zip(surfaces, x, y, strict=True)])
    need = np.nan_to_num(floor - z, nan=-np.inf).max(axis=(0, 1))
    # The buried part of the original lid is immutable. Blend the clearance
    # budget in from there to the free edge, even on a very short flick.
    steps = B[:, fixed:]
    use = steps.sum(1) > 0
    visible = use & np.isfinite(need)
    G = steps[visible]
    d = need[visible] + gap * G.sum(1)
    # An endpoint beyond the temporal silhouette has no surface below it.
    if np.any(d > 0):
        result = minimize(
            lambda v: (v @ v, 2 * v),
            np.maximum(0, need[fixed:n] + gap),
            jac=True,
            constraints=LinearConstraint(G, d, np.inf),
            method="SLSQP",
        )
        if not result.success:
            raise ValueError("No feasible lash clearance")
        points[:, :, fixed:, 2] += result.x
        need[visible] -= G @ result.x

    def least(mask):
        hit = need[mask & np.isfinite(need)]
        return float(-hit.max()) if hit.size else None

    return {
        "seam": least(~use),
        "minimum": least(use),
        "samples": len(need),
    }


def panel(roots, tip, k, n, colors, tone):
    """Reduce the number of parallel rails as the brush narrows."""
    from .loops import course

    cols = roots.shape[2]
    counts = [cols - 1]
    rows = [roots]
    rgb = [colors]
    for t in np.arange(1, n) / n:
        count = max(1, round((cols - 1) * (1 - t) * (1 - k * t)))
        count = min(counts[-1], count)
        counts.append(count)
        u = np.linspace(0, cols - 1, count + 1)
        i = np.minimum(u.astype(int), cols - 2)
        a = blend(roots[:, :, i], roots[:, :, i + 1], u - i)
        b = blend(a, tip, t)
        b[..., 1] += (a[..., -1:, 1] - a[..., 1]) * k * t * (1 - t)
        rows.append(b)
        rgb.append(blend(blend(colors[:, i], colors[:, i + 1], u - i), tone, t))
    rows.append(np.broadcast_to(tip, (*roots.shape[:2], 1, 3)))
    rgb.append(np.broadcast_to(tone, (2, 1, 3)))
    q, tri = course([*counts, 0])
    return np.concatenate(rows, axis=2), np.hstack(rgb)[:, cols:], q, tri


def wing(meshes, parents, obs, style, pitch):
    """Grow a single welded fan on each lid, jointly over all blink poses."""
    liner = meshes["Kohl"]
    boundaries = np.asarray(liner.attrs.pop("lashBoundary"))
    target = measure(obs)
    if target is None:
        return {}
    ink, delta = target
    names = ["", *liner.morph]
    weights = [{k: 1, **parents.get(k, {})} for k in names]
    poses = np.array([displaced(liner, w)[0] for w in weights])
    # The anatomical corner is shared by both banks of the first ring.
    corner = liner.p[len(boundaries[0]) - 1]
    end = corner + delta
    if end[0] <= liner.p[boundaries[0, -1], 0]:
        # The margin already covers such a short stroke.
        return {"target": end, "covered": True}

    # Find the closest visible point to the matched front and profile marks.
    # A point drawn inside the temple must come forward or move sideways.
    # Both sides share the envelope. Both resolutions use this same construction.
    surfaces = [Surface([Mesh(*displaced(meshes["Skin"], w), None)]) for w in weights]
    allowance = 0.5 / obs["front"]["scale"]
    xs = np.arange(end[0], end[0] + delta[0], allowance / 2)
    h = np.fmax.reduce([f.hit(s * xs, end[1]) for f in surfaces for s in [1, -1]])
    z = np.fmax(h + allowance, end[2])
    i = np.argmin((xs - end[0]) ** 2 + (z - end[2]) ** 2)
    tip = np.array([xs[i], end[1], z[i]])
    seam = liner.p[boundaries[0]]
    # Start at the first upper pigment mark beyond the socket.
    outer = ink[ink[:, 0] > corner[0], 1]
    y = outer[0] if len(outer) else end[1]
    start = int(np.argmin(abs(seam[:-1, 1] - y) + np.maximum(0, corner[0] - seam[:-1, 0])))
    ids = boundaries[:, start:]
    sign = np.array([[1, 1, 1], [-1, 1, 1]])
    roots = poses[:, ids] * sign[:, None, :]
    k = bend(roots.reshape(-1, ids.shape[1], 3), tip, ink)
    n = max(2, int(np.ceil(np.linalg.norm(tip - seam[-1]) / pitch)))
    cols = ids.shape[1]
    points, color, quad, tri = panel(roots, tip, k, n, liner.rgb[ids], style["lineEnd"])
    points *= sign[:, None, :]
    clearance = drape(surfaces, points, quad, tri, cols, allowance)
    add = points[:, :, cols:]
    q, tr = [], []
    for j, root in enumerate(ids):
        ix = np.r_[root, len(liner.p) + j * add.shape[2] + np.arange(add.shape[2])]
        panels, pole = ix[quad], ix[tri]
        # Reverse the common edge and preserve the source winding.
        if np.any((liner.f == root[1]) & (np.roll(liner.f, -1, 1) == root[0])):
            panels, pole = panels[:, ::-1], pole[:, ::-1]
        q.append(panels)
        tr.append(pole)
    liner.rgb = np.vstack([liner.rgb, color.reshape(-1, 3)])
    add = add.reshape(len(poses), -1, 3)
    liner.p = np.vstack([liner.p, add[0]])
    for i, key in enumerate(names[1:], 1):
        d = add[i] - add[0]
        for name, w in parents.get(key, {}).items():
            d -= w * liner.morph[name][-len(d) :]
        liner.morph[key] = np.vstack([liner.morph[key], d])
    q = np.vstack(q)
    faces = split(
        liner.p,
        q,
        [np.vstack([p - poses[0], a - add[0]]) for p, a in zip(poses[1:], add[1:], strict=True)],
    )
    cut = len(liner.quads) * 2
    liner.f = np.vstack([liner.f[:cut], faces, liner.f[cut:], *tr])
    liner.quads = np.vstack([liner.quads, restore(faces, q)])
    liner.n = None
    return {
        "target": end,
        "placed": points[0, 0, -1],
        "clearance": clearance,
        "curvature": float(k),
        "edges": cols - 1,
        "stations": n,
    }
