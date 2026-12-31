"""Solve in calibrated drawing units. Source edges are re-intersected on each fit."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from core.mesh import smooth


def table(raw):
    t = np.asarray(raw, float)
    if (
        t.ndim != 2
        or t.shape[1] != 2
        or len(t) < 2
        or np.any(np.diff(t[:, 0]) <= 0)
        or not np.isfinite(t).all()
    ):
        raise ValueError("Provide increasing [station, silhouette] pairs")
    return t


def curve(x, y):
    line = PchipInterpolator(x, y)
    return lambda v: line(np.clip(v, x[0], x[-1]))


def cross(p, f, axis, levels, mask=None):
    if mask is not None:
        f = f[np.all(mask[f], axis=1)]
    e = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), axis=0)
    a, b = p[e].transpose(1, 0, 2)
    for h in levels:
        ok = (a[:, axis] < h) != (b[:, axis] < h)
        t = (h - a[ok, axis]) / (b[ok, axis] - a[ok, axis])
        yield a[ok] + t[:, None] * (b[ok] - a[ok])


def profile(p, f, key, levels, mask=None):
    horizontal = key in ("jaw", "shoulder")
    axis = 0 if horizontal else 1
    result = []
    for q in cross(p, f, axis, levels, mask):
        if key == "jaw":
            v = q[(q[:, 2] > 72) & (q[:, 1] < 432), 1]
        elif key == "shoulder":
            v = -q[:, 1]
        elif key in ("nose", "chest"):
            v = q[:, 2]
        elif key == "back":
            v = -q[:, 2]
        else:
            v = abs(q[:, 0])
        if not len(v):
            raise ValueError(f"Silhouette {key} outside mesh at {levels[len(result)]}")
        result.append(float(v.max()) * (-1 if key == "shoulder" else 1))
    return np.array(result)


def delta(p, f, name, guides, mask=None):
    x, goal = table(guides).T
    actual = profile(p, f, name, x, mask)
    return curve(x, goal - actual)


def facial_field(skin, plan, skin_mouth, arcs=None):
    # Project the neutral mandible and nasal support curves. Residuals
    # extend smoothly into the face, decaying before the orbit and the throat.
    arc = arcs and "jaw" in arcs
    data = {
        k: delta(skin.p, skin.f, k, plan[k])
        for k in ("jaw", "nose")
        if k in plan and not (k == "jaw" and arc)
    }
    neck = plan.get("neckRadius", 42.44) / 42.44
    chin = max(plan.get("jaw", [[0, 418]])[0][1], 404)

    def field(p):
        x, y, z = p.T
        q = p.copy()
        if "jaw" in data:
            low = data["jaw"](abs(x))
            side = smooth(32, 94, abs(x))
            extent = np.maximum(42, 2.4 * abs(low))
            start = chin - 5 - 75 * side - extent
            q[:, 1] += low * smooth(start, start + extent, y) * smooth(35, 87, z)
        if "nose" in data:
            # The oral cavity moves rigidly inside the contact zone. A nasal
            # correction must never enter the lid which covers the iris.
            jaw_z = data["nose"](np.array([skin_mouth]))[0]
            # One depth at each height extends across the mandible. Blending
            # the nasal profile to zero at the chin centre creates a saddle.
            nose = data["nose"](y)
            nasal = smooth(235, 294, y) * (1 - smooth(9, 40, abs(x)))
            mandible = smooth(318, skin_mouth - 12, y)
            depth = jaw_z + (nose - jaw_z) * smooth(skin_mouth + 14, skin_mouth + 52, y)
            weight = smooth(8, 108, z) * smooth(442, 408, y)
            # The mouth and teeth share the same rigid displacement.
            q[:, 2] += weight * ((1 - mandible) * nasal * nose + mandible * depth)
        q[:, 0] += x * (neck - 1) * smooth(360, 433, y) * (1 - smooth(65, 102, z))
        return q

    return field


def seal_field(contact, offsets):
    """Register the neutral seam on both lips and keep the rigid arch free."""
    from core.face.skindisk import loops

    seam = max([contact.p[q] for q in loops(contact.f)], key=lambda q: q[:, 2].mean())
    x, ids = np.unique(seam[:, 0].round(5), return_index=True)
    y = seam[ids, 1]
    c = y[np.argmin(abs(x))]
    left, right = offsets
    width = min(-x[0], x[-1])
    if not np.isfinite(offsets).all() or max(abs(left), abs(right)) > 0.25 * width:
        raise ValueError("Recheck neutral corner heights and expression")
    target = np.where(x < 0, left * (x / x[0]) ** 2, right * (x / x[-1]) ** 2)
    # Continue beyond the commissures before releasing towards the cheeks.
    d = c + target - y
    return curve(
        np.r_[x[0] - 24, x[0] - 4, x, x[-1] + 4, x[-1] + 24],
        np.r_[0, d[0], d, d[-1], 0],
    )


def register_neck(skin, visibility):
    """Measure the exposed column. Carry its width through the join."""
    rows = np.array(visibility["neckColumn"])
    scale = visibility["scale"]
    x0, y0 = visibility["origin"]
    y = (rows[:, 0] - y0) / scale
    x, h, z = skin.p.T
    if len(rows) < 2 or np.any(np.diff(y) <= 0) or y[-1] >= max(h):
        raise ValueError("Invalid visible interval above neck ring")
    edge = np.array(
        [[q[:, 0].min(), q[:, 0].max()] for q in cross(skin.p, skin.f, 1, y)]
    )
    delta = np.median((rows[:, 1:] - x0) / scale - edge, axis=0)
    width = np.median(np.diff(edge, axis=1))
    if abs(delta).max() > width * 0.08:
        raise ValueError("Recheck cervical registration and jaw occlusion")
    amount = smooth(y[0] - 0.34 * width, y[0], h)
    amount *= smooth(84, 55, z)
    x += amount * (delta.mean() + x * np.diff(delta)[0] / width)
    skin.n = None


def arm_set(p, f):
    # The two arm chains are identified by connectivity below the axilla.
    below = p[:, 1] > 694
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    e = e[below[e].all(1)]
    _, id = connected_components(
        coo_matrix((np.ones(len(e)), e.T), shape=(len(p),) * 2), directed=False
    )
    return np.isin(id, id[[np.argmin(p[:, 0]), np.argmax(p[:, 0])]])


def pose_body(p, f, plan, arcs=None):
    arcs = arcs or {}
    fields = {"armTurn", "torso", "chest", "arm", "shoulder"}
    if not (fields & plan.keys() or {"left", "right"} & arcs.keys()):
        return arm_set(p, f)
    from .body_surface import solve

    posed, chain = solve(p, f, plan, arcs)
    p[:] = posed
    return chain


def legacy_body(p, f, plan, arcs=None):
    """Replay pre-registration fits for attribution in body_review only."""
    chain = arm_set(p, f)
    if not plan and not arcs:
        return chain
    arcs = arcs or {}
    use_arcs = bool({"left", "right"} & arcs.keys())
    fallback = np.where(p[:, 0] > 0, "right" not in arcs, "left" not in arcs)
    x, y, z = p.T.copy()
    a = abs(x)
    side = np.sign(x)
    # Transport weights over the actual shoulder topology. A height test
    # alone creates a hard belt exactly where arm and trunk separate.
    from scipy.sparse.csgraph import dijkstra

    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), axis=0)
    lengths = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(p),) * 2).tocsr()

    def distance(seeds):
        return dijkstra(
            graph, directed=False, indices=np.flatnonzero(seeds), min_only=True
        )

    arm_distance = distance(chain | ((a > 206) & (y > 562) & (y < 691)))
    core_distance = distance((a < 96) | ((y > 694) & ~chain) | (y < 490))
    cuff = smooth(0, 1, core_distance / np.maximum(1e-8, arm_distance + core_distance))
    chain = cuff > 0.64
    torso = 1 - cuff
    if "armTurn" in plan:
        # Rotate before fitting landmarks, keeping the lengths of the arms.
        theta = np.deg2rad(plan["armTurn"]) * cuff
        ox, oy = plan["shoulderPivot"]
        u, v = a - ox, y - oy
        p[:, 0] = side * (ox + np.cos(theta) * u - np.sin(theta) * v)
        p[:, 1] = oy + np.sin(theta) * u + np.cos(theta) * v
    if "torso" in plan:
        levels, width = table(plan["torso"]).T
        base = profile(p, f, "torso", levels, ~chain)
        k = curve(levels, width / base)
        p[:, 0] *= 1 + (k(p[:, 1]) - 1) * torso * smooth(570, 683, y) * (
            1 - smooth(855, 1075, y)
        )
    if "shoulder" in plan and fallback.any():
        d = delta(p, f, "shoulder", plan["shoulder"])
        p[:, 1] += (
            fallback * d(abs(p[:, 0])) * smooth(474, 516, y) * (1 - smooth(554, 706, y))
        )
    if "chest" in plan:
        d = delta(p, f, "chest", plan["chest"], ~chain)
        p[:, 2] += (
            d(p[:, 1])
            * smooth(15, 93, z)
            * smooth(480, 604, p[:, 1])
            * (1 - smooth(807, 988, y))
            * torso
        )
    if "arm" in plan and fallback.any():
        d = delta(p, f, "arm", plan["arm"])
        p[:, 0] += (
            fallback
            * side
            * d(p[:, 1])
            * cuff
            * smooth(491, 580, y)
            * (1 - smooth(842, 1130, y))
        )
    if use_arcs:
        from .section_fit import pose_shoulders

        pose_shoulders(p, f, arcs, cuff)
    return chain
