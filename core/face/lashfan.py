"""Flared sections for a curved lash following the moving eyelid."""

import numpy as np


def fan(edge, side, stroke, rows, sides):
    """Root x, footprint, lateral run, signed drop, forward curl and bend."""
    root, width, run, drop, depth, bend = stroke
    if width <= 0 or depth <= 0 or rows < 3 or sides < 3:
        raise ValueError("A fan needs positive width, depth and a closed section")
    phase = np.arange(sides)[None, :] * (2 * np.pi / sides)
    # Keep radii appreciable until the final, shared tip.
    t = np.linspace(0, 1, rows)[:, None]
    g = 1 - (1 - t) ** 2.04
    a = 1 - g
    r = 0.5 * width * (0.41 * a**5 + 0.254 * a**1.38 + 0.042 * a**0.69) + 0.093
    drift = run * g * (1 + bend * a)
    # Section perpendicular to the sweep in the local chart.
    length = np.hypot(drop, depth)
    tangent = run * (1 + bend * (1 - 2 * g))
    travel = np.hypot(tangent, length)
    span = r * (0.28 + 0.72 * length / travel)
    lift = span * np.sin(phase)
    x = root + drift + length * lift / travel
    h = g - tangent * lift / (length * travel)
    minor = np.minimum(0.79, 0.18 * width)
    flat = np.minimum(span, 0.08 + minor * a**0.71) * np.cos(phase) / length
    # Use the secant through the footprint. Bending each section around
    # the corner independently can fold the inside of the root on a blink.
    u = side * edge[:, 0]

    def plane(v):
        lo, origin, hi = np.interp(root + width * np.array([-0.41, 0, 0.41]), u, v)
        return origin + (hi - lo) * (x - root) / (0.82 * width)

    y = plane(edge[:, 1]) + drop * h + depth * flat
    z = plane(edge[:, 2]) + depth * h - drop * flat
    grid = np.stack([side * x, y, z], axis=-1)
    # A single centre at either end. The tip replaces the last ring.
    points = np.vstack([grid[0].mean(0), grid[:-1].reshape(-1, 3), grid[-1].mean(0)])
    counts = [0, *([sides] * (rows - 1)), 0]
    travel = np.repeat(np.r_[0, g[:, 0]], np.maximum(counts, 1))
    return points, travel, counts


def blade(edge, side, root, section, blink, rows, sides):
    """Sweep a tapered blade on a measured cubic. Carry its root on the lid."""
    from ..mesh import unit

    points = np.asarray(section["path"])
    points = points - points[0]
    # Closing rotates the flared points towards the viewer. Keep a
    # continuous root and preserve the order of the control polygon.
    theta = 0.60 * blink
    co, si = np.cos(theta), np.sin(theta)
    points[:, 1:] = points[:, 1:] @ np.array([[co, -si], [si, co]])
    t = np.linspace(0.0, 1.0, rows)[:, None]
    s = 1.0 - t
    curve = 3 * s**2 * t * points[1] + 3 * s * t**2 * points[2] + t**3 * points[3]
    u = side * edge[:, 0]
    origin = [root, np.interp(root, u, edge[:, 1]), np.interp(root, u, edge[:, 2])]
    center = origin + curve
    a, b, c = np.diff(points, axis=0)
    tangent = unit(s * s * a + 2 * s * t * b + t * t * c)
    across = unit(np.cross(tangent, [0.0, 0.0, 1.0]))
    along = unit(np.cross(tangent, across))
    phase = np.arange(sides) * 2 * np.pi / sides
    radius = section["breadth"] * 0.5 * (0.80 * s**1.13 + 0.20 * s**2.2)
    grid = center[:, None, :] + radius[:, :, None] * (
        across[:, None, :] * np.cos(phase)[None, :, None]
        + along[:, None, :] * np.sin(phase)[None, :, None] * 0.34
    )
    pos = np.vstack([center[0], grid[:-1].reshape(-1, 3), center[-1]])
    sizes = [0, *([sides] * (rows - 1)), 0]
    travel = np.repeat(np.r_[0, t[:, 0]], np.maximum(sizes, 1))
    return pos * [side, 1, 1], travel, sizes


def lift(meshes, parents, scale, yaw=4.0, slack=0.94):
    """Give sweeping lashes one fair curl around the finished outer orbit.

    Intersect a ray through each sample with the posed skin. A single quadratic
    in rest distance follows the most restrictive pose. Its root stays on the
    animated lid and left and right share parameters.
    """
    from scipy.optimize import least_squares

    from ..mesh import Mesh, smooth
    from .ocular import displaced
    from .shapes import labels
    from .silhouette import Surface

    lash = meshes["Lashes"]
    label = labels(lash)
    count = (label.max() + 1) // 2
    gain = np.zeros(len(lash.p))
    side = np.sign(lash.p[:, 0])
    a = np.deg2rad(yaw)
    normal = np.c_[side * np.sin(a), side * 0, np.full(len(side), np.cos(a))]
    stride = np.array([np.cos(a), 0, -np.sin(a)])
    need = np.full(len(side), -np.inf)
    poses = ["", *[k for k in lash.morph if k != "LaughArc"]]
    for key in poses:
        w = {key: 1, **parents.get(key, {})}
        eye = Surface([Mesh(*displaced(meshes["Skin"], w), None)])
        points = displaced(lash, w)[0]
        for direction in [-1, 1]:
            use = side == direction
            q = points[use] * [direction, 1, 1]
            support = eye.hit(direction * (q @ stride), q[:, 1], direction * yaw)
            gap = support - np.sum(points[use] * normal[use], axis=1)
            need[use] = np.maximum(need[use], np.nan_to_num(gap, nan=-np.inf))

    report = []
    for i in range(count):
        one = abs(lash.p[label == i, 0])
        span = one[-1] - one[0]
        if span < 6 * scale:
            continue
        ids = np.where(label % count == i)[0]
        t = np.clip((abs(lash.p[ids, 0]) - one[0]) / span, 0, 1)
        # A short buried root is intentional. Keep a full thickness of
        # daylight only on approach to the free end.
        right = np.maximum(-20 * scale, need[ids]) + slack * scale
        along = smooth(0.16, 0.71, t)
        M = np.c_[2 * t * (1 - t), t * t]

        def cost(x, M, along, right):
            d = M @ x
            return np.r_[along * np.maximum(0, right - d), 0.058 * d, 0.38 * (x[1] - 2 * x[0])]

        r = least_squares(cost, [0.12 * span, 0.2 * span], args=(M, along, right), bounds=(0, span))
        if not r.success:
            raise ValueError("Unstable lash contact")
        gain[ids] = M @ r.x
        tip = ids[(t >= 0.999) & np.isfinite(need[ids])]
        report.append(
            {
                "id": i,
                "travel": float(r.x[-1]),
                "before": float(need[tip].max()) if tip.size else None,
                "after": float((need[tip] - gain[tip]).max()) if tip.size else None,
            }
        )
    lash.p += normal * gain[:, None]
    lash.n = None
    return report
