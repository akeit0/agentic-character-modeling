"""A closed pinna in an ear-local chart (toward helix, down, outward).

The ear rim, opening and transverse fold are separate guides. No camera,
image pixels or facial parameters enter the surface. Landmarks which face
each other in the first two loops share an index, not a radial scale.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from .fair import thin_plate
from .mesh import course


@dataclass
class Pinna:
    points: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    quads: np.ndarray
    samples: np.ndarray


def ramp(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def guides(spec, size):
    """Paired periodic splines. Chord lengths distribute samples around the lip."""
    pairs = np.stack((spec["outline"], spec["opening"]), axis=1)
    if pairs.ndim != 3 or pairs.shape[2] != 2 or len(pairs) < 5:
        raise ValueError("Expected paired 2D contours")
    closed = np.concatenate([pairs, pairs[:1]])
    length = np.linalg.norm(np.diff(closed, axis=0), axis=-1)
    if not (length > 0).all() or not np.isfinite(closed).all():
        raise ValueError("Invalid or repeated pinna landmark")
    arc = np.r_[0, length.mean(axis=1)].cumsum()
    spline = CubicSpline(arc / arc[-1], closed, bc_type="periodic")
    outline, aperture = spline(np.arange(size) / size).transpose(1, 0, 2)
    return outline, aperture, spline


def disk(loop, radii):
    """Fourier continuation into a cap, thinning each course toward its pole.

    Decay the high frequencies toward the pole. Slower decay than r**n keeps
    the first courses clear of the concave margin of the tragus.
    """
    freq = np.fft.fftfreq(len(loop), 1 / len(loop)).round().astype(int)
    coeff = np.fft.fft(loop, axis=0) / len(loop)
    # The lip next to a deep notch can face the mean point. Maximize the
    # narrowest inward step there, then fade out the offset quadratically.
    # The pole moves only if the minimum stride is less than half a radius.
    dx = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    inward = dx[:, ::-1] * [-1, 1]
    speed = np.linalg.norm(inward, axis=1)
    inward /= speed[:, None]
    decay = np.where(freq == 0, 0, 1 + 0.3 * (np.abs(freq) - 1))
    step = -np.fft.ifft(coeff * decay[:, None], axis=0, norm="forward").real
    room = (step * inward).sum(1)
    target = speed.sum() / (8 * np.pi)
    shift = np.zeros(2)
    if room.min() < target:
        a = np.column_stack([-inward, inward, np.ones(len(loop))])
        fit = linprog(
            [0.08, 0.08, 0.08, 0.08, -1],
            A_ub=a,
            b_ub=room,
            bounds=[(0, None)] * 4 + [(0, target)],
        )
        if not fit.success:
            raise ValueError("Cannot span this pinna boundary from a single pole")
        shift = (fit.x[:2] - fit.x[2:4]) / 2
    for radius in radii:
        n = max(6, round(len(loop) * radius)) if radius else 1
        if radius == 1:
            yield loop
            continue
        terms = coeff * (radius**decay)[:, None]
        values = np.zeros((n, 2), complex)
        np.add.at(values, freq % n, terms)
        yield np.fft.ifft(values, axis=0, norm="forward").real + shift * (1 - radius**2)


def layout(spec):
    settings = spec["layout"]
    m, bowl, rim, back = (settings[k] for k in ("segments", "bowl", "rim", "back"))
    if m < 12 or min(bowl, rim, back) < 3:
        raise ValueError("Too few samples to resolve the rim")
    outer, inner, curve = guides(spec, m)
    rings = list(disk(inner, np.linspace(0, 1, bowl + 1)))
    start = sum(map(len, rings))
    # Spend the smallest steps on the rounded edge where the chart turns.
    for a in np.linspace(0, np.pi / 2, rim + 1)[1:]:
        rings.append(inner + (outer - inner) * np.sin(a))
    end = sum(map(len, rings))
    rings.extend(disk(outer, np.r_[np.cos(np.linspace(0, np.pi / 2, back + 1)[1:-1]), 0]))
    counts = [len(row) if len(row) > 1 else 0 for row in rings]
    q, tri = course(counts, cut=False)
    xy = np.vstack(rings)
    # Prefer the short diagonal. Store adjacent triangles first, including
    # on the reflected copy, so downstream tools can recover the quads.
    prefer_short_diagonal(q, xy)
    f = paired_faces(q, tri)
    p, b, c = xy[f].transpose(1, 0, 2)
    area = np.linalg.det(np.stack([b - p, c - p], axis=1))
    outside = f.max(axis=1) < end
    if np.any(np.where(outside, area, -area) <= 0):
        raise ValueError("Crossed pinna loops. Check landmark order and the space between guides.")
    return xy, q, tri, f, start, end, curve, np.array(list(map(len, rings)))


def distance(points, loop):
    """Distance to the local segment of a densely sampled closed edge."""
    _, j = cKDTree(loop).query(points)
    q = loop[j]
    delta = points - q
    t = loop[(j + 1) % len(loop)] - loop[j - 1]
    normal = np.column_stack([t[:, 1], -t[:, 0]])
    return np.abs((delta * normal).sum(1)) / np.linalg.norm(normal, axis=1)


def section(rows, t):
    path = np.asarray(rows, float)
    at = np.clip(t, path[0, 0], path[-1, 0])
    return PchipInterpolator(path[:, 0], path[:, 1:])(at).T


def surface(spec, xy, start, end, curve):
    u, v = xy.T
    front = np.arange(len(v)) < end
    inside = np.arange(len(v)) < start
    edge, aperture = curve(np.arange(4096) / 4096).transpose(1, 0, 2)
    margin = distance(xy, edge)
    depth = distance(xy, aperture) * np.where(inside, 1, -1)
    h, half, radius, pitch = section(spec["section"], v)
    if (
        min(
            half.min(),
            radius.min(),
            *spec["root"]["reach"],
            spec["roll"]["width"],
            spec["tragus"]["width"],
            spec["fossa"]["transition"],
            spec["fossa"]["lip"],
        )
        <= 0
    ):
        raise ValueError("Pinna dimensions must be positive")
    h += np.tan(np.deg2rad(pitch)) * (u - spec["sectionOrigin"])
    # Inset the leading margin into the temple independently of the
    # posterior helix. The root controls the unseen attachment behind it.
    if "insertion" in spec:
        width, depth_at = section(spec["insertion"], v)
        if np.any(width <= 0):
            raise ValueError("Pinna insertion needs a positive span")
        distance_in = depth_at * np.maximum(0, (spec["sectionOrigin"] - u) / width) ** 2
    # An elliptical turn makes the cartilage continuous across the silhouette.
    wrap = np.sqrt(1 - np.maximum(0, 1 - margin / radius) ** 2)
    height = h - half
    seat = spec["root"]
    extent = (xy - seat["center"]) / seat["reach"]
    attachment = seat["depth"] * np.exp(-(extent**2).sum(1)) * wrap**2
    # The inner wall has its own footprint. The small shelf dies out before
    # the posterior edge so that it cannot split the lower concha in two.
    cavity = spec["fossa"]
    opening = front * ramp(-cavity["lip"], cavity["transition"], depth)
    y, strength = section(spec["fold"], u)
    roll = spec["roll"]
    signed = v - y
    fold = strength * np.exp(-(((signed - roll["offset"]) / roll["width"]) ** 2))
    lower = ramp(
        min(0, roll["offset"]) - roll["width"],
        max(0, roll["offset"]) + roll["width"],
        signed,
    )
    sink = cavity["floor"] + lower * (cavity["basin"] - cavity["floor"])
    relief = -opening * (sink - roll["rise"] * fold)
    # Trace the posterior antihelix down the bowl and its short superior
    # branch across it. Both taper in height at their ends. Keep the fork
    # continuous at the junction, and below the transverse shelf.
    if "antihelix" in spec:
        ridge = np.zeros_like(u)
        for name, along, across in (("body", v, u), ("branch", u, v)):
            path = spec["antihelix"].get(name)
            if path is None:
                continue
            nodes = np.asarray(path, float)
            if (
                nodes.ndim != 2
                or nodes.shape[1] != 4
                or len(nodes) < 3
                or not np.isfinite(nodes).all()
                or np.any(nodes[:, 3] <= 0)
                or np.any(nodes[:, 2] < 0)
                or np.any(nodes[[0, -1], 2])
            ):
                raise ValueError("Antihelix needs positive width and tapered ends")
            at, rise, width = section(nodes, along)
            ridge = np.hypot(ridge, rise * np.exp(-(((across - at) / width) ** 2)))
        relief += opening * (1 - fold) * ridge
    # A convex lip guards the anterior opening. It fades into the lobe
    # independently of the descending posterior helix.
    lip = spec["tragus"]
    center, lift = section(lip["path"], v)
    relief += wrap * lift * np.exp(-(((u - center) / lip["width"]) ** 2))
    if np.any((2 * half * wrap + relief + attachment < 0) & front):
        raise ValueError("Ear cavity cuts through the back")
    height += np.where(front, half * wrap + relief, -half * wrap - attachment)
    local = np.c_[xy, height]
    if "insertion" in spec:
        # Cut the attachment across the temple in the sculpting pose.
        # Retain that angle when trying rigid placements of the same ear.
        yaw = np.deg2rad(spec.get("insertionYaw", spec["placement"]["yaw"]))
        if not np.isfinite(yaw):
            raise ValueError("Invalid attachment direction")
        local -= distance_in[:, None] * [np.cos(yaw), 0, np.sin(yaw)]
    return local, (front, wrap, depth, lower, fold, signed, strength)


def pigment(spec, fields, local, faces):
    """Color the raised cartilage and the recessed walls from their actual surface."""
    front, wrap, depth, lower, fold, signed, strength = fields
    tones = {k: np.array(list(bytes.fromhex(value)), float) for k, value in spec["color"].items()}
    a, b, c = local[faces].transpose(1, 0, 2)
    normals = np.zeros_like(local)
    np.add.at(normals, faces, np.cross(b - a, c - a)[:, None, :])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Upper and anterior walls turn down and back into the opening.
    turn = normals @ np.array([0.54, 0.84, 0])
    wall = np.clip(0.07 + turn, 0.0, 1.0)
    ledge = np.clip(-turn, 0, 1.0)

    def mix(a, b, t):
        return a + (b - a) * t[:, None]

    skin = mix(tones["underside"], tones["skin"], (1 + np.where(front, wrap, -wrap)) / 2)
    detail = spec.get("reliefTint", 0.0)
    if not 0 <= detail <= 1:
        raise ValueError("Invalid relief tint")
    outline = 0.68 - 0.098 * detail
    concha = mix(tones["upper"], tones["bowl"], lower)
    concha = mix(concha, tones["skin"], ledge * (0.16 + lower * 0.44))
    concha = mix(concha, tones["crease"], wall * (0.38 - lower * 0.16))
    concha = mix(
        concha,
        tones["crease"],
        strength * np.exp(-((signed / spec["roll"]["width"]) ** 2)) * outline,
    )
    concha = mix(concha, tones["fold"], fold * 0.95)
    if detail:
        # Read the smoothed high-resolution surface. A convex branch of
        # cartilage catches light, a recessed facet retains the bowl tone.
        # Scale by ear height so units and delivery resolution do not matter.
        from .fair import operators

        laplace, mass = operators(local, faces)
        bend = ((laplace @ local) * normals).sum(1) * np.ptp(local[:, 1]) / mass
        crown = detail * ramp(0.21, 10.7, bend)
        recess = detail * ramp(1.1, 13.7, -bend)
        concha = mix(concha, tones["crease"], 0.188 * recess)
        concha = mix(concha, tones["skin"], 0.805 * detail * ramp(-2.7, 11.0, bend))
        skin = mix(skin, tones["skin"], front * 0.48 * crown)
        skin = mix(skin, tones["bowl"], front * 0.4 * recess)
    depth = depth / spec["fossa"]["lip"]
    color = mix(skin, concha, front * ramp(-0.32, 2.4, depth))
    return mix(
        color,
        tones["crease"],
        front * np.exp(-(((depth - 0.136) / 0.736) ** 2)) * outline,
    )


def orientation(pose):
    """Turn from the temple, then tip the upper helix toward the face."""
    yaw, pitch = np.radians([pose["yaw"], pose.get("pitch", 0.0)])
    if not np.isfinite([yaw, pitch]).all():
        raise ValueError("Invalid ear orientation")
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) @ np.array(
        [[1, 0, 0], [0, a, -b], [0, b, a]]
    )


def sculpt(spec, side=1):
    """Build a single oriented shell. Coordinates use the Y-down authoring convention."""
    xy, q, tri, physical, start, end, curve, samples = layout(spec)
    local, fields = surface(spec, xy, start, end, curve)
    local = thin_plate(local, physical, np.full(len(xy), spec["smooth"]))
    if not np.isfinite(local).all():
        raise ValueError("Invalid pinna surface")
    pose = spec["placement"]
    if side not in (-1, 1) or pose["scale"] <= 0:
        raise ValueError("Invalid ear placement")
    basis = orientation(pose)
    points = (pose["origin"] + pose["scale"] * (local * [pose.get("span", 1.0), 1, 1]) @ basis) * [
        side,
        1,
        1,
    ]
    if side > 0:
        q, tri = q[:, [0, 3, 2, 1]], tri[:, ::-1]
        physical_out = paired_faces(q, tri)
    else:
        physical_out = physical
    return Pinna(points, physical_out, pigment(spec, fields, local, physical), q, samples)


def paired_faces(q, tri):
    return np.vstack([q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), tri])


def prefer_short_diagonal(q, points):
    """Keep a single edit quad for each pair, turning the shared edge if shorter."""
    diag = np.linalg.norm(points[q[:, :2]] - points[q[:, 2:]], axis=2)
    alternate = diag[:, 1] < diag[:, 0]
    q[alternate] = np.roll(q[alternate], -1, axis=1)


def ears(model, settings):
    from .mesh import Mesh, mirror

    settings["layout"] = (
        {"segments": 48, "bowl": 9, "rim": 6, "back": 8}
        if model.high
        else {"segments": 20, "bowl": 4, "rim": 3, "back": 4}
    )
    shell = sculpt(settings)
    mesh = Mesh(shell.points, shell.faces, shell.colors, pairs=len(shell.quads))
    model.add("Ears", [mesh, mirror(mesh)])
