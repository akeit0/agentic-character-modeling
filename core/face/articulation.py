"""A common rigid excursion for the lower arch and the chin, in authoring axes."""

from dataclasses import dataclass

import numpy as np

from ..fair import smooth_z, thin_plate
from ..mesh import smooth


class Excursion:
    """A sagittal rotation with a sliding centre.

    Solve the angle from a prescribed vertical incisor displacement.
    Points with y below the joint move back during opening, while the
    joint itself slides forward. Positive y points down in this chart.
    """

    def __init__(self, spec, distance):
        self.origin = np.array(spec["joint"], float)
        self.slide = distance * np.asarray(spec["slide"])
        y, z = np.asarray(spec["incisor"]) - self.origin
        r = np.hypot(y, z)
        level = y + distance - self.slide[0]
        if z <= 0 or abs(level) >= r:
            raise ValueError("Incisor travel is outside the jaw arc")
        self.angle = np.arcsin(level / r) - np.arcsin(y / r)
        a, b = np.cos(self.angle), np.sin(self.angle)
        self.rotation = np.array([[a, -b], [b, a]])

    def __call__(self, p):
        q = np.array(p, dtype=float, copy=True)
        q[..., 1:] = (q[..., 1:] - self.origin) @ self.rotation + self.origin + self.slide
        return q


@dataclass(frozen=True)
class Opening:
    """Controls common to a traced or a parameterised mouth."""

    lips: np.ndarray | None
    reach: float
    mandible: dict
    travel: dict

    @classmethod
    def read(cls, chart):
        if isinstance(chart, cls):
            return chart
        spec = chart.cfg["mouth"]
        return cls(
            getattr(chart, "lips", None),
            chart.reach,
            spec["mandible"],
            {k: v[4] * chart.reach for k, v in spec["keys"].items()},
        )

    def swing(self, key):
        return Excursion(self.mandible, self.travel[key])


def travel(chart, key):
    return Opening.read(chart).travel[key]


def lower_face(chart, m):
    spec = chart.cfg["mouth"]
    cfg = spec["mandible"]
    x, y, z = m.p.T
    radius, offset = cfg["lateral"]
    front = z + offset * (np.hypot(x, radius) - radius)
    start, end, slope = cfg["cheek"]
    weight = smooth(start, end, y + slope * (cfg["incisor"][1] - z))
    share = smooth(*cfg["under"], front) * smooth(*cfg["neck"], y)
    depth = smooth(*cfg["return"], front)
    sub = cfg["submental"]
    width = (
        smooth(*sub["upper"], y)
        * smooth(*sub["lower"], y)
        * smooth(*sub["anterior"], z)
        * smooth(*sub["posterior"], z)
    )
    # Give the lower lip its share of the same excursion as the incisors.
    # The angular coordinate is continuous through the lip corners, while
    # material rows above the slit stay on the maxilla.
    end = chart.lipY
    front_rows = chart.rows[:, None]
    t = np.minimum(1, np.abs(chart.s) * chart.lipW / chart.reach)
    for k in spec["keys"]:
        if k == "rest":
            continue
        distance = travel(chart, k)
        move = (Excursion(cfg, distance)(m.p) - m.p) * share[:, None]
        move[:, 2] *= depth
        fall = (1 - t ** spec["keys"][k][5]) ** (1 - 0.44 * spec.get("rounding", {}).get(k, 0))
        rows = np.arange(len(front_rows))[:, None] > chart.mrow
        # Diffuse the sharp corner falloff as the rows leave the lip.
        # An entire column tied to the mouth corner cuts across the chin.
        spread = smooth(end, end + chart.reach, front_rows)
        chin = smooth(0.81, 0.31, abs(chart.s))
        pull = ((1 - spread) * fall + spread * chin) * chart.face * rows
        carry = np.zeros(len(m.p))
        carry[: len(chart.active)] = pull.reshape(-1)[chart.active]
        influence = weight + carry * (1 - weight)
        p = m.p + (1 - weight[:, None]) * m.morph[k] + influence[:, None] * move
        span = sub["radius"] * np.sqrt(abs(distance) / chart.reach)
        m.morph[k] = thin_plate(p, m.f, width * span) - m.p


def arc_profile(chart):
    """Cosine/sine of each absolute rotation. The endpoints are rigid."""
    drive = Opening.read(chart)
    entries = {}
    for k in drive.travel:
        if k != "rest":
            theta = drive.swing(k).angle
            entries[k] = [float(np.cos(theta)), float(np.sin(theta))]
    return {
        "target": "JawArc",
        "turns": entries,
        "amplitude": max(1e-8, max(1 - c for c, _ in entries.values())),
    }


def align_arch(chart, teeth, lower):
    # Blendshape interpolation would trace a chord of the unit circle.
    # Add one isotropic basis in the sagittal plane about the *incisor*.
    # This keeps its linear position while preserving all tooth lengths.
    arc = arc_profile(chart)
    delta = np.zeros_like(teeth.p)
    p = teeth.p[lower, 1:]
    pivot = Opening.read(chart).mandible["incisor"]
    delta[lower, 1:] = arc["amplitude"] * (p - pivot)
    teeth.morph[arc["target"]] = delta


def smile_positions(p, source, mouth):
    """Estimate a common stationary bite from several frontal drawings.

    Each lift is measured relative to the neutral gap under the nose.
    The upper incisor cannot follow the drawing up and down.
    """
    nose = p[p[:, 2].argmax()]
    exposure = {k: v["exposure"] for k, v in source.items() if "exposure" in v}
    if not exposure:
        return {}, None
    lift = {k: nose[1] + (mouth[1] - nose[1]) * source[k]["upperFraction"] for k in exposure}
    tooth = np.mean([y + exposure[k] for k, y in lift.items()])
    y = {k: 0.5 * (lift[k] + tooth - v) for k, v in exposure.items()}
    return y, tooth


def retract(skin, q, drive, center, rim, shift):
    """Move both margins with the surrounding skin, while preserving their separation."""
    r = drive.reach
    x, y, z = skin.p.T
    span = np.ptp(rim[0, :, 0])
    taper = (1 - 0.90 * smooth(0, span * 0.51, abs(x))) * smooth(span * 0.9, span * 0.5, abs(x))
    mask = smooth(center[2] - 4 * r, center[2] - 2 * r, z)
    mask *= smooth(center[1] - 2 * r, center[1], y)
    mask *= smooth(center[1] + 3.3 * r, center[1] + 0.6 * r, y)
    q[:, 2] += shift * mask * taper
    w = (
        0.83
        * r
        * smooth(3.58 * r, 1.30 * r, abs(x))
        * smooth(center[1] - r * 1.88, center[1] - r * 0.30, y)
        * smooth(center[1] + r * 1.64, center[1] + r * 0.25, y)
        * smooth(center[2] - 3.1 * r, center[2] - 1.3 * r, z)
    )
    w[drive.lips[:, len(drive.lips[0]) // 2]] = 0
    q[:] = smooth_z(q, skin.f, w, paired=True)


def seat_mandible(skin, chart, frame, acting):
    """Register the hinge and both incisor arches in the *finished* head.

    Transporting a rotation through a non-rigid head fit changes the jaw
    angle and can even advance the lower lip when the jaw opens.
    """
    spec = chart.cfg["mouth"]
    lips = chart.lips
    edge = skin.p[lips]
    center = edge[0, len(lips[0]) // 2]
    half = np.ptp(edge[0, :, 0]) * 0.5
    targets = acting.get("mouths", {})
    ratios = [m["profile"]["ratio"] for m in targets.values() if "profile" in m]
    ratio = float(np.median(ratios)) if ratios else 0.31
    # Trace the hinge in the skull and the lower arch inside the actual seam.
    cfg = spec["mandible"]
    joint = frame.position(np.array([[0.0, *cfg["joint"]]]))[0, 1:]
    hinge = {
        "joint": joint,
        "ratio": ratio,
        "slide": [cfg["slide"][0], 0.0],
    }
    corners = lips[:, len(lips[0]) // 2]
    travel = {"rest": 0.0}
    records = {}
    lifts, bite = smile_positions(skin.p, targets, center)
    nose = skin.p[skin.p[:, 2].argmax()]
    profiled = [v["profile"] for v in targets.values() if "profile" in v]
    depth = {}
    for key in spec["keys"]:
        if key == "rest":
            continue
        d = skin.morph[key]
        y0, y1 = skin.p[corners, 1] + d[corners, 1]
        travel[key] = max(0.0, float(y1 - center[1]))
        if key in targets:
            target = targets[key]
            # Calibrate the lip aperture, not the bounding box of the dark lining.
            if y1 - y0 < 1e-6:
                raise ValueError(f"Cannot fit an open mouth to closed key {key}")
            scale = target["height"] / (y1 - y0)
            width = target["width"] / np.ptp((skin.p + d)[lips[0], 0])
            x, y, z = skin.p.T
            w = (
                smooth(half * 3.5, half * 1.25, abs(x))
                * smooth(half * 3, half * 0.8, abs(y - center[1]))
                * smooth(center[2] - 3.8 * half, center[2] - half, z)
            )
            q = skin.p + d - center
            d[:, 0] += w * q[:, 0] * (width - 1)
            d[:, 1] += w * q[:, 1] * (scale - 1)
            if key in lifts:
                shift = lifts[key] - center[1] - d[corners[0], 1]
                wide = smooth(half * 4.9, half * 1.79, abs(x))
                wide *= smooth(center[2] - half * 8.5, center[2] - half * 5.7, z)
                wide *= smooth(center[1] - half * 2.25, center[1] - half * 0.19, y)
                wide *= smooth(center[1] + half * 5.2, center[1] + half * 3.26, y)
                d[:, 1] += shift * wide
                if profiled:
                    bound = profiled[0]
                    depth[key] = (
                        nose[2] - bound["behindNose"] - center[2] - d[corners[0], 2]
                    ) * min(1.0, target["height"] / bound["gap"])
            travel[key] = max(0.0, float(d[corners[1], 1]))
    if bite is not None:
        hinge["edge"] = (center[1] - bite) / half
    drive = Opening(lips, half, hinge, travel)
    for key, shape in spec["keys"].items():
        if key == "rest":
            continue
        q = skin.p + skin.morph[key]
        upper, lower = q[corners]
        gap = lower[1] - upper[1]
        if gap > 1:
            a = np.clip(1 - max(0.0, shape[6]) / (half * 0.35), 0.48, 1.0)
            aim = ratio * gap * a
            roll_margin(skin, q, drive, center, upper, lower, aim)
            if key in depth:
                retract(skin, q, drive, center, q[lips], depth[key])
            skin.morph[key] = q - skin.p
        rim = q[lips]
        u, l = q[corners]
        records[key] = [float(np.ptp(rim[:, :, 0])), float(l[1] - u[1]), float(u[2] - l[2])]
    return drive, records


def register_arch(skin, drive, spec):
    """Seat one upper arch behind the silhouette across all openings.

    The lip rolls when smiling. A collision-free tooth can still be the
    foremost point in profile. Check the actual triangles at the bite,
    including the scallop of the cutting edge, rather than lip extrema.
    """
    from dataclasses import replace

    from .silhouette import sections

    lip = drive.lips[0]
    origin = skin.p[lip[len(lip) // 2]]
    size = drive.reach
    incisor = drive.mandible.get("edge", spec.get("incisors", 0.111))
    levels = origin[1] - size * (incisor + np.linspace(-0.012, 0.14, 6))
    gap = spec.get("clearance", 0.065) * size
    result = {}
    for key in drive.travel:
        pose = replace(skin, p=skin.p + skin.morph.get(key, 0))
        support = [row[:, 2].max() for row in sections(pose, levels)]
        result[key] = float(min(support))
    leading = min(origin[2] - size * spec.get("recess", 0.345), min(result.values()) - gap)
    behind = (origin[2] - leading) / size
    hinge = dict(drive.mandible, slide=list(drive.mandible["slide"]))
    hinge["recess"] = behind
    hinge["incisor"] = origin[1:] + size * np.array([0.154, -behind - 0.245])
    # Fit forward glide on the largest excursion, reserving some freedom
    # for the soft tissue over the incisors.
    key = max(drive.travel, key=drive.travel.get)
    distance = drive.travel[key]
    if distance > 1e-6:
        shift = Excursion(hinge, distance)(origin) - origin
        span = np.ptp((skin.p + skin.morph[key])[drive.lips[:, len(lip) // 2], 1])
        glide = (-0.76 * hinge["ratio"] * span - shift[2]) / distance
        hinge["slide"][1] = float(np.clip(glide, 0, 0.45))
    fitted = Opening(drive.lips, size, hinge, drive.travel)
    return fitted, {
        "recess": float(behind),
        "clearance": {k: v - leading for k, v in result.items()},
    }


def roll_margin(skin, q, drive, center, upper, lower, aim):
    """Carry the lip centre backwards and let the attached corners share the pull."""
    from scipy.spatial import cKDTree

    x, y, z = q.T
    rim = q[drive.lips]
    r = drive.reach
    radius = np.ptp(rim[0, :, 0]) * 0.5
    active = smooth(center[2] - 4 * r, center[2] - 1.9 * r, z)
    goal = lower[2] - upper[2] + aim
    # Use material on both banks of the cut to avoid crossing the hole.
    u, v = (np.interp(x, *m[:, :2].T) for m in rim)
    span = np.maximum(0.5, v - u)
    below = np.clip((y - u) / span, 0, 1)
    t = np.minimum(1.0, abs(x) / radius)
    weight = smooth(0.0, 1.0, t)
    turn = weight * 0.43 * smooth(radius * 2.1, radius, abs(x))
    fall = smooth(lower[1] + 2.2 * r, lower[1], y)
    share = (1 - weight) * below * fall + turn * smooth(u - 1.5 * r, u, y) * fall
    q[:, 2] -= goal * share * active
    d = cKDTree(q[drive.lips.ravel()]).query(q)[0]
    X, Y, Z = skin.p.T
    below_seam = Y - center[1]
    support = smooth(-2.15 * r, 0.71 * r, below_seam) * smooth(4.4 * r, 2.55 * r, below_seam)
    support *= smooth(center[2] - 7.6 * r, center[2] - 4.85 * r, Z) * smooth(
        6.5 * r, 3.25 * r, abs(X)
    )
    width = (
        0.58
        * r
        * smooth(0.097 * r, r, d)
        * support
        * np.sqrt(smooth(0, 2 * r, lower[1] - upper[1]))
    )
    width[drive.lips] = 0
    q[:] = thin_plate(q, skin.f, width)
