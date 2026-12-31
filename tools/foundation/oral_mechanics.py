"""Reduced oral mechanics in an actor's head frame (+Y down, +Z forward).

The independent variables are lengths in units of the person's closed
half-mouth, not vertex numbers. A continuous cross section, an upper dental
envelope and two mandibular landmarks suffice to run the inverse problem.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares, minimize


@dataclass(frozen=True)
class Rest:
    chin: np.ndarray  # local YZ relative to the lip seal
    joint: np.ndarray
    lower: np.ndarray  # central cutting edge
    lower_root: np.ndarray
    crown: np.ndarray  # YZ section of fixed upper tooth
    corner: np.ndarray  # left and right commissures
    malar: np.ndarray  # zygomatic support on each side
    cheek_slope: np.ndarray
    gap: float
    lower_gap: float
    bevel: float
    symphysis: np.ndarray | None = None

    @property
    def mental(self):
        if self.symphysis is not None:
            return self.symphysis
        return self.lower_root + (self.chin - self.lower_root) / 2

    def registered(self, measurements):
        """Optional actor-specific supports, all in neutral mouth units."""
        if not measurements:
            return self
        source = measurements.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Record the source of the actor's support landmarks")
        shapes = {"joint": (2,), "symphysis": (2,), "malar": (2, 3)}
        if set(measurements) - set(shapes) - {"source"}:
            raise ValueError("Unknown oral support landmark")
        update = {}
        for name, shape in shapes.items():
            if name not in measurements:
                continue
            q = np.asarray(measurements[name], float)
            if q.shape != shape or not np.isfinite(q).all():
                raise ValueError("Incomplete oral support " + name)
            update[name] = q
        result = replace(self, **update)
        if result.joint[0] >= 0 or result.joint[1] >= min(
            result.chin[1], result.lower[1]
        ):
            raise ValueError("Joint must lie above and behind the lower arch")
        if not result.lower_root[0] < result.mental[0] < result.chin[0]:
            raise ValueError("Mental attachment must be between tooth root and chin")
        if (
            np.any(result.malar[:, 1] >= result.corner[:, 1])
            or not result.malar[0, 0] < 0 < result.malar[1, 0]
        ):
            raise ValueError("Expected two cheek supports above the corners")
        return result


@dataclass(frozen=True)
class Gesture:
    width: float
    lift: float
    drop: float
    rise: float
    shape: float
    chin: float
    show: float
    lower_show: float
    spread: bool
    lower_power: float | None = None
    registered_arch: bool = True


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def bend(u, quartic):
    t = u * u
    return t * (1 + quartic * (t - 1))


def chin_tangent(rest, l, lower, chin, chinback):
    return (chinback - rest.chin[1] - lower) / max(
        rest.chin[0] + chin - l, rest.lower_gap
    )


def depth_profile(v, u, b, l, p, d, lower, q, floor=False, *, end=None):
    """A single sagittal gesture. Tangent is shared at the commissure.

    Evaluate a cubic Hermite trajectory at normalized height, using
    the bisector of the two unit secants at the turn into the cheek.
    """
    top = max(abs(b), 1.0e-6)
    bottom = max(l + u - b, 1.0e-6)
    first = np.arctan2(d - p, top)
    last = np.arctan2(lower - d, bottom)
    # With lifted corners both bands approach the junction from
    # below. Depth turns there rather than crossing the upper tip.
    join = np.tan((first + last) / 2.0) if b > 0 else 0.0
    if floor:
        a, c = d, lower
        da, dc = join * bottom, end * bottom
    else:
        a, c = p, d
        da, dc = (d - p) * (1 - q), join * top
    # Rotation at the junction is transmitted over the shorter chord.
    # A long lower edge should not bow back as though its entire length
    # were involved equally in turning around the corner.
    tension = (
        max(0.0, np.hypot(bottom, lower - d) / np.hypot(top, d - p) - 1.0)
        if floor
        else 0.0
    )
    return (
        a
        + (c - a) * v
        + v
        * (1 - v)
        * ((da - (c - a)) * (1 - v) + ((c - a) - dc) * v)
        / (1 + tension * v * (1 - v))
    )


def stroke(xy):
    x, y = np.asarray(xy, dtype=float).T
    if len(x) < 7 or np.min(np.diff(x)) <= 0 or not np.isfinite(xy).all():
        raise ValueError("A visible ordered smile stroke is required")
    u = 2 * (x - x[0]) / np.ptp(x) - 1
    _, b, c = np.linalg.lstsq(np.c_[np.ones(len(u)), u * u, u**4], y, rcond=None)[0]
    if (
        abs(b + c) < 1.0e-9
        or min(b * np.sign(b + c), (b + 2 * c) * np.sign(b + c)) < -1.0e-9
    ):
        raise ValueError("The measured upper stroke is not a single arch")
    return (b + c) / np.ptp(x), c / (b + c)


def opening_angle(rest, travel, slide):
    # Sagittal rotation, with an independently fitted condylar translation.
    y, z = rest.lower - rest.joint
    sine = (y + travel - slide[0]) / np.hypot(y, z)
    if z <= 0 or abs(sine) >= 1:
        raise ValueError("Incisor is beyond the joint arc")
    return np.arcsin(sine) - np.arctan2(y, z)


def travel_limit(rest):
    """Distance to the vertical tangent of this actor's incisor arc."""
    y, z = rest.lower - rest.joint
    if z <= 0 or y <= 0:
        raise ValueError("Invalid joint relative to lower incisor")
    return np.linalg.norm([y, z]) - y


def lower_drive(rest, gesture, travel, glide):
    shift = np.array([0.0, glide])
    turn = opening_angle(rest, travel, shift)
    return jaw_motion(rest, turn, shift)


def jaw_motion(rest, turn, shift):
    J = rest.joint

    def rigid(p):
        return J + (p - J) @ rotation(turn) + shift

    tooth = rigid(rest.lower)
    # A lower symphyseal support inside the measured soft chin. The space
    # under the root and the posterior return determine the available pad.
    mental = rest.mental
    deep = rigid(mental)
    return tooth, deep, turn, shift, rigid(rest.chin) - rest.chin


def plan(rest, gestures, policy):
    """Fit ONE skull-fixed arch together with every aperture and jaw.

    Each smile can change width, both heights, turning depth and depth
    distribution. Compression of the chin pad, incisor clearance, malar
    traction and the drawing all act on the same degrees of freedom.
    """
    keys = sorted(gestures)
    if not keys:
        raise ValueError("Missing oral movements")
    a = rest
    h = a.chin[0]
    g = a.gap
    r0 = -np.mean(a.corner[:, 2])
    # Distances below are authoring tolerances, not biological constants.
    # The same compliance is used for all actors in mouth units.
    weight = dict(
        line=0.12,
        returnDepth=0.50,
        lift=0.40,
        width=0.20,
        enamel=0.35,
        jaw=0.40,
        clearance=0.08,
        tissue=0.65,
    )
    weight.update(policy.get("compliance", {}))
    if not all(np.isfinite(c) and c > 0 for c in weight.values()):
        raise ValueError("Expected positive oral compliance")
    pad = g * weight["clearance"]
    # The unmeasured roll is isotropic in a local YZ frame. A calibrated
    # side view can supply its own central tangent and mean return.
    slope_prior = policy.get("returnSlope", 1.0)
    if not np.isfinite(slope_prior) or slope_prior < 0:
        raise ValueError("Invalid sagittal return slope")
    clearance = policy.get("reserve", 0.5)
    if not 0 < clearance < 1:
        raise ValueError("Oral reserve outside pad")
    upper_tip = a.crown[:, 0].max()
    overjet = a.lower_gap - g
    if min(g, h, overjet, a.bevel) <= 0:
        raise ValueError("Invalid closed oral frame")
    # The upper enamel must stay anterior to its antagonist.
    # The front-to-back relationship of both arches is a neutral
    # design decision. Prevent the optimiser from spending all overjet.
    fraction = policy.get("maxIncisorFraction", 0.63)
    if not 0 < fraction < 1:
        raise ValueError("Invalid incisor reserve fraction")
    max_back = min(overjet - a.bevel, fraction * a.lower_gap - g)
    if overjet <= a.bevel:
        raise ValueError("Incisal bevel exceeds overjet")
    max_back = max(1.0e-7, max_back)
    # Variables are shared upper lift and setback, then for each action
    # width, upper lift, rise to the corners, lower opening, upper roll,
    # corner depth, transverse curvature, dental travel, glide, lower roll,
    # mental pad descent and retraction.
    # A numerical trial must also be inside the joint domain. Keep an
    # epsilon off its vertical tangent where the inverse is singular.
    max_travel = min(h, travel_limit(a) * (1 - np.sqrt(np.finfo(float).eps)))
    wanted = []
    lo = []
    hi = []
    for key in keys:
        e = gestures[key]
        if (
            not np.isfinite(
                [e.width, e.lift, e.drop, e.chin, e.rise, e.shape, e.show, e.lower_show]
            ).all()
            or min(e.width, e.lift + e.drop) <= 0
        ):
            raise ValueError("Invalid oral gesture " + key)
        reveal = e.lower_show
        travel = max(0, e.drop - reveal - a.lower[0])
        slope = -a.chin[1] / h
        w = e.width
        projected = r0 + np.mean(a.cheek_slope) * (w * w - 1)
        wanted.append(
            [
                w,
                e.lift,
                e.rise,
                e.drop,
                g * (1 - 1 / np.sqrt(max(1, w))),
                max(r0, projected),
                e.shape,
                travel,
                0.0,
                e.drop * slope,
                e.chin,
                e.chin * slope,
            ]
        )
        lo.append(
            [
                w * 0.7,
                0.0,
                -h if e.rise < 0 else 0.0,
                0.0,
                0.0,
                0.0,
                -0.8,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )
        hi.append(
            [
                w * 1.3,
                h,
                0.0 if e.rise < 0 else h,
                h,
                g,
                2 * w,
                0.95,
                max_travel,
                g * 2,
                h,
                h,
                h,
            ]
        )
    x0 = np.r_[0.0, 0.0, np.ravel(wanted)]
    low = np.r_[0.0, 0.0, np.ravel(lo)]
    high = np.r_[min(h / 2, -a.joint[0] / 2), max_back, np.ravel(hi)]

    def residual(x, hard=False):
        rooms = []
        lift, back = x[:2]
        y = a.crown[:, 0] - lift
        z = a.crown[:, 1] - back
        near = upper_tip - lift
        out = [lift / (2 * g), back / g]
        for j, key in enumerate(keys):
            e = gestures[key]
            w, u, b, l, p, d, q, travel, glide, lower, chin, chinback = x[
                2 + 12 * j : 14 + 12 * j
            ]
            tooth, deep, _turn, _slide, _rigid = lower_drive(a, e, travel, glide)
            # Cross section of the orbicular band, variable in both
            # projection and depth. A shorter path to each zygoma feeds
            # tissue into the cheek, not straight forward into the mouth.
            extension = np.hypot(w, b) / np.hypot(1, np.mean(a.corner[:, 1]))
            thickness = g / np.sqrt(max(1.0, extension))
            c = a.corner.copy()
            c[:, 0] = np.sign(c[:, 0]) * w
            c[:, 1] = b - u
            c[:, 2] = -d
            bundle = np.linalg.norm(c - a.malar, axis=1)
            neutral = np.linalg.norm(a.corner - a.malar, axis=1)
            base = -a.corner[:, 2] + a.cheek_slope * (w * w - 1)
            # Skin sliding over the cheek and the change of muscle length
            # compete with the upper and lower lip return at both corners.
            if e.spread:
                out.extend((d - base) / (g * weight["returnDepth"]))
                out.extend(np.maximum(bundle - neutral, 0) / g)
                # A crown layer at depth z must lie inside the opening's
                # projected labial envelope. Take an inverse section instead
                # of moving isolated lip samples at the active tooth rows.
                v = (y + u) / max(b, 1.0e-6)
                section = depth_profile(np.clip(v, 0, 1), u, b, l, p, d, lower, q)
                # If the tip reaches the lower band use its own profile.
                end = chin_tangent(a, l, lower, chin, chinback)
                side = depth_profile(
                    np.clip((y + u - b) / max(l + u - b, 1.0e-6), 0, 1),
                    u,
                    b,
                    l,
                    p,
                    d,
                    lower,
                    q,
                    True,
                    end=end,
                )
                # A reversed arch has two branches over the same height.
                # Require clearance in both continuous extensions. Switching
                # rows at the mid-lip height makes contact discontinuous.
                front = (
                    np.where(v > 1, side, section)
                    if e.rise >= 0
                    else np.maximum(p, side)
                )
                rooms.extend(-front - z - np.maximum(a.bevel, clearance * thickness))
                rooms.extend([d - p, p - (g - thickness)])
                # No forced display for an actor whose lip covers the
                # incisal bevel in the intended smile.
                if e.show >= a.bevel:
                    rooms.append(u + near - a.bevel)
                out.extend(
                    [
                        (
                            (u + near - e.show)
                            if e.show >= a.bevel
                            else max(0.0, u + near - e.show)
                        )
                        / (g * weight["enamel"]),
                        q / weight["returnDepth"],
                        ((d - p) * (1 - q) - slope_prior * abs(b)) / g,
                        # Bending shared between transverse lip and sagittal return.
                        ((d - p) - slope_prior * abs(b)) / g,
                    ]
                )
            else:
                out.extend([(d - r0 - g * max(0.0, w - 1)) / g, q])
            # Slide of the lower lip across the rigid incisor and the
            # mental pad. Tensile thinning uses the volume of the strip.
            # Only a measured or authored arch is a line constraint.
            # A generic smile controller specifies the lift approximately.
            arch_weight = weight["line"] if e.registered_arch else weight["lift"]
            stock = a.lower_gap / np.sqrt(
                max(1.0, np.hypot(w, l + b - u) / np.hypot(1, np.mean(a.corner[:, 1])))
            )
            slope = -a.chin[1] / h
            mental = a.chin - a.mental
            space = a.chin + [chin, -chinback] - deep
            out.extend(
                [
                    (w - e.width) / (g * weight["width"]),
                    (u - e.lift) / (g * weight["lift"]),
                    (b - e.rise * w / e.width) / (g * arch_weight),
                    (l - e.drop) / (g * weight["line"]),
                    (p - (g - thickness)) / (g * weight["tissue"]),
                    (l - tooth[0] - e.lower_show) / (g * weight["enamel"]),
                    (lower + tooth[1] + stock) / (g * weight["tissue"]),
                    (lower - l * slope - (a.lower_gap - stock)) / (g * weight["jaw"]),
                    max(0.0, lower + tooth[1] + g) / pad,
                    (chin - e.chin) / (g * weight["jaw"]),
                    (space[1] - mental[1]) / (g * weight["jaw"]),
                    # Tangential strain of the sleeve, from lower lip to chin.
                    (
                        np.hypot(h + chin - l, a.chin[1] - chinback + lower)
                        - np.linalg.norm(a.chin)
                    )
                    / np.linalg.norm(a.chin),
                    glide / g,
                    max(0.0, a.bevel - space[0]) / pad,
                    (space[0] - mental[0]) / mental[0],
                    # No reversal of the vertical order of lower lip and chin.
                    min(0.0, h + chin - l - a.lower_gap) / pad,
                ]
            )
        return np.asarray(rooms if hard else out)

    result = least_squares(
        residual,
        np.clip(x0, low, high),
        bounds=(low, high),
        ftol=1.0e-8,
        xtol=1.0e-8,
        gtol=1.0e-8,
        max_nfev=100,
    )
    if not result.success:
        raise ValueError("No common oral solution: " + result.message)
    if np.min(residual(result.x, True), initial=np.inf) < 0:

        def objective(x):
            v = residual(x)
            return v @ v * 0.5

        result = minimize(
            objective,
            result.x,
            bounds=list(zip(low, high)),
            constraints=dict(type="ineq", fun=lambda x: residual(x, True)),
            method="SLSQP",
            options={"ftol": 1.0e-7, "maxiter": 160},
        )
        if (
            not result.success
            or np.min(residual(result.x, True), initial=np.inf) < -1.0e-6
        ):
            raise ValueError("No common oral envelope " + result.message)
        result.cost = result.fun
    return (
        result.x[:2],
        {k: r for k, r in zip(keys, result.x[2:].reshape(-1, 12), strict=True)},
        dict(
            cost=float(result.cost),
            evaluations=result.nfev,
            compliance=weight,
            maxTravel=float(max_travel),
            reserve=clearance,
            maxIncisorFraction=fraction,
            returnSlope=slope_prior,
        ),
    )
