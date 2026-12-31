"""Art direction for drawn faces, in the actor's closed-mouth frame.

Three different controls describe a drawn opening, the turn of the
outside of the jaw, and the portion of the lower crown at the sill.
The lower arch has a single rigid pose per expression. The shorter
facial support is an animation control, not a second anatomical bone.
"""

from dataclasses import dataclass

import numpy as np

from core.expressions import jaw_correction
from core.mesh import smooth


@dataclass(frozen=True)
class JawActing:
    # Artistic choices for non-pursed openings, not measured human motion.
    follow: float = 1 / 3
    speech: float = 0.4
    roll: float = 1.0
    exposure: float = 0.28
    enamel: tuple = (255, 251, 248)
    upper: dict | None = None

    def __post_init__(self):
        if not (
            0 <= self.follow <= 1
            and 0 <= self.speech <= 1
            and 0 <= self.roll <= 2
            and 0 <= self.exposure < 1
        ):
            raise ValueError("Invalid jaw performance or crown exposure")
        if len(self.enamel) != 3 or not all(0 <= c <= 255 for c in self.enamel):
            raise ValueError("Expected an enamel colour in sRGB")

    def paint(self, teeth):
        """One enamel palette for homologous gum-to-edge courses."""
        if teeth.rgb is None:
            return
        a, b = np.split(teeth.rgb, 2)
        # The two arches were generated from the same cross section.
        # Preserve the transition into gum and the dark lingual return.
        white = a[a.sum(axis=1).argmax()].copy()
        pigment = a.sum(axis=1, dtype=float)
        blend = (
            smooth(pigment.min(), pigment.max(), pigment)
            if np.ptp(pigment)
            else np.ones_like(pigment)
        )
        a[:] = np.clip(
            a + blend[:, None] * (np.asarray(self.enamel, dtype=float) - white), 0, 255
        )
        b[:] = a

    def support(self, skin, teeth, rig, key, tissue, lower_mid, target_y):
        """Carry the whole jaw border through a smaller rotation.

        Evaluate the original incisor arc at the authored fraction.
        Convert the extra slide of the lip into posterior travel along
        the inclination of the actor's own lower face. Use one transform
        on the whole support before the cheek and skin are loaded.
        """
        arc = rig["jaw"]
        share = self.speech if key in rig["speech"] else self.follow
        s = share * arc["turns"][key][1]
        c = np.sqrt(1 - s * s)
        half = len(teeth.p) // 2
        rest = teeth.p[half:, 1:]
        radial = jaw_correction(arc, {key: share})
        target = (
            share * teeth.morph[key][half:, 1:]
            + radial * teeth.morph[arc["target"]][half:, 1:]
        )
        rotation = np.array([[c, -s], [s, c]])
        origin = rest.mean(0)
        translation = target.mean(0)
        m = skin.p[:, 1:]
        travel = (m - origin) @ (rotation - np.eye(2)) + translation
        slide = max(0.0, target_y - m[lower_mid, 0] - travel[lower_mid, 0])
        y, z = m[tissue.chin] - rig["marks"]["mouth"][1:]
        if y <= 0:
            raise ValueError("Missing chin support below the closed mouth")
        glide = slide * min(0.0, z / y)
        travel[:, 1] += glide
        # Roll across a pad with the effective lip thickness. The
        # loss of forward projection saturates as the slip increases.
        pad = tissue.gap * tissue.material.lip
        retreat = self.roll * pad * (1 - pad / np.hypot(pad, slide))
        record = dict(
            follow=share,
            slide=float(slide),
            roll=float(retreat),
            turn=[float(c), float(s)],
            origin=origin.tolist(),
            shift=(translation + [0, glide]).tolist(),
        )
        return travel, retreat, record

    def seat(self, teeth, key, mx, lip, opening, tissue):
        """Seat the lower dental grid through its incisor, about the same turn.

        Expose a fraction of the actual central crown. Leave its base
        under the lower margin. Keep the whole arch behind the lip pad,
        never translate the upper teeth or move the skin for clearance.
        """
        n = len(teeth.p) // 2
        delta = teeth.morph[key][n:]
        pose = teeth.p[n:] + delta
        distance = abs(pose[:, 0] - mx)
        column = np.flatnonzero(distance <= distance.min() + 1.0e-4 * tissue.radius)
        y = pose[column, 1]
        tip = column[y.argmin()]
        height = np.ptp(y)
        if height <= 0:
            raise ValueError("Missing lower incisor crown")
        # Small vowels have less room to show enamel. Do not lift
        # the lower arch past its position in a closed mouth.
        reveal = self.exposure * height * smooth(0.0, 2 * height, opening)
        dy = max(-delta[tip, 1], lip[1] - reveal - y.min())
        dz = min(0.0, lip[2] - tissue.gap - pose[column, 2].max())
        delta[:, 1:] += [dy, dz]
        return dict(
            shift=[float(dy), float(dz)], crown=float(height), reveal=float(reveal)
        )


def measured_upper(edge, samples):
    """Fit a symmetric smile boundary at the actor's registered aperture.

    Sample position and rise are normalized on the source drawing. The
    rest of its face never supplies a position, a scale or a depth.
    """
    xy = np.asarray(samples, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or len(xy) < 7
        or not np.isfinite(xy).all()
        or np.any(np.diff(xy[:, 0]) <= 0)
    ):
        raise ValueError("Expected an ordered visible upper lip trace")
    x, y = xy.T
    u = 2 * (x - x[0]) / np.ptp(x) - 1
    # A fourth order even regression can distinguish a broad middle
    # from the lateral turns. Do not follow individual ink pixels.
    _, b, c = np.linalg.lstsq(np.c_[np.ones(len(u)), u**2, u**4], y, rcond=None)[0]
    if min(b, b + 2 * c) < 0 or b + c <= 0:
        raise ValueError("Expected a single arched upper smile")
    r = 2 * (edge[:, 0] - edge[0, 0]) / (edge[-1, 0] - edge[0, 0]) - 1
    high = edge[:, 1].min()
    corners = np.interp(r, [-1, 1], edge[[0, -1], 1])
    return high + (corners - high) * (b * r**2 + c * r**4) / (b + c)


def seat_limits(teeth, mouth, radius, reach, openings):
    """The existing rig's permitted superior and posterior translation.

    These are style limits of the source rig. They are shared by the
    preceding planning step and the final check of all actual poses.
    """
    upper, lower = np.split(teeth.p, 2)
    gap = mouth[2] - upper[:, 2].max()
    overjet = upper[:, 2].max() - lower[:, 2].max()
    budget = (
        min(0.34 * reach - gap, overjet - 0.5 * gap)
        - np.spacing(np.float32(abs(mouth[2]) + radius)) * 4
    )
    limit = min([radius * 0.24] + [0.6 * s for s in openings if s > 0])
    return limit, budget


def plan_smiles(skin, teeth, rig, seam, keys):
    """Reserve the upper enamel once, before solving any expressions."""
    from .dentition import bite_levels

    origin = np.asarray(rig["marks"]["mouth"])
    x = skin.p[seam, 0] - origin[0]
    radius = np.ptp(x) / 2
    tip = teeth.p[: len(teeth.p) // 2, 1].max()
    available = [tip - (skin.p[seam, 1] + skin.morph[k][seam, 1]).min() for k in keys]
    lift, back = seat_limits(teeth, origin, radius, min(-x.min(), x.max()), available)
    y, z = bite_levels(teeth)
    return y - lift, z - back


def lift_path(rest, edge, upper, curvature, mouth, gap, plan, samples):
    """Project the complete contact line onto the supported upper lip.

    Both commissures are shared with the other band. All other heights
    are free, including the middle. Penalize distance to the drawing,
    longitudinal tension and bending, on the actual spacing of the lip.
    """
    from scipy.optimize import LinearConstraint, minimize

    points = edge[upper]
    mx, _, mz = mouth
    x = points[:, 0] - points[[0, -1], 0].mean()
    if x[0] > x[-1]:
        x = -x
    step = np.diff(x)
    if np.min(step) <= 0:
        raise ValueError("Upper lip has no monotone frontal chart")
    guide = points[:, 1] if samples is None else measured_upper(points, samples)
    length = np.linalg.norm(np.diff(rest[upper], axis=0), axis=1).sum()
    stretch = np.hypot(step, np.diff(guide)).sum() / length
    mass = np.r_[step[0], step[1:] + step[:-1], step[-1]] / 2
    # Unit attachment per length. E/G = 3 for an incompressible linear
    # isotropic approximation, I/A = diameter^2/16 for a circular strip.
    eye = np.eye(len(x))
    gradient = np.diff(eye, axis=0) / step[:, None]
    bending = np.diff(gradient, axis=0) / mass[1:-1, None]
    tension = 3 * gap**2 * max(stretch - 1.0, 0.0)
    stiffness = 3 * gap**4 / 16
    A = (
        np.diag(mass)
        + tension * gradient.T @ (step[:, None] * gradient)
        + stiffness * bending.T @ (mass[1:-1, None] * bending)
    )
    force = mass * guide
    # At each level of the crown find how far the lip can lift before
    # its lateral return loses the shared maxillary pad. Use the more
    # receding cheek for planning. After loading, both sides are measured
    # independently on actual triangles with the final dental pose.
    corner = upper[[0, -1]]
    outer = rest[corner, 2] - curvature * (
        (edge[corner, 0] - mx) ** 2 - (rest[corner, 0] - mx) ** 2
    )
    sag = mz - outer.min()
    span = np.ptp(x) / 2
    if not 0 < sag < span:
        raise ValueError("No lateral maxillary arc for this expression")
    radius = (span**2 + sag**2) / (2 * sag)
    heights, front = plan
    # A single arch, enforced below, crosses a level at most once
    # on each flank. Approximate its section by the same material
    # model as the crest (A L = A0 L0). For an unconstrained stroke
    # the controlling station may change at a return. Reserve the
    # full range up to the rest diameter, without assuming that the
    # local strip at the return thins by the mean stretch. This is
    # an uncertainty allowance, not a change to the tissue model.
    single_arch = samples is not None
    diameter = gap / np.sqrt(max(1.0, stretch))
    crest = mz - (gap - diameter)
    reserve = (diameter if single_arch else gap) / 2
    fall = crest - (front + reserve)
    if np.any(fall <= 0):
        raise ValueError("No space between the upper pad and the incisor")
    # Depth farther back than the corner is covered by the cheek.
    relevant = fall < sag
    fall = fall[relevant]
    pos = np.sqrt(fall * (2 * radius - fall))
    constraints = [LinearConstraint(eye[[0, -1]], guide[[0, -1]], guide[[0, -1]])]
    if np.any(relevant):
        stations = np.r_[-pos, pos]
        support = np.column_stack([np.interp(stations, x, row) for row in eye])
        constraints.append(
            LinearConstraint(support, np.tile(heights[relevant], 2), np.inf)
        )
    if single_arch:
        constraints.append(LinearConstraint(bending, 0.0, np.inf))
    # Express the quadratic in displacements so translating the drawing
    # origin does not change the numerical precision of the objective.
    force -= A @ guide
    sol = minimize(
        lambda d: 0.5 * d @ (A @ d) - force @ d,
        np.zeros_like(guide),
        jac=lambda d: A @ d - force,
        constraints=[
            LinearConstraint(v.A, v.lb - v.A @ guide, v.ub - v.A @ guide)
            for v in constraints
        ],
        method="SLSQP",
        options={"ftol": 1.0e-10},
    )
    if not sol.success:
        raise ValueError("Unable to support the smile around the crown: " + sol.message)
    edge[upper, 1] = guide + sol.x
    return dict(
        source="trace" if samples is not None else "registered",
        input=points[:, :2].tolist(),
        guide=np.c_[points[:, 0], guide].tolist(),
        line=edge[upper, :2].tolist(),
        strain=float(stretch - 1),
        crownRows=int(relevant.sum()),
    )


def maxillary_arc(rest, edge, upper, mx, curvature):
    """Span the two moving corners with a common sagittal tangent.

    The centre has already rolled with the lifted pad. On each side
    the registered cheek determines how far its corner slides. A
    circular arc from the centre to that corner is the reference
    for the subsequent soft tissue solve, not a fixed final surface.
    """
    h = np.argmin(abs(rest[upper, 0] - mx))
    mid = upper[h]
    for strand, c in zip((upper[h::-1], upper[h:]), curvature, strict=True):
        j = strand[-1]
        dx = edge[strand, 0] - edge[mid, 0]
        final = edge[j, 2] - c * ((edge[j, 0] - mx) ** 2 - (rest[j, 0] - mx) ** 2)
        depth = edge[mid, 2] - final
        span = abs(dx[-1])
        if not 0 < depth < span:
            raise ValueError("Cannot span the upper lip on the fitted cheek arc")
        radius = (span**2 + depth**2) / (2 * depth)
        edge[strand, 2] = edge[mid, 2] - dx**2 / (radius + np.sqrt(radius**2 - dx**2))


def clear_blade(tongue, teeth, origin, tissue, keys):
    """Solve the transverse tongue clearance against the seated crowns."""
    from tools.portrait.oral_layout import OralFrame

    frame = OralFrame(np.asarray(origin), tissue.radius)
    n = len(teeth.p) // 2
    breaks = np.flatnonzero(np.diff(teeth.p[n:, 0]) <= 0)
    if not len(breaks) or n % (int(breaks[0]) + 1):
        raise ValueError("Expected ordered lower dental courses")
    cols = int(breaks[0]) + 1
    for k in keys:
        lower = (teeth.p[n:] + teeth.morph[k][n:]).reshape(-1, cols, 3)
        target = tongue.p + tongue.morph[k]
        tongue.morph[k][:, 2] += frame.tongue_travel(target, lower, 0.0, 0.085)
