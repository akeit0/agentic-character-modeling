"""Open curved combs for a fringe, a face frame or the sweep above an ear."""

import numpy as np
from scipy.interpolate import CubicSpline

from tools.portrait.comb_sheet import release_sheet
from tools.portrait.family import ease
from tools.portrait.rail_section import fair_samples, norm, unit


def drape(
    sheets, face, clearance, envelope, softness, *, support=(), wrap=0.0, slope=0.32
):
    """Fit the full fan, including released fibres, to the swept forehead.

    Every bank samples the same depth curve. The distance to the nearest
    permitted surface is an upper bound on travel towards the forehead.
    Only the construction curves move. Rebuild the cross sections from them
    so that thickness and taper still follow their own material frames.
    """
    from scipy.optimize import nnls

    if clearance <= 0 or not 0 < softness < 1:
        raise ValueError("Expected a positive forehead allowance and bending length")
    rings = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    points = np.vstack([s(s.t, rings).reshape(-1, 3) for s in sheets])
    y = np.linspace(points[:, 1].min(), points[:, 1].max(), 97)
    step = y[1] - y[0]
    half = np.ptp(points[:, 0]) / 2
    mid = (points[:, 0].min() + points[:, 0].max()) / 2
    if not 0 <= wrap <= 1:
        raise ValueError("Invalid transverse drape")
    if support:
        # The last fibre can cross the forehead diagonally. A ridge far
        # away in X cannot hold its tip out. Sample the nearest supporting
        # strips, with a sloping continuation beyond each lateral edge.
        z = np.full(len(points), -np.inf)
        inside = np.full(len(points), -np.inf)
        for base in support:
            p = base(base.t, rings).reshape(-1, 3)
            row = np.rint((p[:, 1] - y[0]) / step).astype(int)
            station = np.rint((points[:, 1] - y[0]) / step).astype(int)
            for j in np.unique(station):
                bank = p[row == j]
                if not len(bank):
                    continue
                x = points[station == j, 0, None]
                reach = bank[:, 2] - slope * abs(x - bank[:, 0])
                z[station == j] = np.maximum(z[station == j], reach.max(1))
                # A continued slope may pull a detached end towards the
                # fan, but it must never push it out. Only the covered
                # part of the lower section can create an obstacle.
                behind = (x[:, 0] >= bank[:, 0].min()) & (x[:, 0] <= bank[:, 0].max())
                local = bank[:, 2] - abs(x - bank[:, 0])
                inside[station == j] = np.maximum(
                    inside[station == j], np.where(behind, local.max(1), -np.inf)
                )
    else:
        z = face.depth(points, np.array([0.0, 0.0, 1.0]))
    distance = points[:, 2] - z
    valid = np.isfinite(distance) & (abs(distance) < 0.4 * np.ptp(y))
    if not valid.any():
        raise ValueError("No forehead under the fringe")
    bound = np.full(len(y), np.inf)
    row = (points[valid, 1] - y[0]) / step
    for ids in (np.floor(row), np.ceil(row)):
        np.minimum.at(
            bound, ids.astype(int).clip(0, len(y) - 1), distance[valid] - clearance
        )
    mask = np.isfinite(bound)
    limit = np.interp(y, y[mask], bound[mask])
    # The part stays bedded in the cap. Ease off near the tips so a
    # short free fibre can retain its turn without driving its neighbours.
    t = (y - y[0]) / np.ptp(y)
    if support:
        # A unilateral pull leaves an already piercing branch on the
        # wrong side. Allow the same solve to lift it over the underlying
        # bank. Anchor both measured endpoints and keep its taper.
        covered = np.isfinite(inside)
        obstacle = np.zeros_like(y)
        row = (points[covered, 1] - y[0]) / step
        for ids in (np.floor(row), np.ceil(row)):
            np.minimum.at(
                obstacle,
                ids.astype(int).clip(0, len(y) - 1),
                points[covered, 2] - inside[covered],
            )
        free = ease(0, 0.26, t) * (1 - ease(0.76, 1, t))
        limit = np.maximum(limit, 0) + obstacle * free
        target = np.maximum(limit, 0) * ease(0, 0.4, t)
    else:
        target = limit * ease(0, 0.17, t) * (1 - ease(0.82, 1, t))
    eye = np.eye(len(y))
    bend = np.diff(eye, n=2, axis=0) * (softness * (len(y) - 1)) ** 2
    weights = np.where(mask, 1.0, 0.05)
    weights[:2] = 100.0
    # NNLS solves for slack between the allowable and actual pull.
    matrix = np.vstack([weights[:, None] * eye, bend])
    slack = nnls(matrix, np.r_[weights * (limit - target), bend @ limit])[0]
    field = CubicSpline(y, limit - slack, bc_type="natural")

    root = max(s.rails[0, :, 1].max() for s in sheets)

    def carry(p):
        q = p.copy()
        yq = np.clip(p[..., 1], y[0], y[-1])
        # Let the transverse margins turn over the brow. A uniform
        # translation would lose the silhouette of the centre of the fan.
        side = np.clip(abs(p[..., 0] - mid) / half, 0, 1)
        pull = field(yq) * ease(0, 0.12, (yq - root) / np.ptp(y))
        q[..., 2] -= pull - wrap * (1 - side**2) * np.maximum(pull, 0)
        return q

    yield from rebuild(sheets, carry, envelope)


def rebuild(sheets, carry, envelope, *, overlap=None):
    """Transport the two edges and camber, then reconstruct thin sections."""
    from tools.portrait.comb_sheet import Sheet

    for i, s in enumerate(sheets):
        banks = carry(s.rails)
        middle = carry(s.points[:, s.points.shape[1] // 2])
        if overlap is not None and i < len(overlap):
            extra = overlap[i]
            banks[:, :, 0] += extra
            middle[:, 0] += extra.mean(1)
        axis = banks.mean(axis=1)
        width = banks[:, 1] - banks[:, 0]
        bow = middle - axis
        shift = s.labels[:, [0, -1]].mean(1)
        survive = (s.labels[:, -1] - s.labels[:, 0]) * 0.5
        moved = Sheet(
            axis, width, bow, carry(s.tip), survive, shift, s.release, envelope
        )
        moved.interval = s.interval
        yield moved


def overlap_for_lift(sheets, carry, yaw):
    """Preserve the lap of two neighbouring banks seen obliquely.

    A depth difference dz consumes tan(yaw)*dz of projected overlap.
    Move the facing margin of the advancing bank by that amount while
    keeping the outside contour of the fan fixed. Match by height, not
    by vertex index, since adjacent locks may have different lengths.
    """
    if not 0 <= yaw < 75:
        raise ValueError("Expected an oblique viewing range")
    slope = np.tan(np.radians(yaw))
    offsets = [np.zeros(s.rails.shape[:2]) for s in sheets]
    for i in range(len(sheets) - 1):
        for src, dst, side in [(i, i + 1, 1), (i + 1, i, 0)]:
            left = sheets[src]
            rail = left.rails[:, side]
            other = sheets[dst].rails[:, 1 - side]
            start = np.argmin(other[:, 1])
            other = other[start:]
            order = np.argsort(other[:, 1])
            rise = carry(rail)[:, 2] - rail[:, 2]
            near = carry(other)[:, 2] - other[:, 2]
            extra = rise - np.interp(rail[:, 1], other[order, 1], near[order])
            # Taper on material length; a single terminal vertex cannot
            # be made wider to pay for an earlier overlap.
            fade = 1 - ease(left.t[left.release], 1, left.t)
            lap = fair_samples(np.maximum(0.0, extra), 0.04)
            offsets[src][:, side] = (2 * side - 1) * slope * np.maximum(0.0, lap) * fade
    return offsets


def loft_to_outline(
    sheets, height, outline, envelope, *, gain=0.56, smoothing=0.075, primary=0, yaw=40
):
    """Spread the *paths* between the fixed bed and an observed outer arc.

    Use one ordered depth map for the fan. The inner quarter is seated.
    Neither section thickness nor terminal width is used to fill a gap.
    """
    from scipy.optimize import lsq_linear

    height = np.asarray(height, float)
    if (
        len(height) < 5
        or np.any(np.diff(height) <= 0)
        or not np.isfinite(outline).all()
        or not 0 < gain <= 1
        or not 0 < smoothing < 1
    ):
        raise ValueError("Expected ordered profile stations and positive compliance")
    theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    xyz = np.vstack([s(s.t, theta).reshape(-1, 3) for s in sheets])
    rows = np.rint((xyz[:, 1] - height[0]) / np.ptp(height) * (len(height) - 1)).astype(
        int
    )
    valid = (rows >= 0) & (rows < len(height))
    lower = np.full(len(height), np.inf)
    upper = np.full(len(height), -np.inf)
    np.minimum.at(lower, rows[valid], xyz[valid, 2])
    np.maximum.at(upper, rows[valid], xyz[valid, 2])
    seen = upper > lower
    if seen.sum() < 5:
        raise ValueError("Profile misses the hair")
    lo, hi = [np.interp(height, height[seen], a[seen]) for a in (lower, upper)]
    # Fit a smooth nonnegative relative spread. Camera noise and the
    # abrupt end of a wisp must not be imprinted in the next layer.
    bed = fair_samples(lo + 0.18 * (hi - lo), smoothing * 0.65, pin=False)
    reach = hi - bed
    scale = np.ptp(height)
    t = (height - height[0]) / scale
    # After the main banks branch, restore their individual tip gestures.
    # A late push on the outer arc would pry the tips off the inner bank.
    release = np.mean([s.rails[s.release, :, 1].mean() for s in sheets])
    split = np.clip((release - height[0]) / scale, 0.32, 0.74)
    active = seen * ease(0, 0.26, t) * (1 - ease(split, 0.96, t))
    a = np.diag(reach / scale)
    bend = np.diff(np.eye(len(t)), 2, axis=0) * ((len(t) - 1) * smoothing) ** 2
    mat = np.vstack((a, bend * np.max(reach) / scale))
    target = np.r_[active * (outline - hi) / scale, np.zeros(len(bend))]
    solution = lsq_linear(mat, target, bounds=(0, gain), tol=1.0e-12)
    if not solution.success:
        raise ValueError("Unresolved hair profile")
    base = CubicSpline(height, bed, bc_type="natural")
    # An outer flyaway must inherit the lift of the main surface,
    # otherwise an already detached tip magnifies the volume correction.
    arc = CubicSpline(
        height, fair_samples(reach, smoothing, pin=False), bc_type="natural"
    )
    spread = CubicSpline(height, solution.x, bc_type="natural")

    def carry(p):
        v = p.copy()
        h = p[..., 1].clip(height[0], height[-1])
        u = (h - height[0]) / scale
        distance = np.maximum(0, p[..., 2] - base(h))
        width = 0.035 * scale
        # C2 onset at the contact surface. The derivative in depth
        # remains positive, retaining the order of overlapping paths.
        band = np.maximum(width, 0.81 * arc(h))
        growth = (
            distance
            * ease(0, width, distance)
            / (1 + (distance / band) ** 6) ** (1 / 6)
        )
        v[..., 2] += (
            growth
            * spread(h).clip(0, gain)
            * ease(0, 0.21, u)
            * (1 - ease(split + 0.055, 0.97, u))
        )
        return v

    overlap = overlap_for_lift(sheets[:primary], carry, yaw)
    yield from rebuild(sheets, carry, envelope, overlap=overlap)


class OpenComb:
    """Two boundary strokes and one crown height per transverse station.

    Each interval of a single ordered parting owns all of its fibres. The
    overlapping margins are the turned edges of adjacent intervals. No
    independent centre curves or supporting volume are needed.
    """

    def __init__(self, left, right, rise, borders, lap, crest=0):
        y = left[:, 1]
        borders = np.asarray(borders, float)
        if (
            not np.all(np.diff(y) > 0)
            or not np.allclose(y, right[:, 1])
            or borders[0] != 0
            or borders[-1] != 1
            or min(np.diff(borders)) <= 0
            or not 0 < lap < 1
        ):
            raise ValueError("Invalid open comb")
        self.top, self.bottom = y[[0, -1]]
        stations = np.linspace(self.top, self.bottom, 97)
        # Fair both limiting strokes together. Fairing each branch on its
        # own arc length would separate the margins before the fork.
        raw = CubicSpline(y, np.c_[left, right, rise], bc_type="natural")(stations)
        chart = fair_samples(raw, 0.067)
        # A part can turn upwards before falling. Parameterise by the
        # unlifted comb, so two points at the same height are distinct.
        r = (stations - self.top) / (0.11 * (self.bottom - self.top))
        self.lift = crest * r * np.exp(1 - r)
        chart[:, [1, 4]] -= self.lift[:, None]
        self.chart = CubicSpline(stations, chart, bc_type="natural")
        self.offset = None
        gap = np.diff(borders)
        seam = 0.5 * lap * np.minimum(gap[:-1], gap[1:])
        self.lo = borders[:-1] - np.r_[0, seam]
        self.hi = borders[1:] + np.r_[seam, 0]

    def anchor(self, crown, run, embed):
        """Roll over the actual scalp before the frame separates at the temple.

        Find a single admissible lift for the entire root arc. At least one
        lateral bank must remain seated up to the specified material station.
        """
        if not 0 < run < 1 or embed < 0:
            raise ValueError("Invalid attachment length or depth")
        y = self.chart.x
        values = self.chart(y)
        take = ((y - self.top) <= run * (self.bottom - self.top)) & (self.lift > 1.0e-8)
        if not take.any():
            return 1.0
        edges = values[take, :6].reshape(-1, 3)
        surface = crown.depth(edges, np.array([0.0, -1.0, 0.0]))
        gap = (-edges[:, 1] - surface).reshape(-1, 2).min(1)
        if not np.isfinite(gap).all():
            raise ValueError("Parting outside the crown")
        keep = float(np.clip(1 - np.max((gap + embed) / self.lift[take]), 0, 1))
        values[:, [1, 4]] += ((1 - keep) * self.lift)[:, None]
        self.lift *= keep
        self.chart = CubicSpline(y, values, bc_type="natural")
        return keep

    def seat(self, face, direction, allowance):
        """One contact solve across the fan, before allocating any branches."""
        from scipy.optimize import nnls

        axis = unit(np.asarray(direction, dtype=float))
        y = self.chart.x
        a = self.chart(y)
        start = a[:, :3]
        span = a[:, 3:6] - start
        outward = unit(np.cross(span, [0, 1, 0]))
        s = np.linspace(0, 1, 33)[None, :, None]
        shell = (
            start[:, None]
            + s * span[:, None]
            + 4 * s * (1 - s) * (a[:, 6:] * outward)[:, None]
        )
        p = shell.reshape(-1, 3)
        bound = face.depth(p, axis) + allowance - p @ axis
        bound = np.maximum(0, bound.reshape(len(y), -1).max(axis=1))
        # Minimise distance plus integrated curvature subject to a lower
        # bound. Translate the entire section, keeping widths and laps.
        eye = np.eye(len(y))
        bending = np.diff(eye, n=2, axis=0) * (0.117 * (len(y) - 1)) ** 2
        objective = np.vstack([eye, bending])
        delta = nnls(objective, -objective @ bound)[0] + bound
        self.offset = CubicSpline(y, delta[:, None] * axis, bc_type="natural")
        return float(delta.max())

    def bank(self, y, interval, lift):
        values = self.chart(y)
        a = values[:, :3]
        span = values[:, 3:6] - a
        if self.offset is not None:
            a = a + self.offset(y)
        if not 0 <= interval[0] < interval[1] <= 1:
            raise ValueError("Outside parent parting")
        normal = unit(np.cross(span, [0, 1, 0]))
        fraction = (y - self.top) / (self.bottom - self.top)
        # Layer height starts at zero inside the part, then follows
        # the local transverse normal, never the camera or another lock.
        elevation = ease(0, 0.36, fraction)[:, None] * lift

        def follow(s):
            return a + s * span + normal * (4 * s * (1 - s) * values[:, 6:] + elevation)

        l, r = map(follow, interval)
        mid = follow(np.mean(interval))
        center = (l + r) * 0.5
        edge = r - l
        roll = unit(np.cross(edge, np.gradient(center, y, axis=0)))
        # Preserve a subtle rolled edge even inside a flat parent.
        arch = mid - center + 0.024 * norm(edge) * roll
        return center, edge, arch

    def branch(self, index, leave, controls, tip, lean, lift, envelope, *, margin=None):
        if not (self.top < leave <= self.bottom and -1 < lean < 1):
            raise ValueError("Invalid release station or lean")
        lo, hi = self.lo[index], self.hi[index]
        if margin is not None:
            x, z = margin
            if not 0 <= x < z <= 1:
                raise ValueError("Invalid subinterval")
            lo, hi = lo + x * (hi - lo), lo + z * (hi - lo)
        y = np.linspace(self.top, leave, 73)
        bank = self.bank(y, (lo, hi), lift)
        sheet = release_sheet(y, *bank, controls, tip, lean, envelope)
        sheet.interval = (lo, hi)
        return sheet
