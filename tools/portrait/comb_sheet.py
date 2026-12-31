"""Carry overlapping fibre strips on one material chart, then release their ends."""

import numpy as np
from scipy.interpolate import CubicSpline

from tools.portrait.family import ease
from tools.portrait.hair_stream import along, parallel
from tools.portrait.rail_section import RailSection, norm, unit


class Comb:
    """Lateral limits belong to pairs of neighbours, including at the wrap.
    Rows store height, centre, two radii, phase and differential comb angle.
    These are constraints on fibres. No supporting solid is emitted.
    """

    def __init__(self, sections, shares, lap):
        rows = np.asarray(sections, float)
        mass = np.asarray(shares, float)
        if len(mass) < 4 or min(mass) <= 0 or not np.isclose(sum(mass), 1):
            raise ValueError("Expected a full set of ordered root shares")
        if not 0.04 < lap < 0.5 or rows.shape[1] != 7 or rows[:, 3:5].min() <= 0:
            raise ValueError("Invalid comb or overlap")
        self.lap = lap
        self.start, self.stop = rows[[0, -1], 0]
        self.chart = CubicSpline(rows[:, 0], rows[:, 1:], bc_type="natural")
        self.mass = np.r_[0, np.cumsum(mass)]
        self.mass[-1] = 1
        self.uniform = np.linspace(0, 1, len(mass) + 1)

    def divisions(self, height):
        h = np.atleast_1d(height)
        if h.min() < self.start or h.max() > self.stop:
            raise ValueError("Outside combed interval")
        _, _, rx, rz, phase, bend = self.chart(h).T
        if np.min(np.minimum(rx, rz)) <= 0 or max(abs(bend)) > 40:
            raise ValueError("Comb pinches or doubles back")
        # Order-preserving circular map. Its derivative is >= 1 - |bend| in radians.
        mix = 0.53 * (1 - ease(self.start, self.stop, h)) + 0.10
        a = np.radians(phase)[:, None] + 2 * np.pi * (
            self.uniform + mix[:, None] * (self.mass - self.uniform)
        )
        return a + np.radians(bend)[:, None] * np.cos(a)

    def interval(self, height, i):
        a = self.divisions(height)
        widths = np.diff(a, axis=1)
        # Both sides of a seam budget the same overlap. Even a very thin
        # neighbouring strip cannot eclipse the whole of a broad one.
        lap = 0.5 * self.lap * np.minimum(widths, np.roll(widths, 1, axis=1))
        return a[:, i] - lap[:, i], a[:, i + 1] + lap[:, (i + 1) % widths.shape[1]]

    def bank(self, height, i):
        h = np.atleast_1d(height)
        lo, hi = self.interval(h, i)
        x, z, rx, rz, _, _ = self.chart(h).T
        angle = (lo + hi) * 0.5

        def at(a):
            return np.c_[x + rx * np.sin(a), h, z + rz * np.cos(a)]

        mid = at(angle)

        def side(a):
            return unit(np.c_[np.sin(a) / rx, np.zeros_like(x), np.cos(a) / rz])

        arc = norm(at(hi) - at(lo))
        # The leading edge travels on top. Bury only the trailing edge
        # under the next sheet. The full gap is shared across the lap.
        # Use the actual surface normals at the two seams. A direction
        # taken at the middle loses lateral clearance as the comb turns.
        left = at(lo) + 0.014 * arc * side(lo)
        right = at(hi) - 0.078 * arc * side(hi)
        chord = (left + right) * 0.5
        return chord, right - left, mid - chord

    def release(self, i, height, control, tip, lean, *, envelope):
        if not self.start < height < self.stop or not -1 < lean < 1:
            raise ValueError("Invalid departure")
        h = np.linspace(self.start, height, 73)
        center, wide, bow = self.bank(h, i)
        return release_sheet(h, center, wide, bow, control, tip, lean, envelope)


def release_sheet(stations, center, wide, bow, control, tip, lean, envelope):
    """Detach a material interval, preserving the motion and roll of its parent."""
    # Use the derivative of the incoming material, not a second guide.
    v = unit(CubicSpline(stations, center)(stations[-1], 1))
    length = np.linalg.norm(tip - center[-1])
    control = np.asarray(control, float)
    if length < 1e-6 or np.linalg.norm(tip - control.reshape(-1, 3)[-1]) < 1e-6:
        raise ValueError("Degenerate exit")
    u = np.linspace(0, 1, 161)[:, None]
    a = center[-1]
    if control.ndim == 2:
        chain = np.vstack([a, control, tip])
        knots = along(chain)
        trace = CubicSpline(knots, chain, bc_type=((1, v), "natural"))
        free = trace(u[:, 0] * knots[-1])
    else:
        b = a + 0.41 * length * v
        free = (
            (1 - u) ** 3 * a
            + 3 * u * (1 - u) ** 2 * b
            + 3 * u * u * (1 - u) * control
            + u**3 * tip
        )
    arc = along(free)
    # Sample until just before the planned pole. Keep the last tangent
    # aligned to the two-view tip pick, irrespective of parent width.
    s = np.linspace(0, 1 - min(0.008, 0.39 / arc[-1]), 65)
    end = CubicSpline(arc / arc[-1], free)(s)
    raw = np.vstack([center, end[1:]])
    dist = along(raw)
    joint = len(center) - 1
    start_width = float(np.linalg.norm(wide[-1]))
    # Spread the change of heading over physical length on both banks.
    # Extend the last tangent instead of padding a stationary tip.
    from scipy.ndimage import gaussian_filter1d

    total = dist[-1] + (1 - s[-1]) * arc[-1]
    at = np.linspace(0, total, 257)

    def bend(p, terminal, radius):
        q = CubicSpline(
            np.r_[dist, total], np.vstack([p, terminal]), bc_type="natural"
        )(at)
        # Odd extension at each pinned end.
        extended = np.vstack([2 * q[0] - q[:0:-1], q, 2 * q[-1] - q[-2::-1]])
        blur = gaussian_filter1d(extended, radius / at[1], axis=0)[256:513]
        weight = ease(-3 * radius, -radius, dist - dist[joint])[:, None]
        return p + weight * (CubicSpline(at, blur)(dist) - p)

    radius = min(0.225 * start_width, 0.185 * arc[-1])
    path = bend(raw, tip, radius)
    # Continue the whole transverse frame through the split. Turning
    # the end frame at the first free row can invert the inside edge.
    before = dist - dist[joint]
    direction = unit(np.gradient(path, dist, axis=0))
    anchor = np.searchsorted(before, -1.6 * radius)
    broad = np.vstack([wide, np.tile(wide[-1], (len(s) - 1, 1))])
    normal = unit(np.cross(broad[anchor], direction[anchor]))
    across, n = parallel(path, normal, anchor)
    cant = unit(broad[anchor]) @ direction[anchor]
    cross = (
        across
        + cant
        / np.sqrt(1 - cant * cant)
        * direction
        * (1 - ease(-radius, 0.70 * arc[-1], before))[:, None]
    )
    mix = ease(-2.3 * radius, 1.55 * radius, before)[:, None]
    x = unit(
        bend(unit(broad) * (1 - mix) + mix * unit(cross), across[-1], radius * 0.67)
    )
    # Clip the roll rate on the inside of a turn by reducing the
    # width ahead of it. The controls are the last material section
    # and the terminal width derivative, independent of sample count.
    rate = (np.linalg.norm(wide[-1]) - np.linalg.norm(wide[-2])) / (
        dist[joint] - dist[joint - 1]
    )
    initial = np.clip(rate * arc[-1] / start_width, -1.6, 0.35)
    final = min(0.47 * arc[-1] / start_width, 1.55)
    remain = (1 - s) ** 2 * (1 + (2 + initial) * s) + final * (1 - s) * s * s
    width = np.r_[norm(wide).ravel(), start_width * remain[1:]]
    speed = np.gradient(path, dist, axis=0)
    rotation = np.gradient(x, dist, axis=0)
    pressure = width * abs((speed * rotation).sum(1)) / (speed * speed).sum(1)
    spread = np.exp(-(((dist[:, None] - dist[None, :]) / (radius * 1.6)) ** 2))
    stress = (spread * pressure).max(1) * ease(-2.4 * radius, radius, before)
    width /= (1 + (stress / 1.44) ** 6) ** (1 / 6)
    width = bend(width[:, None], [0], 0.68 * radius)
    if np.any(width <= 0):
        raise ValueError("Invalid seam width")
    # Fairing an arc changes its last derivative. Reserve the end
    # using distance to the actual point, so the folded overlap is
    # free to stay broad but its exit cannot turn into a round cap.
    reach = np.linalg.norm(path - tip, axis=1)
    last = ease(0.57, 0.97, (dist - dist[joint]) / arc[-1])
    taper = 0.49 * reach
    width = width + last[:, None] * (np.minimum(width, taper[:, None]) - width)
    # A material label can only disappear once.
    survive = np.ones(len(path))
    survive[joint:] = np.minimum.accumulate(width[joint:, 0] / width[joint, 0])
    shift = (1 - survive) * lean
    # Bias the surviving fibres towards the leading edge without
    # displacing the traced point or turning it back on itself.
    path += width * x * (shift * 0.24)[:, None]
    arch = np.vstack(
        [bow / norm(wide), np.tile(bow[-1] / start_width, (len(s) - 1, 1))]
    )
    arch = arch + ease(-radius, 0.64 * arc[-1], before)[:, None] * (0.042 * n - arch)
    arch = width * bend(arch, 0.042 * n[-1], 0.8 * radius)
    wide = width * x
    return Sheet(path, wide, arch, tip, survive, shift, len(center) - 1, envelope)


class Sheet(RailSection):
    """A thin closed strip with asymmetric overlapping margins."""

    packing_radius = None

    def __init__(self, path, wide, bow, tip, survive, shift, release, envelope):
        arc = along(path)
        self.t = arc / arc[-1]
        self.tip = tip
        self.release = release
        self.rails = (
            path[:, None] + wide[:, None] * np.array([-0.5, 0.5])[None, :, None]
        )
        super().__init__(self.t, self.rails, camber=0, radius=4, ratio=0.034)
        # Only the part of camber normal to the chord contributes depth.
        # A bounded shear plus a small round bevel keeps both sides thin.
        a = unit(wide)
        bow = bow - a * (bow * a).sum(1, keepdims=True)
        cap = envelope - 0.043
        if cap <= 0:
            raise ValueError("Insufficient depth for rolled edges")
        ratio = norm(bow) / norm(wide)
        self.arc = CubicSpline(
            self.t, bow / (1 + (ratio / cap) ** 10) ** 0.1, bc_type="natural"
        )
        self.labels = shift[:, None] + survive[:, None] * np.linspace(-1, 1, 17)
        self.points = (
            path[:, None]
            + 0.5 * wide[:, None] * np.linspace(-1, 1, 17)[None, :, None]
            + self.arc(self.t)[:, None]
            * (1 - np.linspace(-1, 1, 17)[None, :, None] ** 2)
        )

    def material(self, u, t, interval):
        """Map local cross-section coordinates onto their surviving root fibres."""
        left, right = interval
        if not 0 <= left < right <= 1:
            raise ValueError("Invalid root span")
        lo = np.interp(t, self.t, self.labels[:, 0])
        hi = np.interp(t, self.t, self.labels[:, -1])
        return left + (right - left) * (0.5 + 0.5 * (lo + u * (hi - lo)))

    def __call__(self, t, angles, side=1):
        c, w, x, b = self.frame(t)
        radius = 0.031
        if self.packing_radius is not None:
            release = self.t[self.release]
            radius = radius + (self.packing_radius - radius) * (
                1 - ease(release, 1, t[:, None])
            )
        u = np.sin(angles)[None, :, None]
        v = np.cos(angles)[None, :, None]
        return (
            c[:, None]
            + (0.5 * w * x)[:, None] * u
            + self.arc(t)[:, None] * (1 - u * u)
            + (radius * w * b)[:, None] * v * side
        )
