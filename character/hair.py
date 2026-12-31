"""Order-preserving comb, with an actual mesh fork at each release station.

Angles live on an unwrapped scalp. An envelope is a coordinate transform only.
There is no support mesh in the output. One root sheet can have many free ends.
"""

from collections import defaultdict

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from core.groom.elastic import sweep_path
from core.mesh import Mesh, cells, smooth, split, unit

from .body import boundary

NAMES = {
    "hairline": "Hairline",
    "front": "Fringe",
    "temple": "Temple",
    "side": "Sides",
    "back": "Back",
    "crown": "Crown",
    "tail": "Tail",
    "wisp": "Wisp",
    "sweep": "Sweep",
    "lock": "Locks",
}


def register_ribbons(plan, book):
    """Register measured boundaries, forks and tips in a single drawing."""
    x0, y0 = book["origin"]
    scale = book["scale"]
    seen = set()
    for spec in plan["ribbons"]:
        k = spec["root"]
        if k in seen or not 0 <= k < len(plan["locks"]):
            raise ValueError("Bad measured lock index")
        seen.add(k)
        lock = plan["locks"][k]

        def convert(rows):
            p = (np.asarray(rows, float) - [y0, x0, x0]) / scale
            if (
                len(p) < 3
                or not np.all(np.diff(p[:, 0]) > 0)
                or not np.isfinite(p).all()
                or (p[:, 1] > p[:, 2]).any()
            ):
                raise ValueError(
                    "Expected descending ribbon stations and ordered left/right edges"
                )
            return p

        trunk = convert(spec["trunk"])
        leaves = [convert(q) for q in spec["branches"]]
        if "roundedBranch" in spec and spec["roundedBranch"] not in range(len(leaves)):
            raise ValueError("Unknown tapered branch")
        if len(leaves) != len(lock) - 2:
            raise ValueError("Unmatched observed branches")
        lock[1] = float(trunk[-1, 0])
        start = trunk[-1, 1]
        for tip, q in zip(lock[2:], leaves, strict=True):
            if not np.allclose(q[0, :2], [lock[1], start]) or q[-1, 1] != q[-1, 2]:
                raise ValueError("Ribbon must share its fork and end at a single tip")
            tip[0] = float(q[0, 2] - start)
            tip[1] = float(q[-1, 0])
            start = q[0, 2]
        if not np.isclose(start, trunk[-1, 2]):
            raise ValueError("Incomplete fork width")
        spec["trunk"] = trunk.tolist()
        spec["branches"] = [q.tolist() for q in leaves]
    if any(a["root"] in seen for a in plan.get("aim", [])):
        raise ValueError("Measured ribbons already determine their tips")


class Meridian:
    def __init__(self, plan):
        self.part = np.asarray(plan["part"], float)
        self.top = self.part[1]
        rows = np.asarray(plan["sections"], float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 4
            or len(rows) < 2
            or rows[0, 0] <= self.top
            or np.any(rows[:, 1:] <= 0)
            or not np.isfinite(rows).all()
        ):
            raise ValueError(
                "sections must contain increasing [y,halfWidth,front,back]"
            )
        self.equator = rows[0, 0]
        self.bottom = rows[-1, 0]
        self.height = self.equator - self.top
        self.profile = PchipInterpolator(rows[:, 0], rows[:, 1:], axis=0)
        self.continuous = plan.get("surface") == "continuous"
        self.ribbons = {item["root"]: item for item in plan.get("ribbons", [])}
        if self.continuous:
            self.profile = CubicSpline(
                rows[:, 0], rows[:, 1:], axis=0, bc_type=((1, np.zeros(3)), "natural")
            )
        self.start = plan.get("depth", 0)
        self.lift = np.asarray(plan.get("relief", [4.2] * len(plan["locks"])), float)
        self.rear = None
        self.side_edges = {}
        if plan.get("rearGuide"):
            # Fit the *outside* of the bob from the side view. Squared
            # distance gives a smooth pole even on a non-elliptical skull.
            y, radius = np.asarray(plan["rearGuide"], float).T
            if y[0] <= self.top or y[-1] >= self.bottom or min(radius) <= 0:
                raise ValueError("Rear guide outside crown and tips")
            radius = (
                radius + self.part[2] - (self.start + np.median(self.lift) * 0.5 + 0.94)
            )
            from scipy.interpolate import make_smoothing_spline

            # Quantisation of a side drawing is not a series of ledges.
            # Keep the pole exact and regularise curvature over two rows.
            self.rear = make_smoothing_spline(
                np.r_[self.top, y, self.bottom],
                np.r_[0, radius**2, (rows[-1, 3] + self.part[2]) ** 2],
                w=np.r_[1e5, np.ones(len(y)), 1],
                lam=1.6 * np.median(np.diff(y)) ** 3,
            )
        if self.lift.shape != (len(plan["locks"]),) or not np.isfinite(self.lift).all():
            raise ValueError("Specify one relief value per root")
        knots = np.asarray(plan["tracks"], float)
        if knots.shape[1] != len(plan["locks"]) + 2 or len(knots) < 2:
            raise ValueError("Each track needs y and one more boundary than roots")
        if not np.all(np.diff(knots[:, 1:], axis=1) > 0):
            raise ValueError("Crossed scalp tracks")
        if not np.allclose(knots[:, -1] - knots[:, 1], 360):
            raise ValueError("Scalp tracks must cover one full revolution")
        self.rows = knots[:, 0]
        self.angles = np.deg2rad(knots[:, 1:])
        if self.continuous:
            self.flow = PchipInterpolator(self.rows, self.angles, axis=0)
            if (
                np.diff(
                    self.flow(np.linspace(self.rows[0], self.rows[-1], 256)), axis=-1
                )
                <= 0
            ).any():
                raise ValueError("Overtaking hair boundaries between stations")
        self.taper = float(plan.get("falloff", 2.85))
        if not 1 <= self.taper <= 5:
            raise ValueError("Invalid taper")
        self.lap = float(plan.get("overlap", 0.14))
        if not 0 <= self.lap <= 0.42:
            raise ValueError("Invalid seam overlap")

        self.tip_power = float(plan.get("tipPower", 1))
        if not 1 <= self.tip_power <= 2:
            raise ValueError("Invalid terminal taper")

        self.flow_length = plan.get("flowLength", 0)
        self.sweeps = {}
        self.crown = None
        if "line" in plan.get("crown", {}):
            from .crown import Crown

            self.crown = Crown(self, plan["crown"])

    def sweep(self, k, fork, y, u):
        # Elevation varies rapidly near the crown. Use meridian distance
        # and unwrap the scalp seam before fitting both banks together.
        if k not in self.sweeps:
            total = self.distance(fork)
            distance = np.linspace(0, total, 97)
            h = (
                self.top
                + self.height
                * (1 - np.cos(np.minimum(np.pi / 2, distance / self.height)))
                + np.maximum(0, distance - self.height * np.pi / 2)
            )
            left, right = self.span(h, k)
            a = self.observed(
                k,
                None,
                h[:, None],
                np.array([0.0, 1.0]),
                np.column_stack([left, right]),
            )
            spec = self.ribbons.get(k, {})
            pins = spec.get("flowPins", {})
            flow = np.unwrap(a, axis=0)
            for bank in (0, 1):
                indices = pins.get("left" if bank == 0 else "right", [])
                if any(j not in range(len(spec["trunk"])) for j in indices):
                    raise ValueError("Unknown ribbon station for flow pin")
                fixed = [np.argmin(abs(h - spec["trunk"][j][0])) for j in indices]
                flow[:, bank] = sweep_path(
                    flow[:, bank], total, self.flow_length, fixed
                )
            if np.any(flow[:, 1] <= flow[:, 0]):
                raise ValueError("Crossed edges along hair sweep")
            self.sweeps[k] = CubicSpline(distance, flow, bc_type="natural")
        lo, hi = np.moveaxis(self.sweeps[k](self.distance(y)), -1, 0)
        if k in self.ribbons:
            # At a measured fork, material positions are linear in front X.
            return np.arcsin(np.sin(lo) * (1 - u) + np.sin(hi) * u)
        return lo * (1 - u) + hi * u

    def distance(self, y):
        return self.height * np.arccos(
            np.clip((self.equator - y) / self.height, 0, 1)
        ) + np.maximum(0, y - self.equator)

    def remaining(self, t):
        return (1 - t**self.taper) ** self.tip_power

    def tracks(self, y):
        if self.continuous:
            return self.flow(np.clip(y, self.rows[0], self.rows[-1]))
        # Convex combinations of ordered cross sections preserve order.
        hi = np.searchsorted(self.rows, y).clip(1, len(self.rows) - 1)
        lo = hi - 1
        s = smooth(self.rows[lo], self.rows[hi], y)[..., None]
        return self.angles[lo] * (1 - s) + self.angles[hi] * s

    def head(self, y, a):
        c = np.clip((self.equator - y) / self.height, 0, 1)
        ring = np.sqrt(1 - c * c)
        x, zf, zb = np.moveaxis(self.profile(y.clip(self.equator, self.bottom)), -1, 0)
        sn, cs = np.sin(a), np.cos(a)
        z = (zf + zb) * 0.5
        shift = (zf - zb) * 0.5
        crown = 1 - smooth(0, 1, ring)
        p = np.stack(
            [
                x * sn * ring + crown * self.part[0],
                y,
                (shift + z * cs) * ring + crown * self.part[2],
            ],
            -1,
        )
        n = unit(np.stack([sn * ring, -c, cs * ring], -1))
        if self.rear is not None:
            target = self.part[2] - np.sqrt(np.maximum(self.rear(y), 0))
            current = -zb * ring + crown * self.part[2]
            p[..., 2] += (target - current) * smooth(0.0, 1.0, -cs)
        return p, n, ring

    def span(self, y, k):
        angles = self.tracks(y)
        d = np.diff(angles, axis=-1)
        lap = 0.5 * self.lap * np.minimum(d, np.roll(d, 1, axis=-1))
        return angles[..., k] - lap[..., k], angles[..., k + 1] + lap[
            ..., (k + 1) % d.shape[-1]
        ]

    def support(self, x, y, z):
        from scipy.ndimage import map_coordinates

        xy = np.stack([y, x + 320], axis=0)
        return map_coordinates(
            self.clearance, xy.reshape(2, -1), order=1, mode="nearest"
        ).reshape(x.shape) * smooth(35, 76, z)

    def edge_depth(self, k, y, u):
        """Place a measured inner temple edge without changing front XY.

        The opposite seam stays on the shared hair surface. Both faces
        and all branches inherit the same smooth depth change at a fork.
        """
        spec = self.ribbons.get(k, {})
        if "profileEdge" not in spec:
            return 0.0
        if k not in self.side_edges:
            from .fitting import table

            h, z = table(spec["profileEdge"]).T
            if len(h) < 4:
                raise ValueError("Need a temple edge with entry and release")
            trunk = np.asarray(spec["trunk"])
            inner = 0 if trunk[-1, 1] > 0 else 1
            path = np.asarray(spec["branches"][0 if inner == 0 else -1])
            if h[0] < trunk[1, 0] or h[-1] > path[-1, 0]:
                raise ValueError("Trace the side edge inside the registered ribbon")
            a = self.observed(k, None, h, inner, 0)
            b = self.observed(k, 0 if inner == 0 else -1, h, inner, 0)
            p, n, ring = self.head(h, np.where(h > trunk[-1, 0], b, a))
            dz = z - p[:, 2] - n[:, 2] * (self.start * ring**2 + 0.48 * ring)
            dz[[0, -1]] = 0
            curve = CubicSpline(h, dz, bc_type="clamped")
            self.side_edges[k] = (inner, h, curve)
        inner, h, curve = self.side_edges[k]
        return curve(np.clip(y, h[0], h[-1])) * smooth(0, 1, u if inner else 1 - u)

    def observed(self, k, child, y, u, angle):
        if k not in self.ribbons:
            return angle
        spec = self.ribbons[k]
        path = np.asarray(spec["trunk"] if child is None else spec["branches"][child])
        yy = y.clip(path[0, 0], path[-1, 0])
        if child is not None and child == spec.get("roundedBranch"):
            # Fit the centre trajectory and a single diminishing width.
            # A polygon of independent edge observations can widen halfway.
            t = (yy - path[0, 0]) / (path[-1, 0] - path[0, 0])
            u0 = (path[:, 0] - path[0, 0]) / (path[-1, 0] - path[0, 0])
            mid = path[:, 1:].mean(1)
            basis = u0 * (1 - u0)
            curve = (
                basis @ (mid - np.interp(u0, [0, 1], mid[[0, -1]])) / (basis @ basis)
            )
            center = mid[0] + (mid[-1] - mid[0]) * t + curve * t * (1 - t)
            half = 0.5 * (path[0, 2] - path[0, 1]) * (1 - t**1.36)
            left, right = center - half, center + half
        else:
            left, right = np.moveaxis(
                PchipInterpolator(path[:, 0], path[:, 1:], axis=0)(yy), -1, 0
            )
        if (left > right + 1e-6).any():
            raise ValueError("Crossed measured ribbon edges")
        width = self.profile(yy.clip(self.equator, self.bottom))[..., 0]
        ring = np.sqrt(1 - np.clip((self.equator - yy) / self.height, 0, 1) ** 2)
        x = (left + u * (right - left) - self.part[0] * (1 - smooth(0, 1, ring))) / (
            width * ring
        )
        if (abs(x) > 0.997).any():
            raise ValueError("Front ribbon outside measured hair envelope")
        target = np.arcsin(x)
        t = smooth(path[0, 0], path[1, 0], y) if child is None else 1.0
        return angle + t * np.angle(np.exp(1j * (target - angle)))


def release_angle(l, r, u, mid, t, remaining, turn, bow):
    return (
        l
        + (r - l) * (mid + (u - mid) * remaining)
        + np.radians(turn * t * t * (2 - t) + bow * 16 * t * t * (1 - t) ** 2)
    )


def grow(head, k, definition, color, high):
    role, fork, *tips = definition
    support_mode = head.ribbons.get(k, {}).get("support")
    if head.crown and k in head.crown.under:
        support_mode = "under"
    if role not in NAMES or not tips or not head.top + 25 < fork < head.bottom:
        raise ValueError(f"Invalid root or split at {k}")
    # Swept roots terminate along a measured curved hairline. The last row
    # lands on the forehead and closes across its width, without any tips.
    planted = role == "hairline"
    if planted:
        if np.shape(tips) != (1, 2):
            raise ValueError("Hairline requires [leftY,rightY]")
        border = PchipInterpolator([0, 0.5, 1], [tips[0][0], fork, tips[0][1]])
        if min(*tips[0], fork) <= head.top + 25 or max(*tips[0], fork) >= head.bottom:
            raise ValueError("Outside hairline support")
        tips = []
    leaf = np.asarray(tips, float).reshape(-1, 5)
    if leaf.shape != (len(tips), 5) or not np.isfinite(leaf).all():
        raise ValueError("Each tip requires [mass,endY,turn,radial,bow]")
    if (
        np.any(leaf[:, 0] <= 0)
        or np.any(leaf[:, 1] <= fork + 9)
        or np.any(leaf[:, 1] > head.bottom)
    ):
        raise ValueError(f"Invalid tip mass or height at root {k}")
    shares = (
        np.array([0.0, 1.0])
        if planted
        else np.r_[0, np.cumsum(leaf[:, 0]) / leaf[:, 0].sum()]
    )
    # The fork inherits the exact same indices on both skins. A child
    # acquires its own side walls only after the last shared station.
    density = 1.0 if high else 1.56
    lo, hi = head.span(np.asarray(float(fork)), k)
    cols = np.maximum(
        4, np.ceil(np.diff(shares) * (hi - lo) * 178 / (4.7 * density)).astype(int)
    )
    grid = np.concatenate(
        [
            np.linspace(l, r, n, endpoint=False)
            for l, r, n in zip(shares, shares[1:], cols)
        ]
        + [[1.0]]
    )
    guides = []
    chains = []
    rgb = []
    coords = []
    quads = []
    triangles = []
    poles = []
    forks = []
    free = []
    count = 0

    def vertex(rows):
        nonlocal count
        ids = np.arange(count, count + rows)
        count += rows
        return ids

    def pole(p, u, v):
        index = int(vertex(1)[0])
        guides.append(np.array([p, p])[None])
        coords.append([[u, v]])
        rgb.append(np.asarray([color]))
        poles.append(index)
        return index

    def surface(rows, u, child=None):
        y = rows[:, None]
        if planted:
            v = (y - head.top) / (fork - head.top)
            y = y + (border(u) - fork) * v**2
        l, r = head.span(y, k)
        angle = l + (r - l) * u
        remaining = np.ones_like(y)
        offset = 0
        local = u
        release = 0
        if child is not None:
            _, end, turn, radial, bow = leaf[child]
            a, b = shares[child : child + 2]
            t = np.clip((y - fork) / (end - fork), 0, 1)
            # A single material label can be lost only once at the tip.
            remaining = head.remaining(t)
            release = smooth(0, 0.82, t)
            local = (u - a) / (b - a)
            mid = 0.5 * (a + b)
            if head.flow_length and k not in head.ribbons:
                fl, fr = head.span(np.asarray(fork), k)
                el, er = head.span(np.asarray(end), k)
                start = fl + (fr - fl) * mid
                finish = el + (er - el) * mid + np.radians(turn)
                # A free end turns once toward its measured tip. Reapplying
                # the scalp track and bow here would reverse the strand.
                angle = (
                    start
                    + (finish - start) * t**1.85
                    + (fr - fl) * (u - mid) * remaining
                )
            else:
                angle = release_angle(l, r, u, mid, t, remaining, turn, bow)
            offset = radial * t * t * (2 - t)
        if head.flow_length and child is None and not planted:
            angle = head.sweep(k, fork, y, u)
        else:
            angle = head.observed(k, child, y, local, angle)
        y = np.broadcast_to(y, angle.shape)
        fan = head.crown if child is None else None
        if fan:
            height, bearing = fan.sweep(head, k, y, angle, u)
            p, n, physical = head.head(height, bearing)
            if hasattr(head, "flow_review"):
                head.flow_review.record(k, "sweep", p)
            ring = np.sqrt(1 - np.clip((head.equator - y) / head.height, 0, 1) ** 2)
        else:
            p, n, ring = head.head(y, angle)
        # Roll the leading edge over the neighbour's returning edge.
        # The parent arch flattens across the cleft as child arches emerge.
        parent = np.sin(np.pi * u)
        ridge = parent * (1 - release) + np.sin(np.pi * local) * release
        if head.continuous:
            # All locks start on the same outer surface. The seam is a
            # trough with a shared tangent instead of a fixed offset step.
            relief = parent**2 * (1 - release) + np.sin(np.pi * local) ** 2 * release
            half = (0.48 + 0.92 * relief) * ring * remaining
            depth = (head.start + head.lift[k] * relief) * ring**2 * remaining + offset
        else:
            depth = (
                head.start + head.lift[k] * ridge + 4.6 * (0.5 - u)
            ) * ring * remaining + offset
            half = (0.60 + 1.65 * ridge) * ring * remaining
        if fan:
            # Tightly packed roots must fit under the same envelope as
            # the original crown. Limit their arch by the actual width.
            width = np.linalg.norm(p[:, -1] - p[:, 0], axis=-1)[:, None]
            fullness = (
                smooth(0.15, 0.57, physical)
                * smooth(0.93, 0.42, ring)
                * smooth(0, 0.17, ring)
            )
            depth *= np.minimum(1, (physical / np.maximum(ring, 1e-9)) ** 2)
            depth += np.minimum(fan.rise, 0.078 * width) * fullness * ridge**2
            half *= np.minimum(1, physical / np.maximum(ring, 1e-9))
        center = p + n * depth[..., None]
        if fan and k in fan.under:
            center[..., 2] -= (
                fan.rise * smooth(0, 0.17, ring) * smooth(1, 0.4, y / y[-1])
            )
        center[..., 2] += head.edge_depth(k, y, u)
        if hasattr(head, "clearance"):
            center[..., 2] += head.support(p[..., 0], y, p[..., 2])
        if planted:
            z = head.support_surface.depth(
                center.reshape(-1, 3), np.array([0.0, 0.0, 1.0])
            ).reshape(y.shape)
            entering = smooth(0.53, 1, v)
            if not np.isfinite(z[-1]).all():
                raise ValueError("Hairline misses forehead")
            center[..., 2] += (
                np.where(np.isfinite(z), z + 0.72 * half - center[..., 2], 0) * entering
            )
        both = np.stack(
            [center + n * half[..., None], center - n * half[..., None]], axis=2
        )
        if fan and hasattr(head, "flow_review"):
            head.flow_review.record(k, "volume", both[:, :, 0])
        if hasattr(head, "drape") and not planted:
            if fan:
                # The planted sections can rise before they descend. The
                # forehead solve assumes descending free lengths only.
                slide = smooth(0.5 * head.drape.start, head.drape.end, y)
                free_surface = both.copy()
                head.drape.shape(
                    free_surface, role, u, local, release, True, support_mode
                )
                both += (free_surface - both) * slide[..., None, None]
                head.flow_review.record(k, "contact", both[:, :, 0])
                if role in ("front", "temple"):
                    # A collision envelope is a guide. Its contact point
                    # is not a pinned endpoint for the through-fibres.
                    z = both[..., 2].mean(2)
                    span = head.distance(y[-1, 0])
                    curve = sweep_path(z, span, 0.90 * head.flow_length)
                    both[..., 2] += (curve - z)[..., None] * smooth(0.20, 0.60, ring)[
                        ..., None
                    ]
                    head.flow_review.record(k, "support", both[:, :, 0])
            else:
                head.drape.shape(
                    both, role, u, local, release, child is None, support_mode
                )
        if (
            hasattr(head, "undercoat")
            and role in ("temple", "side", "back")
            and not (role == "temple" and hasattr(head, "drape"))
        ):
            head.undercoat.shape(both, role, t if child is not None else 0, ridge)
        if k in head.ribbons and "lining" in head.ribbons[k]:
            # A measured side trace gives the visible rear extent of the
            # fringe. Seat a rounded underside inside the strand, leaving
            # both lateral seams and the projected front face untouched.
            guide = np.asarray(head.ribbons[k]["lining"], float)
            low = both[:, :, 1, 2]
            support = head.support_surface.depth(
                both[:, :, 1, :].reshape(-1, 3), np.array([0.0, 0.0, 1.0])
            ).reshape(y.shape)
            target = np.interp(y, guide[:, 0], guide[:, 1])
            enter = smooth(guide[0, 0], guide[1, 0], y)
            ease = 1 - smooth(guide[-2, 0], guide[-1, 0], y)
            gain = enter * ease * ridge**2
            low -= np.maximum(0, low - np.maximum(target, support + 1.25)) * gain
        tone = (
            0.90
            + 0.078 * ridge
            + 0.023 * np.cos(8 * np.pi * u + 0.7 * k)
            + 0.013 * np.cos(16 * np.pi * u)
            + 0.028 * np.sin(k * 1.84)
            - 0.085 * smooth(196, 340, y)
            + 0.058 * release
        )
        if head.continuous:
            tone = (
                0.936
                + 0.046 * ridge
                + 0.012 * np.cos(8 * np.pi * u + 0.7 * k)
                - 0.055 * smooth(196, 340, y)
                + 0.028 * release
            )
        ids = vertex(y.size).reshape(y.shape)
        guides.append(both.reshape(-1, 2, 3))
        coords.append(
            np.stack(
                [
                    np.broadcast_to(u, y.shape),
                    (y - head.top)
                    / ((fork if planted else np.max(leaf[:, 1])) - head.top),
                ],
                -1,
            ).reshape(-1, 2)
        )
        rgb.append((color * tone[..., None]).reshape(-1, 3))
        return ids

    # Uniform distance along the upper meridian, then physical height.
    arc = np.linspace(0, np.pi / 2, 400)
    dist = np.r_[
        head.height * arc, head.height * np.pi / 2 + head.bottom - head.equator
    ]
    ys = np.r_[head.top + head.height * (1 - np.cos(arc)), head.bottom]
    stop = np.interp(fork, ys, dist)
    stations = np.interp(
        np.linspace(0, stop, max(9, int(stop / (5.5 * density))) + 1)[1:], dist, ys
    )
    strip = head.crown and k not in head.crown.terminal
    if strip:
        root = surface(np.r_[head.top, stations], grid)
        poles.extend(root[0])
        apex = 0
    else:
        tip = head.part
        if head.crown:
            fan = head.crown
            span = fan.start[1]
            x, z = fan.center(span)
            tip = head.head(*fan.coordinates(head, x, z - span))[0]
        apex = pole(tip, 0.5, 0.0)
        root = surface(stations, grid)
        triangles.extend([[apex, a, b] for a, b in zip(root[0], root[0, 1:])])
    quads.append(cells(root))
    idx = 0
    for j, n in enumerate([] if planted else cols):
        last = root[-1, idx : idx + n + 1]
        if j:
            forks.append(int(last[0]))
        u = grid[idx : idx + n + 1]
        idx += n
        _, end, turn, radial, _ = leaf[j]
        m = max(8, int((end - fork) / (3.25 * density)))
        if head.ribbons.get(k, {}).get("roundedBranch") == j:
            m = max(m, 22 if high else 12)
        # Children advance in space independently. They share only the
        # incoming transverse course, never a truncated common bottom row.
        band = surface(np.linspace(fork, end, m + 1)[1:-1], u, j)
        quads.append(cells(np.vstack([last, band])))
        l, r = head.span(np.asarray(end), k)
        a = l + (r - l) * (0.5 * (u[0] + u[-1])) + np.deg2rad(turn)
        a = head.observed(k, j, np.asarray(end), 0.5, a)
        p, axis, _ = head.head(np.asarray(end), a)
        p[2] += head.edge_depth(k, np.asarray(end), 0.5 * (u[0] + u[-1]))
        if hasattr(head, "clearance"):
            p[2] += head.support(p[0], p[1], p[2])
        if hasattr(head, "drape"):
            p[2] += head.drape.guide(*p, role)
        cap = pole(p + axis * radial, 0.5 * (u[0] + u[-1]), 1.0)
        chains.append((np.arange(idx - n, idx + 1), band, cap, end - fork))
        triangles.extend([[a, cap, b] for a, b in zip(band[-1], band[-1, 1:])])
        free.append(
            {
                "pole": cap,
                "rows": [
                    band[0].tolist(),
                    band[len(band) // 2].tolist(),
                    band[-1].tolist(),
                ],
            }
        )
    p = np.concatenate(guides)
    part = getattr(head, "side_part", None)
    if part:
        section = p[root]
        if k in part.leaders:
            part.divide(k, section, grid, stop)
        elif k in part.rails:
            part.bank(k, section, grid, stop, p, chains)
        part.trace(k, section, grid)
        p[root] = section
    if head.crown and role in ("front", "temple"):
        from .lock_path import through_fork

        if hasattr(head, "flow_review"):
            head.flow_review.forks(k, "guides", p, root, chains)
        lead = part and k in part.leaders
        p = through_fork(
            p, root, stop, chains, head.flow_length * (1.15 if lead else 1), couple=lead
        )
        if lead:
            part.plant(k, p, root, chains, stop)
        if hasattr(head, "flow_review"):
            head.flow_review.forks(k, "paths", p, root, chains)
    q = np.vstack(quads)
    tri = np.array(triangles)
    edges = boundary(np.vstack([tri, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    # Both surfaces terminate on one shared pole per tip. No zero-area
    # collapse at either the ends or the internal crotches.
    back = np.arange(count)
    keep = np.setdiff1d(back, poles)
    back[keep] = count + np.arange(len(keep))
    xyz = np.vstack([p[:, 0], p[keep, 1]])
    uv = np.concatenate(coords)
    tint = np.concatenate(rgb)
    a, b = edges.T
    sides = np.vstack([np.c_[b, a, back[a]], np.c_[b, back[a], back[b]]])
    sides = sides[np.all(np.diff(np.sort(sides), axis=1) > 0, axis=1)]
    q = np.vstack([q, back[q[:, ::-1]]])
    faces = np.vstack([split(xyz, q, ()), tri, back[tri[:, ::-1]], sides])
    mesh = Mesh(
        xyz,
        faces,
        np.vstack([tint, tint[keep] * 0.78]),
        uv=np.vstack([uv, uv[keep]]),
        pairs=len(q),
    )
    record = {"root": apex, "forkY": float(fork), "junctions": forks, "tips": free}
    if head.crown:
        record["rootRow"] = root[0].tolist()
        record["rootOffset"] = int(root[0, 0])
    return mesh, record


def plant(model, rig, plan, flow_path=None):
    if not plan:
        return
    head = Meridian(plan)
    for spec in head.ribbons.values():
        if "lining" in spec:
            from .fitting import table

            if len(table(spec["lining"])) < 4:
                raise ValueError("Need a side fringe onset, support and release")
    # Fit the shared fan to the actual forehead before making the end
    # branches. Solve a smooth one-sided depth field over physical height.
    from scipy.ndimage import gaussian_filter, maximum_filter

    from core.groom.fibre_contact import Support

    skin = model.meshes["Skin"]
    surface = Support([(skin.p, skin.f)])
    head.support_surface = surface
    samples = [
        grow(head, i, d, np.ones(3), False)[0].p
        for i, d in enumerate(plan["locks"])
        if d[0] in ("front", "temple")
    ]
    if samples:
        p = np.vstack(samples)
        p = p[(p[:, 2] > 65) & (p[:, 1] < 330)]
        deficit = surface.depth(p, np.array([0.0, 0.0, 1.0])) - p[:, 2] + 5
        limit = np.zeros((512, 640))
        np.maximum.at(
            limit,
            (
                p[:, 1].round().astype(int).clip(0, 511),
                (320 + p[:, 0]).round().astype(int).clip(0, 639),
            ),
            deficit,
        )
        if limit.max() > 38:
            raise ValueError(
                "Root trajectory crosses the skull. Revise the measured sections."
            )
        head.clearance = gaussian_filter(maximum_filter(limit, 31), 7)
    color = np.asarray(plan["color"], float)
    if "sectionDepth" in plan:
        from .hair_volume import Undercoat

        head.undercoat = Undercoat(model.meshes, rig["profile"], plan["sectionDepth"])
    if "drape" in plan:
        from .drape import Drape

        if any("lining" in r for r in head.ribbons.values()):
            raise ValueError("Draped sheets replace the separate lining")
        head.drape = Drape(
            model.meshes, rig["profile"], plan["drape"], head.flow_length
        )
    if head.crown:
        from .flow_review import Flow

        curve = plan["crown"]["line"]
        low = curve[len(curve) // 2][1]
        high = min(d[1] for d in plan["locks"] if d[0] == "front")
        head.flow_review = Flow(low, high)
    groups = defaultdict(list)
    layout = {}
    offsets = defaultdict(int)
    leaders = {}
    if head.crown and "sidePart" in plan["crown"]:
        from .side_part import SidePart

        head.side_part = SidePart(head, plan["crown"]["sidePart"])
        for k in head.side_part.leaders:
            leaders[k] = grow(head, k, plan["locks"][k], color, model.high)
    for k, d in enumerate(plan["locks"]):
        mesh, record = (
            leaders[k] if k in leaders else grow(head, k, d, color, model.high)
        )
        name = NAMES[d[0]]
        record.update(index=k, start=offsets[name], size=len(mesh.p))
        offsets[name] += len(mesh.p)
        groups[name].append(mesh)
        layout.setdefault(name, []).append(record)
    if head.crown:
        head.flow_review.sheets(groups, layout, "drape")
        head.crown.stack(groups, layout, head.flow_length)
        head.flow_review.sheets(groups, layout, "layers")
    from .rails import conform

    conform(groups, rig["profile"].get("clearances", []), head.flow_length)
    if head.crown:
        head.flow_review.sheets(groups, layout, "fitted")
        if flow_path:
            head.flow_review.save(flow_path)
    if "nape" in plan:
        if not hasattr(head, "undercoat"):
            raise ValueError("Nape layers need sectionDepth for scalp clearance")
        from .inner_hair import nape

        for k, (mesh, record) in enumerate(
            nape(plan["nape"], head.undercoat, color, model.high), len(plan["locks"])
        ):
            record.update(index=k, start=offsets["Nape"], size=len(mesh.p))
            offsets["Nape"] += len(mesh.p)
            groups["Nape"].append(mesh)
            layout.setdefault("Nape", []).append(record)
    if hasattr(head, "drape"):
        rig["profile"]["drape"] = head.drape.reports
    options = {}
    if "comb" in plan:
        from .comb import atlas

        spec = dict(plan["comb"])
        if head.crown:
            if "parting" in spec:
                raise ValueError("A planted part must use its own edges for shading")
            spec.update(fanEdges=head.crown.edges, count=len(plan["locks"]))
        atlas(model, groups, layout, spec)
        rig["profile"]["comb"] = True
        options["map"] = "Partings"
    for name, parts in groups.items():
        model.add(name, parts, material="Locks", twoSided=False, **options)
    rig["profile"].update(
        groom="paths", roots=layout, fibreBands=plan.get("fibres", 1.6)
    )
