"""Anchor a forward part on the scalp and spread the roots around it."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from core.groom.elastic import sweep_path
from core.mesh import smooth


def register_crown(spec, origin, scale):
    if "sidePart" in spec:
        side = spec["sidePart"]
        side["samples"] = {
            key: ((np.asarray(xy).reshape(-1, 2) - origin) / scale).tolist()
            for key, xy in side["samples"].items()
        }
    spec["line"] = ((np.asarray(spec.pop("front"), float) - origin) / scale).tolist()


class Crown:
    """Use a disk of meridian distances, with nested circles about the part."""

    def __init__(self, head, spec):
        line = np.asarray(spec["line"], float)
        mid = len(line) // 2
        self.end = spec["release"]
        self.rise = spec["rise"]
        self.cover = spec["overlap"]
        if not 0 <= self.cover < 1:
            raise ValueError("Expected root overlap as a fraction of the lock")
        left, right = spec["edges"]
        if not (
            0 <= left < right < len(head.angles[0]) - 1
            and head.continuous
            and self.rise >= 0
        ):
            raise ValueError("Choose the front sector of a continuous groom")
        self.borders = head.angles[0, [left, right]]
        if not (
            len(line) >= 7
            and len(line) % 2
            and np.all(np.diff(line[:, 0]) > 0)
            and head.top < line[:, 1].min() <= line[:, 1].max() < head.equator
            and -np.pi < self.borders[0] < 0 < self.borders[1] < np.pi
        ):
            raise ValueError(
                "Trace the two sides of a forward part around a central root"
            )
        # Invert the actual meridian envelope. The front reference fixes X,Y.
        # The depth of the hidden origin follows the fitted head.
        theta = head.distance(line[:, 1]) / head.height
        ring = np.sin(theta)
        x = (line[:, 0] - head.part[0] * (1 - smooth(0, 1, ring))) / (
            head.profile(head.equator)[0] * ring
        )
        if max(abs(x)) >= 1:
            raise ValueError("Parting outside the scalp")
        xy = theta[:, None] * np.column_stack([x, np.sqrt(1 - x * x)])
        self.origin = xy[mid]
        if not 1.5 * np.linalg.norm(self.origin) < self.end <= np.pi / 2:
            raise ValueError("Allow the moving rings to separate before the equator")
        self.start = np.asarray(spec["spread"], float)
        self.edges = left, right
        self.rear = int(np.argmin(abs(head.angles[0] - np.pi)))
        if not (
            right < self.rear < len(head.angles[0]) - 1
            and self.start.shape == (2,)
            and np.all((self.start > 0) & (self.start < self.end / 1.5))
        ):
            raise ValueError("The two root strips must end before the free lengths")
        self.sides = "sidePart" in spec
        self.under = set(spec.get("under", []))
        if (
            not head.flow_length
            or not self.under.issubset(range(left, right))
            or any(k + 1 in self.under for k in self.under)
        ):
            raise ValueError("Underlapping locks must be inside the front fan")
        # Both rear panels grow from the end of the part, where the
        # seam tangent and the growth direction would otherwise coincide.
        self.terminal = {self.rear - 1, self.rear}
        self.banks = []
        for path in [xy[:mid][::-1], xy[mid + 1 :]]:
            radii = np.array(
                [
                    brentq(
                        lambda r, pt=pt: np.linalg.norm(pt - self.center(r)) - r,
                        0,
                        self.end,
                    )
                    for pt in path
                ]
            )
            angle = np.arctan2(*(path - self.center(radii)).T)
            if np.any(np.diff(radii) <= 0):
                raise ValueError("Parting doubles back on the scalp")
            self.banks.append(
                PchipInterpolator(np.r_[0, radii], np.r_[angle[0], angle])
            )

    def center(self, r):
        # Smoothstep's maximum derivative is 1.5. Nested circles cannot
        # touch when the centre travels less than the change of radius.
        return (1 - smooth(0, self.end, np.asarray(r)))[..., None] * self.origin

    def sweep(self, head, k, y, angle, u):
        d = head.distance(y) / head.height
        left, right = self.edges
        knots = head.angles[0]
        front = left <= k < right
        lo, hi = knots[k : k + 2]
        raw = lo + (hi - lo) * u
        # The front fan grows from a short strip across the part. The
        # side and rear locks leave a separate, longitudinal parting.
        # Each strip starts on the boundary of its own sector.
        if front:
            sign = np.where(raw < 0, -1, 1)
            border = np.where(raw < 0, *self.borders)
            s = raw / border
        else:
            sign = 1 if right <= k < self.rear else -1
            border = self.borders[int(sign > 0)]
            rear = knots[self.rear]
            if sign < 0:
                rear -= 2 * np.pi
                if k >= self.rear:
                    raw -= 2 * np.pi
            s = (raw - border) / (rear - border)
        span = self.start[int(not front)]
        if front:
            station = s
        else:
            last = knots[self.rear - sign]
            if sign < 0:
                last -= 2 * np.pi
            station = np.minimum(s / ((last - border) / (rear - border)), 1)
        shift = span * station * (1 - smooth(0, self.end, d))
        r = d + shift
        t = s + (1 - s) * shift / np.maximum(r, 1e-10)
        bank = np.where(sign < 0, *[b(np.minimum(r, b.x[-1])) for b in self.banks])
        theta = t * bank if front else bank + t * (np.pi * sign - bank)
        # Ease across the shared seam with the same overlap used for the
        # rest of the lock, including where the two root strips meet.
        # Adjacent sheets turn out of the sagittal part at different
        # depths. Their root width includes the covered side of the lock.
        lap = head.lap
        if not front:
            lap = lap + self.cover * smooth(0, 0.19, d) * smooth(
                self.end, 0.75, d
            ) * smooth(1, 0.5, s)
        if self.sides and not front:
            lap = lap * smooth(0, 0.13, d)
        overlap = lap * (u - 0.5)
        # The outer banks of the front fan pass under the side sheets.
        if k in (left, right - 1):
            overlap = overlap + self.cover * (u - 1 if k == left else u) * smooth(
                1, 0.36, d
            ) * smooth(0, 0.14, d)
        theta += overlap * np.abs(theta[:, -1:] - theta[:, :1])
        turn = theta + smooth(0.16, self.end, d) * (
            (angle - theta + np.pi) % (2 * np.pi) - np.pi
        )
        x, z = np.moveaxis(self.center(r), -1, 0)
        x = x + r * np.sin(turn)
        z = z + r * np.cos(turn)
        if self.sides and not front:
            # The two root strips have different tessellations. Give
            # them a common part with a small transverse underlap.
            x -= (
                sign
                * (0.18 / head.height)
                * smooth(0, 0.12, station)
                * smooth(0.17, 0, d)
            )
        # Fit both coordinates of each fibre on the unwrapped scalp.
        # Preserve the measured fork as well as the planted root.
        if k in self.under:
            lap = 0.52 * smooth(1, 0.42, d / d[-1]) * smooth(0, 0.20, d)
            for axis in (x, z):
                axis += (axis[:, -1:] - axis[:, :1]) * (u - 0.5) * lap
        if hasattr(head, "flow_review"):
            ref, angle0 = self.coordinates(head, x, z)
            head.flow_review.record(k, "roots", head.head(ref, angle0)[0])
        span = head.height * d[-1, 0]
        path = np.column_stack([x, z])
        dims = path.shape[1] // 2
        fit = sweep_path(path, span, 0.86 * head.flow_length)
        # Keep the crest in the meridian direction. The rear parting
        # retains the original guides.
        crest = int(np.argmin(abs(d[:, 0] - self.banks[0].x[2])))
        fit[:, dims:] = sweep_path(z, span, 0.78 * head.flow_length, [crest])
        amount = np.ones_like(d)
        if not front:
            amount *= smooth(1, 0.48, np.broadcast_to(station, d.shape))
        x += (fit[:, :dims] - x) * amount
        z += (fit[:, dims:] - z) * amount
        return self.coordinates(head, x, z)

    @staticmethod
    def coordinates(head, x, z):
        a = np.hypot(x, z)
        v = head.top + head.height * (
            1 - np.cos(np.minimum(a, np.pi / 2)) + np.maximum(0, a - np.pi / 2)
        )
        return v, np.arctan2(x, z)

    def stack(self, groups, layout, flow_length):
        """Reserve space on the two sheets covering each inner lock."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        from core.groom.fibre_contact import Support

        locks = {
            r["index"]: m
            for name, parts in groups.items()
            for r, m in zip(layout[name], parts, strict=True)
        }
        for k in [*sorted(self.under), *([self.edges[0]] if self.sides else [])]:
            inside = locks[k]
            support = Support([(inside.p, inside.f)])
            for j, edge in [((k - 1) % len(locks), 1), ((k + 1) % len(locks), 0)]:
                if k not in self.under and edge == 0:
                    continue
                cover = locks[j]
                u, v = cover.uv.T
                depth = support.depth(cover.p, np.array([0.0, 0.0, 1.0]))
                # Both banks follow the same displacement through the fork.
                # Fit one pressure profile over arc length, not point dents.
                along = np.sqrt(v)
                size = 201
                index = np.rint(along * (size - 1)).astype(int)
                toward = u if edge else 1 - u
                deficit = np.maximum(
                    0, depth + (1.0 if self.sides else 0.45) - cover.p[:, 2]
                )
                falloff = smooth(0, 0.6 if self.sides else 0.8, toward)
                profile = np.zeros(size)
                np.maximum.at(profile, index, deficit / np.maximum(0.6, falloff))
                span = np.ptp(cover.p[:, 1])
                sigma = 0.48 * flow_length * (size - 1) / span
                offset = gaussian_filter1d(
                    maximum_filter1d(profile, int(2.4 * sigma) + 1), sigma
                )
                if self.sides:
                    # Keep the pressure envelope above its observations.
                    # Otherwise the Gaussian loses clearance at a free tip.
                    offset *= max(1.0, np.max(profile / np.maximum(offset, 1e-9)))
                contact = np.flatnonzero(profile > 0)
                if not len(contact):
                    continue
                end = contact[-1] / (size - 1)
                tail = min(1, end + 0.5 * flow_length / span)
                weight = smooth(0, 0.17, along) * smooth(tail, min(0.87, end), along)
                if self.sides:
                    weight = smooth(0, 0.12, along) * smooth(
                        tail, min(0.97, end + 0.12 * flow_length / span), along
                    )
                cover.p[:, 2] += (
                    np.interp(along, np.linspace(0, 1, size), offset) * falloff * weight
                )
                cover.n = None
