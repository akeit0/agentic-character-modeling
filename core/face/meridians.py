"""Meridian atlas with openings specified independently of vertex indices."""

import itertools

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..mesh import Mesh, gaussian, smooth
from .form import Form, SectionOffsets
from .shapes import grid


def table(rows):
    a, *b = np.transpose(rows)
    return PchipInterpolator(a, b, axis=1)


def ridge(settings, profiles):
    # Robust consensus of the two projections. Dark lip corners corrupt
    # the edge locally, so replace only the small unreliable arc.
    spec = settings["profile"]
    a, b = spec["range"]
    v = np.arange(a, b, 0.25)
    raw = np.median([np.interp(v, *np.transpose(p)) for p in profiles], axis=0)
    z = gaussian_filter1d(raw, spec["smoothing"] / 0.25)
    y, depth = np.array(spec["softLip"]).T
    v0, v1, w = spec["gap"]
    use = smooth(v0, v0 + w, v) * smooth(v1 + w, v1, v)
    z += use * (PchipInterpolator(y, depth)(np.clip(v, y[0], y[-1])) - z)
    return PchipInterpolator(v, z)


def orbit(spec):
    # Fit the arc of the inner corner, centre, and outer corner in the
    # horizontal plane. Mirror the axis as well as the centre.
    a = np.asarray(spec["orbit"], dtype=float)
    cx, cz = np.linalg.solve(a[1:] - a[0], (np.sum(a[1:] ** 2, axis=1) - a[0] @ a[0]) / 2)
    r = np.linalg.norm(a[0] - [cx, cz])
    return np.array([cx, spec["level"], cz]), r


class Mentum:
    """Continue each pair of opposing sections past the chin.

    The square root of distance from the lowest point is a regular
    parameter for a smooth pole. The signed width is odd, while the
    moving section centre and the superellipse exponent are even.
    """

    def __init__(self, plan, original):
        y, x, c, f, b, e = np.asarray(plan["sections"])[::-1].T
        if not (x[0] == 0 and c[0] == f[0] == b[0] and np.all(np.diff(y) < 0)):
            raise ValueError("Chin sections must terminate at a single pole")
        self.pole = y[0]
        u = np.sqrt(self.pole - y)
        self.blend = plan["blend"]
        self.fallback = original
        t = np.r_[-u[:0:-1], u]
        pair = np.stack(
            [
                np.r_[-x[:0:-1], x],
                np.r_[c[:0:-1], c],
                np.r_[b[:0:-1], f],
                np.r_[e[:0:-1], e],
            ]
        )
        self.curve = CubicSpline(t, pair, axis=1, bc_type="natural")

    def __call__(self, y):
        a, b = self.blend
        u = np.sqrt(np.maximum(0, self.pole - np.maximum(y, a)))
        w, c, f, e = self.curve(u)
        r = self.curve(-u)[2]
        shape = np.stack([w, c, f, r, e])
        t = smooth(a, b, y)
        return (1 - t) * self.fallback(np.minimum(y, b)) + t * shape


class Chart:
    def __init__(self, settings, profiles):
        self.cfg = settings
        # A corrective stores only the displacement not already supplied
        # by its parents. Always evaluate the full pose before subtraction.
        self.parents = {"Half" + s: {"Blink" + s: 0.5} for s in "LR"}
        self.parents["laughUpper"] = {"BlinkL": 1, "BlinkR": 1}
        self.section = table(settings["sections"])
        if "crown" in settings:
            top, end = settings["crown"]
            original = self.section
            levels = [r for r in settings["sections"] if r[0] <= end + 50]
            cap = CubicSpline(
                np.sqrt(np.array([r[0] for r in levels]) - top),
                np.array(levels)[:, 1:].T,
                axis=1,
            )

            def crown(y):
                a = smooth(top, end, y)
                return (1 - a) * cap(np.sqrt(np.clip(y - top, 0, end - top))) + a * original(y)

            self.section = crown
        if "jaw" in settings:
            self.section = Mentum(settings["jaw"], self.section)
        if "form" in settings:
            self.section = SectionOffsets(settings["form"], self.section)
        self.form = None
        self.depth = ridge(settings, profiles)
        self.width = table(settings["profile"]["spread"])
        eye = settings["eye"]
        mouth = settings["mouth"]
        self.center, self.radius = orbit(eye)
        self.eyeY = eye["level"]
        self.lipY = mouth["level"]
        self.eyeW = self.section(self.eyeY)[0]
        self.lipW = self.section(self.lipY)[0]
        self.reach = mouth["reach"]
        inner, outer = [eye["rim"][i][0] for i in [0, -1]]
        self.inner, self.outer = inner, outer
        self.eye = table(eye["rim"])
        # Reserve meridians through all four corners, irrespective of
        # their order. Add extra sampling near the median plane.
        a = self.reach / self.lipW
        b, c = inner / self.eyeW, outer / self.eyeW
        knots = np.arcsin(np.unique([0.0, a, b, c, 1.0]))
        positive = [0.0]
        for low, high in itertools.pairwise(knots):
            mid = np.sin(0.5 * (low + high))
            density = 114 if mid < a else (80 if b < mid < c else 39)
            positive.extend(
                np.linspace(low, high, max(2, int(np.ceil((high - low) * density))) + 1)[1:]
            )
        theta = np.r_[positive, np.linspace(0.5 * np.pi, np.pi, 40)[1:]]
        self.angle = np.r_[-theta[:0:-1], theta[:-1]]
        s = self.s = np.sin(self.angle)
        self.face = np.cos(self.angle) > 1e-6
        self.mx = np.abs(s) * self.lipW
        self.ex = np.abs(s) * self.eyeW
        self.eyeMask = self.face & (self.ex >= inner - 1e-6) & (self.ex <= outer + 1e-6)
        self.mouthMask = self.face & (self.mx <= self.reach + 1e-6)
        rows = []
        for start, stop, n in settings["segments"]:
            if rows and start not in [self.eyeY, self.lipY]:
                rows.pop()
            rows.extend(np.linspace(start, stop, n + 1))
        self.rows = np.array(rows)
        self.erow, self.mrow = np.searchsorted(self.rows, [self.eyeY, self.lipY])
        # Construct the actual welded connectivity once; all dynamics
        # below use exactly the same triangles, including a closed smile.
        h, w = len(self.rows), len(self.angle)
        ids = np.arange(h * w).reshape(h, w)
        for r, mask in ((self.erow, self.eyeMask), (self.mrow, self.mouthMask)):
            assert self.rows[r] == self.rows[r + 1]
            movable = mask & np.roll(mask, -1) & np.roll(mask, 1)
            ids[r + 1, ~movable] = ids[r, ~movable]
        self.active, inv = np.unique(ids.ravel(), return_inverse=True)
        self.inv = inv.reshape(h, w)
        f = grid(h, w, True).reshape(h - 1, -1, 3)
        f = inv[np.delete(f, [self.erow, self.mrow], axis=0).reshape(-1, 3)]
        # Both ends are open in the sculpt chart. The production crown
        # is a quadrilateral disk; the lower end continues into the neck.
        self.tri = f
        self.lips = self.inv[self.mrow : self.mrow + 2, self.mouthMask]
        self.rims = []
        for sign in [1, -1]:
            mask = self.eyeMask & (self.s * sign > 0)
            self.rims.append(self.inv[self.erow : self.erow + 2, mask][:, ::sign])

        if "form" in settings:
            self.form = Form(self, settings["form"])

    @staticmethod
    def lid_keys(side):
        return [
            "",
            *(name + side for name in ("Blink", "Half", "Wide", "Squint", "LookUp", "LookDown")),
            "laughUpper",
        ]

    def lids(self, x, sign, key):
        inner, outer = self.inner, self.outer
        t = np.clip((x - inner) / (outer - inner), 0, 1)
        u, v, r = self.eye(np.clip(x, inner, outer))
        config = self.cfg["eye"]["closure"]
        # Keep the slope bounded at each fused corner. A fractional
        # power below one makes a vertical tangent in the blink seam.
        w = np.sin(np.pi * t) ** config["falloff"]
        span = np.max(v - u)
        side = "L" if sign > 0 else "R"
        line = (1 - t) * u[0] + t * u[-1]
        seam = line + config["stroke"] * span * w
        # Leave finite space for the pigmented edge between the two
        # banks. An exactly coincident pair crosses after float storage.
        margin = self.cfg["eye"]["wetEdge"] * smooth(0, 0.09, np.minimum(t, 1 - t))
        if key == "Blink" + side:
            return seam - margin, seam + margin, r * (1 + (config["blinkThickness"] - 1) * w)
        if key == "Half" + side:
            return (
                (seam + u - margin) / 2,
                (seam + v + margin) / 2,
                r * (1 + 0.5 * (config["blinkThickness"] - 1) * w),
            )
        if key == "laughUpper":
            rise = seam - config["lift"] * span * w
            return rise - margin, rise + margin, r * (1 + (config["laughThickness"] - 1) * w)
        if key == "Wide" + side:
            u -= min(span * 0.34, 6.8) * w
            v += min(span * 0.137, 2.7) * w
        if key == "Squint" + side:
            u += span * 0.163 * w
            v -= span * 0.452 * w
        if key == "LookUp" + side:
            u -= span * 0.224 * w
            v -= span * 0.103 * w
        if key == "LookDown" + side:
            u += span * 0.278 * w
            v += span * 0.142 * w
        return u, v, r

    def mouth(self, t, key):
        spec = self.cfg["mouth"]
        keys = spec["keys"]
        reach, up, low, corner, _, power, push = keys.get(key, keys["rest"])
        w = np.minimum(1, np.abs(t)) ** power
        rounding = spec.get("rounding", {}).get(key, 0)
        center = self.reach * (1 - w) ** (1 - 0.44 * rounding)
        # Solve only soft tissue here. The jaw contributes its travel
        # later, after the chin has been joined to the neck.
        low -= keys.get(key, keys["rest"])[4]
        edge = corner * self.reach * w
        bow = 0.035 * center * gaussian(abs(t) - 0.41, 0.21)
        if spec.get("measured") and (key == "rest" or key not in keys):
            bow = 0
        opened = smooth(0, 0.34, low - up)
        return (
            np.stack(
                [
                    edge + up * center - (1 - rounding) * bow,
                    edge + low * center - (1 - opened) * bow,
                ]
            ),
            self.reach * reach,
            push,
        )

    def offsets(self, key):
        eye = np.zeros((2, len(self.angle)))
        lip = np.zeros_like(eye)
        for sign in [1, -1]:
            ids = np.nonzero(self.eyeMask & (self.s * sign > 0))[0][::sign]
            edge = self.lids(self.ex[ids], sign, key)
            eye[:, ids] = np.stack(edge[:2]) - self.eyeY
        t = self.s * self.lipW / self.reach
        lip[:, self.mouthMask], reach, push = self.mouth(t[self.mouthMask], key)
        for mask, displacements, width in [
            (self.eyeMask, eye, 0.21),
            (self.mouthMask, lip, 0.42),
        ]:
            for d in [-1, 1]:
                for j in np.flatnonzero(mask & ~np.roll(mask, -d)):
                    a = (self.angle - self.angle[j]) * d
                    i = (a > 0) & (a < width) & ~mask
                    displacements[:, i] = displacements[:, j, None] * smooth(width, 0, a[i])
        above = np.arange(len(self.rows))
        return (
            eye[(above > self.erow).astype(int)],
            lip[(above > self.mrow).astype(int)],
            reach,
            push,
        )

    def surface(self, x, y, lip_ref=None):
        # The profile is an envelope constraint, not an extrusion: it
        # has independently specified lateral falloff on each row.
        w, side, base, _rear, power = self.section(y)
        u = np.minimum(1, abs(x) / w)
        z = side + (base - side) * np.sqrt(np.maximum(0, 1 - u**power))
        low, high = self.cfg["profile"]["range"]

        def relief(v):
            b = self.section(v)[2]
            h = self.depth(np.clip(v, low, high)) - b
            if "jaw" in self.cfg:
                h *= 1 - smooth(*self.cfg["jaw"]["profile"], v)
            return (
                h
                * gaussian(x, self.width(v)[0])
                * smooth(low - 10, low, v)
                * smooth(self.rows[-1], high, v)
            )

        if lip_ref is None or (self.form and self.form.relief):
            z += relief(y)
        else:
            t = smooth(316, self.lipY - 9, lip_ref) * smooth(375, self.lipY + 14, lip_ref)
            z += (1 - t) * relief(y) + t * relief(lip_ref)
        cx, cy, cz = self.center
        d = self.radius**2 - (abs(x) - cx) ** 2 - (y - cy) ** 2
        # The physical sphere stops rapidly at its equator. Continue the
        # positive root smoothly as it leaves the fitted area; the visible
        # membrane is still spherical. This avoids a crease at the brow.
        orbit = cz + np.sqrt(350 + 110 * np.logaddexp(0, (d - 350) / 110))

        # A medial canthus can lie in front of the globe. Define a
        # return over the corner without changing the gaze sphere.
        lid = self.cfg["eye"].get("bridge")
        if lid:
            advance, before, after = lid
            rise = smooth(self.inner + after, self.inner - before, abs(x))
            orbit += rise * advance * smooth(34, 10, abs(y - cy))
        a = smooth(self.inner * 0.22, self.inner - 0.6, abs(x)) * smooth(
            self.eyeW - 3, self.outer, abs(x)
        )
        b = smooth(52, 14, abs(y - cy))
        mask = a * b
        z += (orbit - z) * mask
        if self.form is not None:
            z = self.form.apply(z, x, u, y, lip_ref)
        return z

    def positions(self, key):
        eye, lip, reach, push = self.offsets(key)
        v = self.rows[:, None]
        s = self.s
        a, b = self.cfg["eye"]["range"]
        c, d = self.cfg["mouth"]["range"]
        eye_w = smooth(a, self.eyeY, v) * smooth(b, self.eyeY, v)
        lip_w = np.clip(np.minimum((v - c) / (self.lipY - c), (d - v) / (d - self.lipY)), 0, 1)
        y = v + eye_w * eye + lip_w * lip
        w, side, _, rear, _ = self.section(y)
        # Prevent an expanding intervocalic motion from turning the
        # rows under the mouth inside out. Repartition each moved ring.
        x = s * w
        x += self.face * s * (self.eyeW - w) * eye_w * smooth(1, 0.817, abs(s))
        fraction = self.reach / self.lipW
        ratio = np.abs(s) / fraction
        # Fade against the *posed* station. Fading in rest height can
        # reverse the local ordering where a smile widens and drops
        # simultaneously. The entire span occupied by the opening
        # gets the same width parameterisation.
        start = self.lipY + min(0, float(lip.min()))
        end = self.lipY + max(0, float(lip.max()))
        if start <= c or end >= d:
            raise ValueError(f"Mouth pose exceeds its support at {key}")
        envelope = smooth(c, start, y) * smooth(d, end, y)
        # In the aperture, bind width to the moving lip edges. The
        # section shrinks under the lower lip when the jaw opens.
        extension = np.minimum(0.82, reach / self.lipW * (self.lipW / w) ** envelope)
        xx = np.minimum(ratio, 1) * extension + np.maximum(0, abs(s) - fraction) / (
            1 - fraction
        ) * (1 - extension)
        x += (np.sign(s) * w * xx - x) * self.face * envelope
        ca = np.cos(self.angle)
        z = np.where(self.face, self.surface(x, y, v), side + (side - rear) * ca)
        z += self.face * envelope * gaussian(x, self.reach * 0.8) * push
        return np.stack([x, y, z], -1).reshape(-1, 3)[self.active]

    def sculpt(self):
        p = self.positions("rest")
        mesh = Mesh(p, self.tri, None)
        keys = [k for side in "LR" for k in self.lid_keys(side) if k not in {"", "laughUpper"}]
        for key in [*keys, "laughUpper", *self.cfg["mouth"]["keys"]]:
            if key == "rest":
                continue
            dp = self.positions(key) - p
            for name, amount in self.parents.get(key, {}).items():
                dp -= amount * mesh.morph[name]
            mesh.morph[key] = dp
        return mesh
