"""Smooth, symmetric volumetric fitting of skull, face, jaw and throat.

For a silhouette, the controlling surface point can change at every iteration.
Constrain its normal component only. Point correspondences (e.g. canthi) are
separate observations and share the deforming material with the rest of the head.
"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import lsmr

from ..fair import thin_plate
from ..mesh import Mesh, smooth
from .mandibular import basis
from .silhouette import sections


class Volume:
    """Cardinal cubic field with even vertical/depth and odd horizontal motion."""

    def __init__(self, p, pitch):
        self.pitch = pitch
        self.origin = np.floor(p.min(0) / pitch) - 2
        self.origin[0] = 0
        self.dims = np.ceil(p.max(0) / pitch - self.origin).astype(int) + 3
        self.ids = np.arange(np.prod(self.dims)).reshape(self.dims)
        self.size = self.ids.size
        self.steps = np.indices((4, 4, 4)).reshape(3, -1).T
        weight = []
        for k in range(3):
            # Use a signed mirror, including the centre plane in the energy.
            face = self.ids[:0:-1]
            n = self.ids.size
            ids = np.concatenate([face, self.ids])
            sign = np.ones_like(ids)
            if k == 0:
                sign[: len(face)] = -1
                sign[len(face)] = 0
            block = coo_matrix(
                (sign.ravel(), (np.arange(ids.size), ids.ravel())), shape=(ids.size, n)
            ).tocsr()
            indices = np.arange(ids.size).reshape(ids.shape)
            terms = [0.034 * block]
            for a in range(3):
                f = block[np.take(indices, np.arange(indices.shape[a] - 1), axis=a).ravel()]
                t = block[np.take(indices, np.arange(1, indices.shape[a]), axis=a).ravel()]
                first = t - f
                terms.append(0.115 * first)
                levels = list(indices.shape)
                levels[a] -= 1
                q = np.arange(first.shape[0]).reshape(levels)
                for b in range(a, 3):
                    m = np.arange(q.shape[b] - 1)
                    terms.append(
                        (
                            first[np.take(q, m + 1, axis=b).ravel()]
                            - first[np.take(q, m, axis=b).ravel()]
                        )
                        * (1 if a == b else np.sqrt(2))
                    )
            weight.append(vstack(terms, format="csr"))
        from scipy.sparse import block_diag

        self.penalty = block_diag(weight, format="csr")
        self.solve(np.zeros(self.size * 3))

    def solve(self, value):
        self.params = value
        cube = value.reshape((3, *self.dims))
        fields = np.concatenate((cube[:, 2:0:-1], cube), axis=1)
        fields[0, :2] *= -1
        fields[0, 2] = 0
        self.field = fields

    def __call__(self, p):
        if not len(p):
            return p.copy()
        x = p.copy()
        x[:, 0] = abs(x[:, 0])
        c = (x / self.pitch - self.origin + [2, 0, 0]).T
        d = np.array(
            [map_coordinates(v, c, order=3, prefilter=False, mode="nearest") for v in self.field]
        ).T
        d[:, 0] *= np.sign(p[:, 0])
        return p + d

    def samples(self, p, direction):
        p = p.copy()
        scale = np.sign(p[:, 0])
        p[:, 0] = abs(p[:, 0])
        x = p / self.pitch - self.origin
        xi = np.floor(x).astype(int)
        a = x - xi
        w = (
            np.stack(
                [(1 - a) ** 3, 4 - 6 * a * a + 3 * a**3, 1 + 3 * a + 3 * a * a - 3 * a**3, a**3],
                axis=-1,
            )
            / 6
        )
        l, m, n = self.steps.T
        blend = w[:, 0, l] * w[:, 1, m] * w[:, 2, n]
        cell = xi[:, None, :] + self.steps[None, :, :] - 1
        sign = np.sign(cell[:, :, 0])
        cell[:, :, 0] = abs(cell[:, :, 0])
        if not (np.all(cell >= 0) and np.all(cell < self.dims)):
            raise ValueError("Sample outside head cage")
        ids = self.ids[tuple(cell.transpose(2, 0, 1))]
        blocks = []
        for i in range(3):
            weight = blend * direction[:, i, None]
            if i == 0:
                weight = weight * sign * scale[:, None]
            blocks.append(
                csr_matrix(
                    (weight.ravel(), ids.ravel(), np.arange(len(ids) + 1) * len(l)),
                    shape=(len(p), self.size),
                )
            )
        op = hstack(blocks, format="csr")
        op.eliminate_zeros()
        return op


def contour(data, tip):
    """Fit a shared convex curve to the two visible halves of the chin."""
    x, y, score = np.transpose(data)
    u = abs(x)
    count = 1 + int(np.max(u) / 4)
    knots = np.linspace(0, u.max(), count)
    step = knots[1]
    rows = basis(u, knots)
    weight = np.minimum(1, score / 100)
    diff = np.diff(np.eye(count), axis=0)
    op = np.vstack([weight[:, None] * rows, step * 2 * np.diff(diff, axis=0), step * diff])
    t = lsq_linear(
        op, np.r_[(tip - y) * weight, np.zeros(2 * count - 3)], bounds=(0, np.inf), tol=1e-10
    )
    if not t.success:
        raise ValueError("Unstable jaw contour")
    q = np.linspace(0, u.max(), 201)
    h = tip - basis(q, knots) @ t.x
    return np.c_[q, h, np.zeros_like(q)]


class Fit:
    def __init__(self, volume, mesh):
        self.field = volume
        self.rest = mesh.p
        self.current = volume(mesh.p)
        self.mesh = mesh
        self.rows = []

    def push(self, points, n, residual, weight, kind):
        directions = np.broadcast_to(n, points.shape)
        w = np.broadcast_to(weight, (len(points),))
        self.rows.append((points, directions, np.asarray(residual), w, kind))

    def anchor(self, points, target, weight, kind):
        delta = target - self.field(points)
        for k in range(3):
            self.push(points, np.eye(3)[k], delta[:, k], weight, kind)

    def oblique(self, frame, guides):
        """Constrain the visible jaw between the front and profile.

        Reacquire tangencies as the cheek moves. Near the throat a supporting
        plane would pick the neck. Only the mandibular section participates.
        """
        from scipy.ndimage import gaussian_filter1d

        from ..mesh import unit
        from ..reference import axes
        from .contour import cameras

        for item in guides:
            variants = cameras(frame, item)
            pupils = np.array(item["pupils"])
            u = (np.asarray(item["trace"]) - pupils.mean(0)) / item["scale"]
            direction = gaussian_filter1d(u, 3.5, axis=0, order=1)
            normal = unit(np.c_[-direction[:, 1], direction[:, 0]])
            rotations = np.array([axes(*angles)[:2] for angles in variants])
            self.jaw_arc(frame, u, normal, rotations, item["yaw"])

    def jaw_arc(self, frame, ref, normal, views, yaw):
        distance = frame.crown
        # Uniform directions remove the dependence of the solution on
        # line width or how densely the guide was sampled.
        phi = np.arctan2(normal[:, 0], normal[:, 1])
        a = np.linspace(phi.min(), phi.max(), 39)
        n = np.array([np.sin(a), np.cos(a)]).T
        target = (ref @ n.T).max(0)
        q = self.rest
        active = (
            (q[:, 1] > frame.eye[1] + 0.17 * distance)
            & (q[:, 1] < frame.jaw + 0.035 * distance)
            & (q[:, 2] > frame.nose - 0.70 * distance - 0.48 * abs(q[:, 0]))
        )
        keep = np.flatnonzero(active)
        origin = np.array([0, frame.eye[1], frame.optics["selected"]])
        planes = n @ views
        support = (self.current[keep] - origin) @ planes.transpose(0, 2, 1)
        contacts = keep[support.argmax(1)]
        errors = target - support.max(1)
        # Down-weight a tangency whose position depends strongly on yaw.
        # The two poses describe one stroke and share its weight.
        spread = np.ptp(errors, axis=0)
        precision = 0.005 * distance
        wt = 4.2 / np.hypot(1.0, spread / precision)
        wt *= smooth(-0.37, -0.23, n[:, 0] * -np.sign(yaw)) / np.sqrt(len(views))
        for ids, plane, delta in zip(contacts, planes, errors, strict=True):
            self.push(q[ids], plane, delta, wt, "oblique")

    def ceiling(self, obs, frame):
        """Upper bounds from two views of the hair mass without loose strands."""
        for view, samples in obs["canopy"].items():
            a = np.deg2rad(np.arange(-72, 73, 4))
            side = np.sin(a)
            up = -np.cos(a)
            rays = np.stack([side, up, np.zeros_like(a)], axis=1)
            if view == "side":
                rays = rays[:, [2, 1, 0]] * [1, 1, -1]
            support = (np.asarray(samples) @ np.array([side, up])).max(0)
            index = (self.current @ rays.T).argmax(0)
            room = support - np.sum(self.current[index] * rays, axis=1)
            spare = room - obs["features"]["crown"]["clearance"]
            self.push(self.rest[index], rays, np.minimum(spare, 0), 6 * smooth(2, 0, spare), "room")

    def shape(self, frame, template, obs):
        # Anatomical unit is one hundredth of the eye-to-chin interval.
        unit = frame.crown / 100
        height = frame.eye[1]
        nose = frame.nose
        a = np.deg2rad(template["angles"])
        d = np.stack([np.sin(a), 0 * a, np.cos(a)], axis=1)
        scale = unit
        old = np.array(template["support"]) * scale
        levels = height + np.array(template["heights"]) * scale
        if obs["canopy"]:
            upper = max(np.min(item, axis=0)[1] for item in obs["canopy"].values())
            delta = max(0, upper + obs["features"]["crown"]["clearance"] - self.rest[:, 1].min())
            levels += delta * smooth(height - 12 * scale, height - 164 * scale, levels)
            self.ceiling(obs, frame)
        H = old + nose * d[:, 2]
        # Register the horizontal neck dimensions from the neck itself.
        _, left, right = frame.neck["front"]
        _, rear, front = frame.neck["side"]
        girth = np.hypot(0.5 * (right - left) * d[:, 0], 0.5 * (front - rear) * d[:, 2])
        neck_base = girth + 0.5 * (front + rear) * d[:, 2]
        neck_mask = smooth(38, 79, (levels - height) / unit)[:, None] * smooth(0.45, -0.4, d[:, 2])
        neck_mask = np.maximum(neck_mask, smooth(99, 107, (levels - height) / unit)[:, None])
        neck_mask *= smooth(142, 117, (levels - height) / unit)[:, None]
        H += neck_mask * (neck_base - H)
        rows = np.asarray(template["heights"])
        # Use the outside of the fitting profile, ignoring the hidden part.
        tau = (levels - height) / unit
        z = np.mean(
            [np.interp(levels, *np.transpose(profile)) for profile in obs["profiles"]], axis=0
        )
        strength = smooth(4, 23, tau) * smooth(99, 91, tau)
        delta = (z - H[:, 0]) * strength
        H += delta[:, None] * np.maximum(0, d[:, 2]) ** 3
        # Transfer brow and forehead *relative to the registered orbit*.
        # A deep-set eye below an otherwise unchanged template brow leaves
        # a shelf. Do not propagate its shift to the crown or the nape.
        eye_cut = next(sections(Mesh(self.current, self.mesh.f, None), [height]))
        reference = H[np.argmin(abs(rows))]
        offset = (eye_cut @ d.T).max(0) - reference
        # Fade out over the observed aperture's height. A wide eye
        # in a short face affects more of the lower forehead.
        lid = obs["features"]["eye"]
        aperture = np.ptp(np.vstack([lid["upper"], lid["lower"]])[:, 1])
        r = 0.5 * aperture / (obs["front"]["scale"] * unit)
        region = smooth(-4.8 * r, -1.7 * r, rows) * smooth(0.2 * r, -r, rows)
        if not obs.get("vault"):
            H += np.outer(region, offset * smooth(0, 0.51, d[:, 2]))
        seam = obs.get("vault", {}).get("front", {}).get("junction")
        slopes = np.gradient(H, levels, axis=0)
        p = self.current
        v = self.rest
        # Re-select the current tangent on every plane, including the back.
        f = self.mesh.f
        ia = f.ravel()
        ib = np.roll(f, -1, axis=1).ravel()
        good = (p[ib, 1] > p[ia, 1]) & (np.maximum(p[ia, 0], p[ib, 0]) >= 0)
        ia, ib = ia[good], ib[good]
        for h, y, support, tangent in zip(rows, levels, H, slopes, strict=True):
            use = (p[ia, 1] <= y) & (p[ib, 1] > y)
            u, w = ia[use], ib[use]
            if not len(u):
                continue
            t = ((y - p[u, 1]) / (p[w, 1] - p[u, 1]))[:, None]
            post = p[u] + t * (p[w] - p[u])
            pre = v[u] + t * (v[w] - v[u])
            samples = post @ d.T
            outer = np.argmax(samples, axis=0)
            error = support - samples[outer, np.arange(len(outer))]
            n = d.copy()
            n[:, 1] = -tangent
            # Interior facial landmarks outrank a prior at the same level.
            wt = np.where(d[:, 2] < 0.1, 0.96, 0.58)
            if -80 < h < 0:
                transfer = smooth(-85, -60, h) * smooth(-3, -27, h) * smooth(0.22, 0.62, d[:, 2])
                wt += 1.55 * transfer
            if -12 < h < 28:
                wt = np.where(d[:, 2] > 0.24, 0.47, wt)
            if 42 < h < 102:
                wt = np.where(d[:, 2] > 0.02, 0.17, wt)
            if h >= 120:
                wt = wt * 0.25
            if h <= -130:
                wt *= 0.65
            if seam and seam[0][0] <= y <= seam[-1][0]:
                wt[np.argmin(abs(d[:, 2]))] = 4.2
            wt /= np.sqrt(1 + tangent**2)
            self.push(pre[outer], n, error, wt, "cranium")

        # The prior alone does not guarantee that a measured neck width
        # survives the fit. Re-cut the surface at the actual stations.
        observations = obs["neckRows"]
        for axis, y, lo, hi in (
            (axis, *row)
            for key, axis in (("front", 0), ("side", 2))
            for book in observations
            for row in book[key]
        ):
            use = (p[ia, 1] <= y) & (p[ib, 1] > y)
            u, w = ia[use], ib[use]
            direction = p[w] - p[u]
            t = ((y - p[u, 1]) / direction[:, 1])[:, None]
            pre = v[u] + t * (v[w] - v[u])
            post = p[u] + t * direction
            ends = [(0.5 * (hi - lo), 1)] if axis == 0 else [(hi, 1), (lo, -1)]
            for target, sign in ends:
                k = np.argmax(post[:, axis] * sign)
                n = np.eye(3)[axis]
                n[1] = -direction[k, axis] / direction[k, 1]
                self.push(
                    pre[[k]],
                    n,
                    [target - post[k, axis]],
                    4.2 / (np.sqrt(len(observations)) * np.linalg.norm(n)),
                    "neck",
                )

        # Jaw observations are tangencies in the *front* camera. Locate
        # the gonial turn afresh and keep the lip and neck out of this set.
        self.oblique(frame, obs.get("oblique", []))
        lower = contour(obs["jaw"], frame.jaw)
        phi = np.linspace(0, np.arctan(-np.gradient(lower[:, 1], lower[:, 0]).min()), 53)
        n = np.stack([np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)
        choose = np.where(
            (v[:, 0] >= 0)
            & (v[:, 1] > height + 28)
            & (v[:, 1] < frame.jaw + 5)
            & (v[:, 2] > nose - 100 - 0.47 * abs(v[:, 0]))
        )[0]
        ids = choose[(p[choose] @ n.T).argmax(0)]
        error = (lower @ n.T).max(0) - np.sum(p[ids] * n, axis=1)
        self.push(v[ids], n, error, 4.2, "jaw")
        # The envelope cannot see a local dent. Intersect the actual facets
        # with sagittal planes and constrain the turn inside the convex hull.
        a1 = f.ravel()
        b1 = np.roll(f, -1, axis=1).ravel()
        keep = (p[a1, 0] < p[b1, 0]) & (p[b1, 0] >= 0) & (v[a1, 1] < frame.jaw + 4)
        a1, b1 = a1[keep], b1[keep]
        for x, h, g in zip(
            lower[::4, 0], lower[::4, 1], np.gradient(lower[:, 1], lower[:, 0])[::4], strict=True
        ):
            use = (p[a1, 0] <= x) & (p[b1, 0] > x)
            u, w = a1[use], b1[use]
            t = ((x - p[u, 0]) / (p[w, 0] - p[u, 0]))[:, None]
            pre = v[u] + t * (v[w] - v[u])
            post = p[u] + t * (p[w] - p[u])
            pick = np.argmax(np.where(pre[:, 2] > nose - 100 - 0.47 * x, post[:, 1], -np.inf))
            self.push(pre[[pick]], [-g, 1, 0], [h - post[pick, 1]], 6 / np.hypot(1, g), "arc")
        if obs["underJaw"]:
            from .mandibular import submental

            # Avoid the contour's steep end. The vertical profile owns that region.
            line = np.array(obs["underJaw"])[::2]
            zs, heights = line.T
            slope = np.gradient(heights, zs)
            jaw_faces = self.mesh.attrs.get("jawFaces", f)
            selected, tri, w = submental(Mesh(p, jaw_faces, None), line)
            U = (v[tri] * w[:, :, None]).sum(1)
            V = (p[tri] * w[:, :, None]).sum(1)
            n = np.c_[np.zeros(len(U)), np.ones(len(U)), -slope[selected]]
            wt = obs["underJawStrength"][::2][selected] / np.linalg.norm(n, axis=1)
            self.push(U, n, heights[selected] - V[:, 1], wt, "underJaw")

        # Complete the trace to the side with a lower-confidence condition.
        # The drawing may place the lip seam outside the anatomical lip.
        y = np.arange(height + 10, frame.jaw - 3, 2.0)
        depth = np.mean([np.interp(y, *np.transpose(path)) for path in obs["profiles"]], axis=0)
        slope = np.gradient(depth, y)
        for h, z, g in zip(y, depth, slope, strict=True):
            use = (p[ia, 1] <= h) & (p[ib, 1] > h)
            u, w = ia[use], ib[use]
            t = (h - p[u, 1]) / (p[w, 1] - p[u, 1])
            zs = p[u, 2] + t * (p[w, 2] - p[u, 2])
            j = zs.argmax()
            q = v[u[j]] + t[j] * (v[w[j]] - v[u[j]])
            self.push(q[None], np.array([0, -g, 1]), [z - zs[j]], 3.6 / np.hypot(g, 1), "profile")

    def run(self, damping):
        p, n, change, w, kind = zip(*self.rows, strict=True)
        p, n, change, w = map(np.concatenate, (p, n, change, w))
        mat = self.field.samples(p, n)
        target = change + mat @ self.field.params
        regular = self.field.penalty * damping
        system = vstack([mat.multiply(w[:, None]), regular], format="csr")
        b = np.r_[target * w, np.zeros(regular.shape[0])]
        # Scale columns so unconstrained cells away from the surface converge.
        scale = 1 / np.maximum(np.sqrt(np.asarray(system.power(2).sum(0)).ravel()), 1e-6)
        solve = lsmr(system @ diags(scale), b, atol=3e-7, btol=3e-7, maxiter=1000)
        if solve[1] not in [0, 1, 2, 4, 5]:
            raise ValueError(f"Volume solve failed {solve[1]}")
        self.field.solve(scale * solve[0])
        error = mat @ self.field.params - target
        keys = np.concatenate([[k] * len(row[0]) for k, row in zip(kind, self.rows, strict=True)])
        return {
            k: [round(float(func(abs(error[keys == k]))), 3) for func in (np.mean, np.max)]
            for k in sorted(set(kind))
        }


def smooth_turn(skin, chart, frame):
    """Fair the underside in its final scale, leaving the working apertures fixed."""
    p = skin.p
    u = frame.crown / 138
    a, y, z = ((p - [0, frame.eye[1], frame.nose]) / u + [0, 280, 187]).T
    x = abs(a)
    w = u * 13.5 * smooth(260, 340, y) * smooth(445, 395, y)
    w *= 1 - smooth(44, 12, x) * smooth(90, 130, z) * smooth(300, 320, y) * smooth(392, 359, y)
    w *= 1 - smooth(330, 301, y) * smooth(110, 87, x) * smooth(6, 24, x) * smooth(50, 85, z)
    w[np.r_[chart.lips.ravel(), np.ravel(chart.rims)]] = 0
    skin.p = thin_plate(p, skin.f, w)
    return skin.p - p


def conform(frame, skin, chart, obs, template, pitch=36.0, damping=0.25):
    base = Mesh(frame.position(skin.p), skin.f, None)
    delta = smooth_turn(base, chart, frame)
    field = Volume(base.p, pitch)
    eye = base.p[chart.rims[0]].reshape(-1, 3)
    lip = base.p[chart.lips[0]]
    y = base.p[:, 1]
    crown = base.p[np.argmin(y)]
    from .contour import throat

    curve, strength = throat(frame, obs)
    obs = {**obs, "underJaw": curve, "underJawStrength": strength}
    records = []
    for _ in range(4):
        fit = Fit(field, base)
        fit.shape(frame, template, obs)
        fit.anchor(eye, eye, 5.8, "rim")
        goal = lip.copy()
        goal[:, 2] += (
            frame.dz
            * frame.scale
            * smooth(frame.median + 24, frame.chin, chart.cfg["mouth"]["level"])
        )
        fit.anchor(lip, goal, 1.25, "lip")
        if obs.get("vault"):
            fit.push(crown[None], [0, 1, 0], [frame.top - field(crown[None])[0, 1]], 6.0, "pole")
        elif not obs["canopy"]:
            fit.anchor(crown[None], crown[None], 1.5, "crown")
        records.append(fit.run(damping))
    frame.sculpt = field
    frame.relax = field(base.p) - field(base.p - delta)
    return records
