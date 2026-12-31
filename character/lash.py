"""Construct a moving lash from two image contours and a 3D skin seam."""

import numpy as np
from .eye_design import lash_curves
from scipy.ndimage import gaussian_filter1d
from core.mesh import Mesh, course, split, join, smooth
from core.groom.fibre_contact import Support
from core.face.skindisk import loops


def lower_arc(x, bank):
    """Least squares with non-increasing tangent, across the entire ink domain."""
    from scipy.special import comb
    from scipy.optimize import lsq_linear

    t = ((x - x.min()) / np.ptp(x))[:, None]
    i = np.arange(6)
    B = comb(5, i) * t**i * (1 - t) ** (5 - i)
    # Control heights are an affine line minus integrated positive curvature.
    A = B @ np.column_stack([np.ones(6), i, np.maximum(i[:, None] - i[1:-1], 0)])
    coef = lsq_linear(A, bank, bounds=(-np.inf, [np.inf, np.inf, 0, 0, 0, 0])).x
    return A @ coef


def attachment(host, x, h):
    """Two rest stations on the same material. No re-projection in a pose."""
    ids = np.vstack([[0, 0], host.contour, [len(host.p) - 1] * 2])
    u = abs(host.p[ids[:, 0], 0])
    k = np.clip(np.searchsorted(u, x), 1, len(u) - 1)
    w = (x - u[k - 1]) / (u[k] - u[k - 1])
    return ids[k - 1 : k + 1].ravel(), np.outer([1 - w, w], [1 - h, h]).ravel()


def solid(p, counts, rgb, morph):
    q, tri = course(counts, cut=False)
    f = np.vstack([split(p, q, ()), tri])
    if np.sum(p[f[:, 0]] * np.cross(p[f[:, 1]], p[f[:, 2]])) > 0:
        f = np.vstack([split(p, q[:, ::-1], ()), tri[:, ::-1]])
    return Mesh(p, f, rgb, morph=morph, pairs=len(q))


def bristle(host, sign, entry, high, ink):
    from core.face.lashfan import blade

    bank, x, target, y, width = entry
    upper = bank == "upper"
    ids, w = attachment(host, x, 0.19 if upper else 0.6)
    origin = w @ host.p[ids]
    dx, dy = target - x, y - origin[1]
    if np.hypot(dx, dy) < 0.5:
        raise ValueError("Measure a distinct lash tip outside the stroke")
    length = np.hypot(dx, dy)
    # A flick is swept independently. Its tip cannot introduce a knot or
    # a change of curvature into the supporting eyelid.
    dz = 0.32 * length
    curve = [
        [0.0, 0.0, 0.0],
        [dx * 0.32, dy * 0.1, dz * 0.55],
        [dx * 0.8, dy * 0.53, dz * 0.91],
        [dx, dy, dz],
    ]
    p, t, n = blade(
        origin[None, :],
        sign,
        x,
        dict(path=curve, breadth=width),
        0,
        12 if high else 7,
        8,
    )
    delta = {k: np.broadcast_to(w @ d[ids], p.shape) for k, d in host.morph.items()}
    rgb = (w @ host.rgb[ids])[None, :] * (1 - t[:, None]) + t[:, None] * ink
    return solid(p, n, rgb, delta), ids, w


def corner(upper, lower, sign, span, color, parents=None):
    """The return is held between the outer liner and the end of the lower ink."""
    link = [attachment(upper, x, 0.62) for x in span]
    rings, sides = 22, 12
    t = np.linspace(0, 1, rings, endpoint=False)[:, None]
    phase = np.arange(sides) * 2 * np.pi / sides
    u = (1 - np.cos(phase)) / 2

    def loft(a, b, bend=1):
        inner, outer = [w @ a[ids] for ids, w in link]
        end = b[-1]
        # Leave the upper liner steeply on the inside. The two rails
        # have a common tip, with positive breadth up to the last ring.
        i = inner + t * (end - inner)
        o = outer + t * (end - outer)
        i[:, [0, 2]] += t * (1 - t) * (inner - end)[[0, 2]] * 0.75 * bend
        strip = i[:, None, :] + (o - i)[:, None, :] * u[:, None]
        return np.vstack([(inner + outer) / 2, strip.reshape(-1, 3), end])

    p = loft(upper.p, lower.p)
    p[1:-1, 2] += ((1 - t) * np.sin(phase) * 0.55).ravel()
    d = {k: loft(a, lower.morph[k]) for k, a in upper.morph.items()}
    if parents is not None:
        # Both rails become short at closure. Straight generators and a
        # section normal to the new triangle keep the return from turning inside out.
        for key in ("BlinkR" if sign < 0 else "BlinkL", "laughUpper"):
            pose = {**parents.get(key, {}), key: 1}
            if key not in d:
                continue
            a, b = [
                host.p
                + sum(w * host.morph[k] for k, w in pose.items() if k in host.morph)
                for host in (upper, lower)
            ]
            shape = loft(a, b, 0)
            inner, outer = [w @ a[ids] for ids, w in link]
            normal = sign * np.cross(outer - inner, b[-1] - inner)
            normal /= np.linalg.norm(normal)
            shape[1:-1] += ((1 - t) * np.sin(phase) * 0.55).reshape(-1, 1) * normal
            d[key] = (
                shape
                - p
                - sum(w * d[k] for k, w in parents.get(key, {}).items() if k in d)
            )
    v = np.repeat(np.r_[0, t.ravel(), 1], [1, *([sides] * rings), 1])[:, None]
    rgb = (1 - v) * color + v * lower.rgb[-1]
    return solid(p, [0, *([sides] * rings), 0], rgb, d)


def ribbon(skin, liner, eyes, sign, side, high, below=False):
    spec = eyes[side]
    obs = np.asarray(spec["lowerInk" if below else "ink"], float)
    width = obs[-1, 0] - obs[0, 0]
    # Sample the range of this stroke only. The flare has its own domain.
    angles = np.linspace(0, np.pi, 95 if high else 49)
    x = obs[0, 0] + width * (1 - np.cos(angles)) * 0.5
    if not below and "innerInk" in spec:
        # Here the measured upper rim includes the junction with a
        # separate branch. Keep that station when fitting the main stroke.
        from .eye_design import paired

        top, bottom = paired(obs, x)
    else:
        top, bottom = lash_curves(obs, x, below)
    if below:
        a = np.array(spec["ink"])
        hi, lo = lash_curves(a, x.clip(a[0, 0], a[-1, 0]))
        closed = lo - 0.26 * (lo - hi)
    ids = next(r for r in loops(skin.f) if (sign * skin.p[r, 0] > 0).all())
    ids = np.roll(ids, -np.argmin(sign * skin.p[ids, 0]))
    j = np.argmax(sign * skin.p[ids, 0])
    a, b = ids[: j + 1], np.r_[ids[0], ids[: j - 1 : -1]]
    upper, lower = sorted((a, b), key=lambda r: skin.p[r, 1].mean())

    def sample(points, idx):
        return np.stack(
            [np.interp(x, sign * skin.p[idx, 0], v) for v in points[idx].T], -1
        )

    base = sample(skin.p, lower if below else upper)
    gap = sample(skin.p, lower)[:, 1] - sample(skin.p, upper)[:, 1]
    # Fit the visible face of the brushstroke to the actual skin. The
    # return is embedded into the mobile root, including at both corners.
    rear = Support([(q.p, q.f) for q in (skin, liner)])
    f = np.linspace(0, 1, 7)
    half = (bottom - top) / 2
    mid = (top + bottom) / 2
    if below:
        # Preserve measured width, anchored to the actual inferior bank.
        mid = lower_arc(x, base[:, 1])
        top = mid - half
        bottom = mid + half
    else:
        # Solve the upper return against the real, tessellated skin bank.
        # The ink must cover the seam throughout the central opening.
        fraction = (x - x[0]) / width
        weight = smooth(0.02, 0.18, fraction) * smooth(0.95, 0.79, fraction)
        overlap = weight * np.maximum(base[:, 1] + 0.62 - bottom, 0)
        extend = gaussian_filter1d(overlap, 3)
        bottom += extend
        half = (bottom - top) / 2
    p = np.stack(
        np.broadcast_arrays(
            sign * x[:, None],
            top[:, None] + (bottom - top)[:, None] * f,
            mid[:, None] * 0,
        ),
        axis=-1,
    )
    depth = rear.depth(p.reshape(-1, 3), np.array([0.0, 0.0, 1.0])).reshape(p.shape[:2])
    support = np.maximum(base[:, 2] - 0.7, depth.max(1))
    front = gaussian_filter1d(support, 0.8) + 1.05
    if below:
        fit = np.polynomial.Chebyshev.fit(x, support, 4)(x)
        front = fit + max(0.85, float(np.max(support - fit)) + 0.3)
    else:
        front += 1.25 * smooth(0.29, 0.05, fraction)
    rows = 12 if high else 8
    t = np.linspace(0, 2 * np.pi, rows, endpoint=False)
    u = np.cos(t)
    v = np.sin(t)
    # Follow the whole lid through its degrees of freedom. An independent
    # displacement per station would imprint coarse socket corners on the stroke.
    mat = np.polynomial.chebyshev.chebvander((x - x[0]) / width * 2 - 1, 5)
    transport = mat @ np.linalg.pinv(mat)

    def geometry(move, compression, closed_pose=None):
        move = move.copy()
        move[:, :2] = transport @ move[:, :2]
        move[:, 2] = (
            transport @ move[:, 2] if below else gaussian_filter1d(move[:, 2], 1.0)
        )
        xx = sign * x + move[:, 0]
        height = half * compression
        yy = bottom + move[:, 1] - height
        zz = front + move[:, 2]
        if closed_pose is not None:
            from .closure import stroke

            corners, spec_pose, rim = closed_pose
            domain = np.asarray(spec["ink"])[[0, -1], 0]
            hi, lo = stroke(sign * xx, corners, spec_pose, domain)
            if below:
                yy = 0.5 * (hi + lo)
                # The fine lower line comes forward to the seam, under
                # the thick stroke, instead of sinking into the cheek.
                zz = np.interp(sign * xx, sign * rim[:, 0], rim[:, 2]) + 1.0
            else:
                yy, height = (hi + lo) / 2, (lo - hi) / 2
        thickness = np.minimum(1.7, height * 0.62)
        band = np.stack(
            np.broadcast_arrays(
                xx[:, None],
                yy[:, None] + height[:, None] * u,
                zz[:, None] + thickness[:, None] * v,
            ),
            -1,
        )
        return np.vstack([band[0, 0], band[1:-1].reshape(-1, 3), band[-1, 0]])

    rest = geometry(base * 0, 1.0)
    # Rim displacement has material coordinates. Preserve the inherited
    # parent corrections by transporting the full poses first.
    morph = {}

    def key(k):
        if k in morph:
            return morph[k]
        move = skin.morph[k].copy()
        parent = np.zeros_like(rest)
        for ancestor, w in eyes.get("_parents", {}).get(k, {}).items():
            if ancestor in skin.morph:
                move += w * skin.morph[ancestor]
                parent += w * key(ancestor)
        uv = sample(move, lower if below else upper)
        if np.max(abs(uv)) < 1e-7:
            morph[k] = -parent
        else:
            opening = np.median(
                (gap + sample(move, lower)[:, 1] - sample(move, upper)[:, 1])[
                    gap > 0.5 * max(gap)
                ]
            ) / np.median(gap[gap > 0.5 * max(gap)])
            amount = smooth(0.06, 0.96, opening)
            if below:
                # Both strips meet at one material line on closure. Merely
                # thinning the lower wedge leaves an outline below the eye.
                contact = smooth(0.38, 0.04, opening)
                sealed = transport @ sample(move, upper)
                sealed[:, 1] += closed - bottom
                uv[:, :2] += contact * (sealed[:, :2] - uv[:, :2])
                uv[:, 2] -= contact * 2.5
            closed_pose = None
            target = "blink" if k == ("BlinkR" if sign < 0 else "BlinkL") else k
            if target in eyes.get("closure", {}):
                ends = upper[[0, -1]]
                corners = (skin.p[ends, :2] + move[ends, :2]) * [sign, 1]
                closed_pose = (
                    corners,
                    eyes["closure"][target],
                    skin.p[upper] + move[upper],
                )
            morph[k] = (
                geometry(
                    uv,
                    (0.09 + 0.91 * amount) if below else (0.57 + 0.43 * amount),
                    closed_pose,
                )
                - rest
                - parent
            )
        if eyes.get("closure") and k in {"HalfL", "HalfR", "LaughArc"}:
            # The full open and closed drawings already interpolate the
            # changing stroke. The midpoint only adds the lid's excursion
            # around the globe, not the open ink shape a second time.
            rim = lower if below else upper
            coord = sign * skin.p[rim, 0]
            lift = np.polynomial.Polynomial.fit(coord, skin.morph[k][rim, 1], 3)
            morph[k][:, 1] = lift(np.clip(sign * rest[:, 0], coord[0], coord[-1]))
        return morph[k]

    for k in liner.morph:
        key(k)
    q, tri = course([0] + [rows] * (len(x) - 2) + [0], cut=False)
    face = np.vstack([split(rest, q, ()), tri])
    if np.sum(rest[face[:, 0]] * np.cross(rest[face[:, 1]], rest[face[:, 2]])) > 0:
        face = np.vstack([split(rest, q[:, ::-1], ()), tri[:, ::-1]])
    d = (abs(rest[:, 0]) - x[0]) / width
    level = np.r_[0, np.tile(u, len(x) - 2), 0]
    color = (
        np.array(eyes["liner"])[None, :]
        * (
            0.88
            + 0.45 * (1 - smooth(0.04, 0.32, d))
            + 0.21 * level
            + 0.2 * smooth(0.68, 0.96, d)
        )[:, None]
    )
    if below:
        fade = smooth(0.48, 1, d)[:, None]
        warm = np.array(eyes["liner"]) + [46, 14, 18]
        color = np.array(eyes["marginColor"]) * (0.72 - 0.60 * fade) + warm * (
            0.28 + 0.60 * fade
        )
    mesh = Mesh(rest, face, color, pairs=len(q), morph=morph)
    mesh.contour = np.arange(len(rest) - 2).reshape(-1, rows)[:, [rows // 2, 0]] + 1
    return mesh


def waterline(skin, eyes, sign, keys):
    """Return the skin margin into the eye. No outer wing from the asset."""
    from core.mesh import cells

    ids = next(r for r in loops(skin.f) if (sign * skin.p[r, 0] > 0).all())
    seam = skin.p[ids]
    x = sign * seam[:, 0]
    u = (x - min(x)) / np.ptp(x)
    j = np.argmin(x)
    k = np.argmax(x)
    a = (np.arange(len(ids)) - j) % len(ids) < (k - j) % len(ids)
    if seam[a, 1].mean() > seam[~a, 1].mean():
        a = ~a
    # Keep one common border with exactly the skin deltas, even for combined keys.
    p = np.broadcast_to(seam, (5, len(ids), 3)).copy()
    depth = np.array([0, 0.7, 2.5, 7, 22])
    p[:, :, 2] -= depth[:, None]
    p[:, :, 1] += (
        np.array([0, 0.12, 0.45, 1, 1.5])[:, None]
        * np.where(a, -1, 1)
        * np.sin(np.pi * u)
    )
    p = p.reshape(-1, 3)
    q = cells(np.arange(len(p)).reshape(-1, len(ids)), True)
    ink = np.asarray(eyes["liner"])
    skin_color = np.asarray(eyes["marginColor"])
    shade = smooth(0.68, 1, u) * 0.56 + a * 0.25 * smooth(0.12, 0.49, u)
    rgb = skin_color + (ink - skin_color) * shade[:, None]
    rgb = (rgb[None, :, :] * (1 - 0.21 * smooth(0, 16, depth))[:, None, None]).reshape(
        -1, 3
    )
    delta = {k: np.tile(skin.morph[k][ids], (len(depth), 1)) for k in keys}
    return Mesh(p, split(p, q, ()), rgb, pairs=len(q), morph=delta)


def inner_branch(host, sign, observations, ink, parents):
    """Carry the measured fork on the main stroke, including mixed closures."""
    from .eye_design import paired

    x = np.linspace(observations[0][0], observations[-1][0], 35)
    high, low = paired(observations, x)
    section = np.arange(8) * np.pi / 4
    rows = [0, *([8] * (len(x) - 2)), 0]
    ids = host.contour
    station = sign * host.p[ids[:, 0], 0]

    def guide(points):
        strip = points[ids]
        return np.array(
            [
                [np.interp(x, station, values) for values in rail.T]
                for rail in strip.transpose(1, 0, 2)
            ]
        )

    def loft(points, shut):
        upper, lower = guide(points)
        center = upper.copy()
        # During closure the fork folds against the same mobile lid.
        # The root stays in the upper stroke in every pose.
        center[1] += (1 - shut) * offset + shut * 0.4 * (lower[1] - upper[1])
        center[2] += (1 - shut) * (1 - np.linspace(0, 1, len(x))) * 0.4
        breadth = (low - high) * 0.5
        q = np.repeat(center.T[:, None, :], 8, axis=1)
        q[:, :, 1] += breadth[:, None] * np.cos(section)
        q[:, :, 2] += 0.42 * breadth[:, None] * np.sin(section)
        return np.vstack([q[0, 0], q[1:-1].reshape(-1, 3), q[-1, 0]])

    offset = (high + low) / 2 - guide(host.p)[0, 1]
    rest = loft(host.p, 0)
    delta = {}
    blink = "BlinkR" if sign < 0 else "BlinkL"

    def solve(key):
        if key not in delta:
            pose = {**parents.get(key, {}), key: 1}
            p = host.p + sum(
                w * host.morph[k] for k, w in pose.items() if k in host.morph
            )
            d = loft(p, pose.get(blink, 0)) - rest
            for k, w in parents.get(key, {}).items():
                if k in host.morph:
                    d -= w * solve(k)
            delta[key] = d
        return delta[key]

    for key in host.morph:
        solve(key)
    return solid(rest, rows, np.broadcast_to(ink, rest.shape).copy(), delta)


def install(model, profile, eyes):
    parts = model.meshes
    old = parts["Kohl"]
    ink = join([waterline(parts["Skin"], eyes, s, old.morph) for s in (-1, 1)])
    ink.material = old.material
    for k, v in old.attrs.items():
        ink.attrs[k] = np.repeat(v[:1], len(ink.p), axis=0)
    parts["Kohl"] = ink
    info = dict(eyes, _parents=profile["parents"])
    pair = [
        ribbon(parts["Skin"], ink, info, s, n, model.high)
        for s, n in [(-1, "left"), (1, "right")]
    ]
    pair.extend(
        ribbon(parts["Skin"], ink, info, s, n, model.high, True)
        for s, n in [(-1, "left"), (1, "right")]
        if "lowerInk" in eyes[n]
    )
    profile["lashCurves"] = []
    for p, shift in zip(pair, np.cumsum([0] + [len(q.p) for q in pair])):
        profile["lashCurves"].append((p.contour + shift).tolist())
    cursor = sum(len(q.p) for q in pair)
    profile["lashFibres"] = []
    bottom = iter(pair[2:])
    for i, (sign, side) in enumerate([(-1, "left"), (1, "right")]):
        spec = eyes[side]
        upper = pair[i]
        lower = next(bottom) if "lowerInk" in spec else None
        if "corner" in spec:
            wedge = corner(
                upper,
                lower,
                sign,
                spec["corner"],
                np.asarray(eyes["liner"]) + [39, 14, 15],
                profile["parents"] if eyes.get("closure") else None,
            )
            pair.append(wedge)
            cursor += len(wedge.p)
        for entry in spec.get("fibres", []):
            top = entry[0] == "upper"
            host = upper if top else lower
            shift = next(
                s
                for m, s in zip(pair, np.cumsum([0] + [len(q.p) for q in pair]))
                if m is host
            )
            tint = np.array(eyes["liner"]) + (0 if top else np.array([90, 52, 52]))
            piece, ids, w = bristle(host, sign, entry, model.high, tint)
            profile["lashFibres"].append(
                dict(
                    side=side,
                    bank=entry[0],
                    start=cursor,
                    end=cursor + len(piece.p) - 1,
                    anchors=(ids + shift).tolist(),
                    weights=w.tolist(),
                    target=[sign * entry[2], entry[3]],
                )
            )
            cursor += len(piece.p)
            pair.append(piece)
        if "innerInk" in spec:
            branch = inner_branch(
                upper,
                sign,
                spec["innerInk"],
                np.asarray(eyes["liner"]),
                profile["parents"],
            )
            pair.append(branch)
            cursor += len(branch.p)
    new = join(pair)
    new.material = "Lashes"
    template = parts["Lashes"]
    for k, v in template.attrs.items():
        new.attrs[k] = np.repeat(v[:1], len(new.p), axis=0)
    parts["Lashes"] = new
