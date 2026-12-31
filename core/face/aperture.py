"""Eye assemblies sharing the meridional eyelid margins."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

from ..mesh import Mesh, blend, gaussian, smooth, unit
from .irisfit import shadows
from .meridians import orbit, table
from .orbit import UV_RADIUS, polar
from .shapes import grid, join


def closure(j, key, parents):
    """A secondary expression may already include either or both lids."""
    target = "Blink" + "LR"[j]
    return float(key == target) + parents.get(key, {}).get(target, 0.0)


def lash_margin(chart, rim, j, key, spec, globe=None):
    hi, lo = rim
    side = 1 - 2 * j
    x = np.abs(hi[:, 0])
    t = (x - chart.inner) / (chart.outer - chart.inner)
    thickness = chart.lids(x, side, key)[2]
    sweep = smooth(0.46, 1, t)
    width = table(spec["margin"])(np.clip(t, 0, 1))[0]
    loop = np.vstack([hi, lo[-2:0:-1]])
    # A pale tear duct, then a cooler edge turned under the lashes.
    wall = blend(
        np.array(spec["inner"]),
        spec["lineEnd"],
        smooth(0.34, 0.91, np.r_[t, t[-2:0:-1]]),
    )
    deep = blend(wall, spec["shadow"], 0.49)
    dark = np.array(spec["liner"])
    warm = np.array(spec["lineEnd"])
    root = blend(warm, dark, smooth(0.06, 0.31, t) * 0.97)
    base = blend(np.array(spec["inner"]), spec["lowerInk"], smooth(0.135, 0.49, t))
    base = blend(base, spec["lineEnd"], 0.74 * smooth(0.68, 0.95, t))
    base = blend(base, spec["liner"], 0.48 * smooth(0.927, 1, t))
    band = []
    c = []
    # Keep the loop nearest the opening first for the animated penumbra.
    # The two lips of the lid roll in different directions. The glistening
    # lower shelf is in front of the cornea, above a pigmented hairline.
    for d, h in spec["roll"]:
        lashes = hi.copy()
        lashes[:, 0] += side * sweep * (4.97 * d**1.93 + 0.83 * np.sin(np.pi * d))
        transition = smooth(0.33, 0.112, t)
        duct = d * (1.18 * smooth(0.174, 0, t) - 0.91 * transition)
        lashes[:, 0] -= side * duct
        lashes[:, 1] -= d * thickness
        lashes[:, 2] += (h + d * (1.85 - 2.24 * sweep)) * (0.12 + 0.88 * smooth(0.03, 0.36, t))
        wing = smooth(0.74, 1, t)
        lashes[:, 2] -= 7.89 * wing * d**1.61
        lashes[:, 1] -= 1.1 * wing * d**1.27
        bottom = lo.copy()
        bottom[:, 0] += side * d * (1.39 * smooth(0.66, 0.99, t) - 0.09)
        bottom[:, 0] -= side * duct
        bottom[:, 1] += width * d
        bottom[:, 2] += (h * 0.58 + 0.17 * d) * (0.21 + 0.79 * smooth(0.056, 0.39, t))
        bottom[:, 2] -= 5.53 * wing * d**1.72
        # Round the tear duct with a shallow, monotonically rising shelf.
        # Sending it back towards the globe at the thickest point of the
        # upper liner doubles the band back during closure.
        rise = (0.12 + 0.88 * smooth(0.03, 0.36, t)) * (0.11 + 2.2 * d)
        for bar, origin in ((lashes, hi), (bottom, lo)):
            bar[:, 2] += transition * (origin[:, 2] + rise - bar[:, 2])
        # Spread the margin at the duct. Its edge must stay distinct
        # from the return even where the lower shelf is hairline thin.
        inner = smooth(0.135, 0, t)
        for bar in (lashes, bottom):
            bar[:, 2] += 0.48 * inner * d
            bar[:, 0] += 0.16 * side * inner * d
        # During a blink the upper rim turns toward the sweep of the
        # liner. Curl the wing towards us to keep its breadth.
        blink = closure(j, key, chart.parents)
        curl = blink * smooth(0.54, 0.96, t) * d**1.35
        lashes[:, 2] += 2.85 * curl
        lashes[:, 0] -= 2.1 * side * curl
        for bar, root_edge, profile in ((lashes, hi, "upper"), (bottom, lo, "lower")):
            extent, x, y, z, lift = spec["corner"][profile]
            if profile == "lower":
                # On closure the lower tangent goes from almost vertical to
                # horizontal. A purely lateral extension would run along or
                # even through that tangent on the smiling corrective.
                x = (1 - blink) * x + blink * 1.35
                y = (1 - blink) * y + blink * 2.23
            turn = [side * x * d, y * d, z * d + lift * np.sin(d * np.pi)]
            if profile == "lower":
                span = extent * (chart.outer - chart.inner)
                # The lower margin becomes almost vertical near the corner.
                # Distance round the bend tapers the wing without a square step.
                x0 = np.linspace(chart.inner, chart.outer, 101)
                y0 = chart.eye(x0)[1]
                step = np.hypot(np.diff(x0), np.diff(y0))
                dist = np.interp(abs(hi[:, 0]), x0, np.r_[np.cumsum(step[::-1])[::-1], 0.0])
                mix = np.maximum(0.0, 1.0 - dist / span) ** 1.7
            else:
                mix = smooth(1 - extent, 1, t)
            bar += mix[:, None] * (root_edge + turn - bar)
        band.append(np.vstack([lashes, bottom[-2:0:-1]]))
        top = blend(root, warm, smooth(0.46, 0.99, d) * 0.35 + 0.13 * gaussian(d - 0.344, 0.083))
        top = blend(top, [195, 96, 79], smooth(0.143, 0, t) ** 2 * 0.48)
        glint = np.maximum(gaussian(t - 0.31, 0.055), gaussian(t - 0.62, 0.032) * 0.69)
        line = blend(base, [253, 192, 173], smooth(0.53, 0.041, d) * (0.54 - 0.14 * sweep))
        line = blend(line, [255, 244, 230], glint * gaussian(d - 0.267, 0.104))
        line = blend(line, spec["red"], smooth(0.74, 1, d) * 0.46)
        line = blend(line, spec["inner"], smooth(0.28, 0.05, t))
        line = blend(line, spec["liner"], 0.79 * smooth(0.839, 0.981, t))
        c.append(np.vstack([top, line[-2:0:-1]]))
    # Both banks start at the exact waterline. The two different
    # roll profiles may diverge only after that first shared path.
    band[0] = loop
    n = len(c[0])
    center, radius = globe or (chart.center, chart.radius)
    white = radius - chart.cfg["eye"]["inset"]
    cap = center * np.array([side, 1, 1])
    clearance = white**2 - ((loop[:, :2] - cap[:2]) ** 2).sum(axis=1)
    if clearance.min() <= 0:
        raise ValueError("Lid extends beyond the supporting globe")
    back = loop.copy()
    # Round the inner margin back onto its support. Follow the
    # meridian of each opening, even in the sealed-lid correctives.
    s = np.r_[t, t[-2:0:-1]]
    duct = 1 - smooth(0.029, 0.36, s)
    x0 = back[:, 0].copy()
    back[:, 0] += side * duct * 1.36
    back[:, 2] = np.minimum(
        loop[:, 2] - 2.16,
        cap[2] + np.sqrt(white**2 - ((back[:, :2] - cap[:2]) ** 2).sum(1)) - 1.35,
    )
    steps = [0.003, 0.056, 0.136, 0.262, 0.42, 0.61, 0.80, 1]
    separation = np.sin(2 * np.pi * np.arange(n) / n)
    separation /= np.abs(separation) + 0.11
    for u in steps:
        p = blend(loop, back, u)
        p[:, 0] = x0 + (back[:, 0] - x0) * (0.24 * u + 0.76 * u**0.54)
        arch = np.sin(np.pi * u)
        p[:, 1] += (0.21 if key != "laughUpper" else 0.05) * arch * (loop[0, 1] - p[:, 1]) * duct
        # Upper and lower returns diverge behind the closed seam.
        p[:, 1] -= 2.5 * u**0.52 * separation
        warm_edge = blend(wall, deep, u)
        # The membrane turns toward the white on the inner wall.
        soft = blend(np.array(spec["inner"]), spec["white"], 0.61 * smooth(0.215, 0.84, u))
        band.append(p)
        c.append(blend(warm_edge, soft, 1 - smooth(0.043, 0.216, s)))
    return Mesh(np.vstack(band), np.empty((0, 3), int), np.vstack(c))


def fan_stations(control, count):
    """Sample the authored fan by reciprocal radius, once per layout."""
    path_at = table(control)
    marks = np.linspace(0, 1, count * 5 + 1)
    radius = path_at(marks)[-1]
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError("Nonpositive fan radius")
    # Stay dense at the pointed end even if the brush runs backwards.
    # The lash bends with the lid, the station parameters stay fixed.
    work = np.r_[0, np.cumsum(2 / (radius[:-1] + radius[1:]))]
    u = np.interp(np.linspace(0, work[-1], count), work, marks)
    return u, *path_at(u)


def plume(rim, chart, side, flutter, spec, layout, tuft):
    """A single swept fan, attached along an arc of the moving lid.

    Sections run from the buried root to the tip in either direction.
    The same stroke may taper towards the nose or around the temple.
    """
    from .stations import panels

    edge = rim[0]
    u, t, dx, dy, dz, r = fan_stations(tuft["edge"], layout[0])
    width, tilt, fall = tuft["shape"]
    begin, end, warmth = tuft["tone"]
    x = chart.inner + t * (chart.outer - chart.inner)
    q = np.stack([np.interp(x, abs(edge[:, 0]), column) for column in edge.T], 1)
    q += np.column_stack([side * dx, -dy * (1 - tilt * (1 - flutter)), dz])
    q[:, 1] += (1 - flutter) * np.sin(np.pi * u) * fall
    density = len(u) / 36
    q = gaussian_filter1d(q, 1.19 * density, axis=0, mode="nearest")
    path = unit(gaussian_filter1d(np.gradient(q, axis=0), 2.35 * density, axis=0, mode="nearest"))
    depth = unit(np.cross(path, [0.0, 1.0, 0.0]))
    up = unit(np.cross(depth, path))
    depth *= side
    size = np.maximum(5, np.rint(layout[1] * (r / r.max()) ** 0.78).astype(int))
    size[-1] = 0
    ids = np.repeat(np.arange(len(u)), np.maximum(1, size))
    a = np.concatenate([np.arange(max(1, n)) * 2 * np.pi / max(1, n) for n in size])
    height = r[ids].copy()
    height[-1] = 0
    p = q[ids] + height[:, None] * (
        up[ids] * np.cos(a[:, None]) + depth[ids] * np.sin(a[:, None]) * width
    )
    tone = blend(
        np.array(spec["liner"]),
        spec["lineEnd"],
        0.075 + warmth * smooth(begin, end, u[ids]) + 0.14 * gaussian(np.sin(a) - 0.7, 0.13),
    )
    p = np.vstack([q[0] - path[0] * r[0] * 0.3, p])
    c = np.vstack([spec["liner"], tone])
    f, cells = panels(p, [0, *size], reverse=side < 0, cut=False)
    return Mesh(p, f, c, quads=cells)


def fans(chart, rim, band, j, key, spec, layout):
    """Attach broad fans to the roll of each lid, in either LOD."""
    from .lashfan import blade, fan
    from .shapes import join_panels
    from .stations import panels

    side = 1 - 2 * j
    blink = closure(j, key, chart.parents)
    flutter = 1 - 0.58 * blink
    reach = chart.outer - chart.inner
    both = [plume(rim, chart, side, flutter, spec, layout["wing"], t) for t in spec["tufts"]]
    n = rim.shape[1]
    roll = band.p.reshape(-1, 2 * n - 2, 3)
    lanes = []
    for lower, station in enumerate(spec["root"]):
        a = roll[station]
        lanes.append(a[n - 1 :][::-1] if lower else a[:n])
    sides, spacing = layout["lash"]
    for section in spec.get("blades", []):
        at = chart.inner + section["root"] * reach
        span = np.linalg.norm(np.diff(section["path"], axis=0), axis=1).sum()
        rows = max(6, int(np.ceil(4 + 1.7 * span / spacing)))
        points, t, counts = blade(lanes[0], side, at, section, blink, rows, sides)
        colors = blend(np.array(spec["liner"]), spec["lineEnd"], 0.21 * t**2)
        faces, quads = panels(points, counts, reverse=side > 0, cut=False)
        both.append(Mesh(points, faces, colors, quads=quads))
    for start, run, rise, depth, width, hook in spec["fans"]:
        lower = start < 0
        x = chart.inner + abs(start) * reach
        # Counts follow the open shape and remain identical for correctives.
        length = np.linalg.norm([run, rise, depth, width])
        rows = max(7, int(np.ceil(4 + (2.4 * length + 1.89 * abs(run)) / spacing)))
        if lower:
            tone = blend(np.array(spec["lowerInk"]), spec["lineEnd"], smooth(0.67, 0.93, -start))
            tip = spec["red"]
            drop = rise * (1 - 0.46 * blink)
            width *= 1 - 0.32 * blink
            run *= 1 - 0.27 * blink
        else:
            tone = blend(np.array(spec["liner"]), spec["lineEnd"], smooth(0.32, 0.067, start))
            tip = blend(np.array(spec["lineEnd"]), spec["red"], smooth(0.36, 0.043, start))
            drop = -rise * (1 - blink) + (1.6 + 2.93 * smooth(0.17, 0.38, start)) * blink
            run *= 1 - 0.29 * blink
        stroke = [x, width, run, drop, depth, hook]
        points, t, counts = fan(lanes[lower], side, stroke, rows, sides)
        colors = blend(tone, tip, (0.76 if lower else 0.25) * t**2)
        faces, quads = panels(points, counts, reverse=side > 0, cut=False)
        both.append(Mesh(points, faces, colors, quads=quads))
    return join_panels(*both)


def wrap_margin(eye, ids, j, order, layout, parents, error):
    """Lay shorter and longer strips on the same moving lid.

    Transpose the original grid. Each station on the lid has a different
    return length through the rolled edge. Insert transition triangles
    only where two stations need different numbers of sections.
    """
    from ..mesh import split
    from .corners import divide
    from .stations import bounded_spacing, course
    from .topology import restore

    rim = np.r_[ids[0], ids[1, -2:0:-1]]
    n = len(rim)
    source = np.arange(len(eye.p)).reshape(2, -1, n)[j]
    channels = []
    quads = []
    tris = []
    shift = n
    for inward, pitch in enumerate(layout):
        samples = source[np.r_[0, order : len(source)]] if inward else source[:order]
        p = eye.p[samples].copy()
        step = np.diff(p, axis=0)
        tangent = unit(np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1))
        distance = np.linalg.norm(np.cross(tangent[:-1], step), axis=-1)
        arc = np.linalg.norm(step, axis=-1)
        length = 0.65 * distance + 0.35 * arc
        cumulative = np.vstack([np.zeros(n), np.cumsum(length, axis=0)])
        count = np.clip(np.rint(cumulative[-1] / pitch).astype(int), 1, len(samples) - 1)
        # Preserve the convex roll of the painted edge even if an even
        # length budget would place both samples behind its peak.
        tracks = [
            bounded_spacing(p[:, h], cumulative[:, h], k, None if inward else error)
            for h, k in enumerate(count)
        ]
        count = np.array([len(track) for track in tracks])
        along = np.repeat(np.arange(n), count)
        v = np.concatenate(tracks)
        lo = np.minimum(v.astype(int), len(p) - 2)
        a, b = samples[lo, along], samples[lo + 1, along]
        channels.append((a, b, v - lo))
        # Both surfaces meet along a complete, ordered ring. Keep it
        # first so the shadow and the checking tools use the same curve.
        q, t = course([*count, count[0]])
        starts = shift + np.r_[0, np.cumsum(count[:-1])]
        index = np.concatenate(
            [
                np.r_[h, begin + np.arange(k)]
                for h, (k, begin) in enumerate(zip(count, starts, strict=True))
            ]
        )
        if not inward:
            seam = (starts + count - 1)[: len(ids[0])]
        shift += len(along)
        if j != inward:
            q, t = q[:, ::-1], t[:, ::-1]
        quads.append(index[q % len(index)])
        tris.append(index[t % len(index)])

    def data(p):
        return np.vstack([p[source[0]], *(blend(p[a], p[b], u) for a, b, u in channels)])

    p = data(eye.p)
    c = data(eye.rgb)
    morph = {k: data(delta) for k, delta in eye.morph.items()}
    q = np.vstack(quads)
    deltas = [
        d + sum(w * morph[k] for k, w in parents.get(name, {}).items()) for name, d in morph.items()
    ]
    f = split(p, q, deltas)
    m = Mesh(p, np.vstack([f, *tris]), c, morph, quads=restore(f, q))
    return divide(m, [p, *(p + d for d in deltas)]), seam


def moving_bands(skin, rims, parents, generate):
    """Build two animated strips on a moving aperture with corrective keys."""
    from .shapes import join_panels

    shapes = {}
    region = np.unique(np.concatenate([r.ravel() for r in rims]))
    for key in ["", *[k for k, v in skin.morph.items() if np.any(v[region])]]:
        parts = []
        for j, ids in enumerate(rims):
            rim = skin.p[ids].copy()
            if key:
                rim += skin.morph[key][ids]
                for name, amount in parents.get(key, {}).items():
                    rim += skin.morph[name][ids] * amount
            parts.append(generate(j, rim, key))
        for k, v in zip(("Kohl", "Lashes"), zip(*parts, strict=True), strict=True):
            q = join_panels(*v)
            if not key:
                shapes[k] = q
            else:
                offset = q.p - shapes[k].p
                for name, amount in parents.get(key, {}).items():
                    offset -= shapes[k].morph[name] * amount
                shapes[k].morph[key] = offset
    return shapes


def seat_fans(lashes, band, spec, sides):
    """Keep each flared root attached after reducing the moving margin.

    Project in the neutral pose only. Moving an entire fan by its root's
    barycentric correction preserves the section and follows every residual.
    """
    from ..mesh import barycentric
    from .shapes import labels

    ids = labels(lashes)
    faces = band.p[band.f]
    plumes = len(spec["tufts"])
    count = plumes + len(spec["fans"]) + len(spec.get("blades", []))
    for i in range(2 * count):
        if i % count < plumes:
            continue
        group = np.flatnonzero(ids == i)
        root = group[0]
        q, ok = barycentric(lashes.p[root, :2], faces)
        candidates = np.flatnonzero(ok & (q.min(axis=1) >= 0))
        if not len(candidates):
            raise ValueError(f"Lash {i} misses the reduced lid")
        z = (q[candidates] * faces[candidates, :, 2]).sum(axis=1)
        k = candidates[np.argmin(np.abs(z - lashes.p[root, 2]))]
        triangle, weights = band.f[k], q[k]
        pairs = [(lashes.p, band.p, 0.12)]
        pairs.extend((delta, band.morph[key], 0.0) for key, delta in lashes.morph.items())
        second = group[1 + sides : 1 + 2 * sides]
        for points, support, inset in pairs:
            offset = weights @ support[triangle] - points[root]
            offset[2] -= inset
            points[group] += offset
            # Continue the centre line into the roll. A flat disc can
            # oppose the averaged vertex normals on a swept-back root.
            points[root] += 0.52 * (points[root] - points[second].mean(0))

    lashes.n = None


class Backing:
    """Conform the top of the kohl roll to the actual forehead in the neutral pose.

    Carry one continuous correction with the moving lid. Reprojecting
    independently on each key would let a fan slide across the lash line.
    """

    def __init__(self, skin, chart, globe, frame):
        from .finish import Seat
        from .silhouette import Surface

        center, radius = globe
        self.seat = Seat(frame, {"L": {"center": center, "radius": radius}}, chart)
        self.surface = Surface([Mesh(self.seat(skin.p) + frame.relax, skin.f, None)])
        self.rise = {}
        self.scale = frame.scale

    def lift(self, band, chart, j, rim, key, roll):
        m = len(rim[0])
        d = np.asarray(roll)[:, 0]
        strip = band.p.reshape(-1, 2 * m - 2, 3)[: len(d), :m]
        if not key:
            x, y, z = self.seat(strip[-1]).T
            h = self.surface.hit(x, y)
            u = (abs(rim[0, :, 0]) - chart.inner) / (chart.outer - chart.inner)
            delta = np.maximum(0, np.nan_to_num((h - z) / self.scale, nan=-1) + 0.68)
            rise = gaussian_filter1d(delta, 0.043 * m, mode="nearest")
            # The outer rail is a shared seam. Fading its contact to zero
            # cuts a skin-coloured hole through the root of an attached wing.
            self.rise[j] = np.maximum(rise, delta) * smooth(0.024, 0.24, u)
        strip[:, :, 2] += d[:, None] * self.rise[j][None, :]


def eye_surfaces(chart, skin, style, layout, globe, frame):
    from .shapes import join_panels

    backing = Backing(skin, chart, globe, frame)

    def build(j, rim, key):
        # The two waterlines meet while the two skin banks stay apart.
        # Include Half so its residual carries exactly half this contact.
        blink = closure(j, key, chart.parents)
        if blink:
            rim = rim.copy()
            if blink == 1:
                rim[:] = rim.mean(0)
            else:
                u = (np.abs(rim[0, :, 0]) - chart.inner) / (chart.outer - chart.inner)
                d = chart.cfg["eye"]["wetEdge"] * smooth(0, 0.09, np.minimum(u, 1 - u))
                rim[:, :, 1] += np.array([1, -1])[:, None] * blink * d
        band = lash_margin(chart, rim, j, key, style, globe)
        backing.lift(band, chart, j, rim, key, style["roll"])
        return band, fans(chart, rim, band, j, key, style, layout)

    shapes = moving_bands(skin, chart.rims, chart.parents, build)
    raw = shapes["Kohl"]
    borders = [
        wrap_margin(
            raw,
            ids,
            j,
            len(style["roll"]),
            layout["margin"],
            chart.parents,
            layout["rollError"],
        )
        for j, ids in enumerate(chart.rims)
    ]
    borders, seams = zip(*borders, strict=True)
    k = shapes["Kohl"] = join_panels(*borders)
    k.attrs["lashBoundary"] = (seams[0], len(borders[0].p) + seams[1])
    k.morph = {name: np.vstack([b.morph[name] for b in borders]) for name in raw.morph}
    k.n = None
    seat_fans(shapes["Lashes"], k, style, layout["lash"][0])
    return shapes


def return_depth(gap, rho):
    """Sink the cap's edge through the white instead of leaving a cut rim."""
    return (gap + 0.115) * smooth(0.918, 0.997, rho)


def optical_globe(spec, diameter):
    """Seat an iris below a fixed orbital support without resculpting the skin."""
    support, radius = orbit(spec)
    x, y = spec["pupil"]
    dx, dz = diameter
    gap = spec["separation"]
    inset = spec["inset"] - gap
    initial = radius - inset
    dy = y - support[1]
    depth2 = initial**2 - (x - support[0]) ** 2 - dy**2
    if not np.isfinite([dx, dz, depth2]).all() or dx <= 0 or depth2 <= 0 or min(gap, inset) <= 0:
        raise ValueError("Invalid iris chord or unsupported pupil")
    z = support[2] + np.sqrt(depth2)
    forward = unit(np.array([-dz, 0.0, dx]))
    # The measured visible diameter ends where the rolled lip meets the white.
    visible = brentq(lambda u: return_depth(gap, u) - gap, 0, 1)
    width = np.hypot(dx, dz) * UV_RADIUS / visible

    def centre(r):
        return np.array([x, support[1], z]) - np.sqrt(r * r - dy * dy) * forward

    # Contain the new white entirely inside the original iris sphere.
    # The pupil and axis fix two coordinates. Take the largest feasible
    # radius up to the original, reserving space for the gaze and iris.
    def excess(r):
        return np.linalg.norm(centre(r) - support) + r - gap - initial

    lower = max(width, spec["iris"][1], abs(dy))
    if lower >= initial or excess(lower) >= 0:
        raise ValueError("Measured iris cannot fit behind the eyelids")
    r = initial if excess(initial) <= 0 else brentq(excess, lower, initial)
    pivot = centre(r)
    # Include diagonal gaze, whose two independent displacements add.
    rim = np.asarray(spec["rim"])
    aperture = np.array([np.ptp(rim[:, 0]), np.max(rim[:, 2] - rim[:, 1])])
    sx, up, down = spec["stroke"]
    reach = np.abs(np.array([x, y]) - pivot[:2]) + aperture * [sx, max(up, down)]
    if np.linalg.norm(reach) >= r:
        raise ValueError("Gaze exceeds the measured globe")
    return pivot, r + inset, width


def eyes(chart, m, materials, palette, layout, globe, frame):
    from ..mesh import split
    from .corners import as_panels

    cols, rows = layout["sclera"]
    overhang = {**palette["eye"]["overhang"], "grid": layout["shadow"]}
    cfg = chart.cfg["eye"]
    style = palette["eye"]
    pivot, radius, width = globe
    m.update(eye_surfaces(chart, m["Skin"], style, layout, (pivot, radius), frame))
    materials["Kohl"] = {"unlit": True}
    materials["Lashes"] = {"unlit": True}
    materials["Iris"] = {"map": "Iris", "twoSided": False, "unlit": True}
    materials["Sclera"] = {"rough": 0.84, "specular": 0.03, "twoSided": False}
    materials["Overhang"] = {"unlit": True, "alpha": 1, "twoSided": False}
    sockets = {}
    shells = []
    for j, side in enumerate("LR"):
        s = 1 - 2 * j
        center = pivot * [s, 1, 1]
        white_r = radius - cfg["inset"]
        iris_r = white_r + cfg["separation"]
        dx, dy = (np.array(cfg["pupil"]) * [s, 1] - center[:2]) / iris_r
        forward = np.array([dx, dy, np.sqrt(1 - dx * dx - dy * dy)])
        eye = polar(center, iris_r, forward, width, cfg["iris"][1], *layout["iris"])
        # Roll the edge of the iris back into the shell. A cap cut
        # parallel to the rim leaves an exposed gap at grazing angles.
        rho = np.linalg.norm(eye.uv - 0.5, axis=1) * 2
        eye.p -= eye.n * return_depth(cfg["separation"], rho)[:, None]
        eye.material = "Iris"
        m["Iris" + side] = eye
        # A complete spherical cap can cross narrow temples. Cover
        # the envelope of the mobile margins plus a runout into the lid.
        a = np.linspace(chart.inner - 5, chart.outer + 3.36, 213)
        edges = np.array([chart.lids(a, s, k)[:2] for k in ["", *m["Skin"].morph]])
        low, high = edges.min(axis=(0, 1)), edges.max(axis=(0, 1))
        u = np.linspace(0, 1, rows)[:, None]
        y = (low - 5) * (1 - u) + (high + 5) * u
        # The optional runout may cross the equator of a smaller
        # globe, especially on the extra rows above the outer corner.
        # Shorten it smoothly at each latitude; keep the white spherical.
        reach = white_r**2 - (y - center[1]) ** 2
        if np.min(reach) <= 0:
            raise ValueError("Lid height exceeds the orbital sphere")
        cap = center[0] * s
        limit = cap + np.sqrt(reach) - 0.36
        if np.any((a <= chart.outer) & (a > limit)):
            raise ValueError("The orbital equator cuts across a moving lid")
        x = s * (a - 0.284 * np.logaddexp(0, (a - limit) / 0.284))
        dz = reach - (x - center[0]) ** 2
        if np.min(dz) <= 0:
            raise ValueError("The orbital equator cuts across the sclera")
        z = center[2] + np.sqrt(dz)
        # Even spacing along each spherical strip. In a frontal grid
        # the edges stretch out near the equator of the globe.
        xyz = np.stack([x, y, z], -1)
        even = []
        for q in xyz:
            lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            even.append(
                np.array([np.interp(np.linspace(0, lengths[-1], cols), lengths, c) for c in q.T]).T
            )
        p = center + unit(np.vstack(even) - center) * white_r
        f = grid(rows, cols)
        current = Mesh(p, f if s > 0 else f[:, ::-1], None, n=unit(p - center))
        x, y, _ = current.p.T
        t = (x * s - chart.inner) / (chart.outer - chart.inner)
        c = blend(np.array(style["white"]), style["shadow"], smooth(266, 245, y) ** 1.46)
        c = blend(c, style["inner"], smooth(0.206, 0.0, t) * 0.28)
        c = blend(c, style["lineEnd"], smooth(0.85, 1, t) * 0.27)
        current.rgb = c
        current.uv = None
        shells.append(current)
        socket = {
            "center": center.tolist(),
            "forward": forward.tolist(),
            "radius": radius,
            "irisRadius": iris_r,
        }
        sockets[side] = socket
    from .brows import features

    shadows(
        m,
        sockets,
        overhang,
        chart.parents,
        features(chart),
        count=2 * chart.rims[0].shape[1] - 2,
    )
    v = as_panels(join(*shells))
    v.f = split(v.p, v.quads, [])
    m["Sclera"] = as_panels(v)
    return sockets
