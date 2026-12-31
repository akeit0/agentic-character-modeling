"""Wrap an editable quad cage over a measured meridian sculpt."""

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, PchipInterpolator
from scipy.sparse import csr_matrix

from ..mesh import Mesh, smooth, split


def quads(rings, closed=True):
    a, b = rings[:-1], rings[1:]
    q = np.stack([a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)], axis=2)
    return (q if closed else q[:, :-1]).reshape(-1, 4)


def cardinal(x, first, last, knots=None):
    """Compact cubic cardinal basis. Continue each lip independently."""
    j = np.clip(np.floor(x).astype(int) - 1, first, last - 3)[:, None] + np.arange(4)
    left = np.clip(np.floor(x).astype(int), first, last - 1)
    l = left - j[:, 0]
    v = np.eye(4)[l]
    w = np.eye(4)[l + 1]

    def station(k):
        return k if knots is None else knots(k)

    y = station(left)
    step = station(left + 1) - y
    t = ((station(x) - y) / step)[:, None]
    f = 3 * t**2 - 2 * t**3

    def slope(i):
        a = np.maximum(i - 1, 0)
        b = np.minimum(i + 1, 3)
        return (np.eye(4)[b] - np.eye(4)[a]) * (
            step / (station(j[:, 0] + b) - station(j[:, 0] + a))
        )[:, None]

    return j, v * (1 - f) + w * f + t * (1 - t) * ((1 - t) * slope(l) - t * slope(l + 1))


class Atlas:
    def __init__(self, chart, skin, under, girth, seam):
        self.under = under
        self.seam = seam
        self.source = skin
        self.angle = np.degrees(chart.angle)
        w = len(self.angle)
        self.column = PchipInterpolator(np.r_[self.angle, 180.0], np.arange(w + 1))
        self.latitude = np.array([chart.erow, chart.mrow - 1])
        self.inv = np.vstack((chart.inv, len(chart.active) + np.arange(w * under).reshape(-1, w)))
        self.bottom = len(self.inv) - 3
        self.body = np.arange(self.inv.max() + 1, len(skin.p)).reshape(-1, girth)
        # A continuous material coordinate along latitude, with separate
        # one-sided limits at the two moving cuts.
        dp = np.diff(skin.p[self.inv], axis=0)
        lengths = np.delete(np.linalg.norm(dp, axis=2), [chart.erow, chart.mrow], axis=0)
        self.spacing = PchipInterpolator(
            np.arange(self.bottom + 1), np.r_[0, np.cumsum(np.mean(lengths, axis=1))]
        )

    def sample(self, uv):
        theta, v = uv.T
        a, b = self.latitude
        side = (v > a).astype(int) + (v > b).astype(int)
        first = np.choose(side, [0, a, b])
        last = np.choose(side, [a, b, self.bottom])
        i, wi = cardinal(v, first, last, self.spacing)
        w = len(self.angle)
        # Cubic in degrees, including the seam at the nape.
        u = self.column((theta + 180) % 360 - 180)
        j = np.floor(u).astype(int)[:, None] + np.arange(-1, 3)
        s = self.angle[j % w] + 360 * (j // w)
        h = s[:, 2] - s[:, 1]
        t = ((theta + 180) % 360 - 180 - s[:, 1]) / h
        f = t * t * (3 - 2 * t)
        d = t * (1 - t) ** 2 * h / (s[:, 2] - s[:, 0])
        e = -t * t * (1 - t) * h / (s[:, 3] - s[:, 1])
        wj = np.stack([-d, 1 - f - e, f + d, e], axis=1)
        idx = self.inv[i[:, :, None] + side[:, None, None], j[:, None, :] % w]
        entry = (wi[:, :, None] * wj[:, None, :]).ravel()
        return csr_matrix(
            (entry, idx.ravel(), np.arange(0, entry.size + 1, 16)),
            shape=(len(uv), len(self.source.p)),
        )


def perimeter(ids):
    # Begin at the top left and walk along the top.
    return np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]


def crown(atlas, start, boundary, bands, offset):
    # A rounded square with four poles, not a triangle fan. XZ is a
    # regular coordinate chart all the way over the top of the skull.
    n = len(boundary) // 4
    grid = offset + np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    core = np.roll(perimeter(grid)[::-1], n // 2 + 1)
    assert core[0] == grid[0, n // 2] and core[n] == grid[n // 2, 0]
    bands_id = np.arange((bands - 1) * 4 * n).reshape(-1, 4 * n) + grid.max() + 1
    loops = np.vstack([core, bands_id, boundary])
    faces = np.vstack([quads(grid, False), quads(loops)])
    src = atlas.source.p[atlas.inv[: start + 3]].reshape(-1, 3)
    field = CloughTocher2DInterpolator(src[:, [0, 2]], src[:, 1])
    theta = np.linspace(-np.pi, np.pi, 4 * n, endpoint=False)
    rim = atlas.sample(np.c_[np.degrees(theta), np.full(len(theta), start)]) @ atlas.source.p
    center = np.mean(rim[:, [0, 2]], axis=0)
    radius = np.ptp(rim[:, [0, 2]], axis=0) * 0.5
    y, x = np.mgrid[-1 : 1 : complex(n + 1), -1 : 1 : complex(n + 1)]
    corner = np.stack([x * (1 - 0.14 * y * y), y * (1 - 0.14 * x * x)], 2).reshape(-1, 2)
    mid = center + 0.538 * radius * corner
    steps = np.arange(1, bands) / bands
    t = (steps * (1.25 - 0.25 * steps))[:, None, None]
    path = (1 - t) * mid[core - offset] + t * rim[:, [0, 2]][None]
    xz = np.vstack([mid, path.reshape(-1, 2)])
    p = np.c_[xz[:, 0], field(xz), xz[:, 1]]
    if not np.isfinite(p).all():
        raise ValueError("Crown patch extends beyond measured dome")
    return p, faces


def nape(atlas, uv, axis, spec):
    # Move excess edge rows out of the compressed band behind the ears.
    # Integrate in 3D so the route down the back is independent of the
    # turn under the chin and of the spacing chosen at the nose.
    keep, full = spec["rear"]
    start = spec["start"]
    field = atlas.source.p[atlas.inv]
    arc = np.linalg.norm(np.diff(field, axis=0), axis=2)
    arc = np.delete(arc, atlas.latitude + [0, 1], axis=0)
    arc = np.r_[np.zeros((1, arc.shape[1])), arc.cumsum(0)]
    arc = arc[start:] - arc[start]
    arc /= arc[-1]
    stations = np.linspace(0, 1, len(uv))
    v = np.arange(start, atlas.bottom + 1)
    target = np.stack([np.interp(stations, col, v) for col in arc.T], axis=1)
    for i, row in enumerate(uv):
        material = np.interp(row[:, 0], atlas.angle, target[i])
        row[:, 1] += smooth(keep, full, abs(axis)) * (material - row[:, 1])


def belts(atlas, seam, spec):
    n = spec["columns"]
    axis = np.arange(-n // 2, n // 2)
    center = abs(axis)
    u = np.r_[atlas.angle, 180.0]
    az = np.abs((np.r_[seam, 180.0] + 180) % 360 - 180)
    collar = PchipInterpolator(az[len(u) // 2 :], u[len(u) // 2 :])(center * 360 / n)
    sphere = center * 360 / n
    a, b = atlas.latitude
    height = [
        spec["start"],
        *spec["forehead"],
        a - spec["eye"]["reach"],
        a,
        a + spec["eye"]["reach"],
        b - spec["lip"]["reach"],
        b,
        b + spec["lip"]["reach"],
        len(atlas.inv) - 3 - atlas.under,
        atlas.bottom,
    ]
    rows = spec["rows"]
    axis_v = np.r_[
        height[0],
        np.concatenate(
            [
                np.linspace(l, r, k + 1)[1:]
                for l, r, k in zip(height[:-1], height[1:], rows, strict=True)
            ]
        ),
    ]

    def knot_curve(points):
        points = np.r_[[[0, 0]], points, [[n // 2, 180.0]]]
        return PchipInterpolator(*points.T)(center)

    eye = knot_curve(spec["eye"]["columns"])
    lip = knot_curve(spec["lip"]["columns"])
    jaw = knot_curve(spec["jaw"])
    grid = []
    for v in axis_v:
        q = smooth(height[0], a - spec["eye"]["reach"], v)
        r = smooth(a + spec["eye"]["reach"], b - spec["lip"]["reach"], v)
        s = smooth(b + spec["lip"]["reach"], height[-2] - 2, v)
        t = smooth(height[-2] + 2, atlas.bottom, v)
        angle = (1 - q) * sphere + q * (
            (1 - r) * eye + r * ((1 - s) * lip + s * ((1 - t) * jaw + t * collar))
        )
        grid.append(np.c_[np.sign(axis) * angle, np.full(n, v)])
    uv = np.array(grid)
    if "rear" in spec:
        nape(atlas, uv, axis, spec)
    ids = np.arange(len(uv) * n).reshape(-1, n)
    keep = np.ones((len(ids) - 1, n), bool)
    windows = []
    for name, sign, v in [("eye", 1, a), ("eye", -1, a), ("lip", 1, b)]:
        layout = spec[name]
        left, right = np.sort(sign * np.array(layout["range"])) + n // 2
        bottom = np.searchsorted(axis_v, v + layout["reach"])
        top = np.searchsorted(axis_v, v - layout["reach"])
        if left < 0 or right >= n or not np.all(keep[top:bottom, left:right]):
            raise ValueError("Rim patches overlap or cross the nape")
        keep[top:bottom, left:right] = False
        outer = ids[top : bottom + 1, left : right + 1]
        windows.append((layout, v, outer))
    f = quads(ids)[keep.ravel()]
    return uv.reshape(-1, 2), f, windows, ids


def distribute(points, faces, locked, metric, cycles, weight=0.0):
    """Untangle a slit chart while fitting approximately square corners.

    Each signed Jacobian uses two edges of an actual quad. The reciprocal
    area continues linearly under a small positive threshold so optimisation
    can start even from overlapping cells. Both margins remain fixed.
    """
    from scipy.optimize import minimize

    xy = points / np.asarray(metric)
    free = np.ones(len(points), bool)
    free[locked] = False
    idx = np.flatnonzero(free)
    rest = xy[idx].copy()
    span = faces.ravel()

    def count(a):
        return np.bincount(span, a.ravel(), minlength=len(points))

    def objective(z):
        xy[idx] = z.reshape(-1, 2)
        x, y = xy[faces].transpose(2, 0, 1)
        a, b = np.roll(x, 1, 1) - x, np.roll(y, 1, 1) - y
        c, d = np.roll(x, -1, 1) - x, np.roll(y, -1, 1) - y
        jac = a * d - b * c
        energy = 0.5 * (a * a + b * b + c * c + d * d)
        floor = 0.12
        w = 1 / np.maximum(floor, jac)
        barrier = w * np.maximum(0, floor - jac)
        factor = w * (1 + barrier + 0.5 * barrier**2)
        # Near-conformal corners and a gentle penalty on stretched edges.
        e = (energy + 0.24) * (factor + 0.12)
        g = -(w**2) * (energy + 0.24) * (1 + barrier)
        dg = factor + 0.12
        ea = dg * a + g * d
        eb = dg * b - g * c
        ec = dg * c - g * b
        ed = dg * d + g * a

        def assemble(u, v):
            return count(np.roll(u, -1, 1) - u + np.roll(v, 1, 1) - v)

        gradient = np.stack([assemble(ea, ec)[idx], assemble(eb, ed)[idx]], 1)
        motion = xy[idx] - rest
        return e.sum() + weight * (motion**2).sum(), (gradient + 2 * weight * motion).ravel()

    result = minimize(
        objective,
        xy[idx].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": cycles, "ftol": 1e-11},
    )
    xy[idx] = result.x.reshape(-1, 2)
    return xy * metric


def aperture(layout, margin, lat, outer, uv, offset):
    # The two corners are welded. Each fans into two quadrants before
    # the first complete loop. Neighbouring loops each contain 2n+8 edges.
    n = margin.shape[1] - 1
    h, w = np.array(outer.shape) - 1
    if h % 2 or h + w != n + 4:
        raise ValueError(f"Expected an even height and width+height = {n + 4}, got {w} x {h}")
    frame = np.roll(perimeter(outer), h // 2 - 2)
    x = margin[0]
    a, b = layout["step"]
    middle = [[x[-1] + a, lat - b], [x[-1] + a, lat], [x[-1] + a, lat + b]]
    end = [[x[0] - a, lat + b], [x[0] - a, lat], [x[0] - a, lat - b]]
    inner = np.vstack(
        [
            np.c_[x, np.full(n + 1, lat - b)],
            middle,
            np.c_[x[::-1], np.full(n + 1, lat + b)],
            end,
        ]
    )
    t = np.linspace(0, 1, layout["rings"])[:, None, None]
    cage = (1 - t) * inner + t * uv[frame]
    # Line up the poles of the patch with the surrounding field.
    for _ in range(layout["relax"]):
        cage[1:-1] = 0.25 * (
            cage[2:] + cage[:-2] + np.roll(cage[1:-1], 1, axis=1) + np.roll(cage[1:-1], -1, axis=1)
        )
    ids = np.arange(2 * n) + offset
    from .loops import banks, fan

    rim = banks(ids)
    band = np.vstack(
        [
            np.arange((len(cage) - 1) * len(frame)).reshape(-1, len(frame)) + offset + 2 * n,
            frame,
        ]
    )
    row = fan(band[0], rim)
    # The band expands outwards, opposite to the standard row order.
    flat = np.c_[np.r_[x, x[-2:0:-1]], np.full(2 * n, lat)]
    frame_index = np.arange(len(frame)) + band[-2, -1] + 1
    source = band[-1].copy()
    band[-1] = frame_index
    f = np.vstack([row, quads(band)[:, ::-1]])
    coords = np.vstack([flat, cage.reshape(-1, 2)])
    if layout["relax"]:
        coords = distribute(
            coords,
            f - offset,
            np.r_[ids, frame_index] - offset,
            np.array(layout["step"]),
            layout["relax"],
        )
    band[-1] = source
    return coords[: -len(frame)], np.vstack([row, quads(band)[:, ::-1]]), rim, band


def mapping(atlas, chart, seam, plan):
    uv, f, windows, grid = belts(atlas, seam, plan)
    rim = []
    rings = []
    anchors = []
    for i, ((layout, lat, outer), edge) in enumerate(
        zip(windows, [*chart.rims, chart.lips], strict=True)
    ):
        sign = -1 if i == 1 else 1
        ids = edge[:, ::sign]
        col = np.searchsorted(atlas.inv[int(lat) + (i == 2)], ids[0])
        intervals = sum(np.array(outer.shape) - 1) - 4
        t = np.linspace(0, len(col) - 1, intervals + 1)
        sample, weight = cardinal(t, 0, len(col) - 1)
        x = np.sum(atlas.angle[col[sample]] * weight, axis=1)
        pos = np.stack([x, np.full(len(x), lat)])
        new, faces, cut, band = aperture(layout, pos, lat, outer, uv, len(uv))
        remap = ids[:, sample][:, ::sign]
        anchors.append((remap.reshape(-1, 4), np.tile(weight[::sign], (2, 1))))
        f = np.vstack([f, faces])
        uv = np.vstack([uv, new])
        rim.append(cut[:, ::sign])
        rings.append(band)
    use = np.unique(f)
    forward = np.full(len(uv), -1)
    forward[use] = np.arange(len(use))
    cuts = [forward[x] for x in rim]
    fixed = np.concatenate([x.ravel() for x in rim])
    # Keep the two coincident sides independent. Never let the cubic
    # transfer cross the slit, even in a fully closed expression.
    fixed = forward[fixed]
    cols, weight = [np.vstack(x) for x in zip(*anchors, strict=True)]
    source = csr_matrix(
        (weight.ravel(), cols.ravel(), np.arange(len(cols) + 1) * 4),
        shape=(len(cols), len(atlas.source.p)),
    )
    return (
        uv[use],
        forward[f],
        cuts,
        [forward[x] for x in rings],
        forward[grid],
        (fixed, source),
    )


def track(atlas, chart, p, morph, faces, cut, rings, config, angle, pitch=0, halo=0):
    """Keep the separating margins exact when opening a lid or the mouth.

    Relax interior cells in the plane of the opening. Cast each point
    back onto the actual posed sculpt along the aperture's viewing axis.
    Solve correctives in their full pose and subtract the posed parents.
    """
    from .silhouette import Surface

    edge = np.unique(cut)
    region = np.r_[edge, rings.ravel()]
    active = rings[:-1].ravel()
    for _ in range(halo):
        active = np.setdiff1d(region, edge)
        region = np.unique(faces[np.isin(faces, active).any(1)])
    lut = np.full(len(p), -1)
    lut[region] = np.arange(len(region))
    ids = lut[faces]
    cells = ids[np.all(ids >= 0, axis=1)]
    anchors = lut[np.setdiff1d(region, active)]
    weight, step, iterations = config
    theta = np.deg2rad(angle)
    tilt = np.deg2rad(pitch)
    plane = np.array(
        [
            [np.cos(theta), 0, -np.sin(theta)],
            [
                -np.sin(theta) * np.sin(tilt),
                np.cos(tilt),
                -np.cos(theta) * np.sin(tilt),
            ],
        ]
    ).T
    normal = np.broadcast_to(np.cross(*plane.T), (len(active), 3))

    def fitted(q, target):
        xy = q[region] @ plane
        moved = distribute(xy, cells, anchors, step, iterations, weight) - xy
        point = q[active] + moved[lut[active]] @ plane.T
        return Surface([Mesh(target, atlas.source.f, None)]).project(point, normal, 9)

    def full(base, shapes, key):
        return (
            base
            + shapes[key]
            + sum(w * shapes[name] for name, w in chart.parents.get(key, {}).items())
        )

    result = {}
    for key in morph:
        moved = any(np.any(morph[k][edge]) for k in [key, *chart.parents.get(key, {})])
        if not moved:
            continue
        q = full(p, morph, key)
        target = full(atlas.source.p, atlas.source.morph, key)
        result[key] = fitted(q, target)
    if angle or pitch:
        p[active] = fitted(p, atlas.source.p)
    for key, points in result.items():
        delta = points - p[active]
        for k, w in chart.parents.get(key, {}).items():
            delta -= w * morph[k][active]
        morph[key][active] = delta


def body_grid(atlas, plan, columns):
    from .flow import balance

    idx = atlas.body
    h, w = idx.shape
    idx = idx[:, (w // 2 - np.arange(w)) % w]
    data = atlas.source.p[idx]

    def sample(uv, data=data):
        x, y = uv.T
        c = np.floor(x).astype(int)
        i = np.clip(np.floor(y).astype(int), 0, h - 2)
        a, b = data[i, c % w], data[i, (c + 1) % w]
        e, f = data[i + 1, c % w], data[i + 1, (c + 1) % w]
        u = (x - c)[:, None]
        v = (y - i)[:, None]
        s = a + u * (b - a)
        t = e + u * (f - e)
        return s + (t - s) * v, (b - a) * (1 - v) + (f - e) * v, t - s

    count, steps, hold, *cfg = plan
    width = np.linalg.norm(data - np.roll(data, 1, axis=1), axis=2).mean(1)
    lengths = np.linalg.norm(np.diff(data, axis=0), axis=2).mean(1)
    spacing = np.r_[0, np.cumsum(2 * lengths / (width[:-1] + width[1:]))]
    query = np.interp(np.linspace(0, spacing[-1], count), spacing, np.arange(h))
    uv = np.stack(np.meshgrid(np.arange(columns) * w / columns, query), axis=2).reshape(-1, 2)
    table = np.arange(count * columns).reshape(-1, columns)
    active = np.ones(len(uv), bool)
    active[table[[0, -1]]] = False
    if cfg:
        from ..mesh import normals

        active[table[-1]] = True
        field = normals(atlas.source.p, atlas.source.f)[idx]
        uv = balance(
            sample,
            uv,
            quads(table),
            active,
            steps,
            hold,
            lambda u: sample(u, field),
            *cfg,
            lock_v=table[-1],
        )
    else:
        uv = balance(sample, uv, quads(table), active, steps, hold)
    if not (np.min(uv[:, 1]) >= 0 and np.max(uv[:, 1]) <= h - 1):
        raise ValueError("Torso patch outside the sculpt")
    cols, cw = cardinal(uv[:, 0] + w, 0, 3 * w)
    rows, rw = cardinal(uv[:, 1], 0, h - 1)
    samples = idx[rows[:, :, None], cols[:, None, :] % w]
    op = csr_matrix(
        (
            (rw[:, :, None] * cw[:, None, :]).ravel(),
            samples.ravel(),
            np.arange(len(uv) + 1) * 16,
        ),
        shape=(len(uv), len(atlas.source.p)),
    )
    return op, table


def distribute_profile(atlas, uv, spec):
    """Place meridians along the nasal turn, chin and throat by arc and turn."""
    a, b = atlas.latitude
    mid = len(atlas.angle) // 2
    cut = len(atlas.inv) - 3 - atlas.under
    p = atlas.source.p[atlas.inv[:, mid]]
    p = np.delete(p, [a + 1, b + 2], axis=0)
    u, v = uv.T
    center = u == 0
    first = a + spec["eye"]["reach"]
    last = b - spec["lip"]["reach"]
    from ..mesh import unit

    def adapt(lo, hi, span, radius):
        k = np.arange(lo, hi + 1)
        x = p[k]
        line = np.diff(x, axis=0)
        turn = np.linalg.norm(np.diff(unit(line), axis=0), axis=1)
        measure = np.linalg.norm(line, axis=1) + 0.5 * radius * (np.r_[0, turn] + np.r_[turn, 0])
        length = np.r_[0, measure.cumsum()]
        points = np.sort(v[center & (v >= lo) & (v <= hi)])
        target = np.interp(np.linspace(0, length[-1], len(points)), length, k)
        select = (v > lo) & (v < hi)
        shift = np.interp(v[select], points, target)
        v[select] += smooth(span, 1, abs(u[select])) * (shift - v[select])

    width, narrow, angle = spec["tip"]
    adapt(first, last, 22, angle)
    adapt(b + spec["lip"]["reach"], cut, 67, 8)
    adapt(cut, atlas.bottom, 78, spec["under"])
    radial = smooth(width, 0, abs(u)) * smooth(first, first + 8, v) * smooth(last, last - 13, v)
    u *= 1 - radial * (1 - narrow)


def build(atlas, chart, plan):
    seam = atlas.seam
    if plan["columns"] % 8 or plan["bands"] < 2:
        raise ValueError("Dome perimeter must be a multiple of eight and extend at least two bands")
    uv, quads_head, cuts, loops, grid, (fixed, source) = mapping(atlas, chart, seam, plan)
    borders = grid[[0, -1]]
    if "balance" in plan:
        from .flow import balance, chart_surface

        start, cycles, hold, *turn = plan["balance"]
        active = abs(uv[:, 0]) > start
        active[borders] = False
        active[fixed] = False
        for loop in loops:
            active[loop] = False
        tangent = None
        if turn:
            from ..mesh import normals

            tangent = chart_surface(atlas, normals(atlas.source.p, atlas.source.f))
        uv = balance(chart_surface(atlas), uv, quads_head, active, cycles, hold, tangent, *turn)
    if "tip" in plan:
        distribute_profile(atlas, uv, plan)
    op = atlas.sample(uv)
    p = op @ atlas.source.p
    p[fixed] = source @ atlas.source.p
    top, faces_top = crown(atlas, plan["start"], borders[0], plan["bands"], len(p))
    torso, table = body_grid(atlas, plan["body"], plan["columns"])
    tail = table + len(p) + len(top)
    faces_body = quads(np.vstack([borders[1], tail]))
    p = np.vstack([p, top, torso @ atlas.source.p])
    faces = np.vstack([quads_head, faces_top, faces_body])
    morph = {}
    for key, d in atlas.source.morph.items():
        delta = op @ d
        delta[fixed] = source @ d
        morph[key] = np.vstack([delta, np.zeros_like(top), torso @ d])
    for i, name in enumerate(["eye", "eye", "lip"]):
        if "track" in plan[name]:
            angle = plan[name].get("yaw", 0) * (-1 if i == 1 else 1)
            track(
                atlas,
                chart,
                p,
                morph,
                faces,
                cuts[i],
                loops[i],
                plan[name]["track"],
                angle,
                plan[name].get("pitch", 0),
                plan[name].get("halo", 0),
            )

    def variants():
        for key, d in morph.items():
            yield d + sum(w * morph[k] for k, w in chart.parents.get(key, {}).items())

    tri = split(p, faces, variants())
    mesh = Mesh(p, tri, None, morph, quads=faces)
    from copy import copy

    target = copy(chart)
    target.rims = cuts[:2]
    target.lips = cuts[2]
    target.loops = loops
    # Continuous belts below the oral window. Keep the nape separate.
    side = plan["columns"] // 4
    target.lower = grid[-1 - sum(plan["rows"][-2:]) :, side : 3 * side + 1]
    return mesh, target


def flow_jaw(mesh, chart, symmetric):
    """Rebalance only after the fitted jaw has been posed and faired."""
    from .flow import redistribute

    grid = chart.lower
    if np.any(grid < 0):
        raise ValueError("Openings cannot cross the lower jaw patch")
    faces = quads(np.arange(grid.size).reshape(grid.shape), closed=False)
    live = np.zeros_like(grid, bool)
    live[1:-2, 1:-1] = True
    keys = [mesh.p, *mesh.morph.values()]
    values = [field[grid] for field in keys]
    redistribute(values[0], faces, live, values, symmetric)
    for field, balanced in zip(keys, values, strict=True):
        field[grid] = balanced
    mesh.n = None
