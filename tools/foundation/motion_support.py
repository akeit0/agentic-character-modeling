"""Quasi-static lip bands and skin on the fitted jaw, then a rigid dental seat."""

from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from core.face.shapes import subset
from core.fair import operators
from core.mesh import smooth

from .cheek_support import chart_traction, posed_support
from .flesh import design
from .jaw_acting import JawActing, clear_blade, lift_path, plan_smiles, seat_limits

# Rig semantics, independent of the camera and of any review threshold.
# Deliberate pursing and near-closed acting keep their own lip controls.
SMILES = frozenset(("happy", "laugh"))
OPENING = SMILES.union(("aa", "ee", "ih", "surprised"))


class IncompatibleSeat(ValueError):
    """A rigid adjustment alone would lose coverage or the visible edge."""


def seat_arch(skin, teeth, profile, seam):
    """Solve once at fitting time. Never move skin to hide the incisors."""
    from core.face.contact import edges

    from .dentition import bite_levels

    origin = np.asarray(profile["marks"]["mouth"])
    radius = np.ptp(skin.p[seam, 0]) / 2
    upper = teeth.p[: len(teeth.p) // 2]
    h, front = bite_levels(teeth)
    keys = list(profile["jaw"]["turns"])
    face = subset(skin, np.max(abs(skin.p - origin), axis=1) < 4.2 * radius)
    # Keep at least 40% of each designed positive smile exposure.
    exposures = {
        name: float(
            upper[:, 1].max() - (skin.p[seam, 1] + skin.morph[name][seam, 1]).min()
        )
        for name in keys
        if name in ("happy", "laugh")
    }
    x = skin.p[seam, 0] - origin[0]
    limit, budget = seat_limits(
        teeth, origin, radius, min(-x.min(), x.max()), exposures.values()
    )
    step = radius / 150
    grid = np.arange(h.min() - limit - step, h.max() + 2 * step, step)
    mask = np.full(len(grid), np.inf)
    poses = 0
    start, end = edges(face.f).T

    def measure(p):
        nonlocal poses
        y = p[:, 1]
        lo = np.searchsorted(grid, y, side="left")
        first = np.minimum(lo[start], lo[end])
        count = abs(lo[start] - lo[end])
        index = np.repeat(np.arange(len(count)), count)
        row = np.arange(len(index)) + (first + count - count.cumsum())[index]
        a = p[start[index]]
        d = p[end[index]] - a
        z = a[:, 2] + (grid[row] - a[:, 1]) * d[:, 2] / d[:, 1]
        np.maximum.at(current := np.full_like(mask, -np.inf), row, z)
        if not np.all(np.isfinite(current)):
            raise ValueError("Missing face coverage near incisors")
        np.minimum(mask, current, out=mask)
        poses += 1

    zero = np.zeros_like(face.p)
    motions = [zero, *[face.morph[k] for k in keys]]
    for d in motions:
        measure(face.p + d)
    for a, b in combinations(motions, 2):
        for t in np.arange(1, 8) / 8:
            measure(face.p + a * (1 - t) + b * t)
    # Search the full interval. The section envelope need not be monotone.
    lifts = np.linspace(0.0, limit, int(np.ceil(limit / step)) + 1)
    margin = np.min(np.interp(h[None, :] - lifts[:, None], grid, mask) - front, axis=1)
    # Budget the moving lip over the rigid crown. The centre bevel
    # (from labial maximum to cutting edge) supplies a geometric
    # minimum. Prefer about half of the neutral lip pad in projection,
    # subject to the authored exposure and overjet. No cheek inflation.
    gap = origin[2] - upper[:, 2].max()
    line = abs(upper[:, 0] - origin[0])
    mid = upper[line <= line.min() + radius * 1e-4]
    bevel = np.ptp([mid[:, 2].max(), mid[mid[:, 1].argmax(), 2]])
    overjet = upper[:, 2].max() - teeth.p[len(teeth.p) // 2 :, 2].max()
    if bevel <= 0 or gap <= 0 or budget < 0:
        raise IncompatibleSeat("Missing maxillary support or reversed bite")
    preferred = gap / 2
    required = np.maximum(0.0, bevel - margin)
    choices = np.flatnonzero(required < budget)
    if not len(choices):
        raise IncompatibleSeat(
            f"No rigid seat gives visible incisors and side cover, need {required.min():.3f}, have {budget:.3f}"
        )
    # Equilibrium of a placement spring with a unilateral pad, with the
    # bevel as minimum room. A lift is shared by all moods and vowels.
    depth = (preferred - margin) * budget**2 / (budget**2 + bevel**2)
    setback = np.maximum(required, np.minimum(depth, budget))
    cost = (
        (lifts / limit) ** 2
        + (setback / budget) ** 2
        + (np.maximum(0, preferred - margin - setback) / bevel) ** 2
    )
    i = choices[np.argmin(cost[choices])]
    upper[:, 1] -= lifts[i]
    upper[:, 2] -= setback[i]
    return dict(
        setback=float(setback[i]),
        bevel=float(bevel),
        initialGap=float(gap),
        overjet=float(overjet - setback[i]),
        lift=float(lifts[i]),
        limit=limit,
        clearance=float(margin[i] + setback[i]),
        poses=poses,
        exposure={k: v - lifts[i] for k, v in exposures.items()},
    )


def excursion(teeth, key, profile, points):
    # Lower teeth carry the joint rotation and the translation of its centre.
    c, s = profile["jaw"]["turns"][key]
    rotation = np.array([[c, -s], [s, c]])
    low = slice(len(teeth.p) // 2, None)
    p = teeth.p[low, 1:]
    q = p + teeth.morph[key][low, 1:]
    return (points[:, 1:] - p.mean(0)) @ rotation + q.mean(0) - points[:, 1:]


def skin_equilibrium(skin, seam, movement, drive, depth, radius, mobile, corners, gap):
    """Quasi-static membrane. Work in each triangle's neutral tangent frame."""
    p = skin.p
    free = np.setdiff1d(np.flatnonzero(mobile > 0.04), seam)
    f = skin.f[np.isin(skin.f, free).any(axis=1)]
    # Compute the 3 x 2 stretch map per triangle in an orthonormal material chart.
    a, b, c = p[f].transpose(1, 0, 2)
    e = b - a
    x = np.linalg.norm(e, axis=1)
    if not np.all(x > 0):
        raise ValueError("Collapsed material edge")
    tangent = e / x[:, None]
    y = np.sum((c - a) * tangent, axis=1)
    h = np.linalg.norm(c - a - y[:, None] * tangent, axis=1)
    if not np.all(h > 0):
        raise ValueError("Collapsed material triangle")
    patch = x * h * 0.5
    g = np.zeros((len(f), 2, 3))
    g[:, 0, 1] = 1 / x
    g[:, 1, 1] = -y / (h * x)
    g[:, 1, 2] = 1 / h
    g[:, :, 0] = -g[:, :, 1:].sum(axis=2)
    G = coo_matrix(
        (
            g.ravel(),
            (np.repeat(np.arange(len(f) * 2), 3), np.repeat(f, 2, axis=0).ravel()),
        ),
        shape=(len(f) * 2, len(p)),
    ).tocsr()
    # Thin layer attached to the skull and the moving jaw. Keep the
    # displacement continuous without welding opposite lips in space.
    L, mass = operators(p, skin.f)
    active = np.setdiff1d(np.unique(L[:, free].nonzero()[0]), seam)
    B = L[active]
    A = G[:, free].T @ diags(np.repeat(patch, 2))
    # Unit corotational stiffness, half a unit of shear resistance
    # relative to the deeper tissue, and curvature of displacement.
    K = 1.5 * (A @ G) + (0.29 * radius) ** 2 * (
        B[:, free].T @ diags(1 / mass[active]) @ B
    )
    # Deformation is expressed relative to rest. The neutral face is an
    # exact stationary state, even if it is curved and asymmetric.
    d = drive.copy()
    d[:, 2] = depth
    d[seam] = movement
    anchor = mass[free] / (1.6 * gap * mobile[free]) ** 2
    for point in corners:
        distance = np.linalg.norm(p[free] - point, axis=1)
        anchor += mass[free] * np.exp(-0.5 * (distance / gap) ** 2) / (gap * 0.45) ** 2
    lu = splu((K[:, free] + diags(anchor)).tocsc())
    rest = G @ p
    rhs = anchor[:, None] * d[free]
    for it in range(96):
        F = (G @ (p + d)).reshape(-1, 2, 3)
        U, _, V = np.linalg.svd(F, full_matrices=False)
        R = (U @ V).reshape(-1, 3)
        residual = rhs - anchor[:, None] * d[free] - K @ d + A @ (R - rest)
        step = lu.solve(residual)
        d[free] += step
        increment = float(np.max(abs(step)) / radius)
        if increment < 1e-5:
            record = dict(iterations=it + 1, lastStepOverRadius=increment)
            record["minChartAreaRatio"] = chart_traction(skin, seam, d, free, lu)
            return d, record
    raise ValueError("Perioral equilibrium did not converge")


def arc(points):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def lip_bands(
    rest, edge, mx, my, mz, gap, teeth, jaw, wide, surface, arcs, roll, plan, samples
):
    upper, lower = arcs
    curvature = path = None
    if wide:
        from .cheek_support import cheek_arcs

        curvature = cheek_arcs(
            rest, upper[[0, -1]], mx, 0.5 * np.ptp(rest[:, 0]), surface
        )
        path = lift_path(rest, edge, upper, curvature, (mx, my, mz), gap, plan, samples)
    # Distribute material along each driven frontal outline. The smile
    # upper band uses the same rule after integrating its lift.
    for rim in [upper, lower]:
        j = np.argmin(abs(rest[rim, 0] - mx))
        for strand in (rim[j::-1], rim[j:]):
            length = arc(rest[strand])
            target = arc(edge[strand, :2])
            for ax in (0, 1):
                edge[strand, ax] = np.interp(
                    length / length[-1], target / target[-1], edge[strand, ax]
                )
    # Arc elongation of the two lip bands. Use a circular cross section
    # shrinking with the inverse square root of longitudinal stretch.
    edge[:, 2] = rest[:, 2]
    pulls = []
    weights = []
    arches = np.split(teeth.p, 2)
    for strand, arch in zip((upper, lower), arches, strict=True):
        length = arc(rest[strand])
        stretch = arc(edge[strand])[-1] / length[-1]
        u = 2 * length / length[-1] - 1
        width = 1 - u * u
        weights.append(width)
        excursion_y = abs(np.interp(0, u, (edge - rest)[strand, 1]))

        lever = abs(arch[:, 1] - my).max()
        projection = lever / np.hypot(lever, excursion_y)
        pulls.append(gap * (1 - projection / np.sqrt(max(1, stretch))))
    # A broad smile slides around the cheek in posed_support. Thinning
    # the corners as well would count the lateral retreat twice.
    corner = 0 if wide else np.mean(pulls)
    pulls[1] += roll
    for strand, weight, pull in zip((upper, lower), weights, pulls, strict=True):
        base = jaw[strand, 1] if strand is lower else 0
        edge[strand, 2] = (
            rest[strand, 2] + weight * (base - pull) - (1 - weight) * corner
        )
    return pulls, curvature, path


def stretch_pose(skin, tongue, teeth, key, seam, profile, tissue=None, plan=None):
    if tissue is None:
        tissue = design(skin, seam, profile, teeth)
    mx, my, mz = profile["marks"]["mouth"]
    rest = skin.p[seam]
    radius = np.ptp(rest[:, 0]) / 2
    maxilla, mandible = np.split(teeth.p, 2)
    gap = mz - maxilla[:, 2].max()
    lever = abs(mandible[:, 1] - my).max()
    reserve = mz - mandible[:, 2].max()
    if min(gap, lever, reserve, radius) <= 0:
        raise ValueError("Cannot establish lip support")
    edge = rest.copy()
    edge[:, :2] += skin.morph[key][seam, :2]
    a, b = sorted((rest[:, 0].argmin(), rest[:, 0].argmax()))
    arcs = [np.arange(a, b + 1), np.arange(b, a + len(rest) + 1) % len(rest)]
    arcs.sort(key=lambda ids: edge[ids, 1].mean())
    lower = arcs[1]
    mid = lower[np.argmin(abs(rest[lower, 0] - mx))]
    # The authored oral excursion describes the opening, even when
    # the drawn jaw border travels less than the lower lip.
    oral = excursion(teeth, key, profile, skin.p)
    acting = JawActing(**profile["jawActing"]) if "jawActing" in profile else None
    if acting is not None:
        jaw, roll, command = acting.support(
            skin, teeth, profile, key, tissue, seam[mid], edge[mid, 1]
        )
    else:
        jaw, roll = oral, 0.0
    wide = key in SMILES
    from .cheek_support import Surface, upper_pose, wrap_bands
    from .flesh import loading

    surface = Surface([skin]) if wide else None
    samples = (acting.upper or {}).get(key) if acting else None
    if wide and plan is None:
        plan = plan_smiles(
            skin,
            teeth,
            profile,
            seam,
            [k for k in profile["jaw"]["turns"] if k in SMILES],
        )
    pulls, k, path = lip_bands(
        rest,
        edge,
        mx,
        my,
        mz,
        gap,
        teeth,
        oral[seam],
        wide,
        surface,
        arcs,
        roll,
        plan,
        samples,
    )
    report = {}
    cheeks = None
    # Compose the independent upper face first and use its moved
    # locations as the elastic reference, including the eyelid contact.
    if wide:
        wrap_bands(skin, seam, edge, arcs, mx, radius, surface, k)
        band, base = upper_pose(skin, key, profile, seam, radius, gap, tissue, report)
        cheeks = (k, band, base)
    if acting is not None:
        command["incisor"] = acting.seat(
            teeth, key, mx, edge[mid], np.ptp(edge[:, 1]), tissue
        )
    target, paths = loading(tissue, skin.p, seam, jaw, edge, (a, b), wide)
    from dataclasses import replace

    reference = replace(skin, p=base) if wide else skin
    movement = edge - reference.p[seam]
    predictor, record = skin_equilibrium(
        reference,
        seam,
        movement,
        target,
        target[:, 2],
        radius,
        tissue.mobility,
        rest[[a, b]],
        gap,
    )
    solved, state = posed_support(
        skin,
        key,
        profile,
        seam,
        edge,
        arcs,
        tissue,
        predictor,
        jaw,
        cheeks,
        teeth,
        report,
    )
    skin.morph[key] = solved
    record.update(state)
    h = tissue.chin
    if path is not None:
        if acting is None:
            record["upperGuide"] = path
        else:
            command["upper"] = path
    if acting is not None:
        record["acting"] = command
        record["oralAtChin"] = oral[h].tolist()
    record.update(
        bandRetreat=pulls,
        pathRatios=paths,
        chinTravel=solved[h, 1:].tolist(),
        jawAtChin=jaw[h].tolist(),
        chinRest=skin.p[h].tolist(),
    )
    if not wide:
        return record
    # Unarticulated laughter: carry the blade with the floor of the mouth.
    top = edge[:, 1].min()
    height = np.ptp(edge[:, 1])
    tp = tongue.p + tongue.morph[key]
    blade = smooth(tongue.p[:, 2].min(), tongue.p[:, 2].max(), tongue.p[:, 2])
    swing = excursion(teeth, key, profile, tongue.p)
    lead = tongue.p[:, 2].argmax()
    tongue.morph[key][:, 2] += blade * (
        0.5 * swing[lead, 1] - tongue.morph[key][lead, 2]
    )
    pivot = tp[:, 1].min()
    drop = max(0, top + 0.5 * height - pivot)
    tongue.morph[key][:, 1] += drop * blade
    return record


def articulate(meshes, profile, seam, *, fit_tongue=True):
    if "oralAnatomy" in profile:
        from .oral_bind import assemble

        return assemble(meshes, profile, seam, fit_tongue=fit_tongue)
    skin, tongue, teeth = (meshes[n] for n in ("Skin", "Tongue", "Teeth"))
    tissue = design(skin, seam, profile, teeth)
    if "jawActing" in profile:
        JawActing(**profile["jawActing"]).paint(teeth)
    plan = plan_smiles(
        skin, teeth, profile, seam, [k for k in profile["jaw"]["turns"] if k in SMILES]
    )
    solved = {
        name: stretch_pose(skin, tongue, teeth, name, seam, profile, tissue, plan)
        for name in profile["jaw"]["turns"]
        if name in OPENING
    }
    if "jawActing" in profile and fit_tongue:
        clear_blade(tongue, teeth, profile["marks"]["mouth"], tissue, solved)
    skin.n = tongue.n = None
    seat = seat_arch(skin, teeth, profile, seam)
    seat["spread"] = [name for name in solved if name in SMILES]
    seat["equilibrium"] = solved
    seat["tissue"] = tissue.record()
    return seat


def foundation_support(meshes, profile, lips):
    """Carry the cut of the foundation into its existing ordered lining."""
    skin, wall = meshes["Skin"], meshes["Contact"]
    seam = np.r_[lips[0], lips[1, -2:0:-1]]
    n = len(seam)
    if len(wall.p) % n or not np.allclose(wall.p[:n], skin.p[seam]):
        raise ValueError("Expected the lining to start at the lip cut")
    seat = articulate(meshes, profile, seam, fit_tongue=False)
    weight = 1 - smooth(0.0, 1.0, np.linspace(0.0, 1.0, len(wall.p) // n))
    extra = [key for path in profile.get("lipPaths", {}).values() for key in path]
    for name in [*seat["equilibrium"], *extra]:
        if name in extra:
            wall.morph[name] = np.zeros_like(wall.p)
        delta = skin.morph[name][seam] - wall.morph[name][:n]
        wall.morph[name].reshape(-1, n, 3)[:] += weight[:, None, None] * delta
    wall.n = None
    return seat
