"""Support the moving facial sheet in its posed chart, including the open rim.

First solve in-plane motion with a non-collapsing cut. Then resolve depth
against the actor's two cheek arcs, the jaw, and the composed lid pose.
Nothing in here depends on a review camera, acceptance limits, or a face id.
"""

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import vstack
from scipy.spatial import cKDTree

from core.expressions import mix
from core.face.ocular import displaced
from core.face.silhouette import Surface
from core.face.skindisk import loops
from core.fair import flexure
from core.mesh import smooth

from .flesh import Load, equilibrium


def dual_faces(skin):
    if skin.quads is None:
        raise ValueError("The moving facial sheet requires ordered quads")
    return np.array(
        [
            skin.quads[:, order].reshape(-1, 3)
            for order in ([0, 1, 2, 0, 2, 3], [1, 2, 3, 1, 3, 0])
        ]
    )


def chart_traction(skin, seam, d, free, lu):
    """Unilateral area constraint on both diagonals at the opening.

    A 3-D membrane can roll over at a sharp corner even if no edge has
    collapsed. Require a single-valued frontal chart for this stylised
    skin. Allow up to fourfold compression. The free skin bears the load
    through the same elastic operator. Do not relocate the authored cut.
    """
    p = skin.p
    pairs = dual_faces(skin).reshape(-1, 3)
    origin = p[seam].mean(0)
    radius = np.ptp(p[seam, 0]) / 2
    # Include the full mobile chart, beyond the two rings adjoining the
    # seam. The chin return is a different chart and can turn out of view.
    zone = np.linalg.norm(p - origin, axis=1) < 2.35 * radius
    tri = pairs[zone[pairs].all(1)]
    a, b, c = p[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    sign = np.sign(np.median(normal[np.isin(tri, seam).any(1), 2]))
    tri = tri[sign * normal[:, 2] > 0.45 * np.linalg.norm(normal, axis=1)]

    def area(t):
        a, b, c = t.transpose(1, 0, 2)
        return np.cross(b - a, c - a)[:, 2]

    rest = area(p[tri])
    if np.any(rest * rest[0] <= 0):
        raise ValueError("Folded frontal lip chart in neutral")
    q = p + d
    floor = 0.25
    for _ in range(16):
        t = q[tri]
        slack = area(t) / rest
        if slack.min() >= floor - 1e-4:
            return float(slack.min())
        bad = slack < floor
        v = np.roll(t[bad, :, :2], -1, axis=1) - np.roll(t[bad, :, :2], 1, axis=1)
        local = v[:, :, ::-1] * [1, -1] / rest[bad, None, None]
        J = np.zeros((len(q), 2, len(local)))
        J[tri[bad], :, np.arange(len(local))[:, None]] = local
        B = J[free]
        # Minimum elastic work for the active contacts. Re-linearise
        # after each step because the signed areas are bilinear.
        Y = lu.solve(B.reshape(len(free), -1)).reshape(B.shape)
        W = np.einsum("ija,ijb->ab", B, Y)
        if np.any(np.diag(W) <= 0):
            raise ValueError("No free tissue at compressed mouth corner")
        L = np.linalg.cholesky(W + np.diag(np.diag(W) * 1e-9))
        mult = nnls(L.T, np.linalg.solve(L, floor - slack[bad]))[0]
        step = Y @ mult
        d[free, :2] += step
        q[free, :2] += step
    raise ValueError("Cannot open lip chart without folding")


def commissures(points, seam, tissue):
    """Bending along the two bands and across each common insertion.

    In the local sagittal plane a common tangent transmits bending.
    Integrate the change in slope over the adjacent half lengths. The
    stiffness of a strip scales as the cube of its effective thickness.
    No extra connection is made across the open part of the mouth.
    """
    from scipy.sparse import coo_matrix

    columns = []
    weights = []
    x = points[seam, 0]
    corners = (x.argmin(), x.argmax())
    for i in range(len(seam)):
        ids = seam[(i + np.arange(-1, 2)) % len(seam)]
        a, b = np.diff(points[ids, 1])
        if a * b <= 0:
            # The band turns in height too. No well-defined sagittal
            # derivative here; the 3-D membrane still carries tension.
            continue
        dt = tissue.thickness[ids[1]]
        scale = np.sqrt(2 * tissue.gap / abs(a + b) * (dt / tissue.gap) ** 3)
        if i not in corners:
            # Away from the common insertion use the angle of the band
            # itself. Project the slope change on its local normal. This
            # keeps a nearly level lifted lip free to turn in depth.
            d1, d2 = np.diff(points[ids, 2])
            scale *= abs(a * b) / (np.hypot(a, d1) * np.hypot(b, d2))
        columns.extend(ids)
        weights.extend(scale * np.array([1 / a, -1 / a - 1 / b, 1 / b]))
    count = len(columns) // 3
    return coo_matrix(
        (weights, (np.repeat(np.arange(count), 3), columns)), shape=(count, len(points))
    ).tocsr()


def sleeve_turns(points, faces, seam, tissue):
    """Carry meridional tension through each lip onto its adjacent skin.

    At an extremum of the cut the two lip neighbours are on the same
    side in Y. The continuation is the skin over the maxilla or mental
    pad, never the opposite band. Integrate over a pad thickness, so
    tessellation at the crown of an arch is not the material scale.
    """
    from scipy.sparse import csr_matrix

    arc = points[seam]
    x = (arc[:, 0].min() + arc[:, 0].max()) / 2
    rows = []

    def section(y):
        # Barycentric trace of the mid-sagittal skin in the open chart.
        t = points[faces, :2] - [x, y]
        use = (t.min(1) <= 0).all(1) & (t.max(1) >= 0).all(1)
        tri = faces[use]
        a, b, c = t[use].transpose(1, 0, 2)

        def det(a, b):
            return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

        bc = np.c_[det(b, c), det(c, a), det(a, b)]
        ok = np.abs(bc.sum(1)) > 1.0e-10
        bc = bc[ok] / bc[ok].sum(1)[:, None]
        tri = tri[ok]
        inside = (bc >= -1.0e-8).all(1)
        if not inside.any():
            raise ValueError("No sagittal skin adjacent to lip")
        j = np.argmax(np.where(inside, (bc * points[tri, 2]).sum(1), -np.inf))
        return tri[j], bc[j]

    # Only a midline extremum with two branches of the SAME lip
    # supports this stencil. A horizontal slice can instead meet the
    # opposite lip (or the cheek corners). Neither is its continuation.
    left, right = sorted((arc[:, 0].argmin(), arc[:, 0].argmax()))
    branch = (np.arange(len(seam)) >= left) & (np.arange(len(seam)) < right)
    for sign, center in ((-1, arc[:, 1].argmin()), (1, arc[:, 1].argmax())):
        if center in (left, right):
            continue
        i = seam[center]
        pad = tissue.thickness[i]
        # Section through two branches of the band attached to the pad.
        span = min(pad, np.ptp(arc[:, 1]) / 2)
        y = arc[center, 1] - sign * span
        h = arc[:, 1] - y
        cuts = np.where((h >= 0) != (np.roll(h, -1) >= 0))[0]
        cuts = cuts[branch[cuts] == branch[center]]
        if len(cuts) != 2:
            continue
        support, weight = section(arc[center, 1] + sign * span)
        for j in cuts:
            k = (j + 1) % len(seam)
            t = h[j] / (h[j] - h[k])
            cols = np.r_[support, i, seam[j], seam[k]]
            # Half the strip on each side. Linearized rotation of the
            # tangent integrated along a strip of width one pad.
            coeff = np.r_[weight, -2.0, 1.0 - t, t] / span
            scale = np.sqrt(pad / (2 * span) * (pad / tissue.gap) ** 3)
            rows.append(
                csr_matrix(
                    (coeff * scale, (np.zeros(len(cols), int), cols)),
                    shape=(1, len(points)),
                )
            )
    return vstack(rows) if rows else csr_matrix((0, len(points)))


def bending_reference(reference, current, rest, q, load, seam):
    """Advect the lip pad, allow the skin to slide over its malar support.

    A curvature jump measured on a closed lip is a material condition
    near the midline. It is not a permanent crease on the outer cheek.
    At the sides, evaluate the person's transverse support in the new
    footprint. Affine offsets and slopes drop out of the bending energy.
    """
    natural = reference @ load.natural
    if load.chart is None:
        return natural
    g = load.tissue
    mx = np.mean([row["origin"][0] for row in g.routes])
    x = rest[:, 0] - mx
    end = seam[[x[seam].argmin(), x[seam].argmax()]]
    # Transverse stretch within one row retains its material support.
    # Moving to a different height recruits the next cheek section.
    travel = abs(q[end, 1] - rest[end, 1])
    slip = smooth(0.0, g.thickness, np.where(x < 0, *travel))
    lateral = smooth(0.0, g.radius, abs(x))
    mental = g.regions[:, 2]
    fraction = slip * lateral * (1.0 - mental)
    weights = abs(reference)
    mix = (weights @ fraction) / np.asarray(weights.sum(1)).ravel()
    projected = q[:, 0] - mx
    support = -np.where(projected < 0, *load.chart) * projected**2
    return (1 - mix) * natural + mix * (current @ support)


def bend(skin, q, width, seam, *, load):
    """Minimum bending over a moving graph with distributed depth springs.

    Average both choices of diagonal. H measures jumps in slope in the
    *posed* XY coordinates, including triangles adjacent to the aperture.
    The cut stays open. Do not create triangles between the lips.
    """
    faces = dual_faces(skin)
    f = faces.reshape(-1, 3)
    rest = skin.p
    a, b, c = rest[f].transpose(1, 0, 2)
    base = np.cross(b - a, c - a)
    a, b, c = q[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    side = np.sign(np.median(base[np.isin(f, seam).any(1), 2]))
    # Stop at the turnover to the underside of the jaw / side of the
    # skull. Near a free lip the provisional Z slope isn't a boundary.
    ok = (side * n[:, 2] > 1e-7) & (
        side * base[:, 2] > 0.25 * np.linalg.norm(base, axis=1)
    )
    # A steep provisional depth gradient below the moving lip is
    # part of the solve. Only the rest chart and signed XY orientation
    # determine its domain, so no ring of skin gets pinned mid-pose.
    width[f[~ok]] = 0
    free = np.flatnonzero(width > 0.12)
    if not len(free):
        return
    # Restrict both stencils to the free patch and one adjacent ring.
    mats = []
    source = load.natural
    jumps = []
    for tris, valid in zip(faces, ok.reshape(faces.shape[:2]), strict=True):
        tris = tris[valid]
        near = np.unique(tris[np.isin(tris, free).any(1)])
        selected = tris[np.isin(tris, near).any(1)]
        mats.append(flexure(q[:, :2], selected))
        if source is not None:
            operator, _ = flexure(rest[:, :2], selected)
            jumps.append(bending_reference(operator, mats[-1][0], rest, q, load, seam))
    rows = [h for h, _ in mats]
    if load.envelope is not None:
        # Both lips insert into the same commissures. The intervening
        # space carries no elastic load from one lip to the other.
        rows.append(commissures(q, seam, load.tissue))
        if source is not None:
            rows.append(sleeve_turns(q, faces[0], seam, load.tissue))
    H = vstack(rows, format="csr")
    if source is not None:
        load.natural = np.concatenate(
            jumps + [np.zeros(H.shape[0] - sum(len(j) for j in jumps))]
        )
    mass = sum(m for _, m in mats)
    equilibrium(load, free, faces, H, mass, width, rest, q)


def cheek_arcs(rest, ends, mx, radius, surface):
    """Local lateral support shared by the traction and depth calculations."""
    x = rest[ends, 0] - mx
    reach = x + np.sign(x) * radius
    depth = surface.hit(mx + reach, rest[ends, 1])
    k = (rest[ends, 2] - depth) / (reach**2 - x**2)
    if not np.all(np.isfinite(k)) or np.any(k <= 0) or x.prod() >= 0:
        raise ValueError("No receding cheek surface beyond both mouth corners")
    return k


def wrap_bands(skin, seam, edge, arcs, mx, radius, surface, k=None):
    """Fit a transverse cheek curvature independently beyond each corner."""
    upper, lower = arcs
    rest = skin.p[seam]
    ends = upper[[0, -1]]
    if k is None:
        k = cheek_arcs(rest, ends, mx, radius, surface)
    from .jaw_acting import maxillary_arc

    maxillary_arc(rest, edge, upper, mx, k)
    # The lower band spans the moving mental pad and those same corners.
    j = np.argmin(abs(rest[lower, 0] - mx))
    for strand in (lower[j::-1], lower[j:]):
        line = edge[strand]
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
        edge[strand, 2] = np.interp(u, [0, u[-1]], line[[0, -1], 2])
    return k


def upper_pose(skin, key, profile, seam, radius, gap, tissue, report):
    """Support the lifted cheek even when speech suppresses the lower face."""
    mx, my, mz = profile["marks"]["mouth"]
    p = skin.p
    sx, sy, sz = p.T
    lateral = abs(sx - mx)
    rims = [v for v in loops(skin.f) if np.mean(p[v, 1]) < my - radius]
    if len(rims) != 2:
        raise ValueError("Expected two eye openings above the mouth")
    ids = np.concatenate(rims)
    line = cKDTree(p[ids]).query(p, k=1)[0]
    y = np.mean(sy[ids])
    h = np.max(sy[ids])
    outside, temple = lateral[ids].min(), lateral[ids].max()
    band = smooth(0, outside, lateral) * smooth(
        temple + radius, temple - radius, lateral
    )
    band *= (
        smooth(mz - 6 * radius, mz - 3 * radius, sz)
        * smooth(y, h, sy)
        * smooth(gap, 3 * gap, line)
    )
    band *= smooth(my + 2 * radius, my, sy)
    w = mix(profile, {key: 1}, {}, [0, 0], 0)
    w.pop(key)
    q = displaced(skin, w)[0]
    name = key + "Upper"
    if name in skin.morph and profile["expressions"][key].get("Blink") == 1:
        # The lid still wraps the globe. Only the cheek below that contact
        # has a material-depth spring instead of inherited orbital motion.
        active = band * smooth(my - 0.5 * radius, my - 1.5 * radius, sy)
        active[seam] = 0
        before = q[:, 2].copy()
        q[:, 2] += active * (sz - q[:, 2])
        # This is also the independent closed expression needed for
        # speech, not a correction to an already baked mouth pose.
        load = Load(tissue, sz - tissue.thickness, report.setdefault("lid", {}))
        bend(skin, q, 0.65 * radius * active, seam, load=load)
        skin.morph[name][:, 2] += q[:, 2] - before
    return band, q


def posed_support(
    skin, key, profile, seam, edge, arcs, tissue, d, jaw, cheeks, teeth, report
):
    """Resolve the moving skin and its flesh, then commit a single target."""
    radius, gap = tissue.radius, tissue.gap
    mx, my, mz = profile["marks"]["mouth"]
    sx, sy, sz = skin.p.T
    reach = 0.65 * radius * min(1.0, np.ptp(edge[:, 1]) / (2 * radius))
    mobile = (
        tissue.mobility
        * smooth(my + 2.55 * radius, my + 0.85 * radius, sy)
        * smooth(4.8 * radius, 1.72 * radius, abs(sx - mx))
        * smooth(mz - 4.6 * radius, mz - 2.5 * radius, sz)
    )
    # Sliding contact with the jaw. The inferior lip is mobile even
    # where the chin attachment has already taken the full mandibular turn.
    lower = np.maximum(tissue.support, tissue.regions[:, 1])
    backing = sz - tissue.thickness + lower * jaw[:, 1]

    def enamel(points):
        from dataclasses import replace

        f = teeth.f[np.all(teeth.f >= len(teeth.p) // 2, axis=1)]
        moving = replace(teeth, f=f, p=teeth.p + teeth.morph[key])
        return Surface([moving]).hit(points[:, 0], points[:, 1])

    natural = sz if "oralAnatomy" in profile else None
    if cheeks is None:
        width = reach * mobile * smooth(my - 1.85 * radius, my - 0.68 * radius, sy)
        # Vowel controls include the lip roll as an articulation input.
        width[seam] = 0
        q = skin.p + d
        bend(
            skin,
            q,
            width,
            seam,
            load=Load(tissue, backing, report, enamel=enamel(q), natural=natural),
        )
        return q - skin.p, dict(layer=report)
    nose = np.asarray(profile["marks"]["nose"])
    k, band, base = cheeks[:3]
    if natural is not None:
        bevel = cheeks[3]
    x = sx - mx
    q = base + d
    nasal = np.linalg.norm(skin.p[:, :2] - nose[:2], axis=1) / radius
    zone = np.maximum(
        mobile * smooth(0.58, 1.36, nasal),
        band * smooth(my - 3 * radius, my - radius, sy),
    )
    eye = max(abs(profile["marks"][label][0] - mx) for label in ("pupilR", "pupilL"))
    zone *= np.sqrt(smooth(eye + 2.5 * radius, 2 * radius, abs(x)))
    width = reach * zone
    up, low = arcs
    anatomy = "oralAnatomy" in profile
    if anatomy:
        # One elastic strip. Cheek support and crown pressure supply the
        # boundary conditions instead of independent stiff centre pins.
        width[seam] = gap / tissue.material.arch**0.25
    else:
        width[seam] = gap
        width[seam[np.r_[up, low[abs(edge[low, 0] - mx) < gap]]]] = (
            gap * 0.25 / tissue.material.arch**0.25
        )
        width[seam[up[[0, -1]]]] = gap / 2
    spread = max(1.0, np.ptp(edge[:, 0]) / (2 * radius))
    strips = seam if anatomy else seam[up]
    stops = (strips, sz[strips] - gap * (1 - 1 / np.sqrt(spread)))
    load = Load(tissue, backing, report, stops, enamel(q), natural)
    if anatomy:
        from .dentition import bite_levels

        y, z = bite_levels(teeth)
        load.chart = k
        load.crown = (y, z + bevel, seam[up])
    bend(skin, q, width, seam, load=load)
    return q - base, dict(layer=report, cheekChart="frontal", cheekCurvature=k.tolist())
