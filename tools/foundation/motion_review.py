"""Review actual articulated surfaces. All distances are in head coordinates."""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from core.expressions import mix
from core.face.ocular import displaced
from core.face.silhouette import Surface
from core.face.skindisk import loops


def lip_loop(mesh):
    return max(loops(mesh.f), key=lambda i: mesh.p[i, 2].mean())


def bridge(a, i, b, j):
    """Match by rest and separation. A closed mouth alone is ambiguous."""

    def signature(m, ids):
        return np.column_stack(
            [m.p[ids], *[m.morph[k][ids] for k in ("happy", "laugh")]]
        )

    _, idx = cKDTree(signature(a, i)).query(signature(b, j))

    def error(p, q):
        return float(np.linalg.norm(p[i[idx]] - q[j], axis=1).max())

    d = {"rest": error(a.p, b.p)}
    for k in sorted(set(a.morph) | set(b.morph)):
        d[k] = error(a.p + a.morph.get(k, 0), b.p + b.morph.get(k, 0))
    # A large mismatch can itself spoil the matching. Do not report a
    # spurious zero by reusing the same vertex at two different stations.
    ok = len(i) == len(j) == len(np.unique(idx))
    return dict(
        bijective=ok, maximum=max(d.values()), worst=max(d, key=d.get), states=d
    )


def turnback(skin, edge, radius, center):
    """Depth of an extra silhouette valley outside the aperture.

    Sweep the viewing direction. In a single convex turn the projected
    support may rise and fall but cannot fall and then rise again.
    """
    surface = Surface([skin])
    angles = np.deg2rad(np.arange(26, 66, 2))[:, None, None]
    y = center[1] + radius * np.linspace(-1.18, 0.72, 27)[:, None]
    peak = 0.0
    worst = None
    for sign in [-1, 1]:
        start = max((edge[:, 0] - center[0]) * sign) + radius * 0.14
        if start >= 4.3 * radius:
            raise ValueError("Unregistered lateral cheek section")
        x = np.linspace(start, 4.3 * radius, 53)[None, :]
        depth = surface.hit(center[0] + sign * x, y)
        line = x * np.cos(angles) + depth * np.sin(angles)
        # A missing ray ends the continuous cheek strip.
        line = np.where(
            np.logical_and.accumulate(np.isfinite(line), axis=-1), line, -np.inf
        )
        left = np.maximum.accumulate(line, axis=-1)
        right = np.maximum.accumulate(line[:, :, ::-1], axis=-1)[:, :, ::-1]
        valid = np.isfinite(line)
        dips = np.subtract(
            np.minimum(left, right), line, out=np.zeros_like(line), where=valid
        )
        a, b, c = np.unravel_index(dips.argmax(), dips.shape)
        if dips[a, b, c] > peak:
            peak = float(dips[a, b, c])
            worst = dict(
                x=float(center[0] + sign * x[0, c]),
                y=float(y[b, 0]),
                yaw=-sign * (26 + 2 * int(a)),
            )
    return dict(depth=peak, location=worst)


def interior(parts, profile):
    from core.face.contact import crossings
    from core.face.corners import animation
    from core.face.topology import ratio

    rows = {}
    # Contact is the rendering wall of the mouth. Intersections with
    # internal parts are tracked separately from breaches of outer skin.
    for k in ("Contact", "Tongue", "Teeth"):
        m = parts[k]
        if m.quads is None:
            raise ValueError("Missing oral quad connectivity in " + k)
        stats = animation(
            m, m.quads, ["", *profile["jaw"]["turns"]], profile.get("parents", {})
        )
        stats["maxAspect"] = float(
            max(ratio(m.p + v, m.f).max() for v in (0, *m.morph.values()))
        )
        rows[k] = stats
    contact = {}
    for key in ("rest", "happy", "laugh", "aa", "ou"):
        w = mix(
            profile,
            {key: 1} if key not in profile["speech"] else {},
            {key: 1} if key in profile["speech"] else {},
            [0, 0],
            0,
        )
        q, j = displaced(parts["Contact"], w)
        contact[key] = {}
        for k in ("Teeth", "Tongue"):
            p, f = displaced(parts[k], w)
            (a, _), (b, _) = crossings(p, f, q, j)
            contact[key][k] = len(a) + len(b)
    return rows, contact


def lip_arcs(skin, seam):
    # Label material with one open pose. The top and bottom of a projected
    # silhouette are generally NOT the same material across expressions.
    rest = skin.p[seam]
    a, b = sorted((rest[:, 0].argmin(), rest[:, 0].argmax()))
    arcs = [seam[a : b + 1], np.r_[seam[b:], seam[: a + 1]]]
    open_face = skin.p + skin.morph["laugh"]
    return sorted(arcs, key=lambda ids: open_face[ids, 1].mean())


def profile_witness(skin, posed, y):
    """Pull the foremost intersection back along the same material edge."""
    i = skin.f.ravel()
    j = np.roll(skin.f, -1, axis=1).ravel()
    a, b = posed[i, 1], posed[j, 1]
    cut = (np.minimum(a, b) <= y) & (np.maximum(a, b) > y)
    if not np.any(cut):
        raise ValueError("Missing profile at review height")
    i, j = i[cut], j[cut]
    u = (y - a[cut]) / (b[cut] - a[cut])
    z = posed[i, 2] * (1 - u) + posed[j, 2] * u
    k = np.argmax(z)
    edge = [int(i[k]), int(j[k])]
    weights = np.array([1 - u[k], u[k]])
    start, end = weights @ skin.p[edge], weights @ posed[edge]
    return dict(
        edge=edge,
        fraction=float(u[k]),
        rest=start.tolist(),
        posed=end.tolist(),
        travel=(end - start).tolist(),
    )


def rigid_motion(rest, moved, point):
    # Estimate directly from the delivered dentition, independently of
    # the hinge parameters used by the authoring code.
    a, b = rest.mean(0), moved.mean(0)
    u, _, v = np.linalg.svd((rest - a).T @ (moved - b))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return (point - a) @ rotation + b - point


def band_motion(rest, moved, ids, mx):
    i = ids[np.argmin(abs(rest[ids, 0] - mx))]

    def lengths(points):
        return np.linalg.norm(np.diff(points[ids], axis=0), axis=1)

    a, b = lengths(rest), lengths(moved)
    return dict(
        center=(moved[i] - rest[i]).tolist(),
        lengthRatio=float(b.sum() / a.sum()),
        localRange=[float((b / a).min()), float((b / a).max())],
        maxForward=float(np.max(moved[ids, 2] - rest[ids, 2])),
    )


def skin_patch(rest, moved, triangles):
    def normal(p):
        a, b, c = p[triangles].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    n, q = normal(rest), normal(moved)
    a, b = (np.linalg.norm(x, axis=1) for x in (n, q))
    if min(a.min(), b.min()) <= 0:
        raise ValueError("Degenerate perioral patch")
    dots = np.sum(n * q, axis=1) / (a * b)
    return dict(
        areaRange=[float((b / a).min()), float((b / a).max())],
        minNormalCos=float(dots.min()),
        worstNormalAt=rest[triangles[dots.argmin()]].mean(0).tolist(),
    )


def cheek_stations(span, radius):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive lip radius")
    return np.arange(max(72, int(np.ceil(16 * (span / radius + 0.55)))) + 1) / 16


def facial_sections(skin, p, seam, profile, radius):
    """Where does the far lip land, and what happens to the skin beside it?

    Compare the *same heights and lateral positions* on neutral and on the
    posed skin. A retreat of the same material cannot answer this question.
    Coordinates are in the head frame. Positive depth points anteriorly.
    """
    from core.face.silhouette import sections

    marks = profile["marks"]
    mx, my, mz = marks["mouth"]
    posed = replace(skin, p=p)
    cut = p[seam]
    far = []
    for yaw in (-45, 45):
        angle = np.deg2rad(yaw)
        axis = np.array([-np.sign(yaw) * np.cos(angle), 0, abs(np.sin(angle))])
        lip = cut[np.argmax(cut @ axis)]
        ring = next(sections(posed, np.array([lip[1]])))
        point = ring[np.argmax(ring @ axis)]
        far.append(
            dict(
                yaw=yaw,
                margin=float((point - lip) @ axis),
                lip=lip.tolist(),
                cheek=point.tolist(),
            )
        )
    # Upper cheek, corner neighbourhood and lower cheek. Never extend a
    # depth ray across an opening, the back of the head, or a missing hit.
    start = (marks["nose"][1] + max(marks[a][1] for a in ("pupilL", "pupilR"))) / 2
    top = np.linspace(start, marks["nose"][1], 5)
    rows = my + radius * np.linspace(-0.65, 1.3, 13)
    y = np.r_[top, rows]
    # Small mouths can put both pupils outside the original 4.5-radius
    # window. Extend its domain at the same spacing (16 samples/radius).
    span = max(abs(marks[k][0] - mx) for k in ("pupilL", "pupilR"))
    scales = cheek_stations(span, radius)
    x = mx + np.array([-1, 1])[:, None, None] * radius * scales
    a, b = [Surface([obj]).hit(x, y[None, :, None]) for obj in (skin, posed)]
    valid = (
        np.isfinite(a) & np.isfinite(b) & (a > mz - 5 * radius) & (b > mz - 5 * radius)
    )
    for line in (skin.p[seam], cut):
        # Suppress even tiny back-facing hits at the aperture. The two
        # sides are independent for an asymmetric mouth.
        other = np.roll(line, -1, axis=0)
        for j, h in enumerate(y):
            cross = (line[:, 1] > h) != (other[:, 1] > h)
            if np.any(cross):
                origin = line[cross]
                slope = other[cross] - origin
                hit = origin[:, 0] + (h - origin[:, 1]) * slope[:, 0] / slope[:, 1]
                valid[:, j, :] &= (x[:, 0, :] < hit.min()) | (x[:, 0, :] > hit.max())
    regions = []
    for side, sign in enumerate((-1, 1)):
        dx = scales * radius
        pupil = max(
            (marks["pupilL"], marks["pupilR"]), key=lambda m: sign * (m[0] - mx)
        )
        lid = abs(pupil[0] - mx)
        upper = valid[side, : len(top)] & (abs(dx - lid) < 0.55 * radius)
        if not np.any(upper):
            raise ValueError("No skin visible below the eye")
        change = b[side] - a[side]
        # Compare adjacent strips one neutral half-width apart, starting
        # just outside the actual aperture of each cross section.
        spans = []
        for j in range(len(top), len(y)):
            good = valid[side, j]
            inside = np.flatnonzero(good & (dx >= 0.5 * radius))
            if not len(inside):
                continue
            i = inside[0] + 2
            k = i + 16
            if k >= len(dx) or not good[i - 2 : k + 1].all():
                continue
            spans.append(
                [
                    float(y[j]),
                    float(x[side, 0, i]),
                    float(x[side, 0, k]),
                    float(change[j, i]),
                    float(change[j, k]),
                    float(change[j, i] - change[j, k]),
                ]
            )
        if not spans:
            raise ValueError("No continuous skin from lip to cheek")
        # Peak turn between two adjacent chords. A strip may be locally
        # convex but still turn abruptly next to a stretched opening.
        stride = 6
        block = b[side, len(top) :]
        phi = np.arctan2(block[:, stride:] - block[:, :-stride], radius * stride / 16)
        bends = np.abs(np.rad2deg(phi[:, stride:] - phi[:, :-stride]))
        usable = np.lib.stride_tricks.sliding_window_view(
            valid[side, len(top) :], 2 * stride + 1, axis=1
        ).all(-1)
        usable &= scales[None, stride:-stride] < 3.25
        if not np.any(usable):
            raise ValueError("No connected strip to measure cheek turning")
        jj, ii = np.unravel_index(np.argmax(np.where(usable, bends, -1)), bends.shape)
        corners = np.asarray(spans)
        target = cut[np.argmax(sign * (cut[:, 0] - mx)), 1]
        order = np.argsort(abs(corners[:, 0] - target))
        regions.append(
            dict(
                sign=sign,
                peakTurn=float(bends[jj, ii]),
                peakAt=[float(x[side, 0, ii + stride]), float(rows[jj])],
                cornerBand=float(np.median(corners[order[:3], 3])),
                underEye=float(np.median(change[: len(top)][upper])),
                innerMinusOuter=float(np.median(np.asarray(spans)[:, -1])),
                samples=spans,
            )
        )
    return dict(farLip=far, sides=regions)


def check_smile(rest, current):
    """Request a closer look when a sharper cheek coincides with less room.

    Turning, projection and expression are independent evidence, not terms
    of the generator. Only compare the same side of the same actor.
    """
    for before, after in zip(rest["sides"], current["sides"], strict=True):
        sign = after["sign"]

        def room(d, sign=sign):
            return next(v["margin"] for v in d["farLip"] if v["yaw"] * sign < 0)

        if (
            room(current) < room(rest)
            and after["peakTurn"] > before["peakTurn"]
            and (after["cornerBand"] > 0 or after["underEye"] < 0)
        ):
            return True
    return False


def profile_turns(skin, center, radius):
    """Observe the outer envelope, including a change of active edge.

    Scan all heights, not just rows aligned to the closed mouth. Retain
    both signs and several chord lengths so a narrow step cannot be
    averaged away by the opposite turn across the open mouth.
    """
    from .dentition import section_front

    y = center[1] + radius * np.arange(-80, 128) / 80
    z = section_front(skin, y)
    rows = []
    for stride in (4, 8, 16):
        angle = np.rad2deg(
            np.arctan2(z[stride:] - z[:-stride], y[stride:] - y[:-stride])
        )
        diff = angle[stride:] - angle[:-stride]
        row = {"spanOverRadius": stride / 80}
        for name, i in (
            ("decreasing", np.argmin(diff)),
            ("increasing", np.argmax(diff)),
        ):
            row[name] = dict(degrees=float(diff[i]), atY=float(y[i + stride]))
        rows.append(row)
    return rows


def sample_strips(origins, directions, radius, surface):
    """Follow each strip away from its own rim. Never span the open space."""
    d = np.arange(81) * radius / 80
    xy = origins[:, None, :2] + directions[:, None] * d[None, :, None]
    z = np.empty(xy.shape[:2])
    z[:, 0] = origins[:, 2]
    z[:, 1:] = surface.hit(*xy[:, 1:].transpose(2, 0, 1))
    if not np.isfinite(z).all():
        raise ValueError("Missing tissue next to the aperture")
    return np.dstack([xy, z])


def strip_turns(origins, directions, labels, radius, surface):
    points = sample_strips(origins, directions, radius, surface)
    z = points[:, :, 2]
    rows = []
    for stride in (4, 8, 16):
        tangent = np.rad2deg(
            np.arctan2(z[:, stride:] - z[:, :-stride], stride * radius / 80)
        )
        turn = tangent[:, stride:] - tangent[:, :-stride]
        row = dict(spanOverRadius=stride / 80)
        for polarity, j in (
            ("increasing", np.argmax(turn)),
            ("decreasing", np.argmin(turn)),
        ):
            line, i = np.unravel_index(j, turn.shape)
            k = i + stride
            row[polarity] = dict(
                degrees=float(turn[line, i]),
                strip=labels[line],
                at=points[line, k].tolist(),
            )
        rows.append(row)
    return rows


def tissue_turns(skin, arcs, radius):
    """Above the upper lip, below the lower lip and lateral to each corner."""
    origins, directions, labels = [], [], []
    for arc, name, sign in zip(arcs, ("upper", "lower"), (-1, 1), strict=True):
        points = skin.p[arc]
        if points[0, 0] > points[-1, 0]:
            points = points[::-1]
        if not np.all(np.diff(points[:, 0]) > 0):
            raise ValueError("Cannot trace overlapping lip boundary")
        for fraction in np.arange(1, 8) / 8:
            x = points[0, 0] + fraction * np.ptp(points[:, 0])
            origins.append([x, *(np.interp(x, points[:, 0], a) for a in points.T[1:])])
            directions.append([0, sign])
            labels.append(name)
        if sign < 0:
            origins.extend(points[[0, -1]])
            directions.extend([[-1, 0], [1, 0]])
            labels.extend(["cheek-X", "cheek+X"])
    return strip_turns(
        np.array(origins), np.array(directions), labels, radius, Surface([skin])
    )


def peak_turns(rows):
    return [
        max(abs(t[k]["degrees"]) for k in ("increasing", "decreasing")) for t in rows
    ]


def open_to_corners(front):
    """Each interior knot needs positive projected clearance on an open smile."""
    return (
        front["peakHeight"] > 0
        and front["interiorMinHeight"] > 1e-6 * front["cornerWidth"]
    )


def frontal_aperture(upper, lower):
    """Measure the opening along shared image columns, independent of lip sampling.

    With piecewise linear boundaries the union of their x knots gives the
    exact integral and the intersections at any fraction of peak height.
    The width between mouth corners includes the sealed part of the cut.
    """

    def ordered(p):
        p = np.asarray(p)
        if p[0, 0] > p[-1, 0]:
            p = p[::-1]
        if np.any(np.diff(p[:, 0]) <= 0):
            raise ValueError("Overlapping frontal lip boundary")
        return p.T

    top = ordered(upper)
    bottom = ordered(lower)
    ux, uy = top[:2]
    lx, ly = bottom[:2]
    x = np.union1d(ux, lx)
    span = x[-1] - x[0]
    gap = np.interp(x, lx, ly) - np.interp(x, ux, uy)
    # Distinguish actual coincident edges from a narrow but open gap.
    # The tolerance only covers the precision of the exported coordinates.
    distance = abs(gap)
    if len(top) == len(bottom) == 3:
        distance = np.hypot(gap, np.interp(x, lx, bottom[2]) - np.interp(x, ux, top[2]))
    free = np.flatnonzero(distance > 1.0e-6 * span)
    widths = None
    if len(free):
        a, b = free[[0, -1]]
        widths = [
            float(x[max(0, a - 1)] - x[0]),
            float(x[-1] - x[min(b + 1, len(x) - 1)]),
        ]
    peak = float(max(gap.max(), 0))
    row = dict(
        cornerWidth=float(span),
        contactWidths=widths,
        interiorMinHeight=float(gap[1:-1].min()) if len(x) > 2 else 0.0,
        peakHeight=peak,
        minHeight=float(gap.min()),
        areaFraction=0.0,
        quarterSpan=0.0,
        quarterLimits=[0.0, 0.0],
    )
    if peak <= 1.0e-6 * span:
        return row
    h = gap / peak
    u = (x - x[0]) / span - 0.5
    row["areaFraction"] = float(np.sum(np.diff(u) * (h[1:] + h[:-1]) / 2))
    high = h > 0.25
    j = np.flatnonzero(high[1:] != high[:-1])
    cuts = u[j] + (0.25 - h[j]) * np.diff(u)[j] / np.diff(h)[j]
    if len(cuts) != 2:
        raise ValueError("Expected a single opening at quarter height")
    row["quarterSpan"] = float(cuts[1] - cuts[0])
    row["quarterLimits"] = cuts.tolist()
    return row


def central_slit(final, samples):
    """Review convention for open smiles, independent of solver controls.

    Once a quarter of the final height is visible, each side should
    contribute at least half its own terminal span. Also check the integral
    so a pair of long, nearly touching tails cannot masquerade as width.
    """
    for sample in samples:
        front = sample["frontal"]
        if front["peakHeight"] < 0.25 * final["peakHeight"]:
            continue
        a, b = front["quarterLimits"]
        left, right = final["quarterLimits"]
        if (
            a > left / 2
            or b < right / 2
            or front["areaFraction"] < final["areaFraction"] / 2
        ):
            return sample["strength"]
    return None


def sample_opening(skin, profile, key, center, radius, arcs):
    """Inspect the delivered slider poses and the knots of archived clips."""
    from core.face.corners import cosine
    from core.face.topology import corner_indices

    from .smile_path import intervals, sample_path

    top, bottom = arcs
    if top[0] != bottom[0]:
        bottom = bottom[::-1]
    cells = corner_indices(skin.quads)
    out = []
    # Include every integer stop of the viewer, plus the comparison
    # frames and the interpolation intervals of archived clips.
    for amount in sorted(
        set(intervals(profile.get("lipPaths", {}).get(key, {}), subdivisions=16))
        | set(np.linspace(0, 1, 33)[1:-1].tolist())
        | {k / 100 for k in range(1, 100)}
    ):
        weights = mix(profile, {key: amount}, {}, [0, 0], 0)
        # Some original reference runtimes predate path channels.
        sample_path(profile, weights)
        p = displaced(skin, weights)[0]
        posed = replace(skin, p=p)
        turns = profile_turns(posed, center, radius)
        opening = (p[bottom, 1] - p[top, 1]) / radius
        out.append(
            dict(
                strength=amount,
                frontal=frontal_aperture(p[top], p[bottom]),
                gapOverRadius=float(opening.max()),
                minGapOverRadius=float(opening.min()),
                activeStations=int((opening > 1.0e-5).sum()),
                folds=int((cosine(p[cells]).min(1) <= 0).sum()),
                turns=peak_turns(turns),
                tissueTurns=peak_turns(tissue_turns(posed, arcs, radius)),
            )
        )
    return out


def profile_change(before, after):
    """Keep each chord length separate. A gain cannot cancel another loss."""
    rows = []
    for a, b in zip(before, after, strict=True):
        if a["spanOverRadius"] != b["spanOverRadius"]:
            raise ValueError("Mismatched sagittal profile scales")

        def peak(row):
            return max(
                (row[k] for k in ("decreasing", "increasing")),
                key=lambda p: abs(p["degrees"]),
            )

        old, new = peak(a), peak(b)
        # Compare only to the precision printed in the review. The two
        # maxima can originate at different heights and on different lips.
        rows.append(
            dict(
                spanOverRadius=a["spanOverRadius"],
                before=old,
                after=new,
                sharper=round(abs(new["degrees"]), 1) > round(abs(old["degrees"]), 1),
            )
        )
    return rows


def perioral_region(p, center, r):
    x, y, z = (p - center).T
    return (abs(x) < 2.6 * r) & (abs(y) < 1.34 * r) & (z > -2.7 * r)


def trace_opening(skin, profile, key, seam, region, mm):
    """Follow the neutral tissue, separate from the projected silhouette."""
    speech = key in profile["speech"]
    weights = mix(
        profile, {} if speech else {key: 1}, {key: 1} if speech else {}, [0, 0], 0
    )
    delta = (displaced(skin, weights)[0] - skin.p) * mm
    i = int(np.argmax(np.where(region, delta[:, 2], -np.inf)))
    return dict(
        material=i,
        position=skin.p[i].tolist(),
        movementMm=delta[i].tolist(),
        rimMaxMm=float(delta[seam, 2].max()),
        peakMm=float(delta[i, 2]),
    ), delta


def compare_opening(previous, skin, rig, states):
    """Independent of any reports made with an earlier renderer or metric."""
    from tools.foundation.face_checks import decode

    old, prior = decode(previous)
    ref = old["Skin"]
    center = np.asarray(rig["marks"]["mouth"])
    if (
        not np.array_equal(ref.p, skin.p)
        or not np.array_equal(ref.f, skin.f)
        or not np.allclose(center, prior["marks"]["mouth"])
    ):
        return dict(
            comparable=False,
            review=[],
            reason="Different neutral face, topology or mouth frame",
        )
    radius = np.ptp(skin.p[lip_loop(skin), 0]) / 2
    flags = []
    changes = {}
    strips = {}
    guides = {}
    for key in ("happy", "laugh"):
        w = mix(prior, {key: 1}, {}, [0, 0], 0)
        posed = replace(ref, p=displaced(ref, w)[0])
        changes[key] = profile_change(
            profile_turns(posed, center, radius), states[key]["profileTurns"]
        )
        if "tissueTurns" in states[key]:
            strips[key] = profile_change(
                tissue_turns(posed, lip_arcs(ref, lip_loop(ref)), radius),
                states[key]["tissueTurns"],
            )
        # Keep turning angles and their locations in the diagnostic traces.
        # A sharper section alone says nothing about a visible step.
        if "upperTrace" in states[key]:
            from .smile_trace import compare_strokes

            trace = states[key]["upperTrace"]
            arc = lip_arcs(ref, lip_loop(ref))[0]
            try:
                checked = compare_strokes(
                    dict(
                        guide=trace["guide"]["xy"],
                        glb=trace["posed"]["xy"],
                        previous=posed.p[arc, :2],
                    ),
                    rig["scale"] * 1000,
                )
            except ValueError as error:
                guides[key] = dict(comparable=False, reason=str(error))
                flags.append("upper.unmeasured." + key)
            else:
                before_mm = checked["previous"]["rmsMm"]
                after_mm = checked["glb"]["rmsMm"]
                guides[key] = dict(
                    comparable=True, beforeMm=before_mm, afterMm=after_mm
                )
                if round(after_mm, 2) > round(before_mm, 2):
                    flags.append("upper.farther." + key)
    motion = {}
    seam = lip_loop(skin)
    region = perioral_region(skin.p, center, radius)
    mm = rig["scale"] * 1000
    for key in ("happy", "laugh", "aa", "ih", "ee", "surprised"):
        if key not in prior["jaw"]["turns"] or key not in states:
            continue
        before, d0 = trace_opening(ref, prior, key, seam, region, mm)
        after, d1 = trace_opening(skin, rig, key, seam, region, mm)
        motion[key] = dict(
            before=before,
            after=after,
            oldPointNowMm=d1[before["material"]].tolist(),
            newPointThenMm=d0[after["material"]].tolist(),
        )
        if round(after["peakMm"], 2) > max(0.0, round(before["peakMm"], 2)):
            flags.append("opening.moreForward." + key)
    return dict(
        comparable=True,
        review=flags,
        profiles=changes,
        strips=strips,
        upper=guides,
        tissue=motion,
        count=int(region.sum()),
    )


def jaw_border(skin, p, center, r, t0, t):
    """Trace the same mandibular patch at rest, posed and on a rigid jaw.

    Vertical scans of projected triangle edges retain concavities. The
    throat is excluded in neutral material coordinates in all views.
    The projected points can change identity as the chin rotates.
    """
    my = center[1]
    x, y, z = (skin.p - center).T
    tip = np.flatnonzero((abs(x) < r) & (z > -2 * r) & (y > 0))
    h = tip[y[tip].argmax()]
    height = y[h]
    if height <= 0:
        raise ValueError("Missing mental support")
    # Do not let the forward return at the clavicles win a scan on a
    # template which extends all the way to the bottom of the neck.
    mask = (z > z[h] - height) & (y > -1.25 * height) & (y <= height)
    # Keep triangles of the facial sheet, never bridge to the neck.
    tri = skin.f[mask[skin.f].all(1)]
    edges = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    moved = rigid_motion(t0, t, skin.p)
    traces = []
    start, step = -2 * height, height / 64
    at = np.arange(257)
    for yaw in (0, -45, 45):
        angle = np.deg2rad(yaw)
        axis = np.array([np.cos(angle), 0, -np.sin(angle)])

        def scan(q, axis=axis):
            s = (q - skin.p[h]) @ axis
            a, b = edges.T
            first = np.ceil((np.minimum(s[a], s[b]) - start) / step).astype(int)
            stop = np.ceil((np.maximum(s[a], s[b]) - start) / step).astype(int)
            count = stop - first
            k = np.repeat(np.arange(len(a)), count)
            row = np.arange(len(k)) + (first + count - count.cumsum())[k]
            pick = (row >= 0) & (row <= 256)
            k, row = k[pick], row[pick]
            i, j = a[k], b[k]
            l = (start + step * row - s[i]) / (s[j] - s[i])
            yy = q[i, 1] + l * (q[j, 1] - q[i, 1]) - my
            outer = np.full(257, -np.inf)
            np.maximum.at(outer, row, yy)
            return outer

        actual = scan(p)
        # Signed turns in two adjacent chords. For a convex lower
        # outline y(x) is concave. Preserve reverse turns on each side.
        valid = np.isfinite(actual)
        dy = np.where(valid, actual, 0.0)
        stride = 12
        angle1 = np.arctan2(dy[stride:] - dy[:-stride], stride * step)
        angle2 = np.rad2deg(angle1[stride:] - angle1[:-stride])
        use = np.lib.stride_tricks.sliding_window_view(valid, 2 * stride + 1).all(1)
        indices = np.flatnonzero(use) + stride
        tip_x = (p[h] - skin.p[h]) @ axis
        span = (start + step * indices - tip_x) / height
        turns = []
        for side in (-1, 1):
            ids = indices[(side * span > 0.14) & (side * span < 1.25)]
            if len(ids):
                i = ids[np.argmax(angle2[ids - stride])]
                turns.append(
                    dict(
                        side=side,
                        reverse=float(max(0, angle2[i - stride])),
                        at=float(start + step * i),
                    )
                )

        def curve(values):
            mask = np.isfinite(values)
            return (
                np.column_stack([start + step * at[mask], values[mask]])
                .round(4)
                .tolist()
            )

        traces.append(
            dict(
                yaw=yaw,
                skin=curve(actual),
                rigid=curve(scan(skin.p + moved)),
                turns=turns,
            )
        )
    return dict(
        height=float(height),
        chin=skin.p[h].tolist(),
        travel=(p[h] - skin.p[h]).tolist(),
        rigidTravel=moved[h].tolist(),
        views=traces,
    )


def incisor_seat(wall, weights, lower, lip, mx, radius):
    """Measure the exported crown against the *posed* inner lip floor.

    Trace at the depth of each sample. The central crease of the mouth
    seen from the front is not where an incisor actually meets tissue.
    Values are positive towards the interior above the floor.
    """
    from core.groom.fibre_contact import Support

    x = abs(lower[:, 0] - mx)
    central = lower[x <= x.min() + 1.0e-4 * radius]
    hits = Support([displaced(wall, weights)]).depth(central, np.array([0.0, 1.0, 0.0]))
    height = hits - central[:, 1]
    base = central[:, 1].argmax()
    edge = central[:, 1].argmin()
    return dict(
        baseBurial=float(-height[base]) if np.isfinite(height[base]) else None,
        exposed=float(height[edge]) if np.isfinite(height[edge]) else None,
        lipSetback=float(lip[2] - central[:, 2].max()),
        aboveRim=float(lip[1] - central[edge, 1]),
    )


def drawn_chin(jaw, command, oral):
    """Compare actual skin with the authored support and both failure cases.

    A pinned chin and full oral travel are alternative explanations for
    the same aperture. A smaller-than-planned motion can also look wrong.
    The independently fitted dental transform remains a separate witness.
    """
    c, s = command["turn"]
    origin = np.asarray(command["origin"])
    expected = (np.asarray(jaw["chin"][1:]) - origin) @ np.array(
        [[c - 1, -s], [s, c - 1]]
    ) + command["shift"]
    actual = np.asarray(jaw["travel"][1:])
    delta = actual - expected
    # Compare motion on the descent axis. Depth alone cannot rescue an
    # unmoving chin. Ignore coincident controls such as full follow.
    competing = [float(y) for y in (0.0, oral[0]) if not np.isclose(y, expected[0])]
    issue = any(abs(actual[0] - y) <= abs(delta[0]) for y in competing)
    return dict(
        target=expected.tolist(),
        deviation=delta.tolist(),
        oral=list(oral),
        review=issue,
    )


def inspect(parts, profile):
    from .dentition import section_front

    skin, wall, cavity, t = (parts[k] for k in ("Skin", "Contact", "Oral", "Teeth"))
    seam = lip_loop(skin)
    outer, inner = sorted(loops(wall.f), key=lambda ids: -wall.p[ids, 2].mean())
    seams = {
        "skin": bridge(skin, seam, wall, outer),
        "cavity": bridge(cavity, lip_loop(cavity), wall, inner),
    }
    errors = [
        "open seam / " + k
        for k, d in seams.items()
        if not d["bijective"] or d["maximum"] > 1e-4
    ]
    upper = len(t.p) // 2
    fixed = max(float(abs(d[:upper]).max()) for d in t.morph.values())
    if fixed > 1e-4:
        errors.append("upper arch moved relative to skull")
    center = np.asarray(profile["marks"]["mouth"])
    r = np.ptp(skin.p[seam, 0]) / 2
    x = skin.p[:, 0] - center[0]
    roi = perioral_region(skin.p, center, r)
    ends = seam[[x[seam].argmin(), x[seam].argmax()]]
    gap = center[2] - t.p[:upper, 2].max()
    arcs = lip_arcs(skin, seam)
    lower_id = arcs[1][np.argmin(abs(x[arcs[1]]))]
    heights = center[1] + r * np.linspace(-1.25, 1.8, 93)
    neutral = section_front(skin, heights)
    patch = skin.f[roi[skin.f].all(axis=1)]
    rows = {}
    review = []
    for key in ["rest", *profile["jaw"]["turns"]]:
        speech = key in profile["speech"]
        w = mix(
            profile, {} if speech else {key: 1}, {key: 1} if speech else {}, [0, 0], 0
        )
        p = displaced(skin, w)[0]
        edge = p[seam]
        depth = p[:, 2] - skin.p[:, 2]
        peak = float(depth[roi].max())
        delta = p[ends] - skin.p[ends]
        width, height = np.ptp(edge[:, :2], axis=0)
        middle = edge[abs(edge[:, 0] - center[0]) < r * 0.22]
        row = rows[key] = dict(
            width=float(width),
            height=float(height),
            cornerMotion=delta.tolist(),
            peakForward=peak,
            peakFraction=float(peak / (2 * r)),
            frontChange=float(p[roi, 2].max() - skin.p[roi, 2].max()),
            lipDepth=[
                float(middle[middle[:, 1].argmin(), 2]),
                float(middle[middle[:, 1].argmax(), 2]),
            ],
            lowerArchTravel=float(
                displaced(t, w)[0][upper:, 2].max() - t.p[upper:, 2].max()
            ),
        )
        jaw = rigid_motion(t.p[upper:], displaced(t, w)[0][upper:], skin.p[lower_id])
        row["jawAtLowerLip"] = jaw.tolist()
        row["slipOverJaw"] = (p[lower_id] - skin.p[lower_id] - jaw).tolist()
        row["upper"], row["lower"] = [
            band_motion(skin.p, p, ids, center[0]) for ids in arcs
        ]
        row["skinPatch"] = skin_patch(skin.p, p, patch)
        setup = profile.get("oralSupport", {}).get("equilibrium", {}).get(key, {})
        if key in (profile.get("jawActing", {}).get("upper") or {}):
            from .smile_trace import compare_strokes

            path = setup.get("acting", {}).get("upper", {})
            if path.get("source") != "trace":
                review.append("upper.unmeasured." + key)
            else:
                try:
                    row["upperTrace"] = compare_strokes(
                        dict(
                            guide=path["guide"], line=path["line"], posed=p[arcs[0], :2]
                        ),
                        profile["scale"] * 1000,
                    )
                except ValueError as error:
                    row["upperTraceError"] = str(error)
                    review.append("upper.unmeasured." + key)
        if "acting" in setup:
            seat = row["incisorSeat"] = incisor_seat(
                wall, w, displaced(t, w)[0][upper:], p[lower_id], center[0], r
            )
            if seat["baseBurial"] is None or seat["exposed"] is None:
                review.append("opening.noFloor." + key)
            elif seat["baseBurial"] <= 0 or seat["lipSetback"] <= 0:
                review.append("opening.floating." + key)
            elif setup["acting"]["incisor"]["reveal"] > 0 and seat["exposed"] <= 0:
                review.append("opening.buried." + key)
        # Compare projected boundaries, including the tissue BELOW the cut.
        # Positive drift at a given height can be a different patch entering
        # the section. It is not a force or a target on a material vertex.
        outside = section_front(replace(skin, p=p), heights)
        row["profileYZ"] = np.column_stack([heights, outside]).tolist()
        row["sidePeak"] = dict(
            advance=float((outside - neutral).max()),
            atY=float(heights[(outside - neutral).argmax()]),
        )
        if key in {"aa", "ee", "ih", "surprised", "happy", "laugh"}:
            if max(row[which]["maxForward"] for which in ("upper", "lower")) > 1e-4:
                review.append("opening.rim." + key)
            if row["lower"]["center"][1] <= 0 or row["lower"]["center"][2] >= 0:
                review.append("opening.lower." + key)
            if row["skinPatch"]["minNormalCos"] <= 0:
                review.append("opening.normal." + key)
        if key in {"rest", "happy", "laugh"}:
            row["profileTurns"] = profile_turns(replace(skin, p=p), center, r)
            for level in row["profileTurns"]:
                for sign in ("increasing", "decreasing"):
                    sample = level[sign]
                    witness = profile_witness(skin, p, sample["atY"])
                    witness["onRim"] = bool(np.isin(witness["edge"], seam).all())
                    sample["witness"] = witness
            if key != "rest" and (
                "oralAnatomy" in profile or key in profile.get("lipPaths", {})
            ):
                row["tissueTurns"] = tissue_turns(replace(skin, p=p), arcs, r)
                path = sample_opening(skin, profile, key, center, r, arcs)
                row["intermediate"] = path
                row["frontal"] = frontal_aperture(p[arcs[0]], p[arcs[1]])
                blocked = next(
                    (
                        t["strength"]
                        for t in [*path, dict(strength=1.0, frontal=row["frontal"])]
                        if not open_to_corners(t["frontal"])
                    ),
                    None,
                )
                if blocked is not None:
                    errors.append(f"interior lip closure / {key} at {blocked:.3f}")
                bad = central_slit(row["frontal"], path)
                if bad is not None:
                    errors.append(
                        f"central slit in intermediate smile / {key} at {bad:.3f}"
                    )
                if any(
                    t["folds"]
                    or min(t["minGapOverRadius"], t["frontal"]["minHeight"] / r)
                    < -1.0e-5
                    for t in path
                ):
                    errors.append("folded intermediate smile / " + key)
                if any(max(t["tissueTurns"]) >= 90 for t in path):
                    review.append("skin.intermediate." + key)
                if max(peak_turns(row["tissueTurns"])) >= 90:
                    review.append("skin.return." + key)
            elif max(peak_turns(row["profileTurns"])) >= 90:
                review.append("outline.return." + key)
            row["mandible"] = jaw_border(
                skin, p, center, r, t.p[upper:], displaced(t, w)[0][upper:]
            )
            if key != "rest":
                # A mental attachment should not slip more than the free
                # lower lip while the jaw border develops a new inward kink.
                j = row["mandible"]
                if "acting" in setup:
                    j["drawn"] = drawn_chin(j, setup["acting"], setup["oralAtChin"])
                    if j["drawn"]["review"]:
                        review.append("opening.drawnChin." + key)
                slip = np.linalg.norm(np.subtract(j["travel"], j["rigidTravel"]))

                def turns(jaw):
                    return {
                        (v["yaw"], d["side"]): d["reverse"]
                        for v in jaw["views"]
                        for d in v["turns"]
                    }

                rest_turns = turns(rows["rest"]["mandible"])
                kink = any(
                    a > rest_turns.get(side, 0.0) for side, a in turns(j).items()
                )
                detached = slip > np.linalg.norm(j["travel"])
                if slip > np.linalg.norm(row["slipOverJaw"]) and (kink or detached):
                    review.append("opening.mandible." + key)
            detail = row["sections"] = facial_sections(skin, p, seam, profile, r)
            if key != "rest" and check_smile(rows["rest"]["sections"], detail):
                review.append("spread.surface." + key)
        spread = width > 2 * r and height > 0.8 * r
        if key == "rest" or spread or key in ("aa", "happy", "laugh", "ou"):
            row["turnback"] = turnback(replace(skin, p=p), edge, r, center)
        if spread:
            # Review triggers for this stylised rig, never anatomical limits.
            if peak > gap or max(delta[:, 2]) > 0.25 * gap:
                review.append("spread.forward." + key)
            if row["turnback"]["depth"] > rows["rest"]["turnback"]["depth"] + 0.02 * r:
                review.append("spread.contour." + key)
    cells, contact = interior(parts, profile)
    errors.extend(
        "folded oral surface / " + k for k, row in cells.items() if row["folds"]
    )
    return dict(
        support=profile.get("oralSupport", {}),
        cells=cells,
        liningContacts=contact,
        seams=seams,
        upperMotion=fixed,
        restInset=float(gap),
        states=rows,
        errors=errors,
        review=review,
    )
