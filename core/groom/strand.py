"""Stereo marks are first fitted in material space. The solved rails feed both budgets."""

import itertools

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator

from ..mesh import Mesh, course, gaussian, smooth, split, vec
from .elastic import Fibre, arc, norm
from .fibre_contact import Layer, Support
from .locks import Section, grow, unit


def cubic(points, spans, *, parameter, regularity=0.0032):
    """Clamped least squares, fixed endpoints and a small bending penalty.

    Solve in a cubic B-spline basis to share curvature across joins.
    """
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all():
        raise ValueError("Invalid strand positions")
    if not isinstance(spans, int) or not 1 <= spans <= len(p) - 3:
        raise ValueError("Use at least three more marks than spans")
    if regularity < 0 or not np.isfinite(regularity):
        raise ValueError("Invalid bending penalty")
    t = np.asarray(parameter, float)
    if t.shape != (len(p),) or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("Parameter must increase at each mark")
    t = (t - t[0]) / (t[-1] - t[0])
    knots = np.linspace(0.0, 1.0, spans + 1)
    basis = BSpline(np.r_[0.0, 0.0, 0.0, knots, 1.0, 1.0, 1.0], np.eye(spans + 3), 3)
    # Penalise departures from straight, constant-speed travel. Quadrature
    # at the two Gauss points integrates squared cubic acceleration exactly.
    mid = (knots[:-1] + knots[1:]) * 0.5
    nodes = (mid[:, None] + np.array([-1, 1]) / (spans * np.sqrt(12))).ravel()
    penalty = basis(nodes, nu=2) * regularity / np.sqrt(len(nodes))
    A = np.vstack([basis(t), penalty])
    b = np.vstack((p, np.zeros((len(penalty), p.shape[1]))))
    rhs = b - A[:, [0, -1]] @ p[[0, -1]]
    inner, _, rank, _ = np.linalg.lstsq(A[:, 1:-1], rhs, rcond=None)
    if rank != spans + 1:
        raise ValueError("Underdetermined strand")
    coeff = np.vstack([p[0], inner, p[-1]])
    return BSpline(basis.t, coeff, 3)


def register(item, views):
    """Register corresponding points in two or more drawings, prior to draping.

    Use calibrated horizontal coordinates for X and Z and the median height.
    Preserve any disagreement between the source drawings in the report.
    """
    from ..reference import fit_point

    traces = item["trace"]
    if len(traces) < 2 or "edges" in item or "line" in item:
        raise ValueError("Provide either calibrated traces or spatial controls")
    panels = np.asarray(list(traces.values()), float)
    if panels.ndim != 3 or panels.shape[2] not in (2, 4):
        raise ValueError("Expected common stations with one centre or two edges")
    rows = panels.reshape(len(traces), -1, 2)
    if not np.isfinite(panels).all() or len(rows[0]) == 0:
        raise ValueError("Missing guide points")
    if any(views[k].get(d, 0) for k in traces for d in ("pitch", "roll")):
        raise ValueError("Guide traces need level cameras")
    points = []
    for station in rows.transpose(1, 0, 2):
        data = dict(zip(traces, station, strict=True))
        p = fit_point(data, views)
        if p is None:
            raise ValueError("Include another side of the strand")
        points.append(p)
    p = np.asarray(points).reshape(panels.shape[1], -1)
    if p.shape[1] == 6:
        return dict(item, edges=p)
    width = np.asarray(item["halfWidth"])
    if width.shape != (len(p),) or not np.all(np.isfinite(width) & (width > 0)):
        raise ValueError("Need a positive half width at each station")
    return dict(item, line=np.c_[p, width])


def trace_error(guide, rails, item, views):
    """Compare before and after at corresponding material stations, never nearest pixels."""
    from ..reference import project

    if "edges" in item:
        initial = np.asarray(item["edges"]).reshape(-1, 2, 3)
        s = arc(initial)
    else:
        initial = np.asarray(item["line"])[:, :3]
        s = np.r_[0, norm(np.diff(initial, axis=0))].cumsum()
    # guided samples at uniform spline time. grow resamples at uniform
    # arc length and indexes its solution by the chords of that new grid.
    distance = arc(rails)
    fraction = np.interp(s / s[-1], np.linspace(0, 1, len(rails)), distance / distance[-1])
    solved = guide(np.interp(fraction, np.linspace(0, 1, len(guide.t)), guide.t))
    if "line" in item:
        solved = solved.mean(1)
    out = {}
    for name, xy in item["trace"].items():

        def diff(p, name=name, xy=xy):
            return norm(project(p, views[name]).reshape(-1, 2) - np.asarray(xy).reshape(-1, 2))

        d = diff(solved)
        out[name] = {
            "initial": float(diff(initial).mean()),
            "settled": float(d.mean()),
            "max": float(d.max()),
            "distances": d.round(2).tolist(),
        }
    return out


def guided(item):
    if "edges" in item:
        p = np.array(item["edges"], float).reshape(-1, 2, 3)
        s = arc(p)
        points = p.reshape(len(p), 6)
    else:
        x = np.asarray(item["line"], float)
        points = x[:, :3]
        s = np.r_[0, norm(np.diff(points, axis=0))].cumsum()
    f = cubic(points, item.get("spans", len(points) - 3), parameter=s)
    t = np.linspace(0, 1, 65)
    if "edges" in item:
        return f(t).reshape(-1, 2, 3)
    w = PchipInterpolator(s / s[-1], x[:, 3])(t)
    tangent = unit(f(t, 1))
    across = np.cross(tangent[0], item["normal"])
    across /= norm(across)
    axes = [across]
    # Shortest rotation of successive tangents preserves the twist of a fine wisp.
    for a, b in itertools.pairwise(tangent):
        axis = axes[-1]
        axes.append(axis - axis.dot(b) * (a + b) / (1 + a.dot(b)))
    return f(t)[:, None, :] + np.array(axes)[:, None, :] * w[:, None, None] * np.array([[-1], [1]])


def clearance(meshes, profile):
    """The same composite expressions are also checked after export."""
    from ..face.ocular import displaced
    from .inspection import episodes

    parts = []
    for k in ("Skin", "Kohl", "Lashes", "Brows", "Ears"):
        b = meshes[k]
        if b.morph:
            parts.extend(displaced(b, w) for _, w in episodes(profile))
        else:
            parts.append((b.p, b.f))
    cap = meshes["Cap"]
    return {"face": Support(parts), "crown": Support([(cap.p, cap.f)])}


def lay(rails, section, layers, support, slack, start):
    """Draw a floating lock towards a support while preserving its transverse shape.

    Measure the clearance of the *whole* section. A common displacement
    keeps the rails parallel and preserves camber. Solve a one-dimensional
    bending problem so that a gap in the support cannot cause a sharp kink.
    The final contact solve is still responsible for non-penetration.
    """
    if not (0 <= start < 1 and 0 <= slack < np.inf):
        raise ValueError("Invalid drape falloff")
    layer = next((x for x in layers if x.name == support), None)
    if not layer:
        raise ValueError("Drape needs a contact surface")
    axis = np.asarray(layer.normal)
    n = len(rails)
    points = section(rails, np.linspace(-np.pi, np.pi, 25))
    z = layer.support.depth(points.reshape(-1, 3), axis).reshape(points.shape[:2])
    clearance = (points @ axis - z).min(1)
    length = arc(rails)[-1]
    # An open eye may expose the back of the head to the ray.
    t = np.linspace(0, 1, n)
    valid = np.isfinite(clearance) & (abs(clearance) < 0.23 * length)
    mask = smooth(max(layer.window[0], start), 1, t)
    if not np.any(valid & (mask > 0)):
        raise ValueError("No nearby support under the lock")
    target = np.where(valid, np.maximum(0, clearance - layer.gap - slack) * mask, 0)
    D = np.diff(np.eye(n), n=2, axis=0) * (0.071 * (n - 1)) ** 2
    w = np.where(valid, 1, 0.09)
    w[0:2] = 500.0
    shift = np.linalg.solve(np.diag(w) + D.T @ D, w * target)
    shift[:2] = 0
    return rails - shift[:, None, None] * axis, {
        "support": support,
        "max": float(shift.max()),
        "samples": int(valid.sum()),
    }


def settle_root(rails, section, layers, step):
    """Seat the two stations which will become fixed in the material solve.

    A registered face can move through both seed rails. Measure the swept
    perimeter and move the root *before* clamping. Preserve take-off direction
    at the root. Keep the distal end fixed and check attachment independently.
    """
    s = arc(rails)
    shell = section(rails, np.linspace(-np.pi, np.pi, 41))
    # In grow() the clamped interval has one step, up to resampling.
    take = s <= min(1.8 * step, 0.35 * s[-1])
    taper = smooth(min(0.85 * s[-1], s[take][-1] + 12 * step), s[take][-1], s)
    shifts = {}
    for layer in layers:
        if layer.window[0] > 0:
            continue
        pt = shell[take].reshape(-1, 3)
        axis = np.asarray(layer.normal)
        gap = layer.support.depth(pt, axis) + layer.gap - pt @ axis
        move = float(gap.max(initial=0.0))
        if move:
            move += 0.1 * layer.gap
            if move > 0.25 * s[-1]:
                raise ValueError("Root too far behind " + layer.name)
            delta = (move * taper)[:, None, None] * axis
            rails = rails + delta
            shell += delta
            shifts[layer.name] = move
    return rails, shifts


def simulate(item, supports, views=None):
    rails = guided(item)
    section = Section(*item["section"])
    material = Fibre(**item.get("material", {}))
    layers = []
    for k, args in item.get("contact", {}).items():
        direction, gap, release = args
        layers.append(Layer(k, supports[k], unit(np.array(direction, float)), gap, (release, 1)))
    report = {}
    step = 7.0
    rails, report["rootShift"] = settle_root(rails, section, layers, step)
    if "lay" in item:
        rails, report["lay"] = lay(rails, section, layers, **item["lay"])
    guide = grow(
        rails,
        section,
        fibre=material,
        layers=layers,
        step=step,
        report=report,
        limit=item.get("limit"),
    )
    if views is not None and "trace" in item:
        report["trace"] = trace_error(guide, rails, item, views)
    return guide, section, report


def course_times(guide, section, count):
    # Curvature of the actual edges and the taper of the tip both matter.
    t = np.linspace(0, 1, 257)
    p = section(guide(t), np.linspace(-np.pi, np.pi, 9))
    tangent = np.gradient(p, axis=0)
    curve = np.gradient(tangent, axis=0)
    speed = norm(tangent).max(axis=1)
    curvature = norm(curve).max(axis=1)
    span = norm(p[:, 2] - p[:, 6])
    rate = np.sqrt(curvature) + 0.23 * speed / np.maximum(2.7, 0.27 * span)
    arc = np.r_[0, (rate[1:] + rate[:-1]).cumsum()]
    return np.interp(np.linspace(0, arc[-1], count + 1), arc, t)


def tessellate(guide, section, item, high, base_color, tint):
    rows, across = item["cost"]
    if high:
        rows = round(rows * 2.25)
        across = across * 2 + 2
    t = course_times(guide, section, rows)
    rails = guide(t)
    span = norm(rails[:, 1] - rails[:, 0])
    # Roll off side edges along the taper instead of taking all of them to one pole.
    stride = 3.7 if high else 6.3
    counts = (2 * np.rint(2 + 0.5 * span[:-1] / stride)).astype(int).clip(4, across)
    course_xyz = [None] * rows
    colors = [None] * rows
    coords = [None] * rows
    for m in np.unique(counts):
        a = np.arange(m) * 2 * np.pi / m - np.pi * 0.5
        full = section(rails, a)
        rgb = paint(item, t[:, None], np.sin(a)[None], full, np.asarray(base_color), tint)
        uv = vec(0.5 + 0.5 * np.sin(a)[None], t[:, None])
        for i in np.flatnonzero(counts == m):
            course_xyz[i], colors[i], coords[i] = full[i], rgb[i], uv[i]
    mid = rails.mean(1)
    reach = min(norm(mid[1] - mid[0]) * 0.63, span[0] * 0.29)
    root = mid[0] - unit(mid[1] - mid[0]) * reach
    p = np.vstack([root, *course_xyz, mid[-1]])
    rgb = np.vstack([colors[0].mean(0), *colors, colors[-1].mean(0)])
    uv = np.vstack([[0.5, 0.0], *coords, [0.5, 1.0]])
    q, tri = course([0, *counts, 0], cut=False)
    faces = np.vstack([split(p, q, ()), tri])
    return Mesh(p, faces, rgb, uv=uv, pairs=len(q))


def paint(item, t, u, p, base, tint):
    y = p[..., 1]
    station = y + u * 4
    value = (
        1.04 - 0.108 * smooth(195, 304, y) + smooth(0.7, 1, t) * 0.094 + 0.035 * np.sin(tint * 2.8)
    )
    value += 0.133 * gaussian(station - 142, 12)
    return base * value[..., None] * np.array([1.07, 1.1, 1.14])


def banks(model, spec, profile, views):
    from ..mesh import mirror

    groups = {}
    report = {}
    supports = clearance(model.meshes, profile)
    needed = {k for item in spec for k in item.get("contact", {})}
    for rank, item in enumerate(spec):
        name = item["name"]
        if name in report or name in supports:
            raise ValueError(f"Repeated or reserved guide name: {name}")
        try:
            if "trace" in item:
                item = register(item, views)
            guide, section, stats = simulate(item, supports, views)
            panel = tessellate(guide, section, item, model.high, model.palette["hair"], rank)
        except (ArithmeticError, ValueError) as e:
            raise ValueError(f"{name}: {e}") from e
        if name in needed:
            ref = (
                panel
                if model.high
                else tessellate(guide, section, item, True, model.palette["hair"], rank)
            )
            supports[name] = Support([(ref.p, ref.f)])
        report[name] = stats
        group = groups.setdefault(item["part"], [])
        stats.update(part=item["part"], island=len(group), mirror=item.get("mirror", False))
        group.append(panel)
        if item.get("mirror", False):
            group.append(mirror(panel))
    for name, parts in groups.items():
        model.add(name, parts, material="Locks", map="Fibre")
    return report
