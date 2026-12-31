"""Continuous bounds on packed morphs and on the player's quadratic blink."""

from itertools import combinations

import numpy as np

from .corners import dot, fields, nonpositive, vulnerable
from .guard import area
from .topology import corner_indices, ratio


def needles(start, end, bound=10):
    """Signed margin for all three altitudes along a linear blend.

    Bound the ratio of longest edge to shortest altitude by bound.
    Both |cross|² and squared edge length squared are quartics.
    A collapsed triangle is invalid even if all three edges vanish.
    """
    delta = end - start
    a = area(start)
    c = area(delta)
    b = area(end) - a - c

    def squared(zero, first, second):
        return np.stack(
            [
                dot(zero, zero),
                2 * dot(zero, first),
                dot(first, first) + 2 * dot(zero, second),
                2 * dot(first, second),
                dot(second, second),
            ],
            -1,
        )

    e = np.roll(start, -1, axis=-2) - start
    g = np.roll(delta, -1, axis=-2) - delta
    edge = squared(dot(e, e)[..., None], 2 * dot(e, g)[..., None], dot(g, g)[..., None])
    margin = bound**2 * squared(a, b, c)[:, None] - edge
    return nonpositive(margin)


def multiply(a, b, op):
    # Coefficients in increasing powers. Components are vector fields.
    rows = []
    for k in range(len(a) + len(b) - 1):
        rows.append(sum(op(a[i], b[k - i]) for i in range(len(a)) if 0 <= k - i < len(b)))
    return rows


def quadratic(points, triangles, quads, bound):
    """Test every altitude, four corners and the actual delivery diagonal."""

    def edges(q):
        return [p[q] for p in points]

    def cross(values):
        a = [v[..., 1, :] - v[..., 0, :] for v in values]
        b = [v[..., 2, :] - v[..., 0, :] for v in values]
        return multiply(a, b, np.cross)

    t = edges(triangles)
    edge = [np.roll(x, -1, axis=-2) - x for x in t]
    length = multiply(edge, edge, dot)
    sq = multiply(length, length, np.multiply)
    n = cross(t)
    area2 = multiply(n, n, dot)
    margin = bound**2 * np.stack(area2, -1)[:, None] - np.stack(sq, -1)
    failures = nonpositive(margin)
    turned = []
    if len(quads):
        terms = cross(edges(corner_indices(quads)))
        a, b = zip(*(fields(v) for v in terms), strict=True)
        turns = np.stack(multiply(a, b, dot), -1)
        turned = nonpositive(turns)
    return failures, turned


def curves(profile):
    from .sweep import snapshots

    samples = snapshots({"profile": profile}, "eyelids")
    if not len(samples) or len(samples) % 5:
        raise ValueError("Missing blink samples")
    for s in range(0, len(samples), 5):
        group = samples[s : s + 5]
        names = sorted(set().union(*(row["weights"] for row in group)))
        parts = np.array([[row["weights"].get(k, 0) for k in names] for row in group])
        a = parts[0]
        c = 2 * (parts[-1] + parts[0] - 2 * parts[2])
        b = parts[-1] - a - c
        label = group[0]["label"]
        t = np.array([row["label"]["amount"] for row in group])[:, None]
        if np.max(abs(parts - (a + t * (b + t * c)))) > 1e-9:
            raise ValueError(
                "Playback has changed. Confirm interpolation before certifying the blink."
            )
        yield (
            (label["action"] or "rest") + f"/{label['vertical']}",
            dict(zip(names, np.stack([a, b, c], 1), strict=True)),
        )


def polynomial(mesh, weights):
    coeff = [mesh.p.copy(), np.zeros_like(mesh.p), np.zeros_like(mesh.p)]
    for k, v in mesh.morph.items():
        if k not in weights:
            continue
        for i, w in enumerate(weights[k]):
            if w:
                coeff[i] += w * v
    return coeff


def closure(mesh, samples, bound):
    f = mesh.f
    q = mesh.quads
    report = {"curves": 0, "failures": []}
    for name, weights in samples:
        coeff = polynomial(mesh, weights)
        active = np.any((coeff[1] != 0) | (coeff[2] != 0), axis=1)
        if not np.any(active):
            continue
        fi = np.flatnonzero(active[f].any(1))
        qi = np.flatnonzero(active[q].any(1)) if q is not None else []
        needles, folds = quadratic(coeff, f[fi], q[qi] if len(qi) else [], bound)
        for kind, bad, table in [("triangle", needles, fi), ("quad", folds, qi)]:
            if bad:
                i, slot, t, _ = bad[0]
                report["failures"].append(
                    {
                        "pose": name,
                        "type": kind,
                        "count": len(bad),
                        "index": int(table[i]),
                        "test": slot,
                        "t": t,
                    }
                )
        report["curves"] += 1
    return report


def changed(vertices, cells):
    """Exact union at triangle or quad vertices. No motion tolerance."""
    mask = vertices[cells[:, 0]]
    for slot in range(1, cells.shape[1]):
        mask |= vertices[cells[:, slot]]
    return mask


def linear(mesh, parents, bound):
    frames = {"rest": mesh.p}
    for k, v in mesh.morph.items():
        d = v + sum(w * mesh.morph.get(target, 0) for target, w in parents.get(k, {}).items())
        frames[k] = mesh.p + d
    f = mesh.f
    report = {"pairs": 0, "failures": []}
    maximum = ratio(mesh.p, f)
    report.update(restMax=float(maximum.max()), restFailures=int(np.sum(maximum >= bound)))
    # combinations visits every rest -> key first. If a whole cell is at
    # rest on one side of a later pair, its path is exactly the certified
    # path (possibly backwards). Keep *both* paths when either check failed
    # to preserve all error counts, edge indices and times.
    certified = {}
    quads = mesh.quads
    for a, b in combinations(frames, 2):
        p, q = frames[a], frames[b]
        moved = (p != q).any(1)
        cells = changed(moved, f)
        if not cells.any():
            continue
        report["pairs"] += 1
        patches = changed(moved, quads) if quads is not None else None
        if a in certified and b in certified:
            cells &= certified[a][0] & certified[b][0]
            if patches is not None:
                patches &= certified[a][1] & certified[b][1]
        before = len(report["failures"])
        fi = np.flatnonzero(cells)
        bad = needles(p[f[fi]], q[f[fi]], bound) if len(fi) else []
        if bad:
            i, slot, t, _ = bad[0]
            report["failures"].append(
                {
                    "from": a,
                    "to": b,
                    "count": len(bad),
                    "index": int(fi[i]),
                    "edge": slot,
                    "t": t,
                }
            )
        if patches is not None:
            qi = np.flatnonzero(patches)
            if len(qi):
                index = corner_indices(quads[qi])
                folds = vulnerable(p[index], q[index])
                if folds:
                    i, test, t, _ = folds[0]
                    report["failures"].append(
                        {
                            "from": a,
                            "to": b,
                            "count": len(folds),
                            "type": "quad",
                            "index": int(qi[i]),
                            "test": test,
                            "t": t,
                        }
                    )
        if a == "rest" and before == len(report["failures"]):
            certified[b] = (cells, patches)
    return report
