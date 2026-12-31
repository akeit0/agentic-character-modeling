"""Surface checks after the final triangulation."""

from dataclasses import replace

import numpy as np

from ..face.contact import crossings
from ..face.topology import restore, structure


def surface(mesh):
    return structure(replace(mesh, quads=restore(mesh.f[: mesh.pairs * 2])))


def overhead(skin, cap, eye):
    """Vertical gap, including uncovered samples, over the upper third of the skull."""
    from ..face.silhouette import Surface

    def up(mesh):
        return Surface([replace(mesh, p=mesh.p[:, [0, 2, 1]] * [1, 1, -1])])

    top = skin.p[:, 1].min()
    limit = top + (eye - top) / 3
    x, _, z = skin.p[skin.p[:, 1] < eye].T
    X, Z = np.meshgrid(np.linspace(x.min(), x.max(), 241), np.linspace(z.min(), z.max(), 241))
    h = up(skin).hit(X, Z)
    area = h >= -limit
    gap = up(cap).hit(X[area], Z[area]) - h[area]
    values = gap[np.isfinite(gap)]
    return {
        "limit": float(limit),
        "samples": len(gap),
        "uncovered": len(gap) - len(values),
        "minimum": float(values.min()) if len(values) else None,
        "median": float(np.median(values)) if len(values) else None,
    }


def crown(meshes, eye):
    """An open rim is intentional. Only the folded return can enter the scalp."""
    obj = meshes["Cap"]
    skin = meshes["Skin"]
    (a, _), (b, _) = crossings(obj.p, obj.f, skin.p, skin.f)
    crossed = np.unique(np.r_[a.ravel(), b.ravel()])
    uv = obj.uv[crossed] * [1.16, 2.4] - [0.08, 1.2]
    face = (uv[:, 0] > 1e-6) & (uv[:, 0] < 1 - 1e-6) & (abs(uv[:, 1]) < 1 - 1e-6)
    return {
        "topology": surface(obj),
        "overhead": overhead(skin, obj, eye),
        "attached": len(crossed),
        "through": int(np.count_nonzero(face)),
    }


def paths(meshes, names, roots, *, root_span=None):
    """Actual edge/triangle contact, including independent islands in one draw."""
    from itertools import combinations

    from ..face.contact import edges
    from ..face.shapes import labels, subset

    names = list(names)
    objects = {}
    for name in names:
        g = meshes[name]
        islands = labels(g)
        for i in range(islands.max() + 1):
            b = g if not islands.max() else subset(g, islands == i)
            label = name if not islands.max() else f"{name}.{i}"
            objects[label] = (b, edges(b.f), b.p.min(0), b.p.max(0))
    links = {k: [] for k in objects}
    for l, r in combinations(objects, 2):
        a, e, lo, hi = objects[l]
        b, f, x, y = objects[r]
        if (lo > y).any() or (x > hi).any():
            continue
        (i, j), (h, k) = crossings(a.p, a.f, b.p, b.f, e, f)
        if len(i) + len(k) == 0:
            continue
        for src, dst, v, t in (
            (l, r, a, np.r_[i.ravel(), h.ravel()]),
            (r, l, b, np.r_[j.ravel(), k.ravel()]),
        ):
            if root_span is None or src.split(".")[0] in roots or v.uv[t, 1].min() <= root_span:
                links[src].append(dst)
    known = {n for n in links if n.split(".")[0] in roots}
    while True:
        new = {n for n, parents in links.items() if known.intersection(parents)}
        if new <= known:
            break
        known.update(new)
    return {"detached": sorted(set(links) - known), "contacts": links}


def episodes(profile):
    from ..expressions import mix

    for name in ["rest", *profile["expressions"]]:
        yield name, mix(profile, {name: 1}, {}, [0, 0], 0.0)
    for x in (0.25, 0.5, 0.75, 1):
        yield f"close-{x}", mix(profile, {}, {}, [x, x], 0.0)
    for v in [-1, 1]:
        yield f"vertical-{v}", mix(profile, {}, {}, [0, 0], v)


def clearance(meshes, names, profile):
    """Check every edge and triangle, after the GLB float and sparse conversions."""
    from ..face.contact import edges
    from ..face.ocular import displaced
    from ..face.shapes import labels
    from ..mesh import join

    m = join([meshes[k] for k in names])
    fixed = edges(m.f)
    moving = {k: edges(meshes[k].f) for k in ("Skin", "Kohl", "Lashes", "Brows", "Ears")}
    islands = labels(m)
    table = {}
    for name, weights in episodes(profile):
        row = {}
        for k, u in moving.items():
            p, f = displaced(meshes[k], weights)
            (a, _), (b, _) = crossings(m.p, m.f, p, f, fixed, u)
            if len(a) + len(b):
                hit = m.p[np.r_[a.ravel(), b.ravel()]]
                row[k] = {
                    "crossings": len(a) + len(b),
                    "islands": np.unique(islands[np.r_[a.ravel(), b.ravel()]]).tolist(),
                    "from": hit.min(0).round(1).tolist(),
                    "to": hit.max(0).round(1).tolist(),
                }
        table[name] = row
    return table


def cut_through(panel, meshes, obstacles):
    """Edge/face intersections in the rest pose. Deliberate mounts are excluded."""
    result = {}
    for k in obstacles:
        b = meshes[k]
        (u, _), (v, _) = crossings(panel.p, panel.f, b.p, b.f)
        if len(u) + len(v):
            result[k] = len(u) + len(v)
    return result
