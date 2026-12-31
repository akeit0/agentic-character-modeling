"""Cut an actual CC0 mesh at its cervical minimum and stitch to a stable portrait loop."""

import numpy as np

from core.mesh import Mesh, course, smooth, split, unit
from tools.foundation.neck_opening import mount

from .base import ROOT

BODIES = (
    "female_stylized",
    "male_stylized",
    "female_realistic",
    "male_realistic",
    "asuka_cc0",
)


def neck(p, f, eyes):
    # Use all intersecting edges, including back edges. Reject levels
    # that pick up the chin or the shoulders as part of the neck.
    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), axis=0)
    y = p[edges, 1]

    def section(level):
        a, b = p[edges[(y[:, 0] < level) != (y[:, 1] < level)]].transpose(1, 0, 2)
        return a + (b - a) * ((level - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]

    scores = []
    for level in np.arange(eyes - 220, eyes - 69, 1.0):
        q = section(level)
        scores.append((np.ptp(q, axis=0).sum(), level))
    cut = min(scores)[1]
    # A small shift within the valley avoids slivers next to an exact vertex.
    candidates = cut + np.linspace(-3, 0, 31)
    cut = candidates[np.argmax(abs(p[:, 1, None] - candidates).min(0))]
    keep = p[:, 1] < cut
    points = list(p)
    faces = f[keep[f].all(1)].tolist()
    shared = {}
    for tri in f[keep[f].any(1) & ~keep[f].all(1)]:
        poly = []
        for a, b in zip(tri, np.roll(tri, -1)):
            if keep[a]:
                poly.append(a)
            if keep[a] != keep[b]:
                key = tuple(sorted((a, b)))
                if key not in shared:
                    shared[key] = len(points)
                    points.append(
                        p[a] + (p[b] - p[a]) * ((cut - p[a, 1]) / (p[b, 1] - p[a, 1]))
                    )
                poly.append(shared[key])
        faces.extend([[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)])
    # The stylized mesh includes a separate internal oral cavity below the
    # cut. Keep only the connected component with the feet.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces)
    edge = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    adj = coo_matrix((np.ones(len(edge)), edge.T), shape=(len(points),) * 2)
    _, labels = connected_components(adj, directed=False)
    faces = faces[labels[faces[:, 0]] == labels[p[:, 1].argmin()]]
    used, inv = np.unique(faces, return_inverse=True)
    b = np.searchsorted(used, np.intersect1d(used, list(shared.values())))
    return np.array(points)[used], inv.reshape(-1, 3), b, cut


def boundary(f):
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, ix, c = np.unique(np.sort(e), axis=0, return_counts=True, return_index=True)
    if (c > 2).any():
        raise ValueError("Non-manifold connection")
    return e[ix[c == 1]]


def refine(p, f, active=None):
    """Loop refinement before posing. Lock the cut ring in its original plane."""
    from scipy.sparse import coo_matrix

    edge = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    adjacent = f[:, [2, 0, 1]].ravel()
    pairs, inv, count = np.unique(
        np.sort(edge, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    mid = p[pairs].mean(1)
    opposite = np.zeros_like(mid)
    np.add.at(opposite, inv, p[adjacent])
    mid[count == 2] = (0.75 * mid + opposite / 8)[count == 2]
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(p),) * 2).tocsr()
    graph += graph.T
    degree = graph.sum(1).A1
    weight = 5 / 8 - (3 / 8 + 0.25 * np.cos(2 * np.pi / degree)) ** 2
    weight[pairs[count < 2].ravel()] = 0
    if active is not None:
        weight[~active] = 0
    p = p + weight[:, None] * ((graph @ p) / degree[:, None] - p)
    i, j, k = f.T
    if active is not None:
        # Red-green subdivision. Every side of a transition shares its
        # midpoint; no extra seam and no change to the cervical boundary.
        mark = active[pairs].any(1) & (count == 2)
        ids = np.where(mark, np.cumsum(mark) + len(p) - 1, -1)[inv].reshape(-1, 3)
        n = (ids >= 0).sum(1)
        a, b, c = ids[n == 3].T
        i, j, k = f[n == 3].T
        result = [
            f[n == 0],
            np.c_[i, a, c],
            np.c_[j, b, a],
            np.c_[k, c, b],
            np.c_[a, b, c],
        ]
        for rot in range(3):
            idx = np.roll(ids, -rot, axis=1)
            one = (n == 1) & (idx[:, 0] >= 0)
            two = (n == 2) & (idx[:, 1] < 0)
            i, j, k = np.roll(f[one], -rot, axis=1).T
            a = idx[one, 0]
            result.extend([np.c_[i, a, k], np.c_[a, j, k]])
            i, j, k = np.roll(f[two], -rot, axis=1).T
            a, _, c = idx[two].T
            result.extend([np.c_[i, a, c], np.c_[a, j, k], np.c_[a, k, c]])
        return np.vstack([p, mid[mark]]), np.vstack(result)
    a, b, c = inv.reshape(-1, 3).T + len(p)
    return np.vstack([p, mid]), np.vstack(
        [np.c_[i, a, c], np.c_[j, b, a], np.c_[k, c, b], np.c_[a, b, c]]
    )


def prepared(model, recipe):
    """Return the mounted rest surface before any silhouette or pose constraints."""
    body = recipe["body"]
    if body not in BODIES:
        raise ValueError("Unknown base")
    d = np.load(ROOT / "assets/body" / f"GEO-body_{body}.npz")
    p, f, b, cut = neck(d["p"], d["f"], d["center"][0, 1])
    skin = model.meshes["Skin"]
    rim = mount(skin, 450)
    upper = skin.p[rim]
    mid = upper.mean(0)
    radius = np.ptp(upper, axis=0)[[0, 2]] / 2
    # Uniform stature, separate lateral taper within the cervical region.
    scale = 1720 / (cut - p[:, 1].min())
    y = (cut - p[:, 1]) * scale
    center = (p[b].min(0) + p[b].max(0)) / 2
    p[:, [0, 2]] = (p[:, [0, 2]] - center[[0, 2]]) * scale
    blend = 1 - smooth(0, 92, y)
    p[:, [0, 2]] *= 1 + blend[:, None] * (
        radius * 2.16 / np.ptp(p[b], axis=0)[[0, 2]] - 1
    )
    p[:, 2] += mid[2]
    p[:, 1] = y + mid[1] + 34
    p, f = refine(p, f)
    if {"left", "right"} & recipe.get("silhouettes", {}).keys():
        arcs = recipe["silhouettes"]
        shoulder = (
            (abs(p[:, 0]) > 100)
            & (p[:, 1] < 702)
            & np.where(p[:, 0] > 0, "right" in arcs, "left" in arcs)
        )
        p, f = refine(p, f, shoulder)
    visible = recipe.get("projection", {}).get("visibility")
    if visible and visible.get("neckColumn"):
        # The entire column and its terminal ring move together. Derive
        # shoulder size from the original mount, then bridge the two ends.
        from .fitting import register_neck

        register_neck(skin, visible)
    return p, f, rim, cut, scale


def attach(model, rig, recipe, review=None):
    body = recipe["body"]
    p, f, rim, cut, scale = prepared(model, recipe)
    skin = model.meshes["Skin"]
    upper = skin.p[rim]
    mid = upper.mean(0)
    b = np.unique(boundary(f))
    from .fitting import pose_body

    if review:
        review.add("base", "Torso", Mesh(p, f, None))
        rest = p.copy()
    plan = recipe.get("proportions", {})
    if body == "asuka_cc0":
        # The importer leaves the underarm open, 18 degrees above our A pose.
        plan = {
            **plan,
            "armTurn": plan.get("armTurn", 0) + 18,
            "shoulderPivot": plan.get("shoulderPivot", [170, 580]),
        }
    arm = pose_body(p, f, plan, recipe.get("silhouettes"))
    if review:
        from .body_review import compare, intersections

        review.add("fit", "Torso", Mesh(p, f, None))
        review.rows["Torso_base"]["crossings"] = intersections(rest, f)
        review.rows["Torso_fit"].update(
            zones=compare(rest, p, f), crossings=intersections(p, f)
        )
    rig["profile"]["armIndices"] = np.flatnonzero(arm).tolist()
    # Order the contour by its actual edges. Angles alone can swap
    # neighbouring vertices where an oblique face intersects the plane.
    e = boundary(f)
    if len(e) != len(b):
        raise ValueError("Unexpected opening on body")
    links = dict(e)
    loop = [e[0, 0]]
    while links[loop[-1]] != loop[0]:
        loop.append(links[loop[-1]])
    if len(loop) != len(b):
        raise ValueError("Multiple cervical boundaries")

    def angle(q):
        return np.arctan2(q[:, 0], q[:, 2] - mid[2])

    a = angle(upper)
    order = np.argsort(a)
    a = a[order]
    rim = rim[order]
    upper = upper[order]
    b = np.array(loop)[::-1]
    first = np.argmin(abs(np.angle(np.exp(1j * (angle(p[b]) - a[0])))))
    b = np.roll(b, -first)
    t = np.unwrap(angle(p[b]))
    t = t - t[0] + a[0]
    if np.median(np.diff(t)) <= 0:
        raise ValueError("Wrong winding on body")
    # Blend both outlines in polar order before changing the sample count.
    top = len(p) + np.arange(len(rim))
    midway = top + len(rim)
    goal = np.stack([np.interp(a, t, val, period=2 * np.pi) for val in p[b].T], -1)
    bridge_mid = upper * 0.53 + goal * 0.47
    if recipe.get("projection", {}).get("neck"):
        # Leave the cervical ring at its existing tangent, widening gradually.
        bridge_mid[:, [0, 2]] = upper[:, [0, 2]] * 0.68 + goal[:, [0, 2]] * 0.32
    p = np.vstack([p, upper, bridge_mid])
    q, _ = course([len(top)] * 2, cut=False)
    faces = [f, split(p, np.r_[top, midway][q], ())]
    bridge = []
    i = j = 0
    while i < len(a) or j < len(t):
        u, v = midway[i % len(a)], b[j % len(t)]
        if j == len(t) or (
            i < len(a)
            and (a[i + 1] if i + 1 < len(a) else a[0] + 2 * np.pi)
            < (t[j + 1] if j + 1 < len(t) else t[0] + 2 * np.pi)
        ):
            i += 1
            bridge.append([u, v, midway[i % len(a)]])
        else:
            j += 1
            bridge.append([u, v, b[j % len(t)]])
    faces.append(np.array(bridge))
    f = np.vstack(faces)
    if set(boundary(f).ravel()) != set(top):
        raise ValueError("Unsealed neckline")
    from .cloth import wardrobe

    uv = wardrobe(model, p, recipe)
    torso = model.add(
        "Torso",
        Mesh(p, f, None, uv=uv),
        joint="Chest",
        material="Blouse",
        map="Wardrobe",
    )
    normals = unit(skin.normal()[rim] + torso.normal()[top])
    skin.n[rim] = normals
    torso.n[top] = normals
    rig["profile"]["body"] = {
        "source": body,
        "neckCut": float(cut),
        "join": [rim.tolist(), top.tolist()],
        "floor": float(p[:, 1].max()),
        "baseScale": float(scale),
    }
    return torso
