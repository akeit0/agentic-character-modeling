"""Keep the swept iris and its moving shadow behind the eyelids.

Minimize curvature of the displacement with the actual aperture fixed.
A triangle can bridge the globe even with all three vertices outside. Add
supporting constraints at the closest barycentric location and re-evaluate.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ..fair import operators


def nearest(tri):
    """Barycentric coordinates nearest to the origin on each closed triangle."""
    a, b, c = tri.transpose(1, 0, 2)
    u = b - a
    v = c - a

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    aa, ab, bb = dot(u, u), dot(u, v), dot(v, v)
    da, db = -dot(a, u), -dot(a, v)
    den = np.maximum(aa * bb - ab * ab, 1e-18)
    x = (bb * da - ab * db) / den
    y = (aa * db - ab * da) / den
    w = np.stack([1 - x - y, x, y], axis=1)
    outside = (w < 0).any(1)
    p = tri[outside]
    if len(p):
        d = np.roll(p, -1, axis=1) - p
        t = np.clip(-(p * d).sum(2) / np.maximum(1e-15, (d * d).sum(2)), 0, 1)
        q = p + t[:, :, None] * d
        edge = np.argmin((q * q).sum(2), axis=1)
        mask = np.eye(3)[edge]
        w[outside] = mask * (1 - t) + np.roll(mask * t, 1, axis=1)
    return w


def contact(p, f, center, radius):
    d = p - center
    eye = (d[:, 2] > 0) & (np.linalg.norm(d, axis=1) < radius * 1.21)
    ids = f[eye[f].all(1)]
    w = nearest(d[ids])
    q = (w[:, :, None] * d[ids]).sum(1)
    need = np.sqrt(np.maximum(0, radius**2 - np.sum(q[:, :2] ** 2, axis=1))) - q[:, 2]
    return ids, w, need


def shield(skin, rims, parents, sockets, margin=0.47):
    """Solve in complete target poses, then store the deltas relative to parents."""
    orig = skin.morph
    out = {}
    report = {}
    fixed = np.unique(np.ravel(rims))
    for key in ["BlinkL", "BlinkR", "HalfL", "HalfR", "laughUpper"]:
        parent = parents.get(key, {})
        p = skin.p + orig[key] + sum(w * orig[name] for name, w in parent.items())
        move = np.zeros(len(p))
        for side, opt in sockets.items():
            if key[-1] in "LR" and key[-1] != side:
                continue
            center = np.array(opt["center"])
            radius = opt["irisRadius"] + margin
            f, w, gap = contact(p, skin.f, center, radius)
            if gap.max(initial=0) <= 1e-5:
                continue
            # Minimize a displaced thin plate over the affected neighbourhood.
            L, mass = operators(p, skin.f)
            d = p - center
            active = (np.linalg.norm(d, axis=1) < radius * 1.27) & (d[:, 2] > 0.16 * radius)
            active[fixed] = False
            free = np.flatnonzero(active)
            bending = L[:, free]
            width = radius * 0.126
            solve = splu(
                (bending.T @ diags(1 / mass) @ bending + diags(mass[free] / width**4)).tocsc()
            )
            for _i in range(6):
                hits = gap > 1e-5
                if not hits.any():
                    break
                A = coo_matrix(
                    (w[hits].ravel(), (np.repeat(np.arange(hits.sum()), 3), f[hits].ravel())),
                    shape=(hits.sum(), len(p)),
                ).tocsr()[:, free]
                if np.any(A.sum(1).A1 < 0.001):
                    raise ValueError(f"Rigid rim enters the globe in {key}")
                M = solve.solve(A.T.toarray())
                D = A @ M
                b = gap[hits]

                def fn(x, D=D, b=b):
                    v = D @ x
                    return x @ (0.5 * v - b), v - b

                result = minimize(
                    fn,
                    np.zeros(len(b)),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(0, None)] * len(b),
                    options={"ftol": 1e-13, "gtol": 1e-8},
                )
                step = M @ result.x
                move[free] += step
                p[free, 2] += step
                f, w, gap = contact(p, skin.f, center, radius)
            if gap.max(initial=0) > 1e-3:
                raise ValueError(f"Lid contact unresolved in {key}")
        out[key] = p - skin.p - sum(w * out[name] for name, w in parent.items())
        report[key] = float(abs(move).max())
    skin.morph.update(out)
    return report


def seal(skin, liner, rims):
    """Share the generated waterline positions in *all* poses.

    The two skin banks need finite separation while parameterising a slit.
    After binding, each bank has its own vertices, even at full contact.
    """
    for j, (high, low) in enumerate(rims):
        ids = np.r_[high, low[-2:0:-1]]
        line = j * (len(liner.p) // 2) + np.arange(len(ids))
        if np.max(abs(skin.p[ids] - liner.p[line])) > 1e-5:
            raise ValueError("Waterline correspondence changed")
        for k, d in liner.morph.items():
            if k in skin.morph:
                skin.morph[k][ids] = d[line]


def arc_key(meshes, parents, sockets):
    """Recover the additional sagitta of the long lower-lid path on a laugh.

    A neutral blink already compensates its own chord. Use only the excess
    squared travel of the new curve. Shared rim vertices get identical offsets.
    """
    parents["LaughArc"] = {
        "BlinkL": 0.5,
        "BlinkR": 0.5,
        "laughUpper": 0.5,
        "HalfL": 1.0,
        "HalfR": 1.0,
    }
    for name in ("Skin", "Kohl", "Lashes"):
        obj = meshes[name]
        d = obj.morph
        closed = d["BlinkL"] + d["BlinkR"]
        move = closed + d["laughUpper"]
        mid = obj.p + 0.5 * move + d["HalfL"] + d["HalfR"]
        q = mid - np.array(sockets["L"]["center"])
        excess = 0.25 * np.maximum(0, np.sum(move**2 - closed**2, axis=1))
        forward = np.maximum(10, q[:, 2])
        out = np.zeros_like(move)
        out[:, 2] = np.sqrt(forward**2 + excess) - forward
        d["LaughArc"] = out
