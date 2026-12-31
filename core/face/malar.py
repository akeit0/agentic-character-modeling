"""Relax the skin between the nose, lower lid, cheek and oral ring."""

import numpy as np

from ..fair import thin_plate
from ..mesh import smooth


def fair(skin, chart, frame):
    """Solve separate complete poses, then recover deltas and half-blink corrections.

    The deformed lid and lip are boundary conditions, not displacement masks.
    Preserve the bridge and profile, and omit the one-sided Laplacian at open
    boundaries. This must precede the final globe-contact solve.
    """
    # Size the domain in units of the *actual* orbit. No absolute
    # authoring coordinates or character-dependent angle masks.
    p = skin.p
    upper, lower = p[chart.rims[0]]
    eye = frame.eye[1]
    height = np.ptp(np.r_[upper[:, 1], lower[:, 1]])
    span = np.ptp(upper[:, 0])
    mouth = p[chart.lips[0], 1].max()
    outer = upper[-1, 0]
    x, y, z = p.T
    coverage = smooth(eye - 0.42 * height, eye + 0.22 * height, y) * smooth(
        mouth + 0.20 * height, mouth - 0.25 * height, y
    )
    coverage *= smooth(outer + 0.065 * span, outer - 0.19 * span, abs(x))
    coverage *= smooth(frame.nose - 1.31 * span, frame.nose - 1.06 * span, z)
    width = span * 0.27 * coverage * smooth(0.035 * span, 0.196 * span, abs(x))
    from .forehead import widths

    width = np.maximum(width, widths(p, eye, span, height, frame.nose))
    fixed = np.unique(np.r_[np.ravel(chart.lips), np.ravel(chart.rims)])
    width[fixed] = 0
    base = thin_plate(p, skin.f, width, hinges=fixed)
    layers = {}
    for key, d in skin.morph.items():
        parent = chart.parents.get(key, {})
        posed = p + d + sum(w * skin.morph[k] for k, w in parent.items())
        new = thin_plate(posed, skin.f, width, hinges=fixed) - base
        if key[-1] in "LR":
            new[(x > 0) != (key[-1] == "L")] = 0
        layers[key] = new
    skin.morph = {
        k: d - sum(w * layers[t] for t, w in chart.parents.get(k, {}).items())
        for k, d in layers.items()
    }
    skin.p = base
    skin.n = None
    return float(np.linalg.norm(base - p, axis=1).max())


def folds(mesh, radius=9):
    """Measure sagittal slope changes below each eye on a canonical skin.

    Distances are in hundredths of the pupil-to-chin height. Skip sections
    crossing a hole, an oral opening or the far side of the head.
    """
    from .silhouette import Surface

    x = np.arange(19.0, 61.0)
    x = np.r_[x, -x]
    y = np.arange(4.0, 46.0 + radius)
    z = Surface([mesh]).hit(x, y[:, None])
    known = np.isfinite(z) & (z > -90)
    visible = np.lib.stride_tricks.sliding_window_view(known, 2 * radius + 1, axis=0).all(-1)
    angle = np.rad2deg(np.arctan((z[radius:] - z[:-radius]) / radius))
    turn = angle[:-radius] - angle[radius:]
    i, j = np.where(visible)
    if not len(i):
        return {"samples": 0}

    def report(sign):
        degrees = turn[i, j] * sign
        k = np.argmax(degrees)
        return {
            "maximum": max(0.0, float(degrees[k])),
            "p95": max(0.0, float(np.percentile(degrees, 95))),
            "at": [float(x[j[k]]), float(y[i[k] + radius])] if degrees[k] > 0 else None,
        }

    return {"samples": len(i), "inward": report(-1), "outward": report(1)}


def cheeks(mesh, marks):
    """Small pose suite on the decoded skin. No iris, ink or face normals."""
    from ..mesh import Mesh
    from .ocular import displaced

    eye = marks["pupilL"][1]
    scale = 100 / (marks["chin"][1] - eye)
    origin = np.array([0, eye, marks["nose"][2]])
    poses = {"rest": {}}
    for k in ("BlinkL", "HalfL", "LookDownL", "SquintL", "happy", "laugh", "aa", "oh"):
        if k in mesh.morph:
            poses[k] = {k: 1.0}
    if "HalfL" in poses:
        poses["HalfL"]["BlinkL"] = 0.5
    if "laughUpper" in mesh.morph:
        poses["laughClosed"] = {k: 1.0 for k in ("laugh", "BlinkL", "BlinkR", "laughUpper")}

    out = {}
    for key, w in poses.items():
        p, f = displaced(mesh, w)
        out[key] = folds(Mesh((p - origin) * scale, f, None))
    return out
