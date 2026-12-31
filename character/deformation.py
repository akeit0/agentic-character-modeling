"""Experimental orthographic depth solve. Preserve all measured XY and pinned Z."""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from core.fair import operators
from core.face.skindisk import loops
from core.mesh import smooth, unit


def relative_depth(rest, posed, faces, width):
    """Fair the *change* from rest, not the actor's facial relief.

    width = 0 fixes depth exactly. Positive lengths control the tradeoff
    between retaining the proposed displacement and reducing its bending.
    The caller guarantees corresponding vertices in the same drawing frame.
    """
    width = np.asarray(width, float)
    if (
        rest.shape != posed.shape
        or width.shape != (len(rest),)
        or not np.isfinite(width).all()
        or (width < 0).any()
    ):
        raise ValueError("Need corresponding surfaces and nonnegative lengths")
    free = np.flatnonzero(width > 0)
    out = posed.copy()
    if not len(free):
        return out
    lap, mass = operators(rest, faces)
    displacement = posed[:, 2] - rest[:, 2]
    jac = lap[:, free]
    projected = jac.T @ diags(1 / mass)
    penalty = diags(mass[free] / width[free] ** 4)
    step = spsolve(projected @ jac + penalty, -projected @ (lap @ displacement))
    if not np.isfinite(step).all():
        raise ValueError("Unsolved depth field")
    out[free, 2] += np.atleast_1d(step)
    return out


def protected(meshes, rig):
    """Protect the swept lid, including triangle interiors in closed poses."""
    from core.expressions import mix
    from core.face.ocular import displaced

    skin = meshes["Skin"]
    profile = rig["profile"]
    poses = [{}, mix(profile, {}, {}, [1, 1], 0)]
    poses.extend(
        mix(profile, {key: 1}, {}, [0, 0], 0)
        for key, expr in profile["expressions"].items()
        if expr.get("Blink") == 1
    )
    fixed = np.zeros(len(skin.p), bool)
    white = meshes["Sclera"].p
    for side, sign in (("L", 1), ("R", -1)):
        center = np.asarray(next(p for k, _, p in rig["joints"] if k == "Eye" + side))
        radius = np.linalg.norm(meshes["Iris" + side].p - center, axis=1).max()
        cap = white[sign * white[:, 0] > 0, :2]
        for pose in poses:
            tri = displaced(skin, pose)[0][skin.f]
            covers = (
                (tri[:, :, :2].max(1) >= cap.min(0))
                & (tri[:, :, :2].min(1) <= cap.max(0))
            ).all(1)
            q = tri - center
            # If all three corners clear this tangent plane, so does their interior.
            clearance = (q * unit(q.mean(1))[:, None, :]).sum(2).min(1) - radius
            fixed[
                skin.f[covers & (q[:, :, 2].min(1) > 0) & (clearance < 0.04 * radius)]
            ] = True
    return fixed


def support(meshes, rig, rest, length):
    """Trial on intact skin before accessories. Lock openings, central profile and throat."""
    skin = meshes["Skin"]
    x, y, z = skin.p.T
    # Only the cheek transition is free. Keep forehead, tear ducts, lower jaw
    # and its oblique outline independent of the cheek fairing length.
    marks = rig["profile"]["marks"]
    eye = min(marks["pupilL"][1], marks["pupilR"][1])
    mouth = marks["mouth"][1]
    width = (
        length
        * smooth(eye, eye + 24, y)
        * smooth(mouth, mouth - 40, y)
        * smooth(35, 96, z)
    )
    width *= smooth(154, 115, abs(x))
    width *= smooth(0, 14, abs(x))
    # Oral cavity and the surrounding moving tissue cannot be reshaped independently.
    width *= 1 - smooth(325, 345, y) * smooth(74, 40, abs(x))
    for ring in loops(skin.f):
        width[ring] = 0
    width[protected(meshes, rig)] = 0
    width[width < 0.5] = 0
    skin.p = relative_depth(rest, skin.p, skin.f, width)
    skin.n = None
