"""Calibrate continuous cross sections of the exposed skull and neck, in head space."""

import numpy as np
from scipy.interpolate import CubicSpline

from tools.portrait.family import ease


def support_fit(t, table):
    """Cubic log radii with a common longitudinal bending penalty for both views."""
    if len(t) < 6 or np.min(np.diff(t)) <= 0 or np.asarray(table).shape != (len(t), 3):
        raise ValueError("Expected ordered skull observations")
    knots = np.linspace(0, 1, 10)
    basis = CubicSpline(knots, np.eye(len(knots)), bc_type="natural")
    A = basis(t)
    penalty = np.diff(np.eye(len(knots)), n=2, axis=0)
    D = np.vstack([A, 2.2 * penalty, 0.35 * np.eye(len(knots))])
    rhs = np.pad(table, ((0, len(D) - len(t)), (0, 0)))
    coefs = np.linalg.lstsq(D, rhs, rcond=None)[0]
    return CubicSpline(knots, coefs, bc_type="natural")


def radii(mesh, levels):
    from core.face.silhouette import sections

    bounds = []
    for row in sections(mesh, levels):
        if len(row) < 3:
            raise ValueError("No skin at a measured height")
        low, high = np.min(row, axis=0), np.max(row, axis=0)
        bounds.append(
            [
                0.5 * (high[0] - low[0]),
                0.5 * (high[2] - low[2]),
                0.5 * (high[2] + low[2]),
            ]
        )
    return np.array(bounds)


def neck_targets(obs):
    # Combine independent drawings with equal weight per sheet. A drawing
    # sampled at twice the resolution must not vote twice on neck width.
    picks = []
    for sample in obs["neckRows"]:
        h, x, r = np.median(sample["front"], axis=0)
        j, a, b = np.median(sample["side"], axis=0)
        picks.append([h, j, 0.5 * (r - x), 0.5 * (b - a), 0.5 * (a + b)])
    if not picks or not np.isfinite(picks).all():
        raise ValueError("No paired neck sections")
    front, side, w, d, z = np.median(picks, axis=0)
    if min(w, d) <= 0:
        raise ValueError("Invalid throat or neck")
    return [front, side], np.array([w, d, z])


def head_field(mesh, obs, marks):
    eye = marks["pupilL"][1]
    chin = marks["chin"][1]
    unit = chin - eye
    heights, neck = neck_targets(obs)
    actual = radii(mesh, heights)
    neck_base = np.r_[actual[0, 0], actual[1, 1:]]
    upper = None
    report = {"neck": {"heights": heights, "goal": neck, "before": neck_base}}
    if obs.get("vault"):
        front = np.array(obs["vault"]["front"]["rows"])
        side = np.array(obs["vault"]["side"]["rows"])
        top = max(front[0, 0], side[0, 0], mesh.p[:, 1].min())
        span = eye - top
        # Ignore the first rows at the pole and the junction with the ears.
        t = np.linspace(0.085, 0.73, 44)
        y = top + t * span
        width = np.interp(y, *front.T)
        z = np.array([np.interp(y, side[:, 0], v) for v in side.T[1:]])
        target = np.c_[width, (z[0] - z[1]) * 0.5, z.mean(0)]
        origin = radii(mesh, y)
        if np.min(target[:, :2]) <= 0:
            raise ValueError("Inverted bare head section")
        scale = np.log(target[:, :2] / origin[:, :2])
        upper = support_fit(t, np.c_[scale, (target[:, 2] - origin[:, 2]) / unit])
        report["vault"] = {"levels": y, "target": target, "before": origin}
    # Registration is material, including jaw morphs. Leave the eye rim,
    # throat under the chin and the eventual shoulder attachment invariant.
    _x, h, z = mesh.p.T
    weight = ease(chin - 0.35 * unit, min(heights), h) * (
        1 - ease(max(heights), mesh.p[:, 1].max(), h)
    )
    weight *= 1 - ease(neck[2] + neck[1], neck[2] + 1.8 * neck[1], z)
    delta = weight[:, None] * np.log(neck[:2] / neck_base[:2])
    offset = weight * (neck[2] - neck_base[2]) + neck_base[2] * (
        1 - np.exp(delta[:, 1])
    )
    if upper is not None:
        u = (h - top) / span
        w = ease(0, 0.13, u) * (1 - ease(0.63, 0.90, u))
        field = upper(np.clip(u, 0, 1)) * w[:, None]
        delta += field[:, :2]
        mid = np.interp(h, y, origin[:, 2])
        offset += unit * field[:, 2] + mid * (1 - np.exp(field[:, 1]))
    factor = np.exp(delta)
    report["minimumSectionScale"] = float(factor.min())

    # At every material station the transverse map is positive and the
    # longitudinal coordinate is unchanged. The split eye and lip edges
    # receive the identity, preserving their attachment exactly.
    def transform(points):
        result = points.copy()
        result[:, 0] *= factor[:, 0]
        result[:, 2] = factor[:, 1] * points[:, 2] + offset
        return result

    return transform, factor, report


def calibrate(model, obs, rig):
    skin = model.meshes["Skin"]
    transform, factor, report = head_field(skin, obs, rig["profile"]["marks"])
    skin.p = transform(skin.p)
    # All child keys are residuals in the same affine material frame.
    for delta in skin.morph.values():
        delta[:, [0, 2]] *= factor
    skin.n = None
    neck = report["neck"]
    after = radii(skin, neck["heights"])
    neck["after"] = np.r_[after[0, 0], after[1, 1:]]
    if "vault" in report:
        vault = report["vault"]
        vault["after"] = radii(skin, vault["levels"])
    # Centre the cervical pivot at the actual rig height, including the
    # difference between the measured throat and base of the neck.
    joints = rig["joints"]
    n = next(i for i, row in enumerate(joints) if row[0] == "Neck")
    name, parent, pivot = joints[n]
    level = pivot[1]
    if max(neck["heights"]) < level < skin.p[:, 1].max():
        center = radii(skin, [level])[0, 2]
        joints[n] = (name, parent, [0, level, float(center)])
        neck.update(oldPivot=pivot, pivot=joints[n][2])
    return report
