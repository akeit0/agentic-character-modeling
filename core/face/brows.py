"""Keep a drawn arch seated on the moving forehead, including half-blinks."""

import numpy as np

from ..mesh import Mesh
from .ocular import displaced
from .shapes import subset
from .silhouette import Surface
from .sweep import snapshots


def features(chart):
    return {
        k: dict(zip(("Squint", "Wide", "Blink"), v, strict=True))
        for k, v in chart.cfg["moods"].items()
    }


def forehead(skin, arch):
    # Cover the union of brow motions with one padded, front-facing slab.
    points = np.vstack([arch.p, *[arch.p + d for d in arch.morph.values()]])
    a, b = points[:, :2].min(0), points[:, :2].max(0)
    pad = 0.25 * (b[0] - a[0])
    region = (skin.p[:, :2] >= a - pad) & (skin.p[:, :2] <= b + pad)
    return subset(skin, np.all(region, axis=1) & (skin.p[:, 2] > 0))


def sample(skin, arch, weights, check):
    q = displaced(arch, weights)[0]
    if check:
        q = np.vstack([q, q[arch.f].mean(1)])
    x, y, z = q.T
    p, f = displaced(skin, weights)
    hit = Surface([Mesh(p, f, None)]).hit(x, y)
    if not np.all(np.isfinite(hit) & (hit > 0)):
        raise ValueError("Eyebrow left the forehead")
    return z - hit if check else hit


def depth_terms(design, target):
    """Fit the animated depth, giving large errors a quartic penalty.

    Minimize the sum of r^4/4 + floor^2 * r^2/2 at each vertex. Keep
    the quadratic term for small residuals and a full-rank Hessian.
    The pose matrix is shared, the correction is per vertex.
    """
    terms, _, rank, _ = np.linalg.lstsq(design, target, rcond=1e-8)
    if rank < design.shape[1]:
        raise ValueError("Inseparable lid and eyebrow drivers")
    floor = 0.079**2
    for _ in range(9):
        residual = design @ terms - target
        gradient = design.T @ (residual * (residual**2 + floor))
        hessian = np.einsum(
            "rp,jr,rq->jpq", design, (3 * residual**2 + floor).T, design, optimize=True
        )
        step = np.linalg.solve(hessian, gradient.T[..., None])[..., 0].T
        terms -= step
        if np.max(abs(step)) < 1e-5:
            break
    return terms


def seat(poses, names, gaps, interval):
    """Closest rigid depth shift per expression over its gaze and blink samples.

    Anchors drive at most one expression. Other rigs with overlapping upper
    keys, or an empty feasible interval, need the full gap inspection.
    """
    low, high = interval
    if not 0 < low < high:
        raise ValueError("Expected a positive brow clearance interval")
    drivers = np.array([[w.get(k, 0) for k in names] for w in poses])
    if not names or np.any(np.count_nonzero(drivers, axis=1) > 1):
        return {}
    shifts = {}
    for i, key in enumerate(names):
        active = drivers[:, i] != 0
        if not active.any() or not (drivers[active, i] == 1).all():
            continue
        lower = low - gaps[active].min()
        upper = high - gaps[active].max()
        if lower >= upper or lower <= 0 <= upper:
            continue
        # Leave space for packed float coordinates and the independent ray check.
        pad = min(0.002, (upper - lower) / 4)
        shifts[key] = float(np.clip(0, lower + pad, upper - pad))
    return shifts


def fit(skin, arch, expressions, *, interval=None):
    """Fit depth to the forehead across all lid and expression targets.

    The input's third coordinate is relief above the skin. Use both eyes
    in the same pose for sampling, but keep the drivers independent.
    """
    slab = forehead(skin, arch)
    profile = {"expressions": expressions, "speech": []}
    poses = [p["weights"] for p in snapshots({"profile": profile}, "anchors")]
    for k in ("Wide", "Squint"):
        poses.append({k + "L": 1, k + "R": 1})
    rows = np.array([sample(slab, arch, w, False) for w in poses])
    gaps = np.empty_like(rows)
    for sign, side in [(1, "L"), (-1, "R")]:
        mask = sign * arch.p[:, 0] > 0
        names = [
            "",
            *(a + "Upper" for a in expressions),
            *(k + side for k in ("Blink", "Half", "Squint", "Wide", "LookDown", "LookUp")),
        ]
        design = np.array([[w.get(k, float(not k)) for k in names] for w in poses])
        terms = depth_terms(design, rows[:, mask])
        gaps[:, mask] = arch.p[mask, 2] + design @ terms - rows[:, mask]
        arch.p[mask, 2] += terms[0]
        for k, d in zip(names[1:], terms[1:], strict=True):
            arch.morph.setdefault(k, np.zeros_like(arch.p))[mask, 2] = d
    shifts = seat(poses, [k + "Upper" for k in expressions], gaps, interval) if interval else {}
    for k, offset in shifts.items():
        arch.morph[k][:, 2] += offset
    arch.n = None
    return shifts
