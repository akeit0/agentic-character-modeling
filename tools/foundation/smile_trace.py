"""Measure a reviewed upper aperture stroke, keeping the source and uncertainty."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def trace(gray, bounds, threshold):
    """First ink below an unmarked background, one sample per column."""
    xl, xr, y0, y1 = bounds
    if not (
        0 <= xl < xr < gray.shape[1]
        and 0 <= y0 < y1 <= gray.shape[0]
        and xr - xl >= 6
        and y1 - y0 >= 5
        and threshold > 0
    ):
        raise ValueError("Expected an inset stroke with clear paper above and below")
    x = np.arange(xl, xr + 1)
    patch = gray[y0:y1, x].astype(float)
    contrast = np.median(patch[:3], axis=0) - patch
    ink = contrast > threshold
    row = ink.argmax(0)
    bad = ~ink.any(0) | (row < 3) | (row >= len(patch) - 1)
    if bad.any():
        raise ValueError(f"Missing or clipped upper stroke at x={x[bad].tolist()}")
    j = row[:, None] + np.arange(-1, 2)
    weights = np.maximum(0, contrast[j, np.arange(len(x))[:, None]])
    y = y0 + (weights * j).sum(1) / weights.sum(1)
    return np.c_[x, y]


def fit(stroke):
    x, y = stroke.T
    u = 2 * (x - x[0]) / np.ptp(x) - 1
    basis = np.c_[np.ones(len(x)), u**2, u**4]
    coeff = np.linalg.lstsq(basis, y, rcond=None)[0]
    delta = basis @ coeff - y
    return dict(
        coefficients=coeff.tolist(),
        rmsPx=float(np.mean(delta**2) ** 0.5),
        maxPx=float(abs(delta).max()),
        riseToWidth=float(sum(coeff[1:]) / np.ptp(x)),
        oppositeRmsPx=float(np.mean((y - y[::-1]) ** 2) ** 0.5),
    )


def lower_profile(gray, rect, threshold, upper):
    from scipy.optimize import least_squares

    a, b, y0, y1 = rect
    x = np.arange(a, b + 1)
    if (
        a < 0
        or b >= gray.shape[1]
        or len(x) < 7
        or y0 < 0
        or y1 > gray.shape[0]
        or y1 - y0 < 8
    ):
        raise ValueError("Lower lip search outside drawing")
    q = gray[y0:y1, x][::-1]
    wall = np.median(q[:6], 0)
    dark = wall - q
    stop = dark > threshold
    y = stop.argmax(0)
    if np.any((y < 6) | (y >= len(q) - 1)):
        raise ValueError("Missing lower lip boundary, inspect crop")
    z = dark[y - 1, np.arange(len(x))]
    f = dark[y, np.arange(len(x))]
    top = y1 - y - (threshold - z) / (f - z)
    corner = sum(fit(np.asarray(upper))["coefficients"])
    height = top.max() - corner
    width = np.ptp(x) / 2
    if height <= 0:
        raise ValueError("Missing frontal smile height")

    def delta(p):
        left, radius, power = p
        r = abs(x - left) / radius
        return corner + height * np.maximum(0.0, 1 - r**power) ** (1 / power) - top

    init = [x.mean(), width + 1, 2.0]
    sol = least_squares(
        delta,
        init,
        bounds=([x.mean() - 2, width, 1.01], [x.mean() + 2, width + 3, 3.99]),
    )
    if not sol.success:
        raise ValueError("Could not describe lower aperture")
    return dict(
        samples=np.c_[x, top].round(5).tolist(),
        axis=sol.x[0],
        radius=sol.x[1],
        lowerPower=sol.x[2],
        dropPx=height,
        rmsPx=float(np.mean(sol.fun**2) ** 0.5),
    )


def measure(plan_path):
    plan = json.loads(plan_path.read_bytes())
    src = plan_path.parent / plan["image"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != plan["sha256"]:
        raise ValueError("Expression source changed, review bounds again")
    with Image.open(src) as im:
        channels = np.asarray(im.convert("RGB"), float)
        gray = channels.mean(-1)
    upper, quality = {}, {}
    for k, rect in plan["fit"].items():
        stroke = trace(gray, rect, plan["threshold"])
        upper[k] = stroke.round(5).tolist()
        diagnostics = quality[k] = fit(stroke)
        if k in plan.get("lower", {}):
            diagnostics["lower"] = lower_profile(
                channels[:, :, 1], plan["lower"][k], plan["threshold"], stroke
            )
        diagnostics["thresholdCheck"] = {}
        for t in plan.get("check", []):
            try:
                other = trace(gray, rect, t)
            except ValueError as exc:
                diagnostics["thresholdCheck"][str(t)] = {"missing": str(exc)}
            else:
                diagnostics["thresholdCheck"][str(t)] = dict(
                    maxShiftPx=float(abs(other - stroke).max()), **fit(other)
                )
    if not upper:
        raise ValueError("No frontal openings specified")
    return dict(source=plan, upper=upper, quality=quality)


def ordered(q):
    q = np.asarray(q)
    if q[0, 0] > q[-1, 0]:
        q = q[::-1]
    if np.diff(q[:, 0]).min() <= 0:
        raise ValueError("Upper lip folds in projection")
    return q


def arch_stats(q, mm):
    x, y = ordered(q).T
    u = (x - x[0]) / np.ptp(x) - 0.5
    yp = np.interp([-0.5, -0.25, -0.125, 0, 0.125, 0.25, 0.5], u, y)
    dy = (yp[:3] + yp[:3:-1]) / 2 - yp[3]
    if dy[0] <= 0:
        raise ValueError("Cannot normalize this expression as a rising arch")
    return {
        "riseMm": float(dy[0] * mm),
        "ratio": float(dy[0] / np.ptp(x)),
        "dropMm": (dy * mm).tolist(),
        "fraction": (dy / dy[0]).tolist(),
    }


def compare_strokes(lines, mm):
    """Exact integrated difference of piecewise linear projections."""
    strokes = {k: ordered(v) for k, v in lines.items()}
    info = {k: arch_stats(v, mm) for k, v in strokes.items()}
    start = max(p[0, 0] for p in strokes.values())
    end = min(p[-1, 0] for p in strokes.values())
    if end <= start:
        raise ValueError("No common frontal interval")
    xs = np.unique(np.concatenate([p[:, 0] for p in strokes.values()]))
    x = xs[(xs >= start) & (xs <= end)]
    target = np.interp(x, *strokes["guide"].T)
    for k, p in strokes.items():
        delta = (np.interp(x, *p.T) - target) * mm
        a, b = delta[:-1], delta[1:]
        sq = np.diff(x) @ (a * a + a * b + b * b) / 3
        info[k].update(
            rmsMm=float(np.sqrt(sq / (end - start))),
            peakMm=float(abs(delta).max()),
            xy=p.tolist(),
        )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = measure(args.plan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
