"""Measure the first eye drawing directly in the front tile, before any asset load."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from .design import plate


def estimate(image, book):
    frame = np.array(plate(image, book), float)
    gray = gaussian_filter(frame.mean(2), 0.85)
    answers = {}
    ink = []
    brows = []
    evidence = {}
    # Work from the centreline outward on both sides to preserve asymmetry.
    for name, sign in [("left", -1), ("right", 1)]:
        x, y = np.array(book["eyes"]).reshape(2, 2)[int(sign > 0)]
        span = abs(x - book["origin"][0]) / book["scale"]
        cy = round((y - book["origin"][1]) / book["scale"])
        if not 32 <= span <= 110 or not 150 < cy < 530:
            return None
        window = gray[80:, 320 + sign * np.arange(180)]
        profile = gaussian_filter1d(
            window[cy : cy + max(3, round(span * 0.10))].mean(0), 1.3
        )
        slope = np.gradient(profile)
        scores = []
        for cx in range(round(span * 0.72), round(span * 1.125)):
            for rx in range(round(0.135 * span), round(0.37 * span)):
                i, j = cx - rx, cx + rx
                contrast = (profile[i - 4] + profile[j + 4]) * 0.5 - np.median(
                    profile[i + 2 : j - 1]
                )
                score = slope[j] - slope[i] + 0.16 * contrast - 0.40 * abs(cx - span)
                scores.append((score, cx, rx))
        if not scores:
            return None
        score, cx, rx = max(scores)
        if score < 10:
            return None
        # Identify liner ink from contrast against adjacent exposed skin.
        patch = window[cy - round(rx * 1.6) : cy + 2, cx - rx : cx + rx]
        threshold = np.percentile(patch, 5) * 0.67 + np.percentile(patch, 93) * 0.33
        left = max(5, round(cx - 0.58 * span))
        right = min(174, round(cx + 0.65 * span))
        columns = np.arange(left, right)
        top = cy - round(1.5 * rx)
        strip = window[top : cy + round(0.24 * rx), left:right]
        mask = strip < threshold
        good = (mask.sum(0) >= 2) & (mask.sum(0) < 0.96 * len(mask))
        if good.sum() < 8:
            return None
        valid = columns[good]
        # Do not join a detached dark line to either corner.
        chunks = np.split(valid, np.where(np.diff(valid) > 0.108 * span)[0] + 1)
        valid = min(chunks, key=lambda a: abs(a - cx).min())
        if not valid[0] < cx < valid[-1] or np.ptp(valid) < 0.37 * span:
            return None
        inside, outside = valid[0] - 1, valid[-1] + 1
        xgrid = np.linspace(inside, outside, 11).round().astype(int)
        if len(np.unique(xgrid)) != 11:
            return None
        idx = valid - left
        rim = top + mask[:, idx].argmax(0)
        rim = gaussian_filter1d(rim.astype(float), 1.6)
        roots = np.interp(xgrid, valid, rim)
        # Measure the lower edge of the ink on the white where it is
        # visible. Between there and the other corner the pupil hides it.
        thickness = (
            np.argmax(
                ~mask[:, idx] & (np.arange(len(strip))[:, None] > rim - top), axis=0
            )
            + top
            - rim
        )
        reliable = (thickness > 0) & (thickness < 0.75 * rx)
        size = (
            float(np.median(thickness[reliable])) if reliable.sum() >= 3 else 0.32 * rx
        )
        t = np.linspace(0, 1, 11)
        arc = np.sin(np.pi * t) ** 0.65
        aperture = roots + size * arc
        lo = cy + max(2, round(rx * 0.68))
        hi = cy + round(rx * 1.52)
        band = window[cy : hi + 3, cx - rx // 2 : cx + rx // 2 + 1].mean(1)
        k = lo + int(
            np.argmax(np.gradient(gaussian_filter1d(band, 1))[lo - cy : hi - cy + 1])
        )
        ry = max(rx * 0.92, k - cy)
        end = cy + ry
        baseline = np.interp(t, [0, 1], [cy + rx * 0.1, cy])
        bottom = baseline * (1 - arc) + arc * end
        aperture = np.minimum(aperture, bottom - arc * ry * 0.5)
        aperture[[0, -1]] = bottom[[0, -1]]
        if np.interp(cx, xgrid, aperture) >= cy:
            return None
        lash = aperture - np.maximum(aperture - roots, 1.5) * arc**0.38
        lash[[0, -1]] = aperture[[0, -1]]
        xs = np.linspace(max(9, inside), outside, 6).astype(int)
        levels = np.arange(round(cy - 0.99 * span), round(cy - 0.48 * span))
        heights = levels[np.argmin(window[levels[:, None], xs], axis=0)]
        brow = np.c_[xs, gaussian_filter1d(heights.astype(float), 1.0)]
        answers[name] = dict(
            iris=[float(cx), float(cy), float(rx), round(float(ry), 2)],
            lid=np.c_[xgrid, aperture, bottom].round(2).tolist(),
            ink=np.c_[xgrid, lash, aperture].round(2).tolist(),
            brow=brow.round(2).tolist(),
        )
        ink.extend(frame[80 + rim.round().astype(int) + 1, 320 + sign * valid])
        brows.extend(frame[80 + heights, 320 + sign * xs])
        evidence[name] = dict(
            contrast=round(float(score), 2),
            inkColumns=len(valid),
            visibleThicknessColumns=int(reliable.sum()),
            inferred=["obscured lid", "brow under hair", "unseen iris"],
        )
    book["eyeEvidence"] = evidence
    answers.update(
        liner=np.quantile(ink, 0.15, axis=0).round().astype(int).tolist(),
        browColor=np.median(brows, axis=0).round().astype(int).tolist(),
    )
    return answers
