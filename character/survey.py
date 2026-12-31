"""Propose only paired, visible contours. Missing evidence stays missing."""

import numpy as np
from .design import plate


def suggest(image, book, recipe):
    data = np.array(plate(image, book), float)
    skin = np.array(recipe["colors"]["skin"])
    gap = (book["eyes"][2] - book["eyes"][0]) / book["scale"]
    w = np.clip(gap / 135, 0.65, 1.08)
    # Look outwards from the lower cheek. Both sides must independently
    # leave the skin colour near the same height.
    jaw = [[0, 418]]
    for x, prior in [
        [16, 415],
        [32, 407],
        [48, 400],
        [64, 390],
        [80, 377],
        [94, 359],
        [106, 340],
    ]:
        u = round(x * w)
        candidates = []
        for s in [-1, 1]:
            c = 320 + s * u
            col = data[:, c - 2 : c + 3].mean(1)
            dist = np.linalg.norm(col - skin, axis=1)
            y = np.arange(prior - 22, prior + 21) + 80
            score = dist[y + 2] - dist[y - 3]
            hit = y[score.argmax()]
            if max(score) > 14 and dist[hit - 4] < 55:
                candidates.append(hit - 80)
        if len(candidates) == 2 and abs(candidates[0] - candidates[1]) <= 11:
            z = round(np.mean(candidates))
            if z < jaw[-1][1]:
                jaw.append([u, z])
    front = outline(data)
    profile = {}
    if len(jaw) >= 4:
        profile["jaw"] = jaw
    if front is not None:
        shoulders = []
        for x in [84, 110, 132, 153, 172, 190]:
            ids = []
            for a in (320 - x, 320 + x):
                hits = np.flatnonzero(front[552:667, a])
                if len(hits) and hits[0] > 2:
                    ids.append(hits[0] + 472)
            if len(ids) == 2 and abs(ids[0] - ids[1]) < 13:
                shoulders.append([x, round(np.mean(ids))])
        if len(shoulders) >= 3:
            profile["shoulder"] = shoulders
    book["candidates"] = profile
    return profile


def outline(rgb):
    # Ignore artificial margins introduced when a tile ends in the drawing.
    good = (rgb != [236, 238, 244]).any(2)
    y, x = np.nonzero(good)
    if len(x) < 50:
        return None
    edge = x < x.min() + 6
    border = rgb[y[edge], x[edge]]
    bg = np.median(border, axis=0)
    if np.median(np.linalg.norm(border - bg, axis=1)) > 13:
        return None
    return (np.linalg.norm(rgb - bg, axis=2) > 27) & good


def silhouette(image, book, index, model_mask):
    """Independent external boundary check at native drawing registration.
    Omit clipped rows and the support plane. Do not align each part separately.
    """
    fg = outline(np.array(plate(image, book, index), float))
    if fg is None:
        return {}
    s = book["scale"]
    x = book["origin"][0] if index == 0 else image.width / (2 * book["views"])
    a = max(0, round(320 - x / s)) + 4
    b = min(640, round(320 + (image.width / book["views"] - x) / s)) - 4

    def spans(binary):
        return np.stack([binary.argmax(1), 639 - binary[:, ::-1].argmax(1)], axis=1)

    source = spans(fg)
    mesh = spans(model_mask)
    use = (
        (source[:, 0] > a)
        & (source[:, 1] < b)
        & (mesh[:, 0] > a)
        & (mesh[:, 1] < b)
        & (source[:, 1] - source[:, 0] > 25)
        & (mesh[:, 1] > mesh[:, 0])
    )
    diff = abs(mesh - source) * s
    result = {}
    for name, lo, hi in [
        ("crown", 0, 175),
        ("sides", 175, 334),
        ("ends", 334, 465),
        ("shoulders", 475, 651),
        ("trunk", 651, 805),
    ]:
        y = np.arange(len(use)) - 80
        ok = use & (y >= lo) & (y < hi)
        if ok.sum() < 20:
            continue
        result[name] = {
            "samples": int(ok.sum()),
            "meanPx": round(float(diff[ok].mean()), 2),
            "p95Px": round(float(np.quantile(diff[ok], 0.95)), 2),
        }
    return result
