"""Bake strand partings in the moving coordinates of each actual lock."""

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from core.mesh import smooth


def traced(part, points, spec, v):
    # At each measured height intersect the front bank of this lock,
    # keeping its material coordinate even when another strand hides it.
    xy = (np.asarray(points, float) - spec["origin"]) / spec["scale"]
    if len(xy) < 3 or not np.all(np.diff(xy[:, 1]) > 0):
        raise ValueError("Trace a parting from the crown towards the tip")
    y0 = part.p[:, 1].min()
    height = np.ptp(part.p[:, 1])
    samples = (xy[:, 1] - y0) / height
    x = PchipInterpolator(samples, xy[:, 0])(v.clip(samples[0], samples[-1]))
    # grow() stores the outer bank first. Its root and each tip are
    # shared poles. At a fork, select the closest samples on that bank.
    poles = np.count_nonzero((part.uv[:, 1] == 0) | (part.uv[:, 1] == 1))
    co = part.p[: (len(part.p) + poles) // 2]
    uv = part.uv[: len(co)]
    lookup = cKDTree(co[:, :2])
    dist, ix = lookup.query(np.c_[x, y0 + height * v], k=6)
    weight = np.exp(-0.28 * (dist**2 - dist[:, :1] ** 2))
    u = (weight * uv[ix, 0]).sum(1) / weight.sum(1)
    visible = (
        smooth(9, 2, dist[:, 0])
        * smooth(samples[0], samples[0] + 0.055, v)
        * smooth(samples[-1], samples[-1] - 0.075, v)
    )
    if "fanEdges" in spec:
        # The root can rise before descending. Transfer the observations
        # into length coordinates on the lock, not projected image height.
        length = (weight * uv[ix, 1]).sum(1) / weight.sum(1)
        order = np.argsort(length)
        u = np.interp(v, length[order], u[order])
        visible = np.interp(v, length[order], visible[order], left=0, right=0)
    # A trace only identifies a lock over its visible span. Continue
    # the root along the material rather than crossing neighbouring locks
    # to reach an occluded image point.
    if visible.max() < 0.05:
        raise ValueError("No part of this line is on its recorded lock")
    mid = np.average(v, weights=visible)
    slope = np.sum(visible * (v - mid) * (u - np.average(u, weights=visible))) / np.sum(
        visible * (v - mid) ** 2
    )
    path = np.average(u, weights=visible) + np.clip(slope, -0.46, 0.46) * (v - mid)
    path = 0.9 * path + 0.1 * gaussian_filter1d(u, 0.10 * len(v))
    return path.clip(0.015, 0.985), gaussian_filter1d(visible, 0.025 * len(v))


def parting(part, spec, u, v):
    """Locate a transverse parting on the measured crown of the ribbon."""
    arc = spec["parting"]
    line = np.asarray(arc["line"], float)
    width = arc["width"]
    # Before the forks, consecutive stations share one transverse grid.
    # Read the true front vertices, including changes in root depth.
    stop = np.flatnonzero(np.diff(part.uv[1:, 0]) < 0)[0] + 1
    limit = (line[:, 1].max() + 4 * width - spec["origin"][1]) / spec["scale"]
    above = np.flatnonzero(part.p[1:, 1] > limit)
    if not above.size:
        raise ValueError("Crown trace must end above the first fork")
    count = above[0] // stop + 1
    co = part.p[1 : 1 + count * stop].reshape(count, stop, 3)
    grid = part.uv[1 : 1 + count * stop].reshape(count, stop, 2)
    x_rows = np.array(
        [np.interp(u[0], g[:, 0], p[:, 0]) for g, p in zip(grid, co, strict=True)]
    )
    x = (
        interp1d(grid[:, 0, 1], x_rows, axis=0, bounds_error=False, fill_value=0)(v)
        * spec["scale"]
        + spec["origin"][0]
    )
    # Restrict the root shading to the measured stations. Below them
    # the lengthwise strokes must stay visible through the fringe.
    y = (
        np.interp(v[:, None], grid[:, 0, 1], co[:, 0, 1]) * spec["scale"]
        + spec["origin"][1]
    )
    active = (v[:, None] >= grid[0, 0, 1]) & (v[:, None] <= grid[-1, 0, 1])
    centre = PchipInterpolator(*line.T)(x.clip(*line[[0, -1], 0]))
    dist = (y - centre) / width
    ends = active * smooth(0, 54, np.minimum(x - line[0, 0], line[-1, 0] - x))
    # Split above the fringe. Fine parallel ridges follow the sweep
    # outwards on both sides of the apex.
    mid = line[len(line) // 2, 0]
    side = np.abs(x - mid)
    spread = smooth(0, 21, side)
    d = dist / (0.36 + 0.64 * spread)
    crest = 0.55 * np.exp(-((d / 1.29) ** 2)) + 0.42 * np.exp(
        -(((d - 1.05) / 0.34) ** 2)
    )
    ridge = 0.14 * np.exp(-(((d + 1.54) / 0.33) ** 2)) + 0.12 * np.exp(
        -(((d + 2.45) / 0.41) ** 2)
    )
    return arc["depth"] * ends * (crest + ridge), ends * (1 - smooth(-0.5, 1.5, d))


def tint(part, root, spec, cols, rows, nape):
    v = (np.arange(rows) + 0.5) / rows
    u = (np.arange(cols) + 0.5)[None, :] / cols
    # Fine fibres follow the same fan as the broad valleys. Not a screen
    # effect: foreshortening and occlusion come from projecting the sheets.
    fall = smooth(0.02, 0.15, v) * smooth(1.0, 0.90, v)
    edge = np.minimum(u, 1 - u)
    valley = (
        0.61 * np.exp(-((edge / 0.015) ** 2)) + 0.39 * np.exp(-((edge / 0.095) ** 2))
    ) * spec["edge"]
    shade = valley * fall[:, None]
    for index, strength, points in spec["guides"]:
        if root != index:
            continue
        path, visible = traced(part, points, spec, v)
        d = u - path[:, None]
        mark = 0.77 * np.exp(-((d / 0.012) ** 2)) + 0.23 * np.exp(-((d / 0.044) ** 2))
        shade = np.maximum(shade, mark * strength * 1.42 * visible[:, None])
    grain = np.zeros_like(shade)
    for j in range(1, 12):
        seed = root * 1.62 + j * 4.15
        turn = np.sin(seed) * 0.019
        s = j / 12 + turn + 0.032 * (v - 0.5) * np.cos(seed)
        reach = np.sin(np.pi * np.clip((v - 0.11 * np.sin(seed * 2)) * 1.05, 0, 1)) ** 2
        grain += (
            np.exp(-(((u - s[:, None]) / (0.006 + 0.009 * np.cos(seed) ** 2)) ** 2))
            * reach[:, None]
        )
    shade += spec["grain"] * grain
    arc = spec.get("parting", {})
    if "fanEdges" in spec and not nape:
        left, right = spec["fanEdges"]
        fall = smooth(0, 0.008, v) * smooth(0.42, 0.10, v)
        shade += valley * fall[:, None] * 0.56
        if root in (left, right - 1, (left - 1) % spec["count"], right):
            edge = u if root in (left, right) else 1 - u
            shade += (
                spec.get("rootShadow", 0)
                * np.exp(-((edge / 0.155) ** 2))
                * fall[:, None]
            )
    elif root in arc.get("roots", []):
        split, cover = parting(part, spec, u, v)
        shade = np.maximum(shade * (1 - 0.94 * cover), split)
    if nape:
        shade *= 0.58
    return np.clip((1 - shade[:, :, None] * [1.0, 1.13, 0.79]) * 255, 0, 255).astype(
        "uint8"
    )


def atlas(model, groups, layout, spec):
    rows = 768
    regular = 128
    slim = 20
    pad = 4
    images = []
    for name, group in groups.items():
        for mesh, record in zip(group, layout[name], strict=True):
            inner = name == "Nape"
            width = slim if inner else regular
            strip = tint(mesh, record["index"], spec, width, rows, inner)
            images.append(
                (mesh, np.pad(strip, ((0, 0), (pad, pad), (0, 0)), mode="edge"))
            )
    total = sum(img.shape[1] for _, img in images)
    cursor = 0
    for part, img in images:
        part.uv[:, 0] = (
            cursor + pad + part.uv[:, 0] * (img.shape[1] - 2 * pad)
        ) / total
        cursor += img.shape[1]
    model.images["Partings"] = np.concatenate([img for _, img in images], axis=1)
