"""Estimate broad self-shadow regions in the hair's own combed coordinates."""

import itertools

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..face.silhouette import Surface
from ..mesh import smooth, unit
from ..reference import load_book, source


def observations(surface, mesh, view, polygon, rgb, colors):
    # Reject highlights, ink and stray material colours. Only a binary
    # class enters the fit. No pixel colours are projected onto the model.
    mask = Image.new("L", (rgb.shape[1], rgb.shape[0]))
    ImageDraw.Draw(mask).polygon(np.asarray(polygon).ravel().tolist(), fill=1)
    y, x = np.where(np.asarray(mask))
    light, dark = np.asarray(colors, float)
    v = dark - light
    vv = float(v @ v)
    if not vv > 0:
        raise ValueError("Distinct hair tones required")
    r = rgb[y, x] - light
    alpha = r @ v / vv
    keep = (
        (alpha >= -0.41)
        & (alpha <= 1.56)
        & (np.linalg.norm(r - alpha[:, None] * v, axis=1) < 0.37 * np.sqrt(vv))
    )
    xy = (np.c_[x[keep], y[keep]] + 0.5 - view["origin"]) / view["scale"]
    if not len(xy):
        return np.empty((0, 4))
    rays = surface.rays(*xy.T, view["yaw"])
    hit = surface.scene.run(*rays, output=1)
    found = hit["primID"] >= 0
    incidence = np.zeros(len(found))
    incidence[found] = abs(unit(hit["Ng"][found]) @ rays[1][0])
    ok = incidence > 0.3
    f = mesh.f[hit["primID"][ok]]
    a, b = hit["u"][ok], hit["v"][ok]
    uv = np.einsum("ntc,nt->nc", mesh.uv[f], np.c_[1 - a - b, a, b])
    return np.c_[uv[:, 0], abs(uv[:, 1]), (alpha[keep][ok] >= 0.5), incidence[ok]]


def density(mesh, root, spec):
    book = load_book(root)
    rgb = source(root, book)
    scene = Surface([mesh])
    panels = {}
    for name, region in spec["comb"].items():
        view = book["views"][name]
        if view["role"] != "fit":
            raise ValueError("Do not fit a check camera")
        d = observations(scene, mesh, view, region, rgb, spec["tones"])
        if not len(d):
            raise ValueError(f"No tone evidence in {name}")
        panels[name] = d
    field = boundaries(np.concatenate(list(panels.values())), len(spec["shape"]))
    report = {}
    for name, data in panels.items():
        a, b, tone, w = data.T
        predicted = evaluate(field, a, b) > 0.5
        report[name] = {
            "samples": len(a),
            "observed": float(np.average(tone, weights=w)),
            "error": float(np.average(predicted != tone, weights=w)),
        }
    return field, report


def boundaries(data, bands, stations=24, levels=25, gamma=0.52):
    """Two tapered shadows on each lock, running into the tie.

    Solve for a lit interval. Both endpoints can slide laterally. Include
    the fully shaded and unshaded cases in the same optimisation.
    """
    u, t, shadow, w = data.T
    q = np.clip(u * bands, 0, bands - 1e-8)
    idx = q.astype(int)
    dist = q - idx
    space = np.linspace(0, 1, levels)
    step = space[:, None] - space[None, :]
    penalty = np.where(step > 0.000001, np.inf, gamma * step**2)
    output = []
    for i in range(bands):
        take = i == idx
        light = np.histogram2d(
            t[take],
            dist[take],
            bins=(stations, levels - 1),
            range=((0, 1), (0, 1)),
            weights=(w * (1 - 2 * shadow))[take],
        )[0]
        # Negative cost for more supporting votes within [left,right].
        sumlit = np.pad(np.cumsum(light, axis=1), ((0, 0), (1, 0)))
        cost = (sumlit[:, :, None] - sumlit[:, None, :]) / max(1.0, w[take].sum() / stations)
        cost[:, step > 0] = np.inf
        start = (np.arange(stations) + 0.5) / stations
        size = (1.0 - smooth(0.73, 1.0, start)) * (1.0 - smooth(0.76, 1.0, (i + 0.5) / bands))
        cost += 0.024 * (step + size[:, None, None]) ** 2
        links = []
        ids = np.arange(levels)
        for a, b in itertools.pairwise(cost):
            # Separable transitions across the two ends.
            first = a[None, :, :] + penalty.T[:, :, None]
            second = first.min(1)[:, None, :] + penalty[None, :, :]
            right = second.argmin(2)
            left = first.argmin(1)[ids[:, None], right]
            links.append((left, right))
            b += second.min(2)
        choice = [np.unravel_index(cost[-1].argmin(), cost[-1].shape)]
        for l0, r0 in reversed(links):
            choice.append((l0[choice[-1]], r0[choice[-1]]))
        output.append(gaussian_filter1d(space[choice[::-1]], 1.18, axis=0, mode="nearest"))
    return np.array(output)


def evaluate(field, u, t):
    q = np.clip(u * len(field), 0, len(field) - 1.0e-7)
    idx = q.astype(int)
    n = field.shape[1]
    f = PchipInterpolator((np.arange(n) + 0.5) / n, field, axis=1)
    time = np.clip(t, 0.5 / n, 1.0 - 0.5 / n)
    table = f(np.linspace(0, 1, 512).clip(0.5 / n, 1.0 - 0.5 / n))
    lo, hi = np.moveaxis(table[idx, np.rint(time * 511).astype(int)], -1, 0)
    d = q - idx
    return smooth(-0.02, 0.02, np.maximum(lo - d, d - hi))
