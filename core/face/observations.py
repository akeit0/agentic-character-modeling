"""Orthographic curve contacts on a pre-existing, indexed surface.

A plane supporting the entire hull cuts across the ends of an incomplete
cheek trace. Intersect each *normal line* with the projected triangles
instead. Retain the material coordinates on the selected edge.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..mesh import unit
from ..reference import axes
from .contour import cameras


def intersect(before, current, faces, origin, R, points, normals, limit):
    xy = (current - origin) @ R[:2].T
    # Undirected edges. At an extreme of a piecewise linear surface the
    # projection must lie on an edge, including when an endpoint is a pole.
    raw = np.stack([faces, np.roll(faces, -1, axis=1)], -1).reshape(-1, 2)
    i, j = np.unique(np.sort(raw, 1), axis=0).T
    start = xy[i]
    delta = xy[j] - start
    result = []
    for t, (p, n) in enumerate(zip(points, normals, strict=True)):
        tangent = np.array([-n[1], n[0]])
        a = (start - p) @ tangent
        b = delta @ tangent
        active = np.flatnonzero((a * (a + b) <= 0) & (abs(b) > 1e-8))
        if not len(active):
            continue
        u = -a[active] / b[active]
        err = (p - start[active] - u[:, None] * delta[active]) @ n
        k = err.argmin()
        if abs(err[k]) > limit:
            continue
        l = active[k]
        pos = (1 - u[k]) * before[i[l]] + u[k] * before[j[l]]
        result.append((t, pos, n @ R[:2], err[k]))
    return result


def tangents(fit, frame, guides):
    for guide in guides:
        pupils = np.asarray(guide["pupils"])
        points = (np.asarray(guide["trace"]) - pupils.mean(0)) / guide["scale"]
        v = gaussian_filter1d(points, 2.8, axis=0, order=1)
        outward = unit(np.c_[-v[:, 1], v[:, 0]])
        origin = np.array([0, frame.eye[1], frame.optics["selected"]])
        p = fit.rest
        # A detached throat and the torso must never provide a jaw correspondence.
        f = fit.mesh.attrs["jawFaces"]
        mask = (p[:, 1] < frame.jaw + 0.04 * frame.crown) & (
            p[:, 2] > frame.nose - 0.74 * frame.crown - 0.55 * abs(p[:, 0])
        )
        f = f[mask[f].all(1)]
        spread = np.full((2, len(points)), np.nan)
        rows = []
        for k, angles in enumerate(cameras(frame, guide)):
            hits = intersect(
                p, fit.current, f, origin, axes(*angles), points, outward, 0.20 * frame.crown
            )
            for t, b, n, err in hits:
                spread[k, t] = err
                rows.append((t, b, n, err))
        if not rows:
            raise ValueError("No visible jaw correspondences")
        idx, b, n, err = map(np.array, zip(*rows, strict=True))
        # Use the same line once. Do not double its weight if the position
        # was inferred using both pupil spacing and nose setback.
        candidates = spread[:, idx]
        uncertain = np.nanmax(candidates, axis=0) - np.nanmin(candidates, axis=0)
        sample = frame.crown * 0.012
        strength = 4.2 / np.hypot(1, uncertain / (2 * sample))
        strength /= np.sqrt(np.isfinite(candidates).sum(0))
        strength *= np.sqrt(78 / len(points))
        fit.push(b, n, err, strength, "oblique")
