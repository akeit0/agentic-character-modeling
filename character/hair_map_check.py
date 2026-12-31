"""Audit a single reference drawing. No assumptions about agreement across views."""

import argparse
import json
from pathlib import Path

import numpy as np

from .hair_map import outline, parse


def polyline(d, steps=96):
    commands = parse(d)
    p = np.array(commands[0][1])
    points = [p[None, :]]
    t = np.linspace(0, 1, steps + 1)[1:, None, None]
    for cmd, coords in commands[1:]:
        if cmd == "Z":
            points.append(points[0])
            continue
        controls = np.vstack((p, np.reshape(coords, (-1, 2))))
        p = controls[-1]
        if cmd == "L":
            points.append(p[None, :])
            continue
        curve = controls[None, :, :]
        while curve.shape[1] > 1:
            curve = (1 - t) * curve[:, :-1] + t * curve[:, 1:]
        points.append(curve[:, 0])
    return np.vstack(points)


def sample_rail(edges, chain, count):
    """Sample a connected, oriented visible bank by arc length, including its ends."""
    if type(count) is not int or count < 2 or not chain.split():
        raise ValueError("Supply a visible rail and at least two stations")
    pieces = []
    for ref in chain.split():
        key = ref.removeprefix("-")
        if key.startswith(("_", "~")) or key not in edges:
            raise ValueError(f"Not a visible rail: {key}")
        curve = polyline(edges[key])
        if ref.startswith("-"):
            curve = curve[::-1]
        if pieces and not np.array_equal(pieces[-1][-1], curve[0]):
            raise ValueError(f"Gap in rail before {ref}")
        pieces.append(curve)
    p = np.vstack(pieces)
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 2:
        raise ValueError("Empty rail")
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.column_stack(
        [np.interp(np.linspace(0, distance[-1], count), distance, axis) for axis in p.T]
    )


def crossings(paths):
    # Compare only overlapping bounding boxes. Shared ends are intentional.
    names, start, end = [], [], []
    for name, xy in paths.items():
        names.extend([name] * (len(xy) - 1))
        start.extend(xy[:-1])
        end.extend(xy[1:])
    a, b = np.array(start), np.array(end)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.argsort(lo[:, 0])
    active = []
    hits = []

    def cross(u, v):
        return u[0] * v[1] - u[1] * v[0]

    for i in order:
        active = [j for j in active if hi[j, 0] >= lo[i, 0]]
        for j in active:
            if hi[j, 1] < lo[i, 1] or hi[i, 1] < lo[j, 1]:
                continue
            u, v, delta = b[i] - a[i], b[j] - a[j], a[j] - a[i]
            denom = cross(u, v)
            if abs(denom) < 1e-10:
                continue
            x, y = cross(delta, v) / denom, cross(delta, u) / denom
            if 1e-7 < min(x, y) and max(x, y) < 1 - 1e-7:
                hits.append([names[i], names[j], (a[i] + x * u).round(2).tolist()])
        active.append(i)
    return hits


def coverage(curve, box):
    """Even-odd inclusion at source pixel centers inside one crop."""
    x, y, width, height = box
    pixels = np.zeros((height, width), dtype=bool)
    a, b = curve[:-1], curve[1:]
    for j in range(height):
        h = y + j + 0.5
        keep = (a[:, 1] > h) != (b[:, 1] > h)
        p = a[keep]
        d = b[keep] - p
        intersections = p[:, 0] + (h - p[:, 1]) * d[:, 0] / d[:, 1]
        columns = np.ceil(np.sort(intersections) - x - 0.5).astype(int)
        for lo, hi in columns.clip(0, width).reshape(-1, 2):
            pixels[j, lo:hi] = True
    return pixels


def audit(view):
    edges = view["edges"]
    box = view["box"]
    layers = np.zeros((box[3], box[2]), dtype=np.int32)
    for chains in view["faces"].values():
        region = np.zeros_like(layers, dtype=bool)
        for chain in [chains] if isinstance(chains, str) else chains:
            region |= coverage(polyline(outline(edges, chain)), box)
        layers += region
    for mask in view.get("masks", []):
        layers[coverage(polyline(mask), box)] = 0
    paths = {key: polyline(d) for key, d in edges.items()}
    paths.update(
        {f"detail.{i}": polyline(d) for i, d in enumerate(view.get("detail", []))}
    )
    errors = []
    for key, samples in view.get("samples", {}).items():
        if key.startswith(("_", "~")) or key not in edges:
            raise ValueError(f"Not an observed edge: {key}")
        curve = paths[key]
        vectors = np.diff(curve, axis=0)
        norm = np.maximum(1e-12, (vectors**2).sum(axis=1))
        for point in np.reshape(samples, (-1, 2)):
            offset = point - curve[:-1]
            t = ((offset * vectors).sum(axis=1) / norm).clip(0, 1)
            distances = np.linalg.norm(offset - t[:, None] * vectors, axis=1)
            errors.append((float(distances.min()), key, point.tolist()))
    return {
        "view": view["id"],
        "regions": len(view["faces"]),
        "overlappingPixels": int(np.count_nonzero(layers > 1)),
        "samples": len(errors),
        "meanPx": round(float(np.mean([e[0] for e in errors])), 3) if errors else None,
        "worstPxEdgeXY": max(errors, default=None),
        "crossings": crossings(paths),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--view", default="front")
    args = parser.parse_args()
    views = json.loads(args.source.read_bytes())["views"]
    view = next((v for v in views if v["id"] == args.view), None)
    if view is None:
        parser.error("Unknown view")
    report = audit(view)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["crossings"]:
        raise SystemExit(1)
