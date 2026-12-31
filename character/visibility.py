"""Check visible material against registered openings, solid areas and edges.

Rasterise the actual assembled scene. No contour of a hidden component
can count as visible evidence. Coordinates are in the original reference.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from core.face.silhouette import Surface
from core.face.skindisk import loops


def bands(rows):
    a = np.asarray(rows, float)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or len(a) < 2
        or not np.isfinite(a).all()
        or np.any(np.diff(a[:, 0]) <= 0)
        or (a[:, 1] > a[:, 2]).any()
    ):
        raise ValueError("Expected ordered scanlines [position, low, high]")
    return a.T


def expected(rows, x, y):
    h, a, b = bands(rows)
    return (
        (y >= h[0])
        & (y <= h[-1])
        & (x >= np.interp(y, h, a))
        & (x <= np.interp(y, h, b))
    )


def opening(rows, x, y, actual, tolerance):
    wanted = expected(rows, x, y)
    if not wanted.any():
        raise ValueError("No visible area in the registered opening")
    # Distinguish unexplained exposures from completely hidden landmarks.
    outside = actual & (distance_transform_edt(~wanted) > tolerance)
    missed = (
        wanted & (distance_transform_edt(~actual) > tolerance)
        if actual.any()
        else wanted
    )

    def extents(mask):
        return [int(y[mask].min()), int(y[mask].max())] if mask.any() else None

    return {
        "visible": int(actual.sum()),
        "expected": int(wanted.sum()),
        "forbidden": int(outside.sum()),
        "missing": int(missed.sum()),
        "interval": extents(actual),
        "target": extents(wanted),
    }


def pin_faces(part, anchors, pin):
    seeds = [q["vertices"][0] for q in anchors if q["pin"] == pin]
    if len(seeds) != 1:
        raise ValueError("Expected one anchor for " + pin)
    edges = part.f[:, [0, 1, 1, 2]].reshape(-1, 2)
    _, label = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), shape=(len(part.p),) * 2),
        directed=False,
    )
    return label[part.f[:, 0]] == label[seeds[0]]


def outline(x, y, mask, columns=False):
    if columns:
        x, y, mask = y.T, x.T, mask.T
    return [
        [int(b[0]), int(a[m].min()), int(a[m].max())]
        for a, b, m in zip(x, y, mask, strict=True)
        if m.any()
    ]


def scalp(parts, roots, domain):
    """Azimuth scans of the outermost hair surface, without toon shading."""
    scene = Surface([parts[k] for k in roots])
    out = {}
    for name, (lo, hi, left, right) in domain.items():
        if not (lo < hi and left < right <= left + 360):
            raise ValueError("Invalid scalp scan")
        a, y = np.meshgrid(
            np.deg2rad(np.arange(left, right, 0.25)), np.arange(lo, hi, 2.0)
        )
        n = np.column_stack((np.sin(a.ravel()), np.zeros(a.size), np.cos(a.ravel())))
        start = 500 * n
        start[:, 1] = y.ravel()
        r = 500 - scene.scene.run(
            start.astype("f"), (-n).astype("f"), query="DISTANCE"
        ).reshape(a.shape)
        bad = (r <= 0) | ~np.isfinite(r)
        r[bad] = np.nan
        # A sloping but smooth cap has no sudden jump in the tangent.
        # Work in both directions, excluding intervals with an actual hole.
        out[name] = {"holes": int(bad.sum())}
        for axis, key in enumerate(["meridian", "across"]):
            turns = np.abs(np.diff(r, n=2, axis=axis))
            if not np.isfinite(turns).any():
                raise ValueError("Unobserved scalp section " + name)
            i, j = np.unravel_index(np.nanargmax(turns), turns.shape)
            out[name][key] = {
                "peak": round(float(turns[i, j]), 4),
                "p95": round(float(np.nanpercentile(turns, 95)), 4),
                "start": [float(y[i, j]), round(float(np.rad2deg(a[i, j])), 2)],
            }
    return out


# Independent half-unit sampling. In-plane half chords are ~10 units.
# The horizontal index increases towards the ear on either side.
DIRECTIONS = {
    "near_horizontal": (0, 20),
    "near_vertical": (20, 0),
    "out_45": (14, 14),
    "in_45": (14, -14),
    "out_17": (6, 19),
    "in_17": (6, -19),
    "out_72": (19, 6),
    "in_72": (19, -6),
}


def chord_peak(z, x, y, dy, dx):
    """Measure the positive gap under a chord. Reject holes and empty windows."""
    if dx < 0:
        z, x, y = [q[:, ::-1] for q in (z, x, y)]
        dx = -dx
    start = z[: -2 * dy or None, : -2 * dx or None]
    end = z[2 * dy :, 2 * dx :]
    gap = (start + end) * 0.5 - z[dy : -dy or None, dx : -dx or None]
    valid = np.isfinite(gap)
    if not gap.size or valid.mean() < 0.8:
        raise ValueError("Incomplete cheek coverage")
    i, j = np.unravel_index(np.nanargmax(gap), gap.shape)
    pos = i + dy, j + dx
    return {
        "peak": round(max(0, float(gap[i, j])), 4),
        "samples": int(valid.sum()),
        "at": [float(x[pos]), float(y[pos])],
    }


def cheek_depth(skin, mouth):
    """Keep the old +7 test, and sample the upper strip and obliques independently."""
    p = skin.p
    scene = Surface([skin])
    result = {}
    for label, sign in [("left", -1), ("right", 1)]:
        rings = [p[q] for q in loops(skin.f) if (p[q, 0] * sign > 0).all()]
        if len(rings) != 1:
            raise ValueError("Missing eye boundary for " + label)
        eye = rings[0]
        low, high = sorted(abs(np.array([eye[:, 0].min(), eye[:, 0].max()])))
        x, y = np.meshgrid(
            sign * np.arange(np.ceil(low - 5), np.floor(high - 4), 0.5),
            np.arange(np.ceil(eye[:, 1].max() + 3), np.floor(mouth), 0.5),
        )
        z = scene.hit(x, y)
        measures = {name: chord_peak(z, x, y, *d) for name, d in DIRECTIONS.items()}
        old = [q[8::2, ::2] for q in (z, x, y)]
        measures["horizontal"] = chord_peak(*old, 0, 10)
        measures["vertical"] = chord_peak(*old, 10, 0)
        result[label] = measures
    return result


def side_iris(parts, view):
    """Probe only clearly visible iris pixels. Never move the eye to fit a hidden ray."""
    xy = np.asarray(view["irisVisible"], float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected visible iris samples in the profile drawing")
    sx, sy = view["pxPerUnit"]
    x, y = ((xy - view["origin"]) / [abs(sx), sy]).T
    yaw = 90 if sx < 0 else -90
    face = {"Skin", "Sclera", "Lashes", "Kohl", "Brows", "Fold", "IrisL", "IrisR", "Ears"}
    names = [k for k in parts if not k.startswith("Overhang")]

    def owners(keys):
        surface = Surface([parts[k] for k in keys])
        ids = surface.scene.run(*surface.rays(x, y, yaw), output=1)["geomID"]
        return [keys[i] if 0 <= i < len(keys) else "background" for i in ids]

    bare = owners([k for k in names if k in face])
    assembled = owners(names)
    missing = []
    for point, a, b in zip(xy.tolist(), bare, assembled, strict=True):
        if b not in ("IrisL", "IrisR"):
            missing.append({"xy": point, "face": a, "assembled": b})
    return {"tested": len(xy), "missing": missing}


def measure(parts, rig, spec):
    scale = spec["scale"]
    origin = np.asarray(spec["origin"])
    tol = spec.get("edgeTolerancePx", 2)
    names = [k for k in parts if not k.startswith("Overhang")]
    scene = Surface([parts[name] for name in names])

    def sample(x, y, part, faces=None):
        hit = scene.scene.run(
            *scene.rays((x - origin[0]) / scale, (y - origin[1]) / scale), output=1
        )
        mask = hit["geomID"] == names.index(part)
        if faces is not None:
            mask[mask] = faces[hit["primID"][mask]]
        return mask.reshape(x.shape)

    results = {}
    traces = {}
    flags = []
    stats = {}
    if "ears" in spec:
        for label, sign in [("left", -1), ("right", 1)]:
            rows = spec["ears"][label]["bands"]
            p = parts["Ears"].p
            uv = p[p[:, 0] * sign > 0, :2] * scale + origin
            h, l, u = bands(rows)
            bounds = np.vstack([uv, np.c_[l, h], np.c_[u, h]])
            x, y = np.meshgrid(
                *(
                    np.arange(np.floor(a) - 3, np.ceil(b) + 4, dtype=int)
                    for a, b in zip(bounds.min(0), bounds.max(0))
                )
            )
            mask = sample(x, y, "Ears")
            key = label + "Ear"
            traces[key] = outline(x, y, mask)
            info = results[key] = opening(rows, x, y, mask, tol)
            for metric in ["forbidden", "missing"]:
                stats[key + metric.capitalize() + "Area"] = info[metric]
                if info[metric]:
                    flags.append(key + "." + metric)
    if "fringe" in spec:
        h, a, b = bands(spec["fringe"])
        x, y = np.meshgrid(np.arange(min(a), max(b) + 1), np.arange(h[0], h[-1] + 1))
        inside = expected(spec["fringe"], x, y)
        holes = inside & sample(x, y, "Skin")
        traces["fringe"] = outline(x, y, holes)
        stats["fringeExposedArea"] = int(holes.sum())
        if holes.any():
            flags.append("fringe.skin")
    if "sideFringe" in spec:
        h, outer, inner = bands(spec["sideFringe"])
        # Sample the registered side view, including the skin. A missing
        # foreground ray exposes the background through the fringe.
        z = np.arange(outer.min(), inner.max() + 0.25, 0.25)
        miss = ~np.isfinite(scene.hit(-z[None, :], h[:, None], 90))
        count = np.sum(miss & (z >= outer[:, None]) & (z <= inner[:, None]), axis=1)
        stats["sideFringeHoleCount"] = int(count.sum())
        results["sideFringe"] = count.tolist()
        if count.any():
            flags.append("sideFringe.background")
    if "choker" in spec:
        band = spec["choker"]
        name = band["part"]
        part = parts[name]
        faces = pin_faces(part, rig["mounts"][name], band["pin"])
        v = part.p[part.f[faces].ravel(), 1] * scale + origin[1]
        xx, top, bottom = bands(band["bands"])
        x, y = np.meshgrid(
            np.unique(np.r_[np.arange(xx[0], xx[-1] + 1), xx]),
            np.arange(np.floor(v.min()) - 1, np.ceil(v.max()) + 2),
        )
        mask = sample(x, y, name, faces)
        traces["choker"] = outline(x, y, mask, True)
        observed = mask[:, np.searchsorted(x[0], xx)]
        live = observed.any(0)
        stats["chokerAbsentCount"] = int((~live).sum())
        if not live.all():
            flags.append("choker.missing")
        for k, edge, actual in [
            ("Top", top, y[0, 0] + observed.argmax(0)),
            ("Bottom", bottom, y[-1, 0] - observed[::-1].argmax(0)),
        ]:
            err = np.where(live, actual - edge, 0)
            results["choker" + k] = [
                float(q) if ok else None for q, ok in zip(err, live)
            ]
            if live.all():
                stats["choker" + k + "Px"] = err.tolist()
            if np.max(abs(err)) > tol:
                flags.append("choker." + k)
    if spec.get("scalp"):
        roots = rig["roots"]
        results["scalp"] = scalp(parts, roots, spec["scalp"])
        for name, item in results["scalp"].items():
            stats[name + "HairHoleCount"] = item["holes"]
            if item["holes"]:
                flags.append(name + ".holes")
            for k in ["meridian", "across"]:
                stats[name + "Hair" + k.capitalize() + "Step"] = item[k]["peak"]
                if "maxHairStep" in spec and item[k]["peak"] > spec["maxHairStep"]:
                    flags.append(name + "." + k)
    if "noseSections" in spec:
        from .face_sections import sections

        results["noseSections"] = sections(parts["Skin"])
        outside = check_sections(results["noseSections"], spec["noseSections"])
        stats["noseSectionOutsideCount"] = len(outside)
        flags.extend(outside)
    if "volume" in spec:
        from .volume import measure_volume

        results["volume"], metrics = measure_volume(parts["Skin"], spec["volume"])
        stats.update(metrics)
        for key in ("fit", "check"):
            row = results["volume"][key]
            if (
                max(abs(row["peak"] - row["goal"]), metrics[key + "CheekArcErrorPx"])
                > spec["volume"]["tolerancePx"]
            ):
                flags.append("volume." + key)
    if "cheek" in spec:
        results["cheek"] = cheek_depth(parts["Skin"], rig["marks"]["mouth"][1])
        for side, values in results["cheek"].items():
            for axis, v in values.items():
                stats[side + "Cheek" + axis.capitalize() + "Dip"] = v["peak"]
                if v["peak"] > spec["cheek"]["maxDip"]:
                    flags.append(side + "." + axis)
    return {"observed": results, "metrics": stats, "review": flags, "traces": traces}


def check_sections(cut, guide):
    """Separate a character-specific style prior from observed profile pixels."""
    bands = guide.get("fallAt6", {})
    if not bands or not str(guide.get("source", "")).strip():
        raise ValueError("A nose section check needs bands and a reason")
    rows = {
        str(offset): np.asarray(row)
        for offset, row in zip(cut["offset"], cut["drop"], strict=True)
    }
    flags = []
    for offset, (lo, hi) in bands.items():
        if offset not in rows or not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
            raise ValueError("Invalid nose section band")
        for label, x in (("left", -6), ("right", 6)):
            actual = rows[offset][cut["x"].index(x)]
            if not lo <= actual <= hi:
                flags.append(f"nose.{label}.{offset}")
    return flags
