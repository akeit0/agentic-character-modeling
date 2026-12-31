"""Measure the actual exported head, including intermediate expressions."""

import numpy as np


def decode(path):
    from core.asset import Asset
    from core.face.topology import restore
    from core.mesh import BASIS, Mesh, srgb

    asset = Asset(path)
    profile = asset.doc["extras"]["portrait"]
    parts = {}
    for entry in asset.doc["meshes"]:
        part = entry["primitives"][0]
        attr = part["attributes"]
        extras = entry.get("extras", {})
        p = asset.array(attr["POSITION"]) * BASIS / profile["scale"] + profile["origin"]
        f = asset.array(part["indices"]).reshape(-1, 3)
        uv = asset.array(attr["TEXCOORD_0"]) if "TEXCOORD_0" in attr else None
        pairs = extras.get("quadPairs", 0)
        morph = {
            k: asset.array(t["POSITION"]) * BASIS / profile["scale"]
            for k, t in zip(
                extras.get("targetNames", ()), part.get("targets", ()), strict=True
            )
        }
        rgb = None
        if entry["name"] == "Teeth" and "jawActing" in profile and "COLOR_0" in attr:
            rgb = srgb(asset.attribute(attr["COLOR_0"])[:, :3])
        parts[entry["name"]] = Mesh(
            p,
            f,
            rgb,
            morph,
            uv=uv,
            pairs=pairs,
            quads=restore(f[: 2 * pairs]) if pairs else None,
        )
    return parts, profile


def poses(skin, profile):
    from core.expressions import mix
    from core.face.corners import cosine
    from core.face.ocular import displaced
    from core.face.topology import corner_indices

    q = corner_indices(skin.quads)
    results = {}
    for mood in ["neutral", *profile["expressions"]]:
        for mouth in ["rest", *profile["speech"]]:
            for fraction in (0, 0.5, 1):
                w = mix(
                    profile,
                    {mood: 1},
                    {mouth: 1} if mouth != "rest" else {},
                    [fraction] * 2,
                    0,
                )
                pos, _ = displaced(skin, w)
                c = cosine(pos[q]).min(1)
                results[f"{mood}-{mouth}-{fraction}"] = int(np.sum(c <= 0))
    return results


def iris_margin(plate, offset, white, iris, cover):
    """Visible sclera above and below the middle of the tilted iris."""
    a, b = plate.xy.T[:2]
    gaps = []
    for col in np.unique(a[abs(a - offset) < 3]):
        clear = b[(a == col) & (np.minimum(white, iris) < cover)]
        dark = b[(a == col) & (iris < white) & (iris < cover)]
        if len(dark):
            gaps.append([dark.min() - clear.min(), clear.max() - dark.max()])
    return np.median(gaps, axis=0).round(3).tolist() if gaps else None


def eyes(path, m, profile):
    """Derive the actual rotation centres from the inverse bind matrices."""
    from core.asset import Asset
    from core.expressions import mix
    from core.face.ocular import Plate, displaced, tilt
    from core.mesh import BASIS

    asset = Asset(path)
    skin = asset.doc["skins"][0]
    joint = asset.array(skin["inverseBindMatrices"])[:, 12:15]
    pivots = {
        asset.doc["nodes"][j]["name"]: profile["origin"] - v * BASIS / profile["scale"]
        for j, v in zip(skin["joints"], joint, strict=True)
    }
    report = {}
    for side, sign in [("L", 1), ("R", -1)]:
        center = pivots["Eye" + side]
        iris = m["Iris" + side]
        white = m["Sclera"]
        points = white.p[white.p[:, 0] * sign > 0]
        radii = np.linalg.norm(points - center, axis=1)
        gaze = profile["gaze"][side]
        r = np.linalg.norm(iris.p[0] - center)
        socket = {
            "center": center,
            "forward": np.array(gaze["axis"]) * BASIS,
            "irisRadius": r,
        }
        plate = Plate(iris.p[0], 100, 90, 0.6)
        w = plate.depth([(white.p, white.f)])
        results = {}
        margins = {}
        for x, y in [
            (0, 0),
            (-1, 0),
            (1, 0),
            (0, 1),
            (0, -1),
            (-1, 0.6),
            (1, -1),
            (-0.82, 1),
            (0.82, 1),
        ]:
            weights = mix(profile, {}, {}, [0, 0], y, x)
            p = tilt(
                iris.p,
                socket,
                r * x * gaze["stroke"][0],
                -r * y * gaze["stroke"][1 if y > 0 else 2],
            )
            d = plate.depth([(p, iris.f)])
            for face in ("open", "laugh", "blink"):
                controls = (
                    weights
                    if face == "open"
                    else mix(profile, {face: 1}, {}, [int(face == "blink")] * 2, y, x)
                )
                z = plate.depth(
                    [displaced(m[k], controls) for k in ("Skin", "Kohl", "Lashes")]
                )
                results[f"{face}-{x}-{y}"] = int(((d < z) & (d < w)).sum())
                if face == "open":
                    margins[f"{x},{y}"] = iris_margin(
                        plate, p[0, 0] - iris.p[0, 0], w, d, z
                    )
        report[side] = {
            "whiteRadiusSpread": float(np.ptp(radii)),
            "pixels": results,
            "whiteMargins": margins,
        }
    return report


def bite(m, profile):
    """Test the delivered arches in expression keys and intermediate jaw turns."""
    from dataclasses import replace
    from itertools import combinations

    from core.expressions import jaw_correction
    from core.face.contact import crossings, edges
    from core.face.ocular import displaced
    from core.face.shapes import subset
    from tools.foundation.dentition import bite_levels, section_front

    center = np.asarray(profile["marks"]["mouth"])
    teeth = m["Teeth"]
    half = len(teeth.p) // 2
    incisor = max(teeth.p[:half, 2])
    inset = center[2] - incisor
    tip = max(m["Tongue"].p[:, 2])
    reach = abs(m["Contact"].p[0, 0] - center[0])
    h, front = bite_levels(teeth)
    skin = m["Skin"]
    size = np.ptp(teeth.p[:, 0])
    mask = np.max(abs(skin.p - center), axis=1) < 1.6 * size
    face = subset(skin, mask)
    targets = [face, m["Tongue"]]
    border = [edges(t.f) for t in targets]
    e = edges(teeth.f)

    def lengths(p):
        return np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)

    rest = lengths(teeth.p)
    jaw = profile["jaw"]
    keys = ["", *jaw["turns"]]
    samples = [{k: 1} for k in keys]
    samples.extend(
        {a: 1 - t, b: t} for a, b in combinations(keys, 2) for t in (0.25, 0.5, 0.75)
    )
    from .smile_path import intervals, sample_path

    times = {
        key: set(intervals(path)) for key, path in profile.get("lipPaths", {}).items()
    }
    if "oralAnatomy" in profile:
        for key in {"happy", "laugh"}.intersection(jaw["turns"]):
            times.setdefault(key, set()).update(i / 100 for i in range(1, 100))
    for key in sorted(times):
        samples.extend({key: t} for t in sorted(times[key] - {0.25, 0.5, 0.75}))
    faults = []
    maximum = 0.0
    cover = np.inf
    seating = {}
    if "jawActing" in profile:
        from .motion_review import incisor_seat, lip_arcs, lip_loop

        lower = lip_arcs(skin, lip_loop(skin))[1]
        station = lower[abs(skin.p[lower, 0] - center[0]).argmin()]
        radius = 0.5 * np.ptp(skin.p[lower, 0])
        minima = {}
        if teeth.rgb is not None:
            colors = np.rint(teeth.rgb).astype(int)
            a, b = np.split(colors, 2)
            seating["paletteMatched"] = bool(np.array_equal(a, b))
            seating["edgesRGB"] = [
                band[band.sum(axis=1).argmax()].tolist() for band in (a, b)
            ]
        else:
            seating["paletteMatched"] = False
    for weights in samples:
        weights[jaw["target"]] = jaw_correction(jaw, weights)
        sample_path(profile, weights)
        p, f = displaced(teeth, weights)
        maximum = max(maximum, np.max(abs(lengths(p) - rest)))
        if seating:
            lip = skin.p[station].copy()
            for name, w in weights.items():
                if name in skin.morph:
                    lip += w * skin.morph[name][station]
            seat = incisor_seat(m["Contact"], weights, p[half:], lip, center[0], radius)
            for key in ("baseBurial", "lipSetback"):
                value = seat[key]
                if value is None:
                    faults.append([weights, "MissingLowerSeat", 1])
                elif key not in minima or value < minima[key]["value"]:
                    minima[key] = dict(
                        value=value,
                        mm=value * profile["scale"] * 1000,
                        weights=weights.copy(),
                    )
            seating["minimum"] = minima
        posed = [displaced(target, weights) for target in targets]
        (a, _), (b, _) = crossings(*posed[1], *posed[0], border[1], border[0])
        if len(a) + len(b):
            faults.append([weights, "Tongue-Skin", len(a) + len(b)])
        for i, target in enumerate(targets):
            q, g = posed[i]
            if i == 0:
                cover = min(cover, min(section_front(replace(target, p=q), h) - front))
            (a, _), (b, _) = crossings(p, f, q, g, e, border[i])
            if len(a) + len(b):
                faults.append([weights, ("Skin", "Tongue")[i], len(a) + len(b)])
    return {
        "insetMm": float(inset * profile["scale"] * 1000),
        "insetRatio": float(inset / reach),
        "tongueInsetMm": float((center[2] - tip) * profile["scale"] * 1000),
        "tongueBehind": float((incisor - tip) / reach),
        "poses": len(samples),
        "cover": float(cover),
        "stretch": float(maximum),
        "hits": faults,
        **({"lowerSeat": seating} if seating else {}),
    }


def face_errors(result):
    errors = []
    for key, count in result["folds"].items():
        if count:
            errors.append(f"{key} reversed skin corners")
    if "bite" in result:
        jaw = result["bite"]
        if not 0.17 <= jaw["insetRatio"] <= 0.34:
            errors.append("Upper incisor setback")
        if not 0.4 <= jaw["tongueBehind"] <= 0.8:
            errors.append("Tongue setback")
        if jaw["cover"] <= 0 or jaw["hits"]:
            errors.append("Exposed teeth or oral intersection")
        if "lowerSeat" in jaw:
            seating = jaw["lowerSeat"]
            if not seating["paletteMatched"]:
                errors.append("Missing or inconsistent enamel colours")
            if any(a["value"] <= 0 for a in seating["minimum"].values()):
                errors.append("Lower incisor above mouth floor or outside lip")
        if jaw["stretch"] > 0.001:
            errors.append("Nonrigid dental arch")
    for side, record in result["eyes"].items():
        for gaze, gap in record.get("whiteMargins", {}).items():
            if gaze.endswith(",1") and (gap is None or gap[0] > 1.2):
                errors.append(f"{side} upper iris gap in {gaze}")
        if record["whiteRadiusSpread"] > 1.0e-3:
            errors.append(f"{side} displaced globe centre")
        pixels = record["pixels"]
        for key, value in pixels.items():
            if key.startswith("open"):
                if value < 0.55 * pixels["open-0-0"] or value == 0:
                    errors.append(f"{side} iris blocked in {key}")
            elif value:
                errors.append(f"{side} iris exposed in {key}")
    return errors
