"""Identify what the design cannot explain before material or topology choices."""

from collections import defaultdict

from tools.foundation.preflight import record


def jaw_candidates(image, book, stations):
    """Expose competing ink lines at sparse outer jaw stations. Do not pick one."""
    import numpy as np
    from scipy.signal import find_peaks

    points = np.asarray(stations, float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not len(points)
        or not np.isfinite(points).all()
    ):
        return []
    x0, y0 = book["origin"]
    s = book["scale"]
    gray = np.asarray(image.convert("L"))[:, : round(image.width / book["views"])]
    rows = []
    for u, v in points:
        y = round(y0 + s * v)
        if u < 0.7 * points[:, 0].max() or not 0 <= y < len(gray):
            continue
        peaks, props = find_peaks(
            -gray[y].astype(float), distance=max(1, 4 * s), prominence=25
        )
        for sign in (-1, 1):
            x = x0 + sign * s * u
            near = (abs(peaks - x) <= 24 * s) & ((peaks - x0) * sign > 0)
            rows.append(
                {
                    "station": [float(u), float(v)],
                    "pixel": [round(float(x), 2), y],
                    "inkX": peaks[near].tolist(),
                    "contrast": props["prominences"][near].tolist(),
                }
            )
    return rows


def prepare(design, book, folder, supplied, image=None):
    risks = defaultdict(list)
    arcs = design.get("silhouettes", {})
    eyes = design.get("eyes") or {}
    prop = design.get("proportions", {})
    if not supplied:
        risks["front"].append(
            "Treat automatic traces as candidates. Check lines, branches and gaps in the drawing before reading generator fields."
        )
    if book["views"] == 1 and not design.get("projection", {}).get("profile"):
        risks["camera"].append(
            "Front view only. Separate documented depth and rear surfaces from estimates. No independent angle check."
        )
    if book["defaults"]:
        risks["base"].append(
            "Fallback on extraction. Check whether it survives overrides. " + ", ".join(book["defaults"])
        )
    if "jaw" in arcs and not arcs["jaw"].get("continuation"):
        risks["outline"].append(
            "Does the highest cheek sample lie on the skin? Exclude hair and ears. Continue the hidden upper cheek tangent into the base temple."
        )
    if not design.get("projection", {}).get("profile"):
        risks["camera"].append(
            "No side view registered. Depth order of nose, irises, lashes and accessories is unverified."
        )
    if "jaw" not in arcs:
        risks["outline"].append("No continuous cheek-to-chin trace. Intervals between landmarks are unchecked.")
        if image is not None and "jaw" in prop:
            rows = jaw_candidates(image, book, prop["jaw"])
            book["jawCandidates"] = rows
            for row in rows:
                if len(row["inkX"]) > 1:
                    risks["outline"].append(
                        f"Multiple dark lines near the projected chin at {row['pixel']}, X={row['inkX']}. Separate ear, hair and cheek by tracing above and below."
                    )
    for side in ("left", "right"):
        if side not in arcs:
            risks["body"].append(side + "  has no continuous shoulder-to-upper-arm trace.")
        missing = [
            k
            for k in ("lid", "ink", "lowerInk", "corner", "fibres", "iris", "brow")
            if k not in eyes.get(side, {})
        ]
        if missing:
            risks["eyes"].append(side + "  presence and occlusion check " + ", ".join(missing))
    if eyes and "nose" not in prop:
        risks["surface"].append(
            "No profile landmarks. Keep base vertex depth. Front adjustments change slopes, so check normals from below the opening to the mouth."
        )
    if design.get("face", {}).get("depthFairing"):
        risks["surface"].append(
            "Legacy depthFairing disabled. Compare a single deformation from the base."
        )
    if "nose" in prop:
        risks["surface"].append(
            "Frontmost profile point specified. It may differ from the midline nose. Track depth beside the nose and under the sockets separately."
        )
    if "chest" in prop:
        risks["surface"].append(
            "Frontmost chest point specified. Check thickness at the armpit and chest center and inspect the arm boundary."
        )
    if {"left", "right"} & arcs.keys() and "shoulder" not in prop:
        risks["body"].append(
            "Outer shoulder and upper arm leave the neck-to-strap region unconstrained. Measure inner heights and flag occlusion."
        )
    if "armTurn" in prop:
        risks["body"].append(
            "Arms rotate. Compare potential armpit and hand-to-hip intersections with the base. Check surfaces under clothing."
        )
    if "seal" not in design.get("face", {}):
        risks["mouth"].append(
            "A base smile may persist. Measure signed offsets and width at the center and ends. Check lip contact and visible dark lines separately."
        )
    hair = design.get("hair") or {}
    checks = design.get("projection", {}).get("visibility", {})
    probes = design.get("frontReview", {}).get("probes", {})
    if "ears" not in checks:
        risks["ears"].append(
            "Exposure and occlusion missing on both sides. Distinguish absent, hidden and partly visible ears."
        )
    if hair and not checks.get("scalp"):
        risks["hair"].append(
            "No continuous pre-branch region defined. Distinguish surface steps, highlights and exposed scalp at the fringe and back."
        )
    if eyes and not probes.get("stripes"):
        risks["eyes"].append(
            "Zoom in between lines at both eye corners. Check independent branches, creases and shadows against the main stroke."
        )
    if design.get("parts") and not probes.get("connections"):
        risks["attachments"].append(
            "No joint checks registered. Distinguish projected crossings, touching ends and intended holes."
        )
    if "jaw" in arcs and not probes.get("cheekLevels"):
        risks["surface"].append(
            "Under-chin checks omit the region from under the eye to the mouth corner. Register an oblique cheek segment."
        )
    if not any(t.get("view") == "front" for t in hair.get("trace", [])):
        risks["hair"].append(
            "Check front lock boundaries against the drawing. Mark as out of scope if omitting hair."
        )
    if design.get("parts"):
        risks["attachments"].append(
            "Parts present. Matching points or bands alone cannot verify joints, rear surfaces or moving contacts."
        )
    width, height = book["size"]
    result = record(
        folder,
        book["sha256"],
        design["camera"],
        (round(width / book["views"]), height),
        risks,
        design.get("frontReview"),
    )
    print(folder / "preflight.md", flush=True)
    return result
