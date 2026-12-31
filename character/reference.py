"""Extract an editable recipe from a frontal portrait or equally spaced turn sheet."""

import hashlib
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tools.foundation.flow_reference import traces


def locate(rgb, w):
    h = min(len(rgb), int(w * 1.85))
    gray = rgb[:h, :w].mean(2)
    pairs = []
    for level in (112, 137, 86, 155):
        stats = cv2.connectedComponentsWithStats((gray < level).astype("B"))[2][1:]
        features = [
            (x + dx / 2, y + 0.65 * dy, dx, dy, a)
            for x, y, dx, dy, a in stats
            if 0.036 * w < dx < 0.24 * w
            and 0.018 * w < dy < 0.18 * w
            and 0.9 < dx / dy < 6
            and 0.09 * w < y < 0.9 * h
            and 0.16 * w < x + dx * 0.5 < 0.84 * w
            and a > 0.0008 * w * w
        ]
        for x, y, b, d, a in features:
            for u, v, c, e, t in features:
                gap = u - x
                if (
                    0.14 * w < gap < 0.48 * w
                    and abs(y - v) < gap * 0.12
                    and 0.23 < b / gap < 0.74
                ):
                    rank = (
                        abs(x + u - w) / w
                        + abs(y - v) * 5 / gap
                        + abs(b - c) / b
                        + abs(d - e) / d * 0.5
                        + abs(b / gap - 0.5)
                        - 2 * (a + t) / gap**2
                    )
                    pairs.append((rank, [x, y, u, v]))
    if not pairs:
        raise ValueError(
            "Could not identify both eyes. Set --eyes x1 y1 x2 y2 in source pixels."
        )
    return min(pairs)[1]


def extract(path, dest, args):
    design = getattr(args, "design", None)
    controls = json.loads(design.read_text(encoding="utf-8-sig")) if design else {}
    for key in ("crop", "views", "back", "eyes", "chin"):
        val = controls.get("camera", {}).get(key)
        current = getattr(args, key)
        if val is not None:
            if current is not None and current != val:
                raise ValueError(
                    f"Different {key} calibration. Run survey again for this crop."
                )
            setattr(args, key, val)
    if args.views is None:
        args.views = 1
    if args.views < 1 or args.back == 0:
        raise ValueError("Use positive view count and separate back tile")
    source = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    if args.crop:
        x0, y0, x1, y1 = args.crop
        if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
            raise ValueError("Crop outside reference")
        source = source.crop(args.crop)
    canvas = Image.new("RGB", source.size, "white")
    canvas.paste(source, mask=source.getchannel("A"))
    rgb = np.asarray(canvas)
    width, h = canvas.size
    w = width / args.views
    if w < 60 or h < 60:
        raise ValueError("Need at least 60 pixels per view")
    l, y0, r, y1 = args.eyes or locate(rgb, round(w))
    gap, x, y = r - l, (r + l) / 2, (y0 + y1) / 2
    if not (0 < l < r < w and gap > 8 and 0 < y < h):
        raise ValueError("Invalid eye anchors")

    def patch(cx, cy, rx, ry):
        data = rgb[
            max(0, round(cy - ry)) : min(h, round(cy + ry) + 1),
            max(0, round(cx - rx)) : min(width, round(cx + rx) + 1),
        ]
        if data.size == 0:
            raise ValueError("Crop around the face including forehead and chin")
        return data.reshape(-1, 3).astype(float)

    def median(data):
        return np.rint(np.median(data, axis=0)).astype(int).tolist()

    skin = median(patch(x, y + 0.34 * gap, 0.27 * gap, 0.1 * gap))
    center = rgb[:, round(x - 0.072 * gap) : round(x + 0.072 * gap) + 1].mean(1)
    diff = np.linalg.norm(center - skin, axis=1)
    rows = np.arange(h)
    edge = np.flatnonzero(
        (rows > y + 0.7 * gap) & (rows < y + 1.36 * gap) & (diff > 43)
    )
    chin = args.chin or (float(edge[0]) if len(edge) else y + 0.96 * gap)
    if chin - y < 7 or chin > h:
        raise ValueError("Invalid chin. Set --chin sourceY.")
    scale = (chin - y) / 138
    lookup = np.flatnonzero(
        (rows > y + 0.44 * (chin - y)) & (rows < y + 0.76 * (chin - y))
    )
    mouth = float(lookup[np.argmax(diff[lookup])])
    eye = np.vstack(
        [patch(xp, y + 0.065 * gap, 0.114 * gap, 0.089 * gap) for xp in [l, r]]
    )
    tint = eye[(eye.mean(1) > 55) & (eye.mean(1) < 198)]
    # Estimate only the exposed lower cheek. Reject samples that run
    # off the frame, across hair, or into the mouth/nose pigment.
    widths = []
    for d, base in [(82, 93), (95, 82), (109, 67), (115, 57)]:
        row = rgb[round(y + d * scale)].astype(float)
        for sign in (-1, 1):
            ray = np.rint(x + sign * scale * np.arange(30, 134)).astype(int)
            if ray.min() < 0 or ray.max() >= round(w):
                continue
            ok = np.linalg.norm(row[ray] - skin, axis=1) < 52
            hits = np.flatnonzero(~ok[:-1] & ~ok[1:])
            if len(hits) and 0.62 * base < hits[0] + 30 < 1.29 * base:
                widths.append((hits[0] + 30) / base)
    jaw = float(np.clip(np.median(widths), 0.85, 1.09)) if len(widths) >= 4 else 1.0
    aperture = []
    for u, v in [(l, y0), (r, y1)]:
        band = rgb[
            max(0, round(v - 45 * scale)) : round(v + 45 * scale),
            max(0, round(u - 15 * scale)) : round(u + 15 * scale) + 1,
        ]
        aperture.append(float(np.sum(band.mean((1, 2)) < 198) / scale))
    eye_scale = float(np.clip(np.mean(aperture) / 52, 0.84, 1.07))
    hair = median(patch(x, y - 1.12 * gap, 0.35 * gap, 0.31 * gap))
    colors = dict(skin=skin, iris=median(tint if len(tint) else eye), hair=hair)
    colors["cloth"] = median(patch(x, h * 0.966, 0.43 * gap, 0.025 * h))
    top = y - 280 * scale
    original = canvas.copy()
    draw = ImageDraw.Draw(canvas)
    guides, fallback = {}, []
    # Vertical distance between lip corners and centre in drawing space.
    # Only use simultaneous samples with contrast on both sides.
    lip_x = np.unique(np.rint(x + scale * np.arange(-25, 26))).astype(int)
    lip_y = np.arange(
        max(0, round(mouth - 6 * scale)), min(h, round(mouth + 7 * scale))
    )
    lip_x = lip_x[(lip_x >= 0) & (lip_x < round(w))]
    band = rgb[lip_y[:, None], lip_x].mean(2)
    dx = (lip_x - x) / scale
    lip_contrast = np.ptp(band, axis=0)
    lip_minima = lip_y[band.argmin(0)]
    visible = lip_contrast > 12
    shift = (lip_minima - mouth) / scale
    corners = [shift[visible & (dx * sign > 10)] for sign in (-1, 1)]
    if all(len(row) for row in corners):
        lift = float(np.clip(-np.mean([np.median(row) for row in corners]), -1.0, 5.0))
    else:
        lift = 4.0
        fallback.append("cornerLift")
    anchors = []
    if len(widths) < 4:
        fallback.append("jawScale")
    if not len(edge) and not args.chin:
        fallback.append("chin")
    if diff[int(mouth)] < 10:
        mouth = y + 77.6 * scale
        fallback.append("mouth")
    back = (
        args.back
        if args.back is not None
        else (args.views // 2 if args.views >= 4 and args.views % 2 == 0 else None)
    )
    length = None
    for label, i in [("front", 0), ("back", back)]:
        if i is None:
            fallback.append(label + "Flow")
            continue
        if not 0 <= i < args.views:
            raise ValueError("Back view outside sheet")
        cx = x if i == 0 else w * (i + 0.5)
        xpad, a, b = (200, 22, 455) if label == "front" else (200, 22, 485)
        crop = [round(i * w), 0, round((i + 1) * w), h]
        left, right = (
            max(crop[0], cx - xpad * scale),
            min(crop[2] - 1, cx + xpad * scale),
        )
        low, high = max(0, top + a * scale), min(h - 1, top + b * scale)
        view = dict(role="fit", origin=[cx, top], scale=scale, crop=crop)
        if label == "back" and length is None:
            # Trace the lower edge in the two banks, outside the neck.
            edges = []
            for xi in np.r_[np.arange(-125, -63, 4), np.arange(64, 126, 4)]:
                u = int(cx + xi * scale)
                if not crop[0] < u < crop[2] - 1:
                    continue
                strip = rgb[:, u - 1 : u + 2].mean((1, 2))
                ids = np.flatnonzero(
                    (rows > top + 373 * scale) & (rows < top + 497 * scale)
                )
                if len(ids) and np.max(np.gradient(strip)[ids]) > 7:
                    k = ids[np.argmax(np.gradient(strip)[ids])]
                    edges.append((k - top) / scale)
                    draw.point((u, int(k)), fill="red")
            if len(edges) >= 5:
                length = round(float(np.median(edges)), 1)
        if high <= low + 4 or right <= left + 4:
            fallback.append(label + "Flow")
            continue
        poly = [[left, low], [right, low], [right, high], [left, high]]
        try:
            paths, data = traces(rgb, view, poly)
        except ValueError as exc:
            if "No connected" not in str(exc):
                raise
            fallback.append(label + "Flow")
            continue
        for line in paths:
            draw.line(
                [tuple(p) for p in line], fill="#087bba", width=max(1, round(scale))
            )
        # Estimate divergence relative to the part, cancelling opposite banks.
        px, py, tx, ty, _weight = data.T
        if label == "front":
            for line in paths:
                xy = (line - view["origin"]) / scale
                sample = xy[(xy[:, 1] > 163) & (xy[:, 1] < 216)]
                if len(sample) > 2 and np.ptp(sample[:, 1]) > 10:
                    anchors.append(round(float(np.median(sample[:, 0])), 2))
        slopes = []
        for k in range(3):
            ok = (
                (abs(ty) > 0.79)
                & (abs(px) > 18)
                & (abs(py - (a + (b - a) * (k + 0.5) / 3)) < (b - a) / 6)
            )
            slopes.append(
                round(float(np.median(np.sign(px[ok]) * tx[ok] / ty[ok])), 4)
                if ok.sum() > 4
                else 0
            )
        guides[label] = dict(
            view=view,
            strokes=len(paths),
            divergence=slopes,
            lines=[np.round(line, 2).tolist() for line in paths],
        )
    for u, v in [(l, y0), (r, y1), (x, chin), (x, mouth)]:
        draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill="#fb5042")
    dest.mkdir(exist_ok=True, parents=True)
    canvas.save(dest / "lines.png")
    recipe = dict(
        version=2,
        name=args.name,
        face=dict(
            cornerLift=round(lift, 2),
            jawScale=round(jaw, 3),
            eyeScale=round(eye_scale, 3),
            pupilSpan=round(
                float(np.clip(0.56 * 121 + 0.44 * gap / scale, 108, 137)), 2
            ),
            mouthY=round(float(np.clip(280 + (mouth - y) / scale, 350, 365)), 2),
        ),
        colors=colors,
        hair=None,
        regions=[],
        parts=[],
        body=args.body or "female_stylized",
    )
    evidence = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size=[width, h],
        crop=args.crop,
        views=args.views,
        eyes=[l, y0, r, y1],
        chin=chin,
        mouth=mouth,
        lipCandidates=dict(
            columns=["sourceX", "sourceY", "contrast", "visible"],
            rows=[
                [int(u), int(v), float(c), bool(ok)]
                for u, v, c, ok in zip(
                    lip_x, lip_minima, lip_contrast, visible, strict=True
                )
            ],
        ),
        scale=scale,
        jawObservations=widths,
        eyeHeights=aperture,
        guides=guides,
        origin=[x, top],
        estimatedEdge=length,
        fringeLines=anchors,
        defaults=fallback,
        inferred=["body proportions", "lower outfit", "depth", "occluded roots"],
    )
    from .design import drawing, resolve

    drawing(original, evidence, dest)
    from .survey import suggest

    proposed = suggest(original, evidence, recipe)
    from .planning import collect, propose
    from .brief import brief

    bands = collect(original, evidence, dest)
    propose(bands, evidence, proposed)
    camera = dict(
        crop=args.crop, views=args.views, back=back, eyes=[l, y0, r, y1], chin=chin
    )
    if design:
        side = (controls.get("hair") or {}).get("crown", {}).get("sidePart", {})
        if "map" in side:
            from .side_part import read_map

            read_map(side, design.parent)
        controls["camera"] = camera
        if getattr(args, "action", None) and args.body:
            controls["body"] = args.body
        controls.setdefault("proportions", {})
        controls.setdefault("notes", [])
    else:
        evidence["defaults"].append("unplanned hair and clothing")
        controls = dict(
            source=evidence["sha256"],
            camera=camera,
            colors=colors,
            face=recipe["face"],
            proportions=proposed,
            notes=[],
            body=recipe["body"],
            hair=None,
            parts=[],
            regions=[],
        )
        from .eye_scan import estimate
        from .eye_design import trace

        proposal = estimate(original, evidence)
        if proposal:
            try:
                trace(original, evidence, proposal, dest)
            except ValueError as exc:
                evidence["eyeFailure"] = str(exc)
            else:
                controls["eyes"] = proposal
        if "eyes" not in controls:
            evidence["defaults"].append(
                "unmeasured eyes; mark contours before creation"
            )
        (dest / "design.json").write_text(
            json.dumps(controls, indent=2), encoding="utf8"
        )
    from .editor import save

    from .prevention import prepare

    evidence["preflight"] = prepare(controls, evidence, dest, bool(design), original)
    from .revision import plan as review_plan

    verification = review_plan(controls, dest, getattr(args, "baseline", None))
    save(original, evidence, controls, dest)
    if design:
        (dest / "design.json").write_text(
            json.dumps(controls, ensure_ascii=False, indent=2), encoding="utf8"
        )
        merged = {
            **recipe,
            **controls,
            "colors": {**recipe["colors"], **controls.get("colors", {})},
        }
        issues = brief(merged, evidence, bands, dest, "plan")
        if issues:
            raise ValueError("See plan.md\n" + "\n".join(issues))
        try:
            recipe = resolve(recipe, evidence, controls, dest, original)
        except (IndexError, ValueError, KeyError) as exc:
            brief(merged, evidence, bands, dest, "plan", [str(exc)])
            raise
    brief(
        recipe if design else controls,
        evidence,
        bands,
        dest,
        "plan" if design else "survey",
    )
    if verification["probes"] or verification["unresolved"]:
        recipe["verification"] = verification
    for name, data in [("recipe", recipe), ("measurements", evidence)]:
        (dest / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=float),
            encoding="utf-8",
        )
    if recipe.get("projection"):
        from .projection import write_board

        write_board(path, recipe, dest, [])
    return recipe
