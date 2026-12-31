"""Check the drawings together, once, before constructing either mesh."""

from pathlib import Path

import numpy as np

from . import reference as ref
from .face import canthus, exposure


def paired(front, side, oblique, yaw):
    """Mismatch if both ends were the same pair of 3D marks in every drawing.

    This is a diagnostic. The edges of colour, the silhouettes of curved
    surfaces, and view-dependent occlusions need not follow this model.
    """
    a = np.deg2rad(abs(yaw))
    c, s = np.cos(a), np.sin(a)
    projected = np.array([[c, s], [c, -s]]) @ np.array([front, side])
    residual = np.asarray(oblique) - projected
    return {
        "expected": projected.round(3).tolist(),
        "drawn": np.asarray(oblique).round(3).tolist(),
        "difference": residual.round(3).tolist(),
    }


def witnesses(page, rgb, palette, attempt):
    views = page["views"]

    def points(view):
        return views[view].get("points") or {
            k: v[view] for k, v in page["marks"].items() if view in v
        }

    front = points("front")
    width = abs(front["pupilL"][0] - front["pupilR"][0]) / (2 * views["front"]["scale"])
    rows = {}
    for k, v in views.items():
        scale = v["scale"]
        row = {}
        for label, xy in points(k).items():
            if not label.startswith("pupil"):
                continue
            side = "L" if k == "side" else label[-1]
            data = attempt(
                f"{page['sheet']}/{k}/{label}",
                exposure.witness,
                rgb,
                xy,
                side,
                palette,
                int(np.ceil(width * scale)),
            )
            if data is not None:
                row[side] = np.median(data, 0) / scale
        rows[k] = row
    out = {}
    if len(rows["front"]) == 2 and "L" in rows["side"]:
        for k, view in views.items():
            if view["role"] == "fit" or len(rows[k]) != 2:
                continue
            near, far = "LR" if view["yaw"] > 0 else "RL"
            out[k] = paired(
                np.mean(list(rows["front"].values()), axis=0),
                rows["side"]["L"],
                [rows[k][near], rows[k][far]],
                view["yaw"],
            )
    return out


def ear_guide(entry):
    contour = np.asarray(entry["contour"], float)
    if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3:
        raise ValueError("Trace the outer rim from the upper end to the lobe")
    if not np.isfinite(contour).all() or np.any(
        np.linalg.norm(np.diff(contour, axis=0), axis=1) == 0
    ):
        raise ValueError("Repeated or invalid points in the rim")
    if not entry["rows"]:
        raise ValueError("Mark the visible ear in horizontal sections")
    for y, *row in entry["rows"]:
        if (
            not row
            or len(row) % 2
            or not np.isfinite([y, *row]).all()
            or not np.all(np.diff(row) > 0)
        ):
            raise ValueError(f"Expected y and ordered left/right pairs at row {y}")


def eye_guides(eye, errors):
    for name, columns in (("upper", 2), ("lower", 2), ("brow", 3), ("pigment", 2)):
        try:
            line = np.asarray(eye.get(name, []), float)
            ok = (
                line.ndim == 2
                and line.shape[1] == columns
                and len(line) >= 2
                and np.all(np.isfinite(line))
                and np.all(np.diff(line[:, 0]) > 0)
            )
        except (ValueError, TypeError):
            ok = False
        if not ok:
            errors["features/eye/" + name] = (
                f"Supply {columns} numbers per point, ordered from nose to temple"
            )
    for name, i in (("inner", 0), ("outer", -1)):
        if not all(
            isinstance(eye.get(k), list) and eye[k] and eye[k][i] == eye.get(name)
            for k in ("upper", "lower")
        ):
            errors["features/eye/" + name] = "Use one corner for the upper and lower waterline"


def inspect(root, head_only):
    """Accumulate independent failures, reporting the source of each once."""
    errors = {}
    report = {"errors": errors, "cameras": {}, "bands": {}}

    def attempt(pointer, fn, *args):
        try:
            return fn(*args)
        except (ValueError, IndexError, KeyError, OSError, TypeError, ZeroDivisionError) as exc:
            message = f"Missing {exc}" if isinstance(exc, KeyError) else str(exc)
            errors[pointer] = message
            return None

    recipe = attempt("character.json", ref.settings, root, "character")
    if recipe and recipe.get("id") != root.name:
        errors["character.json/id"] = "Match the character directory"
    book = attempt("views.json", ref.load_book, root)
    if book is None:
        return report
    views = book.get("views", {})
    if not views:
        errors["views.json/views"] = "Add a front and a side view"
        return report
    if "ear" in views.get("side", {}) or not head_only:
        attempt("ear.json", ref.settings, root, "ear")
        if "ear" not in views.get("side", {}):
            errors["views/side/ear"] = "Supply the exposed rim in profile or use --head"
    for page in [book, *([book["support"]] if "support" in book else [])]:
        key = page["sheet"]
        rgb = attempt(key, ref.source, root, page)
        if rgb is None:
            continue
        for k, v in page["views"].items():
            target = f"{key}/{k}"
            if "ear" in v:
                attempt(target + "/ear", ear_guide, v["ear"])
            if v.get("scale", 0) <= 0 or v.get("role") not in {"fit", "contour", "check"}:
                errors[target] = "Need a positive scale and a fit, contour or check role"
                continue
            report["cameras"][target] = [v["role"], round(v["scale"], 4), round(v["yaw"], 2)]
            if v["role"] != "fit" and "ink" in v:
                attempt(target + "/ink", ref.ink, rgb, v["ink"], v.get("clearCheek"), v["yaw"])
        features = page.get("features", {})
        attempt(key + "/profileTrace", ref.trace, rgb, page)
        for camera, name in [("front", "neck"), ("side", "throat")]:
            if page is book or name in features:
                attempt(
                    key + "/features/" + name,
                    ref.neck_trace,
                    rgb,
                    page["views"][camera],
                    features.get(name, []),
                )
        if page is book:
            attempt("features/jaw", ref.jawline, rgb, page)
            attempt("features/lips", ref.lip_stroke, rgb, features.get("lips", []))
        if "eyeBand" in book:
            report["bands"][key] = attempt(
                key + "/eyeBand", witnesses, page, rgb, book["eyeBand"], attempt
            )
    if "acting" in book:
        spec = book["acting"]
        drawing = attempt("acting/sheet", ref.source, root, spec)
        if drawing is not None:
            attempt("acting/features", ref.expressions, drawing, spec.get("features", {}))
    for k, obs in book.get("marks", {}).items():
        attempt("marks/" + k, ref.fit_point, obs, views)
    eye_guides(book.get("features", {}).get("eye", {}), errors)
    if not head_only:
        from .groom import strand

        for file in ("clothing", "hair"):
            spec = attempt(file + ".json", ref.read, root / (file + ".json"))
            if file == "hair" and spec:
                for i, item in enumerate(spec.get("locks", [])):
                    prefix = f"hair.json/locks/{i} ({item.get('name', '?')})"
                    if "trace" in item:
                        item = attempt(prefix, strand.register, item, views)
                    if item is not None:
                        attempt(prefix, strand.guided, item)
    if not errors:
        obs = attempt("views.json", ref.measure, root)
        if obs:
            attempt("features/eye/wing", canthus.measure, obs)
            attempt("registration", registration, root, obs, report)
    return report


def registration(root, obs, report):
    from .face.aperture import optical_globe
    from .face.register import register

    face = ref.read(ref.PORTRAIT / "face.json")
    face["form"]["planes"] = ref.read(ref.PORTRAIT / "planes.json")
    frame, d, _ = register(
        face, ref.settings(root, "paint"), obs, ref.read(ref.PORTRAIT / "cranium.json")
    )
    _, r, _ = optical_globe(face["eye"], d)
    report["block"] = {
        "eyeToChin": frame.crown,
        "eyeRadius": r * frame.scale,
        "profileRows": [len(v) for v in obs["profiles"]],
        "jawSamples": len(obs["jaw"]),
        "optics": frame.optics,
        "closedMouth": obs["stroke"]["error"],
    }


def run(root: Path, out: Path, head_only: bool):
    import json

    report = inspect(root, head_only)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "plan.json"
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for k, (role, scale, yaw) in report["cameras"].items():
        print(f"{k:<35} {role:<8} {scale:g} px/unit  yaw {yaw:g}")
    for item, views in report["bands"].items():
        for camera, row in (views or {}).items():
            print(
                f"{item}/{camera}  drawn minus projected (iris, outer white) near/far {row['difference']}"
            )
    print(target)
    if errors := report["errors"]:
        for name, problem in errors.items():
            print(f"  {name}  {problem}")
        raise SystemExit(f"Review {len(errors)} input issue(s) before building")
