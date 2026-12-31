"""Build a measured head from one registered character directory. No video required."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from tools.foundation import apertures, dentition, face_checks, fringe

HOME = Path(__file__).resolve().parents[2]
PROJECT = HOME


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda v: v.tolist(),
        )
        + "\n",
        encoding="utf8",
    )


def input_record(root):
    sources = json.loads((root / "provenance.json").read_bytes())["sources"]
    files = {
        k: digest(root / k)
        for k in (
            "provenance.json",
            "character.json",
            "views.json",
            "paint.json",
            "ear.json",
            "front-review.json",
        )
        if (root / k).is_file()
    }
    for row in sources:
        path = (root / row["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Keep each reference inside its own character directory")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Register the changed reference: {row['file']}")
        files[row["file"]] = row["sha256"]
    return files


def cameras(book):
    """Only a measured oblique cheek on unused image space can be scored."""
    result = {}
    training = []
    held = []
    for page in [book, *([book["support"]] if "support" in book else [])]:
        for name, view in page["views"].items():
            key = page["sheet"] + "#" + name
            role = view["role"]
            box = view["crop"]
            x0, y0, x1, y1 = box
            if not (
                0 <= x0 < x1 <= page["size"][0] and 0 <= y0 < y1 <= page["size"][1]
            ):
                raise ValueError(f"Invalid crop {key}")
            result[key] = {
                "role": role,
                "crop": box,
                "yaw": view["yaw"],
                "scale": view["scale"],
            }
            if role in ("fit", "contour"):
                training.append((page["sheet"], box))
            elif role == "check" and "ink" in view and 0 < abs(view["yaw"]) < 90:
                held.append((key, page["sheet"], box))
    if not held:
        raise ValueError("Reserve an oblique view with cheek ink for comparison")
    for key, sheet, (x, y, r, b) in held:
        for other, (u, v, w, h) in training:
            if sheet == other and max(x, u) < min(r, w) and max(y, v) < min(b, h):
                raise ValueError(f"Overlapping fit/check regions on {key}")
    return result, [k for k, *_ in held]


def lip_palette(image, anchors):
    """Sample local contact ink and the lighter lip directly below it."""
    (x0, y0), (xc, yc), (x1, y1) = np.asarray(anchors, float)
    if not x0 < xc < x1 or x1 - x0 < 8:
        raise ValueError("Expected three ordered lip samples")
    width = x1 - x0
    x = np.arange(int(np.ceil(x0 + 0.1 * width)), int(x1 - 0.1 * width))
    y = np.rint(np.interp(x, [x0, xc, x1], [y0, yc, y1])).astype(int)
    radius = max(2, round(0.06 * width))
    rows = y[:, None] + np.arange(-radius, radius + 1)
    if (
        rows.min() < 0
        or rows.max() + radius >= len(image)
        or x.min() < 0
        or x.max() >= image.shape[1]
    ):
        raise ValueError("Lip outside the registered image")
    sample = image[rows, x[:, None]]
    line = rows[np.arange(len(x)), sample.mean(-1).argmin(1)]
    # The middle of a stylized lip can be little more than a highlight.
    # Use a population of ink samples, never the single darkest texel.
    colors = image[line, x, :3]
    rank = np.argsort(colors.mean(-1))
    ink = np.median(colors[rank[: max(3, len(x) // 3)]], axis=0)
    soft = np.median(image[line + radius, x, :3], axis=0)
    return ink.tolist(), soft.tolist()


def style(root, book):
    from core.reference import settings, source

    ink, soft = lip_palette(source(root, book), book["features"]["lips"])
    paint = settings(root, "paint")
    # These are normalized design priors, never absolute pixels on the sheet.
    return {
        "waterline": {
            "bare": 0.16,
            "ink": 0.30,
            "fade": [0.08, 0.21],
            "upperFollow": [0.61, 0.86],
            "edgeTint": 0.35,
            "cast": 0.46,
            "sclera": 0.30,
            "lipTone": ink,
            "lipSoft": soft,
        },
        "pigment": {"crease": paint["eye"]["liner"], "lip": ink},
        "flesh": dict(book.get("flesh", {})),
        **({"jawActing": dict(book["jawActing"])} if "jawActing" in book else {}),
        **({"oralAnatomy": dict(book["oralAnatomy"])} if "oralAnatomy" in book else {}),
        "bite": {
            "inset": 0.25,
            "hidden": ["aa", "ou"],
            "clearance": 0.015,
            "return": 0.17,
            "tongueBehind": 0.58,
            "reserve": 0.085,
        },
    }


def generate(root, folder, quality, config, book, fan, groom=None):
    from core.auricle import register_ear
    from core.ear import ears
    from core.glb import export
    from core.head import portrait
    from core.mesh import Model
    from core.reference import measure, settings
    from core.rig import bind

    obs = measure(root)
    if "rigFit" in book:
        from .rig_fit import fit

        if quality != "high" or fan or groom:
            raise ValueError("Rig fitting currently supports high heads only")
        return fit(root, folder, config, book, obs)
    model = Model(settings(root, "character"), quality)
    profile, sockets, head = portrait(model, obs, root)
    if "ear" in obs["side"]:
        ear = settings(root, "ear")
        ear["placement"], _ = register_ear(ear, root, model)
        ears(model, ear)
    rig = bind(model, profile, sockets)
    export(folder / "base.glb", model, rig)
    loops = head["loops"]
    from tools.foundation import head_support

    finish = {"headSupport": head_support.calibrate(model, obs, rig)}
    finish["ink"] = apertures.paint_lids(model, root, loops, obs, config["waterline"])
    finish["opticalSeat"] = apertures.seat_optics(model, rig)
    rig["profile"]["flesh"] = config.get("flesh", {})
    if "jawActing" in config:
        rig["profile"]["jawActing"] = config["jawActing"]
    if "oralAnatomy" in config:
        rig["profile"]["oralAnatomy"] = config["oralAnatomy"]
        rig["profile"].setdefault("jawActing", {})
    finish["bite"] = dentition.place(
        model, rig["profile"], loops["mouth"], config["bite"]
    )
    finish["travel"] = apertures.coordinate(model, rig, loops, config["waterline"])
    rig["profile"]["mobileColors"] = config["pigment"]
    export(folder / "head.glb", model, rig)
    save(
        folder / "construction.json",
        {"controls": config, "derived": finish, "loops": loops},
    )
    if groom is not None:
        from tools.foundation import paired_hair

        report = paired_hair.build(model, rig, obs, groom)
        path = folder / "groom.glb"
        export(path, model, rig)
        save(folder / "groom.json", {"sha256": digest(path), **report})
    if fan is not None:
        path = folder / "fringe.glb"
        report = fringe.preview(model, rig, book["views"], fan, path)
        save(folder / "fringe.json", {"sha256": digest(path), **report})
    return loops


def inspect_export(path, root, loops, held):
    from core.face.review import jaw_views
    from core.face.topology import structure

    parts, profile = face_checks.decode(path)
    skin = parts["Skin"]
    marks = {k: np.array(p) for k, p in profile["marks"].items()}
    views = jaw_views(root, skin, marks, skin.p[loops["mouth"][0]])
    results = {
        "sha256": digest(path),
        "folds": face_checks.poses(skin, profile),
        "eyes": face_checks.eyes(path, parts, profile),
        "bite": face_checks.bite(parts, profile),
        "topology": {k: structure(parts[k]) for k in ("Skin", "Tongue", "Teeth")},
    }
    problems = face_checks.face_errors(results)
    from .motion_review import inspect as review_motion

    motion = results["relations"] = review_motion(parts, profile)
    problems.extend(motion["errors"])
    if path.stem == "head":
        from tools.portrait.oral_layout import OralFrame

        teeth = parts["Teeth"].p
        frame = OralFrame.read(skin.p[loops["mouth"][0]])
        rings = frame.local(teeth[: len(teeth) // 2]).reshape(-1, dentition.COLUMNS, 3)
        cut = rings[rings[:, :, 1].argmax(0), np.arange(dentition.COLUMNS)]
        limits = dentition.incisal_limits(
            frame, parts["Contact"], cut, ["aa", "ou", "laugh"]
        )
        results["incisalClearance"] = limits
        if min(limits["aa"], limits["ou"]) <= 0 or limits["laugh"] >= 0:
            problems.append("Incorrect incisor coverage by the inner lip")
    for name, row in results["topology"].items():
        for k in ("foldedQuads", "invalidEdges", "zeroArea", "unused", "pinches"):
            if row[k]:
                problems.append(f"{name} {k}: {row[k]}")
    results["check"] = {}
    for key in held:
        row = views[key]["direct"]
        results["check"][key] = {
            k: row[k] for k in ("detected", "total", "mean", "maximum")
        }
        if not row["detected"]:
            problems.append(f"No contour measured on {key}")
    results["errors"] = problems
    save(path.with_suffix(".json"), results)
    return {
        "sha256": results["sha256"],
        "errors": problems,
        "check": results["check"],
        "poses": len(results["folds"]),
        "folds": sum(results["folds"].values()),
        "oral": results["bite"],
        "motionReview": motion["review"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder, never overwrites a first trial",
    )
    p.add_argument("--plan", action="store_true")
    p.add_argument(
        "--quality",
        choices=["high", "compact", "both"],
        default="high",
        help="Build high by default. Select both for an explicit density comparison.",
    )
    hair = p.add_mutually_exclusive_group()
    hair.add_argument(
        "--groom",
        type=Path,
        help="Registered crown, banks, ties and exits for paired low tails",
    )
    hair.add_argument(
        "--fringe",
        type=Path,
        help="Optional calibrated fringe guide for a separate partial fitting",
    )
    args = p.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if out.is_relative_to(root):
        p.error("Keep generated data outside the reference directory")
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(PROJECT))
    from core.plan import inspect
    from core.reference import load_book

    record = {"id": root.name, "status": "incomplete", "headOnly": True, "builds": {}}
    try:
        record["inputs"] = input_record(root)
        plan = inspect(root, True)
        save(out / "plan.json", plan)
        if plan["errors"]:
            raise ValueError(plan["errors"])
        book = load_book(root)
        if "rigFit" in book:
            from .rig_fit import BASE

            if args.fringe or args.groom or args.quality != "high":
                raise ValueError("rigFit requires a high head. Build the hair separately.")
            record["rigFit"] = book["rigFit"]
            record["rigInputs"] = {p.name: digest(p) for p in (BASE, BASE.with_suffix(".json"))}
        for key in ("neck", "throat"):
            section = book["features"].get(key)
            if isinstance(section, dict):
                record.setdefault("inferredSections", {})[key] = section
        record["cameras"], held = cameras(book)
        from tools.foundation import preflight

        hair_scope = "groom" if args.groom else "fringe" if args.fringe else None
        record["preflight"] = preflight.head(
            root, out, book, record["inputs"], hair_scope
        )
        print(out / "preflight.md", flush=True)
        for page in [book, *([book["support"]] if "support" in book else [])]:
            if page["sheet"] not in record["inputs"]:
                raise ValueError(f"Unregistered sheet: {page['sheet']}")
        record["templates"] = {
            path.name: digest(path)
            for path in sorted((PROJECT / "templates/portrait").glob("*.json"))
        }
        fan = groom = None
        if args.groom:
            from tools.foundation import paired_hair

            groom = paired_hair.prepare(root, book, record["inputs"], args.groom, out)
            record.update(
                headOnly=False,
                groom={"source": groom.plan, "measurements": groom.report},
            )
        if args.fringe:
            data = args.fringe.read_bytes()
            fan = json.loads(data)
            fringe.register(fan, book, record["inputs"])
            record["fringePreview"] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "guide": fan,
            }
        record["holdout"] = held
        config = style(root, book)
        record["settings"] = config
        save(out / "run.json", record)
        if args.plan:
            record["status"] = "planned"
            return
        failures = []
        selected = ("high", "compact") if args.quality == "both" else (args.quality,)
        for quality in selected:
            folder = out / quality
            folder.mkdir()
            result = record["builds"][quality] = {}
            try:
                loops = generate(root, folder, quality, config, book, fan, groom)
                from tools.foundation.surface_review import Review

                review = Review()
                for kind in ("base", "head"):
                    review.read(folder / (kind + ".glb"), kind)
                result["surfaces"] = review.save(folder)
                for kind in ("head", "base"):
                    row = inspect_export(folder / (kind + ".glb"), root, loops, held)
                    result[kind] = row
                    if kind == "head":
                        failures.extend(quality + ": " + s for s in row["errors"])
                        if "oralAnatomy" in config:
                            from tools.foundation.oral_report import write

                            measured = json.loads((folder / "head.json").read_bytes())
                            visual = write(folder, measured["relations"])
                            if visual is None:
                                raise ValueError("Missing post-export anatomy")
                            result["oralReview"] = visual
                            record["visualReview"] = "hold"
                            print(
                                "Oral review pending",
                                folder / "oral.html",
                                visual["review"],
                            )
                            with (folder / "review-needed.md").open(
                                "a", encoding="utf8"
                            ) as note:
                                note.write(
                                    "\n\n## Mouth pending review\n\n[Designed opening and actual profile](oral.html)\n\n"
                                )
                                note.writelines(
                                    f"- {flag}\n" for flag in visual["review"]
                                )
                    print(quality, kind, row["errors"], flush=True)
                if groom is not None:
                    from tools.foundation.groom_checks import check

                    result["groom"] = check(folder, groom)
                    failures.extend(
                        quality + ": " + s for s in result["groom"]["errors"]
                    )
                    print(quality, "groom", result["groom"]["errors"], flush=True)
                from tools.foundation.sheet_review import render

                render(folder, root, book, held, PROJECT)
            except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                result["error"] = str(exc)
                failures.append(f"{quality}: {exc}")
            save(out / "run.json", record)
        if groom is not None and (
            digest(args.groom) != groom.report["guide"]
            or digest(paired_hair.TEMPLATE) != groom.report["template"]
        ):
            failures.append("Groom inputs changed during construction")
        if input_record(root) != record["inputs"]:
            failures.append("Input files changed during construction")
        if failures:
            raise ValueError(failures)
        record["status"] = "geometry-passed"
    except Exception as e:
        record.update(status="failed", error=str(e))
        raise
    finally:
        save(out / "run.json", record)
        print(out / "run.json")


if __name__ == "__main__":
    main()
