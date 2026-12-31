"""Generate a rigged GLB, independent HTML inspector and rendered review from a reference."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.glb import export

from .base import ROOT, bind, portrait
from .body import BODIES, attach
from .check import validate, write
from .hair import plant
from .reference import extract
from .wear import dress


def build(recipe, path, quality, image=None, draft=False, review=None, baseline=None):
    if recipe["version"] != 2:
        raise ValueError("Expected a version 2 design. Run survey on the reference.")
    for key in ("hair", "skin", "iris", "cloth"):
        if key == "cloth" and key not in recipe["colors"]:
            continue
        c = np.asarray(recipe["colors"][key], float)
        if c.shape != (3,) or not np.isfinite(c).all() or c.min() < 0 or c.max() > 255:
            raise ValueError("Invalid RGB for " + key)
    model, rig = portrait(recipe, quality, review)
    attach(model, rig, recipe, review)
    if review:
        review.add("assembly", "Skin", model.meshes["Skin"])
        if draft:
            review.add("assembly", "Torso", model.meshes["Torso"])
    rig["profile"]["clearances"] = recipe.get("clearances", [])
    plant(model, rig, recipe.get("hair"), path.parent / "hair-flow.json")
    if (recipe.get("hair") or {}).get("surface"):
        rig["profile"]["groomSurface"] = recipe["hair"]["surface"]
    if recipe.get("projection", {}).get("visibility"):
        rig["profile"]["visibility"] = recipe["projection"]["visibility"]
    rig["profile"]["proportions"] = recipe.get("proportions", {})
    rig["profile"]["attachments"] = dress(model, recipe, rig["profile"])
    if recipe.get("pins"):
        rig["profile"]["pins"] = recipe["pins"]
    rig["profile"]["observations"] = recipe.get("observations", {})
    rig["profile"]["design"] = recipe.get("source")
    if (recipe.get("hair") or {}).get("sectionDepth"):
        rig["profile"]["sectionDepth"] = recipe["hair"]["sectionDepth"]
    if image is not None and "neutralMotion" in rig["profile"]:
        from .relations import measure

        target = path.parent / "before-export"
        target.mkdir(exist_ok=True, parents=True)
        state = measure(model.meshes, rig["profile"])
        write(target / "relations.json", state)
        if state["errors"]:
            raise ValueError("Assembly: " + ", ".join(state["errors"]))
    if (
        image is not None
        and recipe.get("projection")
        and (baseline or rig["profile"].get("visibility") or recipe.get("verification"))
    ):
        from .projection import write_board

        gate = write_board(
            image,
            recipe,
            path.parent / "before-export",
            [baseline] if baseline else [],
            assembly=(model, rig),
        )
        rig["profile"]["reviewGate"] = gate
    if image is not None:
        from .outline import inspect

        inspect(image, path.parent, model, rig)
    if draft:
        return
    bind(model, rig)
    from core.motion import solve

    score = json.loads(
        (ROOT / "templates/performance.json").read_text(encoding="utf-8")
    )
    export(path, model, rig, [solve(score, rig["profile"])])


def cameras(report):
    """Stage camera Y is up. Positive pitch puts the camera below the face."""
    views = dict(
        front={},
        side={"yaw": 90},
        rear={"yaw": 180},
        diagonal={"yaw": -42},
        closed={"blink": 1, "speech": "ou"},
        happy={"mood": "happy"},
        laugh={"mood": "laugh"},
        surprise={"mood": "surprised", "rise": 1},
        low={"yaw": 39, "pitch": 27, "speech": "aa"},
        sad={"mood": "sad", "turn": -23},
        bare={"layer": "face"},
        crown={"yaw": 138, "pitch": -54},
        under={"yaw": 138, "pitch": 54},
        teeth={"yaw": 27, "pitch": 22, "mood": "laugh"},
        full={"framing": "body"},
    )
    if "motionCenter" in report:
        from .motion_sheet import jaw_cameras

        if "motionChin" in report:
            views.update(
                jaw_cameras(
                    dict(mouth=report["motionCenter"], chin=report["motionChin"])
                )
            )
        center = report["motionCenter"]
        span = report["motionWidth"]
        for name, yaw, pitch, mode, layer in [
            ("smileLeft", 38, 0, "happy", "all"),
            ("smileRight", -38, 0, "happy", "all"),
            ("smileHair", 38, 0, "happy", "hair"),
            ("smileLower", 45, 20, "happy", "all"),
            ("smileMouth", 38, 0, "happy", "face"),
            ("smileFront", 0, 0, "happy", "face"),
            ("smileProfile", 68, 0, "happy", "face"),
            ("laughMouth", 38, 0, "laugh", "face"),
            ("smileSpeech", -38, 0, "happy", "face"),
        ]:
            close = layer == "face"
            views[name] = dict(
                view=dict(
                    frame=span * 3.3 if close else 455,
                    at=center if close else [0, 253, 0],
                    yaw=yaw,
                    pitch=pitch,
                ),
                mood=mode,
                layer=layer,
                size=740 if close else 960,
            )
        views["smileSpeech"].update(speech="aa", speechLevel=0.5)
        for k, value in [
            ("restMouth", 0),
            ("smileQuarter", 0.25),
            ("smileHalf", 0.5),
            ("smileThree", 0.75),
        ]:
            views[k] = dict(views["smileMouth"], expressionLevel=value)
        for vowel in ("aa", "ou", "oh"):
            views["mouth" + vowel] = dict(views["smileMouth"], mood="", speech=vowel)
        # Lock the skull and scale for the entire side sequence.
        for key, mood, speech in [
            ("sideNeutral", "", ""),
            ("sideSmile", "happy", ""),
            ("sideLaugh", "laugh", ""),
            ("sideAa", "", "aa"),
            ("sideSurprise", "surprised", ""),
            ("sideOu", "", "ou"),
        ]:
            views[key] = dict(
                views["smileMouth"],
                view=dict(at=center, yaw=90, pitch=0, frame=span * 4),
                mood=mood,
                speech=speech,
            )
        views["sideHalf"] = dict(views["sideSmile"], expressionLevel=0.5)
        views["sideAaHalf"] = dict(views["sideAa"], speechLevel=0.5)
        views["laughNormal"] = dict(views["laughMouth"], mode="recompute", lines=False)
        views["smileNormal"] = dict(views["smileMouth"], mode="recompute", lines=False)
        # A mouth crop cannot reveal a depression beneath the closed
        # lid, nor whether the far cheek leaves any room for the corner.
        cx, cy, cz = center
        at = [cx, cy - 1.4 * span, cz - 0.9 * span]
        for key, mood, level in [
            ("neutral", "", 1),
            ("smile", "happy", 1),
            ("laughHalf", "laugh", 0.5),
            ("laugh", "laugh", 1),
        ]:
            views[key + "Cheek"] = dict(
                view=dict(at=at, yaw=45, pitch=4, frame=7.4 * span),
                mood=mood,
                expressionLevel=level,
                layer="face",
                size=720,
                mode="recompute",
                lines=False,
            )
        for label, yaw in [("Reverse", -45), ("Front", 0), ("Grazing", 60)]:
            source = views["laughCheek"]
            views["laughCheek" + label] = dict(
                source, view=dict(source["view"], yaw=yaw)
            )
        views["laughCheekSpeech"] = dict(
            views["laughCheek"], speech="aa", speechLevel=0.5
        )
        views["laughCheekColor"] = dict(
            view=views["laughCheek"]["view"], mood="laugh", layer="all", size=720
        )
        views["smileCheekColor"] = dict(views["laughCheekColor"], mood="happy")
    if "eyeFit" in report:
        for label, spec in [
            ("eyeFront", {}),
            ("eyeHalf", {"blink": 0.5}),
            ("eyeClosed", {"blink": 1}),
            ("eyeUp", {"rise": 1}),
            ("eyeOblique", {"yaw": 38, "pitch": 17, "rise": 1}),
        ]:
            views[label] = {
                **spec,
                "view": dict(
                    frame=300,
                    at=[0, 267, 145],
                    yaw=spec.get("yaw", 0),
                    pitch=spec.get("pitch", 0),
                ),
                "size": 900,
            }
    contours = report.get("silhouettes", {})
    if "jaw" in contours:
        volume = report.get("visibility", {}).get("observed", {}).get("volume")
        if volume:
            from .volume import cameras as angles

            for yaw in angles(volume):
                for layer in ("face", "all"):
                    views[f"arc{yaw:g}{layer}"] = {
                        "layer": layer,
                        "size": 870,
                        "view": {
                            "frame": 520,
                            "at": [0, 212, 0],
                            "yaw": yaw,
                            "pitch": 0,
                        },
                    }
        for key, angle in [("portrait", 0), ("profileLeft", 90), ("profileRight", -90)]:
            frame = dict(frame=610, at=[0, 230, 0], yaw=angle, pitch=0)
            views[key] = dict(view=frame, size=1400)
            if angle:
                views[key + "Bare"] = dict(view=frame, size=1400, layer="face")
        for key, yaw, pitch in [
            ("noseFront", 0, 0),
            ("noseThreeQuarter", 42, 0),
            ("noseBelow", -32, 28),
            ("noseSide", 85, 0),
        ]:
            views[key] = dict(
                layer="skin",
                mode="clay",
                size=820,
                view=dict(frame=166, at=[0, 321, 143], yaw=yaw, pitch=pitch),
            )
        for yaw in [-45, 0, 45]:
            views["jaw" + str(yaw)] = dict(
                layer="face",
                size=760,
                view=dict(frame=295, at=[0, 371, 105], yaw=yaw, pitch=0),
            )
    if {"left", "right"} & contours.keys():
        views["shoulders"] = dict(
            size=980, view=dict(frame=555, at=[0, 554, 0], yaw=0, pitch=0)
        )
    if "hair" in report:
        views.update(
            flow={"mode": "hair", "yaw": 32},
            backFlow={"mode": "hair", "yaw": 160, "layer": "hair"},
        )
    for key, spec in views.items():
        if key not in ("front", "rear", "diagonal", "side", "full"):
            spec["framing"] = "head"
    return views


def review(path, render):
    name = path.stem
    folder = path.parent

    def run(script, *extra):
        subprocess.run(
            ["node", f"tools/view/{script}.js", name, *extra],
            cwd=ROOT,
            check=True,
            env=dict(os.environ, OUTPUT_DIR=str(folder), CHARACTER_ROOT=str(ROOT)),
        )

    run("validate")
    report = validate(path)
    run("pack")
    if not render:
        return
    views = cameras(report)
    write(folder / "views.json", views)
    run("render", str(folder / "views.json"))
    # Keep the full-resolution captures next to this compact index.
    labels = [
        "front",
        "diagonal",
        "side",
        "rear",
        "closed",
        "laugh",
        "surprise",
        "low",
        "sad",
        "bare",
        "flow" if "flow" in views else "crown",
        "full",
    ]
    if "smileLeft" in views:
        labels += ["happy", "smileLeft", "smileRight", "smileMouth"]
    size = 356
    sheet = Image.new("RGB", (size * 4, size * (len(labels) // 4)), "#f5f1e9")
    for i, key in enumerate(labels):
        image = Image.open(folder / f"{name}-{key}.png").convert("RGB")
        if np.ptp(np.asarray(image)) < 30:
            raise ValueError(f"No content in {key}")
        x, y = i % 4 * size, i // 4 * size
        sheet.paste(image.resize((size, size), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x + 10, y + size - 22), key, fill="#584866")
    sheet.save(folder / "review.png")
    if "motionCenter" in report:
        from .motion_sheet import page

        page(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "survey", "plan", "draft", "build", "check"):
        p = sub.add_parser(action)
        p.add_argument(
            "input", type=Path, help="image, recipe.json (build), or GLB (check)"
        )
        if action != "check":
            p.add_argument("--body", choices=BODIES, default=None)
            p.add_argument(
                "--out", type=Path, required=True, help="new output directory"
            )
        if action not in ("survey", "plan"):
            p.add_argument("--no-render", action="store_true", help="skip browser only")
        if action in ("create", "draft", "build"):
            p.add_argument("--quality", choices=["compact", "high"], default=None)
        if action in ("create", "draft", "plan"):
            p.add_argument(
                "--baseline",
                type=Path,
                help="registered previous GLB for individual regression checks",
            )
        if action in ("create", "survey", "plan", "draft"):
            p.add_argument(
                "--views",
                type=int,
                default=None,
                help="number of equal tiles, front first",
            )
            p.add_argument("--back", type=int, help="rear tile, zero based")
            p.add_argument("--name", default="Portrait")
            p.add_argument(
                "--eyes", type=float, nargs=4, metavar=("LX", "LY", "RX", "RY")
            )
            p.add_argument(
                "--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
            )
            p.add_argument("--chin", type=float)
            if action in ("create", "plan", "draft"):
                p.add_argument(
                    "--design",
                    type=Path,
                    required=True,
                    help="Audited drawing data for this source",
                )
    args = parser.parse_args()
    src = args.input.resolve(strict=True)
    if args.action == "check":
        if src.suffix != ".glb":
            parser.error("check takes a generated .glb")
        review(src, not args.no_render)
        return
    folder = args.out.resolve()
    if folder.exists():
        parser.error("Use a new directory. Previous outputs are preserved.")
    if args.action == "build":
        recipe = json.loads(src.read_text(encoding="utf-8"))
        if args.body:
            recipe["body"] = args.body
        folder.mkdir(parents=True)
        shutil.copyfile(src, folder / "recipe.json")
    else:
        recipe = extract(src, folder, args)
    if args.action in ("survey", "plan"):
        return
    baseline = getattr(args, "baseline", None)
    if baseline and not recipe.get("projection"):
        parser.error("Baseline comparison requires a registered drawing")
    path = folder / "model.glb"
    quality = args.quality or recipe.get("quality", "high")
    recipe["quality"] = quality
    write(folder / "recipe.json", recipe)
    from tools.foundation.surface_review import Review, summarize

    if (
        recipe.get("projection", {}).get("profile", {}).get("cheekSurface")
        == "continuous"
    ):
        from .face_sections import FaceReview

        surfaces = FaceReview()
    else:
        surfaces = Review()
    build(
        recipe,
        path,
        quality,
        src if args.action != "build" else None,
        args.action == "draft",
        surfaces,
        baseline,
    )
    if args.action != "draft":
        surfaces.read(path)
        if args.action == "create" and recipe.get("projection"):
            from .projection import write_board

            write_board(src, recipe, folder, [baseline, path] if baseline else [path])
    surfaces.save(folder)
    print(folder / "review-needed.md", "visual review pending", flush=True)
    from .revision import conclude

    if args.action == "draft":
        conclude(folder)
        return
    try:
        review(path, not args.no_render)
        if not args.no_render and "nosePaint" in recipe["face"]:
            from .nose_paint import verify

            verify(folder, recipe["face"]["nosePaint"])
        if args.action == "create" and not args.no_render:
            from .compare import compare

            compare(src, folder)
            if (
                baseline
                and "jawActing" in recipe["face"]
                and (folder / "relations.json").is_file()
            ):
                from .motion_sheet import compare as compare_mouth

                motion = json.loads((folder / "relations.json").read_bytes())
                if motion.get("baselineMotion", {}).get("comparable"):
                    compare_mouth(baseline, folder)
        if (folder / "face-sections.json").exists():
            from .face_sections import write_page

            write_page(json.loads((folder / "face-sections.json").read_bytes()), folder)
    finally:
        summarize(folder)
        conclude(folder)
    print(folder / "model.html")


if __name__ == "__main__":
    main()
