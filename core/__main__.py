"""Build and inspect an example against the supplied drawing."""

import argparse
import json
import os
from pathlib import Path

# Bound BLAS fan-out for small linear solves before NumPy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from .auricle import exposed, register_ear
from .clothing import costume
from .ear import ears
from .glb import export
from .groom.swing import Swing
from .hair import hair
from .head import portrait
from .mesh import Model
from .motion import solve, vrma
from .reference import measure, read, settings
from .rig import bind


def build(
    root,
    quality,
    out,
    check=False,
    *,
    portable=False,
    animate=True,
    head_only=False,
    measurements=None,
):
    if measurements is None:
        measurements = measure(root)
    recipe = settings(root, "character")
    model = Model(recipe, quality)
    profile, sockets, report = portrait(model, measurements, root)
    ear_metrics = hair_metrics = None
    if not head_only or "ear" in measurements["side"]:
        pinna = settings(root, "ear")
        pinna["placement"], ear_metrics = register_ear(pinna, root, model)
        ears(model, pinna)
    if not head_only:
        hair_metrics = hair(model, read(root / "hair.json"), root, profile)
        costume(model, read(root / "clothing.json"))
    if ear_metrics is not None:
        ear_metrics["visible"] = exposed(root, model)
    rig = bind(model, profile, sockets)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    pressure = {}
    if animate:
        rules = model.recipe.get("contact")
        guard = Swing.from_model(model, rig) if rules else None
        for score in sorted((root.parent.parent / "motions").glob("*.json")):
            clip = solve(read(score), rig["profile"])
            if clip.score["id"] != score.stem:
                raise ValueError(f"Performance ID differs from {score.name}")
            if guard:
                pressure[score.stem] = guard.fit(clip, rules)
            clips.append(clip)
            if portable:
                vrma(out / f"{score.stem}.vrma", clip, recipe.get("license"))
    export(out / f"{quality}.glb", model, rig, clips)
    info = {
        "headOnly": head_only,
        "measurements": measurements,
        "head": report,
        "clips": {
            c.score["id"]: {"duration": c.score["duration"], "samples": len(c.time)} for c in clips
        },
        "ear": ear_metrics,
        "hair": hair_metrics,
        "swing": pressure,
        "marks": {k: p.tolist() for k, p in model.marks.items()},
        "parts": {k: len(m.f) for k, m in model.meshes.items()},
    }
    if check:
        from .check import run

        info["tests"] = run(model, info, profile, out / f"{quality}.glb", root)
    (out / f"{quality}.json").write_text(
        json.dumps(info, default=lambda x: x.tolist(), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(
        f"{quality}: {sum(info['parts'].values()):,} triangles, {len(model.meshes)} parts",
        flush=True,
    )
    if check and info["tests"]["failures"]:
        raise ValueError(", ".join(info["tests"]["failures"]))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", help="Legacy registered example in examples/")
    parser.add_argument("--quality", choices=["high", "compact", "both"], default="both")
    parser.add_argument(
        "--check", action="store_true", help="test poses, seams, eyelids, contact and jaw occlusion"
    )
    parser.add_argument(
        "--head", action="store_true", help="build and inspect only the animated head and neck"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="report cameras, measurement conflicts and input problems before building",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vrma", action="store_true", help="also save portable motion tracks")
    mode.add_argument("--static", action="store_true", help="omit takes, keep rig and shape keys")
    args = parser.parse_args()
    base = Path("examples") / args.character
    if not args.head and not (base / "hair.json").exists():
        parser.error("Use --head --static for this legacy command, or python -m character create for image input")
    out = Path("out") / (base.name + ("-head" if args.head else ""))
    if args.plan:
        from .plan import run

        run(base, out, args.head)
        return
    measurements = measure(base)
    failures = {}
    for q in ["compact", "high"] if args.quality == "both" else [args.quality]:
        try:
            build(
                base,
                q,
                out,
                args.check,
                portable=args.vrma and (q == "compact" or args.quality == "high"),
                animate=not args.static,
                head_only=args.head,
                measurements=measurements,
            )
        except ValueError as exc:
            failures[q] = str(exc)
    if failures:
        raise SystemExit("\n".join(f"{q}  {message}" for q, message in failures.items()))


if __name__ == "__main__":
    main()
