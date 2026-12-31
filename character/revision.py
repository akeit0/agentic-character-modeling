"""Make the scope and the counterchecks independent of generator controls."""

import hashlib
import json
import os
from pathlib import Path

# An edit protects relationships beyond the assembly being edited.
# Map each actual design change to the affected evidence, even if not named.
NEIGHBOURS = {
    "face": "base outline surface eyes mouth ears motion",
    "eyes": "surface eyes outline hair motion",
    "proportions": "base outline surface eyes mouth body attachments motion",
    "silhouettes": "outline surface body ears hair attachments",
    "hair": "hair ears eyes outline attachments surface motion",
    "clearances": "hair ears attachments outline",
    "parts": "attachments body ears hair motion",
    "pins": "attachments body hair ears",
    "body": "base body surface attachments motion",
    "projection": "camera front outline surface eyes ears body hair attachments",
    "camera": "camera front outline body",
    "regions": "front eyes mouth hair attachments",
    "colors": "front hair eyes attachments",
    "observations": "front hair body outline",
}

VIEWS = {
    "whole": [
        "model-front",
        "model-diagonal",
        "model-side",
        "model-profileRight",
        "model-profileLeft",
        "model-rear",
        "model-full",
        "changes",
    ],
    "eyes": [
        "model-eyeFront",
        "model-eyeUp",
        "model-eyeHalf",
        "model-eyeClosed",
        "model-eyeOblique",
        "model-profileRightBare",
        "model-profileLeftBare",
        "eyes-compare",
    ],
    "outline": ["model-jaw-45", "model-jaw0", "model-jaw45", "section-views"],
    "surface": [
        "surfaces",
        "cheeks",
        "model-bare",
        "model-under",
        "model-noseFront",
        "model-noseThreeQuarter",
        "model-noseBelow",
        "model-noseSide",
    ],
    "hair": ["model-flow", "model-backFlow", "model-crown", "model-low"],
    "motion": [
        "model-closed",
        "model-smileLeft",
        "model-smileRight",
        "model-laugh",
        "model-surprise",
        "model-sad",
        "model-teeth",
    ],
    "body": ["model-shoulders", "model-full", "surfaces"],
    "attachments": ["model-shoulders", "model-diagonal", "model-side"],
    "mouth": [
        "model-jaw0",
        "model-side",
        "model-teeth",
        "model-laugh",
        "model-happy",
        "model-smileLeft",
        "model-smileRight",
        "model-smileLower",
        "model-smileMouth",
        "model-smileFront",
        "model-smileProfile",
        "model-sideNeutral",
        "model-sideSmile",
        "model-sideHalf",
        "model-sideLaugh",
        "model-jawFront",
        "model-jawSide",
        "model-jawOblique",
        "model-jawSmile",
        "model-sideAa",
        "model-sideAaHalf",
        "model-sideSurprise",
        "model-sideOu",
        "model-neutralCheek",
        "model-smileCheek",
        "model-laughHalfCheek",
        "model-laughCheek",
        "model-laughCheekReverse",
        "model-laughCheekFront",
        "model-laughCheekGrazing",
        "model-laughCheekSpeech",
        "model-smileCheekColor",
        "model-laughCheekColor",
        "model-laughNormal",
        "model-laughMouth",
        "model-smileSpeech",
        "model-smileHalf",
        "model-smileNormal",
        "model-mouthaa",
        "model-mouthou",
    ],
    "ears": ["model-front", "model-jaw0", "model-diagonal", "model-side"],
    "front": ["atlas", "front-strokes", "compare"],
    "base": ["surfaces", "section-views"],
    "camera": ["coordinates", "compare"],
    "export": ["review", "surfaces"],
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def findings(folder, digest):
    path = folder / "findings.json"
    if not path.is_file():
        return []
    report = read(path)
    if not digest or report.get("sha256") != digest:
        raise ValueError("Visual findings belong to another GLB")
    for r in report["items"]:
        if r.get("area") not in VIEWS or not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("feature", "view", "observation", "check")
        ):
            raise ValueError("Record the location, visual evidence and countercheck")
    return report["items"]


def plan(design, folder, baseline=None):
    """Run at survey/plan time, before any fitting of mesh vertices."""
    review = design.get("frontReview", {})
    revision = review.get("revision", {})
    observations = review.get("observations", [])
    old = {}
    source = None
    questions = []
    inherited = []
    if baseline:
        baseline = Path(baseline).resolve(strict=True)
        old = read(baseline.with_name("design.json"))
        if old.get("source") != design.get("source") or old.get("camera") != design.get(
            "camera"
        ):
            raise ValueError(
                "Reference or front registration changed. Register a separate comparison."
            )
        if old.get("body") != design.get("body"):
            raise ValueError("Use the previous output of the same body for a revision")
        checks = baseline.with_name("checks.json")
        digest = sha(baseline)
        prior = baseline.with_name("decision.json")
        if prior.is_file():
            record = read(prior)
            if record.get("sha256") not in (None, digest):
                raise ValueError("Previous decision and GLB do not match")
            inherited = record.get("findings", [])
        for item in findings(baseline.parent, digest):
            if item not in inherited:
                inherited.append(item)
        if checks.exists() and read(checks).get("sha256") not in (None, digest):
            raise ValueError("Previous GLB and checks.json do not match")
        source = {"path": os.path.relpath(baseline, folder), "sha256": digest}
        for k in ("cause", "keep", "allow", "counterexample", "evidence", "stop"):
            if not revision.get(k):
                questions.append("revision." + k)
    elif revision:
        questions.append("revision.baseline")
    changes = sorted(k for k in NEIGHBOURS if old.get(k) != design.get(k))
    focus = set(revision.get("areas", []))
    for key in changes:
        focus.update(NEIGHBOURS[key].split())
    if not focus:
        focus.update(VIEWS)
    focus.update(("whole", "front", "surface", "motion", "export"))
    if focus - set(VIEWS):
        raise ValueError("Unknown review area " + str(focus - set(VIEWS)))
    pre = read(folder / "preflight.json")
    unresolved = [
        r["area"] + " / " + r["feature"]
        for r in observations
        if r["state"] == "unresolved"
    ]
    # Archive earlier observations. Only a change to a support, or an
    # explicit review request, should expand the set of comparison views.
    if not baseline:
        focus.update(r["area"] for r in observations if r["state"] == "unresolved")
    tasks = [{"area": k, "views": VIEWS[k]} for k in sorted(focus)]
    target = {
        "source": design["source"],
        "camera": design["camera"],
        "body": design.get("body"),
        "baseline": source,
        "changes": changes,
        "intent": revision,
        "inherited": inherited,
        "areas": tasks,
        "relations": [
            {
                "history": r["history"],
                "measure": r["measure"],
                "source": r["source"],
                "area": r["area"],
            }
            for r in pre["items"]
            if r["id"] in focus
        ],
        "unresolved": unresolved + questions,
        "warnings": pre["pending"],
        "probes": review.get("probes", {}),
        "observations": observations,
    }
    save(folder / "review-plan.json", target)
    md = [
        "# Shapes to preserve and areas to recheck",
        "",
        "Changed design fields "
        + (", ".join(changes) or "Settings match. Check shared processing and export."),
        "",
        "Trace outward from the edit, then review the whole model. Keep estimated lines labeled as estimates in later drafts.",
        "",
        "|Decide first|Current draft|",
        "|---|---|",
    ]
    for k, label in [
        ("cause", "First divergent stage and cause"),
        ("keep", "Relationships to preserve throughout"),
        ("allow", "Surfaces and directions allowed to move"),
        ("counterexample", "Control for overcorrection"),
        ("evidence", "Evidence and reasons for keeping or rejecting the base"),
        ("stop", "When to revert this draft"),
    ]:
        md.append(
            "|" + label + "|" + str(revision.get(k, "Unrecorded")).replace("|", " / ") + "|"
        )
    md += [
        "",
        "## Relationships to define first",
        "",
        "Identify neutral surfaces and motion coordinates. Distinguish shared edges, sliding surfaces, rigid parts, occlusion and permitted gaps. Record hidden depths as estimates.",
        "",
        *[
            f"- {r['area']} {r['measure']} Past issue — {r['history']} See {r['source']}"
            for r in target["relations"]
        ],
        "",
        "## Checks beyond the edited region",
        "",
        "Start with [reference observations](preflight.md) and [all source materials](atlas.png). For registered projections use [zoom, grid and overlay](projection.html) tools.",
        "",
    ]
    for r in pre["items"]:
        if r["id"] in focus:
            md += [
                "- **" + r["area"] + "** " + r["verify"] + " Control — " + r["control"]
            ]
    if inherited or unresolved:
        md += [
            "",
            "See previous reviews and unresolved observations in the [history](review-plan.json). Consult entries relevant to this change.",
        ]
    if questions:
        md += ["", "## Missing comparison conditions", ""] + ["- " + s for s in questions]
    (folder / "review-plan.md").write_text("\n".join(md) + "\n", encoding="utf8")
    return {k: target[k] for k in ("probes", "unresolved")}


def conclude(folder):
    """Separate hard errors, measured deviations, and earlier observations."""
    if not (folder / "review-plan.json").exists():
        return
    plan = read(folder / "review-plan.json")
    common = plan["baseline"]
    if common:
        previous = folder / common["path"]
        if sha(previous) != common["sha256"]:
            raise ValueError("Baseline changed during review")
    flags = [s for s in plan["unresolved"] if s.startswith("revision.")]
    signals = set()
    history = set(plan["unresolved"]) - set(flags)
    sources = {}
    for name in (
        "before-export/review-status.json",
        "before-export/relations.json",
        "relations.json",
        "face-sections.json",
        "nose-paint.json",
        "review-status.json",
        "checks.json",
    ):
        if (folder / name).exists():
            state = read(folder / name)
            found = (
                state.get("review", [])
                + state.get("reviewFlags", [])
                + state.get("errors", [])
            )
            for region in ("upper", "handsAndHips", "below"):
                if state.get("bodyCrossings", {}).get(region, 0):
                    found.append("bodyCrossings." + region)
            sources[name] = found
            # A measurement is a lead. Confirmed crossings and broken
            # geometry always block, even when also present in a baseline.
            flags.extend(state.get("errors", []))
            flags.extend(
                s
                for s in found
                if s.startswith(("bodyCrossings.", "missing."))
                or s
                in {"skinFolds", "oralHits", "upper", "handsAndHips", "hair.underside"}
            )
            signals.update(found)
    if "relations" in plan:
        for stage in ("before-export/relations.json", "relations.json"):
            if stage not in sources:
                flags.append("missing / " + stage)
    if "checks.json" not in sources:
        flags.append("export.unverified")
    if (folder / "recipe.json").exists():
        recipe = read(folder / "recipe.json")
        if "nosePaint" in recipe.get("face", {}) and "nose-paint.json" not in sources:
            flags.append("nosePaint.unverified")
    if common and "before-export/review-status.json" not in sources:
        flags.append("baseline.unverified")
    evidence = {}
    for item in plan["areas"]:
        names = [k + ".png" for k in item["views"]]
        evidence[item["area"]] = [n for n in names if (folder / n).is_file()]
    if "relations" in plan and "mouth" in evidence:
        flags.extend(
            "missing / " + k
            for k in VIEWS["mouth"]
            if k + ".png" not in evidence["mouth"]
        )
    if not {
        "model-front.png",
        "model-diagonal.png",
        "model-side.png",
        "model-rear.png",
        "model-full.png",
    } <= set(evidence.get("whole", [])):
        flags.append("whole.unseen")
    digest = sha(folder / "model.glb") if (folder / "model.glb").exists() else None
    notes = findings(folder, digest)
    inherited = plan.get("inherited", [])
    # A blank new file cannot silently close an issue observed in an earlier run.
    current = {(r["area"], r["feature"]) for r in notes}
    record = (
        read(folder / "findings.json")
        if notes or (folder / "findings.json").exists()
        else {}
    )
    resolved = record.get("resolved", [])
    for r in resolved:
        if not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("area", "feature", "view", "evidence")
        ):
            raise ValueError("Resolution needs fresh visual evidence")
    answered = {(r["area"], r["feature"]) for r in resolved}
    carry = [
        r for r in inherited if (r["area"], r["feature"]) not in current | answered
    ]
    flags.extend("Visual review / " + r["feature"] for r in notes)
    signals.difference_update(flags)
    signals.difference_update(history)
    # Preserve the actual exceptions to reference tolerances, even if
    # they predate the revision. Never convert curvature alone into a task.
    diagnostics = sorted(
        s
        for s in signals
        if s.startswith(
            (
                "skin.sharper.",
                "profile.sharper.",
                "skin.return.",
                "skin.intermediate.",
                "outline.return.",
                "opening.mandible.",
                "spread.surface.",
            )
        )
        or s.endswith(("Step", "Deg", ".meridian", ".across", ".contactUnverified"))
    )
    reference = sorted(signals - set(diagnostics))
    flags = sorted(set(flags))
    snapshot = {
        "status": "hold" if flags else "pending",
        "hold": flags,
        "referenceReview": reference,
        "diagnostics": diagnostics,
        "earlierObservations": sorted(history),
        "sources": sources,
        "pending": plan["warnings"],
        "files": evidence,
        "visualReview": "partial" if notes or resolved else "pending",
        "findings": notes + carry,
        "resolved": resolved,
    }
    if digest:
        snapshot["sha256"] = digest
    save(folder / "decision.json", snapshot)
    md = [
        "# "
        + (
            "Issues confirmed in this pass"
            if flags
            else ("Review results" if resolved else "Awaiting visual review")
        ),
        "",
        "[Shapes marked for preservation](review-plan.md) [Reference notes](preflight.md)",
        "",
    ]
    for name, label in [
        ("matched.html", "Compare reference and model at the same scale"),
        ("model.html", "Rotate current model"),
        ("face-sections.html", "Corresponding cheek sections and nasal cross sections"),
        ("nose-paint.json", "Nose point and rendered white highlight"),
        *(
            (path.name, f"Forehead and cheeks without hair {path.stem[9:-4]}°")
            for path in sorted(folder.glob("model-arc*face.png"))
        ),
        ("before-export/projection.html", "Pre- and post-assembly checks"),
        ("projection.html", "Projected export surfaces"),
        ("smile.html", "Compare upper lip drawing and geometry"),
        ("acting.html", "Compare lower lip, chin and tooth positions"),
        ("overview.html", "Compare laugh contours and mouth side by side"),
        ("comparison.html", "Same neutral face before and after, with jaw outline"),
        ("motion.html", "Motion from neutral, sections and checks"),
        ("oral.html", "Designed opening and exported profile"),
        ("review.png", "Overview and motion"),
        ("surfaces.png", "Normals and raking light"),
        ("changes.png", "See the separate change report"),
        ("review-needed.md", "Differences by stage"),
    ]:
        if "mouth" not in evidence and name in {
            "smile.html",
            "acting.html",
            "overview.html",
            "comparison.html",
            "motion.html",
            "oral.html",
        }:
            continue
        if (folder / name).is_file():
            md += ["- [" + label + "](" + name + ")"]
    for label, items in (("Remaining visible differences", notes),):
        if items:
            md += ["", "## " + label, ""]
            for item in items:
                md += [
                    f"- **{item['feature']}** ({item['view']}) {item['observation']} Next check — {item['check']}"
                ]
    if resolved:
        md += ["", "## Recheck this pass", ""] + [
            f"- {r['feature']} ({r['view']}) {r['evidence']}" for r in resolved
        ]
    if any(not s.startswith("Visual review / ") for s in flags):
        md += ["", "## Missing structures, records and confirmed issues", ""] + [
            "- " + s for s in flags if not s.startswith("Visual review / ")
        ]
    if reference:
        md += [
            "",
            "## Reference and design comparison",
            "",
            "Includes sampling and occlusion effects. Confirm visible differences at the reference angle.",
            "",
            *["- " + s for s in reference],
        ]
    md += [
        "",
        "See previous notes, tentative observations and angle and contact data in the [inspection log](decision.json). Only act on findings confirmed in the current visual review.",
    ]
    md += [
        "",
        "## What to record while reviewing images",
        "",
        "Review the whole, joints, enlarged problem area and opposite side in order. Describe and locate depth order, added or lost lines and the first stage of change. Record an unchanged control. Defer uncertain findings.",
        "",
    ]
    md.append("See the files section of the [inspection log](decision.json) for detailed comparisons.")
    (folder / "decision.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(folder / "decision.md", snapshot["status"], flush=True)
    return snapshot


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Record visual findings and retain unresolved controls"
    )
    p.add_argument("folder", type=Path)
    target = p.parse_args().folder
    if conclude(target) is None:
        p.error("Expected an existing review-plan.json")
