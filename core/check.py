"""Tests at authored poses. Reuse the fitted eye, chin and mouth scales."""

import numpy as np

from .auricle import check_seat
from .face.corners import animation
from .face.mandibular import submental
from .face.occlusion import Jaw
from .face.readout import attachments, bilateral, bite, blink, oral, recess
from .face.speech import lining
from .groom.inspection import crown


def measure_jaw(mesh, marks, height, poses):
    jaw = Jaw(mesh, marks, height)
    sample = []
    for key in poses:
        for pitch in [0, 6, 12, 18, 24]:
            for yaw in [0, 10, 20, 30, 40, 45, 50, 55, 60]:
                r = jaw.audit(key, yaw, pitch)
                sample.append({"pose": key or "rest", "yaw": yaw, "pitch": pitch, **r})
    return sample


def run(model, info, profile, path, root):
    m = model.meshes
    skin = m["Skin"]
    head = info["head"]
    marks = info["marks"]
    pupil = marks["pupilL"]
    height = marks["chin"][1] - pupil[1]
    mouth = marks["mouth"]
    lips = np.array(head["loops"]["mouth"])
    half = np.ptp(skin.p[lips[0], 0]) * 0.5
    poses = ["", *head["arch"]]
    line = info["measurements"]["underJaw"]
    results = {}
    if line:
        ids, f, w = submental(skin, line)
        if not len(ids):
            raise ValueError("No visible return to throat")
        d = (skin.p[f, 1] * w).sum(1) - np.array(line)[ids, 1]
        results["underJaw"] = {
            "samples": len(ids),
            "total": len(line),
            "mean": float(np.mean(abs(d))),
            "maximum": float(abs(d).max()),
            "signed": d.tolist(),
        }
    results["jaw"] = measure_jaw(
        skin, marks, height, ["", *[k for k in ["happy", "laugh"] if k in poses]]
    )
    results["symmetry"] = bilateral(
        skin,
        ["", *[k for k in ["laugh"] if k in poses]],
        {
            "levels": [pupil[1] - height * 1.1, mouth[1] + 2 * half],
            "front": pupil[2] - 0.42 * height,
            "width": pupil[0] * 1.38,
            "step": height * 0.006,
        },
    )
    results["valleys"] = recess(
        skin,
        lips[0],
        poses,
        {
            "x": [0.55 * half, 1.45 * half],
            "y": [marks["nose"][1], mouth[1] + 0.1 * half],
            "front": pupil[2] - 0.42 * height,
            "gap": 0.11 * half,
            "step": 0.019 * half,
        },
    )
    results["eyes"] = blink(
        m, ["laugh"] if "laughUpper" in skin.morph else [], head["sockets"], head["optics"]
    )
    results["roots"] = attachments(m, profile["parents"])
    results["lining"] = lining(m)
    results["mouth"] = oral(m, poses, lips)
    results["panels"] = {}
    for name in ("Kohl", "Lashes", "OverhangL", "OverhangR", "Brows"):
        obj = m[name]
        keys = ["", *[k for k in obj.morph if k != "LaughArc"]]
        results["panels"][name] = animation(obj, obj.quads, keys, profile["parents"])
    from . import outline, regions, replay
    from .delivery import Packet
    from .groom.inspection import clearance, cut_through, paths, surface

    file = Packet(path)
    decoded = file.meshes()
    head_only = info.get("headOnly", False)
    groups = [] if head_only else info["hair"]["groups"]
    results["delivery"] = file.verify(decoded, m)
    from pathlib import Path

    from .face import exposure, forehead
    from .face.benchmark import control, neck_error
    from .face.malar import cheeks
    from .face.topology import quad_quality
    from .reference import read

    standard = Path(__file__).resolve().parents[1] / "templates" / "portrait" / "cranium.json"
    results["control"] = control(decoded, marks, read(standard))
    results["neck"] = neck_error(decoded["Skin"], info["measurements"]["neckRows"])
    results["quads"] = quad_quality(decoded["Skin"], marks)
    results["cheeks"] = cheeks(decoded["Skin"], marks)
    results["forehead"] = forehead.audit(decoded["Skin"], marks)
    if model.recipe["head"].get("bilateral", False):
        from .face.pairing import audit

        results["paired"] = audit(decoded["Skin"], head["loops"])
    cover = [] if head_only else ["Cap", *groups]
    results["exposure"] = exposure.inspect(root, decoded, marks, cover)
    results["scale"] = file.profile["scale"]
    rules = model.recipe.get("contact")
    results["clips"] = replay.inspect(file, decoded, lips, rules)
    if set(results["clips"]) != set(info["clips"]):
        raise ValueError("Missing performance")
    results["bite"] = bite(decoded, file.profile["jaw"], lips[0], marks)
    if info["measurements"].get("vault"):
        results["scalp"] = outline.scalp(root, decoded["Skin"], marks, head["reference"])
    if "Ears" in m:
        results["ears"] = check_seat(model, ["", *[k for k in ["happy", "laugh"] if k in poses]])
    if head_only:
        results["failures"] = failures(head, results, head_only=True)
        return results
    results["cap"] = crown(decoded, pupil[1])
    results["outline"] = outline.inspect(root, decoded, marks)
    results["regions"] = regions.inspect(root, decoded, marks)
    cloth = [name for name, joint in model.attachments.items() if joint == "Chest"]
    pieces = {
        joint: [k for k, bone in model.attachments.items() if bone == joint]
        for joint in model.recipe.get("swings", {})
    }
    mounts = [k for k in ("Ribbons", "Band") if k in decoded]
    fans = [k for names in pieces.values() for k in names]
    results["assembled"] = {
        "panels": {name: surface(decoded[name]) for name in cloth + mounts},
        "garment": paths(decoded, cloth, {"Blouse"}),
        "accessories": paths(decoded, ["Cap", *mounts, *fans], {"Cap"}),
        "ribbonCuts": cut_through(decoded["Ribbons"], decoded, ("Cap", "Skin", "Ears"))
        if "Ribbons" in mounts
        else {},
        "bunches": {
            k: paths(decoded, names, {names[0]}, root_span=0.33) for k, names in pieces.items()
        },
    }
    results["groom"] = {
        "topology": {k: surface(decoded[k]) for k in groups + fans},
        "roots": paths(decoded, [*groups, "Cap"], {"Cap"}, root_span=0.33),
        "contact": clearance(decoded, groups, file.profile),
    }
    if "openings" in info["hair"]:
        from .groom.openings import check

        results["groom"]["openings"] = check(
            decoded, marks, info["hair"]["openings"], info["hair"]["locks"]
        )
    results["failures"] = failures(head, results)
    return results


def failures(head, check, *, head_only=False):
    """Hard structural invariants. Keep drawing-specific distances in the report."""
    issues = []
    if (pair := check.get("paired")) and (
        pair["mismatchedSplits"] or max(pair["rest"], pair["morphs"], pair["normal"]) > 1e-6
    ):
        issues.append("The delivered skin is not mirrored")
    for name, take in check["clips"].items():
        for joint, report in take["separation"].items():
            if report["between"] <= 0:
                issues.append(
                    f"No separating plane between {joint} and clothes in {name} at {report['interval']}"
                )
        if not head_only and (
            take["hairline"]["outside"] or take["hairline"]["turn"]["minimum"] <= 0
        ):
            issues.append(f"Hairline lifted or folded in {name}")
        if take["neck"]["minimum"] <= 0:
            issues.append(f"Neck turned inside out in {name}")
        # The sparse exporter drops movements smaller than 0.2 micrometres.
        if max(take["stretch"], take["seam"]) * check["scale"] > 2.0e-6:
            issues.append(f"Discontinuous mouth or non-rigid arch in {name}")
    if not head_only:
        issues.extend(assembly_failures(check))
    if not head_only or "ears" in check:
        issues.extend(ear_failures(check["ears"]))
    topo = head["skin"]
    if topo["components"] != 1 or len(topo["boundaryLengths"]) != 4:
        issues.append("Expected one sheet with two eyes, one mouth and a base")
    for key in [
        "pinches",
        "duplicates",
        "invalidEdges",
        "zeroArea",
        "branches",
        "unused",
        "foldedQuads",
    ]:
        if topo[key]:
            issues.append(f"Skin has {key}")
    for name, v in {**head["motion"], **check["panels"]}.items():
        if v["folds"]:
            issues.append(f"Folded panels in {name}")
    clearance = head["canthus"].get("clearance", {})
    for key in ("seam", "minimum"):
        gap = clearance.get(key)
        if gap is not None and gap < -1e-5:
            issues.append(f"Temporal ink hidden by skin ({key})")
    if check["eyes"]["leaks"]:
        issues.append("Exposed surface behind closed lids")
    if check["bite"]["contact"]:
        issues.append("Tongue enters teeth")
    if min(v["toothInset"] for v in check["bite"]["margin"].values()) < 0:
        issues.append("An incisor projects beyond the cheek in profile")
    if check["roots"]["detached"]:
        issues.append("Detached lashes")
    for arch, counts in check["mouth"]["incisors"].items():
        if any(counts.values()):
            issues.append(f"Skin crossing at {arch} teeth")
    return issues


def assembly_failures(check):
    issues = []
    assembly = check["assembled"]
    if assembly["ribbonCuts"]:
        issues.append("Ribbon caught in " + ", ".join(assembly["ribbonCuts"]))
    for link in [assembly["garment"], assembly["accessories"], *assembly["bunches"].values()]:
        if link["detached"]:
            issues.append("Loose parts: " + ", ".join(link["detached"]))
    for key, s in assembly["panels"].items():
        if any(
            s[k]
            for k in ("pinches", "invalidEdges", "zeroArea", "unused", "foldedQuads", "branches")
        ):
            issues.append(f"Broken fabric or trim in {key}")
    groom = check["groom"]
    if groom["roots"]["detached"]:
        issues.append("Detached hair: " + ", ".join(groom["roots"]["detached"]))
    if any(groom["contact"].values()):
        issues.append("Hair crosses the face")
    for name, topo in groom["topology"].items():
        if topo["openEdges"] or any(
            topo[k] for k in ("pinches", "invalidEdges", "zeroArea", "unused", "foldedQuads")
        ):
            issues.append(f"Broken lock in {name}")
    cap = check["cap"]
    topo = cap["topology"]
    if not cap["attached"] or cap["through"]:
        issues.append("Crown attachment outside the hairline")
    if topo["sheets"] != [{"euler": 1, "rims": 1, "count": 1}] or any(
        topo[k] for k in ("pinches", "invalidEdges", "zeroArea", "unused", "foldedQuads")
    ):
        issues.append("Invalid crown patch")
    return issues


def ear_failures(ear):
    issues = []
    topo = ear["topology"]
    if topo["sheets"] != [{"euler": 2, "rims": 0, "count": 2}] or any(
        topo[k] for k in ("pinches", "invalidEdges", "zeroArea", "unused", "foldedQuads")
    ):
        issues.append("Invalid ear shells")
    for pose, sides in ear["contact"].items():
        if not all(v["count"] for v in sides.values()):
            issues.append(f"Detached ear at {pose}")
    return issues
