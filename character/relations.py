"""Relationships shared by the pre-export assembly and the decoded GLB."""

from dataclasses import replace

import numpy as np

from core.expressions import mix
from core.face.contact import crossings, edges
from core.face.ocular import displaced
from core.face.silhouette import Surface, supports
from tools.foundation import motion_review


def overlap(parts, profile):
    """Sample who occupies the far cheek band, including legitimate openings."""
    hair = [parts[k] for k in profile["roots"]]
    other = [m for k, m in parts.items() if k not in profile["roots"] and k != "Skin"]
    layers = [Surface(hair), Surface(other)]
    out = {}
    marks = profile["marks"]
    width = profile["lipOpening"]["rest"][0]
    y = np.linspace(marks["pupilL"][1], marks["mouth"][1], 45)
    for mood in ("rest", "happy"):
        p = parts["Skin"]
        face = replace(p, p=displaced(p, mix(profile, {mood: 1}, {}, [0, 0], 0))[0])
        for yaw in (-38, 38):
            boundary = supports(face, y, [yaw])[:, 0]
            x = -np.sign(yaw) * (
                boundary[:, None] + width * np.linspace(0.02, 0.52, 26)
            )
            d = np.asarray([s.hit(x, y[:, None], yaw) for s in layers])
            depths = np.where(np.isfinite(d), d, -np.inf)
            blank = ~np.isfinite(depths.max(axis=0))
            cover = depths[0] > depths[1]
            out[f"{mood}/{yaw}"] = dict(
                samples=x.size,
                hair=int(cover.sum()),
                background=int(blank.sum()),
                other=int((~blank & ~cover).sum()),
            )
    return out


def collisions(parts, profile):
    """Re-evaluate the exported underside against moving obstacles."""
    movable = ("Skin", "Lashes", "Brows", "Fold")
    near = [
        k
        for k in ("Fringe", "Temple", "Sides", "Back", "Nape")
        if k in profile["roots"]
    ]
    fixed = ("Ears", "Torso")
    index = {k: edges(parts[k].f) for k in [*near, *movable, *fixed] if k in parts}
    faults = {}
    for stance, face, blink in [
        ("rest", {}, 0),
        ("half", {}, 0.5),
        ("shut", {}, 1),
        ("happy", {"happy": 1}, 0),
        ("laugh", {"laugh": 1}, 0),
        ("wide", {"surprised": 1}, 0),
        ("midLaugh", {"laugh": 0.5}, 0),
        ("sad", {"sad": 1}, 0),
    ]:
        w = mix(profile, face, {}, [blink] * 2, 0)
        for key in (*movable, *(fixed if stance == "rest" else ())):
            if key not in parts:
                continue
            p, f = displaced(parts[key], w)
            for name in near:
                a = parts[name]
                (u, _), (v, _) = crossings(a.p, a.f, p, f, index[name], index[key])
                if len(u) + len(v):
                    faults[f"{stance}/{name}/{key}"] = len(u) + len(v)
    # The inner layers may overlap one another. They must stay inside
    # the outside locks and clear the rigid headset and straps.
    if "Nape" in near:
        a = parts["Nape"]
        for key in ("Bridge", "Drape", "Webbing", "Temple", "Sides", "Back"):
            if key not in parts:
                continue
            b = parts[key]
            (u, _), (v, _) = crossings(a.p, a.f, b.p, b.f)
            if len(u) + len(v):
                faults[f"rest/Nape/{key}"] = len(u) + len(v)
    return faults


def mark_crossings(parts, profile):
    """Check stroke continuity against the actual moving triangles."""
    from core.groom.inspection import episodes

    checks = [("Brows", "Skin"), ("Fold", "Skin"), ("Fold", "Lashes")]
    checks = [(a, b) for a, b in checks if a in parts and b in parts]
    index = {n: edges(parts[n].f) for n in {k for pair in checks for k in pair}}
    failures = {}
    poses = list(episodes(profile))
    for strength in (0.33, 0.5, 0.75):
        poses.append(
            (f"laugh-{strength}", mix(profile, {"laugh": strength}, {}, [0, 0], 0))
        )
    for label, w in poses:
        for a, b in checks:
            (u, _), (v, _) = crossings(
                *displaced(parts[a], w), *displaced(parts[b], w), index[a], index[b]
            )
            if len(u) + len(v):
                failures[f"{label}/{a}/{b}"] = len(u) + len(v)
    return failures


def measure(parts, profile):
    report = motion_review.inspect(parts, profile)
    if "eyeContours" in profile:
        report["markCrossings"] = mark_crossings(parts, profile)
        if report["markCrossings"]:
            report["errors"].append(
                "Eye mark intersection: " + ", ".join(report["markCrossings"])
            )
    if profile.get("roots"):
        report["oblique"] = overlap(parts, profile)
        if profile.get("sectionDepth") or profile.get("drape"):
            report["crossings"] = collisions(parts, profile)
            if report["crossings"]:
                report["errors"].append(
                    "Hair intersection: " + ", ".join(report["crossings"])
                )
    return report
