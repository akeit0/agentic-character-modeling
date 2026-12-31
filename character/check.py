"""Check the bytes a user will open, independently of construction arrays."""

import hashlib
import json

import numpy as np

from core.asset import Asset
from core.face.topology import structure
from core.groom.fibre_contact import Support
from tools.foundation import face_checks

from .body import boundary


def write(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        ),
        encoding="utf-8",
    )


def validate(path):
    parts, r = face_checks.decode(path)
    skin = parts["Skin"]
    report = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        folds=face_checks.poses(skin, r),
        eyes=face_checks.eyes(path, parts, r),
        bite=face_checks.bite(parts, r),
    )
    errors = face_checks.face_errors(report)
    report["errors"] = errors
    report["triangles"] = sum(len(p.f) for p in parts.values())
    report["topology"] = {}
    closed = [*r.get("roots", {}), *r.get("attachments", [])]
    if "eyeContours" in r:
        closed.append("Lashes")
        if "Fold" in parts:
            closed.append("Fold")
    for name in ["Skin", "Teeth", "Tongue", "Torso", *closed]:
        if name not in parts:
            continue
        mesh = parts[name]
        stats = structure(mesh)
        report["topology"][name] = stats
        for key in ("invalidEdges", "pinches", "unused", "zeroArea", "foldedQuads"):
            if stats[key]:
                errors.append(f"{name} {key} = {stats[key]}")
        if name in closed and stats["openEdges"]:
            errors.append(f"Unclosed {name}")
    if "body" in r:
        # Match both directed loops. Positions alone can agree even when
        # disconnected normals or incompatible influences open on turning.
        head, body = r["body"]["join"]
        torso = parts["Torso"]
        from .body_review import intersections

        hits = report["bodyCrossings"] = intersections(torso.p, torso.f)
        report["visualReview"] = "pending"
        if hits["upper"] or hits["handsAndHips"]:
            errors.append("Torso crossing candidates in upper body or hand/hip area")
        gap = float(np.linalg.norm(skin.p[head] - torso.p[body], axis=1).max())
        delta = max(np.linalg.norm(d[head], axis=1).max() for d in skin.morph.values())
        doc = Asset(path)
        attrs = {m["name"]: m["primitives"][0]["attributes"] for m in doc.doc["meshes"]}
        arrays = []
        for name, rim in (("Skin", head), ("Torso", body)):
            edges = set(map(tuple, boundary(parts[name].f)))
            loop = list(rim if name == "Skin" else reversed(rim))
            if not all(e in edges for e in zip(loop, loop[1:] + loop[:1])):
                errors.append("Mismatched directed neckline " + name)
            arrays.append(
                np.column_stack(
                    [
                        doc.attribute(attrs[name][k])[rim]
                        for k in ("NORMAL", "WEIGHTS_0", "JOINTS_0")
                    ]
                )
            )
        if (
            len(boundary(torso.f)) != len(body)
            or gap > 1e-4
            or delta > 1e-5
            or not np.allclose(*arrays, atol=1e-5)
        ):
            errors.append("Neck seam, movement or shading mismatch")
        report["neck"] = dict(
            samples=len(head), gapMm=gap * r["scale"] * 1000, maxMorph=float(delta)
        )
    from .outline import distances

    report["fit"] = distances(parts, r)
    from .anchors import measure

    report["mounts"] = measure(parts, r)
    from .rails import report as shape_report

    shape = shape_report(path.parent, parts, r)
    report.update(shape)
    errors.extend("Lost reference gap: " + k for k in shape["blockedGaps"])
    for side, stroke in shape["lashFit"].items():
        n = stroke["observed"]
        if n is not None and n != stroke["upper"] + stroke["lower"]:
            errors.append("Missing lash tips " + side)
        if max(stroke["tipMaxPx"], stroke["rootMaxPx"]) > 0.05:
            errors.append("Displaced lash or root " + side)
        if stroke.get("overrunPx", 0) > 0.05 or stroke.get("reversedStations", 0):
            errors.append("Lower ink outside its bank or turning back " + side)
    if "roots" in r:
        report["hair"] = branches(parts, r, report)
    if r.get("visibility"):
        from .visibility import measure as visible

        report["visibility"] = visible(parts, r, r["visibility"])
        report["reviewFlags"] = report["visibility"]["review"]
        report["visualReview"] = "pending"
        write(path.with_name("visibility.json"), report["visibility"])
    if r.get("reviewGate"):
        report["reviewFlags"] = sorted(
            set(report.get("reviewFlags", [])) | set(r["reviewGate"]["review"])
        )
        report["visualReview"] = "pending"
    if "lipOpening" in r and "Contact" in parts:
        from .relations import measure as check_relations

        report["motionCenter"] = r["marks"]["mouth"]
        report["motionChin"] = r["marks"]["chin"]
        report["motionWidth"] = r["lipOpening"]["rest"][0]
        relations = check_relations(parts, r)
        plan = path.with_name("review-plan.json")
        if plan.is_file() and (
            baseline := json.loads(plan.read_bytes()).get("baseline")
        ):
            from tools.foundation.motion_review import compare_opening

            original = path.parent / baseline["path"]
            if hashlib.sha256(original.read_bytes()).hexdigest() != baseline["sha256"]:
                raise ValueError("Baseline changed during review")
            change = compare_opening(original, skin, r, relations["states"])
            change["sha256"] = baseline["sha256"]
            relations["baselineMotion"] = change
            relations["review"].extend(change["review"])
            report["visualReview"] = "pending"
        write(path.with_name("relations.json"), relations)
        if "oralAnatomy" in r:
            from tools.foundation.oral_report import write as write_oral_report

            report["oralReview"] = write_oral_report(path.parent, relations)
            if report["oralReview"] is None:
                raise ValueError("Missing post-export anatomy")
            report["visualReview"] = "pending"
        errors.extend(relations["errors"])
        report["reviewFlags"] = sorted(
            set(report.get("reviewFlags", []) + relations["review"])
        )
    write(path.with_name("checks.json"), report)
    print(
        f"{len(report['folds'])} poses, {report['triangles']} triangles, {len(errors)} errors"
    )
    if errors:
        raise ValueError(", ".join(errors[:7]))
    return report


def branches(parts, r, report):
    roots = tips = planted = 0
    reach = []
    skin = parts["Skin"]
    sup = Support([(skin.p, skin.f)])
    gaps = []
    for name, entries in r["roots"].items():
        mesh = parts[name]
        if report["topology"][name]["components"] != len(entries):
            report["errors"].append(name + " has welded root sheets")
        if name in ("Fringe", "Temple"):
            p = mesh.p[(mesh.p[:, 2] > 80) & (mesh.p[:, 1] < 316)]
            d = p[:, 2] - sup.depth(p, np.array([0.0, 0.0, 1.0]))
            gaps.extend(d[np.isfinite(d)])
        for row in entries:
            roots += 1
            planted += int(not row["tips"])
            start = row["start"]
            local = mesh.p[start : start + row["size"]]
            for tip in row["tips"]:
                tips += 1
                first, mid, last = [local[group] for group in tip["rows"]]
                pole = local[tip["pole"]]
                widths = [np.linalg.norm(x[0] - x[-1]) for x in [first, mid, last]]
                if not widths[2] < widths[1] or pole[1] <= last[:, 1].max():
                    report["errors"].append(f"{name} lost point")
                reach.append(float(pole[1] - row["forkY"]))
            for fi, junction in enumerate(row["junctions"]):
                a, b = [
                    start + t["rows"][0][j]
                    for t, j in [(row["tips"][fi], -1), (row["tips"][fi + 1], 0)]
                ]
                neighbours = mesh.f[np.any(mesh.f == start + junction, axis=1)]
                if (
                    a == b
                    or a not in neighbours
                    or b not in neighbours
                    or np.linalg.norm(mesh.p[a] - mesh.p[b]) < 1e-6
                ):
                    report["errors"].append(name + " has no distinct paths at fork")
    if gaps and min(gaps) < 0:
        report["errors"].append("Hair intersects frontal skin")
    return dict(
        roots=roots,
        anchored=planted,
        tips=tips,
        forks=tips - roots + planted,
        shortestFreePath=min(reach, default=None),
        frontalSamples=len(gaps),
        minimumMm=float(min(gaps) * r["scale"] * 1000) if gaps else None,
    )
