"""Reopen a complete groom. Preserve evidence for each route and each viewing ray."""

import json

import numpy as np

from tools.foundation.audit import HAIR, LOCKS, regressions, section_metrics, underside
from tools.foundation.face_checks import decode


def routes(data, sections):
    """Require a partition at the part, a gate, a free end and two actual tips."""
    edges = sorted((row["roots"], key) for key, row in data["material"].items())
    cursor = 0.0
    ids = set()
    for (lo, hi), name in edges:
        if not np.isclose(cursor, lo, atol=1e-9, rtol=0) or hi <= lo:
            raise ValueError("Missing or repeated scalp interval")
        cursor = hi
        row = data["material"][name]
        path = np.asarray(row["path"])
        gate, free = [np.linalg.norm(path - row[k], axis=1) for k in ("gate", "free")]
        if not (
            0 < gate.argmin() < free.argmin() < len(path) - 1
            and max(gate.min(), free.min()) < 1e-5
        ):
            raise ValueError("Broken route through clasp")
        for suffix, side in [("", 1), (".R", -1)]:
            item = data["components"]["tail." + name + suffix]
            key = item["part"] + "." + str(item["island"])
            if (
                key not in sections
                or key in ids
                or not np.allclose(path[-1] * [side, 1, 1], item["tip"], atol=0.001)
            ):
                raise ValueError("Lost, reused or misplaced fall")
            ids.add(key)
    if not np.isclose(cursor, 1) or ids != {
        key for key in sections if key.startswith("Tail")
    }:
        raise ValueError("Incomplete paired fall")
    return len(edges)


def check(folder, guide):
    from core.face.shapes import labels
    from core.groom.inspection import clearance, crown, paths, surface

    from tools.foundation.first_fit import digest, save
    from tools.foundation.paired_hair import ENVELOPE

    path = folder / "groom.glb"
    m, p = decode(path)
    data = json.loads((folder / "groom.json").read_bytes())
    if data["sha256"] != digest(path):
        raise ValueError("Groom has changed")
    head, _ = decode(folder / "head.glb")
    for name, o in head.items():
        target = m[name]
        if not (
            np.array_equal(o.f, target.f)
            and np.array_equal(o.p, target.p)
            and o.morph.keys() == target.morph.keys()
            and all(np.array_equal(a, target.morph[k]) for k, a in o.morph.items())
        ):
            raise ValueError("Changed head or morph in groom: " + name)
    hair = [k for k in HAIR if k in m]
    locks = [k for k in LOCKS if k in m]
    if "Ears" not in m:
        raise ValueError("Paired groom requires registered ear surfaces")
    result = {
        "sha256": data["sha256"],
        "head": digest(folder / "head.glb"),
        "topology": {k: surface(m[k]) for k in [*hair, "Ribbons"]},
        "cap": crown(m, p["marks"]["pupilL"][1]),
        "detached": paths(m, ["Cap", *hair, "Ribbons"], ["Cap"])["detached"],
        "through": clearance(m, locks, p),
        "underside": underside(m),
        "fringeSeat": profile_seat(m, data, guide),
        "fallContours": projected_gaps(m["TailL"], guide),
        "sections": section_metrics(m, hair),
    }
    face = json.loads((folder / "head.json").read_bytes())
    if face["sha256"] != result["head"]:
        raise ValueError("Head checks are stale")
    failures = regressions({**face, **result}, ENVELOPE)
    if result["fringeSeat"]["maximumPx"] > 0:
        failures.append("Visible opening under the parent fringe")
    if result["cap"]["overhead"]["minimum"] <= 0:
        failures.append("Scalp exceeds crown")
    for k in ("TailL", "TailR"):
        ids = labels(m[k])
        for item in data["components"].values():
            if item["part"] == k and not np.allclose(
                m[k].p[ids == item["island"]][-1], item["tip"], atol=0.001
            ):
                failures.append("GLB tip mismatch")
    result["routesPerSide"] = routes(data, result["sections"])
    result["errors"] = failures
    save(folder / "groom-checks.json", result)
    return {k: result[k] for k in ("sha256", "head", "routesPerSide", "errors")}


def projected_gaps(mesh, guide):
    """Report where the projected main fall exceeds or misses a drawn border.

    Both ends of the row are measured from the actual triangle edges.
    Isolated tips count, even where only a fraction of the row is occupied.
    Missing levels stay in the report. This does not test occlusion by bows.
    """
    from core.face.silhouette import sections
    from core.reference import project

    result = {}
    for name, rows in guide.report["scans"].items():
        v = guide.book["views"][name]
        errors = []
        missing = []
        for (h, lo, hi), xyz in zip(rows, sections(mesh, rows[:, 0]), strict=True):
            if len(xyz) < 2:
                missing.append(h)
                continue
            x = project(xyz, v)[:, 0] - v["origin"][0]
            errors.append([h, lo * v["scale"] - min(x), max(x) - hi * v["scale"]])
        if not errors:
            raise ValueError("No mesh at the measured fall in " + name)
        d = np.array(errors)[:, 1:]
        result[name] = {
            "signedPx": errors,
            "missing": missing,
            "outsidePx": max(0, float(d.max())),
            "meanAbsolutePx": float(np.mean(abs(d))),
        }
    return result


def profile_seat(meshes, data, guide):
    """Projected empty space under the parent fan up to its first release."""
    from core.face.shapes import labels, subset
    from core.face.silhouette import sections

    fringe = guide.plan["fringe"]
    central = {
        row["island"]
        for name, row in data["components"].items()
        if name.startswith("fringe.") and row["part"] == "Fringe"
    }
    obj = meshes["Fringe"]
    fan = subset(obj, np.isin(labels(obj), list(central)))
    release = min(
        (item["leave"] - guide.camera.top) / guide.camera.scale
        for item in fringe["branches"]
    )
    h = np.linspace(fan.p[:, 1].min(), release, 97)[1:]

    def edge(o, fn):
        return np.array(
            [fn(pts[:, 2]) if len(pts) else -np.inf for pts in sections(o, h)]
        )

    support = np.maximum(edge(meshes["Cap"], np.max), edge(meshes["Skin"], np.max))
    gap = (edge(fan, np.min) - support) * guide.camera.side_scale
    if not np.isfinite(gap).all():
        raise ValueError("No continuous fringe section before its first release")
    return {"levels": h, "gapPx": gap, "maximumPx": float(max(0, np.max(gap)))}
