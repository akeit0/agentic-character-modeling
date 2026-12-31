"""Checks derived from actual failures on the two reusable head rigs.

Measure again on the delivered triangles, between keys as well as at their
ends. Unit-dependent diagnostics are comparisons against the donor.
"""

from itertools import combinations

import numpy as np

from .expressions import jaw_correction, mix
from .face import corners, topology, transitions
from .face.clearance import nearest
from .face.silhouette import Surface, sections
from .mesh import BASIS, Mesh
from .source import registered


def posed(m, weights):
    return m.p + sum(v * weights[k] for k, v in m.morph.items() if weights.get(k, 0))


def section_profile(p, faces, mouth, scale):
    """Fujisuzu. An unwanted lip shelf can come from the *side* of the opening."""
    line = mouth[abs(mouth[:, 0]) < 1e-4, 1]
    top, bottom = line.min(), line.max()
    x, y, z = p.T
    # Sample in mm using the physical widths of the original study.
    lip = z[(abs(x) < 1e-4) & (y >= bottom - 1e-4) & (y < bottom + 3.84 / scale)].max()
    chin = z[y > y.max() - 1.0e-4].max()
    if bottom - top < 0.065 / scale:
        return np.array([lip, chin, 0, 0]) * scale
    rows = np.linspace(top + 0.032 / scale, bottom - 0.032 / scale, 96)
    depth = np.array([s[:, 2].max() for s in sections(Mesh(p, faces, None), rows)])
    low = np.minimum.accumulate
    peak = np.max(depth - np.maximum(low(depth), low(depth[::-1])[::-1]))
    return np.array([lip, chin, lip - depth.min(), peak]) * scale


def open_mouth(m, scale):
    skin, wall = m["Face"], m["Mouth"]
    lip = wall.p[:, 1].mean()
    f = skin.f[skin.p[skin.f, 1].min(1) > lip - 0.31 * (lip - skin.p[:, 1].min())]

    def at(w):
        return section_profile(posed(skin, w), f, posed(wall, w), scale)

    rest = at({})
    result = {}
    worst = {"mm": 0.0, "place": None}
    for a, b in [*(("", k) for k in ("Grin", "Laugh", "Round", *"AIUEO")), ("Grin", "Laugh")]:
        for u in np.linspace(0, 1, 9)[1:]:
            v = at({a: 1 - u, b: u})
            if v[3] > worst["mm"]:
                worst = {"mm": float(v[3]), "place": [a or "rest", b, float(u)]}
        if not a and b in ("Grin", "Laugh"):
            result[b] = dict(
                zip(
                    ("lipBack", "chinBack", "roll", "peak"),
                    np.r_[rest[:2] - v[:2], v[2:]].tolist(),
                    strict=True,
                )
            )
    return {"paths": 9, "samples": 73, "peak": worst, "poses": result}


def arch(m, profile):
    """Botan. Test length preservation across the complete two-key grid."""
    teeth = m["Teeth"]
    source = profile["jaw"]
    keys = ["", *source["turns"]]
    idx = np.linalg.norm(teeth.morph["aa"], axis=1) > 1e-6
    if not np.any(idx) or np.all(idx):
        raise ValueError("Cannot separate both dental arches")
    t = teeth.p[idx]
    neutral = t - t.mean(0)
    samples = []
    arc = []
    for a, b in combinations(keys, 2):
        for u in np.arange(1, 10) / 10:
            weights = {a: 1 - u, b: u}
            samples.append(posed(teeth, weights)[idx])
            arc.append(jaw_correction(source, weights))
    before = np.array(samples)
    corrected = before + np.asarray(arc)[:, None, None] * teeth.morph[source["target"]][idx]

    def error(x):
        # Rigid best fit with a proper rotation, no scaling or reflection.
        v = x - x.mean(1, keepdims=True)
        u, _, w = np.linalg.svd(neutral.T @ v)
        u[:, :, 2] *= np.sign(np.linalg.det(u @ w))[:, None]
        worst = np.linalg.norm(neutral @ (u @ w) - v, axis=2).max()
        return float(worst * profile["scale"] * 1000)

    return {"samples": len(arc), "linearMm": error(before), "correctedMm": error(corrected)}


def orbit(packet, m, skin):
    """Check the *interior* of closed triangles against the moving iris sphere."""
    rig = packet.doc["skins"][0]
    joints = {packet.doc["nodes"][idx]["name"]: i for i, idx in enumerate(rig["joints"])}
    inv = packet.array(rig["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    pivots = (
        np.linalg.inv(inv)[:, :3, 3] * BASIS / packet.profile["scale"] + packet.profile["origin"]
    )
    report = {}
    for side in "LR":
        key = "Eye" + side
        if key not in joints:
            continue
        c = pivots[joints[key]]
        r = np.linalg.norm(m["Iris" + side].p - c, axis=1).max()
        d = posed(skin, {"BlinkL": 1, "BlinkR": 1}) - c
        f = skin.f[(d[skin.f, 2] > 0).all(1)]
        tri = d[f]
        w = nearest(tri)
        point = np.sum(tri * w[:, :, None], axis=1)
        vertex = np.linalg.norm(tri, axis=2).min(1) - r
        surface = np.linalg.norm(point, axis=1) - r
        report[side] = {
            "vertex": float(vertex.min()),
            "surface": float(surface.min()),
            "missed": int(np.sum((surface < 0) & (vertex >= 0))),
        }
    return report


def blocked(m, profile, skin):
    """Cast from the actual iris in both types of closure. Skip back-facing rays."""
    hits = {}
    for name, weights in [
        ("shut", {"BlinkL": 1, "BlinkR": 1}),
        ("laugh", mix(profile, {"laugh": 1}, {}, [0, 0], 0)),
    ]:
        parts = [skin, *(s for n, s in m.items() if n.startswith("Kohl") or n == "Lashes")]
        items = [Mesh(posed(item, weights), item.f, None) for item in parts]
        bare, sc = Surface(items[:1]), Surface(items)
        uncovered = visible = tests = 0
        for side in "LR":
            item = m["Iris" + side]
            p = posed(item, weights)
            samples = np.vstack([p, p[item.f].mean(1)])
            # Trace to the front of the closed skin. A missing hit is a leak.
            for a in np.deg2rad([-60, -35, 0, 35, 60]):
                u, z = (
                    samples[:, [0, 2]] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                ).T
                y = samples[:, 1]
                missed = ~(bare.hit(u, y, np.rad2deg(a)) > z)
                uncovered += int(missed.sum())
                if np.any(missed):
                    v = sc.hit(u[missed], y[missed], np.rad2deg(a))
                    visible += int(np.count_nonzero(~(v > z[missed])))
                tests += len(z)
        hits[name] = {"rays": tests, "skinOnly": uncovered, "visible": visible}
    return hits


def panels(mesh):
    if mesh.pairs:
        count = len(mesh.f) // 2 if mesh.pairs is True else mesh.pairs
        mesh.quads = topology.restore(mesh.f[: 2 * count])


def inspect(packet, *, full=True):
    """Use actual rim order. Neither driver names nor socket layout are universal."""
    m = packet.meshes()
    src = registered(packet)
    profile = packet.profile
    split = "Face" in m
    skin = m["Face"] if split else m["Skin"]
    panels(skin)
    summary = topology.structure(skin)
    q = skin.quads
    parents = profile.get("parents", {})
    if split:
        lids = [["", "Blink" + side, "Joy", "Wide", "Soft", "Worried", "Glare"] for side in "LR"]
        mouth = ["", *profile["mouthKeys"], *profile["vowels"]]
    else:
        lids = [
            ["", *(k + side for k in ("Blink", "Half", "Squint", "Wide")), "laughUpper"]
            for side in "LR"
        ]
        mouth = ["", *profile["expressions"], *profile["speech"]]
    groups = {"left": lids[0], "right": lids[1], "mouth": mouth}
    result = {
        "topology": summary,
        "rims": {k: len(v) for k, v in src.rims.items()},
        "measurements": src.traits(),
        "motion": {k: corners.animation(skin, q, keys, parents) for k, keys in groups.items()},
        "occlusion": blocked(m, profile, skin),
        "orbit": orbit(packet, m, skin),
    }
    if split:
        result["opening"] = open_mouth(m, profile["scale"] * 1000)
    elif profile.get("jaw"):
        result["arch"] = arch(m, profile)
    if full:
        # Test possible interior spikes separately from inherited stretched
        # mouth edges. Report actual endpoint aspect even when all paths pass.
        aspects = {}
        for k in skin.morph:
            at = posed(skin, {k: 1, **parents.get(k, {})})
            aspects[k] = float(topology.ratio(at, skin.f).max())
        bound = max(12.0, 1.05 * max(summary["aspectMax"], *aspects.values()))
        result["endpointAspect"] = aspects
        evidence = transitions.linear(skin, parents, bound)
        if not split:
            evidence["blink"] = transitions.closure(skin, list(transitions.curves(profile)), bound)
        evidence["aspectBound"] = bound
        result["paths"] = evidence
    return result
