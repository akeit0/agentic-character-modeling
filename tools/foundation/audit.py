"""Reopen the actual GLB, including sparse position deltas, for comparisons."""




import numpy as np


from tools.foundation.face_checks import bite, decode, eyes, face_errors, poses

LOCKS = ["Fringe", "Curtain", "Temple", "Tuft", "Wings", "Wisp"]
HAIR = [*LOCKS, "TailL", "TailR"]


def reversal(steps):
    """Magnitude of an immediate back-and-forth turn at 1/20 strand length.

    Take only opposed components of consecutive tangent changes.
    Constant curvature and constant twist are not alternating deflections.
    """
    turn = np.diff(steps, axis=0)
    opposed = -(turn[1:] * turn[:-1]).sum(1)
    return float(np.sqrt(np.maximum(0.0, opposed)).max())


def point_score(p, uv):
    """Angular spread of the final ring seen from its single apex."""
    tip = p[-1]
    ring = p[1:-1][uv[1:-1, 1] == uv[-2, 1]]
    rays = ring - tip
    lengths = np.linalg.norm(rays, axis=1)
    if len(ring) < 3 or min(lengths) < 1e-7:
        raise ValueError("Missing hair point")
    v = rays / lengths[:, None]
    return float(np.degrees(np.arccos(np.clip((v @ v.T).min(), -1, 1))))


def section_metrics(m, names=HAIR):
    """Measure the actual two extreme edges and distance off their chord."""
    from core.face.shapes import labels

    result = {}
    for name in names:
        g = m[name]
        islands = labels(g)
        for i in np.unique(islands):
            uv = g.uv[islands == i][1:-1]
            p = g.p[islands == i][1:-1]
            widths, depths, centers = [], [], []
            for t in np.unique(uv[:, 1]):
                idx = uv[:, 1] == t
                line = p[idx]
                a, b = line[uv[idx, 0].argmin()], line[uv[idx, 0].argmax()]
                width = np.linalg.norm(b - a)
                normal = (b - a) / width
                radial = line - a
                off = radial - (radial @ normal)[:, None] * normal
                depth = np.linalg.norm(off[None] - off[:, None], axis=-1).max()
                centers.append((a + b) * 0.5)
                widths.append(width)
                depths.append(depth)
            pos = np.array(centers)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
            # Compare turns at a fixed material step, not per vertex.
            uniform = np.linspace(0, arc[-1], 21)
            step = np.diff(
                np.stack([np.interp(uniform, arc, col) for col in pos.T], axis=1),
                axis=0,
            )
            step /= np.linalg.norm(step, axis=1, keepdims=True)
            turns = np.arccos(np.clip((step[1:] * step[:-1]).sum(1), -1, 1))
            ratio = np.array(depths) / widths
            result[name + "." + str(i)] = {
                "tipDegrees": point_score(g.p[islands == i], g.uv[islands == i]),
                "median": float(np.median(ratio)),
                "max": float(np.max(ratio)),
                "turnDeg": float(np.rad2deg(turns.max())),
                "reversal": reversal(step),
                "depth": float(np.max(depths)),
            }
    return result


def underside(m):
    """Probe the centre of the falling hair from below, including the back quadrant."""
    from core.face.silhouette import Surface

    fabric = Surface([m[k] for k in ("Band", "Ribbons") if k in m])
    xy = np.mgrid[-25:26, -25:26].reshape(2, -1).T
    xy = xy[np.linalg.norm(xy, axis=1) <= 25] / 25
    result = {}
    for side in "LR":
        mesh = m["Tail" + side]
        surf = Surface([mesh])
        lo, hi = mesh.p.min(0), mesh.p.max(0)
        mid = (lo + hi) / 2
        probe = mid + np.c_[xy[:, 0], np.zeros(len(xy)), xy[:, 1]] * (hi - lo) * 0.225
        distance = 2 * np.linalg.norm(hi - lo)
        for deg in (0, 10, 20, 30, 40):
            for heading in range(0, 360, 15) if deg else [0]:
                theta, phi = np.deg2rad([deg, heading])
                d = np.array(
                    [
                        np.sin(theta) * np.cos(phi),
                        np.cos(theta),
                        np.sin(theta) * np.sin(phi),
                    ]
                )
                src = (probe + distance * d).astype("f")
                ray = np.broadcast_to(-d, src.shape).astype("f")
                a = surf.scene.run(src, ray, query="DISTANCE")
                b = fabric.scene.run(src, ray, query="DISTANCE")
                h = probe[:, 1] + (distance - a) * d[1]
                result[f"{side}-{deg}-{heading}"] = {
                    "samples": len(src),
                    "misses": int(np.sum(a > 2 * distance)),
                    "fabric": int(np.sum(b < a)),
                    "deep": int(np.sum(h < lo[1] + (hi[1] - lo[1]) / 3)),
                }
    return result


def audit(path):
    from core.groom.inspection import clearance, crown, paths, surface

    m, profile = decode(path)
    pieces = [*HAIR, *[k for k in ("VolumeL", "VolumeR") if k in m]]
    return {
        "topology": {k: surface(m[k]) for k in ["Skin", *pieces, "Ribbons"]},
        "cap": crown(m, profile["marks"]["pupilL"][1]),
        "detached": paths(m, ["Cap", *pieces, "Band", "Ribbons"], ["Cap"])["detached"],
        "through": clearance(m, LOCKS, profile),
        "folds": poses(m["Skin"], profile),
        "eyes": eyes(path, m, profile),
        "bite": bite(m, profile),
        "underside": underside(m),
        "sections": section_metrics(m),
    }


def regressions(result, envelope, max_reversal=0.09):
    errors = []
    for name, record in {
        **result["topology"],
        "Cap": result["cap"]["topology"],
    }.items():
        for key in ("foldedQuads", "invalidEdges", "pinches", "zeroArea", "unused"):
            if record[key]:
                errors.append(f"{name} {key} {record[key]}")
        if name in HAIR and record["openEdges"]:
            errors.append(f"Open section on {name}")
    if result["cap"]["through"] or result["cap"]["overhead"]["uncovered"]:
        errors.append("Uncovered scalp")
    if result["detached"]:
        errors.append("Unattached locks or bows " + str(result["detached"]))
    for key, items in result["through"].items():
        if items:
            errors.append(f"{key} hair crossing {list(items)}")
    errors.extend(face_errors(result))
    for key, probe in result.get("underside", {}).items():
        if (
            probe["misses"]
            or probe["fabric"]
            or (key.endswith("-0-0") and probe["deep"])
        ):
            errors.append(f"Exposed tie in {key}")
    for name, row in result["sections"].items():
        if row["max"] > envelope + 0.001:
            errors.append(f"{name} exceeded thickness budget")
        if not 0 < row["tipDegrees"] <= 36:
            errors.append(f"{name} blunt tip")
        if row["reversal"] > max_reversal:
            errors.append(f"{name} repeated short bends")
    return errors
