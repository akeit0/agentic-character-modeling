"""Independent checks shared by proposals, archived models and final exports."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from core.face.silhouette import Surface, sections
from core.face.skindisk import loops


def separation(a, b):
    """Certified positive lower bound from a separating plane, in mesh units.

    A zero is inconclusive: convex hull overlap does not prove contact.
    """
    common = np.mean(a, 0)
    a, b = a - common, b - common
    # n dot a <= low <= high <= n dot b. Bound n in an infinity ball.
    system = np.vstack(
        [
            np.c_[a, -np.ones(len(a)), np.zeros(len(a))],
            np.c_[-b, np.zeros(len(b)), np.ones(len(b))],
        ]
    )
    solution = linprog(
        [0, 0, 0, 1, -1],
        A_ub=system,
        b_ub=np.zeros(len(system)),
        bounds=[(-1, 1)] * 3 + [(None, None)] * 2,
        method="highs",
    )
    if not solution.success:
        raise ValueError("Could not test the proposed contact")
    n = solution.x[:3]
    if np.linalg.norm(n) < 1e-9:
        return 0.0
    n /= np.linalg.norm(n)
    return max(0.0, float((b @ n).min() - (a @ n).max()))


def link_gaps(parts, rig, spec):
    name = spec["part"]
    part = parts[name]
    f = part.f
    edge = f[:, [0, 1, 1, 2]].reshape(-1, 2)
    _, labels = connected_components(
        coo_matrix((np.ones(len(edge)), edge.T), shape=(len(part.p),) * 2),
        directed=False,
    )
    pins = {rec["pin"]: rec["vertices"][0] for rec in rig["mounts"][name]}

    def component(index):
        return part.p[labels == labels[index]]

    pin = component(pins[spec["anchor"]])
    result = {}
    for k in spec["rails"]:
        rail = rig["rails"][k]
        if rail["name"] != name:
            raise ValueError("Attachment and tested rail are in different meshes")
        piece = component(rail["ids"][0][0])
        result[k] = round(separation(pin, piece) * rig["scale"] * 1000, 4)
    return result


def signed_seal(part):
    """Measure the anterior contact loop in neutral. Positive Y is down."""
    rings = [part.p[loop] for loop in loops(part.f)]
    if not rings:
        raise ValueError("No identifiable lip seal")
    lip = max(rings, key=lambda q: q[:, 2].mean())
    x = lip[:, 0]
    i, j = x.argmin(), x.argmax()
    if not x[i] < 0 < x[j]:
        raise ValueError("Lip seal does not cross the midline")
    center = np.abs(x).min()
    y = np.median(lip[abs(x) <= center + 0.0001, 1])
    return np.array([lip[i, 1] - y, lip[j, 1] - y])


def oblique(skin, levels, scale):
    """Return the owner and the depth deficit of both oblique supports.

    A chord between two sections is a diagnostic, not a target surface.
    """
    lo, hi = levels
    rows = np.linspace(lo, hi, max(3, round(hi - lo) + 1))
    support = []
    for h, cut in zip(rows, sections(skin, rows), strict=True):
        row = [float(h)]
        for sign in [-1, 1]:
            q = cut[
                (sign * cut[:, 0] > 5) & (sign * cut[:, 0] < 141) & (cut[:, 2] > 42)
            ]
            if not len(q):
                raise ValueError("No oblique support at " + str(h))
            depth = (q[:, 0] * sign + q[:, 2]) / np.sqrt(2.0)
            i = depth.argmax()
            row.extend([q[i, 0], depth[i]])
        support.append(row)
    data = np.asarray(support)
    result = {
        "columns": ["y", "leftX", "leftSupport", "rightX", "rightSupport"],
        "rows": data.round(4).tolist(),
    }
    for side, j in [("left", 2), ("right", 4)]:
        gap = (np.linspace(data[0, j], data[-1, j], len(rows)) - data[:, j]) * scale
        i = gap.argmax()
        result[side] = {
            "peakPx": round(float(gap[i]), 4),
            "y": float(rows[i]),
            "x": float(data[i, j - 1]),
        }
    return result


def runs(mask):
    m = np.r_[False, mask, False].astype(int)
    return np.column_stack(
        (np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0])
    )


def changes(before, after, path):
    """Compare the whole first hit, including areas outside the edited feature.

    A coloured pixel locates a change. It carries no judgement of quality.
    """
    from PIL import Image, ImageDraw

    names = sorted((set(before) | set(after)) - {"OverhangL", "OverhangR"})
    missing = sorted(set(before) - set(after))
    scenes = []
    for parts in (before, after):
        keep = [k for k in names if k in parts]
        scenes.append(
            (
                Surface([parts[k] for k in keep]),
                np.array([names.index(k) + 1 for k in keep] + [0]),
            )
        )
    board = Image.new("RGB", (4 * 360, 520), "#f6f4ef")
    pen = ImageDraw.Draw(board)
    summary = {}
    for i, (yaw, step, y0) in enumerate(
        [(0, 2, -48), (-45, 2, -48), (90, 2, -48), (180, 2, -48), (0, 5, -90)]
    ):
        width = 288
        dx = width * step / 2
        x, y = np.meshgrid(np.arange(-dx, dx, step), y0 + np.arange(476) * step)
        samples = []
        for scene, lookup in scenes:
            o, d = scene.rays(x, y, yaw)
            hit = scene.scene.run(o - 1000 * d, d, output=1)
            samples.append((lookup[hit["geomID"]], hit["tfar"]))
        (a, az), (b, bz) = samples
        rgb = np.zeros((len(a), 3), np.uint8)
        rgb[:] = [246, 244, 239]
        rgb[(a != 0) | (b != 0)] = [193, 199, 200]
        moved = (a == b) & (a != 0) & (abs(az - bz) > 0.5)
        changed = (a != b) & (a != 0) & (b != 0)
        erased = (a != 0) & (b == 0)
        added = (a == 0) & (b != 0)
        for mask, color in [
            (moved, [27, 139, 145]),
            (changed, [123, 75, 164]),
            (erased, [217, 82, 53]),
            (added, [33, 82, 174]),
        ]:
            rgb[mask] = color
        board.paste(Image.fromarray(rgb.reshape(476, width, 3)), (width * i, 33))
        label = f"{yaw:+} deg" if step == 2 else "full / 0 deg"
        pen.text((width * i + 14, 10), label, fill="#183948")
        summary[label] = {
            "grid": [float(-dx), y0, step],
            "lost": int(erased.sum()),
            "new": int(added.sum()),
            "owner": int(changed.sum()),
            "depth": int(moved.sum()),
            "affected": [
                key
                for j, key in enumerate(names, 1)
                if (((a == j) | (b == j)) & ((a != b) | moved)).any()
            ],
        }
    board.save(path)
    return {"views": summary, "missingParts": missing}


def inspect(parts, rig, chart, probes):
    """Probes describe observations, never the intended deformation."""
    s = chart["scale"]
    o = np.asarray(chart["origin"])
    metrics = {}
    pending = []
    observations = {}
    if "cheekLevels" in probes:
        values = oblique(parts["Skin"], probes["cheekLevels"], s)
        observations["oblique"] = values
        for k in ("left", "right"):
            metrics[k + "Cheek45Px"] = values[k]["peakPx"]
    if "ridgeLevels" in probes:
        skin = parts["Skin"]
        levels = np.asarray(probes["ridgeLevels"], float)
        peak = np.array([q[np.argmax(q[:, 2])] for q in sections(skin, levels)])
        center = Surface([skin]).hit(np.zeros(len(levels)), levels)
        if not np.isfinite(center).all():
            raise ValueError("The nasal midline left the skin")
        observations["ridge"] = (
            np.c_[levels, center, peak[:, 0], peak[:, 2]].round(4).tolist()
        )
        metrics["ridgeOvertakePx"] = (
            np.maximum(0, (peak[:, 2] - center) * s).round(3).tolist()
        )
        if (
            "ridgeHalfWidth" in probes
            and (abs(peak[:, 0]) > probes["ridgeHalfWidth"]).any()
        ):
            pending.append("ridge.owner")
    if "seal" in probes:
        y = np.array(probes["seal"], float)[:, 1]
        target = y[[0, 2]] - y[1]
        actual = signed_seal(parts["Contact"]) * s
        observations["seal"] = {
            "target": target.tolist(),
            "actual": actual.round(3).tolist(),
        }
        metrics["sealErrorPx"] = (actual - target).round(3).tolist()
        if (np.sign(actual) != np.sign(target)).any():
            pending.append("seal.direction")
    for probe in probes.get("stripes", []):
        label = probe["id"]
        x, low, high = probe["line"]
        scene = Surface([parts[k] for k in probe["parts"]])
        y = np.arange(low, high, 0.125)
        hits = np.isfinite(scene.hit((x - o[0]) / s, (y - o[1]) / s))
        spans = np.asarray(runs(hits)) * 0.125 + low
        observations[label] = spans.tolist()
        error = abs(len(spans) - len(probe["intervals"]))
        metrics[label + "RunCount"] = error
        if error:
            pending.append(label + ".intervals")
        else:
            metrics[label + "BoundaryPx"] = (
                (spans - np.array(probe["intervals"])).round(3).tolist()
            )
    for link in probes.get("connections", []):
        for k, gap in link_gaps(parts, rig, link).items():
            metrics[k + "GapMm"] = gap
            if gap > 0:
                pending.append(k + ".separated")
            else:
                pending.append(k + ".contactUnverified")
    if "neckLevels" in probes:
        from .projection import limits

        h = np.arange(*probes["neckLevels"], 0.5)

        def edge(k):
            return limits((parts[k].p, parts[k].f), h)

        x = edge("Skin")
        x = np.where(np.isfinite(x), x, edge("Torso"))
        if not np.isfinite(x).all():
            raise ValueError("Missing support across the neck join")
        width = x[:, 1] - x[:, 0]
        # Only investigate a local narrowing between two wider stations.
        dip = (
            np.minimum(
                np.maximum.accumulate(width), np.maximum.accumulate(width[::-1])[::-1]
            )
            - width
        )
        metrics["neckIndentPx"] = round(float(dip.max() * s), 3)
        observations["neck"] = np.c_[h, x, width].round(3).tolist()
    return {"metrics": metrics, "review": pending, "observed": observations}
