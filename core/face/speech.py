"""An oral vestibule driven by the actual two margins of an opening."""

import numpy as np

from ..mesh import Mesh, blend, gaussian, smooth
from .articulation import Opening, align_arch, lower_face
from .shapes import grid, join, radial_grid


def strip(p, c):
    return Mesh(p.reshape(-1, 3), grid(*p.shape[:2]), c.reshape(-1, 3))


def fit_lips(chart, mesh):
    """Resolve depth on each posed opening, including a paired closed seam."""
    from ..fair import smooth_z

    spec = chart.cfg["mouth"]
    cfg = spec["fair"]
    edge = chart.lips
    # The neck and jaw solve has free boundary conditions at openings.
    # Use one material position at the closed rim before posing it.
    mesh.p[edge] = mesh.p[edge].mean(axis=0)
    x, y, z = mesh.p.T
    weight = (
        smooth(*cfg["side"], abs(x))
        * smooth(*cfg["upper"], y)
        * smooth(*cfg["lower"], y)
        * smooth(*cfg["depth"], z)
    )
    weight[edge.ravel()] *= cfg["rim"]
    center, corner = cfg["span"]
    link = cfg["compression"]
    pad = (
        smooth(*link["upper"], y)
        * smooth(*link["lower"], y)
        * smooth(*cfg["depth"], z)
        * smooth(link["extent"], 1, abs(x))
    )

    lip = cfg["lowerLip"]
    roll = (
        smooth(*lip["upper"], y)
        * smooth(*lip["lower"], y)
        * smooth(lip["extent"], 0, abs(x))
        * smooth(*cfg["depth"], z)
    )

    def solve(key):
        # In a pursed mouth the surface travels further over a shorter
        # distance. Spread that change across the full moving aperture.
        width = spec["keys"][key][0]
        hold = smooth(*cfg["narrow"], width)
        zone = 1 - hold * smooth(cfg["median"], 0, abs(x))
        strength = (center + (corner - center) * zone) * weight
        # Shortening the interval below the nose or protruding the
        # mouth compresses the transition. Let the deformation extend
        # onto both lips without changing their planar aperture.
        _, up, low, _, _, _, push = spec["keys"][key]
        load = max(-up / link["lift"], abs(push) / link["projection"])
        flex = pad * link["span"] * np.sqrt(smooth(0, 1, load))
        release = roll * lip["span"] * smooth(0, lip["stroke"], max(abs(up), 0.5 * (low - up)))
        strength = (strength**4 + flex**4 + release**4) ** 0.25
        v = mesh.p + mesh.morph.get(key, 0)
        return smooth_z(v, chart.tri, strength, edge if key == "rest" else None, paired=True)

    base = solve("rest")
    for key in spec["keys"]:
        if key != "rest":
            mesh.morph[key] = solve(key) - base
    mesh.p = base
    lower_face(chart, mesh)
    mesh.n = None


def roll_lower_lip(mesh, chart):
    """Round the moving skin between the lip and the rotating mandible.

    The height solve happens after transfer to the final cage. Neither the
    oral seam nor the neutral mouth is allowed to move.
    """
    from ..fair import smooth_z

    poses = chart.cfg["mouth"]["keys"]
    cfg = chart.cfg["mouth"]["mandible"]["roll"]
    x, y, z = mesh.p.T
    width = (
        cfg["width"]
        * smooth(*cfg["upper"], y)
        * smooth(*cfg["lower"], y)
        * smooth(*cfg["side"], abs(x))
        * smooth(*cfg["depth"], z)
    )
    width[chart.lips.ravel()] = 0
    for key, row in poses.items():
        scale = smooth(*cfg["open"], row[4])
        if scale > 0:
            q = mesh.p + mesh.morph[key]
            # The skin below an open mouth turns with the mandible. Fair
            # its depth in that frame, preserving the actual incisor arc.
            R = Opening.read(chart).swing(key).rotation
            q[:, 1:] = q[:, 1:] @ R.T
            out = smooth_z(q, mesh.f, width * scale, paired=True)
            offset = out - q
            offset[:, 1:] = offset[:, 1:] @ R
            mesh.morph[key] += offset


def fit_wall(mesh, span, config):
    """Redistribute the wall in every pose with two immovable boundaries."""
    from .reflow import relax

    active = np.ones(len(mesh.p), bool)
    active[:span] = False
    active[-span:] = False

    def slide(p):
        return relax(p, mesh.quads, active, **config)

    rest = slide(mesh.p)
    mesh.morph = {k: slide(mesh.p + d) - rest for k, d in mesh.morph.items()}
    mesh.p = rest
    mesh.n = None


def palate(chart, m, materials, spec, tooth_samples=29, tongue_samples=(10, 25)):
    chart = Opening.read(chart)
    recess = chart.mandible["recess"]
    rear = recess - 0.345
    chamber = spec.get("depth", 1.09) - 1.09 + rear
    turn = spec.get("turn", 0.154)
    skin = m["Skin"]
    index = chart.lips
    size = chart.reach
    edge = skin.p[index]
    center = edge[0, len(edge[0]) // 2].copy()

    def part(key):
        rim = (edge - center) / size
        if key != "rest":
            rim += skin.morph[key][index] / size
        lift, fall = rim[:, len(rim[0]) // 2, 1]
        height = fall - lift
        setback = max(0.0, rim[0, len(rim[0]) // 2, 2] - rim[1, len(rim[0]) // 2, 2])
        depth_offset = chamber + 0.72 * setback
        opening = height * 0.47 + fall * 0.53
        inside = {}
        # Roll the cut edge inward. Do not model lips as an opaque plane
        # floating in front of a smile. Every seam follows the cut.
        front = np.vstack([rim[0], rim[1, -2:0:-1]])
        n = len(rim[0])
        angle = np.arange(2 * n - 2) * np.pi / (n - 1)
        angle += 0.217 * np.sin(2 * angle)
        wall_top = min(-0.54, lift - 0.19)
        wall_base = max(0.80, fall + 0.16)
        middle = (wall_top + wall_base) / 2
        half = (wall_base - wall_top) / 2
        breadth = max(1.53, np.max(abs(front[:, 0])) + 0.14)
        wall = np.stack(
            [
                -breadth * np.cos(angle),
                middle - half * np.sin(angle),
                -1.09 - depth_offset - 0.45 * np.cos(angle) ** 2,
            ],
            -1,
        )

        # Round the inside of the lip before widening to the oral vault.
        depth = np.linspace(0, 1, max(4, round(len(front) / 8)) + 1) ** 1.32
        roll = []
        for z in depth:
            q = z * (0.332 + 0.668 * smooth(0, 0.47, z))
            v = blend(front, wall, q)
            v[:, 2] = (1 - z) * front[:, 2] + z * wall[:, 2]
            v[:, 1] -= turn * np.sin(np.pi * z) * np.sin(2 * angle) * np.cos(angle)
            roll.append(v)
        roll = np.stack(roll)
        tint = smooth(0.38, 1.05, abs(front[:, 0]))
        ring = np.stack(
            [
                blend(np.asarray(spec["edge"]), spec["shadow"], tint * 0.76),
                blend(np.asarray(spec["corner"]), spec["shadow"], tint * 0.82),
                *[blend(np.asarray(spec["deep"]), spec["shadow"], tint * 0.64)] * (len(roll) - 2),
            ]
        )
        inside["Contact"] = Mesh(
            roll.reshape(-1, 3), grid(len(roll), len(front), True), ring.reshape(-1, 3)
        )
        disk, f = radial_grid(max(7, round(len(wall) / 8)), len(wall))
        radius = np.linalg.norm(disk, axis=1)
        phi = np.arctan2(disk[:, 1], disk[:, 0])
        phi += 0.217 * np.sin(2 * phi)
        vault = np.stack(
            [
                -breadth * np.cos(phi) * radius,
                middle - half * np.sin(phi) * radius,
                -1.52 - depth_offset + (0.43 - 0.45 * np.cos(phi) ** 2) * radius**2,
            ],
            axis=1,
        )
        inside["Oral"] = Mesh(
            vault,
            f,
            blend(
                np.asarray(spec["deep"]),
                spec["shadow"],
                smooth(0.34, -0.53, vault[:, 1] - opening * 0.31),
            ),
        )
        arches = []
        for bottom in (0, 1):
            a = np.linspace(-1, 1, tooth_samples)[None, :]
            # A curved arch with a round cutting edge. Space rows along
            # the section rather than oversampling the thin bevel.
            outline = [[-0.42, -0.055], [-0.22, 0], [-0.085, 0.016], [0, 0], [-0.078, -0.137]]
            if tooth_samples < 20:
                outline.pop(1)
            v, z = np.asarray(outline).T[:, :, None]
            x = np.broadcast_to(a * 1.22, (len(v), a.size))
            # Subtle paired crowns, toned down towards the canines.
            cusp = 0.0054 * np.cos(16.9 * x) * gaussian(x, 0.71)
            crest = -chart.mandible.get("edge", spec.get("incisors", 0.111)) - 0.091 * x * x - cusp
            y = crest + v if not bottom else 0.154 - v + 0.021 * x * x
            depth = (
                -recess - 0.51 * x * x + z - cusp * 0.5 - (0.245 - 0.56 * v + 0.21 * x * x) * bottom
            )
            color = blend(
                np.array(spec["pearl"]),
                spec["flank"],
                smooth(0.19, 1.24, abs(x)) * 0.94,
            )
            color = blend(
                color,
                spec["deep"],
                np.clip(
                    0.65 * smooth(-0.04, -0.32, v) + 0.102 * bottom + 0.023 * np.cos(16.9 * x),
                    0,
                    0.94,
                ),
            )
            points = np.stack([x, y, depth], -1)
            if bottom:
                swing = chart.swing(key)
                points = (swing(center + size * points) - center) / size
            arches.append(strip(points, color))
        arches[1].f = arches[1].f[:, ::-1]
        inside["Teeth"] = join(*arches)
        rows, columns = tongue_samples
        t = np.linspace(0, 1, rows)[:, None]
        x = np.tile(np.linspace(-1.44, 1.44, columns), (rows, 1))
        # The tongue fills the floor behind the incisors. Its crest is
        # measured relative to the aperture. Avoid a detached floating oval.
        mark = spec["crest"].get(key, 0.45)
        rise = lift + height * mark
        curve = 0.24 * x**2 + 0.04 * x**4
        y = rise + curve + np.maximum(0.78, fall - rise + 0.32) * t
        lower = arches[1].p.reshape(len(v), a.size, 3)
        at = lower[0, :, 0]
        incisor = np.interp(x, at, lower[:, :, 1].min(0))
        back = np.interp(x, at, lower[:, :, 2].min(0)) - 0.18
        back -= 0.7 * np.maximum(0, x * x - at[-1] ** 2)
        base = -recess - 0.23 - 0.50 * x * x - setback * 0.13 - 0.07 * (1 - t) ** 2
        z = base + smooth(1.02, 0.15, incisor - y) * (np.minimum(base, back) - base) - 0.095 * t**2
        tongue = blend(
            np.array(spec["tongue"]),
            spec["highlight"],
            gaussian(t - 0.62, 0.64) * gaussian(x, 1.08),
        )
        tongue = blend(
            tongue, spec["deep"], 0.12 * smooth(0.14, 0, t) + 0.22 * smooth(0.74, 1.38, abs(x))
        )
        inside["Tongue"] = strip(np.stack([x, y, z], -1), tongue)
        for shape in inside.values():
            shape.p = center + size * shape.p
        return inside

    rest = part("rest")
    for name in chart.travel:
        if name == "rest":
            continue
        for k, shape in part(name).items():
            rest[k].morph[name] = shape.p - rest[k].p
    align_arch(chart, rest["Teeth"], slice(len(rest["Teeth"].p) // 2, None))
    from ..mesh import split
    from .corners import as_panels

    for k in ["Contact", "Tongue", "Teeth"]:
        v = as_panels(rest[k])
        if k == "Contact" and spec.get("reflow"):
            fit_wall(v, 2 * (len(index[0]) - 1), spec["reflow"])
        v.f = split(v.p, v.quads, list(v.morph.values()))
        as_panels(v)
        v.n = None
    for obj in rest.values():
        if obj.quads is not None:
            obj.pairs = len(obj.quads)
    m.update(rest)
    materials.update({k: {"unlit": True} for k in rest})


def lining(m):
    """Treat the mouth lining as a tube between two exact material cuts."""
    from .corners import animation
    from .stitches import boundary, stitch
    from .topology import ratio

    bore = m["Contact"]
    n = len(boundary(m["Oral"].f))
    report = {k: stitch(bore, m[k], n) for k in ("Skin", "Oral")}
    for name in ("Contact", "Teeth", "Tongue"):
        obj = m[name]
        stats = animation(obj, obj.quads, ["", *obj.morph], {})
        stats["aspectMax"] = float(
            max(ratio(obj.p + v, obj.f).max() for v in (0, *obj.morph.values()))
        )
        if stats["folds"] or stats["aspectMax"] > 10:
            raise ValueError(f"Distorted {name} cells {stats}")
        report[name] = stats
    return report
