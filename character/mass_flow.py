"""Joint, untextured hair masses. No dependency on the detailed lock layout."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import factorized

from core.expressions import mix
from core.face.ocular import displaced
from core.glb import export
from core.groom.fibre_contact import Support
from core.mesh import Mesh, cells, smooth, split, unit

from .base import bind, portrait
from .body import attach, boundary
from .hair_map_check import sample_rail
from .wear import dress


def paths(spec, steps):
    """Shared longitudinal stations, independent of image height."""
    center, part, outer, rear = (
        np.asarray(spec[k], float) for k in ("center", "part", "outer", "rear")
    )
    fork, free = spec["fork"], spec["free"]
    f = len(center) - 1

    def curve(p):
        start = p[1] - p[0]
        if p is outer:
            start[1] = 0
        return CubicSpline(np.arange(len(p)), p, bc_type=((1, start), "natural"))(
            np.arange((len(p) - 1) * steps + 1) / steps
        )

    def split(p, i, tail):
        return np.vstack([p[: i * steps], curve(tail)])

    c, a, b = map(curve, (center, part, outer))
    w = split(c, fork, np.vstack([center[fork], spec["inside"], part[f]]))
    edge = split(b, free, np.vstack([outer[free], spec["hem"]]))
    # A continuous elliptical section turns from either temple to the nape.
    radius, back = curve(rear).T
    x, y, z = edge.T
    sin = np.divide(x, radius, out=np.zeros_like(x), where=radius > 0)
    if np.max(sin) >= 1:
        raise ValueError("The side edge must be inside the lateral silhouette")
    start = np.arcsin(sin)
    start[0] = start[1]
    depth = (z - back) / (1 + np.cos(start))
    theta = start[:, None] + (np.pi - start[:, None]) * np.linspace(0, 2, 41)
    rear = np.stack(
        [
            radius[:, None] * np.sin(theta),
            np.broadcast_to(y[:, None], theta.shape),
            back[:, None] + depth[:, None] * (1 + np.cos(theta)),
        ],
        -1,
    )
    across = np.linspace(0, 1, rear.shape[1])
    knots, hem, crown = np.array(spec["rearBanks"]).T
    end, crest = CubicSpline(knots, np.c_[hem, crown], bc_type="natural")(across).T
    t = np.linspace(0, 1, len(rear))[:, None]
    # Plant the rear fan along both banks of the part, allowing the
    # crown to spread in depth before its free lengths turn downward.
    part_length = spec["crownLength"]
    along = 1 - abs(2 * across - 1)
    offset = part_length * along[None, :] * smooth(0.46, 0, t)
    run = outer[0, 2] - rear[:, :, 2]
    rear[:, :, 1] += offset * (2 * run + offset) / (2 * spec["crownRadius"])
    rear[:, :, 2] -= offset
    rear += (
        unit(
            rear
            - np.stack(
                [np.zeros_like(y), np.minimum(y, 205), np.full_like(y, -12)], axis=1
            )[:, None]
        )
        * crest[None, :, None]
        * smooth(0.14, 0.56, t)[..., None]
    )
    rear[:, :, 1] += (end - end[0])[None, :] * smooth(0.64, 1, t)
    rear[:, 0] = edge
    rear[:, -1] = edge * [-1, 1, 1]

    def arch(l, r, n, amount):
        u = np.linspace(0, 1, n + 1)[None, :, None]
        span = np.linalg.norm(r - l, axis=1)
        p = l[:, None] * (1 - u) + r[:, None] * u
        axis = unit(p - [0, 205, -12])
        # At the part, pair the sides on the same sagittal curve.
        lift = amount * (1 - np.exp(-span / (amount * 5)))
        return p + lift[:, None, None] * 4 * u * (1 - u) * axis

    lift = spec["arch"]
    mid = arch(c * [-1, 1, 1], c, 10, lift[0])
    mid[:, :, 0] += (
        smooth(f * 0.53, f, np.arange(len(c)) / steps)[:, None] * spec["peak"][0]
    )
    mid[:, :, 1:] += smooth(f * 0.53, f, np.arange(len(c)) / steps)[:, None, None] * (
        spec["peak"][1:] - center[-1, 1:]
    )
    wing = arch(w, a[: len(w)], 6, lift[1])
    side = arch(a, b, 6, lift[2])
    # Two real crests rise on either side of the sagittal part.
    u = np.linspace(0, 1, side.shape[1])[None, :]
    x = side[:, :, 0]
    rise = spec["rise"] * np.sin(np.pi * u) * x / 26 * np.exp(0.5 - 0.5 * (x / 26) ** 2)
    side[:, :, 1] -= rise * smooth(0.38, 0.16, np.linspace(0, 1, len(side)))[:, None]

    def reflect(p):
        return p[:, ::-1] * [-1, 1, 1]

    return [mid, wing, side, rear, reflect(side), reflect(wing)]


def registry(grids):
    # Only the intentionally co-located control vertices share a degree of freedom.
    sizes = [p.shape[:2] for p in grids]
    data = np.vstack([p.reshape(-1, p.shape[-1]) for p in grids])
    _, first, ids = np.unique(
        data.round(7), axis=0, return_index=True, return_inverse=True
    )
    chunks = np.split(ids.ravel(), np.cumsum([np.prod(s) for s in sizes])[:-1])
    return data[first], [v.reshape(s) for s, v in zip(sizes, chunks, strict=True)]


def rows(idx, coef, n):
    idx = idx.reshape(-1, idx.shape[-1])
    return coo_matrix(
        (
            np.broadcast_to(coef, idx.shape).ravel(),
            (np.repeat(np.arange(len(idx)), idx.shape[1]), idx.ravel()),
        ),
        shape=(len(idx), n),
    ).tocsr()


def elastic(seed, grids, reach):
    """Discretize physical lengths, bending and change of transverse direction."""
    n = len(seed)
    bend = []
    twist = []
    bonds = []
    weights = []
    for grid in grids:
        q = seed[grid]
        ds = np.linalg.norm(np.diff(q, axis=0), axis=-1).clip(1)
        i, j = 1 / ds[:-1], 1 / ds[1:]
        scale = 2 / (ds[:-1] + ds[1:])
        a = rows(
            np.stack([grid[:-2], grid[1:-1], grid[2:]], -1),
            (np.stack([i, -i - j, j], -1) * scale[..., None]).reshape(-1, 3),
            n,
        )
        bend.append(a * reach**2)
        # Change of curvature along the same fibre.
        cols = grid.shape[1]
        bend.append(
            diags(1 / ds[1:-1].ravel()) @ (a[cols:] - a[:-cols]) * reach**3 * 0.55
        )
        left, right = grid[:, :-1], grid[:, 1:]
        transverse = rows(np.stack([left, right], -1), [-1.0, 1.0], n)
        length = np.linalg.norm(transverse @ seed, axis=1)
        bar = diags(1 / length.clip(4)) @ transverse
        m = cols - 1
        valid = (length[m:] > 4) & (length[:-m] > 4)
        twist.append(
            (diags(1 / ds[:, :-1].ravel()) @ (bar[m:] - bar[:-m]))[valid]
            * reach**2
            * 0.55
        )
        for l, r, w in [
            (grid[:-1], grid[1:], 2.0),
            (left, right, 1.6),
            (left[:-1], right[1:], 0.8),
            (left[1:], right[:-1], 0.8),
        ]:
            edge = rows(np.stack([l, r], -1), [-1.0, 1.0], n)
            bonds.append(edge)
            weights.extend([w] * edge.shape[0])
    return (
        vstack(bend).tocsr(),
        vstack(twist).tocsr(),
        vstack(bonds).tocsr(),
        np.array(weights),
    )


def support(meshes, profile):
    obstacles = []
    for name in ("Skin", "Lashes", "Brows", "Fold", "Ears", "Torso"):
        if name not in meshes:
            continue
        mesh = meshes[name]
        if name in ("Ears", "Torso"):
            obstacles.append((mesh.p, mesh.f))
            continue
        for mood in ["", *profile["expressions"]]:
            for blink in (0, 0.5, 1):
                w = mix(profile, {mood: 1}, {}, [blink, blink], 0)
                obstacles.append(displaced(mesh, w))
    return Support(obstacles)


def radial(p):
    axis = p.copy()
    axis[:, 1] = np.minimum(p[:, 1] - 205, 0)
    axis[:, 2] += 12
    return unit(axis)


def gap(surface, p):
    d = radial(p)
    dist = surface.scene.run(
        (p + 650 * d).astype("f"), (-d).astype("f"), query="DISTANCE"
    )
    return np.where((dist >= 0) & (dist < 1000), dist - 650, np.inf)


def lining(grid, seed, spec):
    thickness = np.full(len(seed), spec["thickness"])
    back = grid[3]
    u = np.linspace(-1, 1, back.shape[1])
    # The return surface narrows together with the outer banks. Width
    # across the last row would leave a flat shelf in profile.
    t = np.linspace(0, 1, len(back))[:, None]
    thickness[back] += spec["lining"] * smooth(0.71, 0.93, t) * (1 - u**6)
    for g in grid:
        fall = smooth(0.87, 1, np.linspace(0, 1, len(g)))[:, None]
        thickness[g] = spec["rim"] + (thickness[g] - spec["rim"]) * (1 - fall)
    return thickness


def observations(seed, grids, samples, clearances):
    """Visible banks correspond by travel across AND down the image."""
    mid, _, a, back, b, _ = grids
    targets = []
    for sign, edges in [
        (-1, (mid[:, 0], b[:, -1], b[:, 0])),
        (1, (mid[:, -1], a[:, 0], a[:, -1])),
    ]:
        for key, ids in zip(["center", "arc", "rise"], edges, strict=True):
            path = samples[key + ("L" if sign < 0 else "R")]
            v = np.array([sign, 1])
            s = path @ v
            t = seed[ids, :2] @ v
            active = (t >= s[0]) & (t <= s[-1]) & (np.arange(len(t)) < len(t) * 0.75)
            xy = np.column_stack([np.interp(t[active], s, c) for c in path.T])
            targets.append((ids[active], xy))
    for spec in clearances:
        sign = spec["side"]
        rows_ = np.asarray(spec["rows"])
        y = (rows_[:, 0] - spec["origin"][1]) / spec["scale"]
        x = (rows_[:, 1 if sign > 0 else 2] - spec["origin"][0]) / spec["scale"]
        ids = back[np.arange(len(back)), np.argmax(seed[back, 0] * sign, axis=1)]
        h = seed[ids, 1]
        keep = (h >= y.min()) & (h <= y.max())
        targets.append((ids[keep], np.c_[np.interp(h[keep], y, x), h[keep]]))
    return targets


def separation(grids, seed, spec, steps):
    """Both sides of an opening yield. Keep a widening slot in depth
    between the descending ear lock and the underside turning rearward."""
    _, _, right, back, left, _ = grids
    begin = spec["free"] * steps
    ids = np.vstack(
        [
            np.c_[side[begin + 1 :, k], back[begin + 1 :, -1 - k]]
            for side, k in ((right, -1), (left, 0))
        ]
    )
    size, length = spec["forkRoom"]
    travel = (seed[ids, 1].min(1) - seed[back[begin, 0], 1]).clip(0)
    clearance = size * (1 - np.exp(-travel / length))
    return rows(ids, [1.0, -1.0], len(seed)), clearance


def solve(spec, samples, clearances, surface, steps):
    seed, grids = registry(paths(spec, steps))
    n = len(seed)
    bend, twist, edge, weights = elastic(seed, grids, spec["reach"])
    pins = np.ones((n, 3))
    load = seed.copy()
    load[:, 1] += 0.55
    for ids, xy in observations(seed, grids, samples, clearances):
        np.add.at(load[:, :2], ids, xy * 6)
        np.add.at(pins[:, :2], ids, 6)
    for grid in grids:
        for line in (grid[0], grid[-1]):
            ids = np.unique(line)
            load[ids] += seed[ids] * 120
            pins[ids] += 120
    # The direction out of the part is a boundary condition.
    roots = np.vstack([g[:2].T for g in grids])
    clamp = rows(roots, [-1.0, 1.0], n)
    rest = np.linalg.norm(edge @ seed, axis=1)
    bonds = diags(weights) @ edge
    base = 520 * (clamp.T @ clamp) + bend.T @ bend + twist.T @ twist + edge.T @ bonds
    thickness = lining(grids, seed, spec)
    p = seed.copy()
    report = []
    # Local projection of rest lengths, global solve for all sheets.
    # Keep only the contacts that oppose an inward step.
    fixed = load + 520 * (clamp.T @ (clamp @ seed)) + 0.25 * (twist.T @ (twist @ seed))
    sep, target = separation(grids, seed, spec, steps)
    active = None
    for _ in range(65):
        distance = gap(surface, p) - thickness
        need = 2.8 - distance
        contact = need > 0
        closing = (sep @ p[:, 2]) < target
        mask = np.r_[contact, closing]
        if active is None or not np.array_equal(active, mask):
            active = mask
            touching = sep[closing]
            order = 180 * (touching.T @ touching)
            factors = [
                factorized(
                    (
                        base + diags(w + contact * 35.0) + (order if j == 2 else 0)
                    ).tocsc()
                )
                for j, w in enumerate(pins.T)
            ]
        rhs = fixed + bonds.T @ (unit(edge @ p) * rest[:, None])
        rhs[contact] += 35 * (p[contact] + radial(p[contact]) * need[contact, None])
        rhs[:, 2] += 180 * touching.T @ target[closing]
        q = np.column_stack([f(b) for f, b in zip(factors, rhs.T, strict=True)])
        move = np.max(np.linalg.norm(q - p, axis=1))
        report.append([float(move), float(distance.min())])
        p = q
        if move < 0.002:
            break
    return p, grids, thickness, report


def subdivide(pos, grids, thickness, across=4):
    patches = []
    thick = []
    for g in grids:
        u = np.arange(g.shape[1])
        t = np.linspace(0, u[-1], u[-1] * across + 1)
        patches.append(CubicSpline(u, pos[g], axis=1, bc_type="natural")(t))
        thick.append(CubicSpline(u, thickness[g], axis=1, bc_type="natural")(t))
    p, ids = registry(patches)
    h = np.zeros(len(p))
    for g, d in zip(ids, thick, strict=True):
        h[g] = d
    return p, ids, h


def envelope(p, ids, h, color):
    n = len(p)
    quads = np.vstack([cells(g) for g in ids])
    # Remove only the repeated pole of a fan.
    # At the end of a longitudinal part the middle three samples
    # lie on its centre plane. Choose the diagonal spanning the bank.
    pole = (np.diff(np.sort(quads, axis=1), axis=1) == 0).any(1)
    fan = quads[pole]
    f = np.vstack([split(p, quads[~pole], ()), fan[:, [0, 1, 2]], fan[:, [0, 2, 3]]])
    f = f[(np.diff(np.sort(f, axis=1), axis=1) > 0).all(1)]
    a, b = boundary(f).T
    xyz = np.vstack([p, p - radial(p) * h[:, None]])
    faces = np.vstack([f, n + f[:, ::-1], np.c_[b, a, n + a], np.c_[b, n + a, n + b]])
    return Mesh(xyz, faces, np.broadcast_to(color, xyz.shape).copy())


def inspect_shell(folder, components=1):
    """Check the exported shell, including the undersides of the shared forks."""
    from core.face.topology import structure
    from tools.foundation.face_checks import decode

    from .body_review import self_hits
    from .relations import collisions

    meshes, profile = decode(folder / "model.glb")
    hair = meshes["Fringe"]
    p = hair.p
    n = len(p) // 2
    topology = structure(hair)
    failed = {
        k: topology[k]
        for k in ("invalidEdges", "pinches", "openEdges", "zeroArea", "unused")
        if topology[k]
    }
    flipped = 0
    for sign, f in [(1, hair.f[hair.f.max(1) < n]), (-1, hair.f[hair.f.min(1) >= n])]:
        a, b, c = p[f].transpose(1, 0, 2)
        outward = (np.cross(c - a, b - a) * radial((a + b + c) / 3)).sum(1)
        flipped += int(np.sum(sign * outward <= 0))
    tests = {
        "topology": failed,
        "reversed": flipped,
        "crossings": len(self_hits(p, hair.f)),
        "contact": collisions(meshes, profile),
    }
    if topology["components"] != components:
        tests["components"] = topology["components"]
    return hair, tests


def assessment(folder, ids, samples, scale, report, clearance):
    hair, tests = inspect_shell(folder)
    p = hair.p
    # Distance to a connected bank, allowing tangential sliding.
    mid, _, right, _, left, _ = ids
    fit = {}
    for suffix, edges in [
        ("L", (mid[:, 0], left[:, -1], left[:, 0])),
        ("R", (mid[:, -1], right[:, 0], right[:, -1])),
    ]:
        for key, bank in zip(("center", "arc", "rise"), edges, strict=True):
            path = p[bank, :2]
            vec = np.diff(path, axis=0)
            diff = samples[key + suffix][:, None] - path[:-1]
            t = ((vec * diff).sum(2) / (vec * vec).sum(1).clip(1e-8)).clip(0, 1)
            fit[key + suffix] = (
                (scale * np.linalg.norm(diff - t[..., None] * vec, axis=2).min(1))
                .round(3)
                .tolist()
            )
    data = {
        "stepColumns": ["maxMove", "minimumRadialGap"],
        "steps": report,
        "innerClearance": clearance,
        "bankDistancePx": fit,
        "checks": tests,
        "paths": [g[:, 2::4].T.tolist() for g in ids],
    }
    (folder / "flow.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf8"
    )
    if any(tests.values()):
        raise ValueError(f"Invalid mass surface: {tests}")


def grow(model, profile, recipe, spec, samples, folder):
    surface = support(model.meshes, profile)
    p, grids, h, report = solve(spec, samples, recipe.get("clearances", []), surface, 5)
    p, ids, h = subdivide(p, grids, h)
    mesh = envelope(p, ids, h, recipe["colors"]["hair"])
    model.add("Fringe", mesh, material="Under")
    profile.update(groom="paths", groomSurface="continuous", roots={"Fringe": []})
    np.savez(
        folder / "flow.npz",
        points=p,
        depth=h,
        **{f"patch{i}": g for i, g in enumerate(ids)},
    )
    return ids, report, float(gap(surface, mesh.p[len(p) :]).min())


SAMPLE_KEYS = ("centerL", "centerR", "arcL", "arcR", "riseL", "riseR")


def sample_edges(spec, front):
    """Bind solver banks to the drawing's own names. Keep extra measurements."""
    aliases = spec.get("sampleEdges", {})
    if set(aliases) - set(SAMPLE_KEYS):
        raise ValueError("Unknown bank in sampleEdges")
    names = {k: aliases.get(k, k) for k in SAMPLE_KEYS}
    if len(set(names.values())) != len(names):
        raise ValueError("Use a distinct observed edge for each bank")
    samples = front.get("samples", {})
    counts = spec.get("sampleCounts", {})
    if set(counts) - set(SAMPLE_KEYS):
        raise ValueError("Unknown bank in sampleCounts")
    selected = {}
    for role, key in names.items():
        if key.startswith(("_", "~")) or key not in front["edges"]:
            raise ValueError(f"{role} needs samples on a visible edge: {key}")
        if role in counts:
            if key in samples:
                raise ValueError(f"{key}: do not replace measured samples")
            xy = sample_rail(front["edges"], key, counts[role])
            v = [-1 if role.endswith("L") else 1, 1]
            if (xy[-1] - xy[0]) @ v < 0:
                xy = xy[::-1]
        elif key in samples:
            xy = np.asarray(samples[key], float).reshape(-1, 2)
        else:
            raise ValueError(f"{role} needs samples or sampleCounts: {key}")
        travel = xy @ [-1 if role.endswith("L") else 1, 1]
        if len(xy) < 2 or not np.isfinite(xy).all() or np.any(np.diff(travel) <= 0):
            raise ValueError(f"{key}: order samples along downward and outward travel")
        selected[role] = xy.ravel().tolist()
    return selected


def prepare(recipe, specfile):
    spec = json.loads(specfile.read_bytes())
    data = json.loads((specfile.parent / spec["map"]).read_bytes())
    samples = sample_edges(spec, next(v for v in data["views"] if v["id"] == "front"))
    comb = recipe["hair"]["comb"]
    return spec, {
        k: (np.array(v).reshape(-1, 2) - comb["origin"]) / comb["scale"]
        for k, v in samples.items()
    }


def assemble(model, rig, recipe, specfile, folder):
    profile = rig["profile"]
    spec, samples = prepare(recipe, specfile)
    ids, report, clearance = grow(model, profile, recipe, spec, samples, folder)
    recipe = {
        **recipe,
        "parts": [
            layer
            for layer in recipe.get("parts", [])
            if layer["id"] not in spec["omit"]
        ],
    }
    profile["attachments"] = dress(model, recipe, profile)
    bind(model, rig)
    export(folder / "model.glb", model, rig, [])
    assessment(folder, ids, samples, recipe["hair"]["comb"]["scale"], report, clearance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("shape", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    recipe = json.loads(args.recipe.read_bytes())
    model, rig = portrait(recipe, "high")
    attach(model, rig, recipe, None)
    assemble(model, rig, recipe, args.shape, args.out)


if __name__ == "__main__":
    main()
