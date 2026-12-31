"""Data-driven profiles, volumes and surface paths. All dimensions in head space."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from core.groom.fibre_contact import Support
from core.mesh import Mesh, cells, course, ellipsoid, mirror, split, unit
from tools.portrait.hair_stream import parallel


def pigment(value, colors):
    if isinstance(value, str):
        value = colors[value]
    arr = np.asarray(value, float)
    if (
        arr.shape != (3,)
        or not np.isfinite(arr).all()
        or np.any((arr < 0) | (arr > 255))
    ):
        raise ValueError("Invalid RGB paint")
    return arr


def path_shape(item, color, model):
    path = np.asarray(item["path"], float)
    if (
        path.ndim != 2
        or len(path) < 2
        or path.shape[1] not in (3, 5)
        or not np.isfinite(path).all()
    ):
        raise ValueError("Expected path stations [x,y,z] or [x,y,z,width,depth]")
    if path.shape[1] == 3:
        path = np.column_stack([path, np.tile(item["radius"], (len(path), 1))])
    if np.any(path[:, 3:] <= 0):
        raise ValueError("Nonpositive section")
    loop = item.get("loop", False)
    if loop:
        path = np.vstack([path, path[0]])
    s = np.r_[0, np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).cumsum()]
    count = max(3 * len(path), int(s[-1] / (3 if model.high else 5)), 8)
    t = np.linspace(0, s[-1], count, endpoint=not loop)
    if "pathPins" in item:
        # Include every measured knot on the centreline in both densities.
        lengths = np.diff(s)
        steps = np.maximum(2, np.ceil(lengths / (3 if model.high else 5)).astype(int))
        knots = np.r_[0, np.cumsum(steps)]
        t = np.concatenate(
            [
                np.linspace(start, end, n, endpoint=False)
                for start, end, n in zip(s, s[1:], steps)
            ]
        )
        if loop:
            knots = knots[:-1]
        else:
            t = np.r_[t, s[-1]]
        count = len(t)
    line = CubicSpline(s, path[:, :3], bc_type="periodic" if loop else "natural")(t)
    if item.get("interpolation") == "monotone":
        p = path[:, :3]
        if loop:
            p = np.vstack([p[-2], p, p[1]])
            s2 = np.r_[s[-2] - s[-1], s, s[-1] + s[1]]
        else:
            s2 = s
        line = PchipInterpolator(s2, p)(t)
    radius = PchipInterpolator(s, path[:, 3:])(t)
    if "on" in item:
        name, side = item["on"]
        targets = [model.meshes[s] for s in ([name] if isinstance(name, str) else name)]
        axis = np.asarray(side, float)
        if abs(np.linalg.norm(axis) - 1) > 1e-6:
            raise ValueError("Surface direction must be unit length")
        sup = Support([(m.p, m.f) for m in targets])
        depth = sup.depth(line, axis)
        if not np.isfinite(depth).all():
            raise ValueError(
                f"Curve falls outside {name} at {line[~np.isfinite(depth)][0]}"
            )
        line += depth[:, None] * axis
        # Changing the centreline and snapping only the pins back can fold
        # a small loop on a steep support. Keep the entire measured path.
        if "pathPins" not in item:
            line = gaussian_filter1d(
                line, 0.85, axis=0, mode="wrap" if loop else "nearest"
            )
    if "around" in item:
        # Project a guide around the upper silhouette along a changing ray.
        name, cy, cz, offset = item["around"]
        target = model.meshes[name]
        sup = Support([(target.p, target.f)])
        center = np.column_stack([line[:, 0], np.full(len(t), cy), np.full(len(t), cz)])
        rays = unit(line - center)
        origins = center + rays * 1450
        dist = sup.scene.run(origins.astype("f"), (-rays).astype("f"), query="DISTANCE")
        if not np.all((dist > 0) & (dist < 1450)):
            raise ValueError("Guide outside fitted support")
        line = gaussian_filter1d(
            center + rays * (1450 - dist[:, None] + offset), 1, axis=0, mode="nearest"
        )
    tangent = unit(
        np.gradient(line, axis=0)
        if not loop
        else np.roll(line, -1, 0) - np.roll(line, 1, 0)
    )
    if "across" in item:
        v = unit(np.cross(tangent, item["across"]))
        u = unit(np.cross(v, tangent))
    else:
        anchor = np.eye(3)[np.argmin(abs(tangent[0]))]
        u, out = parallel(line, anchor, 0)
        v = -out
    if np.min(np.linalg.norm(u, axis=1)) < 0.99:
        raise ValueError("Across runs along path")
    n = 20 if model.high else 12
    a = np.arange(n) * 2 * np.pi / n
    ring = (
        line[:, None]
        + (radius[:, 0, None] * u)[:, None] * np.cos(a)[:, None]
        + (radius[:, 1, None] * v)[:, None] * np.sin(a)[:, None]
    )
    if loop:
        p = ring.reshape(-1, 3)
        ids = np.arange(len(p)).reshape(-1, n)
        q = cells(np.vstack([ids, ids[:1]]), True)
        f = split(p, q, ())
    else:
        p = np.vstack([line[0], ring.reshape(-1, 3), line[-1]])
        q, tri = course([0] + [n] * count + [0], cut=False)
        f = np.vstack([split(p, q, ()), tri])
    mesh = Mesh(p, f, np.broadcast_to(color, p.shape), pairs=len(q))
    if "pathPins" in item:
        mesh.stations = knots[:, None] * n + np.arange(n)[None, :] + int(not loop)
    return mesh


def sections(item, color, model):
    # A closed section profile around any oriented local axis. Rows are
    # [longitudinal position, two radii, optional colour multiplier].
    axis = unit(np.asarray(item.get("axis", [0.0, 1.0, 0.0])))
    u = unit(np.cross(axis, np.asarray(item.get("normal", [0.0, 0.0, 1.0]))))
    v = unit(np.cross(u, axis))
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 0.95:
        raise ValueError("Parallel loft axes")
    profile = np.asarray(item["sections"], float)
    if not (
        profile.ndim == 2
        and len(profile) >= 3
        and profile.shape[1] in (3, 4)
        and np.min(profile[:, 1:3]) > 0
    ):
        raise ValueError("Need a closed section profile")
    h, x, z = profile[:, :3].T[:, :, None, None]
    a = np.linspace(0, 2 * np.pi, 60 if model.high else 36, endpoint=False)[
        None, :, None
    ]
    p = item["center"] + axis * h + x * np.sin(a) * u + z * np.cos(a) * v
    # A front and a back edge on the same band have different projected
    # heights. Carry both through the full circumference, including the inside.
    if "pitch" in item:
        p += axis * (z * np.cos(a) * float(item["pitch"]))
    rgb = np.broadcast_to(color, p.shape).copy()
    if profile.shape[1] == 4:
        rgb *= profile[:, 3, None, None]
    ids = np.arange(p.size // 3).reshape(p.shape[:2])
    q = cells(np.vstack([ids, ids[:1]]), True)
    p = p.reshape(-1, 3)
    f = split(p, q, ())
    if np.sum(p[f[:, 0]] * np.cross(p[f[:, 1]], p[f[:, 2]])) > 0:
        q = q[:, ::-1]
        f = split(p, q, ())
    return Mesh(p, f, rgb.reshape(-1, 3), pairs=len(q))


def panel(item, color, model):
    """A closed panel specified by left/right patterns on the fitted surface."""
    rows = np.asarray(item["panel"], float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or len(rows) < 2
        or (np.diff(rows[:, 0]) <= 0).any()
        or (rows[:, 1] >= rows[:, 2]).any()
    ):
        raise ValueError("Use increasing panel stations [height,left,right]")
    name, side = item["on"]
    axis = np.asarray(side, float)
    if not np.allclose(np.abs(axis), [0, 0, 1]):
        raise ValueError("Panel needs front or rear projection")
    step = 4 if model.high else 7
    y = np.linspace(rows[0, 0], rows[-1, 0], max(4, int(np.ptp(rows[:, 0]) / step)))
    l, r = PchipInterpolator(rows[:, 0], rows[:, 1:])(y).T
    x = l[:, None] + (r - l)[:, None] * np.linspace(
        0, 1, max(5, int(max(r - l) / step))
    )
    plane = np.stack([x, np.broadcast_to(y[:, None], x.shape), x * 0], -1).reshape(
        -1, 3
    )
    body = model.meshes[name]
    z = Support([(body.p, body.f)]).depth(plane, axis)
    if not np.isfinite(z).all():
        raise ValueError("Panel beyond support")
    thick = item.get("thickness", 2)
    if thick <= 0:
        raise ValueError("Invalid thickness")
    h = z + item.get("offset", 2)
    p = np.vstack([plane + h[:, None] * axis, plane + (h - thick)[:, None] * axis])
    grid = np.arange(len(plane)).reshape(x.shape)
    rim = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    walls = cells(np.vstack([rim + len(plane), rim]), True)
    q = cells(grid)
    q = np.vstack([q, q[:, ::-1] + len(plane), walls])
    if axis[2] > 0:
        q = q[:, ::-1]
    return Mesh(p, split(p, q, ()), np.broadcast_to(color, p.shape), pairs=len(q))


def seat(mesh, surfaces):
    """Fit a small rigid mount on the outer envelope. Preserve its measured XY."""
    support = Support([(m.p, m.f) for m in surfaces])
    p = mesh.p
    depth = support.depth(p, np.array([0.0, 0.0, 1.0]))
    ok = np.isfinite(depth)
    if not ok.any():
        raise ValueError("No support under mounting")
    # A plane across the whole fixture, never one shift per pin. Re-seat
    # the back of its round section as well as the centre of the path.
    xy = p[:, :2] - p[:, :2].mean(0)
    A = np.column_stack([xy, np.ones(len(p))])
    coef = np.linalg.lstsq(A[ok], depth[ok], rcond=None)[0]
    p[:, 2] += A @ coef
    p[:, 2] += np.max(depth[ok] - p[ok, 2]) + 0.06
    mesh.n = None


def shell_mesh(spec, color, high):
    """Bevel a pair of nested measured silhouettes with one closed section."""
    n = 144 if high else 80
    center = np.array(spec["center"])
    scale = spec["scale"]
    phi = np.linspace(-np.pi, np.pi, n, endpoint=False)

    def radii(points):
        v = np.asarray(points) - center
        ring = np.vstack([v, v[0]])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
        v = CubicSpline(t, ring, bc_type="periodic")(
            np.linspace(0, t[-1], 8 * n, endpoint=False)
        )
        a = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        r = np.linalg.norm(v, axis=1)
        if np.any(np.diff(a) <= 0) or a[-1] >= a[0] + 2 * np.pi:
            raise ValueError("Shell boundary needs one ordered turn about its centre")
        return CubicSpline(
            np.r_[a, a[0] + 2 * np.pi], np.r_[r, r[0]], bc_type="periodic"
        )(phi)

    a, b = radii(spec["outer"]), radii(spec["inner"])
    if (a <= b).any() or b.min() <= 0 or spec["depth"] <= 0:
        raise ValueError("Shell boundaries must be nested")
    # Start at the back pole, roll over the outer lip, finish inside the recess.
    rings = [
        (0, -0.92, 0),
        (a * 0.48, -0.85, 0),
        (a * 0.8, -0.63, 0),
        (a * 0.94, -0.38, 0),
        (a * 0.99, -0.17, 0),
        (a, 0, 0),
        (0.92 * a + 0.08 * b, 0.21, 0),
        (0.65 * a + 0.35 * b, 0.36, 0),
        (0.34 * a + 0.66 * b, 0.38, 0),
        (0.1 * a + 0.9 * b, 0.29, 0),
        (b, 0.16, 0.1),
        (b * 0.99, 0.08, 0.95),
        (b * 0.91, 0.03, 1),
        (b * 0.72, 0.06, 1),
        (b * 0.42, 0.12, 1),
        (0, 0.13, 1),
    ]
    p, rgb, counts = [], [], []
    for radius, depth, t in rings:
        size = 1 if np.isscalar(radius) else n
        xy = center + np.c_[np.cos(phi[:size]), np.sin(phi[:size])] * np.asarray(
            radius
        ).reshape(-1, 1)
        z = (
            spec["z"]
            + depth * spec["depth"]
            + spec.get("backSlope", 0)
            * (xy[:, 1] - spec.get("anchorY", center[1]))
            / scale
        )
        p.extend(np.c_[(xy - spec["origin"]) / scale, z])
        rgb.extend([(1 - t) * color + t * np.asarray(spec["innerPaint"])] * size)
        counts.append(size if size > 1 else 0)
    q, tri = course(counts, cut=False)
    p = np.array(p)
    f = np.vstack([split(p, q, ()), tri])
    if np.einsum("ij,ij->", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])) < 0:
        f = np.vstack([split(p, q[:, ::-1], ()), tri[:, ::-1]])
    return Mesh(p, f, np.asarray(rgb), pairs=len(q))


def dress(model, recipe, profile=None):
    from .anchors import observe

    names = []
    for layer in recipe.get("parts", []):
        name = layer["id"]
        if not name.isidentifier() or name in model.materials:
            raise ValueError("Invalid or reserved part name " + name)
        pieces = []
        mounts = []
        supports = {}
        for i, item in enumerate(layer["geometry"]):
            color = pigment(item["paint"], recipe["colors"])
            if "rail" in item:
                from .rails import build

                mesh = build(model, item, color)
                supports[item["rail"]["id"]] = mesh
                if profile is not None:
                    spec = item["rail"]
                    fit = spec["fit"]
                    record = {
                        k: fit[k] for k in ["origin", "scale", "targets", "observed"]
                    }
                    record.update(
                        name=name,
                        ids=(mesh.rail + sum(len(m.p) for m in pieces)).tolist(),
                    )
                    profile.setdefault("rails", {})[spec["id"]] = record
            elif "shell" in item:
                mesh = shell_mesh(item["shell"], color, model.high)
            elif "panel" in item:
                mesh = panel(item, color, model)
            elif "path" in item:
                if item.get("seatOn"):
                    if item.get("on", [None, None])[1] != [0, 0, 1] or np.any(
                        np.asarray(item["path"])[:, 2] != 0
                    ):
                        raise ValueError(
                            "seatOn needs front surface pins with zero clearance"
                        )
                    mesh = path_shape(
                        {k: v for k, v in item.items() if k != "on"}, color, model
                    )
                else:
                    mesh = path_shape(item, color, model)
            elif "sections" in item:
                mesh = sections(item, color, model)
            elif "radii" in item:
                radius = np.array(item["radii"], float)
                if np.min(radius) <= 0:
                    raise ValueError("Positive radii required")
                rows = 20 if model.high else 11
                mesh = ellipsoid([0] * 3, [1] * 3, rows, rows * 2, color=color)
                x, y, z = mesh.p.T
                factor = 1 + y * item.get("taper", 0)
                if np.min(factor) <= 0:
                    raise ValueError("Inverted volume")
                mesh.p = (
                    np.stack([x * factor, y, z], -1) * radius
                    + item["center"]
                    + y[:, None] * np.asarray(item.get("shear", [0] * 3))
                )
                mesh.n = None
            else:
                raise ValueError(f"Unknown geometry at {name}/{i}")
            if profile is not None and ("pin" in item or "pathPins" in item):
                records = profile.setdefault("mounts", {}).setdefault(name, [])
                observe(mesh, item, sum(len(m.p) for m in pieces), records)
            start = len(pieces)
            pieces.append(mesh)
            if item.get("mirror", False):
                pieces.append(mirror(mesh))
            if item.get("seatOn"):
                mounts.extend((part, item) for part in pieces[start:])
        for part, item in mounts:
            seat(
                part,
                [
                    model.meshes[item["on"][0]],
                    *[supports[key] for key in item["seatOn"]],
                ],
            )
        model.add(
            name,
            pieces,
            joint=layer["joint"],
            rough=layer.get("rough", 0.66),
            metal=layer.get("metal", 0),
        )
        names.append(name)
    return names
