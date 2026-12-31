"""Reusable coordinates for ornaments. All observations are original image pixels."""

import numpy as np
from PIL import ImageDraw


def solve(entries, book):
    result = {}
    w, h = book["size"]
    s = book["scale"]
    pitch = w / book["views"]
    x0, y0 = book["origin"]
    for label, entry in entries.items():
        axes = []
        px = []
        py = []
        views = []
        for tile, yaw, u, v in entry["samples"]:
            if not (
                0 <= tile < book["views"]
                and tile * pitch <= u <= (tile + 1) * pitch
                and 0 <= v < h
            ):
                raise ValueError(f"{label}: point outside tile {tile}")
            center = x0 if tile == 0 else (tile + 0.5) * pitch
            a = np.deg2rad(yaw)
            axes.append([np.cos(a), -np.sin(a)])
            px.append((u - center) / s)
            py.append((v - y0) / s)
            views.append([tile, yaw, u, v, center])
        if not axes:
            raise ValueError(f"Missing image observation at {label}")
        A = np.asarray(axes)
        if np.linalg.matrix_rank(A, tol=0.04) == 2:
            x, z = np.linalg.lstsq(A, px, rcond=None)[0]
            kind = "triangulated"
        elif "profile" in entry and np.allclose(A, [1, 0]):
            side = entry["profile"]
            if side["scale"] <= 0 or side["yaw"] not in (-90, 90):
                raise ValueError(f"Invalid profile at {label}")
            z = (side["center"] - side["u"]) / side["scale"] * (side["yaw"] / 90)
            x = np.mean(px)
            kind = "profile-depth"
        elif "depth" in entry and abs(A[:, 0]).min() > 0.1:
            z = entry["depth"]
            x = np.mean((np.array(px) - A[:, 1] * z) / A[:, 0])
            kind = "inferred-depth"
        elif entry.get("surface") and np.allclose(A, [1, 0]):
            x = np.mean(px)
            z = entry.get("clearance", 2)
            kind = "surface"
        else:
            raise ValueError(
                f"{label} needs an independent view, surface, or explicit depth"
            )
        result[label] = dict(
            position=[float(x), float(np.mean(py)), float(z)],
            kind=kind,
            views=views,
            profile=entry.get("profile"),
            surface=entry.get("surface"),
            scale=s,
            y0=y0,
        )
    return result


def projected(record, p):
    x, y, z = p
    out = []
    for tile, yaw, u, v, center in record["views"]:
        a = np.deg2rad(yaw)
        xy = [
            float(center + (x * np.cos(a) - z * np.sin(a)) * record["scale"]),
            float(record["y0"] + y * record["scale"]),
        ]
        out.append(
            dict(
                tile=tile,
                target=[u, v],
                actual=xy,
                pixels=float(np.hypot(xy[0] - u, xy[1] - v)),
            )
        )
    if record.get("profile"):
        q = record["profile"]
        u = q["center"] - z * q["scale"] * (q["yaw"] / 90)
        out.append(
            dict(
                tile="profile",
                target=[q["u"]],
                actual=[float(u)],
                pixels=float(abs(u - q["u"])),
            )
        )
    return out


def resolve(recipe, book):
    pins = solve(recipe.get("pins", {}), book)
    if not pins:
        return
    for layer in recipe.get("parts", []):
        for g in layer["geometry"]:
            if "pin" in g:
                entry = pins[g["pin"]]
                if entry["surface"]:
                    raise ValueError("Use a surface path for " + g["pin"])
                g["center"] = (
                    np.array(entry["position"]) + g.get("offsetXYZ", [0, 0, 0])
                ).tolist()
            if "pathPins" in g:
                labels = g["pathPins"]
                nodes = [pins[key] for key in labels]
                if any(n["surface"] != nodes[0]["surface"] for n in nodes):
                    raise ValueError("A single path needs one common support")
                if nodes[0]["surface"]:
                    g["on"] = [nodes[0]["surface"], [0, 0, 1]]
                g["path"] = [n["position"] for n in nodes]
    book["mounts"] = {
        k: dict(**v, estimated=projected(v, v["position"])) for k, v in pins.items()
    }
    recipe["pins"] = pins


def observe(mesh, g, offset, output):
    # Retain real vertices of each station so checks can reproject the
    # reloaded GLB, independently of the construction control points.
    if "pathPins" in g:
        for key, ids in zip(g["pathPins"], mesh.stations, strict=True):
            output.append(
                dict(pin=key, vertices=(ids + offset).tolist(), offset=[0, 0, 0])
            )
    elif "pin" in g:
        if "sections" in g:
            n = len(mesh.p) // len(g["sections"])
            ids = np.arange(n)
            axis = np.asarray(g.get("axis", [0, 1, 0]), float)
            delta = g["sections"][0][0] * axis / np.linalg.norm(axis)
        else:
            # The two axis poles of a sheared ellipsoid are antipodal.
            ids = np.array([0, len(mesh.p) - 1])
            delta = np.zeros(3)
        delta += g.get("offsetXYZ", [0, 0, 0])
        output.append(
            dict(pin=g["pin"], vertices=(ids + offset).tolist(), offset=delta.tolist())
        )


def measure(parts, profile):
    findings = []
    for name, records in profile.get("mounts", {}).items():
        for m in records:
            p = parts[name].p[m["vertices"]].mean(0) - m["offset"]
            ref = profile["pins"][m["pin"]]
            findings.append(
                dict(
                    id=m["pin"],
                    mesh=name,
                    kind=ref["kind"],
                    point=p.tolist(),
                    views=projected(ref, p),
                )
            )
    return findings


def draw(image, pins, folder):
    if not pins:
        return
    scale = min(3, 4000 / max(image.size))
    pic = image.resize((round(image.width * scale), round(image.height * scale)))
    d = ImageDraw.Draw(pic)
    for i, (name, record) in enumerate(pins.items(), 1):
        for row in record["estimated"]:
            if row["tile"] == "profile":
                continue
            x, y = np.asarray(row["target"]) * scale
            d.ellipse((x - 6, y - 6, x + 6, y + 6), outline="white", width=3)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#008567", width=2)
            d.text(
                (x + 6, y - 6),
                str(i),
                fill="#022d38",
                stroke_width=1,
                stroke_fill="#fff",
            )
    pic.save(folder / "coordinates.png")
    lines = [
        "# Accessory landmarks in the drawing",
        "",
        "[Image index](coordinates.png)",
        "",
        "|Index|Point|Method|x, y, z|Distance to each reference point px|",
        "|---|---|---|---|---|",
    ]
    for i, (name, r) in enumerate(pins.items(), 1):
        xyz = ", ".join(str(round(v, 2)) for v in r["position"])
        error = ", ".join(str(round(v["pixels"], 2)) for v in r["estimated"])
        lines.append(f"|{i}|{name}|{r['kind']}|{xyz}|{error}|")
    lines.extend(
        [
            "",
            "surface  uses z for the distance from the support surface. See mounts in checks.json for the generated positions.",
        ]
    )
    (folder / "coordinates.md").write_text("\n".join(lines), encoding="utf8")
