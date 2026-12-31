"""Capture the baseline and exported head with the identical fixed cameras."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOME = Path(__file__).resolve().parents[2]


def pose_camera(view, size=440):
    x, y, r, b = view["crop"]
    scale = view["scale"]
    return {
        "size": size,
        "view": {
            "yaw": view["yaw"],
            "pitch": view.get("pitch", 0),
            "roll": view.get("roll", 0),
            "frame": max(r - x, b - y) / scale,
            "at": [0, 0, 0],
            "offset": (
                (np.array([x + r, y + b]) / 2 - view["origin"]) / scale
            ).tolist(),
        },
    }


def plate(rows, headings, file, size=400):
    paper = Image.new("RGB", (size * len(headings), 44 + size * len(rows)), "#f4f1eb")
    draw = ImageDraw.Draw(paper)
    try:
        font = ImageFont.truetype("YuGothB.ttc", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    for i, name in enumerate(headings):
        draw.text(((i + 0.5) * size, 21), name, font=font, fill="#523635", anchor="mm")
    for j, row in enumerate(rows):
        for i, im in enumerate(row):
            paper.paste(
                im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
                (size * i, 44 + size * j),
            )
    paper.save(file)


def render(folder, root, book, held, project):
    from tools.foundation.face_checks import decode

    _, profile = decode(folder / "head.glb")
    marks = profile["marks"]
    pupil = np.mean([marks["pupilL"], marks["pupilR"]], axis=0)
    height = marks["chin"][1] - pupil[1]
    cams = {}
    ref = []
    for page in [book, *([book["support"]] if "support" in book else [])]:
        with Image.open(root / page["sheet"]) as image:
            for k, view in page["views"].items():
                label = page["sheet"] + "#" + k
                if page is book and k in ("front", "side") or label in held:
                    x, y, r, b = view["crop"]
                    a = max(r - x, b - y)
                    crop = image.crop((x, y, r, b)).convert("RGB")
                    square = Image.new("RGB", (a, a), crop.getpixel((0, 0)))
                    square.paste(crop, ((a - r + x) // 2, (a - b + y) // 2))
                    cams["ref" + str(len(ref))] = pose_camera(view)
                    ref.append(square)
    variants = {
        "rest": {},
        "up": {"rise": 1, "gaze": 0.65},
        "blink": {"blink": 1},
        "ou": {"speech": "ou"},
        "laugh": {"mood": "laugh"},
        "low": {"pitch": 25, "yaw": 36, "speech": "aa"},
    }
    for name, pose in variants.items():
        cam = {
            "yaw": 0,
            "pitch": 0,
            "at": (pupil + [0, 0.30 * height, 0]).tolist(),
            "frame": 1.96 * height,
        }
        if name == "low":
            cam.update(
                at=marks["mouth"],
                frame=0.94 * height,
                **{k: pose[k] for k in ("yaw", "pitch")},
            )
        cams[name] = dict(size=480, view=cam, **pose)
    fan = (folder / "fringe.glb").is_file()
    if fan:
        for i in range(len(ref)):
            cams["ids" + str(i)] = {**cams["ref" + str(i)], "mode": "hair"}
    file = folder / "cameras.json"
    file.write_text(json.dumps(cams, indent=2), encoding="utf8")
    env = {**os.environ, "CHARACTER_ROOT": str(project), "OUTPUT_DIR": str(folder)}
    for name in ["base", "head", "fringe"] if fan else ["base", "head"]:
        for js, args in (("validate", []), ("pack", []), ("render", [str(file)])):
            subprocess.run(
                ["node", f"tools/view/{js}.js", name, *args],
                cwd=HOME,
                env=env,
                check=True,
            )

    def tile(name, key):
        with Image.open(folder / f"{name}-{key}.png") as f:
            if np.ptp(np.array(f.convert("RGB")), axis=(0, 1)).max() < 16:
                raise ValueError("Empty render")
            return f.convert("RGB")

    plate(
        [
            [img, tile("base", "ref" + str(i)), tile("head", "ref" + str(i))]
            for i, img in enumerate(ref)
        ],
        ["Model sheet", "Before shared processing", "After processing"],
        folder / "reference.png",
        360,
    )
    if fan:
        plate(
            [
                [img, tile("fringe", "ref" + str(i)), tile("fringe", "ids" + str(i))]
                for i, img in enumerate(ref)
            ],
            ["Model sheet", "Partial fringe prototype", "Lock ID colors"],
            folder / "fringe.png",
            360,
        )
    plate(
        [[tile(name, key) for key in variants] for name in ("base", "head")],
        ["Neutral", "Upward gaze", "Eyes closed", "Oo", "Laugh", "From below, Ah"],
        folder / "motion.png",
        270,
    )
    if (folder / "groom.glb").is_file():
        render_groom(folder, root, book, held, env, tile)


def render_groom(folder, root, book, held, env, tile):
    from core.reference import project

    from tools.foundation.first_fit import save

    data = json.loads((folder / "groom.json").read_bytes())
    cams = {}
    ref = []
    tracks = []
    for page in [book, *([book["support"]] if "support" in book else [])]:
        with Image.open(root / page["sheet"]) as src:
            for k, view in page["views"].items():
                name = page["sheet"] + "#" + k
                if not (
                    page is book and k in ("front", "side", "back") or name in held
                ):
                    continue
                x, y, r, b = view["crop"]
                a = max(r - x, b - y)
                crop = src.crop((x, y, r, b)).convert("RGB")
                frame = Image.new("RGB", (a, a), crop.getpixel((0, 0)))
                off = np.array([(a - r + x) // 2, (a - b + y) // 2])
                frame.paste(crop, tuple(off))
                cams["ref" + str(len(ref))] = pose_camera(view, 560)
                ref.append(frame)
                paths = Image.blend(
                    frame, Image.new("RGB", frame.size, "#12101d"), 0.45
                )
                draw = ImageDraw.Draw(paths)
                for label, item in data["material"].items():
                    if label.startswith("inside."):
                        continue
                    xy = project(item["path"], view) + off - [x, y]
                    tint = int(320 * item["roots"][0])
                    draw.line(
                        list(map(tuple, xy)), width=2, fill=f"hsl({tint},95%,65%)"
                    )
                    for spot, color in zip(
                        project([item["gate"], item["free"]], view) + off - [x, y],
                        ["#fff", "#ffcb43"],
                        strict=True,
                    ):
                        draw.ellipse([tuple(spot - 3), tuple(spot + 3)], fill=color)
                tracks.append(paths)
    knot = np.array(data["knot"])
    top = data["scalp"]["support"]["pole"]
    end = max(v["tip"][1] for v in data["components"].values())
    height = end - top
    center = np.array([0, (end + top) * 0.5, 0])
    for i, (yaw, pitch) in enumerate(
        [(40, 0), (90, 0), (135, 0), (180, 0), (-55, 0), (-130, 0), (0, -68), (92, 59)]
    ):
        at, frame = center, 1.27 * height
        if i == 7:
            at = knot + [0, 0.44 * (end - knot[1]), 0]
            frame = 2.1 * (end - knot[1])
        cams["v" + str(i)] = {
            "size": 560,
            "view": {"yaw": yaw, "pitch": pitch, "frame": frame, "at": at.tolist()},
        }
    cams.update({"ids" + k: {**c, "mode": "hair"} for k, c in cams.items()})
    file = folder / "groom-cameras.json"
    save(file, cams)
    for js, args in (("validate", []), ("pack", []), ("render", [str(file)])):
        subprocess.run(
            ["node", f"tools/view/{js}.js", "groom", *args],
            cwd=HOME,
            env=env,
            check=True,
        )
    plate(
        [
            [
                im,
                tracks[i],
                tile("groom", "ref" + str(i)),
                tile("groom", "idsref" + str(i)),
            ]
            for i, im in enumerate(ref)
        ],
        [
            "Reference sheet (last view reserved)",
            "Outer paths on one side, yellow marks splits",
            "Generated result",
            "Lock ID colors",
        ],
        folder / "groom.png",
        365,
    )
    for key, label in [
        ("turn", ["Front oblique", "Side", "Rear oblique", "Rear"]),
        ("detail", ["Opposite front oblique", "Opposite rear oblique", "Crown", "Tie from below"]),
    ]:
        start = 0 if key == "turn" else 4
        plate(
            [
                [tile("groom", prefix + "v" + str(i)) for i in range(start, start + 4)]
                for prefix in ("", "ids")
            ],
            label,
            folder / (key + ".png"),
            395,
        )

    keys = ["v1", "v2", "v3", "v7"]
    plate(
        [
            [tile("groom", k) for k in keys],
            visible_routes(folder, data, [cams[k]["view"] for k in keys]),
        ],
        ["Side", "Rear oblique", "Rear", "Below tie, dark inner layer"],
        folder / "flow.png",
        370,
    )


def visible_routes(folder, data, cameras):
    """Classify visible GLB fragments by the interval they inherit at the part."""
    from core.face.shapes import labels
    from core.face.silhouette import Surface
    from core.reference import axes
    from PIL import ImageColor

    from tools.foundation.face_checks import decode

    meshes, _ = decode(folder / "groom.glb")
    names = list(meshes)
    visible = Surface(list(meshes.values()))
    scene = visible.scene
    bands = sorted(
        row["roots"][0]
        for k, row in data["material"].items()
        if not k.startswith("inside.")
    )
    colors = np.array(
        [ImageColor.getrgb(f"hsl({int(320 * x)},95%,65%)") for x in bands],
        dtype=np.uint8,
    )

    def index(u):
        return (np.searchsorted(bands, u, side="right") - 1).clip(0, len(bands) - 1)

    tail = {}
    for name in ["TailL", "TailR"]:
        ids = labels(meshes[name])
        values = np.zeros((max(ids) + 1, 3), np.uint8)
        for key, row in data["components"].items():
            if row["part"] == name:
                color = colors[index(np.mean(row["span"]))]
                values[row["island"]] = color * (
                    0.53 if key.startswith("tail.inside.") else 1.0
                )
        tail[name] = values[ids[meshes[name].f[:, 0]]]
    size = 560
    y, x = np.indices((size, size), dtype=float)
    local = (np.c_[x.ravel(), y.ravel()] + 0.5) / size - 0.5
    result = []
    for c in cameras:
        frame = axes(c["yaw"], c["pitch"])
        origins = c["at"] + (local * c["frame"]) @ frame[:2] + frame[2] * 900
        ray = np.broadcast_to(-frame[2], origins.shape)
        hit = scene.run(origins.astype("f"), ray.astype("f"), output=1)
        rgb = np.full((len(origins), 3), [244, 241, 235], dtype=np.uint8)
        for geom, name in enumerate(names):
            seen = (hit["geomID"] == geom) & (hit["primID"] >= 0)
            tri = hit["primID"][seen]
            if name == "Cap":
                u, v = hit["u"][seen], hit["v"][seen]
                uv = meshes[name].uv[meshes[name].f[tri], 0]
                q = (uv * np.c_[1 - u - v, u, v]).sum(1) * 1.16 - 0.08
                rgb[seen] = colors[index(q)]
            elif name in tail:
                rgb[seen] = tail[name][tri]
            else:
                rgb[seen] = [57, 50, 63] if name == "Ribbons" else [28, 25, 31]
        result.append(Image.fromarray(rgb.reshape(size, size, 3)))
    return result
