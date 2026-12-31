"""Line up generated and unused views without fitting to the evaluation tiles."""

import json

from PIL import Image, ImageDraw, ImageOps


def compare(path, folder):
    data = json.loads((folder / "measurements.json").read_text(encoding="utf8"))
    source = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    if data.get("crop"):
        source = source.crop(data["crop"])
    image = Image.new("RGB", source.size, "#f5f1e9")
    image.paste(source, mask=source.getchannel("A"))
    count = data["views"]
    pitch = image.width / count
    l, y, r, v = data["eyes"]
    scale = data["scale"]
    # Use only the first camera for scale and vertical origin. Other tiles
    # remain horizontally centred, even if the illustrator moved the head.
    cy = (y + v) * 0.5 + (388 - 280) * scale
    size = 368
    columns = [("front", 0)]
    if count == 8 and (
        "back" not in data["guides"]
        or round(data["guides"]["back"]["view"]["crop"][0] / pitch) == 4
    ):
        columns.extend([("diagonal", 1), ("side", 6)])
    if "back" in data["guides"]:
        columns.append(("rear", data["guides"]["back"]["view"]["crop"][0] / pitch))
    paper = Image.new("RGB", (size * len(columns), size * 2 + 22), "#f5f1e9")
    for k, (key, i) in enumerate(columns):
        cx = (l + r) / 2 if i == 0 else pitch * (round(i) + 0.5)
        box = (round(i * pitch), 0, round((i + 1) * pitch), image.height)
        panel = image.crop(box)
        width = 914 * scale
        factor = width / size
        ref = panel.transform(
            (size, size),
            Image.Transform.AFFINE,
            (factor, 0, cx - box[0] - width / 2, 0, factor, cy - width / 2),
            resample=Image.Resampling.BICUBIC,
            fillcolor="#f5f1e9",
        )
        pose = Image.open(folder / ("model-" + key + ".png"))
        paper.paste(ref, (k * size, 0))
        paper.paste(
            pose.resize((size, size), Image.Resampling.LANCZOS), (k * size, size + 22)
        )
        label = key + ("   /   comparison" if key == "diagonal" else "   /   input")
        ImageDraw.Draw(paper).text((k * size + 12, size + 3), label, fill="#443755")
    paper.save(folder / "compare.png")
    if (folder / "model-eyeFront.png").is_file():
        from .eye_report import compare_eyes

        compare_eyes(image, data, folder)
    if (folder / "model-jaw0.png").exists() or (
        folder / "model-shoulders.png"
    ).exists():
        compare_sections(image, data, folder)
    if (folder / "recipe.json").exists():
        matched(path, data, folder)


def matched(path, book, folder):
    """Register renders with their drawing. Never align them by fitted features."""
    from pathlib import Path

    from .projection import verify

    recipe = json.loads((folder / "recipe.json").read_bytes())
    if not recipe.get("projection") or book.get("crop"):
        return
    camera = json.loads((folder / "views.json").read_bytes())
    s = book["scale"]
    x, y = book["origin"]
    panels = []
    sources = {"front": verify(path, recipe["source"])}
    portrait = "portrait" if "portrait" in camera else "front"

    def add(title, name, box, guide, side=None, trace=None):
        if name not in camera or not (folder / f"model-{name}.png").exists():
            return
        view = camera[name].get("view", {"frame": 914, "at": [0, 388, 0]})
        w = view["frame"]
        u, v, z = view["at"]
        ox, oy = side["origin"] if side else (x, y)
        sx, sy = side["pxPerUnit"] if side else (s, s)
        ix = ox + sx * (z if side else u) - abs(sx) * w / 2
        iy = oy + sy * (v - w / 2)
        l, t, width, height = box
        panels.append(
            {
                "title": title,
                "name": name,
                "box": [ox + l * abs(sx), oy + t * sy, width * abs(sx), height * sy],
                "placement": [ix, iy, w * abs(sx), w * sy],
                "source": "side" if side else "front",
                "guide": guide,
                "trace": trace,
            }
        )

    add(
        "Overview",
        "front",
        [-402, -40, 804, 896],
        "First check head-to-shoulder proportions, hair overlap and the transition from neck to chest.",
    )
    add(
        "Face and hair",
        portrait,
        [-232, -54, 464, 538],
        "Check overlap on both sides, width from the part and tip direction.",
    )
    add(
        "Cat ears and headband",
        portrait,
        [-232, -66, 464, 195],
        "Check both roots, inner and outer peaks and the edges hidden by the band. Confirm tilt in the side hair view.",
    )
    add(
        "Cheeks and side locks",
        portrait,
        [-143, 249, 286, 194],
        "Trace both visible cheeks and the tips beside them. Hide hair at the same camera position for the jaw check.",
    )
    add(
        "Cheeks and jaw",
        "jaw0",
        [-143, 249, 286, 194],
        "Occluders are hidden here. Distinguish the skin edge from the hair outline.",
    )
    for label, sign in [("Screen left", -1), ("Screen right", 1)]:
        add(
            label + " ear",
            portrait,
            [sign * 108 - 36, 274, 72, 106],
            "Check exposed ear regions and the parts hidden by hair or cheek. Compare excess and missing coverage separately.",
        )
    add(
        "Both eyes",
        "eyeFront",
        [-144, 202, 288, 135],
        "Check the opening, inner corner branches, bright gap between them and returning lashes on each side.",
    )
    add(
        "Closed mouth",
        "jaw0",
        [-45, 344, 90, 45],
        "Compare corner and centre heights and line thickness. Check tooth and mouth collisions separately.",
    )
    add(
        "Neckband",
        "shoulders",
        [-86, 390, 172, 105],
        "Follow the top and bottom edges around the neck, excluding hardware.",
    )
    add(
        "Neck and shoulders",
        "shoulders",
        [-264, 365, 528, 261],
        "Check for neck pinching. Trace both shoulder heights and both edges of each strap.",
    )
    add(
        "Fringe",
        portrait,
        [-164, 38, 328, 287],
        "Distinguish the forehead gap, forked tips, cast shadows and actual steps in the surface.",
    )
    add(
        "Chest connections",
        "shoulders",
        [-95, 460, 190, 122],
        "Follow the four straps into the ring. Projected overlap alone cannot establish contact.",
    )
    side = recipe["projection"].get("profile")
    if "nosePaint" in recipe["face"]:
        marks = None
        if (folder / "nose-paint.json").is_file():
            readback = json.loads((folder / "nose-paint.json").read_bytes())["observed"]
            if all(not m.get("missing") for m in readback.values()):
                marks = {
                    "kind": "points",
                    "source": [m["target"] for m in readback.values()],
                    "model": [m["center"] for m in readback.values()],
                }
        add(
            "Nose mark and highlight",
            "jaw0",
            [-49, 283, 98, 91],
            "Review the dot and highlight separately. Use the skin contour to locate the nose tip in profile.",
            trace=marks,
        )
    if side:
        sources["side"] = verify(path.with_name(side["file"]), side["sha256"])
        if "volume" in side:
            from tools.foundation.face_checks import decode

            from .volume import arc, support_line

            skin = decode(folder / "model.glb")[0]["Skin"]
            for key, label in (("fit", "Oblique cheek"), ("check", "Opposite cheek")):
                guide = side["volume"][key]
                yaw = -guide["sign"] * guide["yaw"]
                panel = {
                    "origin": [guide["originX"], guide["originY"]],
                    "pxPerUnit": guide["scale"],
                }
                h, _ = arc(guide)
                support = support_line(skin, h, guide["yaw"], guide["sign"])
                xline = guide["originX"] + guide["sign"] * support * guide["scale"][0]
                trace = {
                    "kind": "line",
                    "source": [[x, y] for y, x in guide["visible"]],
                    "model": [
                        [round(float(x), 3), y]
                        for x, (y, _) in zip(xline, guide["visible"], strict=True)
                    ],
                }
                for layer, extra in (("face", " / Hair hidden"), ("all", "")):
                    add(
                        label + extra,
                        f"arc{yaw:g}{layer}",
                        [-230, -30, 460, 485],
                        f"Estimated angle {abs(yaw)} degrees. Hold eye height and scale fixed. Compare visible skin segments. The dashed line joins the endpoints.",
                        panel,
                        trace,
                    )
        for view, check in [(side, False), (side.get("holdout"), True)]:
            if not view:
                continue
            left = view["pxPerUnit"][0] < 0
            name = "profileLeft" if left else "profileRight"
            if left and name not in camera:
                name = "side"
            box = [-222 if left else 39, 201, 183, 237]
            title = "Opposite view check" if check else "Profile"
            add(
                title,
                name,
                box,
                "Validation only. Keep the origin fixed and compare the direction of errors at the forehead, nose, lips and chin."
                if check
                else "Forehead, nose root, tip, upper lip and chin. Lock profile scale and origin.",
                view,
            )
            add(
                title + " / Hair hidden",
                name + "Bare",
                box,
                "Check the eyes, lashes, nose and lips. Compare with hair visible to distinguish depth from occlusion.",
                view,
            )
            if not check:
                add(
                    "Hair in profile",
                    name,
                    [-276, -62, 552, 556],
                    "Check ear tilt, fringe clearance, the crown-to-back tangent and the ends.",
                    view,
                )
    if not panels:
        return
    doc = Path(__file__).with_name("matched.html").read_text(encoding="utf8")
    if (folder / "face-sections.html").is_file():
        doc = doc.replace(
            "</h1>", '</h1><a href="face-sections.html">Cheek and nose sections</a> ', 1
        )
    content = json.dumps([sources, panels], ensure_ascii=False)
    (folder / "matched.html").write_text(
        doc.replace("/*REGISTERED*/", content), encoding="utf8"
    )


def compare_sections(image, book, folder):
    """Use one scale per reference and render pair. Obliques show geometry only."""
    views = json.loads((folder / "views.json").read_text(encoding="utf8"))
    x, y = book["origin"]
    rows = []
    for label, box in (("jaw0", (0, 228, 760, 552)), ("shoulders", (0, 310, 980, 705))):
        if label not in views:
            continue
        v = views[label]["view"]
        width = v["frame"] * book["scale"]
        w = width / views[label]["size"]
        panel = image.transform(
            (box[2], box[3] - box[1]),
            Image.Transform.AFFINE,
            (
                w,
                0,
                x - width / 2,
                0,
                w,
                y + v["at"][1] * book["scale"] - width / 2 + box[1] * w,
            ),
            resample=Image.Resampling.BICUBIC,
            fillcolor="#f5f1e9",
        )
        for name in (None, label):
            rows.append(
                (
                    panel
                    if not name
                    else Image.open(folder / f"model-{name}.png").crop(box)
                ).resize(
                    (900, round(900 * panel.height / panel.width)),
                    Image.Resampling.LANCZOS,
                )
            )
        if label == "jaw0":
            row = Image.new("RGB", (900, 230))
            for i, z in enumerate([-45, 45]):
                crop = Image.open(folder / f"model-jaw{z}.png").crop(
                    (70, 227, 690, 544)
                )
                row.paste(
                    crop.resize((450, 230), Image.Resampling.LANCZOS), (i * 450, 0)
                )
            rows.append(row)
    out = Image.new("RGB", (900, sum(a.height + 5 for a in rows) - 5), "#555060")
    y = 0
    for panel in rows:
        out.paste(panel, (0, y))
        y += panel.height + 5
    out.save(folder / "section-views.png")
