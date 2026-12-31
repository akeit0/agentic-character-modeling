"""A shared drawing plane for visual authoring. Evidence and design stay separate."""

import copy
import json

import numpy as np
from PIL import Image, ImageDraw

from core.mesh import smooth


def plate(image, book, view=0, width=640, height=960):
    x, y = book["origin"]
    if view:
        x = (view + 0.5) * image.width / book["views"]
    s = book["scale"]
    pitch = image.width / book["views"]
    tile = image.crop((round(view * pitch), 0, round((view + 1) * pitch), image.height))
    panel = tile.transform(
        (width, height),
        Image.Transform.AFFINE,
        (s, 0, x - round(view * pitch) - s * width / 2, 0, s, y - 80 * s),
        resample=Image.Resampling.BICUBIC,
        fillcolor="#eceef4",
    )
    return panel.convert("RGB")


def drawing(image, book, dest):
    sheet = plate(image, book)
    d = ImageDraw.Draw(sheet, "RGBA")
    for x in range(20, 640, 50):
        d.line((x, 0, x, 960), fill=(31, 50, 100, 70))
        for y in [4, 466, 932]:
            d.text((x + 2, y), str(x - 320), fill="#274463")
    for y in range(30, 960, 50):
        d.line((0, y, 640, y), fill=(31, 50, 100, 70))
        for x in [2, 615]:
            d.text((x, y + 1), str(y - 80), fill="#274463")
    sheet.save(dest / "drawing.png")
    sheets = []
    for key, entry in book["guides"].items():
        view = entry["view"]
        i = round(view["crop"][0] * book["views"] / image.width)
        im = plate(image, book, i)
        d = ImageDraw.Draw(im, "RGBA")
        marks = []
        for j, line in enumerate(entry["lines"]):
            q = (np.array(line) - view["origin"]) / view["scale"]
            draw = q + [320, 80]
            d.line(list(map(tuple, draw)), fill=(0, 111, 153, 190), width=2)
            a = draw[len(q) // 2]
            if all(np.linalg.norm(a - m) > 24 for m in marks):
                d.text(
                    tuple(a),
                    str(j),
                    fill="white",
                    stroke_width=1,
                    stroke_fill="#095276",
                )
                marks.append(a)
        im.save(dest / (key + "-strokes.png"))
        sheets.append(im)


def resolve(recipe, book, design, dest, image=None):
    if design["source"] != book["sha256"]:
        raise ValueError("Drawing belongs to another source")
    allowed = {
        "frontReview",
        "projection",
        "camera",
        "notes",
        "eyes",
        "pins",
        "clearances",
        "silhouettes",
        "source",
        "face",
        "body",
        "colors",
        "hair",
        "regions",
        "parts",
        "proportions",
        "observations",
        "name",
    }
    if set(design) - allowed:
        raise ValueError(f"Unknown controls {set(design) - allowed}")
    c = copy.deepcopy(design)
    c.pop("frontReview", None)  # Independent evidence must not move the model.
    c.pop("camera", None)
    for key in ("face", "colors"):
        recipe[key].update(c.pop(key, {}))
    recipe.update(c)
    if "seal" in recipe["face"]:
        from .fitting import table

        seam = table(recipe["face"].pop("seal"))
        if len(seam) != 3:
            raise ValueError("Register left corner, centre and right corner")
        recipe["face"]["sealOffsets"] = (
            (seam[[0, 2], 1] - seam[1, 1]) / book["scale"]
        ).tolist()
    visibility = recipe.get("projection", {}).get("visibility")
    if "nosePaint" in recipe["face"]:
        from .nose_paint import register

        register(recipe, book)
    if visibility:
        visibility.update(origin=book["origin"], scale=book["scale"])
    if recipe.get("projection", {}).get("profile"):
        from .projection import measured_profile

        view = recipe["projection"]["profile"]
        if "volume" in view:
            from .volume import validate

            if (
                not visibility
                or view.get("cheekSurface") != "continuous"
                or not recipe.get("eyes")
                or "jaw" not in recipe.get("silhouettes", {})
            ):
                raise ValueError(
                    "Volume requires a measured continuous cheek and visibility checks"
                )
            validate(view["volume"])
            visibility["volume"] = view["volume"]
        recipe["proportions"]["nose"] = measured_profile(view).tolist()
    for layer in recipe.get("parts", []):
        for item in layer["geometry"]:
            if "shell" in item:
                item["shell"]["origin"] = book["origin"]
                item["shell"]["scale"] = book["scale"]
    from .rails import solve

    solve(image, book, recipe, dest)
    from .section_fit import scan

    if recipe.get("silhouettes"):
        recipe["silhouettes"] = scan(image, book, recipe["silhouettes"], dest)
    if recipe.get("pins"):
        from . import anchors

        anchors.resolve(recipe, book)
        for layer in recipe["parts"]:
            for item in layer["geometry"]:
                if "shell" in item:
                    shell = item["shell"]
                    shell["z"] = recipe["pins"][shell["pinDepth"]]["position"][2]
        anchors.draw(image, book["mounts"], dest)
    if recipe.get("eyes"):
        from .eye_design import normalize, trace

        recipe["eyes"] = trace(image, book, normalize(recipe["eyes"], book), dest)
        recipe["eyes"]["scale"] = book["scale"]
        recipe["eyes"].setdefault("marginColor", recipe["colors"]["skin"])
        targets = [recipe["eyes"][side] for side in ("left", "right")]
        # Precondition the orbit from the measured openings, including
        # the protected rim margin. The full fit below uses both curves.
        recipe["face"]["pupilSpan"] = sum(e["iris"][0] for e in targets)
        recipe["face"]["eyeScale"] = float(
            np.mean([e["lid"][-1][0] - e["lid"][0][0] for e in targets]) / 79
        )
    if recipe["hair"]:
        plan = recipe["hair"]
        if "crown" in plan:
            from .crown import register_crown

            register_crown(plan["crown"], book["origin"], book["scale"])
        if "comb" in plan:
            plan["comb"].update(origin=book["origin"], scale=book["scale"])
        if plan.get("ribbons"):
            from .hair import register_ribbons

            register_ribbons(plan, book)
            for ribbon in plan["ribbons"]:
                if "profileEdge" in ribbon:
                    from .projection import calibrated

                    side = recipe.get("projection", {}).get("profile")
                    if not side:
                        raise ValueError("A temple edge needs a registered profile")
                    ribbon["profileEdge"] = calibrated(
                        side, ribbon["profileEdge"]
                    ).tolist()
        plan["color"] = recipe["colors"]["hair"]
        from .planning import combine

        book["sectionSolve"] = combine(recipe, book)
        fit_tracks(plan, book)
        from .ends import plan_ends

        book["tipSolve"] = plan_ends(plan, recipe.get("observations", {}))
    (dest / "design.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return recipe


def fit_tracks(plan, book):
    """Fit only author-designated seams, using support in more than one row."""
    from .hair import Meridian

    head = Meridian(plan)
    fits = []
    rows = np.array(plan["tracks"], float)
    for link in plan.pop("trace", []):
        before = len(fits)
        view = book["guides"][link["view"]]
        v = view["view"]
        xy = np.concatenate(
            [
                (np.array(view["lines"][i]) - v["origin"]) / v["scale"]
                for i in link["lines"]
            ]
        )
        front = link["view"] == "front"
        j = link["edge"]
        if not 0 < j < rows.shape[1] - 2:
            raise ValueError("Bind an interior edge")
        y = xy[:, 1]
        x = xy[:, 0] * (1 if front else -1)
        a = head.tracks(y)[:, j]
        p = head.head(y, a)[0]
        ok = (
            (np.abs(x - p[:, 0]) < link.get("reach", 20))
            & (y > head.top + 10)
            & (np.cos(a) * (1 if front else -1) > 0.36)
        )
        if np.sum(ok) < 3:
            raise ValueError("Insufficient support on specified stroke")
        for r in range(len(rows)):
            eligible = ok & (abs(y - rows[r, 0]) < 55)
            if np.sum(eligible) < 3:
                continue
            rad = head.head(y, a + 0.01)[0][:, 0] - p[:, 0]
            d = np.rad2deg(
                np.median(0.01 * (x[eligible] - p[eligible, 0]) / rad[eligible])
            )
            span = min(rows[r, j + 1] - rows[r, j], rows[r, j + 2] - rows[r, j + 1])
            change = float(np.clip(d, -0.32 * span, 0.32 * span))
            fits.append(
                dict(row=r, edge=j, samples=int(eligible.sum()), degrees=change)
            )
        if len(fits) == before:
            raise ValueError(f"No track station close to selected line on edge {j}")
    # Independent projections constrain one shared boundary. Aggregate
    # once, so reversing the order of the observations changes no vertex.
    for r, j in sorted({(e["row"], e["edge"]) for e in fits}):
        group = [e for e in fits if (e["row"], e["edge"]) == (r, j)]
        rows[r, j + 1] += np.average(
            [e["degrees"] for e in group], weights=[e["samples"] for e in group]
        )
    book["fittedEdges"] = fits
    plan["tracks"] = rows.tolist()
    if plan.get("aim"):
        # Invert the actual transverse section at the measured tip height.
        # Select the visible half instead of the second solution behind it.
        head = Meridian(plan)
        resolved = []
        seen = set()
        for spec in plan.pop("aim"):
            i, j = spec["root"], spec["tip"]
            if (i, j) in seen or i < 0 or j < 0:
                raise ValueError("Duplicate or negative tip")
            seen.add((i, j))
            role, _, *tips = plan["locks"][i]
            if role == "hairline":
                raise ValueError("A hairline has no loose ends")
            mass = np.array([t[0] for t in tips], float)
            u = (mass[:j].sum() + 0.5 * mass[j]) / mass.sum()
            t = tips[j]
            y = np.asarray(t[1], float)
            lo, hi = head.span(y, i)
            base = lo + u * (hi - lo)
            radius = head.profile(y.clip(head.equator, head.bottom))[0]
            _, _, ring = head.head(y, base)
            x = spec["x"] * (1 if spec["view"] == "front" else -1)
            s = (x - (1 - smooth(0, 1, ring)) * head.part[0]) / (ring * (radius + t[3]))
            if abs(s) > 1 or spec["view"] not in ("front", "back"):
                raise ValueError("Tip outside section")
            a = np.arcsin(s)
            if spec["view"] == "back":
                a = np.pi - a
            t[2] = float(np.rad2deg(np.angle(np.exp(1j * (a - base)))))
            if abs(t[2]) > 90:
                raise ValueError("Tip requested on opposite side of head")
            resolved.append(dict(**spec, turn=t[2]))
        book["fittedTips"] = resolved
