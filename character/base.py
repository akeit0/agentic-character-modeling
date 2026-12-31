"""Load the calibrated, expressive foundation. Preserve bind space and corrective dependencies."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from core.asset import Asset
from core.mesh import BASIS, Model, smooth, srgb
from tools.foundation.face_checks import decode

ROOT = Path(__file__).resolve().parents[1]


def portrait(recipe, quality, review=None):
    # Sparse inner canthus quads cannot carry asymmetric apertures through surprise.
    density = "high" if recipe.get("eyes") else quality
    path = ROOT / "assets/base" / (density + ".glb")
    asset = Asset(path)
    doc = asset.doc
    meshes, profile = decode(path)
    relief = float(recipe["face"].get("depthFairing", 0))
    if not 0 <= relief <= 138:
        raise ValueError("depthFairing must be within one eye-to-chin span")
    measured = bool(recipe.get("eyes"))
    from .articulation import Mouth

    mouth = Mouth(meshes, profile)
    if relief:
        import warnings

        warnings.warn(
            "depthFairing is retired. Depth is constructed from the foundation."
        )
    if review:
        review.add("base", "Skin", meshes["Skin"])
    model = Model(
        dict(base=profile["origin"][1], metresPerUnit=profile["scale"], palette={}),
        quality,
    )
    model.meshes = meshes
    profile.update(id=recipe["name"], faceDensity=density)
    colors = recipe["colors"]
    skin = np.array(colors["skin"], float)
    iris = np.array(colors["iris"], float)
    shift = skin - [254, 223, 200]
    for item in doc["images"]:
        view = doc["bufferViews"][item["bufferView"]]
        i = view.get("byteOffset", 0)
        image = Image.open(BytesIO(asset.bin[i : i + view["byteLength"]]))
        data = np.asarray(image).astype(float)
        rgb = data[:, :, :3]
        if item["name"] == "Paint":
            # Remove the source's decorative cheek hatching from the neutral
            # foundation while retaining the soft blush and mobile pigment.
            import cv2

            mask = (
                (rgb[:, :, 0] > 208)
                & (rgb[:, :, 0] - rgb[:, :, 1] > 71)
                & (rgb[:, :, 1] > 81)
            )
            softened = cv2.GaussianBlur(rgb, (0, 0), len(rgb) * 0.007)
            rgb[mask] = softened[mask]
            rgb += shift
        if item["name"] == "Iris":
            t = rgb @ [0.45, 0.4, 0.15]
            palette = np.array(
                [iris * 0.17, iris * 0.45, iris, iris * 0.53 + 119, [255] * 3]
            )
            rgb[:] = np.stack(
                [np.interp(t, [0, 46, 109, 189, 242], c) for c in palette.T], -1
            )
        model.images[item["name"]] = np.clip(data, 0, 255).astype("B")
    for mat in doc["materials"]:
        pbr = mat["pbrMetallicRoughness"]
        opt = dict(
            rough=pbr["roughnessFactor"],
            unlit="KHR_materials_unlit" in mat.get("extensions", {}),
        )
        if "baseColorTexture" in pbr:
            ix = doc["textures"][pbr["baseColorTexture"]["index"]]["source"]
            opt["map"] = doc["images"][ix]["name"]
        if "KHR_materials_specular" in mat.get("extensions", {}):
            opt["specular"] = mat["extensions"]["KHR_materials_specular"][
                "specularFactor"
            ]
        if mat.get("alphaMode") == "BLEND":
            opt["alpha"] = 1
        model.materials[mat["name"]] = opt
    for entry in doc["meshes"]:
        name = entry["name"]
        part = meshes[name]
        prim = entry["primitives"][0]
        at = prim["attributes"]
        part.material = doc["materials"][prim["material"]]["name"]
        part.attrs.update(
            joints=asset.array(at["JOINTS_0"]).astype(int),
            weights=asset.attribute(at["WEIGHTS_0"]).astype(float),
        )
        if "COLOR_0" in at:
            c = asset.attribute(at["COLOR_0"])
            part.rgb = srgb(c[:, :3])
            if c.shape[1] == 4:
                part.attrs["opacity"] = c[:, 3]
            if name in ("Ears", "Sclera", "OverhangL", "OverhangR"):
                part.rgb += shift * (1 if name == "Ears" else 0.42)
            if name in ("Brows", "Lashes", "Kohl"):
                part.rgb = part.rgb.mean(1, keepdims=True) * 0.84 + np.array(
                    colors["hair"]
                ) * (0.26 if name == "Brows" else 0.085)
    # Each eyeball and its pivot undergo an identical translation. Keep the
    # dental arch rigid. Attenuate displacement before the jaw and hairline.
    if measured:
        from dataclasses import replace

        # Registration produces only targets. The actual skin is built from
        # the untouched foundation after all projected landmarks are known.
        rest = meshes["Skin"]
        meshes["Skin"] = replace(rest)
    dx = float(recipe["face"]["pupilSpan"] / 2 - profile["marks"]["pupilL"][0])
    dy = float(recipe["face"]["mouthY"] - profile["marks"]["mouth"][1])
    frame = float(recipe["face"].get("breadth", 1))
    if not 0.58 <= frame <= 1.24 or abs(dx) > 21 or abs(dy) > 17:
        raise ValueError("Landmarks outside this base's supported fit range")

    eye_scale = float(recipe["face"].get("eyeScale", 1))
    jaw = float(recipe["face"].get("jawScale", 1))
    if not 0.45 <= eye_scale <= 1.15 or not 0.78 <= jaw <= 1.16:
        raise ValueError("Unsupported eye or jaw scale")

    def eye_fit(p):
        # Rigid optical parts share a pole. Only XY transfers to the lid guides.
        anchor = np.broadcast_to(profile_anchor, p.shape).copy()
        anchor[:, 0] *= np.sign(p[:, 0])
        return (
            (p - anchor) * eye_scale
            + anchor
            + np.c_[np.sign(p[:, 0]) * dx, p[:, 1] * 0, p[:, 1] * 0]
        )

    lift = float(recipe["face"].get("cornerLift", 4))
    neutral_seal = None
    if "sealOffsets" in recipe["face"]:
        from .fitting import seal_field

        neutral_seal = seal_field(meshes["Contact"], recipe["face"]["sealOffsets"])
    elif not -1 <= lift <= 5:
        raise ValueError("Unsupported corner lift")
    profile_anchor = np.asarray(profile["marks"]["pupilL"])

    def fit(p, pressure=1):
        x, y, z = p.T
        delta = p.copy()
        orbit = smooth(159, 225, y) * (1 - smooth(320, 354, y)) * smooth(5, 74, z)
        orbit *= smooth(0, 22, abs(x)) * (1 - smooth(119, 161, abs(x)))
        # Scale the skull independently of the tooth arch. The orbital
        # transform below replaces this field inside the socket.
        frame_weight = (1 - smooth(398, 452, y)) * (
            1 - smooth(291, 346, y) * (1 - smooth(21, 86, abs(x))) * smooth(50, 132, z)
        )
        delta[:, 0] += x * (frame - 1) * frame_weight
        delta[:, 1] += (float(recipe["face"].get("crownY", 51)) - 51) * (
            1 - smooth(45, 224, y)
        )
        axes = 2 if measured else 3
        delta[:, :axes] += (eye_fit(p)[:, :axes] - delta[:, :axes]) * orbit[:, None]
        delta[:, 0] += (
            x
            * (jaw - 1)
            * smooth(321, 372, y)
            * smooth(30, 83, abs(x))
            * smooth(-5, 63, z)
        )
        delta[:, 1] += (
            dy * smooth(320, 345, y) * (1 - smooth(391, 423, y)) * smooth(58, 100, z)
        )
        if neutral_seal is None:
            lip = (
                smooth(3, 21, abs(x))
                * (1 - smooth(24, 49, abs(x)))
                * smooth(126, 155, z)
            )
            move = (4 - lift) * lip
        else:
            move = neutral_seal(x) * smooth(126, 155, z)
        delta[:, 1] += pressure * move * smooth(327, 349, y) * (1 - smooth(365, 393, y))
        return delta

    for name, part in meshes.items():
        if name in ("Teeth", "Tongue"):
            part.p[:, 1] += dy
        elif name.startswith(("Iris", "Overhang")) or name == "Sclera":
            part.deform(eye_fit, profile["parents"])
        elif name in ("Skin", "Contact", "Oral"):
            mouth.register(part, fit, profile)
        else:
            part.deform(fit, profile["parents"])
    for k, p in profile["marks"].items():
        profile["marks"][k] = fit(np.array([p], float))[0].tolist()
    from .fitting import facial_field

    if review and not measured:
        review.add("dimensions", "Skin", meshes["Skin"])

    contours = recipe.get("proportions", {})
    arcs = recipe.get("silhouettes", {})
    if arcs:
        profile["silhouettes"] = arcs
    if contours or arcs:
        warp = facial_field(
            meshes["Skin"],
            {
                k: v
                for k, v in contours.items()
                if not measured or k not in ("nose", "jaw")
            },
            profile["marks"]["mouth"][1],
            arcs,
        )
        center = np.asarray([profile["marks"]["mouth"]])
        translation = warp(center) - center
        for name, part in meshes.items():
            if name == "Teeth":
                part.p += translation
            elif not name.startswith(("Iris", "Overhang", "Sclera")):
                part.deform(warp, profile["parents"])
        for k, p in profile["marks"].items():
            profile["marks"][k] = warp(np.array([p]))[0].tolist()
        if review and not measured:
            review.add("profile", "Skin", meshes["Skin"])
    mouth.registration(meshes["Skin"])
    bones = doc["skins"][0]
    inv = asset.array(bones["inverseBindMatrices"])[:, 12:15]
    joints = []
    for idx, parent, t in zip(
        bones["joints"], [None, "Chest", "Neck", "Head", "Head"], inv, strict=True
    ):
        pos = model.origin - t * BASIS / model.scale
        name = doc["nodes"][idx]["name"]
        if name.startswith("Eye"):
            pos = eye_fit(pos[None])[0]
        joints.append((name, parent, pos.tolist()))
    rig = dict(profile=profile, joints=joints)
    visible = recipe.get("projection", {}).get("visibility")
    if visible and "ears" in visible:
        # The opening belongs to the hairstyle. Register the bottom of
        # each pinna without forcing the whole ear into the visible slit.
        ear = meshes["Ears"]
        for sign, label in [(-1, "left"), (1, "right")]:
            guide = visible["ears"][label]
            desired = (guide["bottom"] - visible["origin"][1]) / visible["scale"]
            use = sign * ear.p[:, 0] > 0
            amount = desired - ear.p[use, 1].max()
            if abs(amount) > 0.48 * np.ptp(ear.p[use, 1]):
                raise ValueError("Check ear registration against temple and jaw")
            ear.p[use, 1] += amount
            if "rim" in guide:
                # Only stations where the lobe itself meets the hair
                # behind it are a measurement of the outside of the ear.
                from .fitting import cross

                yy, xx = np.array(guide["rim"], float).T
                levels = (yy - visible["origin"][1]) / visible["scale"]
                actual = [
                    np.max(q[:, 0] * sign) * sign
                    for q in cross(ear.p, ear.f, 1, levels, use)
                ]
                dx = float(
                    np.median((xx - visible["origin"][0]) / visible["scale"] - actual)
                )
                if abs(dx) > 0.18 * np.ptp(ear.p[use, 0]):
                    raise ValueError("Lobe is not an identifiable outside edge")
                ear.p[use, 0] += dx
    if recipe.get("eyes"):
        from .eye_rig import fit as fit_eyes

        fit_eyes(model, rig, recipe["eyes"])
        mouth.isolate(meshes["Skin"])
    registered_jaw = None
    if "jaw" in arcs:
        from .section_fit import shape_jaw

        fitted = shape_jaw(model.meshes, rig, arcs["jaw"], visible)
        if visible and visible.get("ears"):
            registered_jaw = fitted
        if review and not measured:
            review.add("jaw", "Skin", meshes["Skin"])
    if measured:
        from .eye_rig import finish_ink
        from .face_surface import construct

        construct(
            model,
            rig,
            contours,
            rest,
            review,
            recipe.get("projection", {}).get("profile"),
            registered_jaw,
        )
    profile["flesh"] = dict(recipe["face"].get("flesh", {}))
    if "jawActing" in recipe["face"]:
        profile["jawActing"] = dict(recipe["face"]["jawActing"])
    if "oralAnatomy" in recipe["face"]:
        profile["oralAnatomy"] = dict(recipe["face"]["oralAnatomy"])
        profile.setdefault("jawActing", {})
    mouth.construct(meshes, profile)
    if measured:
        if recipe["eyes"].get("closure"):
            from .closure import seat_shadow

            seat_shadow(model.meshes, rig)
        finish_ink(model, profile, recipe["eyes"])
        if "nosePaint" in recipe["face"]:
            from .nose_paint import paint

            paint(model, recipe["face"]["nosePaint"], profile["marks"]["mouth"][1])
        if review:
            review.add("surface", "Skin", meshes["Skin"])
    return model, rig


def bind(model, rig):
    ids = [j[0] for j in rig["joints"]]
    for name, joint in model.attachments.items():
        part = model.meshes[name]
        if "weights" not in part.attrs:
            part.attrs.update(
                joints=np.tile([ids.index(joint), 0, 0, 0], (len(part.p), 1)),
                weights=np.tile([1.0, 0, 0, 0], (len(part.p), 1)),
            )
