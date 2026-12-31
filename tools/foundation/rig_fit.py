"""Transfer a complete, articulated common head to a large-aperture drawing."""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import apertures, face_checks

BASE = Path(__file__).resolve().parents[2] / "assets/base/high.glb"


def read_rig(model):
    from core.asset import Asset
    from core.mesh import BASIS, srgb

    asset = Asset(BASE)
    data = json.loads(BASE.with_suffix(".json").read_bytes())
    if asset.sha != data["sha256"]:
        raise ValueError("Boundary loops belong to another head")
    meshes, profile = face_checks.decode(BASE)
    model.meshes = meshes
    doc = asset.doc
    for entry in doc["meshes"]:
        part = meshes[entry["name"]]
        prim = entry["primitives"][0]
        attr = prim["attributes"]
        part.attrs.update(
            weights=asset.attribute(attr["WEIGHTS_0"]),
            joints=asset.array(attr["JOINTS_0"]),
        )
        if "COLOR_0" in attr:
            rgba = asset.attribute(attr["COLOR_0"])
            part.rgb = srgb(rgba[:, :3])
            part.attrs["opacity"] = rgba[:, 3]
        mat = doc["materials"][prim["material"]]
        pbr = mat["pbrMetallicRoughness"]
        opts = {
            "twoSided": mat["doubleSided"],
            "rough": pbr["roughnessFactor"],
            "unlit": "KHR_materials_unlit" in mat.get("extensions", {}),
        }
        if "baseColorTexture" in pbr:
            opts["map"] = doc["images"][
                doc["textures"][pbr["baseColorTexture"]["index"]]["source"]
            ]["name"]
        if "alphaMode" in mat:
            opts["alpha"] = 1.0
        part.material = mat["name"]
        model.materials[part.material] = opts
    skin = doc["skins"][0]
    inverse = asset.array(skin["inverseBindMatrices"])
    nodes = doc["nodes"]
    parents = {c: n["name"] for n in nodes for c in n.get("children", [])}
    bind = profile["origin"] - inverse[:, 12:15] * BASIS / profile["scale"]
    joints = [
        (nodes[i]["name"], parents.get(i), p)
        for i, p in zip(skin["joints"], bind, strict=True)
    ]
    profile.update(
        id=model.recipe["id"], scale=model.scale, origin=model.origin.tolist()
    )
    return {"joints": joints, "profile": profile}, {
        k: np.asarray(v) for k, v in data["loops"].items()
    }


def oral_similarity(points, center, target, scale):
    if not 0 < scale <= 1:
        raise ValueError("Expected positive mouth reduction")
    return (points - center) * scale + target


def nasal_profile(points, side):
    """Convert the observed centre of the side stroke to head space."""
    curve = np.asarray(points, dtype=float)
    if (
        side["yaw"] != 90
        or curve.ndim != 2
        or curve.shape[1] != 2
        or len(curve) < 4
        or not np.isfinite(curve).all()
        or np.any(np.diff(curve[:, 1]) <= 0)
        or np.argmin(curve[:, 0]) in (0, len(curve) - 1)
    ):
        raise ValueError("Expected ordered side-view points from bridge to upper lip")
    curve = (curve - side["origin"]) / side["scale"]
    return PchipInterpolator(curve[:, 1], -curve[:, 0], extrapolate=False)


def fit_nose(skin, line, obs, rim, seam):
    """Constrain the midline after fairing, keeping the eye and lip attachments."""
    from core.face.silhouette import sections
    from core.mesh import smooth
    from scipy.spatial import cKDTree

    side = obs["side"]
    scale, oy = side["scale"], side["origin"][1]
    eye = obs["eye"]
    start, stop = line.x[[0, -1]]
    rows = np.linspace(start, stop, round((stop - start) * scale) + 1)
    target = line(rows)

    def outline():
        return np.array([cut[:, 2].max() for cut in sections(skin, rows)])

    old = outline()
    x, y, z = skin.p.T
    # Use the actual centre column, rather than the most anterior point
    # of a moving cheek. Never move the boundary rings shared with the rig.
    central = (abs(x) < 1e-4) & (z > 0)
    yy, zz = y[central], z[central]
    order = np.argsort(yy)
    axes = np.clip(y, start, stop)
    shift = line(axes) - np.interp(axes, yy[order], zz[order])
    half = eye[0]
    safe = smooth(0, 0.22 * half, cKDTree(rim).query(skin.p)[0])
    safe *= smooth(0, 0.045 * half, cKDTree(seam).query(skin.p)[0])
    # Below the tip narrow the constraint toward the philtrum.
    # The lateral upper lip must keep its thickness above the incisors.
    tip = line.x[np.argmax(line(line.x))]
    mask = smooth(0.58 * half, 0, abs(x))
    mask += smooth(tip, stop - 6, y) * (smooth(0.155 * half, 0, abs(x)) - mask)
    weight = (
        safe
        * mask
        * smooth(0, eye[2], z)
        * smooth(start - 0.72 * half, start, y)
        * smooth(stop, stop - 0.036 * half, y)
    )
    skin.p[:, 2] += weight * shift
    new = outline()

    def bend(curve):
        # The half-rise is stable even if the tip itself is nearly vertical.
        mid = (curve[0] + curve.max()) / 2
        i = np.flatnonzero(curve >= mid)[0]
        if i == 0:
            return None
        return float(
            (np.interp(mid, curve[i - 1 : i + 1], rows[i - 1 : i + 1]) - eye[1]) * scale
        )

    return {
        "halfRiseBelowEyePx": [bend(c) for c in (target, old, new)],
        "columns": ["sideY", "inkX", "beforeX", "afterX"],
        "rows": np.column_stack(
            [
                oy + rows * scale,
                *[side["origin"][0] - v * scale for v in (target, old, new)],
            ]
        ).round(3),
    }


def fit_lower_lip(parts, seam, target, side, mouth):
    """Keep the lower lip and the outside of the oral wall sewn together."""
    from core.mesh import smooth

    skin = parts["Skin"]
    lip = seam[1, len(seam[1]) // 2]
    pose = mouth["pose"]
    sample = (np.array(mouth["lowerProfile"]) - side["origin"]) / side["scale"]
    initial = (skin.p + skin.morph[pose])[lip]
    depth = -np.interp(initial[1], sample[:, 1], sample[:, 0])
    retreat = max(0, initial[2] - depth)
    if retreat > 0.5 * (initial[1] - target[1]):
        raise ValueError("Check lower lip registration against the open mouth")

    def adjusted(points):
        x, y, z = (points - target).T
        w = smooth(0, initial[1] - target[1], y) * smooth(30, 12, y)
        w *= smooth(22, 6, abs(x)) * smooth(-9, 0, z)
        q = points.copy()
        q[:, 2] -= retreat * w
        return q

    for name in ["Skin", "Contact"]:
        mesh = parts[name]
        rest = adjusted(mesh.p)
        for key in parts["Contact"].morph:
            mesh.morph[key] = adjusted(mesh.p + mesh.morph[key]) - rest
        mesh.p = rest
    return {
        "before": initial,
        "after": (skin.p + skin.morph[pose])[lip],
        "retreatPx": retreat * side["scale"],
    }


def set_back_mouth(parts, seam, side, mouth, tip):
    """Apply the art direction separately from the measured side stroke."""
    from core.mesh import smooth

    skin = parts["Skin"]
    scale = side["scale"]
    amount = mouth["setbackPx"] / scale
    radius = np.ptp(skin.p[seam, 0]) / 2
    lip = skin.p[seam[0, len(seam[0]) // 2]]
    x, y, z = skin.p.T
    # One rigid setback all the way through the mouth and the dental seat.
    # The fade is in bind space so every point on the seam travels together.
    field = smooth(tip, skin.p[seam, 1].min(), y)
    field *= smooth(5 * radius, 1.5 * radius, abs(x))
    field *= smooth(lip[2] - 7 * radius, lip[2] - 3 * radius, z)
    if not np.allclose(field[seam], 1):
        raise ValueError("Mouth setback would separate the lip seam")

    # Below the lip, the jaw turn can bring the chin pad forward again.
    # Measure that excess separately in closed and drawn-open positions.
    sx, sy = ((np.array(mouth["lowerProfile"]) - side["origin"]) / scale).T
    rows = sy[2:]

    def excess(points):
        axis = points[(abs(points[:, 0]) < 1e-4) & (points[:, 2] > 0)]
        axis = axis[axis[:, 1].argsort()]
        ahead = np.maximum(0, np.interp(rows, axis[:, 1], axis[:, 2]) + sx[2:])
        return PchipInterpolator(rows, ahead)(np.clip(points[:, 1], *rows[[0, -1]]))

    pose = mouth["pose"]
    opened = skin.p + skin.morph[pose]
    blend = smooth(rows[0], rows[2], y) * smooth(
        rows[-1] + radius, rows[-1] - radius / 2, y
    )
    neutral = excess(skin.p)
    skin.morph[pose][:, 2] -= field * blend * (excess(opened) - neutral)
    skin.p[:, 2] -= field * (amount + blend * neutral)
    for name in ("Teeth", "Oral", "Tongue", "Contact"):
        parts[name].p[:, 2] -= amount
    return {"setbackPx": mouth["setbackPx"], "depth": amount}


def seat_smiles(parts, seam):
    """Retain the opening in XY and slide the widened lips over the fitted face."""
    from dataclasses import replace

    from core.mesh import smooth
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    from .dentition import section_front

    skin, wall = parts["Skin"], parts["Contact"]
    center = skin.p[seam[0, len(seam[0]) // 2]]
    radius = np.ptp(skin.p[seam, 0]) / 2
    local = (skin.p - center) / radius
    chart = skin.p[(abs(local[:, :2]).max(1) < 5) & (local[:, 2] > -3)]
    surface = LinearNDInterpolator(chart[:, :2], chart[:, 2])
    # Contact is a loft from the lip loop to the stationary oral lining.
    # Match the actual vertices rather than assuming an ordering of the banks.
    columns = 2 * (seam.shape[1] - 1)
    # Upper and lower banks coincide in neutral, so match in an open pose.
    distance, outer = cKDTree(skin.p + skin.morph["laugh"]).query(
        (wall.p + wall.morph["laugh"])[:columns]
    )
    if distance.max() > 1e-5 or not np.array_equal(np.sort(outer), np.unique(seam)):
        raise ValueError("Contact loft does not start on the lip seam")
    report = {}
    teeth = parts["Teeth"].p
    upper = teeth[: len(teeth) // 2]
    pad = center[2] - upper[:, 2].max()
    # Sample possible incisal heights from the transferred arch up to the
    # small smile. Retain the deepest visible edge with room for the enamel.
    edge = min((skin.p + skin.morph["happy"])[seam[0], 1]) - pad / 8
    levels = np.linspace(upper[:, 1].max(), min(upper[:, 1].max(), edge), 65)
    feasible = np.ones(len(levels), dtype=bool)
    for key in ("happy", "laugh"):
        p = skin.p + skin.morph[key]
        x, y, z = ((p - center) / radius).T
        weight = smooth(4, 2, np.hypot(x, y)) * smooth(-2.5, -1.4, z)
        weight *= smooth(-2, -1.3, y)
        active = weight > 0
        # The opening stretches the neutral arc sideways. Follow the material
        # longitude at the newly posed height. Using the expanded X here cuts
        # a deep notch in the profile as soon as the two lips separate.
        fitted = surface(skin.p[active, 0], p[active, 1])
        # Continue the central upper lip across its two flanks. Otherwise
        # the upturned bands can stand proud of both the nose and the centre.
        mid = p[seam[0, len(seam[0]) // 2]]
        ceiling = mid[2] + 0.35 * (mid[1] - p[active, 1])
        fitted -= (
            smooth(-1.5, -0.8, y[active])
            * smooth(0, -0.35, y[active])
            * np.maximum(0, fitted - ceiling)
        )
        excess = p[active, 2] - fitted
        if not np.isfinite(excess).all():
            raise ValueError("Smile extends beyond the neutral skin chart")
        # Smooth one-sided constraint. Preserve the jaw's backward travel.
        softness = radius / 17
        shift = np.zeros(len(p))
        shift[active] = weight[active] * softness * np.logaddexp(0, excess / softness)
        skin.morph[key][:, 2] -= shift
        depth = (wall.p + wall.morph[key])[:, 2].reshape(-1, columns)
        fraction = (depth - depth[-1]) / (depth[0] - depth[-1])
        wall.morph[key][:, 2] -= (fraction * shift[outer]).ravel()
        report[key] = {"cornerRetreat": shift[seam[0, [0, -1]]], "maximum": shift.max()}
        posed = replace(skin, p=skin.p + skin.morph[key])
        feasible &= section_front(posed, levels) >= upper[:, 2].max() + pad / 4
    if not feasible.any():
        raise ValueError("No covered upper dental seat for the fitted smile")
    lift = upper[:, 1].max() - levels[feasible][0]
    upper[:, 1] -= lift
    report["upperArchLift"] = lift
    return report


def retarget(model, rig, loops, obs, spec, image):
    from core.face.review import landmarks
    from core.face.silhouette import sections
    from core.mesh import smooth

    profile = rig["profile"]
    m = model.meshes
    skin = m["Skin"]
    front = obs["front"]
    origin, scale = np.array(front["origin"]), front["scale"]
    old = np.array(profile["marks"]["pupilL"])
    pupil = np.asarray(obs["eye"])
    eye_scale = pupil[0] / old[0]
    mouth = spec["mouth"]
    center = np.array(profile["marks"]["mouth"])
    height = (mouth["centre"][1] - origin[1]) / scale
    k = mouth["restScale"]
    side = np.array(obs["profiles"][0])
    target = np.array([0, height, np.interp(height, *side.T)])
    nose = spec.get("nose")
    if nose:
        line = nasal_profile(nose["profile"], obs["side"])
        if not line.x[np.argmax(line(line.x))] < height <= line.x[-1]:
            raise ValueError("Extend the side stroke down to the lip anchor")
        target[2] = line(height)
    # Project lateral widths on the original surface before any displacement.
    # Hidden temple and crown stations are authored priors, in camera units.
    stations = np.array(spec["head"]["width"])
    levels = (stations[:, 0] - origin[1]) / scale
    width = np.array(
        [
            cut[cut[:, 2] > 80, 0].max() if y > 380 else cut[:, 0].max()
            for y, cut in zip(levels, sections(skin, levels))
        ]
    )
    gain = stations[:, 1] / width
    lateral = PchipInterpolator(
        [skin.p[:, 1].min(), *levels, 418, 470], [gain[0], *gain, gain[-1], 1]
    )
    top = (spec["head"]["crownY"] - origin[1]) / scale
    base_top = skin.p[:, 1].min()
    brow = (np.mean(np.array(obs["features"]["eye"]["brow"])[:, 1]) - origin[1]) / scale
    brow0 = np.mean(m["Brows"].p[:, 1])
    vertical = PchipInterpolator(
        [base_top, brow0, 245, 280, 310, 337, center[1], 380, 418, 530],
        [
            top,
            brow,
            280 - 35 * eye_scale,
            280,
            280 + 30 * eye_scale,
            height - 21 * k,
            height,
            height + 23 * k,
            418,
            530,
        ],
    )
    # One field for the existing lips and both banks of the skin. The
    # oral interior and the teeth are always inside its similarity region.
    inner = skin.p[loops["eyes"][0, 0, 0]]
    anchor = (np.array(obs["features"]["eye"]["inner"]) - origin) / scale

    def face(points):
        x, y, z = points.T
        a = abs(x)
        neck = smooth(352, 417, y) * smooth(107, 50, z)
        orbit = smooth(174, 247, y) * smooth(376, 308, y)
        cheek = lateral(np.clip(y, base_top, 470))
        sx = cheek + (eye_scale - cheek) * orbit * smooth(128, 90, a) * smooth(
            43, 98, z
        )
        X = x * (sx + (1 - sx) * neck)
        Y = y + (vertical(y) - y) * smooth(185, 244, y) * smooth(15, 94, z) * smooth(
            392, 311, y
        )
        Y += (top - base_top) * smooth(249, base_top, y)
        # Compress the first two chord intervals into a round return.
        # A monotonic X mapping works on both lid banks and the liner.
        dx = a - inner[0]
        duct = (
            np.exp(-((dx / 12) ** 2))
            * smooth(210, 249, y)
            * smooth(344, 310, y)
            * smooth(92, 125, z)
        )
        # Round the medial point without squeezing adjacent columns of
        # the bridge. Apply the same map in the complete blink poses.
        X += np.sign(x) * 3.4 * np.exp(-(((y - inner[1]) / 10) ** 2)) * duct
        Y += (anchor[1] - vertical(inner[1])) * 0.22 * duct
        # Broaden the occiput, preserving the registered optical depth.
        Z = z * (1 + 0.13 * smooth(10, -110, z) * smooth(410, 290, y))
        Z += smooth(0, 150, z) * (pupil[2] - old[2]) * orbit
        Z += (eye_scale - 1) * (z - old[2]) * orbit * smooth(5, 96, z)
        Z += (
            (target[2] - center[2])
            * smooth(305, 368, y)
            * smooth(432, 375, y)
            * smooth(40, 150, z)
        )
        Z -= 0.65 * np.maximum(0, z - 162) * smooth(288, 314, y) * smooth(360, 329, y)
        q = np.c_[X, Y, Z]
        influence = (
            smooth(72, 22, a)
            * smooth(305, 344, y)
            * smooth(410, 377, y)
            * smooth(115, 155, z)
        )
        return q + (oral_similarity(points, center, target, k) - q) * influence[:, None]

    def optics(p):
        sign = np.sign(p[:, 0:1])
        axis = np.c_[sign, np.ones((len(p), 2))]
        return (p - old * axis) * eye_scale + pupil * axis

    for name, mesh in m.items():
        if name in ("Teeth", "Oral", "Tongue", "Contact"):
            mesh.p = oral_similarity(mesh.p, center, target, k)
            mesh.morph = {key: d * k for key, d in mesh.morph.items()}
        elif name.startswith(("Sclera", "Overhang", "Iris")):
            mesh.p = optics(mesh.p)
            mesh.morph = {key: d * eye_scale for key, d in mesh.morph.items()}
        elif name == "Skin":
            # Material weights are evaluated in rest space, including on
            # the seam shared by the skin and the animated contact wall.
            old_keys = mesh.morph
            mesh.deform(face, profile["parents"])
            for key, d in mesh.morph.items():
                mesh.morph[key] = (
                    old_keys[key] * k if key in profile["jaw"]["turns"] else d
                )
            from core.fair import thin_plate

            x, y, z = mesh.p.T
            support = smooth(307, 340, y) * smooth(446, 402, y) * smooth(-25, 83, z)
            width_field = 20 * support * smooth(14, 31, np.hypot(x, y - height))
            from scipy.spatial import cKDTree

            rim = mesh.p[loops["eyes"]].reshape(-1, 3)
            width_field *= smooth(6, 25, cKDTree(rim).query(mesh.p)[0])
            width_field[loops["eyes"]] = 0
            width_field[loops["mouth"]] = 0
            mesh.p[:, 2] = thin_plate(mesh.p, mesh.f, width_field)[:, 2]
        else:
            mesh.deform(face, profile["parents"])
    # Smooth the entire cheek turn in 3D, not independent rows of a depth
    # map. Keep the attachment margins and the oral envelope stationary.
    dist = cKDTree(rim).query(skin.p)[0]
    free = (
        smooth(8, 31, dist)
        * smooth(23, 53, np.hypot(x, y - height))
        * smooth(456, 406, y)
    )
    strength = 13 * free * smooth(186, 306, y) * smooth(-65, 42, z)
    skin.p = thin_plate(skin.p, skin.f, strength)
    from .round_contour import fit_jaw

    contour = fit_jaw(skin, front, spec["jaw"], image, rim)
    # Anchor the sagittal outline only away from the mouth and orbital rim.
    from scipy.ndimage import gaussian_filter1d

    rows, depth = side.T
    peak = np.array([row[:, 2].max() for row in sections(skin, rows)])
    correction = gaussian_filter1d(depth - peak, 9)
    x, y, z = skin.p.T
    gate = (
        smooth(52, 3, abs(x))
        * smooth(110, 149, z)
        * smooth(346, 320, y)
        * smooth(266, 303, y)
    )
    if not nose:
        skin.p[:, 2] += gate * np.interp(y, rows, correction) * 0.55
    # Follow the measured return below the mouth. Fade at the throat.
    lower = smooth(height + 14, 392, y) * smooth(72, 136, z) * smooth(96, 25, abs(x))
    chin_depth = obs["landmarks"]["chin"][2]
    tail = np.interp(np.maximum(y, rows[0]), rows, correction)
    blend = smooth(397, 422, y)
    skin.p[:, 2] += lower * (
        (1 - blend) * tail + blend * 0.42 * (chin_depth - profile["marks"]["chin"][2])
    )
    # Stabilize the broad bridge response without changing the openings.
    dist = cKDTree(rim).query(skin.p)[0]
    fair = (
        14
        * smooth(4, 23, dist)
        * smooth(345, 321, y)
        * smooth(214, 268, y)
        * smooth(75, 32, abs(x))
        * smooth(80, 129, z)
    )
    skin.p[:, 2] = thin_plate(skin.p, skin.f, fair)[:, 2]
    nasal = (
        fit_nose(skin, line, obs, rim, skin.p[loops["mouth"]].reshape(-1, 3))
        if nose
        else None
    )
    # The drawn "rest" is open. Retarget its opening on BOTH sides of
    # the contact seam in the posed frame. Keep the deeper oral arch rigid.
    key = mouth["pose"]
    curve = (skin.p + skin.morph[key])[loops["mouth"]]
    mid = len(curve[0]) // 2
    level = curve[:, mid, 1].mean()
    aperture = curve[1, mid, 1] - curve[0, mid, 1]
    ratio = np.ptp(np.array(mouth["vertical"])[:, 1]) / scale / aperture
    for name in ("Skin", "Contact"):
        mesh = m[name]
        x, y, z = (mesh.p + mesh.morph[key]).T
        attenuation = (
            smooth(18, 7, abs(x)) * smooth(17, 5, abs(y - level)) * smooth(175, 184, z)
        )
        mesh.morph[key][:, 1] += (
            (y - level) * (ratio - 1) + height - level
        ) * attenuation
        if nose:
            # Opening the drawn lip used to bunch several rows into one
            # and push the upper lip in front of the nose. Spread the lift
            # over the interval from the measured tip to the mouth.
            tip = line.x[np.argmax(line(line.x))]
            gap = aperture * ratio * 0.5
            rest_y = mesh.p[:, 1]
            upper = smooth(13, 5, abs(x)) * smooth(174, 181, z) * (y < level)
            upper *= smooth(tip, tip + 5, rest_y)
            lift = -gap * smooth(tip, height, rest_y)
            mesh.morph[key][:, 1] += (
                upper
                * smooth(height - 3, height - 11, rest_y)
                * (lift - mesh.morph[key][:, 1])
            )
            posed_y = rest_y + mesh.morph[key][:, 1]
            ceiling = line(np.clip(posed_y, tip, line.x[-1]))
            mesh.morph[key][:, 2] += upper * np.minimum(ceiling - z, 0)
    lower_lip = (
        fit_lower_lip(m, loops["mouth"], target, obs["side"], mouth)
        if "lowerProfile" in mouth
        else None
    )
    smiles = seat_smiles(m, loops["mouth"])
    setback = None
    if mouth.get("setbackPx"):
        if not nose or len(mouth.get("lowerProfile", [])) < 6:
            raise ValueError(
                "Mouth setback needs the nose and lower lip through chin profiles"
            )
        setback = set_back_mouth(
            m, loops["mouth"], obs["side"], mouth, line.x[np.argmax(line(line.x))]
        )
    profile["lipOpening"]["deltas"][key][1] *= ratio
    rig["joints"] = [
        (n, h, optics(p[None])[0] if n.startswith("Eye") else p)
        for n, h, p in rig["joints"]
    ]
    model.marks = landmarks(
        skin,
        old,
        skin.p[loops["mouth"][0]],
        m["IrisL"].p[0].copy(),
        m["IrisR"].p[0].copy(),
    )
    profile["marks"] = {n: p.tolist() for n, p in model.marks.items()}
    profile["restLip"] = key
    for key in profile["lipOpening"]["deltas"]:
        profile["lipOpening"]["deltas"][key] = (
            k * np.array(profile["lipOpening"]["deltas"][key])
        ).tolist()
    profile["lipOpening"]["rest"] = (
        k * np.array(profile["lipOpening"]["rest"])
    ).tolist()
    return {
        "contour": contour,
        "nose": nasal,
        "lowerLip": lower_lip,
        "smiles": smiles,
        "mouthSetback": setback,
        "eyeScale": eye_scale,
        "mouthScale": k,
        "center": center,
        "target": target,
        "widths": np.c_[levels, width, gain],
    }


def fit(root, folder, config, book, obs):
    from core.glb import export
    from core.mesh import Model, blend, smooth
    from core.reference import settings, source

    from .first_fit import save

    model = Model(settings(root, "character"), "high")
    rig, loops = read_rig(model)
    shutil.copyfile(BASE, folder / "base.glb")
    report = retarget(model, rig, loops, obs, book["rigFit"], source(root, book))
    m = model.meshes
    cfg = settings(root, "paint")
    for key, tint in [("Lashes", "liner"), ("Kohl", "liner"), ("Brows", "brow")]:
        part = m[key]
        part.rgb = np.clip(
            cfg["eye"][tint] + (part.rgb.mean(1, keepdims=True) - 65) * 0.45, 0, 255
        )
        if tint == "liner":
            # Use bind-space pigment so highlights travel with the blink.
            x, y, _ = part.p.T
            cx, cy, _ = obs["eye"]
            radius = obs["diameters"][0][0] / 2
            u, v = (abs(x) - cx) / radius, (cy - y) / radius
            ends = smooth(0.66, 1.6, abs(u))
            part.rgb = blend(part.rgb, cfg["eye"]["lineEnd"], ends * 0.82)
            gloss = np.exp(-(((u - 0.12) / 0.76) ** 2) - ((v - 1.27) / 0.17) ** 2)
            part.rgb = blend(part.rgb, cfg["eye"]["gloss"], gloss * 0.77)
    for eye in "LR":
        m["Overhang" + eye].rgb[:] = cfg["eye"]["shadow"]
    model.materials["Sclera"]["unlit"] = True
    model.materials["Ears"]["unlit"] = True
    rig["profile"]["inkPalette"] = cfg["skin"]["ink"]
    m["Ears"].rgb = np.clip(
        cfg["skin"]["base"]
        + (m["Ears"].rgb.mean(1, keepdims=True) - 223) * np.array([0.18, 0.52, 0.21]),
        0,
        255,
    )
    for side in "LR":
        iris = m["Iris" + side]
        pivot = next(pt for n, _, pt in rig["joints"] if n == "Eye" + side)
        radius = np.linalg.norm(iris.p[0] - pivot)
        axis = (iris.p[0] - pivot) / radius
        horizontal = np.cross([0, 1, 0], axis)
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(axis, horizontal)
        u, v = (iris.uv * 2 - 1).T
        ru, _, rv = obs["diameters"][0]
        a = u * ru / (np.ptp(u) * radius * horizontal[0]) * 0.96
        b = v * rv / (np.ptp(v) * radius)
        iris.p = pivot + radius * (
            a[:, None] * horizontal
            + b[:, None] * vertical
            + np.sqrt(1 - a * a - b * b)[:, None] * axis
        )
    report["opticalSeat"] = apertures.seat_optics(model, rig)
    if report["opticalSeat"] > np.ptp(m["IrisL"].p[:, 1]):
        raise ValueError(
            "Globe retreat exceeds one iris height. Check the closed lid seam."
        )
    model.images["Iris"] = jewel(book["rigFit"]["iris"], folder)
    for name, color in [
        ("Teeth", [221, 186, 205]),
        ("Contact", [232, 111, 164]),
        ("Tongue", [255, 169, 198]),
        ("Oral", [175, 70, 126]),
    ]:
        part = m[name]
        part.rgb = np.clip(
            color + (part.rgb.mean(1, keepdims=True) - 130) * 0.48, 0, 255
        )
    m["Sclera"].rgb[:] = cfg["eye"]["white"]
    config = {**config, "waterline": {**config["waterline"], "cast": 0.92}}

    report["ink"] = apertures.paint_lids(model, root, loops, obs, config["waterline"])
    if "eyeArt" in book["rigFit"]:
        from .eye_art import fit as fit_eye_art

        liner = json.loads(BASE.with_suffix(".json").read_bytes())["liner"]
        report["eyeArt"] = fit_eye_art(
            m, obs, book["rigFit"]["eyeArt"], liner, rig["profile"]["parents"]
        )
    rig["profile"]["mobileColors"] = {
        **config["pigment"],
        "crease": cfg["eye"]["crease"]["ink"],
    }
    export(folder / "head.glb", model, rig)
    save(
        folder / "construction.json",
        {"controls": config, "derived": report, "loops": loops},
    )
    return loops


def jewel(spec, folder, size=512):
    from core.mesh import blend, smooth
    from PIL import Image

    grid = (np.arange(size) + 0.5) * 2 / size - 1
    x, y = np.meshgrid(grid, grid)
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    stops = np.array([list(bytes.fromhex(v[1:])) for v in spec["color"]])
    h = y - 0.28 * x * x + 0.032 * np.sin(10 * a) * r
    c = np.stack([np.interp(h, [-0.85, -0.18, 0.27, 0.8], row) for row in stops.T], -1)

    def oval(u, v, rx, ry):
        return np.hypot((x - u) / rx, (y - v) / ry)

    c = blend(
        c, [122, 219, 255], 0.68 * smooth(1.1, 0.45, oval(0.06, -0.25, 0.8, 0.23))
    )
    c = blend(
        c,
        [255, 230, 255],
        0.7 * smooth(0.59, 0.64, r) * smooth(0.78, 0.69, r) * smooth(-0.15, 0.46, y),
    )
    c = blend(c, [255, 252, 255], smooth(1.1, 0.95, oval(0, 0.76, 0.43, 0.24)) * 0.8)
    c = blend(c, [94, 49, 164], smooth(0.82, 1.02, r) * smooth(1, -0.88, y))
    c = blend(c, [203, 99, 197], smooth(0.93, 1, r) * smooth(-0.1, 1, y))

    # Export separate pigment planes for the spring shader, plus a
    # stationary composite for other glTF viewers.
    def save_layer(name, pixels):
        Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype("uint8")).save(
            folder / (name + ".png")
        )

    def overlay(name, base, strokes):
        rgba = np.zeros((*r.shape, 4))
        for color, alpha in strokes:
            rgba = blend(rgba, [*color, 255], alpha)
        alpha = rgba[..., 3] / 255
        rgba[..., :3] /= np.maximum(alpha[..., None], 1e-10)
        save_layer(name, rgba)
        return blend(base, rgba[..., :3], alpha)

    save_layer("iris", c)
    pupil = oval(0, 0, *spec["pupil"])
    c = overlay(
        "pupil",
        c,
        [
            ([128, 102, 229], smooth(1.12, 0.94, pupil) * 0.76),
            ([150, 233, 255], smooth(0.99, 0.5, pupil) * 0.9),
            ([255, 230, 254], smooth(0.98, 0.04, oval(0, 0.13, 0.23, 0.21)) * 0.84),
        ],
    )
    lights = []
    for u, v, s in spec["sparkles"]:
        star = abs((x - u) / s) ** 0.55 + abs((y - v) / (1.28 * s)) ** 0.55
        lights.append(([255, 255, 255], smooth(1.25, 0.79, star)))
    for u, v, rx, ry in spec["lights"]:
        d = oval(u, v, rx, ry)
        lights.append(
            ([255, 252, 255], 0.36 * smooth(1.7, 1, d) + 0.64 * smooth(1.06, 0.92, d))
        )
    return overlay("shine", c, lights)
