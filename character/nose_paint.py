"""Register the nose pigment in the drawing, independently of the skin apex."""

import json

import numpy as np
from PIL import Image

from core.face.silhouette import Surface
from core.mesh import Mesh, smooth


def register(recipe, book):
    spec = recipe["face"].get("nosePaint")
    if spec is None:
        return
    if not recipe.get("eyes") or "jaw" not in recipe.get("silhouettes", {}):
        raise ValueError("Nose paint needs measured eyes and a registered frontal jaw")
    if (
        not np.isfinite([spec["tolerancePx"], book["scale"]]).all()
        or min(spec["tolerancePx"], book["scale"]) <= 0
    ):
        raise ValueError("Use a positive scale and paint tolerance")
    spec.update(origin=book["origin"], scale=book["scale"])
    for key in ("shade", "light"):
        mark = spec[key]
        xy, radii, rgb = parameters(spec, mark)
        if not (
            xy.shape == radii.shape == (2,)
            and rgb.shape == (3,)
            and np.isfinite([*xy, *radii, *rgb]).all()
            and abs(xy[0]) + radii[0] < 11
            and 291 < xy[1] - radii[1] < xy[1] + radii[1] < recipe["face"]["mouthY"] - 9
            and np.all(radii > 0.2)
            and np.all((rgb >= 0) & (rgb <= 255))
        ):
            raise ValueError(
                "Check the nose paint against the registered front drawing"
            )


def parameters(spec, mark):
    return (
        (np.asarray(mark["center"]) - spec["origin"]) / spec["scale"],
        np.asarray(mark["radius"]) / spec["scale"],
        np.asarray(mark["rgb"]),
    )


def paint(model, spec, mouth):
    """Bake the registered pigment onto the neutral UV chart after the solve.

    Work in projected surface coordinates. Neither UVs nor vertices move.
    The surrounding skin supplies the local unmarked base colour.
    """
    skin = model.meshes["Skin"]
    atlas = model.images["Paint"]
    uv = skin.uv * np.array(atlas.shape[:2][::-1])
    x, y, z = skin.p.T
    zone = (abs(x) < 24) & (y > 276) & (y < mouth + 2) & (z > 76)
    lo, hi = np.floor(uv[zone].min(0)).astype(int), np.ceil(uv[zone].max(0)).astype(int)
    u, v = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
    chart = Surface([Mesh(np.c_[uv, np.zeros(len(uv))], skin.f, None)])
    hits = chart.scene.run(*chart.rays(u + 0.5, v + 0.5), output=1)
    ok = hits["geomID"] == 0
    i, j = v.ravel()[ok], u.ravel()[ok]
    tri = skin.f[hits["primID"][ok]]
    a, b = hits["u"][ok], hits["v"][ok]
    x, y, z = np.einsum("ij,ijk->ik", np.c_[1 - a - b, a, b], skin.p[tri]).T
    visible = (z > 76) & (y > 286) & (y < mouth - 6)
    rows = visible & (abs(x) < 12)
    tone = atlas[i, j, :3].astype(float)
    flank = visible & (abs(x) > 12) & (abs(x) < 16)
    h = np.unique(i[flank])
    if len(h) < 5:
        raise ValueError("Insufficient unpainted skin alongside the nose")
    mid = np.array([np.median(tone[flank & (i == k)], axis=0) for k in h])
    base = np.column_stack([np.interp(i, h, c) for c in mid.T])
    mix = smooth(12, 8, abs(x)) * smooth(286, 291, y) * smooth(mouth - 6, mouth - 9, y)
    tone += (base - tone) * mix[:, None]
    for key in ("light", "shade"):
        center, radii, rgb = parameters(spec, spec[key])
        r = np.hypot((x - center[0]) / radii[0], (y - center[1]) / radii[1])
        strength = smooth(1.5, 0.18, r)
        if strength[rows].max() < 0.45:
            raise ValueError("Nose pigment is smaller than the UV sampling resolution")
        tone += (rgb - tone) * strength[:, None]
    atlas[i[rows], j[rows], :3] = np.rint(tone[rows]).clip(0, 255).astype("B")


def locate(image, view, spec):
    """Read the two marks back from a hair-free, orthographic front render."""
    if view["yaw"] or view["pitch"] or image.shape[0] != image.shape[1]:
        raise ValueError("Nose paint requires a square frontal view")
    step = view["frame"] / image.shape[0]
    x, y = np.meshgrid(
        *[
            (np.arange(image.shape[0]) + 0.5 - image.shape[0] / 2) * step + c
            for c in view["at"][:2]
        ]
    )
    luma = image[:, :, :3] @ [0.22, 0.71, 0.07]
    surrounding = np.median(luma[:, (abs(x[0]) > 12) & (abs(x[0]) < 16)], axis=1)
    response = luma - surrounding[:, None]
    report = {}
    for key, sign in [("shade", -1), ("light", 1)]:
        mark = spec[key]
        c = (np.asarray(mark["center"]) - spec["origin"]) / spec["scale"]
        signal = np.maximum(sign * response - 3, 0)
        region = (abs(x) < 11) & (y > 292) & (y < min(351, c[1] + 20))
        w = np.where(region, signal, 0)
        if w.max() < 5:
            report[key] = {"missing": True}
            continue
        center = (
            np.array([np.average(q, weights=w) for q in (x, y)]) * spec["scale"]
            + spec["origin"]
        )
        error = center - mark["center"]
        report[key] = {
            "target": mark["center"],
            "center": center.round(3).tolist(),
            "errorPx": error.round(3).tolist(),
            "distancePx": round(float(np.linalg.norm(error)), 3),
        }
    return report


def verify(folder, spec):
    view = json.loads((folder / "views.json").read_bytes())["jaw0"]["view"]
    with Image.open(folder / "model-jaw0.png") as im:
        result = locate(np.asarray(im), view, spec)
    flags = [
        "nosePaint." + key
        for key, v in result.items()
        if v.get("missing") or v["distancePx"] > spec["tolerancePx"]
    ]
    (folder / "nose-paint.json").write_text(
        json.dumps({"observed": result, "review": flags}, indent=2), encoding="utf8"
    )
