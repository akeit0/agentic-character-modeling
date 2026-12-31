"""Bind projected marks to the posed surface, including corrective poses."""

import numpy as np

from core.face.ocular import displaced
from core.groom.fibre_contact import Support

from .lash import solid


def seat(mark, skin, parents):
    """Keep the mark's cross-section while sliding on the *new* forehead."""
    axis = np.array([0.0, 0.0, 1.0])

    def height(p, weights):
        z = Support([displaced(skin, weights)]).depth(p, axis)
        if not np.isfinite(z).all():
            raise ValueError("Ink moved off the upper lid or forehead")
        return z

    relief = mark.p[:, 2] - height(mark.p, {})
    deltas = {}

    def solve(key):
        if key not in deltas:
            pose = {**parents.get(key, {}), key: 1}
            p = displaced(mark, pose)[0]
            dz = height(p, pose) + relief - mark.p[:, 2]
            for parent, w in parents.get(key, {}).items():
                dz -= w * solve(parent)
            deltas[key] = dz
        return deltas[key]

    for key in dict.fromkeys([*mark.morph, *skin.morph]):
        solve(key)
    for key, dz in deltas.items():
        if key in mark.morph or np.max(abs(dz)) > 1e-4:
            mark.morph.setdefault(key, np.zeros_like(mark.p))[:, 2] = dz
    mark.n = None


def fold(skin, lashes, edge, eyes, side, sign, parents):
    """Track the upper edge of the brush, separately from its root and flicks."""
    a, b = np.asarray(eyes[side]["crease"]).T
    x = np.linspace(a[0], a[-1], 65)
    y = np.polynomial.Polynomial.fit(a, b, 3)(x)
    t = (x - x[0]) / np.ptp(x)
    width = eyes["creaseWidth"] * 0.5 * np.sin(np.pi * t) ** 0.6
    angle = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    band = np.stack(
        np.broadcast_arrays(
            sign * x[:, None],
            y[:, None] + width[:, None] * np.cos(angle),
            0.19 * width[:, None] * np.sin(angle),
        ),
        axis=-1,
    )
    p = np.vstack([band[0, 0], band[1:-1].reshape(-1, 3), band[-1, 0]])
    sup = Support([(skin.p, skin.f)])
    p[:, 2] += sup.depth(p, np.array([0.0, 0.0, 1.0])) + 0.94
    if not np.isfinite(p).all():
        raise ValueError("Crease must sit above the aperture")
    root = np.asarray(edge)[:, 0]
    station = sign * lashes.p[root, 0]
    if x.min() < station.min() or x.max() > station.max():
        raise ValueError("Crease extends beyond the upper stroke")
    morph = {}
    blink = "BlinkR" if sign < 0 else "BlinkL"
    gap = np.interp(x, station, lashes.p[root, 1]) - y
    for k, delta in lashes.morph.items():
        move = np.zeros_like(p)
        for i in (0, 1):
            move[:, i] = np.interp(sign * p[:, 0], station, delta[root, i])
        if eyes.get("closure"):
            # The open gap includes the canthus fork. At closure use
            # the spacing at the main arch. Blink is already a parent
            # of the half and laugh poses: include this change just once.
            travel = np.interp(x, station, delta[root, 1])
            if k == blink:
                travel += gap - np.median(gap)
            # A linear projection on the same material stations commutes
            # with all combinations of the parent's corrective keys.
            move[:, 1] = np.polynomial.Polynomial.fit(x, travel, 3)(sign * p[:, 0])
            morph[k] = move
            continue
        # The drawn fold spans the lid. Preserve its arch during smiling
        # while allowing blink to roll the arch with the closing stroke.
        if k in eyes.get("creaseArch", {}):
            aperture = move[:, 1].copy()
            for parent, weight in parents.get(k, {}).items():
                if parent not in lashes.morph:
                    continue
                aperture += weight * np.interp(
                    sign * p[:, 0], station, lashes.morph[parent][root, 1]
                )
            move[:, 1] += eyes["creaseArch"][k] * (aperture.mean() - aperture)
        morph[k] = move * eyes.get("creaseFollow", 1)
    rgb = np.broadcast_to(eyes["creaseColor"], p.shape).copy()
    return solid(p, [0] + [len(angle)] * (len(x) - 2) + [0], rgb, morph)


def bind_marks(model, profile, eyes):
    m = model.meshes
    skin = m["Skin"]
    seat(m["Brows"], skin, profile["parents"])
    pieces = []
    for i, (side, sign) in enumerate([("left", -1), ("right", 1)]):
        if "crease" in eyes[side]:
            pieces.append(
                fold(
                    skin,
                    m["Lashes"],
                    profile["lashCurves"][i],
                    eyes,
                    side,
                    sign,
                    profile["parents"],
                )
            )
    if pieces:
        marks = model.add("Fold", pieces, material="Brows")
        seat(marks, skin, profile["parents"])
        # Replace only the inherited fold. Green carries lash shadow, blue lip ink.
        mask = model.images["MobilePigment"].copy()
        mask[..., 0] = 0
        model.images["MobilePigment"] = mask
