"""Inspect exported geometry. Run with python -m models.opal.check_lids PATH."""

import argparse
from pathlib import Path

import numpy as np

from core.expressions import mix
from core.face.corners import cosine
from core.face.ocular import displaced
from core.face.topology import corner_indices
from core.groom.fibre_contact import Support
from tools.foundation.face_checks import decode


def weights(profile, t):
    for name in ("blink", "laugh", "happy", "sad", "surprised", "blend", "wink"):
        mood = (
            {"laugh": t}
            if name == "laugh"
            else {"laugh": 0.5}
            if name == "blend"
            else {name: 1}
            if name in profile["expressions"]
            else {}
        )
        shut = [0, 0] if name == "laugh" else [t, 0] if name == "wink" else [t, t]
        yield name, mix(profile, mood, {}, shut, 0)


def check(path):
    parts, profile = decode(path)
    surfaces = ("Lashes", "Fold", "Kohl", "OverhangR", "OverhangL")
    panels = {name: corner_indices(parts[name].quads) for name in surfaces}
    for t in np.linspace(0, 1, 41):
        for state, w in weights(profile, t):
            for name, idx in panels.items():
                shape = displaced(parts[name], w)[0]
                if (cosine(shape[idx]) <= 0).any():
                    raise ValueError(f"Folded panel in {name} at {state} {t}")
    scale = profile["eyeContours"]["scale"]
    for state, w in weights(profile, 1):
        if state not in ("blink", "laugh"):
            continue
        surface = Support([displaced(parts["Skin"], w)])
        for i, (side, sign) in enumerate([("R", -1), ("L", 1)]):
            shadow = displaced(parts["Overhang" + side], w)[0]
            if (shadow[:, 2] > surface.depth(shadow, np.array([0.0, 0.0, 1.0]))).any():
                raise ValueError(f"Iris shadow on skin at {state} {side}")
            f = displaced(parts["Fold"], w)[0]
            f = f[f[:, 0] * sign > 0]
            # Opposite samples on a ring have the same horizontal coordinate.
            x, groups = np.unique(f[:, 0] * sign, return_inverse=True)
            mid = np.bincount(groups.ravel(), weights=f[:, 1]) / np.bincount(
                groups.ravel()
            )
            edge = np.array(profile["lashCurves"][i])[:, 0]
            upper = displaced(parts["Lashes"], w)[0][edge]
            gap = scale * (np.interp(x, sign * upper[:, 0], upper[:, 1]) - mid)
            if gap.min() <= 0:
                raise ValueError(f"Crease touches the lash at {state} {side}")
            print(
                f"{state} {side}  crease gap in source pixels  {gap.min():.2f} .. {gap.max():.2f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
