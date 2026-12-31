"""Compare the actual banks on either side of the ear, including hidden spans.

Run with python -m models.opal.check_hair OLD/model.glb NEW/model.glb.
"""

import argparse
from pathlib import Path

import numpy as np

from character.flow_review import reversal
from core.groom.fibre_contact import Support
from tools.foundation.face_checks import decode


def strip(mesh, row):
    start, size = row["start"], row["size"]
    f = mesh.f
    mask = (f.min(1) >= start) & (f.max(1) < start + size)
    return mesh.p[start : start + size], f[mask] - start


def overlap(near, far, yaw):
    """Ray from the review camera. Keep the outer visible boundary, not the midline."""
    a = np.radians(yaw)
    dx = np.array([np.cos(a), 0, -np.sin(a)])
    normal = np.array([np.sin(a), 0, np.cos(a)])
    # Below the part, above the short tip. Same interval for both versions.
    y, x = np.mgrid[70:301:5, -225:226:0.25]
    p = x.ravel()[:, None] * dx
    p[:, 1] = y.ravel()
    front, back = (
        Support([sheet]).depth(p, normal).reshape(y.shape) for sheet in [near, far]
    )
    shared = np.isfinite(front) & np.isfinite(back)
    visible = np.isfinite(front) & (front >= back)
    if not np.all(visible.any(1)):
        raise ValueError("Lost the ear lock before its fork")
    edge = np.where(visible, x * np.sign(yaw), -np.inf).max(1)
    return (
        int((shared & (back > front)).sum()),
        int(shared.sum()),
        float(reversal(edge)),
    )


def check(path):
    meshes, profile = decode(path)
    roots = profile["roots"]
    for yaw in [-42, 40]:
        index = -1 if yaw < 0 else 0
        side = roots["Sides"][index]
        temple = next(
            q for q in roots["Temple"] if q["index"] == side["index"] - np.sign(yaw)
        )
        bad, total, travel = overlap(
            strip(meshes["Temple"], temple), strip(meshes["Sides"], side), yaw
        )
        print(
            f"{path} {yaw:+}°   Rear lock breaking through {bad}/{total}   Extra edge reversals {travel:.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="+")
    for path in parser.parse_args().model:
        check(path)
