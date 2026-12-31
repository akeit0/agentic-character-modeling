"""Import the default BodyRig/1 geometry without executing HTML or Blender scripts."""

import argparse
import base64
import gzip
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def import_body(path):
    with ZipFile(path) as z:
        html = z.read("editor.html")
    match = re.search(rb'<script id="packed"[^>]*>([^<]+)', html)
    if not match:
        raise ValueError("Missing BodyRig data")
    data = json.loads(gzip.decompress(base64.b64decode(match[1])))
    if data["format"] != "BodyRig/1":
        raise ValueError("Unknown body format")
    v = np.array(data["verts"], float)
    f = np.array(
        [[q[0], q[k], q[k + 1]] for q in data["faces"] for k in range(1, len(q) - 1)],
        np.int32,
    )
    bones = data["bones"]
    # Register the T pose to the A pose expected by the common shoulder fit.
    # Rotate clavicle and humerus in a 1:4 ratio, including half-angle helpers.
    transforms = []
    for b in bones:
        name = b["name"]
        angle = 0
        if name.startswith("clavicle_"):
            angle = 0.2
        if name.startswith("upperarm_"):
            angle = 0.8
        if name.startswith("half_upperarm_"):
            angle = 0.4
        a = np.deg2rad(40 * angle * (1 if name.endswith("_l") else -1))
        c, s = np.cos(a), np.sin(a)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        local = np.eye(4)
        local[:3, :3] = rot
        local[:3, 3] = b["head"] - rot @ b["head"]
        parent = b["parent"]
        transforms.append(
            transforms[parent] @ local if parent is not None and parent >= 0 else local
        )
    p = []
    for xyz, weights in zip(v, data["weights"], strict=True):
        matrix = sum(w * transforms[i] for i, w in weights) / sum(w for i, w in weights)
        p.append(matrix[:3, :3] @ xyz + matrix[:3, 3])
    # This model stops at the neck. The virtual eye level selects the top ring.
    return {
        "p": np.array(p)[:, [0, 2, 1]] * [1000, 1000, -1000],
        "f": f,
        "center": np.array([[0.0, 1395.0, 0.0]]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    obj = import_body(args.zip)
    with args.out.open("xb") as file:
        np.savez_compressed(file, **obj)
    print(len(obj["p"]), len(obj["f"]))
