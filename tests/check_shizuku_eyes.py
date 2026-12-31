"""Check the finished high/head.glb against the drawing and all keyed lid poses."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.foundation.face_checks import decode

from core.face.contact import crossings
from core.face.corners import cosine
from core.face.ocular import displaced
from core.face.readout import attachments
from core.face.shapes import labels
from core.face.topology import corner_indices


def check(folder):
    parts, profile = decode(folder / "head.glb")
    review = json.loads((ROOT / "models/shizuku/front-review.json").read_bytes())
    camera = review["camera"]
    observations = {mark["feature"]: mark["points"] for mark in review["observations"]}
    liner, lashes = parts["Kohl"], parts["Lashes"]
    groups = labels(lashes)
    # The tapered mesh ends at the single shared vertex of its final ring.
    tips = [np.flatnonzero(groups == group)[-1] for group in np.unique(groups)]
    parents = profile["parents"]

    def project(p):
        return p[..., :2] * camera["scale"] + camera["origin"]

    brow = project(parts["Brows"].p)
    brow_marks = observations["淡い眉と二重"][:6]
    errors = np.linalg.norm(brow[:, None] - brow_marks, axis=2).min(0)
    report = {"browMaxPx": float(errors.max()), "eyes": []}
    for sign, side, name in [(1, "L", "右"), (-1, "R", "左")]:
        marks = observations[name + "の上まつ毛の跳ねと払い"]
        wing = project(liner.p[(sign * liner.p[:, 0]).argmax()])
        same_side = [i for i in tips if sign * lashes.p[i, 0] > 0]
        actual = project(lashes.p[same_side])
        distance = np.linalg.norm(actual[:, None] - marks[:-1], axis=2)
        inner = min(same_side, key=lambda i: abs(lashes.p[i, 0]))
        closed = displaced(lashes, {"Blink" + side: 1})[0]
        report["eyes"].append(
            {
                "side": name,
                "wing": wing.round(2).tolist(),
                "wingErrorPx": float(np.linalg.norm(wing - marks[-1])),
                "sweepMaxPx": float(distance.min(0).max()),
                "innerClosedY": float(project(closed[inner])[1]),
            }
        )
    report["lashes"] = attachments(parts, parents, supports=["Kohl"])
    report["skinCrossings"] = {}
    for key in ["", "WideL", "WideR", "LookUpL", "LookUpR"]:
        pose = {key: 1}
        hits = crossings(*displaced(lashes, pose), *displaced(parts["Skin"], pose))
        report["skinCrossings"][key or "rest"] = sum(len(edges) for edges, _ in hits)
    q = corner_indices(liner.quads)
    folds = {}
    for key in ["", *liner.morph]:
        p = displaced(liner, {key: 1, **parents.get(key, {})})[0]
        folds[key or "rest"] = int(np.count_nonzero((cosine(p[q]) <= 0).any(1)))
    report["folds"] = folds
    print(json.dumps(report, ensure_ascii=False))
    assert report["browMaxPx"] < 3
    for eye in report["eyes"]:
        assert eye["wingErrorPx"] < 1 and eye["sweepMaxPx"] < 1
        # A free, rotating inner tip used to poke down across the closed line.
        assert 257 < eye["innerClosedY"] < 265
    assert not any(folds.values()) and not report["lashes"]["detached"]
    assert not any(report["skinCrossings"].values())
    (folder / "eye-checks.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
