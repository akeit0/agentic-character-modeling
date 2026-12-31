"""Register actual rest surfaces. No vertices are born during registration."""

from dataclasses import dataclass

import numpy as np

from .face.stitches import boundaries
from .mesh import Mesh


@dataclass
class Frame:
    """Screen convention, positive X toward the actor's left and Z forward."""

    scale: float
    origin: np.ndarray
    basis: np.ndarray

    def local(self, xyz):
        return self.origin + (np.asarray(xyz) * self.basis) / self.scale

    def world(self, p):
        return (np.asarray(p) - self.origin) * self.basis * self.scale

    def attributes(self):
        return {"scale": self.scale, "origin": self.origin.tolist()}


def primitive(asset, pair):
    i, j = pair
    part = asset.doc["meshes"][i]["primitives"][j]
    idx = part["attributes"]["POSITION"]
    return idx, asset.array(part["indices"]).reshape(-1, 3)


def identify(asset):
    # Registered named GLB subjects have one surface per node. The beta
    # VRM shares all face positions among ten indexed primitives.
    if "VRM" in asset.doc.get("extensions", {}):
        mats = asset.doc["materials"]

        def slot(name):
            for i, j, p in asset.primitives():
                if name in mats[p["material"]]["name"]:
                    return [i, j]
            raise ValueError(f"No material containing {name}. Supply a binding.")

        return {"skin": slot("_Face_00_SKIN"), "iris": [slot("_EyeIris_")], "forward": -1}
    index = {item.get("name"): i for i, item in enumerate(asset.doc["meshes"])}
    if {"IrisL", "IrisR"} <= index.keys():
        for key in ("Skin", "Face"):
            if key in index:
                return {
                    "skin": [index[key], 0],
                    "iris": [[index["Iris" + s], 0] for s in "LR"],
                    "forward": 1,
                    "hub": 0,
                }
    raise ValueError("Unknown layout. Supply the face and iris primitive numbers and facing sign.")


def openings(xyz, tri):
    """Find two opposed orbital rims and the frontal mouth in the original index order."""
    rings = boundaries(tri)
    mid = np.array([xyz[ii].mean(0) for ii in rings])
    if len(rings) < 3:
        raise ValueError("The face binding needs a pair of open eye rims and a lip boundary")
    left = int(np.argmax(mid[:, 0]))
    right = int(np.argmin(mid[:, 0]))
    l, r = mid[[left, right]]
    if not l[0] > 0 > r[0] or abs(l[1] - r[1]) > 0.25 * (l[0] - r[0]):
        raise ValueError("Check the orientation and left/right opening pair")
    keep = np.flatnonzero((mid[:, 1] > max(l[1], r[1])) & (abs(mid[:, 0]) < 0.33 * (l[0] - r[0])))
    if not len(keep):
        raise ValueError("No mouth below the eyes")
    mouth = int(keep[mid[keep, 2].argmax()])
    return {
        name: rings[i] for name, i in zip(("L", "R", "mouth"), (left, right, mouth), strict=True)
    }


def landmarks(skin, rims, eyes):
    """Choose the anterior midline around the eye and mouth levels.

    Do not pick the deepest point of a whole body, tie, breast or throat.
    """
    left, right = np.asarray(eyes)
    mouth = skin.p[rims["mouth"]]
    corners = mouth[[mouth[:, 0].argmin(), mouth[:, 0].argmax()]]
    center = mouth[abs(mouth[:, 0]) < 0.1 * np.ptp(corners[:, 0])].mean(0)
    eye = (left + right) * 0.5
    gap = center[1] - eye[1]
    if not gap > 0 or not np.isfinite(center).all():
        raise ValueError("Unexpected order of the eyes and lip seam")
    p = skin.p[np.unique(skin.f)]
    x, y, z = p.T
    mid = abs(x - eye[0]) < 0.15 * gap
    nose = p[mid & (y > eye[1]) & (y < center[1])]
    chin = p[mid & (y > center[1]) & (y < center[1] + gap) & (z > center[2] - 0.5 * gap)]
    if not len(nose) or not len(chin):
        raise ValueError("Expose the nose and chin on the face primitive")
    return {
        "pupilL": left,
        "pupilR": right,
        "mouth": center,
        "nose": nose[nose[:, 2].argmax()],
        "chin": chin[chin[:, 1].argmax()],
    }


@dataclass
class Source:
    asset: object
    frame: Frame
    skin: Mesh
    marks: dict
    rims: dict
    index: int
    binding: dict

    def traits(self):
        q = self.skin.p
        a = q[self.rims["L"]]
        b = q[self.rims["mouth"]]
        r = np.array(
            [
                np.ptp(a[:, 0]),
                np.ptp(a[:, 1]),
                np.ptp(b[:, 0]),
                self.marks["pupilL"][0] - self.marks["pupilR"][0],
                self.marks["nose"][2] - self.marks["pupilL"][2],
            ]
        )
        return dict(
            zip(
                ("eyeWidth", "eyeHeight", "mouthWidth", "eyeSpacing", "setback"),
                r.round(3).tolist(),
                strict=True,
            )
        )

    def profile(self):
        src = self.asset.doc.get("extras", {}).get("portrait", {})
        keep = {k: src[k] for k in ("parents", "jaw", "gaze", "expressions", "speech") if k in src}
        return {
            **self.frame.attributes(),
            **keep,
            "neckFraction": src.get("neckFraction", src.get("limits", {}).get("neck", 0.4)),
            "marks": {k: v.tolist() for k, v in self.marks.items()},
        }


def registered(asset, binding=None):
    spec = binding or identify(asset)
    sign = spec["forward"]
    if sign not in (-1, 1):
        raise ValueError("Use an upright rest pose facing +Z or -Z")
    basis = np.array([sign, -1.0, sign])
    i, tri = primitive(asset, spec["skin"])
    raw = asset.array(i)
    skin = Mesh(raw * basis, tri, None)
    rims = (
        {k: np.asarray(v, int) for k, v in spec["loops"].items()}
        if "loops" in spec
        else openings(skin.p, tri)
    )
    iris = []
    for pair in spec["iris"]:
        idx, polys = primitive(asset, pair)
        uv = asset.array(idx) * basis
        ii = np.unique(polys)
        if "hub" in spec:
            iris.append(uv[ii[spec["hub"]]])
        else:
            for side in (1, -1):
                cloud = uv[ii][uv[ii, 0] * side > 0]
                if len(cloud):
                    iris.append(cloud.mean(0))
    if len(iris) != 2:
        raise ValueError("Bind one iris for each side")
    eyes = sorted(iris, key=lambda p: -p[0])
    marks = landmarks(skin, rims, eyes)
    center = np.mean(eyes, axis=0)
    scale = (marks["chin"][1] - center[1]) / 138
    origin = np.array([0, 280, 187]) - np.r_[center[:2], marks["nose"][2]] / scale
    frame = Frame(float(scale), origin, basis)
    skin.p = frame.local(raw)
    normalized = {k: frame.local(p * basis) for k, p in marks.items()}
    return Source(asset, frame, skin, normalized, rims, i, spec)
