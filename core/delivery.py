"""Read back this project's single-buffer GLB layout for independent checks.

The inspector expects a freshly exported local file. It is not a general
glTF importer. Each mesh here has one non-interleaved indexed primitive.
"""

import numpy as np

from .asset import Asset
from .mesh import BASIS, Mesh


class Packet(Asset):
    def __init__(self, path):
        super().__init__(path)
        self.profile = self.doc["extras"]["portrait"]

    def meshes(self):
        scale = self.profile["scale"]
        result = {}
        for m in self.doc["meshes"]:
            name = m["name"]
            (primitive,) = m["primitives"]
            attr = primitive["attributes"]
            xyz = self.array(attr["POSITION"]) * BASIS / scale + self.profile["origin"]
            faces = self.array(primitive["indices"]).reshape(-1, 3)
            info = m.get("extras", {})
            if faces.min() < 0 or faces.max() >= len(xyz):
                raise ValueError(name + " indices")
            dp = {
                k: self.array(t["POSITION"]) * BASIS / scale
                for k, t in zip(
                    info.get("targetNames", []), primitive.get("targets", []), strict=True
                )
            }
            uv = self.array(attr["TEXCOORD_0"]) if "TEXCOORD_0" in attr else None
            normals = self.array(attr["NORMAL"]) * BASIS
            if np.max(abs(np.linalg.norm(normals, axis=1) - 1)) > 1.0e-5:
                raise ValueError(name + " normals")
            result[name] = Mesh(
                xyz,
                faces,
                None,
                morph=dp,
                uv=uv,
                n=normals,
                pairs=info.get("quadPairs", 0),
                material=self.doc["materials"][primitive["material"]]["name"],
                attrs={
                    "joints": self.array(attr["JOINTS_0"]),
                    "weights": self.attribute(attr["WEIGHTS_0"]),
                },
            )
        return result

    def verify(self, meshes, source):
        rest = target = 0.0
        if set(meshes) != set(source):
            raise ValueError("Exported part names differ")
        for name, m in meshes.items():
            initial = source[name]
            if not np.array_equal(m.f, initial.f):
                raise ValueError(name + " triangle order changed")
            if m.pairs != (initial.pairs if initial.quads is None else len(initial.quads)):
                raise ValueError(name + " quad count")
            rest = max(rest, float(np.max(abs(m.p - initial.p))))
            for key in set(initial.morph) | set(m.morph):
                target = max(
                    target, float(np.max(abs(m.morph.get(key, 0) - initial.morph.get(key, 0))))
                )
            w = m.attrs["weights"]
            if not np.allclose(w.sum(axis=1), 1) or not np.allclose(w, initial.attrs["weights"]):
                raise ValueError(name + " skin weights")
            if not np.array_equal(m.attrs["joints"], np.where(w > 0, initial.attrs["joints"], 0)):
                raise ValueError(name + " joint order")
        if max(rest, target) * self.profile["scale"] > 2.1e-7:
            raise ValueError("GLB is outside its position quantization tolerance")
        return {"position": rest, "morph": target, "units": "drawing"}
