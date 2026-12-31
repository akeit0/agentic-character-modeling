"""Edit embedded GLB and VRM buffers while retaining the source data model.

The built-in sources use one BIN chunk. Source indices, skin weights, UV
seams, animation data and extension payloads remain in their original slots.
"""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from .glb import extend, write

DTYPES = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5122: "<i2", 5121: "u1", 5120: "i1"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Asset:
    def __init__(self, path):
        path = Path(path)
        self.source = path.resolve()
        data = path.read_bytes()
        if len(data) < 28:
            raise ValueError("Truncated GLB")
        kind, version, size, n, tag = struct.unpack_from("<4sIII4s", data)
        if (kind, version, size, tag) != (b"glTF", 2, len(data), b"JSON") or n > size - 28:
            raise ValueError("Expected a GLB 2 file with embedded geometry")
        self.doc = json.loads(data[20 : 20 + n])
        if struct.unpack_from("<I4s", data, 20 + n) != (size - 28 - n, b"BIN\0"):
            raise ValueError("Expected a single binary chunk")
        if len(self.doc["buffers"]) != 1 or any(
            "uri" in e for key in ("buffers", "images") for e in self.doc.get(key, ())
        ):
            raise ValueError("Embed buffers and images before import")
        length = self.doc["buffers"][0]["byteLength"]
        if not 0 <= size - 28 - n - length < 4:
            raise ValueError("Inconsistent binary buffer length")
        self.sha = hashlib.sha256(data).hexdigest()
        self.bin = bytearray(data[28 + n :])
        self.put, self.view, self.accessor = extend(self.doc, self.bin)

    def save(self, path):
        path = Path(path)
        if path.resolve() == self.source or (path.exists() and self.source.samefile(path)):
            raise ValueError("The input must stay intact. Choose a different output")
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, self.doc, self.bin)

    def block(self, index):
        view = self.doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        if start < 0 or view["buffer"] != 0 or end > len(self.bin):
            raise ValueError(f"Buffer view {index} out of range")
        return bytes(self.bin[start:end])

    def _rows(self, entry, code, n, width):
        dtype = np.dtype(DTYPES[code])
        view = self.doc["bufferViews"][entry["bufferView"]]
        size = dtype.itemsize * width
        stride = view.get("byteStride", size)
        offset = entry.get("byteOffset", 0)
        start = view.get("byteOffset", 0)
        end = offset + (n - 1) * stride + size
        if (
            view["buffer"] != 0
            or stride < size
            or n < 1
            or min(offset, start) < 0
            or end > view["byteLength"]
            or start + end > len(self.bin)
        ):
            raise ValueError("Accessor exceeds its view")
        return np.ndarray((n, width), dtype, self.bin, start + offset, (stride, dtype.itemsize))

    def array(self, index):
        """Return a copy. Integer attributes retain their stored units."""
        a = self.doc["accessors"][index]
        n, code, width = a["count"], a["componentType"], WIDTH[a["type"]]
        if "bufferView" in a:
            values = self._rows(a, code, n, width).astype(float if code == 5126 else int)
        else:
            values = np.zeros((n, width), float if code == 5126 else int)
        if "sparse" in a:
            s = a["sparse"]
            ii = s["indices"]
            ix = self._rows(ii, ii["componentType"], s["count"], 1).ravel().astype(int)
            if ix[0] < 0 or ix[-1] >= n or (np.diff(ix) <= 0).any():
                raise ValueError("Sparse target indices out of order")
            values[ix] = self._rows(s["values"], code, s["count"], width)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite GLB sample")
        return values

    def attribute(self, index):
        """Float view of stored vertex weights or colours."""
        a = self.doc["accessors"][index]
        x = self.array(index)
        if a.get("normalized"):
            top = np.iinfo(DTYPES[a["componentType"]]).max
            return np.maximum(-1, x / top)
        return x

    def color(self, index, values):
        a = self.doc["accessors"][index]
        if a["componentType"] == 5126:
            self.replace(index, values)
            return
        if not a.get("normalized") or "sparse" in a or a["componentType"] not in (5121, 5123):
            raise ValueError("Unsupported colour stream")
        w = WIDTH[a["type"]]
        code = a["componentType"]
        if not np.isfinite(values).all() or values.shape != (a["count"], w):
            raise ValueError("Invalid colour stream")
        self._rows(a, code, a["count"], w)[:] = np.rint(
            np.clip(values, 0, 1) * np.iinfo(DTYPES[code]).max
        )

    def replace(self, index, values):
        """Update a float field without moving or renumbering any other data."""
        a = self.doc["accessors"][index]
        width = WIDTH[a["type"]]
        v = np.asarray(values, dtype="<f4")
        if a["componentType"] != 5126 or v.shape != (a["count"], width) or not np.isfinite(v).all():
            raise ValueError(f"Invalid replacement for accessor {index}")
        if "sparse" in a or "bufferView" not in a:
            # Vector transport can change the sparsity of a corrective.
            # Reuse a sparse view when the active set is unchanged.
            s = a.get("sparse")
            ix = np.flatnonzero(v.any(1))
            if s and "bufferView" not in a:
                ii = s["indices"]
                old = self._rows(ii, ii["componentType"], s["count"], 1).ravel()
                if np.array_equal(old, ix):
                    self._rows(s["values"], 5126, len(ix), width)[:] = v[ix]
                else:
                    self._new_values(a, v)
            elif len(ix) or s:
                self._new_values(a, v)
        else:
            self._rows(a, 5126, len(v), width)[:] = v
        if "min" in a or "max" in a:
            a.update(min=v.min(0).tolist(), max=v.max(0).tolist())

    def _new_values(self, a, v):
        fresh = self.accessor(v, sparse=True)
        new = self.doc["accessors"].pop(fresh)
        for key in ("bufferView", "byteOffset", "sparse"):
            a.pop(key, None)
        a.update(new)

    def primitives(self):
        for i, m in enumerate(self.doc["meshes"]):
            for k, p in enumerate(m["primitives"]):
                if p.get("mode", 4) != 4 or "indices" not in p:
                    raise ValueError("Expected indexed triangle primitives")
                yield i, k, p

    def names(self, i):
        mesh = self.doc["meshes"][i]
        return (
            mesh.get("extras", {}).get("targetNames")
            or mesh["primitives"][0].get("extras", {}).get("targetNames")
            or []
        )

    def inventory(self):
        total = sum(
            self.doc["accessors"][p["indices"]]["count"] // 3 for _, _, p in self.primitives()
        )
        sets = {p["attributes"]["POSITION"] for _, _, p in self.primitives()}
        d = self.doc
        return {
            "source": self.sha,
            "triangles": total,
            "vertices": sum(d["accessors"][i]["count"] for i in sets),
            "meshes": len(d["meshes"]),
            "joints": len({k for s in d.get("skins", []) for k in s["joints"]}),
            "keys": sorted({name for i in range(len(d["meshes"])) for name in self.names(i)}),
            "clips": [a.get("name", "") for a in d.get("animations", [])],
        }
