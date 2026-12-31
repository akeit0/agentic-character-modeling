import unittest
from pathlib import Path

import numpy as np

from character.lock_sections import mount_parts
from tools.release.portraits import clip, cushion, topology


class ExportTests(unittest.TestCase):
    def test_all_shipped_surfaces(self):
        from core.asset import Asset
        from core.face.topology import restore, structure
        from core.mesh import Mesh
        from tools.release.portraits import PROFILES

        for key in PROFILES:
            model = Asset(Path("portraits") / key / "portrait.glb")
            for m in model.doc["meshes"]:
                with self.subTest(key=key, mesh=m["name"]):
                    (q,) = m["primitives"]
                    faces = model.array(q["indices"]).reshape(-1, 3)
                    points = model.array(q["attributes"]["POSITION"]) * 1000
                    mesh = Mesh(points, faces, np.zeros_like(points))
                    pairs = m["extras"].get("quadPairs", 0)
                    if pairs:
                        mesh.quads = restore(faces[: 2 * pairs])
                    stats = structure(mesh)
                    for field in (
                        "invalidEdges",
                        "pinches",
                        "unused",
                        "zeroArea",
                        "foldedQuads",
                    ):
                        self.assertEqual(stats[field], 0, field)

    def test_shared_cut(self):
        fields = {"POSITION": np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])}
        faces = clip(fields, np.array([[0, 1, 2], [0, 2, 3]]), 0.4)
        xyz = fields["POSITION"]
        self.assertEqual(len(np.unique(faces)), 5)
        self.assertEqual(topology(xyz, faces)["boundary"], 5)
        self.assertAlmostEqual(xyz[faces][:, :, 1].min(), 0.4)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            topology(xyz, np.vstack([faces, faces[0, ::-1]]))

    def test_pad_is_symmetric_and_does_not_shift_the_centre(self):
        x = np.linspace(-0.15, 0.15, 101)
        attrs = {
            "POSITION": np.c_[x, np.zeros((len(x), 2))],
            "NORMAL": np.tile([1.0, 0, 0], (len(x), 1)),
        }
        cushion(
            attrs,
            {
                "centerYZ": [0, 0],
                "radiusYZ": [0.05, 0.05],
                "insideX": 0.08,
                "compression": 0.8,
            },
        )
        result = attrs["POSITION"][:, 0]
        np.testing.assert_allclose(result, -result[::-1], atol=1e-9)
        self.assertTrue(np.all(np.diff(result) > 0))
        self.assertLess(result.max(), 0.10)

    def test_restore_pins_separately(self):
        first = {"id": "Fitting", "geometry": [{"on": [["A", "B"], [0, 0, 1]]}, {}]}
        mounted = {
            "Fitting": {
                "Band": {"pieces": [1]},
                "Pins": {"pieces": [0], "surface": "Hair"},
            }
        }
        out = mount_parts([first], ["Fitting"], mounted)
        self.assertEqual(out[1]["geometry"][0]["on"][0], "Hair")
        self.assertEqual(first["geometry"][0]["on"][0], ["A", "B"])
        mounted["Fitting"]["Pins"]["pieces"] = [1]
        with self.assertRaises(ValueError):
            mount_parts([first], ["Fitting"], mounted)
