"""Inspect the actual reusable geometry, including animation between keys."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.asset import Asset
from core.delivery import Packet
from core.expressions import mix
from core.integrity import inspect
from core.parts import remove_rear_print, separate
from core.source import registered

ROOT = Path(__file__).resolve().parents[1] / "assets"


class Bases(unittest.TestCase):
    def test_motion_and_assembly(self):
        for name, rows in [
            ("fujisuzu", [(3676, 1610), (6198, 2880)]),
            ("botan", [(4198, 1782), (6674, 2698)]),
        ]:
            for quality, (triangles, quads) in zip(("compact", "high"), rows, strict=True):
                with self.subTest(name=name, quality=quality):
                    packet = Packet(ROOT / name / (quality + ".glb"))
                    r = inspect(packet)
                    topo = r["topology"]
                    self.assertEqual((topo["triangles"], topo["quads"]), (triangles, quads))
                    for field in (
                        "pinches",
                        "foldedQuads",
                        "invalidEdges",
                        "duplicates",
                        "zeroArea",
                        "branches",
                        "unused",
                    ):
                        self.assertEqual(topo[field], 0)
                    self.assertEqual(topo["components"], 1)
                    for group in r["motion"].values():
                        self.assertEqual(group["folds"], 0)
                    self.assertFalse(r["paths"]["failures"])
                    for item in r["occlusion"].values():
                        self.assertEqual(item["visible"], 0)
                    if name == "fujisuzu":
                        self.assertEqual(topo["boundaryLengths"], [80] * 3)
                        self.assertGreater(r["endpointAspect"]["Laugh"], 40)
                        laugher = r["opening"]["poses"]["Laugh"]
                        self.assertAlmostEqual(laugher["lipBack"], 8.974, places=2)
                        self.assertAlmostEqual(laugher["chinBack"], 2.921, places=2)
                        self.assertEqual(laugher["peak"], 0)
                        self.assertLess(laugher["roll"], 1)
                    else:
                        self.assertEqual(r["rims"], {"L": 84, "R": 84, "mouth": 116})
                        self.assertGreater(r["occlusion"]["shut"]["skinOnly"], 0)
                        self.assertFalse(r["paths"]["blink"]["failures"])
                        self.assertEqual(r["arch"]["samples"], 702)
                        self.assertLess(r["arch"]["correctedMm"], 0.00005)
                        self.assertGreater(r["arch"]["linearMm"], 0.02)
                        for row in r["orbit"].values():
                            self.assertLess(row["surface"], row["vertex"])
                            self.assertGreater(row["surface"], 0)

    def test_lenses_and_follow(self):
        p = Packet(ROOT / "fujisuzu/compact.glb").profile
        w = mix(p, {"laugh": 1}, {"aa": 0.75}, [0.9, 0], 0.5, -0.4)
        self.assertAlmostEqual(w["Joy"], 0.1)
        self.assertAlmostEqual(w["FollowUpL"], 0)
        self.assertAlmostEqual(w["FollowUpR"], 0.45)
        self.assertAlmostEqual(w["LookRight"], 0.4)
        self.assertAlmostEqual(w["Laugh"], 0.25)
        self.assertAlmostEqual(w["A"], 0.75)

    def test_pigment_uses_depth(self):
        a = Packet(ROOT / "fujisuzu/high.glb")
        s = registered(a)
        i = a.doc["meshes"][s.binding["skin"][0]]["primitives"][0]["attributes"]["COLOR_0"]
        before = a.array(i)
        remove_rear_print(a)
        after = a.array(i)
        self.assertTrue(np.array_equal(before[s.rims["L"]], after[s.rims["L"]]))
        self.assertTrue(np.any(before[s.skin.p[:, 2] < 0] != after[s.skin.p[:, 2] < 0]))

    def test_roundtrip(self):
        with TemporaryDirectory() as tmp:
            for name in ("fujisuzu", "botan"):
                a = Asset(ROOT / name / "compact.glb")
                p = Path(tmp) / "copy.glb"
                with self.assertRaises(ValueError):
                    a.save(a.source)
                separate(a, p)
                b = Asset(p)
                self.assertEqual(a.inventory()["triangles"], b.inventory()["triangles"])
                for (i, j, s), (u, v, t) in zip(a.primitives(), b.primitives(), strict=True):
                    self.assertEqual((i, j, a.names(i)), (u, v, b.names(u)))
                    for src, dst in zip(
                        [s["attributes"], *s.get("targets", [])],
                        [t["attributes"], *t.get("targets", [])],
                        strict=True,
                    ):
                        for field in src:
                            self.assertTrue(
                                np.array_equal(a.array(src[field]), b.array(dst[field]))
                            )


if __name__ == "__main__":
    unittest.main()
