"""Contracts for opening curves, mounts and the two density choices."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from character.anchors import solve, projected
from character.base import ROOT, portrait
from character.body import BODIES
from character.eye_design import normalize, paired, problems
from character.eye_report import measure
from character.reference import extract
from tools.foundation.face_checks import poses


class EyeDesign(unittest.TestCase):
    def test_enclosed_width_along_a_sharp_tip(self):
        data = [
            [21, 269, 269],
            [27, 261, 267],
            [70, 252, 264],
            [87, 261, 280],
            [95, 264, 270],
            [108, 262, 262],
        ]
        hi, lo = paired(data, np.linspace(21, 108, 5000))
        self.assertTrue(np.all(hi[1:-1] < lo[1:-1]))
        np.testing.assert_allclose(hi[[0, -1]], lo[[0, -1]])

    def test_source_does_not_get_mirrored_or_modified(self):
        eye = dict(iris=[42, 81, 7, 8], lid=[[47, 80, 80], [37, 72, 80]])
        e = dict(space="source", left=eye, right=dict(iris=[61, 80, 7, 7]))
        f = normalize(e, dict(origin=[50, 10], scale=2))
        self.assertEqual(f["left"]["iris"], [4, 35.5, 3.5, 4])
        self.assertEqual(f["right"]["iris"], [5.5, 35, 3.5, 3.5])
        self.assertEqual(f["left"]["lid"][0], [1.5, 35, 35])
        self.assertEqual(e["left"]["iris"][0], 42)
        self.assertGreaterEqual(len(problems(f)), 2)

    def test_reprojection_and_depth_ambiguity(self):
        book = dict(size=[400, 200], origin=[90, 0], scale=2, views=2)
        sample = dict(samples=[[0, 0, 110, 40], [1, 90, 270, 40]])
        p = solve({"a": sample}, book)["a"]
        np.testing.assert_allclose(p["position"], [10, 20, 15])
        self.assertLess(max(q["pixels"] for q in projected(p, p["position"])), 1e-6)
        sample["samples"].pop()
        with self.assertRaisesRegex(ValueError, "depth"):
            solve({"a": sample}, book)
        sample["profile"] = dict(yaw=-90, center=80, u=50, scale=3)
        p = solve({"a": sample}, book)["a"]
        np.testing.assert_allclose(p["position"], [10, 20, -10])

    def test_survey_and_closed_rig(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            src = ROOT / "examples/study/reference/head.png"
            opts = SimpleNamespace(
                crop=[0, 0, 627, 624],
                views=1,
                name="Fixture",
                body=BODIES[0],
                eyes=None,
                chin=None,
                back=None,
            )
            extract(src, d, opts)
            candidate = json.loads((d / "design.json").read_text(encoding="utf8"))
            self.assertFalse(problems(candidate["eyes"]))
            self.assertTrue((d / "eye-drawing.png").is_file())
            opts.design = ROOT / "examples/study/design.json"
            recipe = extract(src, d, opts)
            for quality in ("compact", "high"):
                model, rig = portrait(recipe, quality)
                stats = measure(model.meshes, recipe["eyes"])
                for side in stats.values():
                    self.assertLess(side["irisCenterPx"], 0.01)
                    self.assertLess(side["rimMeanPx"], 2.6)
                self.assertFalse(
                    any(poses(model.meshes["Skin"], rig["profile"]).values())
                )
            del candidate["eyes"]
            opts.design = d / "omitted.json"
            opts.design.write_text(json.dumps(candidate))
            with self.assertRaisesRegex(ValueError, "Missing eyes"):
                extract(src, d, opts)
