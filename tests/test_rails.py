"""Regression evidence for measured geometry, independent of a production character."""

import unittest
from types import SimpleNamespace
import tempfile
import numpy as np
from pathlib import Path
from PIL import Image
from core.mesh import Mesh
from character.rails import solve, trace, build, check, conform
from character.eye_design import lash_curves


class ShapeContracts(unittest.TestCase):
    def test_curve_observations_are_used_between_knots(self):
        yy, xx = np.indices((180, 150))
        a = np.where(abs(xx - 80) < 9, 50.0, 240.0)
        spec = dict(
            id="band",
            guide=[[78, 10, 18, 1], [78, 165, 18, 1]],
            hidden=[[0.45, 0.60]],
            depth=2,
            search=0.35,
        )
        fit = trace(a, spec)
        xy = np.array(fit["xy"])
        ok = np.array(fit["observed"])
        self.assertLess(abs(xy[:, 0].mean() - 80), 0.6)
        self.assertFalse(ok[len(ok) // 2].any())
        self.assertLess(fit["summary"]["coverage"], 0.9)
        self.assertGreater(fit["summary"]["coverage"], 0.75)
        with self.assertRaisesRegex(ValueError, "No edge evidence"):
            trace(a * 0, spec)

    def test_background_width_after_tessellation(self):
        im = np.full((170, 160), 240, np.uint8)
        im[:, :90] = 120
        im[:, 101:117] = 60
        g = dict(
            rail=dict(id="band", guide=[[109, 5, 16, 0], [109, 160, 16, 0]], depth=3)
        )
        r = dict(
            clearances=[
                dict(id="gap", guide=[[30, 94], [135, 94]], toward=["band"], side=1)
            ],
            parts=[dict(geometry=[g])],
        )
        with tempfile.TemporaryDirectory() as d:
            solve(Image.fromarray(im), dict(origin=[40, 0], scale=1), r, Path(d))
            self.assertTrue((Path(d) / "curves.png").exists())
        a = build(SimpleNamespace(), g, np.array([120] * 3))
        h = Mesh(
            np.array([[0.0, 0, 1], [51.0, 0, 1], [51.0, 166, 1], [0.0, 166, 1]]),
            np.array([[0, 1, 2], [0, 2, 3]]),
            np.ones((4, 3)),
        )
        conform({"fan": [h]}, r["clearances"])
        r.update(
            roots={"fan": []},
            rails={"band": dict(**g["rail"]["fit"], name="wear", ids=a.rail)},
        )
        parts = dict(wear=a, fan=h)
        result = check(parts, r)
        self.assertLess(result["gap"]["meanPx"], 1.5)
        self.assertEqual(result["gap"]["closedRows"], 0)
        a.p[:, 0] -= 15
        broken = check(parts, r)
        self.assertGreater(broken["band"]["meanPx"], 13)
        self.assertGreater(broken["gap"]["closedRows"], 90)

    def test_hidden_return_follows_back_support(self):
        # Straight guide points would be embedded in this cylindrical shoulder.
        from core.mesh import cells, split

        theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        p = np.vstack(
            [
                np.c_[np.full(128, x), 70 + 50 * np.sin(theta), 50 * np.cos(theta)]
                for x in (-60, 60)
            ]
        )
        cells0 = cells(np.arange(256).reshape(2, -1), True)
        torso = Mesh(p, split(p, cells0, ()), np.ones_like(p))
        gray = np.full((140, 100), 235.0)
        gray[:, 45:55] = 35
        spec = dict(
            id="test",
            guide=[[50, 23, 10, 0], [50, 64, 10, 0]],
            on="support",
            depth=2,
            returnAround=[70, 0],
            lift=3,
            returnPath=[
                [0, 19, 1],
                [0, 21, -15],
                [0, 47, -36],
                [0, 77, -28],
                [0, 99, -25],
            ],
        )
        spec["fit"] = dict(**trace(gray, spec), origin=[50, 0], scale=1)
        band = build(
            SimpleNamespace(meshes={"support": torso}),
            {"rail": spec},
            np.array([150] * 3),
        )
        back = band.p[1 : band.rail[0, 1]].reshape(-1, 24, 3).mean(1)
        rear = back[back[:, 2] < -35]
        self.assertGreater(len(rear), 10)
        radius = np.hypot(rear[:, 1] - 70, rear[:, 2])
        np.testing.assert_allclose(radius, 53, atol=1)

    def test_single_brushstroke_rejects_high_frequency_waves(self):
        samples = np.linspace(0, 1, 15)
        top = 270 - 17 * np.sin(np.pi * samples) + np.sin(10 * np.pi * samples) * 2.7
        bottom = top + np.sin(np.pi * samples) * 9
        a, b = lash_curves(np.c_[samples, top, bottom], np.linspace(0, 1, 200))
        self.assertTrue(np.all(b[1:-1] > a[1:-1]))
        self.assertEqual(int((np.diff(np.sign(np.diff(a))) != 0).sum()), 1)
        np.testing.assert_allclose(a[[0, -1]], b[[0, -1]])

    def test_half_lid_returns_to_its_own_bank(self):
        import json
        from character.reference import extract
        from character.base import ROOT, portrait
        from character.body import BODIES
        from character.rails import motion, lashes

        opts = SimpleNamespace(
            crop=None,
            views=None,
            name="Fixture",
            body=BODIES[0],
            eyes=None,
            chin=None,
            back=None,
        )
        with tempfile.TemporaryDirectory() as dest:
            d = Path(dest)
            plan = json.loads(
                (ROOT / "examples/study/design.json").read_text(encoding="utf8")
            )
            for side in ("left", "right"):
                plan["eyes"][side]["fibres"] = [
                    ["upper", 78, 85, 251, 3],
                    ["lower", 58, 60, 299, 1.2],
                ]
                plan["eyes"][side]["corner"] = [89, 99]
                plan["eyes"][side]["lowerInk"] = [
                    [36, 292, 292],
                    [45, 293, 294],
                    [54, 294, 295],
                    [73, 290, 291],
                    [84, 276, 284],
                    [87, 279, 279],
                ]
            opts.design = d / "candidate.json"
            opts.design.write_text(json.dumps(plan))
            recipe = extract(ROOT / "examples/study/reference/head.png", d, opts)
            m, r = portrait(recipe, "high")
            result = motion(m.meshes, r["profile"])
            fit = lashes(m.meshes, r["profile"])
            for info in fit.values():
                self.assertEqual((info["upper"], info["lower"]), (1, 1))
                self.assertLess(max(info["rootMaxPx"], info["tipMaxPx"]), 1e-4)
                self.assertEqual(info["reversedStations"], 0)
            for side in ("left", "right"):
                self.assertLess(result[side]["0.5"], 0.5)
