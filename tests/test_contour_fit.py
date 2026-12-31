"""Counterexamples to point-only fitting. No private model or input required."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from character.section_fit import scan, radii, directions, reversal, jaw_arc
from character.body import refine
from character.base import ROOT
from character.lash import lower_arc
from character.eye_design import problems
from character.fitting import facial_field
from core.mesh import Mesh
from character.wear import seat


class ContinuousContours(unittest.TestCase):
    def test_stronger_ear_boundary_cannot_capture_the_cheek(self):
        y, x = np.indices((260, 260))
        c = np.array([130, 100])
        u = np.arctan2(x - c[0], y - c[1])
        r = np.hypot(x - c[0], y - c[1])
        image = np.where(r < 100, 235, 155)
        image[(r >= 107) & (abs(u - 0.69) < 0.1)] = 10
        guide = c + 100 * directions(np.linspace(-0.95, 0.95, 12), [1, 1])
        with tempfile.TemporaryDirectory() as d:
            result = scan(
                Image.fromarray(image.astype("B")),
                dict(scale=1, origin=[0, 0], chin=200),
                dict(jaw=dict(center=c, guide=guide)),
                Path(d),
            )["jaw"]
            self.assertLess(np.max(abs(np.asarray(result["raw"]) - 100)), 2)
            with self.assertRaisesRegex(ValueError, "continuous edge"):
                scan(
                    Image.new("RGB", (260, 260), "white"),
                    dict(scale=1, origin=[0, 0], chin=200),
                    dict(jaw=dict(center=c, guide=guide)),
                    Path(d),
                )

    def test_measured_tip_is_not_pinned_to_the_scale_marker(self):
        x = np.arange(-64, 65)
        p = np.c_[x, 102 - x * x * 0.005]
        fit = jaw_arc(p, 0, 106, 7, np.ones(len(p)), fit_height=True)
        self.assertLess(abs(fit[64, 1] - 102), 0.6)
        self.assertLess(reversal(fit), 1.0e-6)
        self.assertAlmostEqual(reversal(np.c_[x, 0 * x]), 0)

    def test_exclude_the_covered_part_of_an_arm(self):
        y, x = np.indices((240, 240))
        center = np.array([110, 120])
        r = np.hypot(x - center[0], y - center[1])
        image = Image.fromarray(
            np.where(
                r[:, :, None] < 86, np.array([200, 200, 200]), np.array([50, 50, 50])
            ).astype("B")
        )
        guide = center + 86 * directions(np.linspace(-0.2, 1.85, 10), [1, -1])
        with tempfile.TemporaryDirectory() as folder:
            arc = scan(
                image,
                dict(scale=1, origin=[0, 0]),
                dict(
                    right=dict(
                        center=center, guide=guide, polarity=1, hidden=[[0.2, 0.4]]
                    )
                ),
                Path(folder),
            )["right"]
            self.assertGreater(np.mean(arc["valid"]), 0.74)
            self.assertLess(np.mean(arc["valid"]), 0.82)

    def test_profile_depth_moves_the_whole_mandible(self):
        with patch(
            "character.fitting.delta", return_value=lambda y: np.full(len(y), -19.0)
        ):
            mesh = Mesh(np.zeros((3, 3)), np.array([[0, 1, 2]]), None)
            warp = facial_field(mesh, {"nose": [[300, 1], [401, 3]]}, 366)
            p = np.array([[x, 402.0, 138.0] for x in (0, 9, 22, 37, 53)])
            np.testing.assert_allclose(warp(p)[:, 2], 119)
            np.testing.assert_allclose(
                warp(np.array([[60.0, 290.0, 138.0]])), [[60, 290, 138]]
            )

    def test_probe_edges_not_just_knots_and_ignore_throat(self):
        p = np.array([[-3, 5], [3, 5], [0, 2], [-4, 8], [4, 8], [0, 7]])
        f = np.array([[0, 1, 2], [3, 4, 5]])
        self.assertAlmostEqual(
            radii(p, f, [0, 0], [1, 1], [0], np.arange(len(p)) < 3)[0], 5
        )
        q = np.array([[0, 5], [1, 5], [2, 3], [3, 4.8], [4, 4], [5, 3]])
        self.assertGreater(reversal(q), 1.8)
        x = np.arange(-52, 53)
        p = np.c_[x, 89 - x * x * 0.01 + np.sin(x) * 2]
        fit = jaw_arc(p, 0, 89, 8, np.ones(len(p)))
        self.assertLess(reversal(fit), 1e-6)
        self.assertEqual(fit[len(x) // 2, 1], 89)

    def test_refinement_keeps_transitions_watertight(self):
        p = np.array(
            [[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
        )
        f = np.array(
            [
                [4, 0, 2],
                [4, 2, 1],
                [4, 1, 3],
                [4, 3, 0],
                [5, 2, 0],
                [5, 1, 2],
                [5, 3, 1],
                [5, 0, 3],
            ]
        )
        v, tri = refine(p, f, np.arange(len(p)) == 4)
        e = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs = set(map(tuple, e))
        self.assertEqual(len(pairs), len(e))
        self.assertEqual(pairs, set(map(tuple, e[:, ::-1])))
        self.assertEqual(len(v) - len(e) // 2 + len(tri), 2)
        np.testing.assert_allclose(v[5], p[5])

    def test_seat_follows_a_changed_surface_without_altering_the_front(self):
        q = np.array(
            [[-1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]]
        )
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        surface = Mesh(q + [0, 0, 23], tri, None)
        item = Mesh(q * [0.5, 0.5, 0], tri, None)
        old = item.p.copy()
        seat(item, [surface])
        np.testing.assert_allclose(item.p[:, :2], old[:, :2])
        np.testing.assert_allclose(item.p[:, 2] - item.p[:, 0], 23.06, atol=1e-4)

    def test_lid_tail_cannot_be_the_wing(self):
        eyes = json.loads(
            (ROOT / "examples/study/design.json").read_text(encoding="utf8")
        )["eyes"]
        eye = eyes["left"]
        eye["lowerInk"] = [
            [36, 292, 292],
            [45, 293, 294],
            [73, 290, 291],
            [92, 273, 273],
        ]
        self.assertTrue(any("lowerInk leaves" in q for q in problems(eyes)))
        eye["lowerInk"][-1][0] = 86
        eye["fibres"] = [["lower", 90, 96, 288, 2]]
        self.assertTrue(any("interior ink root" in q for q in problems(eyes)))
        x = np.linspace(0, 1, 101)
        fit = lower_arc(x, 40 + 7 * x * (1 - x) + 0.65 * np.sin(23 * x))
        self.assertLess(np.max(np.diff(fit, n=2)), 1e-8)
