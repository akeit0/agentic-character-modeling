"""Counterexamples independent of local drawings or exported characters."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from character.base import ROOT, portrait
from character.body import BODIES
from character.cheek import nasal_section
from character.face_sections import FaceReview
from character.fitting import profile
from character.projection import comparison
from character.reference import extract
from character.visibility import check_sections, cheek_depth, chord_peak
from tools.foundation.face_checks import bite, decode, poses


class TestFaceSections(unittest.TestCase):
    def test_opposite_drawings_share_a_depth_axis_without_extrapolation(self):
        from character.projection import profile_difference

        side = {
            "origin": [0, 0],
            "pxPerUnit": [-1, 1],
            "nose": [[-10, 0], [-20, 10]],
            "holdout": {
                "origin": [0, 0],
                "pxPerUnit": [2, 1],
                "nose": [[30, 5], [36, 10], [45, 11]],
            },
        }
        report = profile_difference(side)
        self.assertEqual(report["outside"], 1)
        self.assertEqual(report["drawingDifferencePx"], [0, 4])

    def test_upper_strip_and_diagonal_have_independent_coverage(self):
        y, x = np.mgrid[0:65, 0:90]
        plane = 100 - 0.15 * x + 0.4 * y
        # The previous +7 strip omitted these first eight half-unit rows.
        z = plane.copy()
        z[0:6, 45] -= 1.2
        self.assertAlmostEqual(chord_peak(z, x, y, 0, 20)["peak"], 1.2)
        self.assertEqual(chord_peak(z[8:], x[8:], y[8:], 0, 20)["peak"], 0)
        saddle = plane - 0.001 * (x * y)
        self.assertGreater(chord_peak(saddle, x, y, 14, -14)["peak"], 0.18)
        self.assertEqual(chord_peak(saddle, x, y, 14, 14)["peak"], 0)
        saddle[:40] = np.nan
        with self.assertRaisesRegex(ValueError, "coverage"):
            chord_peak(saddle, x, y, 14, -14)

    def test_one_occlusion_gain_cannot_hide_a_deeper_eye(self):
        data = {
            "rest": {},
            "prior": {"sideIrisMissingCount": 5, "IrisRToLashDepth": 5},
            "new": {"sideIrisMissingCount": 0, "IrisRToLashDepth": 7},
        }
        rows = {k: state for k, _, _, state in comparison(data)}
        self.assertEqual(rows["IrisRToLashDepth"], "Worse")
        self.assertEqual(rows["sideIrisMissingCount"], "Better")

    def test_same_side_view_can_hide_a_broad_or_one_sided_nose(self):
        cut = {"offset": [0], "x": [-6, 0, 6], "drop": [[2, 0, 8]]}
        guide = {"source": "test control", "fallAt6": {"0": [4, 10]}}
        self.assertEqual(check_sections(cut, guide), ["nose.left.0"])
        cut["drop"] = [[5, 0, 8]]
        self.assertEqual(check_sections(cut, guide), [])
        with self.assertRaisesRegex(ValueError, "reason"):
            check_sections(cut, {"fallAt6": guide["fallAt6"]})

    def test_tip_width_and_return_require_profile_evidence(self):
        h = np.array([280, 290, 305, 320, 330, 345, 365.0])
        z = np.array([148, 144, 151, 163, 169, 158, 154.0])
        x = np.array([0, 9, 0, 9, 0, 9, 40])
        y = np.array([315, 315, 330, 330, 349, 349, 330])
        q, weight = nasal_section(x, y, h, z, 365, 138)
        self.assertAlmostEqual(q[2], 169, places=2)
        self.assertGreater(q[2] - q[3], q[0] - q[1])
        self.assertLess(q[4] - q[5], q[2] - q[3])
        self.assertEqual(weight[-1], 0)
        with self.assertRaisesRegex(ValueError, "root"):
            nasal_section(x, y, h[:5], z[:5], 365, 138)

    def test_alt_aperture_and_jaw_on_a_known_profile(self):
        # Deliberate synthetic control. This drawing supplies only frontal XY.
        # Supply the known depth of the foundation as a separate camera.
        root = ROOT / "examples/study"
        with tempfile.TemporaryDirectory() as tmp:
            opts = SimpleNamespace(
                design=root / "design.json",
                crop=None,
                eyes=None,
                views=None,
                chin=None,
                back=None,
                name="Other",
                body=BODIES[0],
            )
            r = extract(root / "reference/head.png", Path(tmp), opts)
        p, g = decode(ROOT / "assets/base/high.glb")
        y = np.arange(280.0, 414.0, 4)
        z = profile(p["Skin"].p, p["Skin"].f, "nose", y)
        r["proportions"]["nose"] = np.c_[y, z].tolist()
        view = {
            "origin": [0, 0],
            "pxPerUnit": [1, 1],
            "nose": np.c_[z, y].tolist(),
            "cheekSurface": "continuous",
            "iris": g["marks"]["pupilL"][:0:-1],
        }
        r["projection"] = {"profile": view}
        s = FaceReview()
        m, t = portrait(r, "high", s)
        skin = m.meshes["Skin"]
        mouth = t["profile"]["marks"]["mouth"][1]
        # A previous centre cutoff left a 0.515 inward diagonal on this face.
        for side in cheek_depth(skin, mouth).values():
            self.assertLessEqual(max(row["peak"] for row in side.values()), 0.05)
        np.testing.assert_array_equal(s.skins["registration"].p[:, :2], skin.p[:, :2])
        self.assertEqual(t["profile"]["globeRetreat"], 0)
        self.assertFalse(any(poses(skin, t["profile"]).values()))
        self.assertFalse(bite(m.meshes, t["profile"])["hits"])
        with tempfile.TemporaryDirectory() as tmp:
            s.save(Path(tmp))
            report = json.loads((Path(tmp) / "face-sections.json").read_bytes())
        for item in report["cheeks"].values():
            row = item["stages"]["registration"]
            self.assertAlmostEqual(row["signed"], row[item["axis"]]["peak"], places=3)
            self.assertEqual(item["at"], [item["x"][20], item["y"][20]])
