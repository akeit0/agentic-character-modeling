"""Closure uses the fitted seam even with a different eye width or a wink."""

import unittest

import numpy as np

from character.base import ROOT
from character.closure import arc, register_closure, stroke
from character.eye_design import problems
from core.face.ocular import displaced
from core.face.skindisk import loops
from tools.foundation.face_checks import decode


class TestClosure(unittest.TestCase):
    def setUp(self):
        self.guide = {
            "blink": {"rise": -0.14, "breadth": 0.10},
            "laughUpper": {"rise": 0.16, "breadth": 0.12},
        }

    def test_contact_and_width_survive_a_change_in_eye_width(self):
        for width in [43.0, 72.0]:
            corners = np.array([[22.0, 281.0], [22.0 + width, 279.0]])
            x = np.linspace(*corners[:, 0], 101)
            for key, pose in self.guide.items():
                seam = arc(x, corners, pose)
                top, bottom = stroke(x, corners, pose, [x[0], x[-1] + 12])
                np.testing.assert_allclose(seam[[0, -1]], corners[:, 1])
                self.assertTrue((top <= seam).all() and (seam <= bottom).all())
                self.assertAlmostEqual((280 - seam[50]) / width, pose["rise"])
                # A hooked inner corner reverses here in the former brush.
                self.assertTrue((np.diff(bottom[:10]) * pose["rise"] < 0).all(), key)

    def test_independent_blink_and_laugh_share_both_banks(self):
        m, profile = decode(ROOT / "assets/base/high.glb")
        skin = m["Skin"]
        rest = skin.p.copy()
        register_closure(skin, profile["parents"], self.guide)
        np.testing.assert_array_equal(skin.p, rest)
        for sign, side in [(-1, "R"), (1, "L")]:
            idx = next(q for q in loops(skin.f) if np.all(sign * skin.p[q, 0] > 0))
            other = "BlinkL" if side == "R" else "BlinkR"
            np.testing.assert_allclose(
                displaced(skin, {other: 1})[0][idx], rest[idx], atol=1e-5
            )
            for pose, weights in [
                ("blink", {"Blink" + side: 1}),
                ("laughUpper", {"BlinkL": 1, "BlinkR": 1, "laughUpper": 1}),
            ]:
                p = displaced(skin, weights)[0][idx]
                x = p[:, 0] * sign
                corners = np.c_[x, p[:, 1]][[x.argmin(), x.argmax()]]
                np.testing.assert_allclose(
                    p[:, 1], arc(x, corners, self.guide[pose]), atol=5e-5
                )

    def test_invalid_contact_parameters_are_rejected(self):
        self.guide["blink"]["breadth"] = 0
        self.assertTrue(
            any("eyes.closure" in issue for issue in problems({"closure": self.guide}))
        )
