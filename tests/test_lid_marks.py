"""A translated stroke on a new forehead, an unmarked eye, and a pointed lock."""

import unittest

import numpy as np

from character.eye_design import normalize
from character.hair import Meridian
from character.lid_marks import seat
from core.face.ocular import displaced
from core.mesh import Mesh


class LidMarks(unittest.TestCase):
    def test_raised_brow_tracks_the_new_slope_including_correctives(self):
        plane = np.array([[-2, -2, 8], [2, -2, 8], [-2, 2, 4], [2, 2, 4]], float)
        skin = Mesh(plane, np.array([[0, 1, 2], [1, 3, 2]]), None)
        skin.morph["half"] = np.full_like(plane, [0, 0, 0.8])
        rest = np.array([[-1, 1, 5.3], [0, 1, 5.4], [1, 1, 5.3]])
        stroke = Mesh(
            rest.copy(),
            np.empty((0, 3), int),
            None,
            morph={"lift": np.full_like(rest, [0, -2, 0])},
        )
        self.assertLess((rest + stroke.morph["lift"])[1, 2], 7)
        seat(stroke, skin, {"half": {"lift": 0.5}})
        np.testing.assert_array_equal(stroke.p, rest)
        for t in (0, 0.25, 0.5, 1):
            weights = {"half": 4 * t * (1 - t), "lift": t}
            x, y, z = displaced(stroke, weights)[0].T
            np.testing.assert_allclose(
                z - (6 - y + 0.8 * weights["half"]),
                [0.3, 0.4, 0.3],
                atol=np.spacing(np.float32(8)),
            )
            np.testing.assert_allclose(y, 1 - 2 * t)
            np.testing.assert_array_equal(x, rest[:, 0])

    def test_left_crease_uses_source_scale_and_other_eye_stays_unmarked(self):
        eye = {
            "space": "source",
            "creaseWidth": 2,
            "left": {"iris": [25, 23, 2, 2], "crease": [[39, 20], [31, 19], [21, 21]]},
            "right": {"iris": [75, 23, 2, 2]},
        }
        mapped = normalize(eye, {"origin": [50, 10], "scale": 2})
        self.assertEqual(mapped["creaseWidth"], 1)
        self.assertEqual(mapped["left"]["crease"], [[5.5, 5], [9.5, 4.5], [14.5, 5.5]])
        self.assertNotIn("crease", mapped["right"])

    def test_taper_changes_the_approach_to_the_tip_not_its_location(self):
        spec = {
            "part": [0, 0, 0],
            "sections": [[80, 60, 60, 60], [120, 58, 50, 50]],
            "tracks": [[1, 0, 360], [100, 0, 360]],
            "locks": [[]],
            "falloff": 2,
        }
        old = Meridian(spec)
        new = Meridian(dict(spec, tipPower=1.6))
        t = np.linspace(0, 1, 31)
        np.testing.assert_array_equal(new.remaining(t)[[0, -1]], [1, 0])
        self.assertTrue((np.diff(new.remaining(t)) < 0).all())
        self.assertLess(new.remaining(t)[-2], old.remaining(t)[-2])
