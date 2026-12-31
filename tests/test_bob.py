"""Regressions for the measured bob and its shortened outer layer."""

import json
import unittest

import numpy as np

from tools.foundation import bob
from tools.foundation.first_fit import HOME


class BobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = json.loads((HOME / "models/shizuku/bob.json").read_bytes())
        cls.guides = {name: (angle, path) for name, angle, path in bob.courses(spec)}

    def test_short_outer_layer_follows_its_height(self):
        # Shortening the old back lock in Y alone gave it a deep inward hook.
        _, short = self.guides["overlays180"]
        _, long = self.guides["fans180"]
        self.assertLess(short[-1, 1], long[-1, 1])
        self.assertLess(short[-1, 2], np.interp(short[-1, 1], long[1:, 1], long[1:, 2]))
        self.assertGreater(long[-1, 2], short[-1, 2] + 60)
        self.assertLess(abs(short[-2, 2] - short[-1, 2]), 20)

    def test_reversed_and_open_faces_detected(self):
        for key in ["overlays180", "temple", "templeR", "return"]:
            angle, path = self.guides[key]
            p, f, *_ = bob.loft(path, angle)
            self.assertEqual(bob.check_surface(p, f), 0)
            with self.assertRaises(ValueError):
                bob.check_surface(p, f[:-2])
            f[len(f) // 2] = f[len(f) // 2, ::-1]
            self.assertGreater(bob.check_surface(p, f), 0)

    def test_temple_tips(self):
        # Front view coordinates on sheet. Keep the sweep outside the iris.
        for name, sign in [("temple", 1), ("templeR", -1)]:
            angle, path = self.guides[name]
            p, *_, guide = bob.loft(path, angle)
            np.testing.assert_allclose(
                guide[-1, :2] * 0.8 + [255, 47], [255 + 83 * sign, 328], atol=6
            )
            self.assertGreater(
                np.min(sign * p[(p[:, 1] > 255) & (p[:, 1] < 300), 0]), 140
            )

    def test_side_sweep_has_one_return(self):
        # In profile the old outer wisp ran back, forward, then back again
        # between the ear and the intentional curl at the end.
        def turns(depth):
            slope = np.diff(depth)
            direction = np.sign(slope[abs(slope) > 0.01])
            return np.count_nonzero(np.diff(direction))

        self.assertEqual(turns([58, 47, 54, 48, 44, 55]), 3)
        for name in ["flick", "temple", "curl", "wisp"]:
            angle, path = self.guides[name]
            guide = bob.loft(path, angle)[-1]
            self.assertEqual(turns(guide[guide[:, 1] > 165, 2]), 1, name)
