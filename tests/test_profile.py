"""Registration and shape tests on small synthetic examples."""

import unittest

import numpy as np

from core.face.review import signed_bow
from core.fair import inward, relax_inward
from core.reference import lip_profile, lip_stroke, project


class RegistrationTest(unittest.TestCase):
    def test_seam_and_local_contrast(self):
        x = np.arange(50) + 0.5
        y = np.arange(30) + 0.5
        a = 18 - 6 * ((x - 25) / 20) ** 2
        signal = np.exp(-0.5 * ((y[:, None] - a) / 0.62) ** 2)
        plate = 230 - signal[:, :, None] * np.full(3, 133)
        row = lip_stroke(plate, [[5, 12], [25, 18], [45, 12]])
        self.assertAlmostEqual(row["rise"], 6, delta=0.10)
        self.assertAlmostEqual(row["power"], 2, delta=0.10)
        with self.assertRaises(ValueError):
            lip_stroke(plate * 0, [[5, 12], [25, 18], [45, 12]])

    def test_height_warp_keeps_nose_and_chin(self):
        y = np.arange(0, 151)
        line = np.c_[y, -abs(y - 44)]
        target = lip_profile(line, 0, 82.5, 91, 140)
        np.testing.assert_array_equal(line[:45], target[:45])
        np.testing.assert_array_equal(line[140:], target[140:])
        self.assertEqual(target[91, 0], 82.5)
        self.assertGreater(np.diff(target[:, 0]).min(), 0)
        with self.assertRaises(ValueError):
            lip_profile(line, 0, 35, 91, 140)

    def test_orientation_is_independent_of_the_side(self):
        centre = [[0, 10, 12], [0, 18, 11], [0, 26, 6]]
        for yaw in [-79, -30, 30, 79]:
            for pitch in [-19, 14]:
                view = {"scale": 1.9, "yaw": yaw, "pitch": pitch, "roll": 20, "origin": [-14, 20]}
                self.assertGreater(signed_bow(project(centre, view), yaw), 0)


class HingesTest(unittest.TestCase):
    def test_reduces_only_inward_turns(self):
        p = np.array([[-1.0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0.5, -1]])
        f = np.array([[0, 1, 2], [1, 0, 3]])
        live = np.ones(len(p))
        scale = 10
        C = inward(p, f, live, scale)
        a = relax_inward(p, f, live, scale)
        self.assertGreater((C @ p[:, 1]).item(), 0)
        self.assertLess(abs(C @ a[:, 1]).item(), 0.05 * (C @ p[:, 1]).item())
        np.testing.assert_array_equal(p[:, [0, 2]], a[:, [0, 2]])
        p[3, 1] *= -1
        np.testing.assert_array_equal(relax_inward(p, f, live, scale), p)

    def test_movement_scales_with_the_character(self):
        p = np.array([[-1.0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0.25, -1]])
        f = np.array([[0, 1, 2], [1, 0, 3]])
        live = np.ones(len(p))
        a = relax_inward(p, f, live, 10)
        b = relax_inward(p * 4, f, live, 40)
        np.testing.assert_allclose(a * 4, b)
