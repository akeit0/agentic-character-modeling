"""Image labels and coverage are independent of material or background changes."""

import unittest

import numpy as np

from core.face.silhouette import Surface
from core.mesh import Mesh
from core.regions import View, swatch


class RegionTest(unittest.TestCase):
    def test_red_wrap_and_speck(self):
        pixels = np.array([[[240, 30, 10], [240, 10, 30], [200, 195, 178], [255, 20, 20]]])
        np.testing.assert_array_equal(
            swatch(pixels, [350, 10], 0.35, 0.3, 2), [[True, True, False, False]]
        )

    def test_lower_contour(self):
        view = object.__new__(View)
        view.u = np.arange(4)[None, :]
        view.v = np.arange(6)[:, None] / 2
        view.goal = np.arange(6)[:, None] < np.array([2, 4, 5, 6])
        mask = np.arange(6)[:, None] < np.array([3, 2, 0, 1])
        report = view.bottom(mask)
        self.assertEqual(report["reference"], 3)
        self.assertEqual(report["measured"], 2)
        self.assertEqual(report["signed"], [0.5, -1.0])
        self.assertEqual(report["mean"], 0.75)

    def test_occlusion(self):
        def plane(x, z):
            return Surface(
                [
                    Mesh(
                        np.array([[0, 0, z], [0, 2, z], [x, 2, z], [x, 0, z]]),
                        np.array([[0, 1, 2], [2, 3, 0]]),
                        None,
                    )
                ]
            )

        overlay = np.array([[[0, 0, 0], [255, 0, 0]]] * 2)
        view = {"yaw": 0, "crop": [0, 0, 2, 2], "origin": [0, 0], "scale": 1}
        hsv = {"hue": [350, 10], "saturation": 0.25, "value": 0.3, "min_area": 1}
        rule = {"rows": [0, 2], "hsv": hsv}
        target = View(view, overlay, rule, plane(1, 10), 1)
        hidden = target.measure(plane(2, 5))
        visible = target.measure(plane(2, 20))
        self.assertEqual(hidden["iou"], 1)
        self.assertEqual(hidden["hidden"], 2)
        self.assertEqual(visible["iou"], 0.5)
        self.assertEqual(visible["extra"], 2)
