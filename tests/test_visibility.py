"""Failures and controls for occlusion, contour transfer and hair relief."""

import unittest

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from character.hair import register_ribbons
from character.projection import comparison
from character.section_fit import ear_clearance
from character.visibility import bands, measure, opening, pin_faces, scalp
from core.mesh import Mesh


def plane(a, b, z):
    return Mesh(
        np.array([[a, 0, z], [b, 0, z], [b, 12, z], [a, 12, z]], float),
        np.array([[0, 1, 2], [2, 3, 0]]),
        None,
    )


class VisibilityTests(unittest.TestCase):
    def test_dense_nose_sampling_does_not_move_the_entire_face(self):
        from character.face_surface import broad_support

        skin = plane(-2, 2, 20)
        skin.p[:, 1] *= 12
        h = np.arange(1.0, 141.0)
        flat = broad_support(skin, np.c_[h, h * 0 + 22])
        np.testing.assert_allclose(flat[:, 1], 22)
        raw = np.c_[h, 22 + 8 * np.exp(-(((h - 65) / 3) ** 2))]
        support = broad_support(skin, raw)
        self.assertLess(support[:, 1].max(), 24)
        self.assertAlmostEqual(raw[:, 1].max(), 30)
        self.assertAlmostEqual(support[-1, 1], 22, places=4)

    def test_temple_edge_keeps_other_seam_and_entry_and_exit(self):
        from character.hair import Meridian

        head = Meridian.__new__(Meridian)
        head.start = 0
        head.side_edges = {}
        head.ribbons = {
            0: {
                "trunk": [[0, 1, 3], [10, 1, 3], [30, 1, 3]],
                "branches": [[[30, 1, 3], [45, 1, 2], [50, 1, 1]]],
                "profileEdge": [[10, 10], [20, 7], [30, 7], [40, 10]],
            }
        }
        head.observed = lambda k, child, y, u, a: y * 0
        head.head = lambda h, a: (
            np.c_[a, h, 10 + h * 0],
            np.zeros((len(h), 3)),
            np.ones_like(h),
        )
        h = np.arange(0, 51, dtype=float)
        np.testing.assert_allclose(head.edge_depth(0, h, 1), 0)
        d = head.edge_depth(0, h, 0)
        np.testing.assert_allclose(d[[0, 10, 40, 50]], 0, atol=1e-10)
        np.testing.assert_allclose(d[[20, 30]], -3)

    def test_side_iris_visibility_separates_position_and_obstruction(self):
        from character.visibility import side_iris

        for sx in [-1, 1]:
            iris, hair = plane(-4, 4, 10), plane(0, 3, 15)
            for mesh in (iris, hair):
                mesh.p = mesh.p[:, [2, 1, 0]] * [-sx, 1, sx]
            view = {
                "origin": [8, 1],
                "pxPerUnit": [sx, 1],
                "irisVisible": [[7, 5], [9, 5]],
            }
            parts = {"IrisL": iris, "Temple": hair}
            result = side_iris(parts, view)
            self.assertEqual(
                result["missing"],
                [{"xy": [9, 5], "face": "IrisL", "assembled": "Temple"}],
            )
            self.assertEqual(side_iris({"IrisL": iris}, view)["missing"], [])

    def test_exposure_and_loss_cannot_cancel(self):
        x, y = np.meshgrid(np.arange(-10, 11), np.arange(12))
        window = [[1, -4, 0], [10, -4, 0]]
        mask = (x >= 2) & (x <= 6) & (y > 0) & (y < 11)
        v = opening(window, x, y, mask, 1)
        self.assertEqual(v["visible"], v["expected"])
        self.assertEqual(v["forbidden"], 50)
        self.assertEqual(v["missing"], 50)
        v = opening(window, x, y, mask & False, 2)
        self.assertEqual(v["missing"], 50)
        self.assertIsNone(v["interval"])
        with self.assertRaises(ValueError):
            bands([[0, 1, 2], [1, 2, 1]])

    def test_frontmost_part_wins_and_an_open_hole_fails(self):
        parts = {"Skin": plane(-6, 6, 10), "Fringe": plane(-7, 7, 11)}
        spec = {"origin": [0, 0], "scale": 1, "fringe": [[1, -5, 5], [10, -5, 5]]}
        self.assertFalse(measure(parts, {}, spec)["review"])
        parts["Fringe"].p[:, 2] = 9
        result = measure(parts, {}, spec)
        self.assertIn("fringe.skin", result["review"])
        self.assertEqual(result["metrics"]["fringeExposedArea"], 110)

    def test_neck_band_uses_the_connected_component_of_the_anchor(self):
        a, b = plane(-5, 5, 10), plane(-2, 2, 14)
        part = Mesh(np.vstack([a.p, b.p]), np.vstack([a.f, b.f + 4]), None)
        pins = [{"pin": "cervical", "vertices": [1]}]
        np.testing.assert_array_equal(
            pin_faces(part, pins, "cervical"), [True, True, False, False]
        )
        spec = {
            "origin": [0, 0],
            "scale": 1,
            "choker": {
                "pin": "cervical",
                "part": "Band",
                "bands": [[-4, 1, 11], [0, 1, 11], [4, 1, 11]],
            },
        }
        r = measure({"Band": part}, {"mounts": {"Band": pins}}, spec)
        self.assertEqual(r["metrics"]["chokerAbsentCount"], 1)
        self.assertIsNone(r["observed"]["chokerTop"][1])
        self.assertIn("choker.missing", r["review"])

    def test_smooth_bend_and_a_real_hair_step(self):
        a, b = plane(-20, 0, 50), plane(0, 20, 50)
        domain = {"forehead": [1, 11, -10, 10]}

        def read():
            return scalp({"a": a, "b": b}, ["a", "b"], domain)["forehead"]

        self.assertLess(read()["across"]["peak"], 0.01)
        b.p[:, 2] += 3
        self.assertGreater(read()["across"]["peak"], 2)
        b.p[:, 0] += 3
        self.assertGreater(read()["holes"], 0)

    def test_ear_occlusion_is_one_sided_and_preserves_both_tangents(self):
        h = np.linspace(0, 100, 501)
        curve = CubicHermiteSpline([0, 100], [120, 100], [0, -0.4])
        vis = {"origin": [0, 0], "scale": 1}

        def fit(offset):
            guide = {
                "bands": [[v, curve(v) + offset, curve(v) + 10] for v in [30, 50, 70]]
            }
            return ear_clearance(curve, h, guide, 1, vis)

        np.testing.assert_allclose(fit(5), curve(h))
        q = fit(-2)
        self.assertLess(q[len(q) // 2], curve(50) - 1)
        np.testing.assert_allclose(q[[0, -1]], curve([0, 100]))
        self.assertLess(np.diff(q, n=2).max(), 0.00001)
        np.testing.assert_allclose(
            np.gradient(q, h)[[0, -1]], curve([0, 100], 1), atol=0.004
        )

    def test_ribbon_has_a_single_fork_and_no_independent_aim(self):
        plan = {
            "locks": [["front", 70, [1, 100, 0, 0, 0]]],
            "ribbons": [
                {
                    "root": 0,
                    "trunk": [[20, 100, 120], [40, 96, 126], [60, 96, 124]],
                    "branches": [[[60, 96, 124], [80, 101, 118], [90, 109, 109]]],
                }
            ],
        }
        register_ribbons(plan, {"origin": [100, 10], "scale": 2})
        self.assertEqual(plan["locks"][0][1], 25)
        self.assertEqual(plan["locks"][0][2][1], 40)
        plan["ribbons"][0]["branches"][0][0][1] += 1
        with self.assertRaisesRegex(ValueError, "share"):
            register_ribbons(plan, {"origin": [0, 0], "scale": 1})

    def test_step_increase_is_traced_separately_from_reference_errors(self):
        before = {
            "leftEarMissingArea": 20,
            "backHairAcrossStep": 0.08,
            "leftCheekHorizontalDip": 0.35,
        }
        after = {
            "leftEarMissingArea": 1,
            "backHairAcrossStep": 3,
            "leftCheekHorizontalDip": 0.10,
        }
        changes = comparison({"rest": {}, "old": before, "new": after})
        self.assertEqual(
            [key for key, _, _, label in changes if label == "Increase"],
            ["backHairAcrossStep"],
        )
