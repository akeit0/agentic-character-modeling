"""Geometric regressions using shared assets and synthetic measurements."""

import unittest

import numpy as np

from character.body import BODIES
from character.body_review import compare, foundation, intersections, self_hits
from character.body_surface import solve
from character.fitting import profile
from character.section_fit import mandible


class RestSurface(unittest.TestCase):
    def test_front_gain_cannot_cancel_a_worse_profile(self):
        from character.projection import comparison

        result = comparison(
            {
                "rest": {},
                "before": {"jawMaxPx": 4, "checkDxPx": [-1, 1]},
                "proposal": {"jawMaxPx": 0, "checkDxPx": [-2, 0]},
            }
        )
        self.assertEqual([item[3] for item in result], ["Worse", "Better"])

    def test_shallow_shoulder_uses_distance_to_segment(self):
        from character.projection import distance_to_line

        d = distance_to_line([[5, 2]], np.array([[0.0, 0], [10.0, 0]]))
        np.testing.assert_allclose(d, [2])

    def test_profile_prior_and_holdout(self):
        from character.projection import measured_profile

        view = {
            "origin": [50, 0],
            "pxPerUnit": [-1, 1],
            "nose": [[40, 1], [36, 2], [40, 3]],
            "prior": [[1, 10], [3, 10]],
            "sha256": "a",
            "priorSource": "b",
        }
        with self.assertRaises(ValueError):
            measured_profile(view)
        view["priorSource"] = "a"
        expected = measured_profile(view)
        self.assertEqual(expected.shape, (3, 2))
        view["holdout"] = {"nose": [[30, 2]]}
        np.testing.assert_array_equal(measured_profile(view), expected)

    def test_inset_shell_has_paired_faces_and_positive_volume(self):
        from character.wear import shell_mesh
        from core.face.topology import restore

        arc = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        outer = np.c_[np.cos(arc), np.sin(arc)] * 20
        spec = {
            "outer": outer,
            "inner": outer * 0.7,
            "center": [0, 0],
            "origin": [0, 0],
            "z": 0,
            "depth": 8,
            "scale": 1,
            "innerPaint": [80, 70, 60],
        }
        mesh = shell_mesh(spec, np.ones(3), True)
        restore(mesh.f[: mesh.pairs * 2])
        p, q, r = mesh.p[mesh.f].transpose(1, 0, 2)
        self.assertGreater(np.sum(p * np.cross(q, r)), 0)
        self.assertEqual(len(self_hits(mesh.p, mesh.f)), 0)
        with self.assertRaises(ValueError):
            shell_mesh(dict(spec, inner=outer * 1.3), np.ones(3), True)

    def test_visible_flank_is_not_the_throat(self):
        p = np.array([[109, 320, 30], [0, 402, 30], [0, 402, 100], [0, 448, 120]])
        self.assertEqual(mandible(p).tolist(), [True, False, True, False])

    def test_fold_change_is_rotation_independent(self):
        p = np.array([[0.0, 640, 100], [10, 640, 100], [5, 650, 100], [5, 630, 100]])
        f = np.array([[0, 1, 2], [1, 0, 3]])
        moved = p[:, [1, 2, 0]] + [1, 2, 3]
        self.assertEqual(compare(p, moved, f)["chest"]["peakDeg"], 0)
        moved[3, 1] += 10
        self.assertAlmostEqual(compare(p, moved, f)["chest"]["peakDeg"], 45)

    def test_crossing_count_excludes_incident_edges(self):
        p = np.array(
            [[-2.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 1, -1], [0, 1, 1], [0, 3, 0]]
        )
        f = np.array([[0, 1, 2], [3, 4, 5]])
        self.assertGreater(len(self_hits(p, f)), 0)
        p[3:, 0] += 5
        self.assertEqual(len(self_hits(p, f)), 0)

    def test_new_base_has_clear_axilla_before_and_after_fitting(self):
        self.assertIn("asuka_cc0", BODIES)
        p, f = foundation("asuka_cc0", 1)
        original = p.copy()
        self.assertEqual(len(self_hits(p, f)), 0)
        plan = {"armTurn": 18, "shoulderPivot": [170, 580]}
        posed, arm = solve(p, f, plan, {})
        np.testing.assert_array_equal(p, original)
        np.testing.assert_array_equal(posed[:, 2], p[:, 2])
        self.assertEqual(intersections(posed, f)["upper"], 0)
        self.assertTrue(arm.any())

    def test_torso_width_and_hand_clearance(self):
        p, f = foundation("female_stylized", 1)
        plan = {
            "armTurn": 20,
            "shoulderPivot": [160, 570],
            "torso": [[700, 150], [745, 146], [795, 135], [865, 122]],
        }
        posed, arm = solve(p, f, plan, {})
        x, y = np.array(plan["torso"]).T
        np.testing.assert_allclose(profile(posed, f, "torso", x, ~arm), y, atol=2)
        self.assertEqual(intersections(posed, f)["handsAndHips"], 0)
