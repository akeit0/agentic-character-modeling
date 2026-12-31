"""Visible ink, common corners, and supported taper are different requirements."""

import unittest

import numpy as np

from core.face.canthus import bend, drape, measure, panel


class StrokeTest(unittest.TestCase):
    def test_fold_halfway_through_blink_is_solved_without_moving_the_slit(self):
        from core.face.corners import animation, seat_roll
        from core.mesh import Mesh

        # A thin medial rim measured on the second head. Both endpoints
        # are admissible, but the two triangles turn against each other.
        p = np.array(
            [[0, 0, 0], [1.955, 1.969, -1.577], [-0.107, -1.223, 0.738], [1.855, 2.17, -0.913]]
        )
        q = np.array([[0, 2, 3, 1]])
        v = np.array([[0, 0, 0], [0, -2.021, -0.196], [0, 0, 0], [-0.001, -2.021, -0.195]])
        liner = Mesh(
            p.copy(), q[:, [0, 1, 2, 0, 2, 3]].reshape(2, 3), None, {"blink": v.copy()}, quads=q
        )
        liner.attrs["lashBoundary"] = [[2]]
        keys = ["", "blink"]
        tests = animation(liner, q, keys, {})
        self.assertGreater(tests["folds"], 0)
        self.assertTrue(0 < tests["pairs"]["rest/blink"]["examples"][0][2] < 1)
        seat_roll(liner, [np.empty((2, 2), int)], {})
        self.assertEqual(animation(liner, q, keys, {})["folds"], 0)
        np.testing.assert_equal(liner.p[:3], p[:3])
        np.testing.assert_equal(liner.morph["blink"], v)

    def test_mark_offsets_are_camera_local(self):
        eye = {
            "pigment": [[110, 100], [128, 114], [139, 120]],
            "outer": [120, 120],
            "wing": [140, 118],
            "cornerDepth": [410, 320],
            "wingSide": [430, 317],
        }
        obs = {
            "features": {"eye": eye},
            "front": {"origin": [100, 100], "scale": 2},
            "side": {"scale": 1.5},
        }
        ink, v = measure(obs)
        np.testing.assert_allclose(ink[0], [5, 0])
        np.testing.assert_allclose(v, [10, -1.5, -20 / 1.5])
        del eye["wing"]
        self.assertIsNone(measure(obs))

    def test_temporal_area_through_closure(self):
        for columns in [2, 4, 6]:
            u = np.linspace(0, 1, columns)
            open_lid = np.c_[1 + u, -8 * (1 - u), -u]
            closed = np.c_[2 * u, -2 * (1 - u), -u]
            roots = np.array([open_lid, closed])
            tip = np.array([16.0, 0.0, -8.0])
            k = bend(roots, tip, np.array([[1, -8], [10, 0], [16, 0]]))
            seam = np.tile(roots[:, None], (1, 2, 1, 1))
            grid, _, q, tri = panel(seam, tip, k, 6, np.zeros_like(seam[0]), [1, 0, 0])
            ids = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]], tri])
            for t in np.linspace(0, 1, 21):
                plane = (1 - t) * grid[0, 0] + t * grid[1, 0]
                a, b, c = plane[ids].transpose(1, 0, 2)
                self.assertGreater(np.cross(b - a, c - a)[:, 2].min(), 0)

    def test_clearance_between_stations_on_one_side_in_one_pose(self):
        class Floor:
            def __init__(self, level):
                self.level = level

            def hit(self, x, y):
                return np.where((x == 1) & (y == 0), self.level, -2.0)

        points = np.broadcast_to([[0, 0, 0], [0, 1, 0], [2, 0, 0]], (2, 2, 3, 3)).astype(float)
        points[:, 1, :, 0] *= -1
        q = np.empty((0, 4), int)
        report = drape([Floor(-1), Floor(2)], points, q, np.array([[0, 1, 2]]), 2, 0.5)
        np.testing.assert_allclose(points[:, :, :2, 2], 0)
        np.testing.assert_allclose(points[:, :, 2, 2], 4.5)
        self.assertAlmostEqual(report["minimum"], 0.25)
        self.assertAlmostEqual(report["seam"], 2.0)
