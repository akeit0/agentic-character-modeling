"""Independent tests of depth profile and outline measurements."""

import unittest

import numpy as np

from core.face.malar import folds
from core.mesh import Mesh


def section(depth, skip=()):
    heights = np.arange(0.0, 61.0)
    x, y = np.meshgrid([-70.0, 70.0], heights)
    p = np.c_[x.ravel(), y.ravel(), depth(y.ravel())]
    f = np.array(
        [
            [2 * i + k for k in pattern]
            for i in range(len(heights) - 1)
            if i not in skip
            for pattern in [[0, 1, 2], [2, 1, 3]]
        ]
    )
    return Mesh(p, f, None)


class SectionTest(unittest.TestCase):
    def test_sign(self):
        for direction, name in ((1, "inward"), (-1, "outward")):
            s = section(lambda y, direction=direction: direction * np.abs(y - 30.0) * 0.2)
            r = folds(s)
            self.assertGreater(r["samples"], 0)
            self.assertEqual(r[name]["at"][1], 30.0)
            self.assertAlmostEqual(r[name]["maximum"], 2 * np.degrees(np.arctan(0.2)), places=3)

    def test_opening(self):
        s = section(lambda y: abs(y - 30.0) * 0.2, skip=range(25, 35))
        r = folds(s)
        self.assertTrue(r["samples"] > 0)
        self.assertLess(r["inward"]["maximum"], 0.01)


class OutlineTest(unittest.TestCase):
    def test_neck_behind_jaw(self):
        from core.face.review import track

        line = np.arange(-27.0, 27.1, 0.25)
        depth = np.where(line < -6.5, 145, np.where(line < 5.5, 60.0, np.nan))
        rows = np.tile(depth, (7, 1))
        rows[3] = np.nan
        offset, keep = track(rows, line, 0.25)
        self.assertFalse(keep[3])
        self.assertEqual(keep.sum(), 6)
        np.testing.assert_allclose(offset[keep], -6.5, atol=0.26)

    def test_cheek_slope_is_not_a_silhouette(self):
        from core.face.review import track

        x = np.arange(-27.0, 27.1, 0.25)
        cheek = 120.0 - 1.2 * x - 3.0 * np.tanh(0.5 * x)
        rows = np.tile(np.where(x < 9.0, cheek, np.nan), (11, 1))
        values, keep = track(rows, x, 0.25)
        self.assertTrue(keep.all())
        np.testing.assert_allclose(values, 9.0, atol=0.26)

    def test_width_requires_both_sides(self):
        from core.face.review import tip_interval

        x = np.arange(-20.0, 21.0)
        curve = np.c_[x, 100.0 - 0.01 * x * x]
        interval = tip_interval(curve, 100.0)
        self.assertAlmostEqual(interval["width"], 20.0, places=4)
        self.assertIsNone(tip_interval(curve[13:], 100.0))
        curve[18, 1] = np.nan
        self.assertIsNone(tip_interval(curve, 100.0))

    def test_yaw_uses_setback_and_scale(self):
        from core.face.contour import nose_angle
        from core.reference import axes

        points = np.array([[-45, 0, 20], [45, 0, 20], [0, 33, 75]])
        for angle in (28.0, -31.0):
            image = points @ axes(angle, 4)[:2].T * 1.2 + [90, 180]
            self.assertAlmostEqual(nose_angle(image[:2], image[2], 1.2, 55.0), angle)
        self.assertIsNone(nose_angle(image[:2], image[2], 1.2, 1.0))

    def test_sagittal_bound(self):
        from core.face.contour import required
        from core.reference import axes

        z = np.arange(40.0, 101.0)
        x = np.arange(-80.0, 81.0)
        scale = 1.3
        trace = np.c_[x, 90.0 - 0.004 * x * x]
        a = required(z, 100.0, trace, scale, 32.0, 6.0)
        b = required(z, 100.0, trace + [300, 15], scale, -32.0, 6.0)
        np.testing.assert_allclose(a, b, atol=1e-10)
        q = np.c_[0 * z, -a, z - 100.0] @ axes(32.0, 6.0)[:2].T * scale
        np.testing.assert_allclose(q[:, 1], -0.004 * q[:, 0] ** 2, atol=0.002)

    def test_shift_is_separate_from_shape(self):
        from core.face.review import displacement

        a = np.linspace(-0.67, 1.1, 13)
        n = np.c_[np.sin(a), np.cos(a)]
        d = n @ np.array([2.0, -4.0])
        d[6] = np.nan
        result = displacement(n, d)
        np.testing.assert_allclose(result["shift"], [2.0, -4.0])
        self.assertLess(result["maximum"], 1e-10)
        self.assertIsNone(displacement(np.tile([1.0, 0.0], (13, 1)), d))


class MandibleTest(unittest.TestCase):
    def test_anchor_does_not_follow_vertex_density(self):
        from core.face.occlusion import floor
        from core.face.retopology import quads

        for steps in (4, 1):
            z = np.r_[np.arange(28, 100, steps), 100.0]
            x, z = np.meshgrid([-3.0, 0.0, 3.0], z)
            p = np.c_[x.ravel(), 90.0 + 0.004 * (z.ravel() - 50.0) ** 2, z.ravel()]
            f = quads(np.arange(z.size).reshape(z.shape), closed=False)
            m = Mesh(p, f[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), None)
            chin = np.array([0.0, 100.0, 100.0])
            ids, w, turn = floor(m, chin, 100.0)
            np.testing.assert_allclose(w @ p[ids], chin, atol=1e-7)
            self.assertAlmostEqual(turn, 50.0, delta=2.1)

    def test_quad_flow_moves_every_key_on_identical_material_coordinates(self):
        from core.face.flow import redistribute
        from core.face.retopology import quads

        y, x = np.mgrid[-4:5, -5:6].astype(float)
        x[2:-2, 2:-2] *= 0.64
        patch = np.stack([x, y, 0.08 * x * x], axis=2)
        before = patch.copy()
        live = np.zeros_like(y, bool)
        live[1:-1, 1:-1] = True
        f = quads(np.arange(y.size).reshape(y.shape), closed=False)
        key = patch * [-0.2, 0.1, 0] + [1.0, 2.0, 3.0]
        redistribute(patch, f, live, [patch, key], True)
        self.assertGreater(np.max(abs(patch - before)), 0.1)
        np.testing.assert_array_equal(before[~live], patch[~live])
        np.testing.assert_allclose(patch, patch[:, ::-1] * [-1, 1, 1], atol=1e-8)
        np.testing.assert_allclose(key, patch * [-0.2, 0.1, 0] + [1.0, 2.0, 3.0], atol=1e-8)


class ControlTest(unittest.TestCase):
    def test_unequal_head_axes_transport_the_tangent_direction(self):
        from core.face.vault import resize

        a = np.linspace(0, np.pi, 13)
        h = np.array([5 + 4 * np.cos(a)])
        actual = resize(h, a, np.array([4]), np.array([8]), np.array([-6]))[0]
        np.testing.assert_allclose(actual, np.hypot(4 * np.sin(a), 7 * np.cos(a)) + np.cos(a))
        # Identity must also hold for a non-elliptical source.
        h[0, 3] += 0.1
        same = resize(h, a, np.array([5]), np.array([9]), np.array([-1]))
        np.testing.assert_allclose(same, h)

    def test_envelope_has_no_fake_crown(self):
        from core.face.benchmark import envelope
        from core.face.retopology import quads

        square = np.array([[5, 0, 5], [5, 0, -3], [-3, 0, -3], [-3, 0, 5]], float)
        points = np.vstack([square + [0, -125, 0], square + [0, 90, 0]])
        sides = quads(np.arange(8).reshape(2, 4))
        mesh = Mesh(points, sides[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), None)
        data = envelope(mesh)
        self.assertIsNone(data["support"][0])
        self.assertIsNone(data["support"][-1])
        for level in (-125, 0, 70):
            row = data["support"][data["heights"].index(level)]
            self.assertEqual([row[i] for i in [0, 6, 12]], [5, 4, 3])

    def test_crown_reports_partial_coverage_and_signed_gap(self):
        from core.groom.inspection import overhead

        f = np.array([[0, 1, 2], [0, 2, 3]])
        p = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10]], float)
        skin = Mesh(p, f, None)
        cap = Mesh(p * [0.5, 1, 1] + [0, -3, 0], f, None)
        report = overhead(skin, cap, 9)
        self.assertEqual(report["limit"], 3)
        self.assertAlmostEqual(report["minimum"], 3)
        self.assertAlmostEqual(report["uncovered"] / report["samples"], 0.5, delta=0.01)
        cap.p[:, 1] = 1
        self.assertAlmostEqual(overhead(skin, cap, 9)["median"], -1)

    def test_ink_at_the_neck_uses_both_edges(self):
        from core.reference import neck_trace

        plate = np.full((18, 60, 3), 200.0)
        plate[:, [12, 48]] = 33
        cam = {"yaw": 0, "origin": [30.5, 0.0], "scale": 1.5}
        marks = [[11, 9], [50, 9]]
        cut = np.array(neck_trace(plate, cam, marks))
        np.testing.assert_allclose(cut[:, 1:], np.tile([-12.0, 12.0], (9, 1)))
        cam.update(yaw=90, origin=[12.5, 0.0])
        cut = np.array(neck_trace(plate, cam, marks))
        np.testing.assert_allclose(cut[:, 1:], np.tile([-24.0, 0.0], (9, 1)))
        with self.assertRaises(ValueError):
            neck_trace(plate * 0, cam, marks)
        with self.assertRaises(ValueError):
            neck_trace(plate, cam, [[1, 9], [50, 9]])


class ExposureTest(unittest.TestCase):
    def test_iris_then_shaded_white_on_either_side(self):
        from core.face.exposure import witness

        plate = np.full((9, 31, 3), 20.0)
        plate[:, 6:10] = [172, 166, 129]
        plate[:, 21:27] = [208, 178, 161]
        cfg = {"irisBelow": 161, "whiteAbove": 103, "whiteness": 0.63}
        for side, expected in [("R", 4), ("L", 6)]:
            result = witness(plate, [15, 4], side, cfg, 15)
            np.testing.assert_array_equal(result, np.tile([11, expected], (7, 1)))
        with self.assertRaises(ValueError):
            witness(plate * 0, [15, 4], "R", cfg, 15)

    def test_occlusion_in_middle_of_white(self):
        from core.face.exposure import bands

        def patch(a, b, z):
            points = np.array([[a, -5, z], [b, -5, z], [b, 5, z], [a, 5, z]], float)
            return Mesh(points, np.array([[0, 1, 2], [0, 2, 3]]), None)

        parts = {
            "Skin": patch(0, 40, -1),
            "Kohl": patch(34, 38, 3),
            "Sclera": patch(6, 36, 0),
            "IrisL": patch(15, 25, 1),
            "Lashes": patch(28, 30, 2),
            "Fringe": patch(32, 39, 4),
        }
        r = bands(parts, [20, 0, 1], "L", np.eye(3), 1, 20, ["Fringe"])
        for label, visible in (("lid", 9), ("lashes", 7), ("hair", 5)):
            np.testing.assert_allclose(r[label], np.tile([10, visible], (7, 1)))
        parts["Fringe"] = patch(12, 39, 4)
        self.assertIsNone(bands(parts, [20, 0, 1], "L", np.eye(3), 1, 20, ["Fringe"])["hair"])


class ArchTest(unittest.TestCase):
    def test_deficit_relative_to_local_support(self):
        from core.face.forehead import deficit

        x = np.arange(-3.0, 4.0)
        z = np.array([0.0, 5, 4, 3, 4, 5, 0])
        np.testing.assert_allclose(deficit(x, z), [0.0, 0, 1, 2, 1, 0, 0])
        np.testing.assert_allclose(deficit(x, z + 3 * x - 7), deficit(x, z))
        np.testing.assert_allclose(deficit(x, -x * x), 0)

    def test_missing_skin_does_not_look_like_a_deep_dent(self):
        from core.face.forehead import sweep

        p = np.array([[-90, -116, 0], [90, -116, 0], [90, -80, 0], [-90, -80, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        mesh = Mesh(p, f, None)
        result = sweep(mesh)
        self.assertGreater(result["rows"], 0)
        self.assertLess(result["rows"], 35)
        self.assertEqual(result["maximum"], 0)
        mesh.p[:, 2] = -180
        self.assertEqual(sweep(mesh), {"rows": 0})


class VisibleJunctionTest(unittest.TestCase):
    def test_measure_only_the_identified_skin_edge(self):
        from core.face.vault import temple_trace

        guide = {"rows": [[10, 92, 97], [20, 94, 98]]}
        view = {"ear": guide, "origin": [50, 4], "scale": 2}
        self.assertEqual(temple_trace(view), [])
        guide["inner"] = "skin"
        self.assertEqual(temple_trace(view), [[3, 21], [8, 22]])
        guide["rows"] = [[10, 3, 8], [20, 2, 6]]
        self.assertEqual(temple_trace(view), [[3, 21], [8, 22]])
        guide["rows"][1][1] = 9
        with self.assertRaises(ValueError):
            temple_trace(view)
