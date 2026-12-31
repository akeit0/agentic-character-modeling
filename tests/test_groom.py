"""Correspondence, material coordinates and visibility on small synthetic guides."""

import unittest

import numpy as np

from core.face.silhouette import Surface
from core.groom.openings import boundaries, windows
from core.groom.strand import register, simulate
from core.mesh import Mesh
from core.reference import project


class StrandTest(unittest.TestCase):
    def setUp(self):
        self.views = {
            "front": {"yaw": 0, "scale": 0.75, "origin": [15, 0], "role": "fit"},
            "side": {"yaw": 90, "scale": 1.2, "origin": [80, 40], "role": "fit"},
        }
        self.p = np.array([[i, 3 * i, 5 + 2 * i] for i in (0, 3, 8, 16, 20)], float)

    def guide(self, p):
        return {
            "trace": {k: project(p, v).reshape(len(p), -1) for k, v in self.views.items()},
            "section": [0.07, 1.4, 0.2],
            "material": {"gravity": [0, 0, 0]},
        }

    def test_line(self):
        entry = dict(self.guide(self.p), normal=[0, 0, 1], halfWidth=[2] * 5)
        entry["trace"]["side"][:, 1] += 2.4
        item = register(entry, self.views)
        np.testing.assert_allclose(item["line"][:, :3], self.p + [0, 1, 0], atol=1e-9)
        *_, result = simulate(item, {}, self.views)
        # Each trace reports distances in its own drawing.
        for k, v in self.views.items():
            self.assertAlmostEqual(result["trace"][k]["initial"], v["scale"])
            self.assertAlmostEqual(result["trace"][k]["settled"], v["scale"], places=3)

    def test_both_edges(self):
        edges = np.stack([self.p, self.p + [5, 0, 0]], axis=1)
        item = register(self.guide(edges), self.views)
        np.testing.assert_allclose(item["edges"].reshape(-1, 2, 3), edges, atol=1e-9)
        *_, result = simulate(item, {}, self.views)
        self.assertLess(result["trace"]["side"]["max"], 1e-5)
        self.views["side"]["role"] = "check"
        with self.assertRaisesRegex(ValueError, "comparison"):
            register(self.guide(edges), self.views)
        self.views["side"].update(role="fit", yaw=180)
        with self.assertRaisesRegex(ValueError, "another side"):
            register(self.guide(edges), self.views)

    def test_moving_hairline(self):
        from core.replay import hairline, seat

        class Motion:
            joints = ("Head",)
            time = (0, 0.5)

            def __init__(self):
                self.meshes = {}
                for part, r, z in [("Cap", 1.0, 3.0), ("Skin", 3.0, 4.0)]:
                    m = Mesh(
                        np.array([[-r, -1, z], [-r, 1, z], [r, 1, z], [r, -1, z]]),
                        np.array([[0, 1, 2], [2, 3, 0]]),
                        None,
                    )
                    m.attrs.update(joints=np.zeros((4, 1), int), weights=np.ones((4, 1)))
                    self.meshes[part] = m

            def pose(self, name, indices, relative):
                p = self.meshes[name].p[indices]
                return np.stack([p, p + ([0, 0, self.delta] if name == "Cap" else 0)])

        take = Motion()
        anchors = seat(take.meshes["Cap"], take.meshes["Skin"])
        take.delta = 0.3
        stats = hairline(take, anchors)
        self.assertEqual(stats["outside"], 0)
        self.assertGreater(stats["maxDrift"], 0.25)
        take.delta = 1.3
        self.assertEqual(hairline(take, anchors)["outside"], 4)

    def test_sightline(self):
        panel = Mesh(
            np.array([[x, y, 5] for x in [-5, -1, 1, 5] for y in [0, 10]], float),
            np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6], [6, 5, 7]]),
            None,
            uv=np.array([[0, y] for _ in range(4) for y in [0, 1]], float),
        )
        scene = Surface([panel])
        gaps = windows(scene, 0, np.arange(-6.5, 7.0), np.array([3.5]))
        np.testing.assert_array_equal(gaps, [[-1, 3.5, 2]])
        locks = {"Braid": {"part": "Hair", "island": 0, "mirror": True}}
        sample = boundaries(scene, {"Hair": panel}, ["Hair"], locks)
        left, right = sample(0, gaps[0], 1)
        self.assertEqual(left["lock"], "Braid")
        self.assertEqual(right["lock"], "Braid (mirror)")
        self.assertAlmostEqual(right["station"], 0.35, places=6)

    def test_known_parting(self):
        from core.groom.combing import inverse, seams, solve

        grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
        panel = Mesh(
            np.c_[grid * 100, np.zeros(4)], np.array([[0, 1, 2], [2, 1, 3]]), None, uv=grid
        )
        view = self.views["front"]
        guides = {"front": {"1": [[48.75, y] for y in (10, 20, 35, 55, 65)]}}
        views = {"front": (view, None)}
        marks = seams(panel, views, guides, 2)
        np.testing.assert_allclose(marks[:, 1], 0.45, atol=1.0e-6)
        np.testing.assert_allclose(marks[:, 3], 100.0)
        t, q = np.mgrid[0:1:11j, 0:1:12j].reshape(2, -1)
        data = np.c_[t, q, np.ones(len(t)), np.zeros(len(t)), np.ones(len(t))]
        field = solve(data, 0.1, marks=marks)
        u = inverse(field, np.linspace(0, 1, 101), np.linspace(0, 1, 21))
        self.assertTrue(np.all(np.diff(u, axis=1) > 0))
        np.testing.assert_allclose(u[:, 10], 0.45, atol=0.002)
        view["role"] = "check"
        with self.assertRaisesRegex(ValueError, "construction"):
            seams(panel, views, guides, 2)

    def test_tapered_shadow(self):
        from core.groom.tones import boundaries, evaluate

        u, t = np.mgrid[0:1:96j, 0:1:96j].reshape(2, -1)
        dark = (u < t * 0.27) | (u > 1.0 - 0.48 * t)
        field = boundaries(np.c_[u, t, dark, np.ones(len(t))], 1)
        a, b = field[0].T
        self.assertTrue(np.all(a <= b))
        self.assertTrue(np.all(np.diff(a) >= -1.0e-9))
        self.assertTrue(np.all(np.diff(b) <= 1.0e-9))
        miss = np.mean((evaluate(field, u, t) > 0.5) != dark)
        self.assertLess(miss, 0.05)
