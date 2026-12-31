"""Regressions for cheek forks, their ink and the space behind the ears."""

import unittest
from types import SimpleNamespace

import numpy as np

from character.comb import parting, traced
from character.drape import Drape
from character.flow_review import Flow, reversal
from character.hair import Meridian, grow
from character.inner_hair import nape
from character.lock_path import through_fork
from core.face.topology import structure
from core.groom.elastic import Fibre, sweep_path


class HairFlow(unittest.TestCase):
    def test_hiding_the_side_depends_on_depth_even_with_a_straight_edge(self):
        from models.opal.check_hair import overlap

        # Both layers have the same projected borders. Only their depth
        # changes. A silhouette comparison alone cannot detect the swap.
        for yaw in (-42, 40):
            a = np.radians(yaw)
            x = np.array([np.cos(a), 0, -np.sin(a)])
            z = np.array([np.sin(a), 0, np.cos(a)])
            p = np.array([-20, 20, -20, 20])[:, None] * x
            p[:, 1] = [60, 60, 310, 310]
            f = np.array([[0, 1, 2], [2, 1, 3]])
            good, total, travel = overlap((p + z, f), (p, f), yaw)
            self.assertGreater(total, 0)
            self.assertEqual((good, travel), (0, 0))
            crossed = p + np.array([-1, 1, -1, 1])[:, None] * z
            bad, total, _ = overlap((crossed, f), (p, f), yaw)
            self.assertTrue(0 < bad < total)

    def test_turn_back_keeps_a_single_crest(self):
        self.assertEqual(reversal([0, 4, 9, 6, 1]), 0)
        self.assertEqual(reversal([0, 5, 2, 8]), 3)
        # The same columns first appear straight and then turn in depth.
        flow = Flow(0, 4)
        grid = np.zeros((5, 3, 3))
        grid[:, :, 1] = np.arange(5)[:, None]
        flow.record(3, "initial", grid)
        grid[:, 2, 2] = [0, 5, 2, 6, 8]
        flow.record(3, "contact", grid)
        self.assertEqual(flow.steps[3]["initial"]["right"]["returnTravel"][-1], 0)
        self.assertEqual(flow.steps[3]["contact"]["right"]["returnTravel"][-1], 3)

    def test_branch_shares_direction_and_keeps_tip(self):
        root = np.arange(6)[:, None]
        branch = np.arange(6, 10)[:, None]
        guide = np.zeros((11, 2, 3))
        guide[:, :, 1] = np.arange(11)[:, None]
        guide[5:, :, 2] = np.arange(6)[:, None]
        curve = through_fork(guide, root, 5, [(np.array([0]), branch, 10, 5)], 10)
        np.testing.assert_array_equal(curve[[0, -1]], guide[[0, -1]])
        self.assertLess(abs(np.diff(curve[4:7, 0, 2], n=2)[0]), 0.2)
        self.assertGreater(curve[5, 0, 2], 0)

    def test_front_and_side_grow_on_separate_rows_without_paint(self):
        angles = [-50, -15, 15, 50, 90, 130, 180, 230, 270, 310]
        h = {
            "part": [0, 0, 0],
            "surface": "continuous",
            "sections": [
                [200, 180, 185, 190],
                [300, 180, 175, 190],
                [430, 170, 160, 190],
            ],
            "tracks": [[20, *angles], [350, *angles]],
            "locks": [
                ["front" if i < 3 else "side", 245, [1, 300, 0, 0, 0]] for i in range(9)
            ],
            "flowLength": 60,
            "crown": {
                "line": [
                    [-100, 120],
                    [-65, 60],
                    [-21, 35],
                    [0, 44],
                    [21, 35],
                    [65, 60],
                    [100, 120],
                ],
                "edges": [0, 3],
                "spread": [0.08, 0.34],
                "release": 1.45,
                "rise": 2.3,
                "overlap": 0.30,
            },
        }

        def lock(k):
            mesh, r = grow(Meridian(h), k, h["locks"][k], np.ones(3), True)
            return mesh.p[r["rootRow"]], mesh.p[r["tips"][0]["pole"]]

        front, tip = lock(1)
        side, _ = lock(3)
        self.assertGreater(np.ptp(front[:, 0]), 1)
        self.assertGreater(np.ptp(side[:, 2]), np.ptp(side[:, 0]))
        h["crown"]["line"][3][1] += 5
        new, cap = lock(1)
        self.assertFalse(np.allclose(front, new))
        np.testing.assert_array_equal(cap, tip)

    def test_only_the_short_lock_follows_the_socket(self):
        # Same face envelope, two independent locks. The long one should
        # bridge the socket, while the cheek lock follows it inward.
        u = np.linspace(0, 1, 9)
        y = np.linspace(160, 340, 41)[:, None]
        x = 100 + u * 30
        seed = np.stack(np.broadcast_arrays(x, y, 100.0), axis=-1)
        model = SimpleNamespace(
            start=10,
            end=120,
            flow_length=60,
            guide=lambda x, y, z, role: -12 * np.exp(-(((y - 250) / 20) ** 2)),
            fibre=Fibre(),
            reports=[],
            radius=0.14,
        )

        def apply(mode):
            layers = np.repeat(seed[:, :, None, :], 2, axis=2)
            Drape.shape(model, layers, "temple", u, u, 0, True, mode)
            return layers[:, :, 1, 2]

        short = apply("cheek")
        long = apply("fall")
        self.assertLess(short[20, 0], long[20, 0])
        self.assertLess(short[20, -1], long[20, -1])
        self.assertLess(abs(long[20, 0] - 100), abs(short[20, 0] - 100) / 2)

    def test_turns_between_fixed_landmarks(self):
        # An angular track that alternates sides produced a visible
        # double bend. A genuine turn at a fixed eye corner must survive.
        rail = np.array([0.0, 3.0, 1.0, 6.0, 4.0, 9.0, 7.0, 11.0, 12.0])
        self.assertTrue((np.diff(rail) < 0).any())
        banks = np.c_[rail, rail + 5]
        flow = sweep_path(banks, 80, 22)
        self.assertTrue((np.diff(flow[:, 0]) > 0).all())
        np.testing.assert_array_equal(flow[[0, -1]], banks[[0, -1]])
        np.testing.assert_allclose(flow[:, 1] - flow[:, 0], 5.0)
        opening = rail.copy()
        opening[5] = 16
        guided = sweep_path(opening, 80, 22, pins=[5])
        self.assertEqual(guided[5], 16.0)
        self.assertGreater(guided[5], guided[-1])

    def test_a_short_cheek_fork_does_not_widen_again(self):
        # Two independently measured edges used to give a second bulge.
        path = [[100, 45, 55], [110, 43, 47], [120, 36, 42], [130, 30, 30]]
        ribbon = {"branches": [path]}
        head = SimpleNamespace(
            ribbons={0: ribbon},
            equator=85,
            height=85,
            bottom=190,
            profile=lambda y: np.full((*y.shape, 1), 95.0),
            part=[0, 0, 0],
        )
        y = np.linspace(100, 130, 61)[:, None]

        def banks():
            return 95 * np.sin(Meridian.observed(head, 0, 0, y, np.array([0, 1]), 0))

        original = banks()
        self.assertGreater(np.diff(original[:, 1] - original[:, 0]).max(), 0)
        ribbon["roundedBranch"] = 0
        result = banks()
        np.testing.assert_allclose(result[[0, -1]], original[[0, -1]])
        self.assertTrue(np.all(np.diff(result[:, 1] - result[:, 0]) < 0))

    def test_guide_tracks_curved_lock_in_material_coordinates(self):
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 81))
        uv = np.column_stack([u.ravel(), v.ravel()])
        x, y = 30 * u + 18 * v * v, 80 * v
        p = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        bank = SimpleNamespace(p=np.vstack([p, p]), uv=np.vstack([uv, uv]))
        points = [[9 + 18 * t * t, 80 * t] for t in np.linspace(0, 1, 9)]
        line, weight = traced(
            bank, points, {"origin": [0, 0], "scale": 1}, np.linspace(0, 1, 101)
        )
        np.testing.assert_allclose(line[weight > 0.5], 0.3, atol=0.01)

    def test_crown_does_not_erase_strokes_below_the_parting(self):
        u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0.01, 1, 101))
        uv = np.column_stack([u.ravel(), v.ravel()])
        p = np.column_stack([u.ravel() * 200, v.ravel() * 300, np.zeros(u.size)])
        part = SimpleNamespace(
            p=np.vstack([[100, 0, 0], p]), uv=np.vstack([[0.5, 0], uv])
        )
        arc = {"line": [[0, 100], [100, 80], [200, 100]], "width": 5, "depth": 0.32}
        spec = {"parting": arc, "scale": 1, "origin": [0, 0]}
        ink, cover = parting(
            part, spec, u[:1], np.array([0.20, 0.27, 0.45, 0.65, 0.92])
        )
        self.assertGreater(ink[1, 3], 0)
        self.assertGreater(cover[0, 3], 0.9)
        np.testing.assert_array_equal(cover[2:], 0)

    def test_inner_locks_clear_the_support_and_close_at_each_end(self):
        layer = {
            "arc": [120, 240],
            "reach": [[100, 80, 82], [210, 66, 68]],
            "half": 8,
            "tint": 0.7,
            "ends": [202, 195, 204],
        }
        spec = {
            "start": 110,
            "earStart": 130,
            "release": 180,
            "padding": 4,
            "layers": [layer],
        }
        support = SimpleNamespace(radius=np.full((250, 360), 90.0))
        locks = list(nape(spec, support, np.ones(3), True))
        self.assertEqual(len(locks), 3)
        for (mesh, record), end in zip(locks, layer["ends"], strict=True):
            self.assertGreaterEqual(
                np.min(np.hypot(mesh.p[:, 0], mesh.p[:, 2])), 94 - 1e-6
            )
            self.assertEqual(mesh.p[record["tips"][0]["pole"], 1], end)
            self.assertEqual(structure(mesh)["openEdges"], 0)
