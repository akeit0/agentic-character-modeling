"""Shared roots and actual intersections on the underside of a fork."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from character.body_review import self_hits
from character.mass_flow import (
    envelope,
    paths,
    prepare,
    radial,
    registry,
    solve,
    subdivide,
)

OPAL = Path(__file__).resolve().parents[1] / "models/opal"


class MassFlow(unittest.TestCase):
    def setUp(self):
        camera = json.loads((OPAL / "design.json").read_bytes())["camera"]
        x, y = np.array(camera["eyes"]).reshape(2, 2).mean(0)
        scale = (camera["chin"] - y) / 138
        comb = {"origin": [x, y - 280 * scale], "scale": scale}
        self.camera = comb
        self.spec, self.samples = prepare(
            {"hair": {"comb": comb}}, OPAL / "flow-study.json"
        )

    def test_shared_banks_branch_without_stacking_the_roots(self):
        _, (middle, wing, ear, back, _, _) = registry(paths(self.spec, 5))
        self.assertGreater(len(np.unique(back[0])), 1)
        np.testing.assert_array_equal(back[0], back[0, ::-1])
        for left, right, key in ((middle, wing, "fork"), (ear, back, "free")):
            start = 5 * self.spec[key] + 1
            np.testing.assert_array_equal(left[:start, -1], right[:start, 0])
            self.assertTrue(np.all(left[start:, -1] != right[start:, 0]))

    def test_separate_both_banks_before_lining(self):
        # Move the rear edge forward so that retaining both thicknesses
        # will make the undersides cross unless the solve opens the fork.
        self.spec["hem"][0][2] = 64
        with patch(
            "character.mass_flow.gap", side_effect=lambda _, p: np.full(len(p), np.inf)
        ):

            def shell():
                p, g, h, _ = solve(self.spec, self.samples, [], None, 5)
                return envelope(*subdivide(p, g, h), [1, 1, 1])

            hair = shell()
            self.assertEqual(len(self_hits(hair.p, hair.f)), 0)
            # A fixed diagonal can leave an inverted sliver at the last root.
            n = len(hair.p) // 2
            f = hair.f[hair.f.max(1) < n]
            a, b, c = hair.p[f].transpose(1, 0, 2)
            self.assertTrue(
                np.all((np.cross(c - a, b - a) * radial((a + b + c) / 3)).sum(1) > 0)
            )
            self.spec["forkRoom"][0] = 0
            crossed = shell()
            self.assertGreater(len(self_hits(crossed.p, crossed.f)), 0)

    def test_moving_the_short_tip_leaves_the_long_lock_alone(self):
        from character.hair_branches import divide
        from character.mass_flow import lining

        seed, grids = registry(paths(self.spec, 5))
        surface = subdivide(seed, grids, lining(grids, seed, self.spec))
        branches = json.loads((OPAL / "branches.json").read_bytes())

        def locks():
            p, ids, _, names, _ = divide(*surface, branches, self.camera)
            return {key: p[g] for key, g in zip(names, ids, strict=True)}

        before = locks()
        short = next(
            it
            for group in branches["groups"]
            for it in group["locks"]
            if it[0] == "cheekR"
        )
        short[3][0] -= 9
        after = locks()
        self.assertLess(after["cheekR"][-1, 0, 0], before["cheekR"][-1, 0, 0])
        for key in ("longR", "edgeR", "lowerR", "cheekL"):
            np.testing.assert_array_equal(before[key], after[key])
        k = short[2]
        np.testing.assert_array_equal(
            before["cheekR"][: k + 1, -1], before["innerR"][: k + 1, 0]
        )

    def test_fork_opens_only_on_free_lengths(self):
        from character.hair_branches import opening

        y = np.arange(5.0)
        x = np.array([0, 0, 1, 0, -2])
        w = np.array([0.0, 0.0, 0.3, 0.5, 0.0])

        def side(sign):
            return np.c_[sign * x, y, 100 + y][:, None, :], None, w

        # The two tips are in order, but the first free span is crossed.
        l, r = opening(side(1), side(-1), 1)
        gap = -2 * x + (r[0] - l[0]) * w
        np.testing.assert_array_equal(gap[:2], [0, 0])
        self.assertTrue((gap[2:] > 0).all())
        self.assertEqual(gap[-1], 4)
