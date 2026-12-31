"""Conflicting views and dependent controls must be considered before export."""

from copy import deepcopy
import json
import unittest
import numpy as np

from character.base import ROOT
from character.planning import diagnose, combine, conflicts
from character.design import fit_tracks


class Planning(unittest.TestCase):
    def setUp(self):
        self.r = json.loads(
            (ROOT / "examples/recipes/stage.json").read_text(encoding="utf8")
        )

    def test_unrelated_conflicts_are_listed_together(self):
        self.r["face"]["eyeScale"] = 3
        self.r["proportions"].update(
            torso=[[700, 160], [820, 140]],
            arm=[[700, 141], [810, 147]],
            jaw=[[0, 330], [55, 319]],
        )
        self.r["hair"]["locks"][0][2][1] = 125
        self.r["parts"][0]["geometry"][0]["paint"] = "none"
        errors = diagnose(self.r)
        for keyword in ["jaw", "arm", "root", "eyeScale", "paint"]:
            self.assertTrue(any(keyword in s for s in errors), errors)

    def test_shared_solve_order_and_unseen_prior(self):
        a = self.r
        self.assertEqual(combine(a), {})
        a["hair"]["projected"] = [
            [250, 0, -175, 175, 1],
            [250, 90, -211, 225, 1],
            [250, 45, -201, 190, 1],
        ]
        b = deepcopy(a)
        b["hair"]["projected"].reverse()
        report = combine(a)
        combine(b)
        self.assertLess(report["after"]["projected"], report["before"]["projected"])
        np.testing.assert_allclose(
            a["hair"]["sections"], b["hair"]["sections"], atol=0.0001
        )

    def test_dense_views_cannot_override_sparse_front_landmarks(self):
        self.r["observations"] = dict(
            hairWidth=[[212, 171], [270, 170]],
            hairFront=[[205, 194], [281, 192]],
            hairBack=[[210, 211], [265, 213]],
        )
        self.r["hair"]["bands"] = [[2, -90, 205, 300, 0.2], [6, 90, 205, 300, 0.2]]
        report = combine(
            self.r,
            {
                "visibleSections": {
                    str(i): [[y, -248, 237] for y in range(210, 295)] for i in (2, 6)
                }
            },
        )
        for k, v in report["after"].items():
            self.assertLessEqual(v, report["before"][k])
        self.assertEqual(report["projectedRows"], 170)

    def test_end_planning_preserves_forks_and_planted_tips(self):
        from character.ends import plan_ends

        h = self.r["hair"]
        before = deepcopy(h)
        summary = plan_ends(
            h,
            dict(
                fringe=[[-90, 208], [-54, 222], [-25, 233], [8, 211], [59, 226]],
                rearEdge=[[-50, 624], [36, 641]],
            ),
        )
        self.assertEqual(set(summary), {"fringe", "rearEdge"})
        for v in summary.values():
            self.assertLessEqual(v["after"], v["before"])
        for a, b in zip(before["locks"], h["locks"]):
            self.assertEqual(a[:2], b[:2])
            for u, v in zip(a[2:], b[2:]):
                self.assertEqual(u[:4], v[:4])

    def test_tile_translations_cancel(self):
        spans = np.array([[y, -175, 178] for y in range(32, 422, 4)])
        changes = conflicts(
            {2: spans, 6: spans + [0, 20, 20]}, dict(views=8, scale=0.7)
        )
        self.assertGreater(len(changes), 0)
        self.assertEqual(max(d["medianPx"] for d in changes), 0)
        with self.assertRaisesRegex(ValueError, "Unobserved"):
            self.r["hair"]["bands"] = [[2, 90, 205, 300, 1]]
            combine(self.r, {})

    def test_strokes_are_combined_not_applied_in_sequence(self):
        a = self.r["hair"]
        a["trace"] = [dict(view="front", edge=2, lines=[i], reach=25) for i in [0, 1]]
        b = deepcopy(a)
        b["trace"].reverse()
        book = {
            "guides": {
                "front": {
                    "view": {"origin": [0, 0], "scale": 1},
                    "lines": [[[x, y] for y in range(149, 211, 3)] for x in [-33, -15]],
                }
            }
        }
        fit_tracks(a, book)
        fit_tracks(b, book)
        np.testing.assert_allclose(a["tracks"], b["tracks"])
