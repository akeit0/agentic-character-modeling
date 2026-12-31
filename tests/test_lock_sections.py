"""A common root with two free ends, next to a second parent."""

import unittest

import numpy as np

from character.body_review import self_hits
from character.hair_branches import order, regions
from character.lock_sections import build, cover
from character.mass_flow import registry
from core.face.topology import structure


class LockSections(unittest.TestCase):
    def setUp(self):
        self.names = ["a", "b", "c", "d"]
        panels = []
        y = np.linspace(100, 320, 56)[:, None]
        for center in [-45, -15, 15, 45]:
            width = 15 * np.minimum(1, (320 - y) / 52)
            x = center + width * np.linspace(-1, 1, 7)
            panels.append(np.stack(np.broadcast_arrays(x, y, 155.0), axis=-1))
        p, ids = registry(panels)
        self.flow = dict(
            points=p,
            depth=np.full(len(p), 3.4),
            **dict(zip(self.names, ids, strict=True)),
        )
        self.design = {
            "parents": {"left": [2, 1, 26, "a b"], "right": [1, 1, 26, "c d"]},
            "rise": [3, 21],
            "branch": 0.11,
            "round": 0.10,
            "over": 0.21,
            "release": 16,
        }

    def hair(self):
        return build(cover(self.flow, self.design), self.names, [1, 1, 1])

    def test_two_closed_parents_keep_four_free_tips(self):
        hair, ids = self.hair()
        topo = structure(hair)
        self.assertEqual(topo["components"], 2)
        self.assertEqual(
            [topo[k] for k in ["openEdges", "invalidEdges", "pinches"]], [0, 0, 0]
        )
        self.assertEqual(len(self_hits(hair.p, hair.f)), 0)
        for i in (0, 2):
            a, b = ids[i : i + 2]
            np.testing.assert_array_equal(
                a[:, -1] == b[:, 0],
                self.flow[self.names[i]][:, -1] == self.flow[self.names[i + 1]][:, 0],
            )
            # The crown spans both daughters. No groove at the shared vertex.
            row = np.r_[a[23], b[23, 1:]]
            z = hair.p[row, 2]
            # One rim rises over the next parent, so measure the bulge
            # above the chord joining the two rims.
            height = z - np.linspace(z[0], z[-1], len(z))
            self.assertGreater(
                height[len(row) // 2], height[[len(row) // 4, 3 * len(row) // 4]].max()
            )
            peak = np.argmax(z)
            self.assertTrue(np.all(np.diff(z[: peak + 1]) > 0))
            self.assertTrue(np.all(np.diff(z[peak:]) < 0))
        self.assertEqual(len({g[-1, 0] for g in ids}), 4)
        self.assertFalse(np.intersect1d(ids[1], ids[2]).size)

    def test_priority_changes_real_depth_order(self):
        for priority, front, back in [(2, "b", "c"), (0, "c", "b")]:
            self.design["parents"]["left"][0] = priority
            hair, ids = self.hair()
            faces, labels = regions(hair, ids)
            both, reversed_count = order(
                hair.p,
                faces,
                labels,
                self.names,
                [["over", [front], [back], [0], 183, 212]],
            )["over/0"]
            self.assertGreater(both, 0)
            self.assertEqual(reversed_count, 0)
            self.assertEqual(len(self_hits(hair.p, hair.f)), 0)
