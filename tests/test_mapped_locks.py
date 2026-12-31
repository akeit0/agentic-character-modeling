"""A front drawing with hooked ends must not be reduced to a graph of height."""

import json
import unittest
from pathlib import Path

import numpy as np

from character.mapped_locks import build, guide, relax, section, self_hits, split_from
from core.face.topology import structure


class MappedLocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "examples/baker"
        cls.spec = json.loads((root / "mapped-locks.json").read_bytes())
        cls.edges = json.loads((root / cls.spec["map"]).read_bytes())["views"][0][
            "edges"
        ]
        book = json.loads((root / cls.spec["registration"]).read_bytes())
        cls.camera = book["views"]["front"]

    def sheet(self, key):
        return guide(self.spec["banks"][key], self.edges, self.camera, self.spec)

    def test_turning_tips_have_closed_sections_and_keep_their_return(self):
        for name in ("earL", "earR", "flickL", "cheekL", "flipL", "templeL"):
            with self.subTest(name=name):
                item = self.spec["banks"][name]
                grid = relax(self.sheet(name), self.spec["reach"], None, 0)
                solid = section(name, grid, item, self.spec)
                lock, _ = build({name: solid}, [name], self.spec["color"])
                self.assertEqual(len(self_hits(lock.p, lock.f)), 0)
                stats = structure(lock)
                self.assertFalse(stats["openEdges"] or stats["zeroArea"])
                if name.startswith("ear"):
                    bank = solid[0]
                    self.assertGreater(bank[:, :, 1].max() - bank[-1, 0, 1], 4)
                    target = np.array(item["rows"][-1][:2]) - self.camera["origin"]
                    np.testing.assert_allclose(bank[-1, 0, :2], target, atol=0.25)

    def test_child_inherits_parent_but_retains_its_drawn_tip(self):
        for name, item in self.spec["banks"].items():
            if "fork" in item:
                child = self.sheet(name)
                anchor = child[-1].copy()
                parent = self.sheet(item["parent"])
                first = child[0].copy()
                result = split_from(parent, child, item["fork"])
                self.assertGreater(np.linalg.norm(first - result[0]), 0.1)
                np.testing.assert_array_equal(result[-1], anchor)
