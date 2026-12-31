"""Overlapping banks and independently addressable eyelids must survive projection."""

import unittest

import numpy as np

from core.face.pairing import REFLECT, Pairing
from core.face.topology import restore
from core.mesh import Mesh, cells


class PairingTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.arange(12).reshape(4, 3)
        self.faces = cells(self.rows)
        self.edges = self.rows[:, [0, 2]].T
        self.coords = np.array([[x, y, 0.1 * x**2] for y in [0, 1, 1, 2] for x in [-1, 0, 1]])

    def test_matching_is_independent_of_positions(self):
        pairs = Pairing.trace(self.faces, 12, self.edges[:, :2])
        np.testing.assert_array_equal(pairs.vertices[self.rows], self.rows[:, ::-1])
        self.assertNotEqual(pairs.vertices[3], pairs.vertices[6])
        left = np.zeros_like(self.coords)
        left[3, 1] = 1
        right = np.zeros_like(left)
        right[5, 1] = 1.2
        self.coords[1, 0] += 0.02
        skin = Mesh(self.coords, None, None, {"BlinkL": left, "BlinkR": right}, quads=self.faces)
        pairs.balance(skin)
        np.testing.assert_array_equal(skin.p, skin.p[pairs.vertices] * REFLECT)
        self.assertEqual(skin.morph["BlinkR"][5, 1], 1.1)
        self.assertEqual(skin.morph["BlinkL"][5, 1], 0)
        skin.p[6:, 1] += 0.01
        pairs.triangulate(skin, {})
        q = restore(skin.f, self.faces)
        np.testing.assert_array_equal(pairs.vertices[q][:, [0, 3, 2, 1]], q[pairs.faces])

    def test_fail_closed_on_broken_sheet(self):
        for faces in [self.faces[:-1], np.vstack([self.faces, self.faces[0]])]:
            with self.assertRaises(ValueError):
                Pairing.trace(faces, 12, self.edges)
        with self.assertRaises(ValueError):
            Pairing.trace(self.faces, 12, self.edges[:, :2][:, ::-1] + [[0], [-1]])
