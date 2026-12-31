"""A flat cheek, a displaced texture and a moving lash are separate failures."""

import unittest

import numpy as np

from character.__main__ import cameras
from character.nose_paint import locate, register
from character.volume import arc, bounded_support, cheek_support, retain_vault, validate


def oblique(sign, yaw=33):
    return {
        "sign": sign,
        "yaw": yaw,
        "scale": [0.5, 0.5],
        "originX": 120,
        "originY": 10,
        "visible": [
            [160 + 10 * i, 120 - 2 * i + sign * v]
            for i, v in enumerate([0, 3, 5, 4, 0])
        ],
    }


class TestVolume(unittest.TestCase):
    def test_flat_does_not_supply_relief_and_tilt_is_not_fullness(self):
        for sign in (-1, 1):
            model = oblique(sign)
            y, relief = arc(model)
            np.testing.assert_allclose(y, [300, 320, 340, 360, 380])
            np.testing.assert_allclose(relief, [0, 3, 5, 4, 0])
            model["visible"] = [[160, 120], [180, 119], [200, 118]]
            np.testing.assert_allclose(arc(model)[1], 0)
            with self.assertRaisesRegex(ValueError, "Unsupported cheek"):
                cheek_support(
                    np.array([[65, 340, 100]]), 366, {"fit": model, "share": 0.7}
                )

    def test_cheek_does_not_copy_holdout_lip_or_tip(self):
        d = {
            "fit": oblique(1),
            "check": oblique(-1),
            "share": 0.7,
            "retainVault": 0.35,
            "tolerancePx": 1,
        }
        validate(d)
        p = np.array(
            [
                [65, 345, 98],
                [-65, 345, 98],
                [0, 330, 165],
                [0, 365, 130],
                [71, 285, 100],
                [66, 399, 110],
                [60, 340, -80],
            ]
        )
        dz = cheek_support(p, 366, d)
        self.assertGreater(dz[0], 0)
        self.assertEqual(dz[0], dz[1])
        np.testing.assert_array_equal(dz[2:], 0)
        d["check"]["visible"][2][1] -= 12
        np.testing.assert_array_equal(cheek_support(p, 366, d), dz)
        with self.assertRaisesRegex(ValueError, "opposite"):
            validate(dict(d, check=d["fit"]))
        with self.assertRaisesRegex(ValueError, "registration"):
            arc(dict(d["fit"], scale=[np.nan, 1]))
        with self.assertRaisesRegex(ValueError, "registration"):
            arc(oblique(1, 0))

    def test_protect_the_entire_aperture_in_the_target(self):
        spec = {"fit": oblique(1), "share": 0.7}
        p = np.array(
            [
                [-23, 366, 147],
                [23, 366, 147],
                [79, 304, 112],
                [73, 305, 113],
                [24, 365, 144],
                [74, 345, 107],
            ],
            float,
        )
        self.assertTrue(np.all(cheek_support(p, 366, spec) > 0))
        dz = bounded_support(p, 366, spec, [np.array([0, 1]), np.array([2, 3])])
        np.testing.assert_array_equal(dz[:5], 0)
        self.assertGreater(dz[5], 0)

    def test_changing_one_lid_vertex_is_visible_after_reordering(self):
        from dataclasses import replace

        from character.base import ROOT
        from character.face_sections import aperture_shift
        from core.face.skindisk import loops
        from tools.foundation.face_checks import decode

        skin = decode(ROOT / "assets/base/high.glb")[0]["Skin"]
        ids = next(q for q in loops(skin.f) if (skin.p[q, 0] > 0).all())
        order = np.arange(len(skin.p))[::-1]
        moved = replace(skin, p=skin.p[order], f=order[skin.f])
        self.assertEqual(max(aperture_shift(skin, moved).values()), 0)
        moved.p[order[ids[0]], 2] += 0.1
        diff = aperture_shift(skin, moved)
        self.assertAlmostEqual(diff["right"], 0.1, places=4)
        self.assertEqual(diff["left"], 0)
        self.assertEqual(diff["lip"], 0)

    def test_vault_does_not_restore_lashes_or_occiput(self):
        p = np.array(
            [[0, 180, 112], [60, 243, 117], [65, 265, 138], [15, 180, -110]], float
        )
        field = lambda q: q - [0, 0, 12]
        q = retain_vault(field, 0.5)(p)
        np.testing.assert_allclose(q[1:], field(p)[1:])
        np.testing.assert_array_equal(q[:, :2], p[:, :2])
        self.assertGreater(q[0, 2] - field(p)[0, 2], 5)
        self.assertLessEqual(q[0, 2] - field(p)[0, 2], 6)

    def test_renderer_uses_actual_reference_angles(self):
        observed = {"volume": {"fit": {"yaw": -31.5}, "check": {"yaw": 42}}}
        photos = cameras(
            {"silhouettes": {"jaw": {}}, "visibility": {"observed": observed}}
        )
        for angle in [-31.5, 42, 55]:
            for layer in ["face", "all"]:
                self.assertEqual(photos[f"arc{angle}{layer}"]["view"]["yaw"], angle)


class TestNosePaint(unittest.TestCase):
    def test_independent_pigments_and_missing_mark(self):
        view = {"yaw": 0, "pitch": 0, "frame": 100, "at": [0, 330, 0]}
        spec = {
            "scale": 1,
            "origin": [0, 0],
            "shade": {"center": [0.5, 330.5]},
            "light": {"center": [1.5, 324.5]},
        }
        image = np.full((100, 100, 3), 220, dtype=np.uint8)
        image[50, 50] = 150
        image[44, 51] = 250
        for row in locate(image, view, spec).values():
            self.assertEqual(row["distancePx"], 0)
        image[50, 50] = 220
        self.assertTrue(locate(image, view, spec)["shade"]["missing"])
        image[36, 50] = 150
        self.assertEqual(locate(image, view, spec)["shade"]["errorPx"], [0, -14])
        with self.assertRaisesRegex(ValueError, "frontal"):
            locate(image, dict(view, yaw=20), spec)

    def test_pigment_must_be_visible_and_measurable(self):
        mark = {"center": [1, 330], "radius": [1, 4], "rgb": [210, 180, 190]}
        spec = {"shade": mark, "light": dict(mark, center=[2, 321]), "tolerancePx": 1}
        recipe = {
            "face": {"nosePaint": spec, "mouthY": 364},
            "eyes": {"left": {}},
            "silhouettes": {"jaw": {}},
        }
        book = {"scale": 1, "origin": [0, 0]}
        register(recipe, book)
        with self.assertRaisesRegex(ValueError, "eyes"):
            register(dict(recipe, eyes=None), book)
        mark["center"] = [1, 364]
        with self.assertRaisesRegex(ValueError, "front drawing"):
            register(recipe, book)
