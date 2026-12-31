import tempfile
import unittest
from pathlib import Path

import numpy as np

from character.base import ROOT, portrait
from character.deformation import relative_depth
from character.section_fit import residuals
from core.mesh import Mesh, normals
from tools.foundation.face_checks import poses
from tools.foundation.surface_review import normal_difference


class PreventionTests(unittest.TestCase):
    def test_flank_overtaking_is_not_the_same_as_a_raised_nose(self):
        from tools.foundation.surface_review import forward_flanks

        base = [[307, 8, 10, 8], [308, None, 10, 9], [309, 11, 10, 9]]
        trial = [[307, 8, 10, 12], [308, 12, 10, 9], [309, 12, 10, 9]]
        self.assertEqual(
            forward_flanks(base, trial), [dict(x=30, y=307, before=-2, after=2)]
        )

    def test_preserve_intentional_relief_remove_new_spike_and_lock_front(self):
        y, x = np.mgrid[-4:5, -4:5]
        rest = np.c_[x.ravel(), y.ravel(), np.exp(-(x.ravel() ** 2) / 6)]
        i = np.arange(len(rest)).reshape(x.shape)[:-1, :-1].ravel()
        f = np.vstack([np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]])
        width = np.where(np.maximum(abs(x), abs(y)).ravel() < 4, 5, 0)
        proposed = rest + [0, 0, 3]
        np.testing.assert_allclose(relative_depth(rest, proposed, f, width), proposed)
        proposed[40, 2] += 1
        solved = relative_depth(rest, proposed, f, width)
        np.testing.assert_array_equal(solved[:, :2], proposed[:, :2])
        np.testing.assert_array_equal(solved[width == 0], proposed[width == 0])
        self.assertLess(abs(solved[40, 2] - 4), 0.1)

    def test_normal_mismatch_and_shared_join_are_distinct(self):
        mesh = Mesh(np.eye(3), np.array([[0, 1, 2]]), None)
        n = normals(mesh.p, mesh.f)
        n[0] *= -1
        self.assertAlmostEqual(normal_difference(mesh, n)["surface"]["maxDeg"], 180)
        self.assertAlmostEqual(normal_difference(mesh, n, [0])["surface"]["maxDeg"], 0)

    def test_source_design_and_surface_errors_do_not_cancel(self):
        chart = dict(
            center=[0, 0],
            axes=[1, 1],
            angles=[-1, 0, 1],
            rays=[-1, 0, 1],
            scale=2,
            radius=[9, 9, 9],
            raw=[10, 10, 10],
            valid=[True, False, True],
            origin=[0, 0],
        )
        a, b, c = residuals(chart, np.array([10, 10, 8]))["rows"]
        self.assertEqual(a[-3:], [-2, 2, 0])
        self.assertIsNone(b[1])
        self.assertIsNone(b[-1])
        self.assertEqual(c[-1], -4)

    def test_other_face_keeps_inner_corners_and_pose_graph(self):
        from character.reference import extract
        from types import SimpleNamespace
        from character.body import BODIES
        from character.deformation import protected

        root = ROOT / "examples/study"
        with tempfile.TemporaryDirectory() as tmp:
            opts = SimpleNamespace(
                design=root / "design.json",
                crop=None,
                eyes=None,
                views=None,
                chin=None,
                back=None,
                name="Other",
                body=BODIES[0],
            )
            r = extract(root / "reference/head.png", Path(tmp), opts)
            import json

            records = json.loads((Path(tmp) / "measurements.json").read_bytes())[
                "jawCandidates"
            ]
            self.assertTrue(any({433, 452} <= set(row["inkX"]) for row in records))
            self.assertIn(
                "Multiple dark lines", (Path(tmp) / "preflight.md").read_text(encoding="utf8")
            )
        before, rig = portrait(r, "high")
        fixed = protected(before.meshes, rig)
        self.assertTrue(fixed.any())
        r["face"]["depthFairing"] = 32
        with self.assertWarnsRegex(UserWarning, "depthFairing is retired"):
            after, rig = portrait(r, "high")
        skin = after.meshes["Skin"]
        old = before.meshes["Skin"].p
        np.testing.assert_array_equal(skin.p[:, :2], old[:, :2])
        np.testing.assert_array_equal(skin.p[fixed], old[fixed])
        np.testing.assert_array_equal(skin.p, old)
        from tools.foundation.face_checks import decode
        from character.fitting import profile

        rest = decode(ROOT / "assets/base/high.glb")[0]["Skin"]
        np.testing.assert_array_equal(skin.p[:, 2], rest.p[:, 2])
        x, y = np.array(r["proportions"]["jaw"]).T
        np.testing.assert_allclose(profile(skin.p, skin.f, "jaw", x), y, atol=0.5)
        from character.fitting import cross

        # This reference narrows continuously from the temples. A point-only
        # test missed a second bulge above the last observed jaw station.
        for sign in (-1, 1):
            width = np.array(
                [
                    (sign * q[:, 0]).max()
                    for q in cross(skin.p, skin.f, 1, np.arange(260, 351))
                ]
            )
            self.assertLess(np.max(width - np.minimum.accumulate(width)), 0.5)
        self.assertFalse(any(poses(skin, rig["profile"]).values()))
        # A shorter mandible must move the floor of the mouth even when
        # the neutral tongue is clear. Test interpolated laughter as well.
        from tools.foundation.face_checks import bite

        r["face"].pop("depthFairing")
        for sample in r["proportions"]["jaw"]:
            sample[1] -= 5
        shorter, rig = portrait(r, "high")
        oral = bite(shorter.meshes, rig["profile"])
        self.assertEqual(oral["hits"], [])
        self.assertGreater(oral["cover"], 0)
        self.assertGreater(
            np.max(
                abs(
                    shorter.meshes["Tongue"].morph["laugh"]
                    - after.meshes["Tongue"].morph["laugh"]
                )
            ),
            0.01,
        )

    def test_free_skin_cannot_inherit_an_arbitrary_eye_or_cheek_target(self):
        from dataclasses import replace
        from character.face_surface import register
        from tools.foundation.face_checks import decode

        rest = decode(ROOT / "assets/base/high.glb")[0]["Skin"]
        p = rest.p.copy()
        index = np.linalg.norm(p - [53, 322, 150], axis=1).argmin()
        p[index] += [10, -10, 25]
        solved = register(replace(rest, p=p), rest, None)
        np.testing.assert_array_equal(solved.p, rest.p)

    def test_profile_does_not_recess_only_the_bridge(self):
        from character.face_surface import depth_field
        from character.fitting import profile
        from tools.foundation.face_checks import decode

        rest = decode(ROOT / "assets/base/high.glb")[0]["Skin"]
        y = np.arange(290, 410, 15)
        z = profile(rest.p, rest.f, "nose", y)
        field = depth_field(rest, np.c_[y, z - 15], 358)
        probe = np.array(
            [[0.0, 310, 170], [40, 310, 150], [-70, 310, 130], [0, 358, 160]]
        )
        np.testing.assert_allclose(field(probe), probe - [0, 0, 15])
        # The support is symmetric, while XY is immutable even with a varying profile.
        field = depth_field(rest, np.c_[y, z - np.linspace(6, 21, len(z))], 358)
        q = np.vstack([probe, probe * [-1, 1, 1]])
        np.testing.assert_array_equal(field(q)[:, :2], q[:, :2])
        np.testing.assert_allclose(*np.split(field(q)[:, 2], 2))

    def test_cheek_turns_detect_a_trough_away_from_center_and_skip_missing_data(self):
        from tools.foundation.surface_review import cheek_turns

        z = np.full((50, 50), 100.0)
        n = np.zeros((50, 50, 3))
        n[:, :, 2] = 1
        z[24, 20] = 98
        n[24, 16] = [1, 0, 1] / np.sqrt(2)
        n[24, 24] = [-1, 0, 1] / np.sqrt(2)
        z[16, 17] = np.nan
        entry = cheek_turns(z, n, [0, 0, 49, 49], [0, 0, 50, 50, 1])["samples"][0]
        self.assertLess(entry["valid"], entry["total"])
        self.assertEqual(entry["peakXY"], [20, 24])
        self.assertEqual(entry["maxDeg"], 90)
        self.assertEqual(entry["sagRange"][0], -2)
