"""Regression checks for the large eye / small mouth head."""

import sys
import unittest
from dataclasses import replace

import numpy as np

from tools.foundation import first_fit, rig_fit, round_contour

sys.path.insert(0, str(first_fit.PROJECT))
from core import reference
from core.face.silhouette import sections
from core.face.skindisk import loops
from core.mesh import Model

from tools.foundation.face_checks import bite, poses
from tools.foundation.motion_review import bridge, cheek_stations, lip_loop


class FitTests(unittest.TestCase):
    def test_declared_hidden_neck_needs_a_reason_and_ordered_endpoints(self):
        view = {"yaw": 90, "origin": [2, 1], "scale": 2}
        measured = [[0, 5], [8, 5]]
        hidden = {"inferred": measured}
        with self.assertRaises(ValueError):
            reference.neck_trace(None, view, hidden)
        hidden["reason"] = "bob covers throat"
        self.assertEqual(
            reference.neck_trace(None, view, hidden), [[2, -3, 1]]
        )
        hidden["inferred"] = measured[::-1]
        with self.assertRaises(ValueError):
            reference.neck_trace(None, view, hidden)

    def test_small_mouth_does_not_truncate_cheek(self):
        control = np.arange(73) / 16
        np.testing.assert_array_equal(cheek_stations(60, 22), control)
        wide = cheek_stations(80, 10)
        np.testing.assert_array_equal(wide[:73], control)
        self.assertGreater(wide[-1] * 10, 80)
        with self.assertRaises(ValueError):
            cheek_stations(80, 0)

    def test_temple_notch_and_round_control(self):
        y = np.arange(-30, 31)
        dome = 160 - 0.05 * y**2
        np.testing.assert_allclose(round_contour.convex_width(dome, 4), dome)
        notch = dome - 18 * np.exp(-(y**2) / 20)
        solved = round_contour.convex_width(notch, 4)
        self.assertLess(np.diff(solved, 2).max(), 1e-8)
        self.assertGreater(solved[30], notch[30] + 6)

    def test_articulated_fit(self):
        root = first_fit.HOME / "models/shizuku"
        book = reference.load_book(root)
        obs = reference.measure(root)
        model = Model(reference.settings(root, "character"), "high")
        rig, boundaries = rig_fit.read_rig(model)
        parts = model.meshes
        teeth = parts["Teeth"].p.copy()
        report = rig_fit.retarget(
            model, rig, boundaries, obs, book["rigFit"], reference.source(root, book)
        )
        residual = abs(np.array(report["contour"]["rows"])[:, 3])
        self.assertEqual(len(residual), 124)
        self.assertLess(residual.mean(), 0.30)
        self.assertLess(residual.max(), 1.5)
        # The lip fit used to carry the nose down by roughly ten pixels.
        # Both the exported neutral and the viewer's open rest must keep
        # the visible turn above the lip, even with the large eye spacing.
        profile = rig["profile"]
        skin = parts["Skin"]
        side = obs["side"]
        scale = side["scale"]
        trace = np.array(book["rigFit"]["nose"]["profile"])
        rows = (trace[:, 1] - side["origin"][1]) / scale
        for pose in [None, profile["restLip"]]:
            mesh = replace(skin, p=skin.p + skin.morph.get(pose, 0))
            measured = [
                side["origin"][0] - scale * cut[:, 2].max()
                for cut in sections(mesh, rows[:-2])
            ]
            # The authored setback starts below the tip. Test the unmodified
            # bridge separately, then check the return against the side ink.
            before_tip = trace[:-2, 1] <= trace[np.argmin(trace[:, 0]), 1]
            np.testing.assert_allclose(
                np.array(measured)[before_tip], trace[:-2, 0][before_tip], atol=0.7
            )
            self.assertTrue(0.75 < measured[-1] - trace[-3, 0] < 1.7)
            tip_y = trace[np.argmin(measured), 1]
            self.assertLessEqual(abs(tip_y - trace[np.argmin(trace[:, 0]), 1]), 2)
        # The opposite profile is held out. Its nose apex is a plateau,
        # so use the half-rise from the bridge, relative to the pupil.
        check = book["rigFit"]["nose"]["check"]
        x, y = np.array(check["profile"]).T
        offset = np.interp((x[0] + max(x)) / 2, x, y) - check["pupilY"]
        measured_offset = report["nose"]["halfRiseBelowEyePx"][-1]
        self.assertLess(abs(offset - measured_offset), 1.5)
        mouth = book["rigFit"]["mouth"]
        opened = replace(skin, p=skin.p + skin.morph[profile["restLip"]])
        trace = np.array(mouth["lowerProfile"])
        rows = (trace[:, 1] - side["origin"][1]) / scale
        measured = np.array(
            [
                side["origin"][0] - scale * cut[:, 2].max()
                for cut in sections(opened, rows)
            ]
        )
        np.testing.assert_allclose(
            measured - trace[:, 0], mouth["setbackPx"], atol=0.65
        )
        seam = boundaries["mouth"]
        corners = seam[0, [0, -1]]
        for key in ["happy", "laugh"]:
            # The old transferred smile grew forwards even at the corners.
            posed = skin.p + skin.morph[key]
            self.assertGreater(
                np.ptp(posed[corners, 0]), 1.4 * np.ptp(skin.p[corners, 0])
            )
            self.assertLess(skin.morph[key][corners, 2].max(), 0)
            self.assertLess(posed[seam, 2].max(), skin.p[seam, 2].max())
            # Look beyond the rim too, including the former bumps beside it.
            rows = np.arange(posed[seam, 1].min(), posed[seam, 1].max())
            depth = np.array(
                [c[:, 2].max() for c in sections(replace(skin, p=posed), rows)]
            )
            self.assertLess(depth.max(), profile["marks"]["nose"][2] - 2)
            self.assertLess(np.diff(depth).max(), 0.5)
        self.assertGreater(skin.morph["ou"][corners, 2].min(), 0)
        self.assertFalse(any(poses(skin, profile).values()))
        oral = bite(parts, profile)
        self.assertGreater(oral["cover"], 0)
        self.assertFalse(oral["hits"])
        # The upper arch can be seated higher without altering either arch.
        expected = teeth * report["mouthScale"]
        expected[: len(teeth) // 2, 1] -= report["smiles"]["upperArchLift"]
        np.testing.assert_allclose(
            np.diff(parts["Teeth"].p, axis=0), np.diff(expected, axis=0), atol=1e-10
        )
        wall = parts["Contact"]
        paired = sorted(loops(wall.f), key=lambda ids: -wall.p[ids, 2].mean())
        for name, edge in zip(("Skin", "Oral"), paired, strict=True):
            mesh = parts[name]
            result = bridge(mesh, lip_loop(mesh), wall, edge)
            self.assertTrue(result["bijective"])
            self.assertLess(result["maximum"], 1e-6)
            self.assertIn(rig["profile"]["restLip"], result["states"])
