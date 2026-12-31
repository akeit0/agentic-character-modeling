"""Actor-space contracts, independent of renderer and GLB vertex counts."""

import unittest
from dataclasses import replace

import numpy as np

from tools.foundation.oral_atlas import estimate_turn
from tools.foundation.oral_mechanics import (
    Gesture,
    Rest,
    depth_profile,
    lower_drive,
    opening_angle,
    plan,
    rotation,
    stroke,
    travel_limit,
)


def frame():
    y = np.linspace(-0.81, -0.32, 17)
    return Rest(
        chin=np.array([2.72, -1.61]),
        joint=np.array([-3.2, -6.1]),
        lower=np.array([0.16, -0.53]),
        lower_root=np.array([0.56, -0.69]),
        crown=np.c_[y, np.full_like(y, -0.25)],
        corner=np.array([[-1.0, 0.08, -0.44], [1.0, 0.08, -0.44]]),
        malar=np.array([[-5.0, -2.2, -3.0], [5.0, -2.2, -3.0]]),
        cheek_slope=np.array([0.17, 0.17]),
        gap=0.25,
        lower_gap=0.51,
        bevel=0.038,
    )


def laugh():
    return Gesture(1.5, 0.68, 1.3, 0.30, 0.2, 0.41, 0.15, 0.065, True, 1.87)


class Anatomy(unittest.TestCase):
    def test_crown_contact_uses_intersections_and_both_branches(self):
        from tools.foundation.flesh import crown_support

        band = np.arange(3)
        points = np.array([[-1.0, 1.0, -0.4], [0.0, 0.0, -0.1], [1.0, 1.0, -0.4]])
        sample = (np.array([0.25, 1.5]), np.array([-0.13, 0]), band)
        rows, overlap = crown_support(points, band, sample)
        np.testing.assert_allclose(-rows, [[0.25, 0], [0.75, 0.75], [0, 0.25]])
        np.testing.assert_allclose(overlap, [0.045, 0.045])
        with self.assertRaisesRegex(ValueError, "Crown conflicts"):
            crown_support(points, np.array([0]), sample)

    def test_broad_smile_with_sealed_ends_fails_even_at_weak_effort(self):
        from tools.foundation.motion_review import (
            central_slit,
            frontal_aperture,
            open_to_corners,
        )

        top = np.array([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
        full = top.copy()
        full[1, 1] = 1
        final = frontal_aperture(top, full)
        for effort in (0.01, 0.33, 1):
            low = np.array(
                [[-1.0, 0, 0], [-0.83, 0, 0], [0, effort, 0], [0.76, 0, 0], [1, 0, 0]]
            )
            row = frontal_aperture(top[::-1], low)
            # Width and area alone both missed the failure in the old clip.
            self.assertIsNone(central_slit(final, [dict(strength=effort, frontal=row)]))
            self.assertFalse(open_to_corners(row))
            np.testing.assert_allclose(row["contactWidths"], [0.17, 0.24])
            low[[1, 3], 2] = -0.02
            hidden = frontal_aperture(top, low)
            self.assertFalse(open_to_corners(hidden))
            self.assertEqual(hidden["contactWidths"], [0.0, 0.0])
            low[[1, 3], 1] = effort * 0.1
            self.assertTrue(open_to_corners(frontal_aperture(top, low)))
        self.assertIsNone(frontal_aperture(top, top)["contactWidths"])

    def test_open_space_is_not_a_tissue_fold(self):
        from tools.foundation.motion_review import peak_turns, strip_turns

        class Section:
            crease = False

            def hit(self, x, y):
                assert np.all(abs(y) >= 0.02)
                return np.where(
                    y < 0,
                    0.1 - abs(y),
                    -0.55 + (abs(y - 0.52) * 2 if self.crease else 0.0),
                )

        face = Section()

        def measure():
            return strip_turns(
                np.array([[0.0, -0.02, 0.08], [0.0, 0.02, face.hit(0.0, 0.02)]]),
                np.array([[0.0, -1.0], [0.0, 1.0]]),
                ["upper", "lower"],
                1.0,
                face,
            )

        # Nearly closed mouth with large difference in depth between lips.
        self.assertLess(max(peak_turns(measure())), 1e-8)
        face.crease = True
        rows = measure()
        self.assertGreater(min(peak_turns(rows)), 90.0)
        self.assertEqual(rows[0]["increasing"]["strip"], "lower")

    def test_upper_skin_cannot_be_supported_by_a_cut_through_the_lower_lip(self):
        from types import SimpleNamespace

        from tools.foundation.cheek_support import sleeve_turns

        # Top only rises .1 above corners. The horizontal section one
        # thickness below it meets the opposite lip on both sides.
        points = np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, -0.1, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 1.5, 0.0],
                [1.0, 1.5, 0.0],
                [-1.0, -0.7, 0.0],
                [1.0, -0.7, 0.0],
            ]
        )
        faces = np.array([[3, 4, 5], [1, 6, 7]])
        tissue = SimpleNamespace(gap=0.25, thickness=np.full(len(points), 0.25))
        op = sleeve_turns(points, faces, np.arange(4), tissue)
        self.assertEqual(op.shape, (2, 8))
        self.assertFalse(set(op.indices).intersection({1, 6, 7}))
        self.assertIn(3, op.indices)

    def test_front_review_rejects_a_short_slit_at_unchanged_corner_width_and_peak(self):
        from tools.foundation.motion_review import central_slit, frontal_aperture

        # Mismatched abscissas on the two lips. Integrate in projection.
        top = np.array([[-1.0, 0], [0.0, 0], [1.0, 0]])

        def opening(span, height):
            low = np.array([[-1, 0], [-span, 0], [0, height], [span, 0], [1, 0]])
            return frontal_aperture(top, low)

        full = opening(0.96, 1.0)
        broad = opening(0.88, 0.33)
        slit = opening(0.32, 0.33)
        self.assertEqual(broad["cornerWidth"], slit["cornerWidth"])
        self.assertEqual(broad["peakHeight"], slit["peakHeight"])
        self.assertAlmostEqual(broad["areaFraction"], 0.44)
        self.assertAlmostEqual(broad["quarterSpan"], 0.66)
        self.assertIsNone(central_slit(full, [dict(strength=0.33, frontal=broad)]))
        self.assertEqual(central_slit(full, [dict(strength=0.33, frontal=slit)]), 0.33)
        self.assertIsNone(
            central_slit(opening(0.48, 0.5), [dict(strength=0.66, frontal=slit)])
        )
        flipped = frontal_aperture(top[::-1], np.array([[-1, 0], [0, 1], [1, 0]]))
        self.assertAlmostEqual(flipped["quarterSpan"], 0.75)
        self.assertEqual(opening(0.5, 0.0)["quarterSpan"], 0.0)

    def test_archived_release_times(self):
        from tools.foundation.smile_path import intervals

        cuts = intervals({"late": 0.7, "early": 0.1}, subdivisions=16)
        self.assertEqual(len(cuts), 47)
        np.testing.assert_allclose(
            [cuts[15], cuts[16], cuts[31], cuts[32]],
            [0.1, 0.1 + 0.6 / 16, 0.7, 0.7 + 0.3 / 16],
        )
        with self.assertRaises(ValueError):
            intervals({"a": 0.5, "b": 0.5})

    def test_path_factors_out_the_shared_morph_only_once(self):
        from tools.foundation.smile_path import intervals, sample_path

        profile = {
            "jaw": {"turns": {"a": 0, "b": 0, "speech": 0}},
            "lipPaths": {
                "a": {"q": 0.25, "e": 0.75, "h": 0.5},
                "b": {"Q": 0.25, "H": 0.5, "E": 0.75},
            },
        }
        for t in intervals(profile["lipPaths"]["a"]):
            w = dict(a=t)
            sample_path(profile, w)
            # Compare the factored GLB representation with interpolation
            # between absolute static solves. They must be identical.
            points = [0.0, -1.0, -4.0, -3.0, -2.0]
            result = t * points[-1] + sum(
                w.get(k, 0) * (points[i] - points[-1] * i / 4)
                for i, k in enumerate(["q", "h", "e"], 1)
            )
            self.assertAlmostEqual(
                result, np.interp(t, np.linspace(0, 1, len(points)), points)
            )
        for w in [
            dict(a=1.0),
            dict(a=0.6, speech=0.4),
            dict(a=0.1, b=0.9),
            dict(speech=1),
        ]:
            original = w.copy()
            sample_path(profile, w)
            self.assertEqual(w, original)
        w = dict(a=0.125, b=0.375)
        sample_path(profile, w)
        self.assertEqual(w, dict(a=0.125, b=0.375, h=0.25, H=0.75))

    def test_archived_clip_and_slider_agree(self):
        from tools.foundation.smile_path import sample_path

        rig = {
            "jaw": {"turns": {"happy": 0, "aa": 0}},
            "lipPaths": {"happy": {"h1": 0.18, "h2": 0.52, "h3": 0.87}},
        }
        performance = dict(
            happy=np.array([0.0, 0.25, 0.5, 0.75, 1.0, 0.5]),
            aa=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5]),
        )
        sample_path(rig, performance)
        for i, t in enumerate(performance["happy"]):
            manual = dict(happy=t, aa=performance["aa"][i])
            sample_path(rig, manual)
            for name in rig["lipPaths"]["happy"]:
                self.assertAlmostEqual(manual.get(name, 0), performance[name][i])

    def test_small_and_broad_smiles_keep_only_shared_corners_from_rest(self):
        from types import SimpleNamespace

        from tools.foundation.motion_review import frontal_aperture, open_to_corners
        from tools.foundation.oral_bind import ribbon

        x = np.array([-1.0, -0.92, -0.64, -0.28, 0.0, 0.22, 0.52, 0.87, 1.0])
        neutral = np.c_[x, 0.08 * x**2, -0.44 * x**2]
        points = np.vstack((neutral, neutral[-2:0:-1]))
        top = np.arange(len(x))
        bottom = np.r_[top[-1], np.arange(len(x), len(points)), 0]
        skin = SimpleNamespace(p=points, morph={"happy": np.zeros_like(points)})
        a = frame()
        small = replace(
            laugh(),
            width=1.17,
            lift=0.23,
            drop=0.26,
            rise=-0.08,
            show=0,
            chin=0.1,
            registered_arch=False,
        )
        for e in (small, laugh()):
            _, plans, _ = plan(a, {"happy": e}, {})
            edge, _ = ribbon(
                skin,
                np.arange(len(points)),
                (top, bottom),
                np.zeros(3),
                1.0,
                "happy",
                plans["happy"],
                e,
                False,
                a,
            )
            for strength in (0.01, 0.125, 0.33, 0.75, 1.0):
                posed = points + strength * (edge - points)
                row = frontal_aperture(posed[top], posed[bottom])
                self.assertTrue(open_to_corners(row))
                self.assertEqual(row["contactWidths"], [0.0, 0.0])

    def test_support_belongs_to_one_actor(self):
        a = frame()
        with self.assertRaises(ValueError):
            a.registered({"joint": [-2.5, -5.0]})
        with self.assertRaises(ValueError):
            a.registered({"source": "invalid", "symphysis": [4.0, 0.0]})
        b = a.registered(
            {"source": "own sections", "joint": [-2.5, -5.0], "symphysis": [1.5, -1.1]}
        )
        self.assertFalse(np.allclose(a.mental, b.mental))
        self.assertNotEqual(travel_limit(a), travel_limit(b))
        np.testing.assert_allclose(a.joint, [-3.2, -6.1])

    def test_own_joint_and_soft_chin(self):
        a = frame()
        b = replace(a, joint=np.array([-2.7, -4.3]))
        self.assertGreater(travel_limit(a), travel_limit(b))
        with self.assertRaisesRegex(ValueError, "joint arc"):
            opening_angle(b, travel_limit(b) + 0.1, np.zeros(2))
        pts = []
        for actor in [a, b]:
            tooth, deep, angle, _shift, rigid = lower_drive(actor, laugh(), 0.91, 0.07)
            self.assertAlmostEqual(tooth[0] - actor.lower[0], 0.91)
            self.assertNotAlmostEqual(rigid[0], laugh().chin)
            self.assertAlmostEqual(
                np.linalg.norm(tooth - deep),
                np.linalg.norm(actor.lower - (actor.chin + actor.lower_root) / 2),
            )
            pts.append(angle)
        self.assertNotAlmostEqual(*pts)

    def test_recover_native_turn_and_detect_nonrigid_teeth(self):
        p = np.array(
            [[1.0, 2.0, 1.0], [-1.0, 2.0, 1.0], [0.0, 0.0, 2.0], [0.3, 1.0, 2.0]]
        )
        z = frame().joint
        q = p.copy()
        q[:, 1:] = (p[:, 1:] - z) @ rotation(0.16) + z + [0.1, 0.35]
        angle, shift, error = estimate_turn(p, q, z)
        self.assertAlmostEqual(angle, 0.16)
        np.testing.assert_allclose(shift, [0.1, 0.35])
        self.assertLess(error, 1.0e-10)
        q[-1, 0] += 0.2
        self.assertGreater(estimate_turn(p, q, z)[2], 0.1)

    def test_raised_corners_keep_the_sign(self):
        x = np.linspace(-1.0, 1.0, 25)
        for sign in (-1, 1):
            ratio, power = stroke(np.c_[x, sign * (x**2 + 0.5 * x**4)])
            self.assertAlmostEqual(ratio, sign * 0.75)
            self.assertAlmostEqual(power, 1 / 3)
        with self.assertRaises(ValueError):
            stroke([[0.0, 0.0], [1.0, 1.0]])

    def test_common_arch_is_order_independent(self):
        e = laugh()
        quiet = replace(
            e, width=1.17, lift=0.23, drop=0.26, rise=-0.08, show=0.0, chin=0.1
        )
        a = frame()
        seat, s, _ = plan(a, dict(quiet=quiet, laugh=e), {})
        reverse, t, _ = plan(a, dict(laugh=e, quiet=quiet), {})
        np.testing.assert_allclose(seat, reverse)
        np.testing.assert_allclose(s["laugh"], t["laugh"])
        self.assertLess(s["quiet"][2], 0)
        self.assertLess(s["quiet"][1] + a.crown[:, 0].max() - seat[0], 0)
        self.assertGreater(s["laugh"][2], 0)
        self.assertLess(a.gap + seat[1] + a.bevel, a.lower_gap)
        self.assertGreaterEqual(
            s["laugh"][1] + a.crown[:, 0].max() - seat[0], a.bevel - 1.0e-6
        )

    def test_continuous_corner_and_chin_slope(self):
        h = 1.0e-6
        args = (0.6, 0.3, 1.15, 0.12, 0.5, 0.91, 0.15)

        def f(v):
            return depth_profile(v, *args)

        def g(v):
            return depth_profile(v, *args, True, end=0.8)

        self.assertAlmostEqual(f(1), g(0))
        self.assertAlmostEqual(
            (f(1) - f(1 - h)) / (0.3 * h), (g(h) - g(0)) / (1.45 * h), places=4
        )
        self.assertAlmostEqual((g(1) - g(1 - h)) / (1.45 * h), 0.8, places=4)

    def test_no_unmeasured_default_mouth(self):
        a = frame()
        with self.assertRaises(ValueError):
            plan(a, {}, {})
        with self.assertRaises(ValueError):
            plan(a, {"laugh": replace(laugh(), width=0)}, {})
        with self.assertRaises(ValueError):
            plan(replace(a, lower_gap=0.25), {"laugh": laugh()}, {})
        # A voiced-only solve does not require a smiling tooth display.
        seat, _, _ = plan(a, {"speech": replace(laugh(), spread=False)}, {})
        np.testing.assert_allclose(seat, 0, atol=1.0e-6)
