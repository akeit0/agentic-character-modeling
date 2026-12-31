"""Regressions on actual material stations, independent of private drawings."""

import unittest
from pathlib import Path

import numpy as np

from character.articulation import Mouth
from tools.foundation.face_checks import decode
from tools.foundation.motion_review import inspect
from tools.foundation.motion_support import IncompatibleSeat, seat_arch

ROOT = Path(__file__).resolve().parents[1]


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.m, self.g = decode(ROOT / "assets/base/high.glb")
        self.motion = Mouth(self.m, self.g)

    def test_connected_mouth_can_still_protrude(self):
        # The archived source itself is the counterexample. Keep it immutable.
        prior = inspect(self.m, self.g)
        self.assertEqual(prior["errors"], [])
        self.assertIn("spread.forward.happy", prior["review"])
        skin = self.m["Skin"]
        neutral = skin.p.copy()
        lower = self.m["Teeth"].p[len(self.m["Teeth"].p) // 2 :].copy()
        self.motion.construct(self.m, self.g)
        state = inspect(self.m, self.g)
        self.assertEqual(state["errors"] + state["review"], [])
        np.testing.assert_array_equal(neutral, skin.p)
        np.testing.assert_array_equal(lower, self.m["Teeth"].p[len(lower) :])
        for k in ("happy", "laugh"):
            before, after = [r["states"][k] for r in (prior, state)]
            self.assertLess(after["peakForward"], before["peakForward"])
            self.assertLess(after["turnback"]["depth"], before["turnback"]["depth"])
        # No blanket prohibition on forward motion.
        self.assertAlmostEqual(
            state["states"]["ou"]["peakForward"], prior["states"]["ou"]["peakForward"]
        )

    def test_material_space_and_frame_changes(self):
        from copy import deepcopy

        from tools.foundation.motion_support import stretch_pose

        def solve(offset=0, tilt=0, push=0, jaw_back=0):
            meshes, g = deepcopy((self.m, self.g))
            skin, teeth, tongue = (meshes[k] for k in ("Skin", "Teeth", "Tongue"))
            for m in (skin, teeth, tongue):
                m.p = m.p + offset
            g["marks"]["mouth"] = (np.asarray(g["marks"]["mouth"]) + offset).tolist()
            skin.p[:, 2] += tilt * skin.p[:, 0]
            skin.morph["aa"][self.motion.lip, 2] += push
            teeth.morph["aa"][len(teeth.p) // 2 :, 2] -= jaw_back
            rest = skin.p.copy()
            stretch_pose(skin, tongue, teeth, "aa", self.motion.lip, g)
            np.testing.assert_array_equal(skin.p, rest)
            return skin.morph["aa"]

        original = solve()
        np.testing.assert_allclose(solve(offset=[3, 2, 5]), original, atol=1e-7)
        np.testing.assert_allclose(solve(push=20), original, atol=1e-7)
        self.assertGreater(np.max(abs(solve(tilt=0.15) - original)), 0.02)
        # Same frontal instruction, different jaw trajectory. The lower lip
        # should follow it, the upper one should not.
        from tools.foundation.motion_review import lip_arcs

        skin = self.m["Skin"]
        a, b = [
            arc[np.argmin(abs(skin.p[arc, 0]))]
            for arc in lip_arcs(skin, self.motion.lip)
        ]
        diff = solve(jaw_back=2) - original
        self.assertAlmostEqual(diff[a, 2], 0)
        self.assertLess(diff[b, 2], -1.9)

    def test_undriven_membrane_stays_at_rest(self):
        from tools.foundation.motion_support import skin_equilibrium

        skin = self.m["Skin"]
        i = self.motion.lip
        center = self.g["marks"]["mouth"]
        radius = np.ptp(skin.p[i, 0]) / 2
        mobile = (np.linalg.norm(skin.p - center, axis=1) < 2 * radius).astype(float)
        neutral = np.zeros_like(skin.p)
        corners = skin.p[i[[skin.p[i, 0].argmin(), skin.p[i, 0].argmax()]]]
        result, _ = skin_equilibrium(
            skin,
            i,
            neutral[i],
            neutral,
            neutral[:, 2],
            radius,
            mobile,
            corners,
            radius / 4,
        )
        np.testing.assert_allclose(result, 0, atol=1e-9)

    def test_opening_has_slip_and_distributed_stretch(self):
        before = inspect(self.m, self.g)
        self.motion.construct(self.m, self.g)
        report = inspect(self.m, self.g)
        for k in ("happy", "laugh", "aa", "ih", "ee", "surprised"):
            q = report["states"][k]
            self.assertLess(q["upper"]["maxForward"], 0)
            self.assertLess(q["lower"]["maxForward"], 0)
            self.assertLess(q["slipOverJaw"][2], 0)
            self.assertGreater(q["skinPatch"]["minNormalCos"], 0)
            self.assertGreater(q["lower"]["center"][1], 0)
        for k in ("happy", "laugh"):
            self.assertLess(
                report["states"][k]["lower"]["localRange"][1],
                before["states"][k]["lower"]["localRange"][1],
            )
        self.assertGreater(report["states"]["ou"]["upper"]["center"][2], 0)
        # Intact corners and incisor support do not prove a correct lip.
        s = self.m["Skin"]
        idx = self.motion.lip[np.argsort(abs(s.p[self.motion.lip, 0]))[5]]
        s.morph["happy"][idx, 2] = 1
        self.motion.bind(self.m)
        altered = inspect(self.m, self.g)
        self.assertIn("opening.rim.happy", altered["review"])
        self.assertLess(altered["seams"]["skin"]["maximum"], 1e-4)

    def test_profile_can_advance_while_skin_recedes(self):
        from types import SimpleNamespace

        from tools.foundation.motion_review import profile_witness

        # A receding sloped sheet shifts downward. The skin at this
        # screen row was higher and farther forward before the movement.
        rest = np.array([[0.0, 0.0, 4.0], [0.0, 4.0, 0.0], [1.0, 4.0, -2.0]])
        patch = SimpleNamespace(p=rest, f=np.array([[0, 1, 2]]))
        prior = profile_witness(patch, rest, 3.0)
        actual = profile_witness(patch, rest + [0.0, 2.0, -1.0], 3.0)
        self.assertGreater(actual["posed"][2], prior["posed"][2])
        np.testing.assert_allclose(actual["travel"], [0.0, 2.0, -1.0])

    def test_speech_seam_moves_even_if_endpoints_agree(self):
        w = self.m["Contact"]
        w.morph["ou"][self.motion.boundary[-2], 1] += 1
        self.assertIn("open seam / cavity", inspect(self.m, self.g)["errors"])
        self.motion.bind(self.m)
        self.assertFalse(inspect(self.m, self.g)["errors"])

    def test_wall_can_fold_even_with_both_seams_seated(self):
        from character.articulation import transport_wall

        m = self.m["Contact"]
        rows = self.motion.rows
        d = m.morph["laugh"]
        # Move only the first inner ring through the lip, not the cuts.
        d[rows[1], 2] += 16.0
        check = inspect(self.m, self.g)
        self.assertTrue(all(s["maximum"] < 1e-4 for s in check["seams"].values()))
        self.assertGreater(check["cells"]["Contact"]["folds"], 0)
        transport_wall(m, rows, ["laugh"])
        self.assertFalse(inspect(self.m, self.g)["cells"]["Contact"]["folds"])

    def test_lip_motion_cannot_acquire_orbital_changes(self):
        skin = self.m["Skin"]
        seam = self.motion.lip
        eye = np.argmin(np.linalg.norm(skin.p - self.g["marks"]["pupilL"], axis=1))
        rest = skin.p.copy()
        original = skin.morph["happy"].copy()
        self.motion.registration(skin)
        skin.morph["happy"][:, 1] += 2.0
        self.motion.isolate(skin)
        np.testing.assert_array_equal(skin.p, rest)
        np.testing.assert_allclose(skin.morph["happy"][seam], original[seam])
        self.assertAlmostEqual(skin.morph["happy"][eye, 1] - original[eye, 1], 2.0)

    def test_hair_preserves_outer_face_and_open_end(self):
        from character.hair_volume import Undercoat

        wall = object.__new__(Undercoat)
        wall.start, wall.full = 0, 100
        wall.spec = dict(share=0.8, maxDepth=50)
        wall.radius = np.full((541, 360), 100.0)
        p = np.zeros((3, 2, 2, 3))
        p[:, :, :, 1] = 200.0
        p[:, :, :, 2] = np.array([103, 140, 180])[:, None, None]
        src = p.copy()
        wall.shape(p, "back", np.array([[0.0], [0.5], [1.0]]), np.ones((3, 2)))
        np.testing.assert_array_equal(p[:, :, 0], src[:, :, 0])
        np.testing.assert_array_equal(p[[0, 2]], src[[0, 2]])
        self.assertTrue((p[1, :, 1, 2] < 140).all())
        self.assertTrue((p[1, :, 1, 2] > 105).all())

    def test_lip_retreat_cannot_certify_cheek_surface(self):
        # Raise a broad collar just outside the opening without modifying
        # any lip vertex, dental transform, or seam. Inspect the mixed pose.
        self.motion.construct(self.m, self.g)
        s = self.m["Skin"]
        g = self.g
        i = self.motion.lip
        before = inspect(self.m, g)
        lip = s.morph["laugh"][i].copy()
        mx, my, _ = g["marks"]["mouth"]
        r = np.ptp(s.p[i, 0]) / 2
        x, y, z = (s.p + s.morph["laugh"]).T
        w = np.exp(-(((abs(x - mx) / r - 1.9) / 0.4) ** 2 + ((y - my) / r) ** 2))
        w[i] = 0
        s.morph["laugh"][:, 2] += r * 0.4 * w * (z > 0)
        after = inspect(self.m, g)
        np.testing.assert_array_equal(s.morph["laugh"][i], lip)
        self.assertNotIn("opening.rim.laugh", after["review"])
        self.assertIn("spread.surface.laugh", after["review"])
        self.assertLess(after["seams"]["skin"]["maximum"], 1e-4)
        for j in (0, 1):
            a, b = [
                v["states"]["laugh"]["sections"]["sides"][j] for v in [before, after]
            ]
            self.assertGreater(b["peakTurn"], a["peakTurn"])
            self.assertGreater(b["cornerBand"], a["cornerBand"])

    def test_cheek_reaction_follows_its_own_side(self):
        from core.face.silhouette import Surface
        from tools.foundation.cheek_support import wrap_bands
        from tools.foundation.motion_review import lip_arcs

        s = self.m["Skin"]
        i = self.motion.lip
        mx = self.g["marks"]["mouth"][0]
        radius = np.ptp(s.p[i, 0]) / 2
        upper, lower = lip_arcs(s, i)
        arcs = tuple(
            np.array([np.flatnonzero(i == v)[0] for v in ids]) for ids in (upper, lower)
        )

        def evaluate():
            q = (s.p + s.morph["laugh"])[i].copy()
            q[:, 2] = s.p[i, 2]
            wrap_bands(s, i, q, arcs, mx, radius, Surface([s]))
            return q

        start = evaluate()
        # Different cheek, identical frontal instruction and neutral lips.
        s.p[:, 2] -= 2 * np.clip((s.p[:, 0] - mx) / radius - 1, 0, 1)
        end = evaluate()
        np.testing.assert_array_equal(start[:, :2], end[:, :2])
        np.testing.assert_allclose(start[start[:, 0] < mx], end[start[:, 0] < mx])
        self.assertLess(end[end[:, 0].argmax(), 2], start[start[:, 0].argmax(), 2])

    def test_skin_motion_is_not_an_old_jaw_plus_a_correction(self):
        from copy import deepcopy

        from tools.foundation.motion_support import stretch_pose

        def solve(noise):
            m, g = deepcopy((self.m, self.g))
            skin = m["Skin"]
            move = skin.morph["laugh"]
            xy = move[self.motion.lip, :2].copy()
            if noise:
                # Contaminate every old movement except authored frontal controls.
                move[:] = np.random.default_rng(82).normal(size=move.shape) * 6
                move[self.motion.lip, :2] = xy
            row = stretch_pose(
                skin, m["Tongue"], m["Teeth"], "laugh", self.motion.lip, g
            )
            return skin.morph["laugh"], row

        reference, r = solve(False)
        noisy, _ = solve(True)
        np.testing.assert_allclose(noisy, reference, atol=1e-8)
        self.assertLess(
            np.linalg.norm(np.subtract(r["chinTravel"], r["jawAtChin"])),
            0.1 * np.linalg.norm(r["jawAtChin"]),
        )

    def test_flesh_responds_to_volume_pressure_and_keeps_the_cut(self):
        from copy import deepcopy

        from tools.foundation.motion_support import stretch_pose

        def solve(bulk):
            m, g = deepcopy((self.m, self.g))
            g["flesh"] = {"bulk": bulk}
            skin = m["Skin"]
            report = stretch_pose(
                skin, m["Tongue"], m["Teeth"], "laugh", self.motion.lip, g
            )
            layer = report["layer"]
            self.assertGreater(layer["minThickness"], 0)
            self.assertEqual(
                set(layer["volume"]), {"upper", "lower", "mental", "cheekR", "cheekL"}
            )
            self.assertGreater(len(layer["columns"]), 0)
            return skin.morph["laugh"], np.linalg.norm(
                np.array(list(layer["volume"].values())) - 1
            )

        a, soft = solve(0.25)
        b, firm = solve(12)
        self.assertLess(firm, soft)
        self.assertGreater(abs(a[:, 2] - b[:, 2]).max(), 1e-4)
        np.testing.assert_allclose(
            a[self.motion.lip, :2], b[self.motion.lip, :2], atol=1e-8
        )
        with self.assertRaisesRegex(ValueError, "positive"):
            solve(-1)

    def test_key_order_does_not_change_geometry_or_dental_seat(self):
        from copy import deepcopy

        from tools.foundation.motion_support import articulate

        m, g = deepcopy((self.m, self.g))
        g["jaw"]["turns"] = dict(reversed(g["jaw"]["turns"].items()))
        a = articulate(self.m, self.g, self.motion.lip)
        b = articulate(m, g, self.motion.lip)
        for k in a["equilibrium"]:
            np.testing.assert_allclose(
                m["Skin"].morph[k], self.m["Skin"].morph[k], atol=1e-8
            )
        self.assertAlmostEqual(a["setback"], b["setback"])
        self.assertGreaterEqual(a["clearance"] + 1e-8, a["bevel"])
        self.assertGreater(a["overjet"], 0.0)

    def test_drawing_keeps_the_cut_and_separates_chin_and_lip(self):
        from copy import deepcopy

        from core.expressions import mix
        from core.face.ocular import displaced

        original, config = deepcopy((self.m, self.g))
        neutral = original["Skin"].p.copy()
        self.motion.construct(original, config)
        self.g["jawActing"] = dict(follow=0.32, speech=0.4)
        self.motion.construct(self.m, self.g)
        np.testing.assert_array_equal(self.m["Skin"].p, neutral)
        report = inspect(self.m, self.g)
        self.assertEqual(report["errors"], [])
        for key in ("happy", "laugh", "aa", "ih", "ee", "surprised"):
            a = original["Skin"].morph[key][self.motion.lip]
            b = self.m["Skin"].morph[key][self.motion.lip]
            np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-6)
            self.assertLess((b - a)[:, 2].min(), 0)
            row = report["states"][key]
            command = self.g["oralSupport"]["equilibrium"][key]["acting"]
            self.assertEqual(
                command["follow"], 0.4 if key in self.g["speech"] else 0.32
            )
            for measure in ("lipSetback", "baseBurial", "exposed"):
                self.assertGreater(row["incisorSeat"][measure], 0)
            if key in ("happy", "laugh"):
                chin = row["mandible"]
                self.assertLess(0, chin["travel"][1])
                self.assertLess(chin["travel"][1], row["lower"]["center"][1])
                self.assertFalse(chin["drawn"]["review"])
        np.testing.assert_array_equal(
            original["Skin"].morph["ou"], self.m["Skin"].morph["ou"]
        )
        teeth = self.m["Teeth"]
        upper, lower = np.split(teeth.p, 2)
        for level in (0.25, 0.5, 0.75, 1.0):
            w = mix(self.g, {"laugh": level}, {"aa": 1 - level}, [0, 0], 0)
            fixed, turned = np.split(displaced(teeth, w)[0], 2)
            np.testing.assert_array_equal(upper, fixed)

            def spans(points):
                return np.linalg.norm(
                    points - np.roll(points, len(points) // 3, axis=0), axis=1
                )

            np.testing.assert_allclose(spans(turned), spans(lower), atol=1e-5)

    def test_floating_crown_and_rigid_chin_are_visible_with_correct_aperture(self):
        self.g["jawActing"] = {}
        self.motion.construct(self.m, self.g)
        skin, teeth = self.m["Skin"], self.m["Teeth"]
        cut = skin.morph["laugh"][self.motion.lip].copy()
        state = self.g["oralSupport"]["equilibrium"]["laugh"]
        h = np.argmin(np.linalg.norm(skin.p - state["chinRest"], axis=1))
        skin.morph["laugh"][h, 1:] = state["oralAtChin"]
        n = len(teeth.p) // 2
        teeth.morph["laugh"][n:, 1] -= 2 * state["acting"]["incisor"]["crown"]
        report = inspect(self.m, self.g)
        np.testing.assert_array_equal(skin.morph["laugh"][self.motion.lip], cut)
        self.assertIn("opening.drawnChin.laugh", report["review"])
        self.assertIn("opening.floating.laugh", report["review"])

    def test_enamel_uses_shared_palette_and_preserves_gum(self):
        from tools.foundation.jaw_acting import JawActing

        t = self.m["Teeth"]
        n = len(t.p) // 2
        for flat in (True, False):
            t.rgb = np.full_like(t.p, 170.0)
            t.rgb[n:] = [189, 113, 99]
            if not flat:
                t.rgb[0] = [120, 45, 42]
            JawActing().paint(t)
            np.testing.assert_array_equal(t.rgb[:n], t.rgb[n:])
            np.testing.assert_array_equal(t.rgb[1], [255, 251, 248])
            if not flat:
                np.testing.assert_array_equal(t.rgb[0], [120, 45, 42])
        with self.assertRaises(ValueError):
            JawActing(exposure=1)
        with self.assertRaises(ValueError):
            JawActing(follow=-0.1)

    def test_lower_arch_rechecks_pose_mixtures_and_exported_colour(self):
        from tools.foundation.face_checks import bite, face_errors

        teeth = self.m["Teeth"]
        teeth.rgb = np.full_like(teeth.p, 160.0)
        self.g["jawActing"] = {}
        self.motion.construct(self.m, self.g)
        # Change only the lower part after the solver, as an export error would.
        teeth.rgb[len(teeth.rgb) // 2 :] = [210, 175, 152]
        result = bite(self.m, self.g)
        seat = result["lowerSeat"]
        self.assertGreater(result["poses"], len(self.g["jaw"]["turns"]))
        self.assertTrue(all(v["mm"] > 0 for v in seat["minimum"].values()))
        self.assertFalse(seat["paletteMatched"])
        errors = face_errors(dict(folds={}, eyes={}, bite=result))
        self.assertIn("Missing or inconsistent enamel colours", errors)

    def test_detached_chin_cannot_hide_behind_a_correct_cut(self):
        self.motion.construct(self.m, self.g)
        s = self.m["Skin"]
        rim = s.morph["laugh"][self.motion.lip].copy()
        m = np.asarray(self.g["marks"]["mouth"])
        r = 0.5 * np.ptp(s.p[self.motion.lip, 0])
        x, y, z = ((s.p - m) / r).T
        cap = (
            np.clip((y - 1.0) / 1.1, 0, 1)
            * np.exp(-0.5 * (x / 1.25) ** 2)
            * np.clip(z + 4.0, 0, 1)
        )
        s.morph["laugh"] *= 1 - cap[:, None]
        np.testing.assert_array_equal(rim, s.morph["laugh"][self.motion.lip])
        record = inspect(self.m, self.g)
        self.assertIn("opening.mandible.laugh", record["review"])

    def test_upper_is_a_stroke_not_three_points(self):
        from tools.foundation.jaw_acting import lift_path, measured_upper

        u = np.linspace(-1, 1, 33)
        rest = np.c_[u * 8, 0 * u, -2 * u**2]
        upper = np.arange(len(u))
        edge = np.c_[u * 10, 3 * u**2, -2 * u**2]
        thin = np.c_[u, u**2]
        broad = np.c_[u, 0.1 * u**2 + 0.9 * u**4]

        def solve(samples, count=33, front=-6.0):
            idx = np.linspace(0, len(u) - 1, count, dtype=int)
            points = edge[idx].copy()
            plan = (np.array([1.5]), np.array([front]))
            report = lift_path(
                rest[idx],
                points,
                upper[:count],
                np.array([0.01, 0.01]),
                [0, 0, 0],
                1.0,
                plan,
                samples,
            )
            self.assertTrue(np.all(np.diff(points[:, 1], n=2) > -1e-8))
            np.testing.assert_allclose(points[[0, -1]], edge[[0, -1]])
            return points[:, 1], report

        a, prior = solve(thin)
        b, _ = solve(broad)
        # Same peak, corners and width. The remainder of the drawing
        # must affect the solved middle. Its absolute pixels must not.
        self.assertAlmostEqual(prior["guide"][16][1], 0.0)
        self.assertGreater(a[16], b[16])
        self.assertGreater(b[16], 0.0)
        np.testing.assert_allclose(solve(2 * thin + [72, 103])[0], a, atol=1e-7)
        np.testing.assert_allclose(a[::2], solve(thin, 17)[0], atol=0.03)
        self.assertEqual(solve(None)[1]["source"], "registered")
        constrained, r = solve(thin, front=-0.8)
        self.assertGreater(r["crownRows"], 0)
        self.assertGreater(constrained[16], a[16])
        for bad in [thin[:3], thin[::-1], thin * [1, -1]]:
            with self.assertRaises(ValueError):
                measured_upper(edge, bad)

    def test_upper_error_uses_horizontal_position_not_vertex_number(self):
        from tools.foundation.smile_trace import compare_strokes

        a = np.array([[-1.0, 1.0], [0, 0], [1.0, 1.0]])
        b = np.array([[-1.0, 1.0], [-0.75, 0.75], [0, 0], [0.9, 0.9], [1.0, 1.0]])
        checked = compare_strokes(dict(guide=a, posed=b[::-1], offset=b + [0, 1]), 0.56)
        self.assertAlmostEqual(checked["posed"]["rmsMm"], 0.0)
        self.assertAlmostEqual(checked["offset"]["rmsMm"], 0.56)
        with self.assertRaisesRegex(ValueError, "folds"):
            compare_strokes(dict(guide=a, posed=b[[0, 2, 1, 3, 4]]), 0.56)

    def test_upper_trace_has_to_be_visible_at_every_station(self):
        from tools.foundation.smile_trace import trace

        gray = np.full((20, 15), 230.0)
        gray[10, :] = 130.0
        xy = trace(gray, [1, 13, 4, 14], 20)
        np.testing.assert_array_equal(xy[:, 1], 10.0)
        gray[10, 5] = 230.0
        with self.assertRaisesRegex(ValueError, "x=.+5"):
            trace(gray, [1, 13, 4, 14], 20)

    def test_expressive_guide_reaches_the_exported_rim(self):
        from copy import deepcopy

        u = np.linspace(-1, 1, 31)
        cols = []
        for a in (0.12, 0.90):
            parts, rig = deepcopy((self.m, self.g))
            line = np.c_[u, (1 - a) * u**2 + a * u**4]
            rig["jawActing"] = dict(upper=dict(happy=line.tolist()))
            Mouth(parts, rig).construct(parts, rig)
            guide = rig["oralSupport"]["equilibrium"]
            self.assertEqual(guide["happy"]["acting"]["upper"]["source"], "trace")
            self.assertEqual(guide["laugh"]["acting"]["upper"]["source"], "registered")
            np.testing.assert_array_equal(parts["Skin"].p, self.m["Skin"].p)
            state = inspect(parts, rig)
            self.assertIn("upperTrace", state["states"]["happy"])
            self.assertNotIn("upperTrace", state["states"]["laugh"])
            cols.append(parts["Skin"].morph["happy"][self.motion.lip, 1])
        self.assertGreater(np.ptp(cols[1] - cols[0]), 0.01)

    def test_commissure_responds_to_a_hinge_not_a_translation(self):
        from types import SimpleNamespace

        from tools.foundation.cheek_support import commissures

        ring = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        material = SimpleNamespace(gap=1.0, thickness=np.ones(len(ring)))
        moment = commissures(ring, np.arange(len(ring)), material)
        self.assertEqual(moment.shape, (2, 4))
        np.testing.assert_allclose(moment @ (2 * ring[:, 1] + 1.0), 0.0, atol=1e-10)
        self.assertGreater(np.linalg.norm(moment @ [1.0, 0.0, 2.0, 0.0]), 0.0)
        ring[0, 1] = 0.0
        # At a level cut the sagittal slope is undefined. Don't weld it.
        self.assertEqual(
            commissures(ring, np.arange(len(ring)), material).shape, (0, 4)
        )

    def test_comparison_uses_the_same_skin_when_the_peak_moves(self):
        from tools.foundation.motion_review import compare_opening

        baseline = ROOT / "assets/base/high.glb"
        record = inspect(self.m, self.g)
        skin = self.m["Skin"]
        equal = compare_opening(baseline, skin, self.g, record["states"])
        self.assertEqual(equal["review"], [])
        mask = self.motion.lip
        old = equal["tissue"]["aa"]["before"]["material"]
        other = next(i for i in mask if i != old)
        skin.morph["aa"][other, 2] += 100.0
        change = compare_opening(baseline, skin, self.g, record["states"])
        self.assertIn("opening.moreForward.aa", change["review"])
        a = change["tissue"]["aa"]
        self.assertEqual(a["after"]["material"], other)
        np.testing.assert_allclose(a["oldPointNowMm"], a["before"]["movementMm"])
        skin.p[0, 0] += 1.0
        self.assertFalse(
            compare_opening(baseline, skin, self.g, record["states"])["comparable"]
        )

    def test_broader_turn_cannot_be_traded_for_a_local_gain(self):
        from tools.foundation.motion_review import profile_change

        def level(span, a, b):
            return dict(
                spanOverRadius=span,
                decreasing=dict(degrees=a, atY=1),
                increasing=dict(degrees=b, atY=2),
            )

        old = [level(0.05, -52, 32), level(0.2, -27, 28)]
        new = [level(0.05, -9, 31), level(0.2, -25, 47)]
        result = profile_change(old, new)
        self.assertEqual([x["sharper"] for x in result], [False, True])
        self.assertEqual(result[0]["before"]["atY"], 1)
        self.assertEqual(result[0]["after"]["atY"], 2)
        self.assertFalse(any(x["sharper"] for x in profile_change(old, old)))
        with self.assertRaises(ValueError):
            profile_change(old, new[::-1])

    def test_profile_can_turn_back_without_a_reversed_face(self):
        from types import SimpleNamespace

        from tools.foundation.motion_review import profile_turns

        # Two inclined strips meet along a valley. Every triangle faces
        # forward. The viewer still sees a sharp change of tangent.
        p = np.array([[x, y, 2 * abs(y)] for y in [-2, 0, 2] for x in [-1, 1]], float)
        f = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])

        def angle():
            turns = profile_turns(SimpleNamespace(p=p, f=f), np.zeros(3), 1.0)
            return min(v["increasing"]["degrees"] for v in turns)

        self.assertGreater(angle(), 90)
        p[:, 2] = 2 * p[:, 1]
        self.assertAlmostEqual(angle(), 0, places=4)

    def test_narrow_side_of_a_smile_limits_the_rigid_dental_seat(self):
        s, t = self.m["Skin"], self.m["Teeth"]
        mid = self.g["marks"]["mouth"][0]
        ids = self.motion.lip
        x = s.p[ids, 0] - mid
        # A good mean half width can hide a missing pad on one side.
        gap = self.g["marks"]["mouth"][2] - t.p[: len(t.p) // 2, 2].max()
        s.p[ids, 0] = mid + x * np.where(x > 0, 0.95 * gap / (0.34 * x.max()), 1.0)
        self.assertGreater(0.34 * np.ptp(s.p[ids, 0]) / 2, gap)
        with self.assertRaises(IncompatibleSeat):
            seat_arch(s, t, self.g, ids)

    def test_no_cheek_compensation_on_infeasible_bite(self):
        s, t = self.m["Skin"], self.m["Teeth"]
        t.p[: len(t.p) // 2, 2] += 35
        s.morph["happy"][:, 2] -= 45
        prior = s.morph["happy"].copy()
        before = t.p.copy()
        with self.assertRaises(IncompatibleSeat):
            seat_arch(s, t, self.g, self.motion.lip)
        np.testing.assert_array_equal(prior, s.morph["happy"])
        np.testing.assert_array_equal(before, t.p)
