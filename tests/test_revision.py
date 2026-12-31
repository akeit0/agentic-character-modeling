"""Positive and negative controls for a review of a whole assembly."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from character.balance import runs, separation, signed_seal
from character.base import ROOT
from character.fitting import seal_field
from character.revision import conclude, plan, save
from tools.foundation.face_checks import decode


class RevisionTest(unittest.TestCase):
    def test_visual_finding_requires_new_evidence_and_does_not_clear_other_checks(self):
        from character.revision import sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            glb = root / "model.glb"
            glb.write_bytes(b"first")
            note = {
                "area": "ears",
                "feature": "gap",
                "view": "ear",
                "observation": "extra edge",
                "check": "hide hair",
            }
            old = {"camera": {}, "source": "a", "body": "x", "hair": {}}
            save(root / "design.json", old)
            save(root / "findings.json", {"sha256": sha(glb), "items": [note]})
            folder = root / "next"
            folder.mkdir()
            save(folder / "preflight.json", {"items": [], "pending": []})
            plan(old, folder, glb)
            new = folder / "model.glb"
            new.write_bytes(b"next")
            (folder / "changes.png").touch()
            result = conclude(folder)
            self.assertIn(note, result["findings"])
            self.assertIn("whole.unseen", result["hold"])
            save(folder / "findings.json", {"sha256": sha(glb), "items": [note]})
            with self.assertRaisesRegex(ValueError, "another GLB"):
                conclude(folder)
            save(
                folder / "findings.json",
                {
                    "sha256": sha(new),
                    "items": [],
                    "resolved": [
                        {
                            "area": "ears",
                            "feature": "gap",
                            "view": "ear",
                            "evidence": "continuous edge",
                        }
                    ],
                },
            )
            result = conclude(folder)
            self.assertFalse(result["findings"])
            self.assertIn("export.unverified", result["hold"])

    def test_angle_and_history_do_not_mask_or_create_a_crossing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(
                root / "review-plan.json",
                dict(
                    baseline=None,
                    areas=[],
                    warnings=[],
                    unresolved=["hair / earlier"],
                    inherited=[],
                ),
            )
            save(
                root / "checks.json",
                dict(
                    errors=["folded surface"],
                    reviewFlags=[
                        "skin.sharper.laugh",
                        "hair / earlier",
                        "volume.check",
                    ],
                ),
            )
            result = conclude(root)
            self.assertIn("folded surface", result["hold"])
            self.assertEqual(result["diagnostics"], ["skin.sharper.laugh"])
            self.assertEqual(result["referenceReview"], ["volume.check"])
            self.assertEqual(result["earlierObservations"], ["hair / earlier"])

    def test_projection_overlap_is_not_contact(self):
        a = np.array([[0, 0, 0], [12, 0, 0], [2, 8, 0]], float)
        self.assertAlmostEqual(separation(a, a + [0, 0, 3.5]), 3.5)
        self.assertEqual(separation(a, a), 0.0)

    def test_negative_space_between_two_lines(self):
        np.testing.assert_array_equal(runs([1, 1, 0, 0, 1, 1]), [[0, 2], [4, 6]])
        np.testing.assert_array_equal(runs([0, 1, 1, 1, 1, 0]), [[1, 5]])

    def test_neutral_seal_preserves_a_real_smile_or_frown(self):
        from dataclasses import replace

        part = decode(ROOT / "assets/base/high.glb")[0]["Contact"]
        for offsets in ([1, 2], [0, 0], [-1, -2], [-1, 1]):
            q = part.p.copy()
            q[:, 1] += seal_field(part, offsets)(q[:, 0])
            np.testing.assert_allclose(
                signed_seal(replace(part, p=q)), offsets, atol=0.05
            )

    def test_changed_hair_keeps_the_ears_eyes_and_an_unrelated_unresolved_strap(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "test"
            folder.mkdir()
            save(folder / "preflight.json", {"items": [], "pending": ["motion"]})
            old = {"camera": {}, "source": "a", "body": "x", "hair": {}}
            save(base / "design.json", old)
            glb = base / "model.glb"
            glb.write_bytes(b"previous")
            design = {
                **old,
                "hair": {"style": "bob"},
                "frontReview": {
                    "observations": [
                        {
                            "state": "unresolved",
                            "area": "attachments",
                            "feature": "buckle",
                        }
                    ]
                },
            }
            check = plan(design, folder, glb)
            import json

            entry = json.loads((folder / "review-plan.json").read_bytes())
            self.assertTrue(
                {"eyes", "ears", "surface", "motion", "whole"}
                <= {t["area"] for t in entry["areas"]}
            )
            self.assertIn("attachments / buckle", check["unresolved"])
            self.assertNotIn("mouth", {item["area"] for item in entry["areas"]})
            save(folder / "checks.json", {"errors": []})
            result = conclude(folder)
            self.assertEqual(result["status"], "hold")
            self.assertIn("whole.unseen", result["hold"])
            self.assertIn("baseline.unverified", result["hold"])
            with self.assertRaisesRegex(ValueError, "registration"):
                plan({**design, "camera": {"chin": 700}}, folder, glb)
