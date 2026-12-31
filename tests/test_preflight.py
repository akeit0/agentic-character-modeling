"""Source-first review must stay independent from mesh availability."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.foundation.preflight import CATALOG, record


class ReviewTest(unittest.TestCase):
    def test_catalog_has_counterexamples_and_origins(self):
        rules = json.loads(CATALOG.read_bytes())
        self.assertTrue(
            {"base", "body", "surface", "eyes", "hair", "mouth", "front", "attachments"}
            <= {r["id"] for r in rules}
        )
        for r in rules:
            for field in ("area", "history", "measure", "verify", "control", "source"):
                self.assertTrue(r[field].strip())

    def test_a_missing_feature_is_not_a_negative_observation(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out)
            args = path, "source", {"crop": [0, 0, 10, 20]}, [10, 20], {}
            result = record(*args)
            self.assertIn("eyes", result["pending"])
            review = json.loads((path / "front-review.json").read_bytes())
            feature = dict(
                area="eyes",
                feature="branch",
                state="unresolved",
                points=[[5, 8]],
                reason="No matching geometry",
            )
            review["observations"].append(feature)
            self.assertIn("eyes", record(*args, review)["pending"])
            feature["state"] = "observed"
            with self.assertRaisesRegex(ValueError, "target"):
                record(*args, review)
            feature["target"] = "left ink"
            self.assertNotIn("eyes", record(*args, review)["pending"])
            self.assertEqual(record(*args, review)["visualReview"], "pending")
            feature["points"] = [[10, 8]]
            with self.assertRaisesRegex(ValueError, "outside"):
                record(*args, review)
            review["camera"] = {}
            with self.assertRaisesRegex(ValueError, "camera"):
                record(*args, review)

    def test_new_risk_overrides_existing_observation(self):
        with tempfile.TemporaryDirectory() as out:
            review = dict(
                source="s",
                camera={},
                size=[15, 20],
                observations=[
                    dict(
                        area="base",
                        state="inferred",
                        feature="depth",
                        reason="No profile",
                    )
                ],
            )
            result = record(
                Path(out),
                "s",
                {},
                [15, 20],
                {"base": ["changed"]},
                review,
                head_only=True,
            )
            self.assertIn("base", result["pending"])
            self.assertNotIn("body", result["pending"])
