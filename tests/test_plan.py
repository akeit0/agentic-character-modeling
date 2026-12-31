"""Reference registration must not use the outline it is meant to score."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from core.plan import ear_guide, inspect, paired
from core.reference import calibrate, settings


class PlanningTest(unittest.TestCase):
    def setUp(self):
        self.page = {
            "marks": {
                "pupilL": {"front": [240, 180], "side": [620, 180]},
                "pupilR": {"front": [120, 180]},
                "nose": {"front": [180, 220], "side": [560, 222]},
                "chin": {"front": [180, 318], "side": [590, 318]},
            },
            "views": {
                "front": {"role": "fit"},
                "side": {"role": "fit"},
                "angle": {
                    "role": "check",
                    "points": {
                        "pupilR": [350, 180],
                        "pupilL": [446, 180],
                        "nose": [362, 222],
                        "chin": [387, 317],
                    },
                },
            },
            "features": {"jaw": {"pixels": [[180, 318], [220, 300]]}},
        }

    def test_scale_and_angle_without_chin(self):
        def pose(x):
            page = deepcopy(self.page)
            page["views"]["angle"]["points"]["chin"][0] = x
            calibrate(page)
            self.assertEqual(page["features"]["jaw"]["window"], [[0, 418], [40, 400]])
            oblique = page["views"]["angle"]
            return oblique["scale"], oblique["yaw"]

        np.testing.assert_allclose(pose(387), [1, np.degrees(np.arctan2(3, 4))])
        self.assertEqual(pose(387), pose(417))

    def test_signed_projection(self):
        row = paired([40, 10], [10, 5], [[38, 11], [26, 8]], -np.degrees(np.arctan2(3, 4)))
        np.testing.assert_allclose(row["difference"], [[0, 0], [0, 3]])

    def test_multiple_problems_returned_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "test"
            root.mkdir()
            data = {**self.page, "sheet": "missing.png", "normalize": True}
            data["features"]["eye"] = {
                "upper": [[1, 2], [4, 5]],
                "lower": [[1, 2], [4, 5]],
                "inner": [1, 2],
                "outer": [5, 6],
            }
            (root / "views.json").write_text(json.dumps(data), encoding="utf8")
            errors = inspect(root, head_only=True)["errors"]
            self.assertTrue(
                {"missing.png", "character.json", "features/eye/outer", "features/eye/pigment"}
                <= errors.keys()
            )
            self.assertNotIn("features/eye/inner", errors)

    def test_local_material_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            color = [15, 21, 34]
            (root / "paint.json").write_text(json.dumps({"eye": {"liner": color}}), encoding="utf8")
            layer = settings(root, "paint")["eye"]
            self.assertEqual(layer["liner"], color)
            self.assertIn("roll", layer)

    def test_partial_ear_rows(self):
        guide = {"contour": [[5, 2], [10, 12], [6, 22]], "rows": [[12, 3, 6, 8, 10]]}
        ear_guide(guide)
        for row in [[12], [12, 3, 6, 8], [12, 3, 6, 4, 10]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                ear_guide({**guide, "rows": [row]})

    def test_incomplete_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {**self.page, "sheet": "missing.png", "normalize": True}
            (root / "views.json").write_text(json.dumps(data), encoding="utf8")
            errors = inspect(root, head_only=False)["errors"]
            self.assertTrue(
                {"features/eye/upper", "features/eye/inner", "views/side/ear", "clothing.json"}
                <= errors.keys()
            )
