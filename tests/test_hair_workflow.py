"""Reusable drawing-to-hair inputs, independent of a particular character."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from character.hair_map_check import sample_rail
from character.hair_workflow import ROOT, init, mapped_plan, prepare
from character.mapped_locks import bank_order, guide, stations
from character.mapped_review import references
from character.mass_flow import SAMPLE_KEYS, sample_edges
from tools.foundation.sheet_review import pose_camera


class Workflow(unittest.TestCase):
    def test_new_drawing_mask_and_measurements_in_uncropped_pixels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "drawing.png"
            Image.new("RGB", (32, 32)).save(image)
            source = root / "hair-map.json"
            init(image, source, [3, 7, 20, 18])
            with self.assertRaises(FileExistsError):
                init(image, source)
            with self.assertRaisesRegex(ValueError, "Trace"):
                prepare("map", source, root / "missing")
            data = json.loads(source.read_bytes())
            data["groups"] = {"wave": ["wave", "#556677", "temple"]}
            data["views"][0].update(
                edges={"a": "M5 8 L5 20 L16 20", "b": "M5 8 L16 8 L16 20"},
                faces={"wave": "a -b"},
                masks=["M8 7 L10 7 L10 20 L8 20 Z"],
            )
            source.write_text(json.dumps(data))
            folder = root / "map"
            prepare("map", source, folder)
            spans = json.loads((folder / "front-spans.json").read_bytes())
            self.assertEqual(spans["wave"]["rows"][0], [8, 5, 8, 10, 16])
            self.assertTrue((folder / "index.html").is_file())
            self.assertFalse(list(root.rglob("*.glb")))
            with self.assertRaisesRegex(ValueError, "front drawing"):
                prepare("map", source, root / "other", source)

    def test_two_edges_directly_drive_turning_stations(self):
        edges = {"a": "M2 2 L2 14", "b": "M7 12 L2 14", "c": "M6 2 Q5 12 7 12"}
        item = {"rails": ["a -b", "c"], "depths": [[6, 6], [7, 8], [7, 7], [4, 4], [3]]}
        rows = stations(item, edges)
        self.assertGreater(rows[-2][1], rows[-1][1])
        self.assertEqual(rows[-1], [7, 12, 3])
        grid = guide(item, edges, {"origin": [1, 1], "scale": 1}, {"step": 1})
        np.testing.assert_allclose(grid[-1, 0], [6, 11, 3])
        with self.assertRaisesRegex(ValueError, "Gap"):
            sample_rail(edges, "a b", 4)
        with self.assertRaisesRegex(ValueError, "visible"):
            sample_rail({"~a": edges["a"]}, "~a", 4)
        with self.assertRaisesRegex(ValueError, "meet"):
            stations(dict(item, rails=["a", "c"]), edges)

    def test_parent_order_and_unsafe_slot(self):
        child = {"parent": "root", "fork": [0, 0.7]}
        banks = {"child": child, "root": {}}
        self.assertEqual([k for k, _ in bank_order(banks)], ["root", "child"])
        with self.assertRaisesRegex(ValueError, "cycle"):
            list(bank_order(dict(banks, root={"parent": "child", "fork": [0, 1]})))
        book = {"views": {"front": {"role": "fit"}}}
        item = {
            "rails": ["a", "b"],
            "depths": [[1, 2], [2, 2], [1]],
            "slot": "Skin",
            "region": "front",
        }
        view = {
            "faces": {"front": "a -b"},
            "edges": {"a": "M1 1 L2 3", "b": "M3 1 L2 3"},
        }
        with self.assertRaisesRegex(ValueError, "slot"):
            mapped_plan({"banks": {"lock": item}}, view, book)

    def test_custom_contours_do_not_override_observations(self):
        names = {k: "own" + k for k in SAMPLE_KEYS}
        view = {"edges": {n: "M1 9 L1 1" for n in names.values()}}
        spec = {"sampleEdges": names, "sampleCounts": dict.fromkeys(SAMPLE_KEYS, 3)}
        selected = sample_edges(spec, view)
        self.assertEqual(selected["arcL"], [1, 1, 1, 5, 1, 9])
        view["samples"] = {"ownarcL": [2, 1, 2, 4]}
        with self.assertRaisesRegex(ValueError, "replace"):
            sample_edges(spec, view)
        del spec["sampleCounts"]["arcL"]
        self.assertEqual(sample_edges(spec, view)["arcL"], [2, 1, 2, 4])
        with self.assertRaisesRegex(ValueError, "distinct"):
            sample_edges(dict(spec, sampleEdges=dict(names, arcR="ownarcL")), view)

    def test_front_camera_lookup_without_baker_view_names(self):
        front = {"crop": [3, 4, 12, 15], "scale": 1, "origin": [3, 4], "yaw": 0}
        other = dict(front, yaw=-25)
        book = {"views": {"look": other, "front": front}}
        cams = {"ref0": pose_camera(other), "ref1": pose_camera(front)}
        self.assertEqual([v["old"] for v in references(book, cams)], ["ref1", "ref0"])
        with self.assertRaisesRegex(ValueError, "front camera"):
            references(book, {"ref0": cams["ref0"]})

    def test_held_angle_is_not_a_substitute_for_a_different_original(self):
        front = {"crop": [0, 0, 10, 12], "scale": 1, "origin": [0, 0], "yaw": 0}
        angle = dict(front, role="contour", yaw=-34)
        held = dict(front, role="check", yaw=31)
        book = {
            "views": {"front": front, "angle": angle},
            "support": {"views": {"angle": held}},
        }
        refs = references(book, {"ref0": pose_camera(front), "ref1": pose_camera(held)})
        self.assertEqual(
            [(r["old"], r["support"], r["camera"]["yaw"]) for r in refs],
            [("ref0", False, 0), (None, False, -34), ("ref1", True, 31)],
        )

    def test_legacy_chains_to_their_own_front_drawings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            baker = prepare(
                "mapped", ROOT / "examples/baker/mapped-locks.json", root / "b"
            )
            opal = prepare("locks", ROOT / "models/opal/sections.json", root / "o")
            self.assertNotEqual(baker["frontSHA256"], opal["frontSHA256"])
            self.assertEqual(baker["audit"]["regions"], 24)
            self.assertEqual(
                (opal["parents"], opal["locks"], opal["usedSamples"]), (10, 41, 53)
            )
            self.assertFalse(list(root.rglob("*.glb")))
