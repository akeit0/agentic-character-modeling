"""Shared reference boundaries must survive tracing, reversal and display."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from character.hair_map import compile_view, outline
from character.hair_map_check import audit, crossings, polyline


class HairMap(unittest.TestCase):
    def test_crossing_is_distinct_from_a_shared_tip(self):
        paths = {"a": polyline("M0 0 L4 4"), "b": polyline("M0 4 L4 0")}
        self.assertEqual(len(crossings(paths)), 1)
        paths["b"] = polyline("M4 4 Q6 3 8 0")
        self.assertEqual(crossings(paths), [])

    def test_baker_front_keeps_visible_regions_separate(self):
        source = Path(__file__).resolve().parents[1] / "examples/baker/hair-map.json"
        data = json.loads(source.read_bytes())
        front = next(v for v in data["views"] if v["id"] == "front")
        report = audit(front)
        self.assertFalse(report["crossings"])
        self.assertEqual(report["overlappingPixels"], 0)
        self.assertGreaterEqual(report["samples"], 93)
        self.assertLess(report["worstPxEdgeXY"][0], 2.0)
        self.assertIn("-upper", front["faces"]["sweep"].split())
        self.assertIn("upper", front["faces"]["coreTip"].split())
        with TemporaryDirectory() as d:
            for view in data["views"]:
                compile_view(view, data["groups"], Path(d))

    def test_reverse_edge_preserves_bezier_handles(self):
        edges = {"edge": "M0 0 C1 2 3 4 5 6 Q7 8 9 10", "next": "M0 0 L9 10"}
        self.assertEqual(
            outline(edges, "next -edge"), "M0 0 L9 10 Q7 8 5 6 C3 4 1 2 0 0 Z"
        )
        with self.assertRaisesRegex(ValueError, "Gap"):
            outline(edges, "next edge")

    def test_open_branch_has_no_stroke_on_the_fill_closure(self):
        view = {
            "box": [0, 0, 20, 20],
            "file": "source.png",
            "id": "eye",
            "name": "Horizontal",
            "note": "",
            "edges": {
                "_start": "M2 2 L5 2",
                "flow": "M5 2 Q5 7 8 10",
                "tip": "M2 2 Q2 9 8 10",
                "side": "M2 2 L12 2 L8 10",
            },
            "faces": {"short": "_start flow -tip", "long": "side -flow -_start"},
            "fadeFrom": {"short": ["long", 2, 6]},
        }
        groups = {"long": ["Preauricular", "#639", ""], "short": ["Cheek", "#f60", ""]}
        with TemporaryDirectory() as d:
            svg = ET.fromstring(compile_view(view, groups, Path(d))["svg"])
        self.assertEqual(
            {p.get("data-edge") for p in svg.findall(".//*[@data-edge]")},
            {"flow", "tip", "side"},
        )
        self.assertEqual(
            [s.get("stop-color") for s in svg.findall(".//{*}stop")], ["#639", "#f60"]
        )
        self.assertEqual(svg.find(".//*[@id='short']").get("fill"), "url(#fade-short)")

    def test_hidden_stroke_does_not_cut_a_visible_region(self):
        v = {
            "box": [0, 0, 12, 12],
            "file": "drawing.png",
            "id": "profile",
            "name": "Horizontal",
            "note": "",
            "edges": {
                "line": "M0 0 L10 10",
                "~join": "M10 10 L0 10",
                "_band": "M0 10 L0 0",
            },
            "faces": {"long": "line ~join _band"},
            "hidden": ["M0 1 L2 6"],
            "samples": {"line": [2, 2]},
        }
        with TemporaryDirectory() as d:
            groups = {"long": ["Long lock", "#d9f", ""]}
            svg = ET.fromstring(compile_view(v, groups, Path(d))["svg"])
            self.assertEqual(
                svg.find(".//*[@id='long']/{*}path").get("d"),
                "M0 0 L10 10 L0 10 L0 0 Z",
            )
            self.assertEqual(len(svg.find(".//*[@id='lines']")), 1)
            self.assertEqual(len(svg.find(".//*[@id='uncertain']")), 1)
            self.assertEqual(svg.find(".//*[@id='hidden']").get("display"), "none")
            v["samples"] = {"~join": [3, 10]}
            with self.assertRaisesRegex(ValueError, "visible edge"):
                compile_view(v, groups, Path(d))
