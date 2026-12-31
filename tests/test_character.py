"""End-to-end tests need only the tracked fixtures and the two local runtimes."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from character.__main__ import build
from character.base import ROOT, portrait
from character.body import BODIES, attach, boundary
from character.check import validate
from character.hair import Meridian, grow, plant
from character.design import fit_tracks
from character.reference import extract
from character.wear import dress
from core.asset import Asset
from core.face.topology import restore, structure


class Character(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.src = ROOT / "examples/study/reference/head.png"
        self.opts = SimpleNamespace(
            crop=[0, 0, 627, 624],
            views=1,
            name="Transfer",
            body=BODIES[0],
            eyes=None,
            chin=None,
            back=None,
        )

    def test_single_image_recipe_replay(self):
        r = extract(self.src, self.tmp, self.opts)
        a, b = self.tmp / "one.glb", self.tmp / "two.glb"
        build(r, a, "compact")
        report = validate(a)
        self.assertEqual(len(report["folds"]), 144)
        self.assertEqual(report["neck"]["gapMm"], 0)
        self.assertEqual(report["errors"], [])
        build(
            json.loads((self.tmp / "recipe.json").read_text(encoding="utf8")),
            b,
            "compact",
        )
        self.assertEqual(a.read_bytes(), b.read_bytes())
        asset = Asset(a)
        self.assertNotIn("copyright", asset.doc["asset"])
        self.assertEqual(asset.doc["animations"][0]["name"], "Expressions")
        self.assertTrue(
            any(
                c["target"]["path"] == "weights"
                for c in asset.doc["animations"][0]["channels"]
            )
        )

    def test_view_roles(self):
        from character.__main__ import cameras

        views = cameras({"hair": {}})
        for k in ["low", "under", "teeth"]:
            self.assertGreater(views[k]["pitch"], 0)
        self.assertLess(views["crown"]["pitch"], 0)
        self.assertNotIn("speech", views["laugh"])
        self.assertEqual(views["flow"]["mode"], "hair")

    def test_body_and_wear(self):
        r = extract(self.src, self.tmp, self.opts)
        r["parts"] = [
            dict(
                id="Ribbon",
                joint="Chest",
                geometry=[
                    dict(
                        paint="iris",
                        path=[[-63, 536, 5], [0, 566, 5], [63, 536, 5]],
                        radius=[4, 2],
                        on=["Torso", [0, 0, 1]],
                    ),
                    dict(
                        paint="skin",
                        panel=[[540, -61, 61], [610, -73, 73]],
                        on=["Torso", [0, 0, -1]],
                    ),
                    dict(
                        paint="hair",
                        sections=[[-5, 26, 21], [0, 36, 26], [5, 26, 21]],
                        center=[0, 470, 15],
                    ),
                    dict(paint="iris", radii=[10, 10, 10], center=[0, 454, 51]),
                ],
            )
        ]
        for n in BODIES:
            with self.subTest(body=n):
                r["body"] = n
                model, rig = portrait(r, "compact")
                body = attach(model, rig, r)
                dress(model, r)
                rim, b = rig["profile"]["body"]["join"]
                self.assertEqual(len(boundary(body.f)), len(b))
                np.testing.assert_array_equal(model.meshes["Skin"].p[rim], body.p[b])
                np.testing.assert_array_equal(
                    model.meshes["Skin"].normal()[rim], body.normal()[b]
                )
                for name in ["Ribbon"]:
                    m = model.meshes[name]
                    m.quads = restore(m.f[: m.pairs * 2])
                    s = structure(m)
                    self.assertEqual(
                        (s["foldedQuads"], s["invalidEdges"], s["openEdges"]), (0, 0, 0)
                    )

    def plan(self):
        return json.loads(
            (ROOT / "examples/recipes/stage.json").read_text(encoding="utf8")
        )

    def test_root_to_edge(self):
        for quality in ("compact", "high"):
            r = self.plan()
            model, rig = portrait(r, quality)
            r["hair"]["locks"][2] = ["hairline", 185, [180, 192]]
            plant(model, rig, r["hair"])
            self.assertNotIn("Cap", model.meshes)
            for name, roots in rig["profile"]["roots"].items():
                mesh = model.meshes[name]
                mesh.quads = restore(mesh.f[: 2 * mesh.pairs])
                m = structure(mesh)
                self.assertEqual(m["components"], len(roots))
                for k in [
                    "openEdges",
                    "invalidEdges",
                    "foldedQuads",
                    "zeroArea",
                    "pinches",
                ]:
                    self.assertEqual(m[k], 0, (name, k))
                for root in roots:
                    tips = root["tips"]
                    self.assertEqual(len(root["junctions"]), max(len(tips) - 1, 0))
                    self.assertEqual(len(set(t["pole"] for t in tips)), len(tips))
                    for j, v in enumerate(root["junctions"]):
                        adj = (
                            mesh.f[(mesh.f == v + root["start"]).any(1)] - root["start"]
                        )
                        ends = tips[j]["rows"][0][-1], tips[j + 1]["rows"][0][0]
                        self.assertNotEqual(*ends)
                        for e in ends:
                            self.assertIn(e, adj)

    def test_direct_tip_and_order(self):
        h = self.plan()["hair"]
        h["aim"] = [
            dict(root=2, tip=0, x=-14, view="front"),
            dict(root=7, tip=1, x=32, view="back"),
        ]
        fit_tracks(h, {})
        head = Meridian(h)
        for i, j, x in [(2, 0, -14), (7, 1, -32)]:
            m, r = grow(head, i, h["locks"][i], np.ones(3), False)
            self.assertAlmostEqual(m.p[r["tips"][j]["pole"], 0], x)
        self.assertTrue(
            (np.diff(head.tracks(np.linspace(0, 700, 100)), axis=1) > 0).all()
        )
        h["tracks"][1][3] = h["tracks"][1][2]
        with self.assertRaisesRegex(ValueError, "Crossed"):
            Meridian(h)

    def test_reuse_camera_and_reject_stale_sources(self):
        self.opts.design = ROOT / "examples/study/design.json"
        self.opts.crop = None
        r = extract(self.src, self.tmp, self.opts)
        self.assertEqual(self.opts.crop, [0, 0, 627, 624])
        self.assertTrue((self.tmp / "edit.html").is_file())
        self.assertGreater(len(r["proportions"]["jaw"]), 3)
        self.opts.crop = [0, 0, 610, 600]
        with self.assertRaisesRegex(ValueError, "calibration"):
            extract(self.src, self.tmp, self.opts)
        self.opts.crop = None
        d = json.loads(self.opts.design.read_text(encoding="utf8"))
        d["source"] = "mismatch"
        self.opts.design = self.tmp / "stale.json"
        self.opts.design.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "another source"):
            extract(self.src, self.tmp, self.opts)

    def test_analysis_never_uses_oblique(self):
        portrait = Image.open(self.src).crop(self.opts.crop)
        self.opts.crop = None
        self.opts.views = 4
        results = []
        for k in [0, 1]:
            sheet = Image.new("RGB", (627 * 4, 624), ["black", "white"][k])
            for i in (0, 2):
                sheet.paste(portrait, (627 * i, 0))
            p = self.tmp / f"sheet{k}.png"
            sheet.save(p)
            results.append(extract(p, self.tmp, self.opts))
        self.assertEqual(results[0], results[1])

    def test_no_face_stops(self):
        path = self.tmp / "blank.png"
        Image.new("RGB", (627, 624), "white").save(path)
        with self.assertRaisesRegex(ValueError, "--eyes"):
            extract(path, self.tmp, self.opts)
