import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from jsonschema import Draft202012Validator

import vision_cpa as v


class Checks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(v, "_request", side_effect=AssertionError("CPA forbidden")))
        self.enterContext(patch.object(v.local, "recognize", side_effect=AssertionError("OCR disabled")))

    def invoke(self, imgs, checks, mode="local"):
        paths = []
        for i, im in enumerate(imgs):
            paths.append(str(self.root / f"{i}.png"))
            im.save(paths[-1])
        args = dict(mode=mode, input_images=paths, ocr="off", checks=checks)
        reply = v.handle(dict(id=1, method="tools/call", params=dict(name="analyze_image", arguments=args)))
        r = reply["result"]["structuredContent"]
        self.assertFalse(r["cpa_called"])
        self.assertEqual(json.loads(reply["result"]["content"][0]["text"]), r)
        return r

    def ok(self, imgs, *checks):
        r = self.invoke(imgs, list(checks))
        self.assertEqual(r["status"], "ok", r)
        return r["result"]["checks"]

    def test_hash(self):
        Draft202012Validator.check_schema(v.TOOL["inputSchema"])
        a = Image.new("RGB", (8, 8), "black")
        a.putpixel((0, 0), (255, 255, 255))
        b = Image.new("RGBA", a.size)
        r = self.invoke([a, b, a], [{"op": "ahash"}])
        meta = r["input_images"]
        self.assertEqual(meta[0]["ahash"], "8000000000000000")
        self.assertEqual(meta[1]["ahash"], "ffffffffffffffff")
        self.assertEqual(meta[1]["hamming_to_previous"], 63)
        self.assertEqual([p["hamming"] for p in r["result"]["checks"][0]["pairs"]], [63, 0, 63])
        self.assertEqual(meta[0]["source_mode"], "RGB")
        self.assertEqual(meta[1]["channels"], list("RGBA"))

    def test_rgba_hidden_and_alpha(self):
        a = Image.new("RGBA", (6, 4))
        b = a.crop((1, 1, 3, 3))
        c = b.copy()
        c.putpixel((0, 0), (1, 2, 3, 0))
        c.putpixel((0, 1), (0, 0, 0, 1))
        yes, no = self.ok([a, b, c], *[dict(op="crop", image=0, roi=[1, 1, 2, 2], compare=i) for i in (1, 2)])
        self.assertTrue(yes["rgba_equal"])
        self.assertFalse(no["rgba_equal"])
        self.assertEqual(no["changed_pixels"], 2)
        self.assertEqual(no["channel_mismatches"], dict.fromkeys("RGBA", 1))

    def test_diff_roi(self):
        a = Image.new("RGB", (8, 8))
        b = a.copy()
        mask = Image.new("L", a.size)
        for x in range(5):
            b.putpixel((x, 2), (x, 0, 0))
            if x < 4:
                mask.putpixel((x, 2), 255)
        opts = dict(op="diff", image=0, compare=1, mask=2, threshold=3, roi=[2, 2, 4, 2])
        diff, inv = self.ok([a, b, mask], opts, dict(opts, invert_mask=True))
        self.assertEqual(diff["bbox"], [3, 2, 1, 1])
        self.assertEqual(diff["changed_ratio"], 0.5)
        self.assertEqual(inv["bbox"], [4, 2, 1, 1])

    def test_mask_sets_global_geometry_and_expression(self):
        a = Image.new("L", (6, 4))
        b, c = a.copy(), a.copy()
        for xy in [(0, 0), (1, 1), (2, 1), (4, 2)]:
            a.putpixel(xy, 12)
        b.putpixel((2, 1), 12)
        c.putpixel((4, 1), 12)
        opts = dict(op="mask_sets", operands=[dict(image=i) for i in (0, 1, 2, 0)],
                    threshold=12, roi=[1, 1, 4, 2], expression=[0, 1, "subtract", 2, 3, "or", "and"])
        row, = self.ok([a, b, c], opts)
        self.assertEqual(row["masks"][0]["centroid"], [7/3, 4/3])
        self.assertEqual(row["masks"][2]["exclusive_pixels"], 1)
        self.assertEqual(row["pairs"][0]["left_ratio"], 1/3)
        self.assertEqual(row["pairs"][1]["intersection_pixels"], 0)
        self.assertEqual([row[k]["pixels"] for k in ("intersection", "union", "result")], [0, 4, 2])
        self.assertEqual(row["union"]["halves"], [2, 2])

    def test_contrast_denominator_and_boundaries(self):
        off = Image.new("L", (4, 1), 100)
        on = off.copy()
        on.putdata([112, 88, 111, 112])
        opts = dict(op="contrast", image=0, compare=1, operands=[dict(image=0, compare=1)])
        row, empty, clipped = self.ok([on, off], opts, dict(opts, threshold=13), dict(opts, roi=[1, 0, 3, 1]))
        self.assertEqual([row[k] for k in ("selected_pixels", "support_pixels", "bright_pixels", "dark_pixels")],
                         [4, 3, 2, 1])
        self.assertEqual(row["edges"], {"right": 1, "down": 0})
        self.assertEqual((empty["selected_pixels"], empty["support_pixels"]), (4, 0))
        self.assertEqual(clipped["new_contrast_edges"], 0)

    def test_scene_texture_erosion_and_highpass_boundary(self):
        blank = Image.new("RGB", (7, 8))
        scene = Image.new("RGB", blank.size, (12, 0, 0))
        scene.putpixel((3, 4), (24, 0, 0))
        scene.putpixel((3, 3), (23, 0, 0))
        opts = dict(op="scene_texture", image=0, compare=1)
        row, empty = self.ok([scene, blank], opts, dict(opts, threshold=13))
        self.assertEqual(row["support_pixels"], 56)
        self.assertEqual(row["inner_pixels"], 12)
        self.assertEqual(row["textured_bands"], [0, 0, 1, 0])
        self.assertEqual(empty["inner_pixels"], 0)

    def test_new_checks_reject_invalid_inputs(self):
        a = Image.new("RGBA", (5, 5))
        opts = dict(op="mask_sets", operands=[dict(image=0)])
        bad = [dict(opts, expression=t) for t in (["and"], [0, 0], [1], [True], [0, "__import__"])]
        bad.extend([dict(opts, roi=[1, 1, 5, 4]), dict(op="contrast", image=0, compare=1),
                    dict(op="scene_texture", image=0, compare=1, roi=[0, 0, 1, 1]),
                    dict(op="object_metrics", image=0), dict(op="flatness", image=0, threshold=-1),
                    dict(op="silhouette", image=0, alpha_min=256), dict(op="distribution", image=0, before=1)])
        result = self.invoke([a, a.resize((3, 3))], bad)
        self.assertEqual([c["status"] for c in result["checks"]], ["error"] * len(bad))

    def test_visible(self):
        a = Image.new("RGBA", (10, 8))
        a.paste("red", (2, 2, 8, 6))
        cover = Image.new("RGBA", a.size)
        cover.paste("black", (4, 0, 6, 8))
        row, = self.ok([a, cover], dict(op="visibility", image=0, occluder=1))
        self.assertEqual(row["occluded_pixels"], 8)
        self.assertEqual(row["visible_pixels"], 16)
        self.assertEqual(row["contour_count"], 2)
        self.assertEqual(row["boundary_pixels"], 16)
        self.assertFalse(row["touches_roi_edge"])

    def test_timed(self):
        a = Image.new("RGB", (4, 4))
        b = Image.new("RGB", (4, 4), "white")
        opts = dict(op="motion", frames=[0, 1, 0, 0, 1])
        row, fixed = self.ok([a, b], dict(opts, timestamps=[0, .2, .5, 1, 1.1]), dict(opts, fps=10))
        self.assertEqual(len(row["runs"]), 2)
        self.assertAlmostEqual(row["active_seconds"], .6)
        self.assertEqual(row["longest_run_seconds"], .5)
        self.assertAlmostEqual(fixed["active_seconds"], .3)
        self.assertIsNone(row["transitions"][2]["bbox"])

    def test_ink_and_texture(self):
        clean = Image.new("RGB", (6, 4), "white")
        paper = clean.copy()
        paper.paste((245, 245, 245), (0, 0, 4, 4))
        normal = paper.copy()
        normal.paste("white", (0, 0, 2, 4))
        ink, texture = self.ok([normal, clean, paper], dict(op="ink", image=0, no_ink=1, paper=2, clean=1),
                               dict(op="texture", image=2))
        self.assertEqual([ink[k] for k in ("visible_pixels", "covered_pixels", "paper_pixels")], [8, 8, 16])
        self.assertEqual(ink["paper_texture"]["highpass_rms"], 0)
        self.assertGreater(texture["highpass_rms"], 0)

    def test_fail_closed(self):
        a = Image.new("RGB", (5, 5))
        bad = [dict(op="unknown"), dict(op="diff", image=0, compare=1, threshold=0),
               dict(op="diff", image=0, compare=1, mask=0), dict(op="crop", image=0, roi=[0, 0, 6, 4]),
               dict(op="motion", frames=[0, 1]), dict(op="motion", frames=[0, 1], timestamps=[1, 1]),
               dict(op="visibility", image=0, occluder=1), dict(op="colors", image=3)]
        r = self.invoke([a, a], bad + [{"op": "ahash"}])
        self.assertEqual(r["error"]["code"], "check_failed")
        self.assertEqual([c["status"] for c in r["checks"]], ["error"]*len(bad)+["ok"])
        self.assertEqual(self.invoke([a], bad, "full")["error"]["code"], "invalid_options")

    def test_colors(self):
        a = Image.new("RGBA", (5, 1))
        a.putdata([(255, 0, 0, 255), (255, 0, 0, 255), (0, 255, 255, 255),
                   (0, 0, 255, 0), (60, 60, 60, 255)])
        before = Image.new("RGB", a.size, "white")
        before.putpixel((0, 0), (150, 0, 0))
        opts = dict(op="colors", image=0, palette=["red", "cyan", "blue", "#fe0000"], tolerance=1)
        raw, fx = self.ok([a, before], opts, dict(opts, before=1, threshold=30))
        self.assertEqual(raw["distinct_rgb"], 3)
        self.assertEqual(raw["rgb_median"], [157.5, 30.0, 30.0])
        self.assertEqual(raw["sampled_distinct_rgb"], 4)
        self.assertEqual(raw["high_saturation_rgb"], 2)
        self.assertEqual(raw["palette_pixels"]["#fe0000"], 2)
        self.assertEqual(raw["hues"], {"red": 2, "cyan": 1, "blue": 0})
        self.assertEqual(fx["hues"]["red"], 1)
        self.assertEqual(fx["before_rgb_median"], [255.0, 255.0, 255.0])
        self.assertGreater(raw["max_hue_separation_degrees"], 150)
        self.assertEqual(fx["chromatic_pixels"], 2)

    def test_alpha_selection_and_palette(self):
        a = Image.new("RGBA", (3, 1))
        a.putdata([(255, 0, 0, 255), (0, 255, 0, 128), (0, 0, 255, 80)])
        opts = dict(op="colors", image=0, mask=0, mask_channel="alpha", mask_min=128,
                    palette=["#ff0000", "#00ff00", "#0000ff"])
        row, = self.ok([a], opts)
        self.assertEqual(row["selected_pixels"], 2)
        self.assertEqual(row["palette_pixels"]["#0000ff"], 0)
        self.assertAlmostEqual(row["max_hue_separation_degrees"], 120)

    def test_mismatched_motion_grid(self):
        r = self.invoke([Image.new("RGB", (4, 4)), Image.new("RGB", (5, 5))],
                        [dict(op="motion", frames=[0, 1], roi=[0, 0, 2, 2], fps=24)])
        self.assertEqual(r["checks"][0]["error"], "Input dimensions differ")

    def test_empty_colors(self):
        a = Image.new("RGBA", (4, 4))
        row, = self.ok([a], dict(op="colors", image=0))
        self.assertEqual(row["distinct_rgb"], 0)
        self.assertIsNone(row["rgb_median"])
        self.assertEqual(row["visible_pixels"], 0)
        self.assertIsNone(row["mean_saturation"])
