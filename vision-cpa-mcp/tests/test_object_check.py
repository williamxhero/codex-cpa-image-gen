import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import vision_cpa as vision


CHECK = dict(op="object_metrics", image=0, hidden=1, frozen=2, no_fx=3,
             no_shape=4, no_color=5, neutral=6)


class ObjectCheck(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(vision, "_request", side_effect=AssertionError("CPA forbidden")))
        self.enterContext(patch.object(vision.local, "recognize", side_effect=AssertionError("OCR disabled")))

    def invoke(self, images, *checks):
        paths = [self.root / f"{i}.png" for i in range(len(images))]
        for image, path in zip(images, paths):
            image.save(path)
        args = dict(mode="local", ocr="off", input_images=list(map(str, paths)), checks=list(checks))
        response = vision.handle(dict(id=1, method="tools/call",
                                      params=dict(name="analyze_image", arguments=args)))["result"]
        receipt = response["structuredContent"]
        self.assertFalse(receipt["cpa_called"])
        self.assertEqual(json.loads(response["content"][0]["text"]), receipt)
        self.assertEqual([item["sha256"] for item in receipt["input_images"]],
                         [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])
        return receipt

    def ok(self, images, **overrides):
        check = dict(CHECK, **overrides)
        receipt = self.invoke(images, check)
        self.assertEqual(receipt["status"], "ok", receipt)
        row, = receipt["result"]["checks"]
        self.assertEqual((row["index"], row["status"], row["request"], row["algorithm"]),
                         (0, "ok", check, "object-metrics-v1"))
        return row

    def test_support_overlap_near_effect_and_translated_outline(self):
        neutral = Image.new("RGB", (40, 40))
        body, frozen, hidden, plain, flat = (neutral.copy() for _ in range(5))
        body.paste((90, 0, 0), (10, 10, 15, 15))
        frozen.paste((90, 0, 0), (11, 10, 16, 15))
        hidden.paste((90, 0, 0), (13, 10, 15, 15))
        plain.paste((0, 0, 90), (10, 10, 15, 15))
        flat.paste((90, 0, 0), (10, 10, 17, 13))
        normal = body.copy()
        normal.putpixel((24, 11), (45, 0, 0))
        normal.putpixel((25, 11), (45, 0, 0))
        normal.putpixel((24, 12), (44, 0, 0))
        row = self.ok([normal, hidden, frozen, body, frozen, plain, neutral])
        expected = dict(body_pixels=25, visible_body_pixels=15, inner_pixels=9,
                        frozen_body_pixels=25, motion_support_xor_pixels=10, motion_body_pixels=5,
                        motion_inner_pixels=0, forward_displaced_edge_pixels=0, reverse_displaced_edge_pixels=0,
                        effect_pixels=2, near_effect_pixels=1, body_contour_area=16.0,
                        no_shape_body_pixels=25, no_shape_contour_area=16.0, color_support_pixels=9,
                        color_chroma_pixels=9, color_background_direction_pixels=9, color_range_pixels=9,
                        color_pixels=9)
        self.assertEqual({key: row[key] for key in expected}, expected)
        self.assertAlmostEqual(row["shape_distance"], 0, places=12)
        reshaped = self.ok([normal, hidden, frozen, body, flat, plain, neutral])
        self.assertEqual(reshaped["no_shape_contour_area"], 12.0)
        self.assertTrue(math.isfinite(reshaped["shape_distance"]))
        self.assertGreater(reshaped["shape_distance"], .035)

    def test_bidirectional_edge_displacement_and_tolerance(self):
        neutral = Image.new("RGB", (32, 16))

        def striped(start):
            frame = neutral.copy()
            frame.paste((64,) * 3, (5, 0, 28, 16))
            frame.paste((255,) * 3, (start, 0, start + 3, 16))
            return frame

        body = striped(10)
        for start, expected in ((11, 0), (17, 32)):
            with self.subTest(start=start):
                row = self.ok([body, neutral, striped(start), body, body, body, neutral])
                self.assertEqual(row["motion_support_xor_pixels"], 0)
                self.assertEqual(row["inner_pixels"], 336)
                self.assertEqual(row["forward_displaced_edge_pixels"], expected)
                self.assertEqual(row["reverse_displaced_edge_pixels"], expected)

    def test_single_pixel_rgb_boundary_and_alpha_only_change(self):
        neutral = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        body = neutral.copy()
        body.putpixel((2, 1), (16, 0, 0, 255))
        body.putpixel((3, 1), (15, 0, 0, 255))
        body.putpixel((1, 1), (0, 0, 0, 255))
        images = [body, neutral, neutral, body, neutral, neutral, neutral]
        exact = self.ok(images, roi=[2, 1, 1, 1], channels="RGB")
        self.assertEqual((exact["roi"], exact["selected_pixels"]), ([2, 1, 1, 1], 1))
        self.assertEqual(exact["parameters"]["delta_threshold"], 16)
        self.assertEqual(exact["body_pixels"], 1)
        self.assertEqual(exact["visible_body_pixels"], 1)
        self.assertIsNone(exact["shape_distance"])
        for x in (1, 3):
            row = self.ok(images, roi=[x, 1, 1, 1])
            self.assertEqual(row["body_pixels"], 0)
        self.assertEqual(self.ok(images, roi=[2, 1, 1, 1], threshold=17)["body_pixels"], 0)

    def test_color_direction_luminance_and_range(self):
        cases = (
            ((240, 80, 40), (120, 40, 20), (60, 80, 100), "color_chroma_pixels"),
            ((240, 40, 40), (220, 120, 120), (200, 200, 200), "color_background_direction_pixels"),
            ((40, 16, 16), (16, 16, 16), (0, 0, 0), "color_range_pixels"),
        )
        for a, b, bg, rejected in cases:
            with self.subTest(rejected=rejected):
                body, plain, neutral = (Image.new("RGB", (3, 3), rgb) for rgb in (a, b, bg))
                row = self.ok([body, neutral, body, body, body, plain, neutral])
                self.assertEqual(row["color_support_pixels"], 9)
                for key in ("color_chroma_pixels", "color_background_direction_pixels", "color_range_pixels"):
                    self.assertEqual(row[key], 0 if key == rejected else 9)
                self.assertEqual(row["color_pixels"], 0)

    def test_invalid_checks_block(self):
        frame = Image.new("RGB", (5, 5))
        malformed = [dict(CHECK, hidden=True), dict(CHECK, no_fx=7), dict(CHECK, threshold=0),
                     dict(CHECK, channels="RGBA"), dict(CHECK, mask=0), dict(CHECK, roi=[-1, 0, 1, 1]),
                     dict(CHECK, roi=[0, 0, 6, 1]), dict(CHECK, roi=[0, 0, 0, 1]),
                     {key: value for key, value in CHECK.items() if key != "neutral"}]
        rejected = self.invoke([frame] * 7, *malformed)
        self.assertEqual(rejected["error"]["code"], "check_failed")
        self.assertEqual([row["status"] for row in rejected["checks"]], ["error"] * len(malformed))
        mismatched = self.invoke([frame] * 6 + [Image.new("RGB", (6, 5))], dict(CHECK, roi=[0, 0, 1, 1]))
        self.assertEqual(mismatched["checks"][0]["error"], "Input dimensions differ")
