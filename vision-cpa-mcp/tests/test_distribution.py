import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_cpa


class DistributionChecks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_checks(self, images, *checks, ok=True):
        paths = []
        for index, image in enumerate(images):
            path = self.root / f"{index}.png"
            image.save(path)
            paths.append(str(path))
        arguments = dict(mode="local", input_images=paths, ocr="off", checks=list(checks))
        reply = vision_cpa.handle(dict(id=1, method="tools/call",
                                       params=dict(name="analyze_image", arguments=arguments)))["result"]
        receipt = reply["structuredContent"]
        self.assertEqual(receipt, json.loads(reply["content"][0]["text"]))
        self.assertFalse(receipt["cpa_called"])
        self.assertEqual(receipt["status"], "ok" if ok else "error", receipt)
        if not ok:
            return receipt["checks"]
        for image, path in zip(receipt["input_images"], paths, strict=True):
            self.assertEqual(image["sha256"], hashlib.sha256(Path(path).read_bytes()).hexdigest())
        rows = receipt["result"]["checks"]
        for index, (check, row) in enumerate(zip(checks, rows, strict=True)):
            self.assertEqual((row["index"], row["request"], row["status"]), (index, check, "ok"))
        return rows

    def test_silhouette_roi_alpha_boundary_and_equivalent_transforms(self):
        alpha = Image.new("L", (4, 3))
        alpha.putdata([96, 96, 95, 0, 0, 0, 96, 0, 0, 96, 96, 96])
        first = Image.new("RGBA", (7, 6), (0, 0, 255, 0))
        layer = Image.new("RGBA", alpha.size, (255, 0, 0, 0))
        layer.putalpha(alpha)
        first.paste(layer, (1, 2))
        rotated = ImageOps.mirror(layer.transpose(Image.Transpose.ROTATE_90))
        distinct = layer.copy()
        distinct.putpixel((0, 1), (255, 0, 0, 96))
        transparent = Image.new("RGBA", (1, 1))
        a, b, c, d = self.run_checks(
            [first, rotated, distinct, transparent],
            dict(op="silhouette", image=0, roi=[1, 2, 4, 3]),
            *(dict(op="silhouette", image=i, alpha_min=96) for i in (1, 2, 3)),
        )
        self.assertEqual(a["bbox"], [1, 2, 4, 3])
        self.assertEqual((a["support_pixels"], a["transparent_pixels"]), (6, 5))
        self.assertRegex(a["fingerprint"], "^[0-9a-f]{64}$")
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertNotEqual(a["fingerprint"], c["fingerprint"])
        self.assertIsNone(d["fingerprint"])

    def test_distribution_partitions_same_hue_brightness_and_neutral(self):
        after = Image.new("RGBA", (2, 4))
        after.putdata([(200, 0, 0, 255), (0, 0, 180, 255), (60, 60, 60, 255), (29, 0, 0, 255),
                       (0, 255, 0, 0), (0, 0, 0, 255), (255, 255, 255, 255), (30, 0, 0, 255)])
        before = Image.new("RGBA", (2, 4))
        before.putpixel((0, 0), (170, 0, 0, 255))
        mask = Image.new("L", (2, 4), 255)
        mask.putpixel((0, 3), 0)
        check = dict(op="distribution", image=0, before=1, threshold=30, alpha_min=1,
                     palette=["red", "green"], mask=2)
        row, = self.run_checks([after, before, mask], check)
        self.assertEqual(row["selected_pixels"], 7)
        self.assertEqual(row["counted_pixels"], 4)
        self.assertEqual(len(row["hue_counts"]), 13)
        self.assertEqual({k: v for k, v in row["hue_counts"].items() if v},
                         {"red": 2, "blue": 1, "neutral": 1})
        self.assertEqual(list(row["luma_counts"].values()), [2, 2, 0, 0, 0])
        self.assertEqual(row["palette_pixels"], {"red": 1, "green": 0})

    def test_flatness_threshold_roi_and_center_selection(self):
        image = Image.new("RGB", (11, 1))
        image.putpixel((0, 0), (255, 0, 0))
        image.putpixel((1, 0), (18, 0, 0))
        image.putpixel((10, 0), (0, 19, 0))
        mask = Image.new("L", image.size, 255)
        mask.putpixel((9, 0), 0)
        base = dict(op="flatness", image=0, roi=[1, 0, 10, 1], mask=1)
        exact, strict = self.run_checks([image, mask], dict(base, threshold=18), dict(base, threshold=17))
        self.assertEqual(exact["roi"], [1, 0, 10, 1])
        self.assertEqual(exact["selected_pixels"], 9)
        self.assertEqual(exact["flat_pixels"], 5)
        self.assertEqual(exact["flat_ratio"], 5 / 9)
        self.assertEqual(strict["flat_pixels"], 0)

    def test_invalid_checks_fail_closed(self):
        a = Image.new("RGB", (2, 2))
        b = Image.new("RGB", (1, 2))
        errors = self.run_checks(
            [a, b],
            dict(op="silhouette", image=0, roi=[1, 0, 2, 2]),
            dict(op="silhouette", image=0, alpha_min=0),
            dict(op="distribution", image=0, before=1),
            dict(op="distribution", image=0, threshold=30),
            dict(op="flatness", image=0, mask=1),
            ok=False,
        )
        self.assertTrue(all(row["status"] == "error" for row in errors), errors)

    def test_unknown_palette_is_rejected(self):
        image = Image.new("RGB", (2, 2))
        rows = self.run_checks([image], dict(op="distribution", image=0, palette=["unknown"]), ok=False)
        self.assertEqual(rows[0]["error"], "Unknown distribution palette hue")
