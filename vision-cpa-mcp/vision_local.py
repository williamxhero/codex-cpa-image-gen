"""Offline image measurements and Windows simplified Chinese OCR for vision_cpa."""
import base64
import difflib
import io
import json
import math
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def measure(image):
    w, h = image.size
    gcd = math.gcd(w, h)
    alpha = "A" in image.getbands() or "transparency" in image.info
    transparent = 0
    if alpha:
        rgba = image.convert("RGBA")
        transparent = w*h - rgba.getchannel("A").histogram()[255]
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), rgba)
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    histogram = np.bincount(gray.ravel(), minlength=256)
    # Four bits per channel. Keep the modal bin, not an estimated colour name.
    bins = (pixels[:, :, 0].astype(np.uint16) >> 4) << 8
    bins |= pixels[:, :, 1] & 240
    bins |= pixels[:, :, 2] >> 4
    counts = np.bincount(bins.ravel())
    peak = int(counts.argmax())
    return rgb, {
        "aspect_ratio": f"{w//gcd}:{h//gcd}", "pixel_count": w*h,
        "orientation": "square" if w == h else ("portrait" if h > w else "landscape"),
        "has_alpha": alpha, "nonopaque_ratio": transparent/(w*h),
        "mean_brightness": float(gray.mean()),
        "brightness_histogram_16": histogram.reshape(16, 16).sum(axis=1).tolist(),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_32F).var(dtype=np.float64)),
        "solid_color": all(lo == hi for lo, hi in rgb.getextrema()),
        "dominant_rgb_bin": f"#{peak:03x}", "dominant_bin_ratio": int(counts[peak])/(w*h),
    }


def compare(previous, current, same_bytes):
    result = {"same_bytes": same_bytes, "changed_pixel_ratio": None}
    if previous.size == current.size:
        from PIL import ImageChops
        diff = ImageChops.difference(previous, current)
        r, g, b = diff.split()
        changed = ImageChops.lighter(ImageChops.lighter(r, g), b)
        result["changed_pixel_ratio"] = 1 - changed.histogram()[0] / (current.width * current.height)
    return result


def prepare_ocr(rgb):
    if max(rgb.size) > 10000:
        rgb = rgb.copy()
        rgb.thumbnail((10000, 10000))
    output = io.BytesIO()
    rgb.save(output, format="PNG")
    return base64.b64encode(output.getvalue()), rgb.size


def recognize(batch):
    script = Path(__file__).with_name("vision_windows_ocr.ps1")
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script)],
            input=b"\n".join(data for data, _ in batch) + b"\n",
            capture_output=True, timeout=15 + 10 * len(batch), check=True,
        )
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        if len(rows) != len(batch) or any(not isinstance(r, dict) for r in rows):
            raise ValueError("Unexpected OCR reply")
        return rows
    except subprocess.TimeoutExpired:
        reason = "timeout"
    except (OSError, subprocess.CalledProcessError):
        reason = "windows_ocr_or_language_unavailable"
    except ValueError:
        reason = "invalid_ocr_reply"
    return [{"status": "error", "reason": reason} for _ in batch]


def normalize(text):
    # Preserve word breaks in English. Keep the original string for audit.
    text = " ".join(text.split())
    return re.sub(r"(?<=[一-鿿]) | (?=[一-鿿])|(?<=\d) (?=\d)", "", text)


def ocr_record(row, size, meta, expected):
    record = {"engine": "windows_ocr", "language": "zh-Hans-CN", "confidence": "unavailable",
              "status": row["status"], "processed_size": list(size)}
    if row["status"] != "ok":
        return dict(record, reason=row.get("reason", "recognition_failed"))
    w, h = meta["width"], meta["height"]
    sx, sy = w / size[0], h / size[1]
    lines = []
    for line in row["lines"]:
        if not line["boxes"]:
            continue
        xs, ys, widths, heights = zip(*line["boxes"])
        x = max(0, math.floor(min(xs)*sx))
        y = max(0, math.floor(min(ys)*sy))
        right = min(w, math.ceil(max(a+b for a, b in zip(xs, widths))*sx))
        bottom = min(h, math.ceil(max(a+b for a, b in zip(ys, heights))*sy))
        lines.append({"raw_text": line["text"], "text": normalize(line["text"]),
                      "bbox": [x, y, right-x, bottom-y],
                      "near_edge": min(x/w, y/h, 1-right/w, 1-bottom/h) <= 0.03})
    raw = "\n".join(line["raw_text"] for line in lines)
    text = normalize(raw)
    record.update(raw_text=raw, normalized_text=text, lines=lines)
    if expected is not None:
        target = normalize(expected)
        edits = [{"operation": op, "expected": target[i:j], "observed": text[a:b]}
                 for op, i, j, a, b in difflib.SequenceMatcher(None, target, text).get_opcodes()
                 if op != "equal"]
        record["comparison"] = {"expected_text": expected, "normalized_match": target == text, "edits": edits}
    return record

