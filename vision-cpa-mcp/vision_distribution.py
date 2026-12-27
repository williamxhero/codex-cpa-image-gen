"""Local silhouette, color distribution, and neighborhood range measurements."""
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .vision_colors import HUES
else:
    from vision_colors import HUES


HUE_BINS = (
    "red", "orange", "yellow", "yellow_green", "green", "green_cyan",
    "cyan", "cyan_blue", "blue", "violet", "magenta", "rose", "neutral",
)
LUMA_BINS = ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")
ROTATIONS = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
FLAT_WINDOW = 9


def orientations(image):
    yield image
    for rotation in ROTATIONS:
        yield image.transpose(rotation)
    mirror = ImageOps.mirror(image)
    yield mirror
    for rotation in ROTATIONS:
        yield mirror.transpose(rotation)


def silhouette(image, opts):
    alpha = image.getchannel("A")
    threshold = opts.get("alpha_min", 96)
    mask = alpha.point([255 if a >= threshold else 0 for a in range(256)])
    bounds = mask.getbbox()
    result = dict(algorithm="alpha-mask-lanczos-d4-v1", support_pixels=mask.histogram()[255],
                  transparent_pixels=alpha.histogram()[0], bbox=None, fingerprint=None)
    if bounds is None:
        return result
    left, top, right, bottom = bounds
    x, y = opts.get("roi", [0, 0])[:2]
    crop = mask.crop(bounds)
    # Pillow rounds between resampling axes. Normalize each source orientation so
    # rotating a non-square source cannot change the set of normalized candidates.
    canonical = min(
        variant.resize((32, 32), Image.Resampling.LANCZOS)
        .point([255 if a >= 128 else 0 for a in range(256)], mode="1").tobytes()
        for variant in orientations(crop)
    )
    return dict(result, bbox=[x + left, y + top, right - left, bottom - top],
                fingerprint=sha256(canonical).hexdigest())


def distribution(image, get, opts, selected):
    palette = opts.get("palette", [])
    if any(name not in HUES for name in palette):
        raise ValueError("Unknown distribution palette hue")
    if "threshold" in opts and "before" not in opts:
        raise ValueError("Distribution delta threshold needs before")
    pixels = np.asarray(image)
    rgb = pixels[:, :, :3]
    counted = selected & (pixels[:, :, 3] >= opts.get("alpha_min", 1))
    if "before" in opts:
        previous = np.asarray(get(opts["before"]))[:, :, :3]
        changed = cv2.absdiff(rgb, previous).max(axis=2)
        counted &= changed >= opts.get("threshold", 30)

    sample = rgb[counted].astype(np.int32)
    hue, saturation, value = np.asarray(image.convert("RGB").convert("HSV"))[counted].T
    hue_bins = ((hue.astype(np.int32) * 12 + 128) // 256) % 12
    hue_bins[sample.max(axis=1) - sample.min(axis=1) < 8] = len(HUE_BINS) - 1
    luma_bins = (sample @ np.array([299, 587, 114], dtype=np.int32)) * len(LUMA_BINS) // 256_000
    hue_counts = dict(zip(HUE_BINS, np.bincount(hue_bins, minlength=len(HUE_BINS)).tolist()))
    luma_counts = dict(zip(LUMA_BINS, np.bincount(luma_bins, minlength=len(LUMA_BINS)).tolist()))

    # The effect gate's named palette uses its original hue intervals and
    # saturation/value cutoffs independently of the twelve-bin paper histogram.
    palette_pixels = {}
    if palette:
        hist = np.bincount(hue[(saturation >= 80) & (value >= 40)], minlength=256)
        for name in palette:
            low, high, _ = HUES[name]
            palette_pixels[name] = int(hist[low:high+1].sum() if low <= high else
                                       hist[low:].sum() + hist[:high+1].sum())
    return dict(algorithm="pillow-hsv-rec601-v1", counted_pixels=len(sample),
                hue_counts=hue_counts, luma_counts=luma_counts, palette_pixels=palette_pixels)


def flatness(image, opts, selected):
    rgb = np.asarray(image.convert("RGB"))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (FLAT_WINDOW, FLAT_WINDOW))
    # Bound neighborhoods to the ROI. Masks select the measured center pixels.
    local_range = (cv2.dilate(rgb, kernel) - cv2.erode(rgb, kernel)).max(axis=2)
    count = int((selected & (local_range <= opts.get("threshold", 18))).sum())
    return dict(algorithm="rgb-range-9x9-v1", flat_pixels=count, flat_ratio=count/int(selected.sum()))


def evaluate(first, get, opts, selected):
    if opts["op"] == "silhouette":
        return silhouette(first, opts)
    if opts["op"] == "distribution":
        return distribution(first, get, opts, selected)
    return flatness(first, opts, selected)
