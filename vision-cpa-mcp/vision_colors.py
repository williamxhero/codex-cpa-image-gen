"""Pillow HSV bins aligned with the animation effect measurements."""
from colorsys import rgb_to_hsv
from itertools import combinations
import numpy as np


# Inclusive Pillow hue intervals and representative centers.
HUES = {"red": (244, 12, 0), "orange": (13, 27, 20), "yellow": (28, 43, 36),
        "green": (44, 93, 68), "cyan": (94, 135, 114), "blue": (136, 178, 157),
        "violet": (179, 205, 192), "magenta": (206, 239, 222)}


def distinct(pixels):
    # Integer comparison avoids rounding the 0.55 boundary.
    packed = pixels[:, 0].astype(np.uint32) << 16
    packed |= pixels[:, 1].astype(np.uint32) << 8
    packed |= pixels[:, 2]
    unique = np.unique(packed)
    r, g, b = unique >> 16, (unique >> 8) & 255, unique & 255
    hi = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    return len(unique), int(((hi > 0) & ((hi-lo)*100 >= hi*55)).sum())


def colors(image, selected, options, before=None):
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    visible = selected & (np.asarray(image.getchannel("A")) >= options.get("alpha_min", 1))
    hue, sat, value = np.asarray(rgb.convert("HSV")).transpose(2, 0, 1)
    palette = options.get("palette", list(HUES))
    names = [name for name in palette if name in HUES]
    delta = options.get("threshold", 30)
    changed = selected.copy()
    introduced = visible.copy()
    if before is not None:
        old = before.convert("RGB")
        changed &= np.max(np.abs(pixels.astype(np.int16)-np.asarray(old)), axis=2) >= delta
        old_h, old_s, _ = np.asarray(old.convert("HSV")).transpose(2, 0, 1)
        shift = np.abs(hue.astype(np.int16)-old_h)
        introduced &= changed & (((shift >= 12) & (shift <= 243)) | (sat.astype(np.int16)-old_s >= 20))
    chromatic = introduced & (sat >= 80) & (value >= 40)
    hist = np.bincount(hue[chromatic], minlength=256)
    hues = {}
    for name in names:
        low, high, _ = HUES[name]
        hues[name] = int(hist[low:high+1].sum() if low <= high else hist[low:].sum()+hist[:high+1].sum())
    supported = [n for n in names if hues[n] >= options.get("min_hue_pixels", 1)]
    centers = {n: HUES[n][2]*360/255 for n in supported}
    hits = {}
    for code in palette:
        if code.startswith("#"):
            target = np.array(list(bytes.fromhex(code[1:])), dtype=np.int16)
            matches = np.abs(pixels-target).max(axis=2) <= options.get("tolerance", 0)
            hits[code] = int((matches & visible & changed).sum())
            if hits[code] >= options.get("min_hue_pixels", 1) and target.max() != target.min():
                centers[code] = rgb_to_hsv(*(target / 255))[0] * 360
    distances = {}
    for a, b in combinations(centers, 2):
        d = abs(centers[a]-centers[b])
        distances[a+"-"+b] = min(d, 360-d)
    count, saturated = distinct(pixels[visible])
    denominator = int(changed.sum() if before is not None else visible.sum())
    n = int(chromatic.sum()) if not names else sum(hues.values())
    rgb_median = np.median(pixels[visible], axis=0).tolist() if visible.any() else None
    result = dict(distinct_rgb=count, high_saturation_rgb=saturated, visible_pixels=int(visible.sum()),
                  rgb_median=rgb_median,
                  mean_saturation=float(sat[visible].mean()/255) if visible.any() else None,
                  chromatic_pixels=n, chromatic_share=n/denominator if denominator else 0,
                  all_chromatic_pixels=int(chromatic.sum()), hues=hues, palette_pixels=hits,
                  hue_distances_degrees=distances, max_hue_separation_degrees=max(distances.values(), default=0))
    if before is not None:
        result["changed_pixels"] = denominator
        old_pixels = np.asarray(before.convert("RGB"))[visible]
        result["before_rgb_median"] = np.median(old_pixels, axis=0).tolist() if old_pixels.size else None
    if selected.all():
        sample = rgb.copy()
        sample.thumbnail((128, 128))
        result["sampled_distinct_rgb"], result["sampled_high_saturation_rgb"] = distinct(
            np.asarray(sample).reshape(-1, 3))
    return result
