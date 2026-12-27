"""Deterministic checks for indexed local image snapshots. No acceptance policy."""
import hashlib
import io
import itertools
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from jsonschema import Draft202012Validator

INDEX = {"type": "integer", "minimum": 0}
BYTE = {"type": "integer", "minimum": 1, "maximum": 255}
ROI = {"type": "array", "items": INDEX, "minItems": 4, "maxItems": 4,
       "description": "[x,y,width,height] in original pixels"}
REGION = dict(roi=ROI, mask=INDEX, mask_channel={"enum": ["alpha", "luma"]},
              mask_min=BYTE, invert_mask={"type": "boolean"})
DIFF = dict(**REGION, threshold=BYTE, channels={"enum": ["RGB", "RGBA", "A"]})
IDS = dict(type="array", items=INDEX, minItems=2)
PALETTE = {"type": "array", "minItems": 1, "uniqueItems": True,
           "items": {"type": "string", "pattern": "^([#][0-9A-Fa-f]{6}|red|orange|yellow|green|cyan|blue|violet|magenta)$"}}


def spec(op, required, **optional):
    fields = {k: INDEX for k in required.split()}
    return dict(type="object", additionalProperties=False, required=["op", *fields],
                properties={"op": {"const": op}, **fields, **optional})


RGB = {"const": "RGB"}
OPERANDS = dict(type="array", minItems=1, maxItems=64, items=dict(
    type="object", required=["image"], additionalProperties=False,
    properties=dict(image=INDEX, compare=INDEX, mask_channel={"enum":["alpha","luma"]})))
EXPR = dict(type="array", minItems=1, maxItems=128,
            items={"oneOf":[INDEX, {"enum":["and","or","subtract"]}]})
SPECS = [
    spec("mask_sets", "operands", operands=OPERANDS, expression=EXPR, roi=ROI, threshold=BYTE, channels=RGB),
    spec("scene_texture", "image compare", roi=ROI, threshold=BYTE, highpass_min=BYTE, channels=RGB),
    spec("contrast", "image compare", **REGION, operands=OPERANDS, expression=EXPR,
         threshold=BYTE, luma_min=BYTE, edge_min=BYTE, channels=RGB),
    spec("object_metrics", "image hidden frozen no_fx no_shape no_color neutral",
         roi=ROI, threshold=BYTE, channels=RGB),
    spec("silhouette", "image", roi=ROI, alpha_min=BYTE),
    spec("distribution", "image", **REGION, before=INDEX, threshold=BYTE, channels=RGB,
         alpha_min=BYTE, palette=dict(type="array", minItems=1, uniqueItems=True, items=dict(type="string"))),
    spec("flatness", "image", **REGION, threshold=BYTE, channels=RGB),
    spec("ahash", "", images=IDS),
    spec("crop", "image", roi=ROI, compare=INDEX, compare_roi=ROI),
    spec("diff", "image compare", **DIFF),
    spec("colors", "image", **REGION, before=INDEX, threshold=BYTE, alpha_min=BYTE,
         palette=PALETTE, tolerance=dict(type="integer", minimum=0, maximum=255),
         min_hue_pixels=dict(type="integer", minimum=1)),
    spec("visibility", "image", **REGION, alpha_min=BYTE, occluder=INDEX),
    spec("motion", "frames", **DIFF, frames=IDS, fps=dict(type="number", exclusiveMinimum=0),
         timestamps=dict(type="array", items=dict(type="number", minimum=0)),
         min_pixels=dict(type="integer", minimum=1)),
    spec("ink", "image no_ink paper clean", **REGION, threshold=BYTE),
    spec("texture", "image", **REGION),
]
CHECKS = dict(type="array", minItems=1, items={"oneOf": SPECS},
              description="Local only. All references are zero-based input_images indices. "
                          "crop compares exact RGBA. motion requires fps or timestamps (seconds). "
                          "ink uses normal, no_ink, paper with ink, clean paper.")
VALIDATORS = {s["properties"]["op"]["const"]: Draft202012Validator(s) for s in SPECS}


def ahash(rgb):
    data = rgb.convert("L").resize((8, 8), Image.Resampling.LANCZOS).tobytes()
    total = sum(data)
    return format(sum((v * 64 >= total) << (63-i) for i, v in enumerate(data)), "016x")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(items, index):
    # Keep long sequences bounded in memory. Never measure a changed file.
    require(type(index) is int and 0 <= index < len(items), "Invalid input image index")
    item = items[index]
    with Path(item["path"]).open("rb") as f:
        raw = f.read(item["bytes"] + 1)
    require(hashlib.sha256(raw).hexdigest() == item["sha256"], "Input changed during analysis")
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGBA")


def region(image, roi):
    x, y, w, h = roi or [0, 0, *image.size]
    require(all(type(i) is int for i in (x, y, w, h)), "ROI requires integer pixels")
    require(w and h and x+w <= image.width and y+h <= image.height, "Empty or out-of-bounds ROI")
    return image.crop((x, y, x+w, y+h))


def selection(items, opts, size, roi):
    x, y, w, h = roi
    if "mask" not in opts:
        require(not {"mask_channel", "mask_min", "invert_mask"}.intersection(opts), "Mask options need mask")
        return np.ones((h, w), bool)
    mask = load(items, opts["mask"])
    require(mask.size == size, "Mask must match full input size")
    mask = region(mask, roi)
    if opts.get("mask_channel", "luma") == "alpha":
        require(items[opts["mask"]]["metrics"]["has_alpha"], "Mask lacks alpha")
        channel = mask.getchannel("A")
    else:
        channel = mask.convert("L")
    selected = np.asarray(channel) >= opts.get("mask_min", 1)
    if opts.get("invert_mask"):
        selected = ~selected
    require(selected.any(), "Mask selects no pixels")
    return selected


def box(mask, roi):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return [x + roi[0], y + roi[1], w, h] if w else None


def delta(a, b, channels="RGB"):
    diff = cv2.absdiff(np.asarray(a), np.asarray(b))
    return diff[:, :, 3] if channels == "A" else diff[:, :, :len(channels)].max(axis=2)


def difference(a, b, selected, roi, opts):
    d = delta(a, b, opts.get("channels", "RGB"))
    changed = selected & (d >= opts.get("threshold", 1))
    n = int(changed.sum())
    return dict(changed_pixels=n, changed_ratio=n/int(selected.sum()), bbox=box(changed, roi),
                max_delta=int(d[selected].max()), mean_delta=float(d[selected].mean()))


def crop(items, opts, image):
    result = dict(size=list(image.size), rgba_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    if "compare" not in opts:
        require("compare_roi" not in opts, "compare_roi needs compare")
        return result
    other = region(load(items, opts["compare"]), opts.get("compare_roi"))
    require(other.size == image.size, "Crop dimensions differ")
    changed = cv2.absdiff(np.asarray(image), np.asarray(other)) != 0
    result.update(rgba_equal=not bool(changed.any()), changed_pixels=int(changed.any(axis=2).sum()),
                  channel_mismatches=dict(zip("RGBA", changed.sum(axis=(0, 1)).tolist())),
                  compare_rgba_sha256=hashlib.sha256(other.tobytes()).hexdigest())
    return result


def visibility(image, selected, roi, opts, occluder):
    threshold = opts.get("alpha_min", 1)
    alpha = np.asarray(image.getchannel("A"))
    original = selected & (alpha >= threshold)
    if occluder is not None:
        cover = np.asarray(occluder.getchannel("A"))
        alpha = (alpha.astype(np.uint16) * (255-cover) + 127) // 255
    visible = original & (alpha >= threshold)
    count = int(visible.sum())
    support = int(original.sum())
    binary = visible.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge = binary - cv2.erode(binary, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    gray = np.asarray(image.convert("L"))
    edges = cv2.Canny(gray, 50, 150)
    return dict(original_pixels=support, visible_pixels=count, occluded_pixels=support-count,
                visible_ratio=count/support if support else None, bbox=box(visible, roi),
                alpha_area=float(alpha[visible].sum()/255), contour_count=len(contours),
                contour_perimeter=sum(cv2.arcLength(c, True) for c in contours),
                boundary_pixels=int(edge.sum()), canny_pixels=int(np.count_nonzero(edges[visible])),
                touches_roi_edge=bool(binary[[0, -1]].any() or binary[:, [0, -1]].any()))

def texture(image, selected):
    gray = np.asarray(image.convert("L"))
    values = gray[selected]
    # Exclude out-of-mask neighbors from the local background estimate.
    weights = selected.astype(np.float32)
    blurred = cv2.GaussianBlur(gray * weights, (5, 5), 0)
    smooth = blurred[selected] / cv2.GaussianBlur(weights, (5, 5), 0)[selected]
    return dict(mean_luma=float(values.mean()), luma_std=float(values.std()),
                highpass_rms=float(np.sqrt(np.mean((values-smooth)**2))))


def motion(opts, first, get, selected, roi):
    frames = opts["frames"]
    require(("fps" in opts) != ("timestamps" in opts), "Specify exactly one of fps and timestamps")
    times = opts.get("timestamps")
    if times is None:
        require(math.isfinite(opts["fps"]), "Invalid fps")
        times = [i/opts["fps"] for i in range(len(frames))]
    require(len(times) == len(frames) and all(math.isfinite(t) for t in times)
            and all(a < b for a, b in itertools.pairwise(times)), "Need increasing seconds per frame")
    transitions, runs = [], []
    previous = first
    for i, index in enumerate(frames[1:]):
        current = get(index)
        diff = difference(previous, current, selected, roi, opts)
        active = diff["changed_pixels"] >= opts.get("min_pixels", 1)
        transitions.append(dict(diff, active=active, start=times[i], end=times[i+1]))
        if active:
            if not runs or runs[-1]["end"] != times[i]:
                runs.append(dict(start=times[i]))
            runs[-1].update(end=times[i+1], seconds=times[i+1]-runs[-1]["start"])
        previous = current
    return dict(transitions=transitions, runs=runs, span_seconds=times[-1]-times[0],
                active_seconds=sum(r["seconds"] for r in runs),
                longest_run_seconds=max((r["seconds"] for r in runs), default=0))


def evaluate(items, opts):
    require(isinstance(opts, dict) and isinstance(opts.get("op"), str)
            and opts["op"] in VALIDATORS, "Unknown check operation")
    op = opts["op"]
    error = next(VALIDATORS[op].iter_errors(opts), None)
    if error:
        raise ValueError(error.message[:240])
    if op == "ahash":
        ids = opts.get("images", list(range(len(items))))
        require(all(type(i) is int and i < len(items) for i in ids), "Invalid hash index")
        hashes = [items[i]["ahash"] for i in ids]
        return dict(hashes=hashes, pairs=[
            dict(left=ids[a], right=ids[b], hamming=(int(hashes[a], 16)^int(hashes[b], 16)).bit_count())
            for a, b in itertools.combinations(range(len(ids)), 2)])
    if op == "mask_sets":
        index = opts["operands"][0]["image"]
    else:
        index = opts["frames"][0] if op == "motion" else opts["image"]
    source = load(items, index)
    size = source.size
    roi = opts.get("roi", [0, 0, *size])
    first = region(source, roi)
    del source
    if op == "crop":
        return crop(items, opts, first)
    selected = selection(items, opts, size, roi)

    def get(i):
        image = load(items, i)
        require(image.size == size, "Input dimensions differ")
        return region(image, roi)

    if op in ("mask_sets", "scene_texture", "contrast"):
        if __package__:
            from .vision_masks import evaluate as masks
        else:
            from vision_masks import evaluate as masks
        result = masks(first, get, opts, selected, roi, items)
    elif op == "object_metrics":
        if __package__:
            from .vision_object import object_metrics
        else:
            from vision_object import object_metrics
        result = object_metrics(first, get, opts)
    elif op in ("silhouette", "distribution", "flatness"):
        if __package__:
            from .vision_distribution import evaluate as distribution
        else:
            from vision_distribution import evaluate as distribution
        if op == "silhouette":
            require(items[index]["metrics"]["has_alpha"], "Silhouette needs alpha")
        result = distribution(first, get, opts, selected)
    elif op == "diff":
        result = difference(first, get(opts["compare"]), selected, roi, opts)
    elif op == "colors":
        if __package__:
            from .vision_colors import colors
        else:
            from vision_colors import colors
        require("threshold" not in opts or "before" in opts, "Color delta threshold needs before")
        result = colors(first, selected, opts, get(opts["before"]) if "before" in opts else None)
    elif op == "visibility":
        cover = None
        if "occluder" in opts:
            cover = get(opts["occluder"])
            require(items[opts["occluder"]]["metrics"]["has_alpha"], "Occluder needs alpha")
        result = visibility(first, selected, roi, opts, cover)
        has_alpha = items[index]["metrics"]["has_alpha"]
        result["support_source"] = ("alpha_and_mask" if has_alpha else "mask") if "mask" in opts else (
            "alpha" if has_alpha else "opaque_grid")
    elif op == "motion":
        result = motion(opts, first, get, selected, roi)
    elif op == "ink":
        visible = delta(first, get(opts["no_ink"])).astype(np.int16)
        clean = get(opts["clean"])
        raw = delta(get(opts["paper"]), clean).astype(np.int16)
        threshold = opts.get("threshold", 6)
        ink = selected & (visible >= threshold)
        result = dict(visible_pixels=int(ink.sum()), paper_pixels=int((raw[selected] >= threshold).sum()),
                      covered_pixels=int(((raw-visible)[selected] >= threshold).sum()),
                      strong_pixels=int((visible[selected] >= 100).sum()),
                      extra_pixels=int(((visible-raw)[selected] >= 12).sum()),
                      mean_visible_delta=float(visible[ink].mean()) if ink.any() else None,
                      ink_box=box(ink, roi), paper_texture=texture(clean, selected))
    else:
        result = texture(first, selected)
    return dict(result, selected_pixels=int(selected.sum()), roi=roi)


def run(items, checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("Provide a non-empty checks array")
    rows = []
    for spec_index, opts in enumerate(checks):
        try:
            values = evaluate(items, opts)
            rows.append(dict(index=spec_index, request=opts, status="ok", **values))
        except (ValueError, OSError, TypeError, OverflowError, cv2.error) as exc:
            rows.append(dict(index=spec_index, request=opts, status="error", error=str(exc)[:300]))
    return rows

