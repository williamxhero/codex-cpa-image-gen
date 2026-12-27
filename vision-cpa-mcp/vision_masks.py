"""Aligned support measurements. All operations are confined to the requested ROI."""
from itertools import combinations

import cv2
import numpy as np


def difference(left, right, threshold):
    return cv2.absdiff(np.asarray(left), np.asarray(right))[:, :, :3].max(axis=2) >= threshold


def partition(mask, parts, axis=0):
    size = mask.shape[axis]
    cuts = [round(size * i / parts) for i in range(1, parts)]
    return [int(part.sum()) for part in np.split(mask, cuts, axis=axis)]


def stats(mask, roi):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    count = int(mask.sum())
    center = bbox = None
    if count:
        bbox = [x+roi[0], y+roi[1], w, h]
        center = [int(mask.sum(axis=axis, dtype=np.int64) @ (np.arange(size) + offset)) / count
                  for axis, size, offset in ((0, mask.shape[1], roi[0]), (1, mask.shape[0], roi[1]))]
    return dict(pixels=count, bbox=bbox, centroid=center, bands=partition(mask, 4),
                thirds=partition(mask, 3), halves=partition(mask, 2, 1))


def supports(get, opts, items):
    masks = []
    for operand in opts["operands"]:
        i = operand["image"]
        image = get(i)
        if "compare" in operand:
            if "mask_channel" in operand:
                raise ValueError("RGB differences do not accept mask_channel")
            mask = difference(image, get(operand["compare"]), opts.get("threshold", 12))
        else:
            alpha = operand.get("mask_channel") == "alpha"
            if alpha and not items[i]["metrics"]["has_alpha"]:
                raise ValueError("Mask lacks alpha")
            plane = image.getchannel("A") if alpha else image.convert("L")
            mask = np.asarray(plane) >= opts.get("threshold", 1)
        masks.append(mask)
    return masks


def expression(masks, tokens):
    if tokens is None:
        return np.logical_and.reduce(masks)
    stack = []
    for token in tokens:
        if type(token) is int and 0 <= token < len(masks):
            stack.append(masks[token])
        elif token in ("and", "or", "subtract") and len(stack) >= 2:
            b, a = stack.pop(), stack.pop()
            stack.append(a & b if token == "and" else a | b if token == "or" else a & ~b)
        else:
            raise ValueError("Invalid postfix mask expression")
    if len(stack) != 1:
        raise ValueError("Expected one mask expression result")
    return stack[0]


def sets(masks, tokens, roi):
    result = expression(masks, tokens)
    multiplicity = np.sum(masks, axis=0, dtype=np.uint8)
    rows = [dict(stats(m, roi), exclusive_pixels=int((m & (multiplicity == 1)).sum())) for m in masks]
    pairs = []
    for i, j in combinations(range(len(masks)), 2):
        overlap = int((masks[i] & masks[j]).sum())
        a, b = rows[i]["pixels"], rows[j]["pixels"]
        pairs.append(dict(left=i, right=j, intersection_pixels=overlap,
                          left_only=a-overlap, right_only=b-overlap,
                          left_ratio=overlap/a if a else None, right_ratio=overlap/b if b else None))
    return dict(masks=rows, pairs=pairs, union=stats(multiplicity > 0, roi),
                intersection=stats(multiplicity == len(masks), roi), result=stats(result, roi))


def scene_texture(first, other, opts):
    support = difference(first, other, opts.get("threshold", 12))
    inner = cv2.erode(support.astype(np.uint8), np.ones((5, 5), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    rgb = np.asarray(first.convert("RGB"))
    high = cv2.absdiff(rgb, cv2.medianBlur(rgb, 5)).max(axis=2)
    textured = inner & (high >= opts.get("highpass_min", 12))
    return dict(band_pixels=partition(np.ones_like(inner), 4),
                support_pixels=int(support.sum()), support_bands=partition(support, 4),
                inner_pixels=int(inner.sum()), inner_bands=partition(inner, 4),
                textured_pixels=int(textured.sum()), textured_bands=partition(textured, 4))


def contrast(first, other, opts, support):
    on, off = (np.asarray(im.convert("L"), dtype=np.int16) for im in (first, other))
    threshold = opts.get("luma_min", 12)
    bright = support & (on-off >= threshold)
    dark = support & (off-on >= threshold)
    edges = {}
    for direction, axis in (("right", 1), ("down", 0)):
        gain = np.abs(np.diff(on, axis=axis)) - np.abs(np.diff(off, axis=axis))
        opposite = np.diff(bright.astype(np.int8)-dark, axis=axis)
        edges[direction] = int(((np.abs(opposite) == 2) & (gain >= opts.get("edge_min", 24))).sum())
    return dict(bright_pixels=int(bright.sum()), dark_pixels=int(dark.sum()),
                support_pixels=int(support.sum()), edges=edges, new_contrast_edges=sum(edges.values()),
                algorithm="rec601-pillow-L-v1", boundary="both endpoints inside ROI and support")


def evaluate(first, get, opts, selected, roi, items):
    if opts["op"] == "scene_texture":
        return scene_texture(first, get(opts["compare"]), opts)
    if opts["op"] == "mask_sets":
        return sets(supports(get, opts, items), opts.get("expression"), roi)
    if "operands" in opts:
        selected = selected & expression(supports(get, opts, items), opts.get("expression"))
    elif "expression" in opts or "threshold" in opts:
        raise ValueError("Mask expression and threshold require operands")
    return contrast(first, get(opts["compare"]), opts, selected)
