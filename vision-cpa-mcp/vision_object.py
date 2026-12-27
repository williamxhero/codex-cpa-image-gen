"""Pixel measurements for seven aligned object counterfactuals."""

import cv2
import numpy as np


ALGORITHM = "object-metrics-v1"
PARAMETERS = dict(channels="RGB", inner_kernel=3, effect_kernel=21,
                  edge_tolerance_kernel=3, canny_thresholds=[40, 100],
                  shape_method="Hu I1", effect_range_min=45,
                  color_chroma_min_exclusive=.14,
                  color_background_direction_min_exclusive=.12,
                  color_range_min_exclusive=24)


def _largest_outline(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea, default=None)


def _edges(rgb):
    return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), *PARAMETERS["canny_thresholds"]) > 0


def _unit(vectors):
    return vectors / np.maximum(1, np.linalg.norm(vectors, axis=1, keepdims=True))


def object_metrics(first, get, opts):
    """Return raw support, edge, contour, and color measurements over the ROI."""
    threshold = opts.get("threshold", 16)
    normal, hidden, frozen, no_fx, no_shape, no_color, neutral = (
        np.asarray(frame)[:, :, :3] for frame in
        (first, *(get(opts[key]) for key in ("hidden", "frozen", "no_fx", "no_shape", "no_color", "neutral")))
    )

    def support(left, right):
        return cv2.absdiff(left, right).max(axis=2) >= threshold

    body = support(no_fx, neutral)
    frozen_body = support(frozen, neutral)
    shape_body = support(no_shape, neutral)
    displayed = support(normal, hidden)
    movement = support(no_fx, frozen)
    inner_kernel = np.ones((PARAMETERS["inner_kernel"],) * 2, np.uint8)
    inner = cv2.erode(body.astype(np.uint8), inner_kernel).astype(bool)

    now, before = _edges(no_fx), _edges(frozen)
    edge_kernel = np.ones((PARAMETERS["edge_tolerance_kernel"],) * 2, np.uint8)
    near_now = cv2.dilate(now.astype(np.uint8), edge_kernel).astype(bool)
    near_before = cv2.dilate(before.astype(np.uint8), edge_kernel).astype(bool)

    strong_effect = support(normal, no_fx) & (np.ptp(normal, axis=2) >= PARAMETERS["effect_range_min"])
    effect_kernel = np.ones((PARAMETERS["effect_kernel"],) * 2, np.uint8)
    near_body = cv2.dilate(body.astype(np.uint8), effect_kernel).astype(bool)

    contour, shape_contour = _largest_outline(body), _largest_outline(shape_body)
    shape_distance = None
    if contour is not None and shape_contour is not None:
        shape_distance = cv2.matchShapes(contour, shape_contour, cv2.CONTOURS_MATCH_I1, 0)

    color_support = inner & support(no_color, neutral)
    current, uncolored, background = (
        frame[color_support].astype(np.float32) for frame in (no_fx, no_color, neutral)
    )
    chroma = np.linalg.norm(_unit(current) - _unit(uncolored), axis=1)
    relative = np.linalg.norm(_unit(current - background) - _unit(uncolored - background), axis=1)
    chroma_changed = chroma > PARAMETERS["color_chroma_min_exclusive"]
    background_direction_changed = relative > PARAMETERS["color_background_direction_min_exclusive"]
    range_changed = np.ptp(current - uncolored, axis=1) > PARAMETERS["color_range_min_exclusive"]

    return dict(
        algorithm=ALGORITHM, parameters=dict(PARAMETERS, delta_threshold=threshold),
        body_pixels=int(body.sum()), visible_body_pixels=int((body & displayed).sum()),
        inner_pixels=int(inner.sum()), frozen_body_pixels=int(frozen_body.sum()),
        motion_support_xor_pixels=int((body ^ frozen_body).sum()),
        motion_body_pixels=int((movement & body).sum()), motion_inner_pixels=int((movement & inner).sum()),
        forward_displaced_edge_pixels=int((inner & now & ~near_before).sum()),
        reverse_displaced_edge_pixels=int((inner & before & ~near_now).sum()),
        effect_pixels=int(strong_effect.sum()), near_effect_pixels=int((strong_effect & near_body).sum()),
        body_contour_area=cv2.contourArea(contour) if contour is not None else 0.0,
        no_shape_body_pixels=int(shape_body.sum()),
        no_shape_contour_area=cv2.contourArea(shape_contour) if shape_contour is not None else 0.0,
        shape_distance=shape_distance,
        color_support_pixels=int(color_support.sum()), color_chroma_pixels=int(chroma_changed.sum()),
        color_background_direction_pixels=int(background_direction_changed.sum()),
        color_range_pixels=int(range_changed.sum()),
        color_pixels=int((chroma_changed & background_direction_changed & range_changed).sum()),
    )
