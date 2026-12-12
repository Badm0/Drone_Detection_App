"""Unit tests for the ROI zoom refiner.

These use a fake ``predict_fn`` so no GPU, weights or Ultralytics runtime are needed.
"""
import numpy as np
import pytest

from backend.refine import _square_crop, refine_low_conf


def _image(h=400, w=400):
    return np.zeros((h, w, 3), np.uint8)


def _crop_geometry(img, box, ctx=4):
    _, x0, y0, side = _square_crop(img, box, ctx)
    return x0, y0, side, 640 / side


def _crop_coordinates(box, x0, y0, scale):
    """Coordinates of ``box`` in the upscaled crop's pixel space."""
    x1, y1, x2, y2 = box
    return (x1 - x0) * scale, (y1 - y0) * scale, (x2 - x0) * scale, (y2 - y0) * scale


def test_confident_detections_are_untouched():
    img = _image()
    det = (100, 100, 140, 140, 0.80, 0)

    def fake(_crop):
        raise AssertionError("a confident detection must not be re-inferred")

    out = refine_low_conf(img, [det], fake, thr=0.60, ctxs=(4,))
    assert out == [det]


def test_detection_above_old_threshold_is_refined_with_high_thr():
    img = _image()
    det = (100, 100, 140, 140, 0.85, 0)
    x0, y0, side, scale = _crop_geometry(img, det[:4])
    crop_box = _crop_coordinates(det[:4], x0, y0, scale)
    calls = []

    def fake(crop):
        assert crop.shape == (640, 640, 3)
        calls.append(crop)
        return [(*crop_box, 0.95, 0)]

    out = refine_low_conf(img, [det], fake, thr=0.99, ctxs=(4,),
                          min_gain=0.03, min_iou=0.25)
    assert len(calls) == 2
    assert out[0][4] == pytest.approx(0.95)
    assert out[0][:4] == pytest.approx(det[:4])


def test_detection_above_high_threshold_is_untouched():
    img = _image()
    det = (100, 100, 140, 140, 0.995, 0)

    def fake(_crop):
        raise AssertionError("a detection at/above thr must not be re-inferred")

    out = refine_low_conf(img, [det], fake, thr=0.99, ctxs=(4,))
    assert out == [det]


def test_weak_detection_is_replaced_when_zoom_improves_confidence():
    img = _image()
    det = (100, 100, 140, 140, 0.30, 0)
    x0, y0, side, scale = _crop_geometry(img, det[:4])
    crop_box = _crop_coordinates(det[:4], x0, y0, scale)
    calls = []

    def fake(crop):
        assert crop.shape == (640, 640, 3)
        calls.append(crop)
        return [(*crop_box, 0.75, 0)]

    out = refine_low_conf(img, [det], fake, thr=0.60, ctxs=(4,),
                          min_gain=0.03, min_iou=0.25)
    assert len(calls) == 2  # raw upscale + enhanced variant
    assert out[0][4] == pytest.approx(0.75)
    assert out[0][:4] == pytest.approx(det[:4])
    assert out[0][5] == 0


def test_weak_detection_is_not_replaced_without_enough_confidence_gain():
    img = _image()
    det = (100, 100, 140, 140, 0.30, 0)
    x0, y0, side, scale = _crop_geometry(img, det[:4])
    crop_box = _crop_coordinates(det[:4], x0, y0, scale)

    def fake(_crop):
        return [(*crop_box, 0.32, 0)]

    out = refine_low_conf(img, [det], fake, thr=0.60, ctxs=(4,),
                          min_gain=0.03, min_iou=0.25)
    assert out == [det]


def test_weak_detection_is_not_replaced_when_iou_is_too_low():
    img = _image()
    det = (100, 100, 140, 140, 0.30, 0)

    def fake(_crop):
        # Maps back to (40, 40, 65, 65): no overlap with the original box.
        return [(0, 0, 100, 100, 0.95, 0)]

    out = refine_low_conf(img, [det], fake, thr=0.60, ctxs=(4,),
                          min_gain=0.03, min_iou=0.25)
    assert out == [det]


def test_empty_or_lower_confidence_prediction_keeps_original():
    img = _image()
    det = (100, 100, 140, 140, 0.30, 0)
    x0, y0, side, scale = _crop_geometry(img, det[:4])
    crop_box = _crop_coordinates(det[:4], x0, y0, scale)

    def empty(_crop):
        return []

    assert refine_low_conf(img, [det], empty, thr=0.60, ctxs=(4,)) == [det]

    def lower(_crop):
        return [(*crop_box, 0.25, 0)]

    assert refine_low_conf(img, [det], lower, thr=0.60, ctxs=(4,)) == [det]


def test_coordinates_are_mapped_back_to_the_original_image():
    img = _image()
    det = (100, 100, 140, 140, 0.30, 0)
    x0, y0, side, scale = _crop_geometry(img, det[:4])
    # Known crop: the 160 px square is centred on (120, 120).
    assert (x0, y0, side) == (40, 40, 160)
    assert scale == pytest.approx(4.0)

    # Original box in crop coordinates is (240, 240, 400, 400); shift it
    # by 10 crop pixels (2.5 original pixels) and map it back.
    def fake(_crop):
        return [(250, 250, 410, 410, 0.90, 0)]

    out = refine_low_conf(img, [det], fake, thr=0.60, ctxs=(4,))
    assert out[0][:4] == pytest.approx((102.5, 102.5, 142.5, 142.5))
    assert out[0][4] == pytest.approx(0.90)
