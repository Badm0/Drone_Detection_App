"""Unit tests for optional tiled inference.

A fake ``predict_fn`` stands in for the model, so no GPU, weights or
Ultralytics runtime are needed.
"""
from pathlib import Path

import numpy as np
import pytest

from backend.telemetry import TelemetryStore
from backend.tiling import _tile_grid, tiled_predict


def _image(h=1280, w=1280):
    return np.zeros((h, w, 3), np.uint8)


def _settings(**overrides):
    from backend.config import Settings

    values = dict(
        model_path="best.pt",
        conf=0.20,
        imgsz=640,
        device="cpu",
        threat_classes=frozenset(),
        mock_detector=True,
        clahe=False,
        clahe_clip=2.2,
        denoise=False,
        refine=False,
        refine_thr=0.99,
        tiling=False,
        tile_size=640,
        tile_overlap=0.2,
        tiling_every=5,
        output_max_side=1280,
        jpeg_quality=80,
        max_stream_fps=30.0,
        detect_every=1,
        refine_every=5,
        realtime_sync=True,
        loop_video=False,
        confirm_frames=3,
        alert_cooldown_s=6.0,
        incidents_dir=Path("/tmp/sv_tiling_incidents"),
        upload_dir=Path("/tmp/sv_tiling_uploads"),
        max_upload_mb=500,
        max_sources=100,
        panic_webhook_url="",
        cors_origins=("*",),
    )
    values.update(overrides)
    return Settings(**values)


def _source(kind="image", name="frame.png", fps=0.0):
    from backend.stream import SourceInfo

    return SourceInfo("src-1", name, kind, Path("/tmp/sv_tiling_frame.png"), 640, 640, fps, 1)


# ---------------------------------------------------------------- tiling core

def test_tile_grid_covers_the_frame_and_maps_coordinates_back():
    assert sorted(_tile_grid(1280, 1024, 640, 0.0)) == [
        (0, 0, 640, 640),
        (0, 384, 640, 640),
        (640, 0, 640, 640),
        (640, 384, 640, 640),
    ]
    assert len(_tile_grid(1280, 1280, 640, 0.2)) == 9  # 3 x 3 with 20% overlap

    img = _image(1024, 1280)

    def fake(_crop):
        return [(10.0, 20.0, 110.0, 120.0, 0.9, 0)]

    out = tiled_predict(img, fake, tile=640, overlap=0.0)
    assert len(out) == 4
    # The tile starting at (640, 384) maps its local box to (650, 404, 750, 504).
    assert (650.0, 404.0, 750.0, 504.0) in [d[:4] for d in out]


def test_object_inside_one_tile_is_reported_exactly_once():
    img = _image()
    img[700:712, 700:712] = 255  # a bright marker the fake detector can find

    def fake(crop):
        mask = crop.min(axis=2) > 200
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return []
        return [(float(xs.min()), float(ys.min()), float(xs.max() + 1),
                 float(ys.max() + 1), 0.9, 0)]

    out = tiled_predict(img, fake, tile=640, overlap=0.2)
    assert len(out) == 1
    assert out[0][:4] == pytest.approx([700.0, 700.0, 712.0, 712.0])
    assert out[0][4] == pytest.approx(0.9)
    assert out[0][5] == 0


def test_partial_box_cut_by_an_interior_border_is_discarded():
    img = _image()
    calls = []

    def fake(crop):
        calls.append(crop.shape)
        # A box running to the tile's right edge: only half of a drone is visible.
        return [(0.0, 0.0, 640.0, 100.0, 0.9, 0)]

    assert tiled_predict(img, fake, tile=640, overlap=0.2) == []
    assert len(calls) == 9  # every tile sees the same clipped box

    # The same drone seen by a full-image pass is one complete box.
    full = [(0.0, 0.0, 1280.0, 100.0, 0.9, 0)]
    assert tiled_predict(img, lambda _crop: full, tile=1280, overlap=0.2) == full


def test_image_smaller_than_the_tile_runs_a_single_prediction():
    img = _image(200, 300)
    calls = []

    def fake(crop):
        calls.append(crop.shape)
        return [(10.0, 12.0, 50.0, 60.0, 0.8, 3)]

    out = tiled_predict(img, fake, tile=640, overlap=0.2)
    assert calls == [(200, 300, 3)]
    assert out == [(10.0, 12.0, 50.0, 60.0, 0.8, 3)]


# ---------------------------------------------------------------- pipeline wiring

class _StubDetector:
    """Returns a fixed detection; ``model = None`` keeps the plain path."""

    def __init__(self, detections):
        self.detections = detections
        self.model = None

    def predict(self, image, *, conf=None, imgsz=None):
        return list(self.detections)


def test_pipeline_without_tiling_matches_plain_inference(monkeypatch):
    import backend.stream as stream
    from backend.detector import Detection

    calls = []

    def boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("tiled_predict must not run when tiling is off")

    monkeypatch.setattr(stream, "tiled_predict", boom)

    detector = _StubDetector([Detection("drone", 0.87, (100.0, 100.0, 200.0, 200.0))])
    processor = stream.FrameProcessor(detector, _settings(), TelemetryStore(60.0), _source())
    result = processor.process(np.zeros((640, 640, 3), np.uint8))

    assert calls == []
    assert len(result.detections) == 1
    assert result.detections[0].label == "drone"
    assert result.detections[0].confidence == pytest.approx(0.87)
    assert result.detections[0].box == pytest.approx((100.0, 100.0, 200.0, 200.0))


def test_pipeline_routes_through_tiled_predict_when_enabled(monkeypatch):
    import backend.stream as stream

    seen = {}

    def fake_tiled(img, predict_fn, tile=640, overlap=0.2, merge_iou=0.5):
        seen["tile"] = tile
        seen["overlap"] = overlap
        seen["frame"] = img.shape
        return []

    monkeypatch.setattr(stream, "tiled_predict", fake_tiled)

    class _Model:
        names = {0: "drone"}

    class _Detector:
        model = _Model()

        def predict(self, image, *, conf=None, imgsz=None):
            raise AssertionError("plain inference must not run when tiling is on")

    processor = stream.FrameProcessor(
        _Detector(), _settings(tiling=True, tile_size=320, tile_overlap=0.1),
        TelemetryStore(60.0), _source(),
    )
    result = processor.process(np.zeros((640, 640, 3), np.uint8))

    assert seen == {"tile": 320, "overlap": 0.1, "frame": (640, 640, 3)}
    assert result.detections == []


def test_video_reuses_detections_between_tiling_ticks(monkeypatch):
    import backend.stream as stream

    calls = []

    def fake_tiled(img, predict_fn, tile=640, overlap=0.2, merge_iou=0.5):
        calls.append(1)
        return [(20.0, 20.0, 60.0, 60.0, 0.9, 0)]

    monkeypatch.setattr(stream, "tiled_predict", fake_tiled)

    class _Model:
        names = {0: "drone"}

    class _Detector:
        model = _Model()

        def predict(self, image, *, conf=None, imgsz=None):
            raise AssertionError("plain inference must not run when tiling is on")

    processor = stream.FrameProcessor(
        _Detector(), _settings(tiling=True, tiling_every=5),
        TelemetryStore(60.0), _source("video", "clip.mp4", fps=25.0),
    )
    frame = np.zeros((640, 640, 3), np.uint8)

    first = processor.process(frame)
    assert calls == [1]
    assert first.ran_inference is True
    assert len(first.detections) == 1

    for _ in range(4):
        reused = processor.process(frame)
        assert reused.ran_inference is False
        assert reused.detections == first.detections
    assert calls == [1]

    again = processor.process(frame)  # tick 5 -> tiling cadence restarts
    assert again.ran_inference is True
    assert calls == [1, 1]

    assert processor.process(frame).ran_inference is False
    assert calls == [1, 1]
