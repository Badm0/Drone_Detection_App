"""Tests for the user-controlled inference image size (imgsz).

No GPU, weights or Ultralytics runtime: a fake model records the ``imgsz``
argument it receives, and the API tests run on the mock detector.
"""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["SV_MOCK_DETECTOR"] = "1"
os.environ["SV_UPLOAD_DIR"] = "/tmp/sv_test_imgsz_uploads"
os.environ["SV_INCIDENT_DIR"] = "/tmp/sv_test_imgsz_incidents"

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import IMGSZ_MAX, IMGSZ_MIN, IMGSZ_STRIDE, normalize_imgsz


# ---------------------------------------------------------------- a) helper
@pytest.mark.parametrize(
    "value,expected",
    [(640, 640), (1280, 1280), (650, 640), (100, IMGSZ_MIN),
     (5000, IMGSZ_MAX), ("960", 960)],
)
def test_normalize_imgsz(value, expected):
    assert normalize_imgsz(value) == expected


@pytest.mark.parametrize("value", ["abc", None])
def test_normalize_imgsz_rejects_non_numeric(value):
    with pytest.raises(ValueError):
        normalize_imgsz(value)


def test_constants_match_yolo_stride_requirements():
    assert IMGSZ_MIN == 320 and IMGSZ_MAX == 2048 and IMGSZ_STRIDE == 32
    assert normalize_imgsz(IMGSZ_MIN) == IMGSZ_MIN
    assert normalize_imgsz(IMGSZ_MAX) == IMGSZ_MAX


# ------------------------------------------------------- b) /update_settings
@pytest.fixture(scope="module")
def client():
    from backend.api import app

    with TestClient(app) as c:
        yield c


def test_update_settings_accepts_imgsz_and_rejects_non_numeric(client):
    from backend.config import get_settings

    s = get_settings()
    original = s.imgsz
    try:
        r = client.post("/update_settings", json={"imgsz": 960})
        assert r.status_code == 200
        assert s.imgsz == 960

        r = client.post("/update_settings", json={"imgsz": "abc"})
        assert r.status_code == 400
        assert "imgsz" in r.json()["detail"].lower()
        assert s.imgsz == 960  # the bad value changed nothing
    finally:
        s.imgsz = original


# -------------------------------------- c) every pass sees the live imgsz
class _FakeTensor:
    """Just enough of a torch tensor for YoloDetector/make_predict_fn."""

    def __init__(self, values):
        self._values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self._values

    def __getitem__(self, item):
        return self._values[item]


class _FakeBox:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor([conf])
        self.cls = _FakeTensor([cls])


class _FakeBoxes:
    """Supports both access styles: array (.xyxy.cpu().numpy()) and iteration."""

    def __init__(self, items):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(_FakeBox(*item) for item in self._items)

    @property
    def xyxy(self):
        return _FakeTensor([item[0] for item in self._items])

    @property
    def conf(self):
        return _FakeTensor([item[1] for item in self._items])

    @property
    def cls(self):
        return _FakeTensor([item[2] for item in self._items])


class _FakeModel:
    """Fake Ultralytics model that records every imgsz it is called with."""

    names = {0: "drone"}

    def __init__(self, box=(100.0, 100.0, 112.0, 112.0), conf=0.30):
        self.calls = []
        self._box, self._conf = box, conf

    def predict(self, img, **kwargs):
        self.calls.append(int(kwargs["imgsz"]))
        result = SimpleNamespace(
            boxes=_FakeBoxes([(list(self._box), self._conf, 0)]),
            names=self.names,
        )
        return [result]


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
        incidents_dir=Path("/tmp/sv_test_imgsz_incidents"),
        upload_dir=Path("/tmp/sv_test_imgsz_uploads"),
        max_upload_mb=500,
        max_sources=100,
        panic_webhook_url="",
        cors_origins=("*",),
    )
    values.update(overrides)
    return Settings(**values)


def _source(kind="image", name="frame.png", fps=0.0):
    from backend.stream import SourceInfo

    return SourceInfo("src-1", name, kind, Path("/tmp/sv_test_imgsz_frame.png"), 640, 640, fps, 1)


def _processor(settings, model):
    from backend.detector import YoloDetector
    from backend.stream import FrameProcessor
    from backend.telemetry import TelemetryStore

    detector = YoloDetector(settings)
    detector._model = model  # inject the fake; never load real weights
    return FrameProcessor(detector, settings, TelemetryStore(60.0), _source())


def test_plain_and_refine_passes_receive_the_live_imgsz():
    settings = _settings(imgsz=960, refine=True, refine_thr=0.99)
    model = _FakeModel()
    processor = _processor(settings, model)

    processor.process(np.zeros((1280, 1280, 3), np.uint8), force_detect=True)

    # 1 plain call + 4 refine-crop calls (2 contexts x 2 variants)
    assert len(model.calls) >= 2, "plain pass and refine pass must both run"
    assert all(size == 960 for size in model.calls), model.calls


def test_tiling_pass_receives_the_live_imgsz():
    settings = _settings(imgsz=960, tiling=True, tile_size=640, tile_overlap=0.2)
    model = _FakeModel()
    processor = _processor(settings, model)

    processor.process(np.zeros((1280, 1280, 3), np.uint8), force_detect=True)

    assert len(model.calls) == 9  # 3 x 3 tiles on a 1280 frame
    assert all(size == 960 for size in model.calls), model.calls


# --------------------------------------------- d) no caching between calls
def test_imgsz_change_between_calls_is_not_cached():
    settings = _settings(imgsz=640)
    model = _FakeModel()
    processor = _processor(settings, model)
    frame = np.zeros((1280, 1280, 3), np.uint8)

    processor.process(frame, force_detect=True)
    assert model.calls == [640]
    assert processor.pre.size == 640  # letterbox follows the same value

    settings.imgsz = 960  # settings are mutable; changes apply immediately
    model.calls.clear()
    processor.process(frame, force_detect=True)
    assert model.calls == [960]
    assert processor.pre.size == 960  # ...and so does the letterbox


# ------------------------------------- e) old payloads keep working as-is
def test_old_payloads_still_work_and_leave_imgsz_alone(client):
    from backend.config import get_settings

    s = get_settings()
    originals = {"imgsz": s.imgsz, "conf": s.conf, "refine": s.refine, "tiling": s.tiling}
    try:
        r = client.post("/update_settings", json={"imgsz": 960})
        assert r.status_code == 200 and s.imgsz == 960

        # The payload the frontend has always sent (no imgsz).
        r = client.post("/update_settings", json={
            "conf": 0.3, "iou": 0.45, "refine": True, "tiling": True,
        })
        assert r.status_code == 200
        assert s.imgsz == 960
        assert s.conf == 0.3 and s.refine is True and s.tiling is True

        # Legacy fields still work and still leave imgsz alone.
        r = client.post("/update_settings", json={"clahe": False})
        assert r.status_code == 200 and s.imgsz == 960
        r = client.post("/update_settings", json={"denoise": True})
        assert r.status_code == 200 and s.imgsz == 960
    finally:
        client.post("/update_settings", json={
            "conf": originals["conf"], "refine": originals["refine"],
            "tiling": originals["tiling"], "imgsz": originals["imgsz"],
        })


# ------------------------------------- bonus: OOM surfaces a clear error
def test_cuda_oom_is_reported_with_the_imgsz_value():
    from backend.detector import ImgszOOM, YoloDetector

    class _OomModel(_FakeModel):
        def predict(self, img, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    settings = _settings(imgsz=1280)
    detector = YoloDetector(settings)
    detector._model = _OomModel()

    with pytest.raises(ImgszOOM) as excinfo:
        detector.predict(np.zeros((64, 64, 3), np.uint8), conf=0.2, imgsz=1280)
    assert str(excinfo.value) == "Out of memory at imgsz=1280, choose a smaller size"
