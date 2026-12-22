import asyncio
import subprocess
import sys
from pathlib import Path

import pytest
import pytest_asyncio
from viam.components.camera import Camera
from viam.media.video import ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.utils import dict_to_struct

from models.ocr import OCR

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests/fixtures/junk_envelope.png"


class FakeCamera(Camera):
    images = None

    def __init__(self):
        super().__init__("cam")

    async def get_images(self, *, filter_source_names=None, extra=None, timeout=None, **kw):
        if self.images is not None:
            return self.images, None
        return [ViamImage(FIXTURE.read_bytes(), "image/png")], None

    async def get_image(self, *a, **k): raise NotImplementedError
    async def get_point_cloud(self, *a, **k): raise NotImplementedError
    async def get_properties(self, *a, **k): raise NotImplementedError


def cfg(attrs):
    return ComponentConfig(name="ocr", attributes=dict_to_struct(attrs))


def make(attrs, cams=True):
    deps = {ResourceName(namespace="rdk", type="component", subtype="camera", name="cam"): FakeCamera()} if cams else {}
    return OCR.new(cfg(attrs), deps)


@pytest_asyncio.fixture
async def svc():
    return make({"cameras": ["cam"]})


@pytest_asyncio.fixture
async def svc_no_cams():
    return make({}, cams=False)


@pytest_asyncio.fixture
async def svc_cuda():
    return make({"cameras": ["cam"], "device": "cuda"})


async def test_detections_from_camera(svc):
    dets = await svc.get_detections_from_camera("")
    assert "ACT NOW - LIMITED OFFER" in [d.class_name for d in dets]
    assert all(0 < d.confidence <= 1 for d in dets)


async def test_unknown_camera(svc):
    with pytest.raises(ValueError, match="nope"):
        await svc.get_detections_from_camera("nope")


async def test_no_cameras_configured(svc_no_cams):
    with pytest.raises(ValueError, match="cameras"):
        await svc_no_cams.get_detections_from_camera("")


async def test_capture_all(svc):
    r = await svc.capture_all_from_camera("cam", return_image=True, return_detections=True)
    assert r.image is not None and r.detections


async def test_status_and_unimplemented(svc):
    await svc.get_detections_from_camera("")
    st = await svc.do_command({"status": True})
    assert st["engine_loaded"] and st["device"] == "cpu" and st["last_read_ms"] is not None
    with pytest.raises(NotImplementedError):
        await svc.get_classifications(ViamImage(b"", "image/png"), 1)


async def test_cuda_request_on_cpu_host_still_serves(svc_cuda):
    assert await svc_cuda.get_detections_from_camera("")
    st = await svc_cuda.do_command({"status": True})
    assert st["device"] == "cpu" and "cuda" in st["warning"].lower()


async def test_concurrent_first_reads_build_one_engine(svc, monkeypatch):
    n = 0
    real = sys.modules["models.ocr"].build_engine

    def counting(device):
        nonlocal n
        n += 1
        return real(device)

    monkeypatch.setattr("models.ocr.build_engine", counting)
    await asyncio.gather(*(svc.get_detections_from_camera("") for _ in range(3)))
    assert n <= 1  # reconfigure's warm-up may already have built it


def test_validate_config_rejects_bad_device():
    with pytest.raises(ValueError, match="device"):
        OCR.validate_config(cfg({"device": "gpu"}))


def test_selftest_cli():
    r = subprocess.run([sys.executable, str(ROOT / "src/main.py"), "--selftest", str(FIXTURE)],
                       capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr
    assert "LIMITED" in r.stdout


async def test_camera_returning_no_images(svc):
    next(iter(svc.deps.values())).images = []
    with pytest.raises(ValueError, match="returned no images"):
        await svc.get_detections_from_camera("cam")


async def test_depth_image_skipped(svc):
    cam = next(iter(svc.deps.values()))
    cam.images = [ViamImage(b"", "image/vnd.viam.dep"), ViamImage(FIXTURE.read_bytes(), "image/png")]
    assert await svc.get_detections_from_camera("cam")
    cam.images = [ViamImage(b"", "image/vnd.viam.dep")]
    with pytest.raises(ValueError, match="cam"):
        await svc.get_detections_from_camera("cam")


async def test_failed_cuda_build_falls_back_to_cpu(monkeypatch):
    real = sys.modules["models.ocr"].build_engine

    def flaky(device):
        if device == "cuda":
            raise RuntimeError("boom")
        return real(device)

    monkeypatch.setattr("models.ocr.build_engine", flaky)
    s = make({"cameras": ["cam"], "device": "cuda"})
    assert await s.get_detections_from_camera("")
    st = await s.do_command({"status": True})
    assert st["device"] == "cpu" and "cuda failed (boom); using CPU" in st["warning"] and st["error"] is None
