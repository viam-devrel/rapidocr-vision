"""devrel:rapidocr-vision:ocr: on-machine OCR vision service (RapidOCR / PP-OCR on onnxruntime).

get_detections* return one Detection per text line (or word, with word_boxes):
class_name = the text read, confidence = the recogniser score, box = axis-aligned bounds.
"""
import asyncio
import threading
import time
from typing import ClassVar, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from typing_extensions import Self
from viam.components.camera import Camera
from viam.logging import getLogger
from viam.media.utils.pil import viam_to_pil_image
from viam.media.video import ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import PointCloudObject, ResourceName
from viam.proto.service.vision import Classification, Detection
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.vision import Vision
from viam.services.vision.vision import CaptureAllResult
from viam.utils import ValueTypes, struct_to_dict

from ocr_engine import build_engine, parse_attrs, read

LOGGER = getLogger(__name__)


class OCR(Vision, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("devrel", "rapidocr-vision"), "ocr")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        self = super().new(config, dependencies)
        self._lock = threading.Lock()
        self._engine = None
        self._device_in_use = None
        self._warning = None
        self._error = None
        self._built_for = None
        self.last_ms = None
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return list(parse_attrs(struct_to_dict(config.attributes)).cameras), []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.settings = parse_attrs(struct_to_dict(config.attributes))
        self.deps = dependencies
        asyncio.get_running_loop().run_in_executor(None, self._ensure_engine)  # warm-up

    def _ensure_engine(self):
        """Builds the engine once per device; concurrent callers wait on the lock."""
        device = self.settings.device
        with self._lock:
            if self._engine is not None and self._built_for == device:
                return self._engine
            try:
                self._engine, self._device_in_use, self._warning = build_engine(device)
                self._built_for, self._error = device, None
                if self._warning:
                    LOGGER.warning(self._warning)
            except Exception as e:
                if device != "cpu":
                    msg = f"{device} failed ({e}); using CPU"
                    LOGGER.warning(msg)
                    try:
                        self._engine, self._device_in_use, _ = build_engine("cpu")
                        self._built_for, self._error, self._warning = device, None, msg
                        return self._engine
                    except Exception as e2:
                        e = e2
                LOGGER.error(f"engine build failed: {e}")
                self._engine, self._error = None, str(e)[-1500:]  # surfaced through do_command {"status": True}
                raise
            return self._engine

    def _camera(self, name: Optional[str]) -> Camera:
        if not self.settings.cameras:
            raise ValueError("no cameras configured: set the `cameras` attribute")
        name = name or self.settings.cameras[0]
        if name not in self.settings.cameras:
            raise ValueError(f"camera {name!r} is not in the `cameras` attribute")
        for rn, res in self.deps.items():
            if rn.name == name:
                return res
        raise ValueError(f"camera {name!r} was not found among dependencies")

    def _read(self, image: ViamImage) -> List[Detection]:
        engine = self._ensure_engine()
        arr = np.array(viam_to_pil_image(image).convert("RGB"))
        t = time.time()
        boxes = read(engine, arr, self.settings.min_confidence, self.settings.word_boxes)
        self.last_ms = round((time.time() - t) * 1000)
        return [Detection(x_min=b.x_min, y_min=b.y_min, x_max=b.x_max, y_max=b.y_max,
                          confidence=b.score, class_name=b.text) for b in boxes]

    async def _grab(self, camera_name: Optional[str]) -> ViamImage:
        cam = self._camera(camera_name)
        name = camera_name or self.settings.cameras[0]
        images, _ = await cam.get_images()
        if not images:
            raise ValueError(f"camera {name!r} returned no images")
        for img in images:
            if img.mime_type != "image/vnd.viam.dep":
                return img
        raise ValueError(f"camera {name!r} returned only depth images")

    async def get_detections(self, image: ViamImage, *, extra=None, timeout=None) -> List[Detection]:
        return await asyncio.get_running_loop().run_in_executor(None, self._read, image)

    async def get_detections_from_camera(self, camera_name: str, *, extra=None, timeout=None) -> List[Detection]:
        return await self.get_detections(await self._grab(camera_name))

    async def capture_all_from_camera(self, camera_name: str, return_image: bool = False, return_classifications: bool = False,
                                      return_detections: bool = False, return_object_point_clouds: bool = False, *,
                                      extra=None, timeout=None) -> CaptureAllResult:
        img = await self._grab(camera_name)
        dets = await self.get_detections(img) if return_detections else None
        return CaptureAllResult(image=img if return_image else None, detections=dets)

    async def get_classifications(self, image: ViamImage, count: int, *, extra=None, timeout=None) -> List[Classification]:
        raise NotImplementedError("OCR returns detections; use get_detections")

    async def get_classifications_from_camera(self, camera_name: str, count: int, *, extra=None, timeout=None) -> List[Classification]:
        raise NotImplementedError("OCR returns detections; use get_detections_from_camera")

    async def get_detections_3d(self, camera_name: str, *, extra=None, timeout=None):
        raise NotImplementedError("OCR has no 3D detections")

    async def get_object_point_clouds(self, camera_name: str, *, extra=None, timeout=None) -> List[PointCloudObject]:
        raise NotImplementedError("OCR has no point clouds")

    async def get_properties(self, *, extra=None, timeout=None) -> Vision.Properties:
        return Vision.Properties(classifications_supported=False, detections_supported=True,
                                 object_point_clouds_supported=False)

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout=None, **kwargs) -> Mapping[str, ValueTypes]:
        if "status" in command:
            return {"engine_loaded": self._engine is not None, "device": self._device_in_use,
                    "warning": self._warning, "error": self._error, "last_read_ms": self.last_ms}
        raise NotImplementedError(f"unknown command {list(command)}")
