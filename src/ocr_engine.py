"""Pure OCR logic (no Viam imports): attribute parsing, engine setup, reading."""
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from rapidocr import RapidOCR

DEVICES = ("cpu", "cuda", "coreml", "auto")
_CUDA = "EngineConfig.onnxruntime.use_cuda"
_COREML = "EngineConfig.onnxruntime.use_coreml"
_PROVIDER = {"CUDAExecutionProvider": "cuda", "CoreMLExecutionProvider": "coreml"}


@dataclass(frozen=True)
class Settings:
    cameras: tuple[str, ...]
    min_confidence: float
    device: str
    word_boxes: bool


def parse_attrs(attrs: Mapping[str, Any]) -> Settings:
    cameras = attrs.get("cameras", [])
    if not isinstance(cameras, (list, tuple)) or not all(isinstance(c, str) for c in cameras):
        raise ValueError("cameras must be a list of strings")
    conf = attrs.get("min_confidence", 0.5)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise ValueError("min_confidence must be a number between 0 and 1")
    device = attrs.get("device", "cpu")
    if device not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}")
    word_boxes = attrs.get("word_boxes", False)
    if not isinstance(word_boxes, bool):
        raise ValueError("word_boxes must be a boolean")
    return Settings(tuple(cameras), float(conf), device, word_boxes)


def engine_params(device: str, available: Sequence[str]) -> tuple[dict, str | None]:
    """rapidocr params for `device`, plus a warning if it can't be met (params are then CPU's)."""
    if device == "cuda" and "CUDAExecutionProvider" in available:
        return {_CUDA: True}, None
    if device == "coreml" and "CoreMLExecutionProvider" in available:
        return {_COREML: True}, None
    if device == "auto":
        # CoreML is never picked automatically: it can be slower than CPU for OCR models.
        return ({_CUDA: True} if "CUDAExecutionProvider" in available else {}), None
    if device == "cpu":
        return {}, None
    return {}, f"{device} requested but onnxruntime has no {device} provider; using CPU"


def build_engine(device: str) -> tuple[RapidOCR, str, str | None]:
    """Returns (engine, device actually in use, warning)."""
    import onnxruntime

    params, warning = engine_params(device, onnxruntime.get_available_providers())
    engine = RapidOCR(params={**params, "Global.log_level": "error"})  # rapidocr resets its logger level on init
    # models load lazily and a blank image stops after detection: draw text so det, cls and rec all load
    warm = np.full((64, 160, 3), 255, np.uint8)
    cv2.putText(warm, "OCR", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    engine(warm)
    # all three models share the providers config, so the detector's session speaks for them
    providers = engine.text_det.session.session.get_providers()
    actual = _PROVIDER.get(providers[0], "cpu")
    wanted = "cuda" if params.get(_CUDA) else "coreml" if params.get(_COREML) else "cpu"
    if actual != wanted:
        warning = f"{wanted} requested but onnxruntime is using {actual.upper()}"
        if wanted == "cuda":
            warning += ": install CUDA 12 and cuDNN 9 on the host"
    return engine, actual, warning


@dataclass
class Box:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    text: str
    score: float


def _box(points, text: str, score: float) -> Box:
    p = np.asarray(points)
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return Box(int(x0), int(y0), int(x1), int(y1), str(text), float(score))


def read(engine: RapidOCR, image: np.ndarray, min_confidence: float, word_boxes: bool) -> list[Box]:
    res = engine(image[:, :, ::-1], return_word_box=word_boxes)
    if res.boxes is None:
        return []
    if word_boxes:
        out = [_box(b, t, s) for line in res.word_results for t, s, b in line]
    else:
        out = [_box(b, t, s) for b, t, s in zip(res.boxes, res.txts, res.scores)]
    return [b for b in out if b.score >= min_confidence]
