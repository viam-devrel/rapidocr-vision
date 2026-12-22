from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ocr_engine import Settings, build_engine, engine_params, parse_attrs, read

FIX = Path(__file__).parent / "fixtures"


def test_defaults():
    s = parse_attrs({"cameras": ["cam"]})
    assert s == Settings(cameras=("cam",), min_confidence=0.5, device="cpu", word_boxes=False)


@pytest.mark.parametrize("attrs,name", [
    ({"device": "gpu"}, "device"), ({"cameras": "cam"}, "cameras"),
    ({"min_confidence": "high"}, "min_confidence"), ({"min_confidence": 1.5}, "min_confidence"),
    ({"word_boxes": "yes"}, "word_boxes")])
def test_bad_attrs(attrs, name):
    with pytest.raises(ValueError, match=name):
        parse_attrs(attrs)


def test_cuda_missing_falls_back():
    params, warn = engine_params("cuda", ["CPUExecutionProvider"])
    assert not params.get("EngineConfig.onnxruntime.use_cuda") and "cuda" in warn.lower()


def test_auto_prefers_cuda_never_coreml():
    assert engine_params("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"])[0]["EngineConfig.onnxruntime.use_cuda"] is True
    p, w = engine_params("auto", ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert not p.get("EngineConfig.onnxruntime.use_coreml") and w is None


def test_read_lines_and_words():
    eng, dev, _ = build_engine("cpu")
    img = np.array(Image.open(FIX / "junk_envelope.png").convert("RGB"))
    lines = [b.text for b in read(eng, img, 0.5, False)]
    assert "ACT NOW - LIMITED OFFER" in lines and dev == "cpu"
    words = [b.text for b in read(eng, img, 0.5, True)]
    assert {"ACT", "NOW", "LIMITED", "OFFER"} <= set(words)
    assert all(isinstance(b.x_min, int) and b.x_min < b.x_max for b in read(eng, img, 0.5, True))


def test_blank_image_is_empty():
    eng, _, _ = build_engine("cpu")
    assert read(eng, np.array(Image.open(FIX / "blank.png").convert("RGB")), 0.5, False) == []


def test_min_confidence_filters():
    eng, _, _ = build_engine("cpu")
    img = np.array(Image.open(FIX / "junk_envelope.png").convert("RGB"))
    assert read(eng, img, 1.01, False) == []
