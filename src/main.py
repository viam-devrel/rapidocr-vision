import asyncio
import json
import sys

import numpy as np
from PIL import Image
from viam.module.module import Module

from models.ocr import OCR  # noqa: F401  (importing registers the model)


def selftest(path: str) -> int:
    from ocr_engine import build_engine, read
    engine, device, warning = build_engine("auto")
    texts = [b.text for b in read(engine, np.array(Image.open(path).convert("RGB")), 0.5, False)]
    print(json.dumps({"device": device, "warning": warning, "texts": texts}))
    return 0 if texts else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    asyncio.run(Module.run_from_registry())
