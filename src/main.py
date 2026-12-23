import asyncio
import json
import signal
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


async def serve() -> None:
    # The SDK's grpclib server answers SIGTERM by closing the listener, then waits for open connections.
    # viam-server keeps its connection open, so on Python 3.12 the module hung until SIGKILL.
    # Cancel the serve task instead; Module.start's finally still runs Module.stop.
    task = asyncio.ensure_future(Module.run_from_registry())
    await asyncio.sleep(0)  # let the SDK install its signal handlers, then replace them
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    asyncio.run(serve())
