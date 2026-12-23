# Model devrel:rapidocr-vision:ocr

A vision service (`rdk:service:vision`) that reads text in camera images on the machine, with no cloud service or API key. It uses [RapidOCR](https://github.com/RapidAI/RapidOCR) (PP-OCR models) on onnxruntime. Each detection is a piece of text: `class_name` is the text read, `confidence` is the recognition score, and the box is the axis-aligned bounds in pixels.

## Configuration

```json
{
  "name": "ocr",
  "api": "rdk:service:vision",
  "model": "devrel:rapidocr-vision:ocr",
  "attributes": {
    "cameras": ["cam"],
    "min_confidence": 0.5,
    "device": "auto"
  }
}
```

| Attribute | Type | Default | Description |
|---|---|---|---|
| `cameras` | list of strings | `[]` | Cameras the service can read from. They become dependencies. The first is the default for `*_from_camera` calls. Required for those calls. |
| `min_confidence` | number, 0 to 1 | `0.5` | Detections scoring below this are dropped. |
| `device` | string | `"cpu"` | One of `cpu`, `cuda`, `coreml`, `auto`. See Devices. |
| `word_boxes` | boolean | `false` | Return one detection per word instead of one per line. |

## Output

By default there is one detection per text line. With `word_boxes: true` there is one per word. Detections below `min_confidence` are omitted, and an image with no readable text returns an empty list.

Supported calls: `GetDetections`, `GetDetectionsFromCamera`, `CaptureAllFromCamera` (image and detections), `GetProperties`. Classifications, 3D detections and point clouds are not implemented.

## Examples

TypeScript:

```ts
import { VisionClient } from '@viamrobotics/sdk';

const ocr = new VisionClient(machine, 'ocr');
const dets = await ocr.getDetectionsFromCamera('cam');
const text = dets.map((d) => d.className);
```

Python:

```python
from viam.services.vision import VisionClient

ocr = VisionClient.from_robot(machine, "ocr")
dets = await ocr.get_detections_from_camera("cam")
text = [d.class_name for d in dets]
```

## Read a crop, not the whole frame

Text has to be large in the image the service reads. In the simulated scene, a 1280×720 table camera returned nothing for the whole frame at `min_confidence` 0.8, because the envelope text was small in that frame. The same text read correctly from a crop of one envelope. Give the service an image where the text fills a good part of the frame:

- Point a camera close to the text, such as a wrist camera above the object.
- Crop with a `transform` camera and use it as the service's camera. Values between 0 and 1 are fractions of the image. Values above 1 are pixels:

  ```json
  {
    "name": "cam-crop",
    "api": "rdk:component:camera",
    "model": "transform",
    "attributes": {
      "source": "cam",
      "pipeline": [
        { "type": "crop", "attributes": { "x_min_px": 0.25, "y_min_px": 0.4, "x_max_px": 0.6, "y_max_px": 0.8 } }
      ]
    }
  }
  ```

- Crop in your own code, for example to a box from an object detector, and send the crop with `GetDetections`.

## DoCommand

`{"status": true}` returns:

| Field | Meaning |
|---|---|
| `engine_loaded` | `true` once the OCR engine has been built. |
| `device` | Device in use: `cpu`, `cuda` or `coreml`. `null` before the engine loads. |
| `warning` | Set if the requested device could not be used and the service fell back to CPU. |
| `error` | The last engine build error, or `null`. |
| `last_read_ms` | Time of the most recent read in milliseconds, or `null`. |

The engine builds in the background on start and when `device` changes. The first read waits for it.

## Devices

- `cpu`: always available.
- `cuda`: not available in 0.1.0 (planned for 0.2.0). The service logs a warning and runs on CPU.
- `coreml`: macOS only, opt-in. It was slower than CPU for small crops (377 to 475 ms against 70 to 180 ms measured, and 3.2 s for the first call), so `auto` never selects it.
- `auto`: CUDA when a build with CUDA is available (from 0.2.0), otherwise CPU.
- Requesting a device that is not available falls back to CPU and sets `warning`.
- linux/arm64 and darwin/arm64 run on CPU. Jetson runs the CPU build for now.

## Limits

- The default models read Chinese and English.
- Text it cannot read returns nothing rather than a guess.
- `min_confidence` 0.8 worked in the simulated scene described in the README (15/15 with rapidocr 3.10.1); real-world text has not been tested.
