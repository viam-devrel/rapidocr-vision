# rapidocr-vision

Offline OCR as a Viam vision service. It reads text in camera images with [RapidOCR](https://github.com/RapidAI/RapidOCR) (PP-OCR models on onnxruntime), on CPU or on an NVIDIA GPU where CUDA is available. No cloud service or API key.

Model: `devrel:rapidocr-vision:ocr` (API `rdk:service:vision`). Configuration, attributes and examples are in [devrel_rapidocr-vision_ocr.md](devrel_rapidocr-vision_ocr.md).

## Platforms

| Platform | Backend | Package size |
|---|---|---|
| linux/amd64 | CUDA if the host has CUDA 12 and cuDNN 9, otherwise CPU | about 390 MB (local Docker build) |
| linux/arm64 | CPU | see release assets |
| darwin/arm64 | CPU; CoreML opt-in | about 96 MB |

Jetson runs the CPU build for now.

## Results

An earlier prototype of this service ran as an inline module with `rapidocr_onnxruntime` 1.4.4 in an Isaac Sim chores scene (an xArm6 sorting junk mail). Five envelopes, three runs each, a table camera with a wrist-camera retry for unreadable crops: 15/15 correct at `min_confidence` 0.8, about 0.3 s per read on the sim host CPU. The gate was tuned on that one scene; real mail is untested.

The module now uses `rapidocr` 3.10.1. On the same scene crops, on a Mac CPU:

- It keeps spaces: "ACT NOW - LIMITED OFFER" (0.95), "J. SMITH" (0.94), "ACME BILL" (0.99).
- It returns nothing for an unreadable crop, where 1.4.4 returned CJK noise.
- On one whole-frame shot it read "FREI" (0.77) where 1.4.4 read "FREE!".
- Read time was 70 to 180 ms per crop on CPU. CoreML took 377 to 475 ms (3.2 s on the first call).

Results for the published module on the sim will be added after its sim run.

## Build locally

```sh
./setup.sh && ./build.sh
```

This produces `dist/main` and `dist/archive.tar.gz`. `dist/main --selftest <image>` reads an image, prints the device and the text found as JSON, and exits non-zero if no text was found.

## Release

Push a version tag, for example `0.1.0`, or `0.1.0-rc1` for a pre-release. The workflow builds each platform, runs the tests and a self-test, then uploads with the Viam CLI. The repository secrets `viam_key_id` and `viam_key_value` hold a Viam organization API key. A failed or partial publish gets a new version; do not reuse one.

## License

Copyright 2026 Viam Inc. Licensed under the Apache License 2.0; see [LICENSE](LICENSE).
