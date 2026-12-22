#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# onedir: the module runs from its unpacked package folder, so starts skip onefile's per-start extraction to a temp dir.
.venv/bin/pyinstaller --onedir --noconfirm --name main --paths src \
  --collect-all rapidocr --collect-all onnxruntime \
  src/main.py
tar -czf dist/archive.tar.gz meta.json dist/main
