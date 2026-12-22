#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/pyinstaller --onefile --name main --paths src \
  --collect-all rapidocr --collect-all onnxruntime \
  src/main.py
tar -czf dist/archive.tar.gz meta.json dist/main
