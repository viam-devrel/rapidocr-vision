#!/usr/bin/env bash
# Fail if the onnxruntime CUDA provider libs are missing from the onefile bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
listing=$(.venv/bin/python -m PyInstaller.utils.cliutils.archive_viewer -l -r dist/main 2>&1 || true)
for lib in libonnxruntime_providers_cuda.so libonnxruntime_providers_shared.so; do
  grep -q "$lib" <<<"$listing" || { echo "MISSING from bundle: $lib" >&2; exit 1; }
  echo "found $lib"
done
