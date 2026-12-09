#!/usr/bin/env bash
# Single Hopper 80 GB W4A8 convenience wrapper -> recipes/qwen38-27b/serve_1x80g.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export ZGCM_INFER_MXFP4_MODE="${ZGCM_INFER_MXFP4_MODE:-w4a8}"
export ZGCM_INFER_W8_BACKEND="${ZGCM_INFER_W8_BACKEND:-humming}"
export ZGCM_INFER_W4A8_SCALE_MODE="${ZGCM_INFER_W4A8_SCALE_MODE:-row}"
exec bash "$HERE/../recipes/qwen38-27b/serve_1x80g.sh" "$@"
