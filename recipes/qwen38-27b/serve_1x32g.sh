#!/usr/bin/env bash
# Single 32 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (128K context).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"
export TP_SIZE="${TP_SIZE:-1}"
export DP_SIZE="${DP_SIZE:-1}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"

exec bash "$HERE/../common/serve_common.sh" "$@"
