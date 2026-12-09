#!/usr/bin/env bash
# Single 80 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (full 256K context).
# On Hopper SM90 (H100/H200/H800), defaults to W4A8 (MXFP4 x dynamic per-token FP8 E4M3 + Humming W8A16,
# prefix caching enabled, 8192-token prefill budget).
# On non-Hopper 80 GB GPUs (e.g. A100), gracefully falls back to auto (W4A16).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"
if [[ -z "${ZGCM_INFER_MXFP4_MODE:-}" ]]; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    if [[ "$cap" == "9.0" || -z "$cap" ]]; then
        export ZGCM_INFER_MXFP4_MODE="w4a8"
    else
        echo "[zgcm-infer] Detected SM${cap} (non-Hopper); defaulting ZGCM_INFER_MXFP4_MODE=auto (W4A16). Set ZGCM_INFER_MXFP4_MODE explicitly to override." >&2
        export ZGCM_INFER_MXFP4_MODE="auto"
    fi
fi

export TP_SIZE="${TP_SIZE:-1}"
export DP_SIZE="${DP_SIZE:-1}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"

export ZGCM_INFER_W8_BACKEND="${ZGCM_INFER_W8_BACKEND:-humming}"
export ZGCM_INFER_W4A8_SCALE_MODE="${ZGCM_INFER_W4A8_SCALE_MODE:-row}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"

exec bash "$HERE/../common/serve_common.sh" "$@"
