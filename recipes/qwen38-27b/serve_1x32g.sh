#!/usr/bin/env bash
# Single 32 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (RTX 5090 / V100-32G).
# Full Multimodal Vision + Reasoning (<think>) + Tool Calling enabled across all presets.
#
# Built-in PRESET options:
#   PRESET=64k       64K context in BF16 KV (~30.3 GiB peak, ~2.6x concurrency headroom)
#   PRESET=128k      (default) 128K context in native BF16 KV on a single 32 GB GPU
#   PRESET=256k      Experimental 256K context on a single 32 GB GPU using FP8 KV cache

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

PRESET="${PRESET:-128k}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"
export TP_SIZE="${TP_SIZE:-1}"
export DP_SIZE="${DP_SIZE:-1}"

case "$PRESET" in
    64k)
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        ;;
    128k)
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        ;;
    256k|256k_fp8kv)
        export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        ;;
    *)
        echo "Unknown PRESET=$PRESET for serve_1x32g.sh (expected: 64k, 128k, 256k)" >&2
        exit 2
        ;;
esac

export DEFAULT_GPU_MEMORY_UTILIZATION="0.92"
exec bash "$HERE/../common/serve_common.sh" "$@"
