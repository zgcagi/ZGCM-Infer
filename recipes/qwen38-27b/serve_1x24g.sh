#!/usr/bin/env bash
# Single 24 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (RTX 3090 / RTX 4090 / L4 / A10G).
# Reasoning (<think>) and tool calling (qwen3_coder) are enabled across all presets.
#
# Built-in PRESET options:
#   PRESET=32k        (default) 32K context, BF16 KV, text + reasoning + tool calling (~21.6 GiB peak)
#   PRESET=64k        64K context using FP8 KV cache, text + reasoning + tool calling (~21.7 GiB peak)
#   PRESET=multimodal 16K context with Vision + FP8 KV enabled on a single 24 GB GPU
#   PRESET=low_vram   Desktop / WSL2 24 GB card where display/OS uses 1-2 GiB (16K, FP8 KV, eager)

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

PRESET="${PRESET:-32k}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"
export TP_SIZE="${TP_SIZE:-1}"
export DP_SIZE="${DP_SIZE:-1}"

case "$PRESET" in
    32k)
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        export TEXT_ONLY="${TEXT_ONLY:-1}"
        ;;
    64k|64k_fp8kv)
        export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        export TEXT_ONLY="${TEXT_ONLY:-1}"
        ;;
    multimodal|vision)
        export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
        export TEXT_ONLY="${TEXT_ONLY:-0}"
        if [[ -z "${MM_LIMIT:-}" ]]; then
            export MM_LIMIT='{"image":4,"video":0}'
        fi
        export MM_MAX_PIXELS="${MM_MAX_PIXELS:-524288}"
        ;;
    low_vram|wsl|desktop)
        export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
        export TEXT_ONLY="${TEXT_ONLY:-1}"
        export ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
        ;;
    *)
        echo "Unknown PRESET=$PRESET for serve_1x24g.sh (expected: 32k, 64k, multimodal, low_vram)" >&2
        exit 2
        ;;
esac

export DEFAULT_GPU_MEMORY_UTILIZATION="0.92"
exec bash "$HERE/../common/serve_common.sh" "$@"
