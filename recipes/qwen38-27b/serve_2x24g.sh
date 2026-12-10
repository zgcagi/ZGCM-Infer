#!/usr/bin/env bash
# Dual 24 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (2x RTX 3090 / 2x RTX 4090 / 2x L4 / 2x A10G).
#
# Built-in TOPOLOGY options:
#   TOPOLOGY=tp2     (default) Tensor-parallel across 2 GPUs: ~8.7 GiB weights/GPU, >12 GiB KV/GPU,
#                    unlocking full Multimodal Vision + 128K context (set KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=262144 for 256K).
#                    Note: if consumer PCIe motherboard hangs during NCCL init, prepend NCCL_P2P_DISABLE=1.
#   TOPOLOGY=dp2     Zero-communication DP2 (2 independent single-GPU replicas, 32K default or 64K w/ KV_CACHE_DTYPE=fp8).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

TOPOLOGY="${TOPOLOGY:-tp2}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"

case "$TOPOLOGY" in
    tp2)
        export TP_SIZE="${TP_SIZE:-2}"
        export DP_SIZE="${DP_SIZE:-1}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        export TEXT_ONLY="${TEXT_ONLY:-0}"
        ;;
    dp2)
        export TP_SIZE="${TP_SIZE:-1}"
        export DP_SIZE="${DP_SIZE:-2}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        export TEXT_ONLY="${TEXT_ONLY:-1}"
        ;;
    *)
        echo "Unknown TOPOLOGY=$TOPOLOGY for serve_2x24g.sh (expected: tp2 or dp2)" >&2
        exit 2
        ;;
esac

export DEFAULT_GPU_MEMORY_UTILIZATION="0.92"
exec bash "$HERE/../common/serve_common.sh" "$@"
