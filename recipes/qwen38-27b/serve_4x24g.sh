#!/usr/bin/env bash
# Quad 24 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (4x RTX 4090 / 4x RTX 3090 / 4x L4 / 4x A10G).
#
# Built-in TOPOLOGY options:
#   TOPOLOGY=tp2_dp2 (default) 2 replicas x TP=2: full Multimodal Vision + 128K context (~12.3 GiB KV/GPU).
#                    Prepend NCCL_P2P_DISABLE=1 on consumer PCIe hosts without ACS/P2P support.
#   TOPOLOGY=dp4     4 zero-communication single-GPU replicas (32K default; add KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=65536 for 64K).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

TOPOLOGY="${TOPOLOGY:-tp2_dp2}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"

case "$TOPOLOGY" in
    tp2_dp2)
        export TP_SIZE="${TP_SIZE:-2}"
        export DP_SIZE="${DP_SIZE:-2}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        export TEXT_ONLY="${TEXT_ONLY:-0}"
        ;;
    dp4)
        export TP_SIZE="${TP_SIZE:-1}"
        export DP_SIZE="${DP_SIZE:-4}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
        export TEXT_ONLY="${TEXT_ONLY:-1}"
        ;;
    *)
        echo "Unknown TOPOLOGY=$TOPOLOGY for serve_4x24g.sh (expected: tp2_dp2 or dp4)" >&2
        exit 2
        ;;
esac

export DEFAULT_GPU_MEMORY_UTILIZATION="0.92"
exec bash "$HERE/../common/serve_common.sh" "$@"
