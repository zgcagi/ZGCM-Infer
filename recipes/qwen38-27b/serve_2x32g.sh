#!/usr/bin/env bash
# Dual 32 GB GPU recipe for ZGCM-1.5 / Qwen3.8-27B MXFP4 (2x RTX 5090 / 2x 32 GB workstation).
#
# Built-in TOPOLOGY options:
#   TOPOLOGY=dp2     (default) Zero-communication TP=1 x DP=2 (64K multimodal;
#                    add KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=262144 for dual-replica 256K)
#   TOPOLOGY=tp2     TP=2 x DP=1 for full 256K context in native BF16 KV (~40+ GiB combined KV cache)

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

TOPOLOGY="${TOPOLOGY:-dp2}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-qwen38_27b}"

case "$TOPOLOGY" in
    dp2)
        export TP_SIZE="${TP_SIZE:-1}"
        export DP_SIZE="${DP_SIZE:-2}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        ;;
    tp2)
        export TP_SIZE="${TP_SIZE:-2}"
        export DP_SIZE="${DP_SIZE:-1}"
        export MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
        export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
        export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        ;;
    *)
        echo "Unknown TOPOLOGY=$TOPOLOGY for serve_2x32g.sh (expected: dp2 or tp2)" >&2
        exit 2
        ;;
esac

export DEFAULT_GPU_MEMORY_UTILIZATION="0.92"
exec bash "$HERE/../common/serve_common.sh" "$@"
