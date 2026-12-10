#!/usr/bin/env bash
# Shared vLLM launcher helper for ZGCM-Infer serving recipes.
# All parameters can be overridden via environment variables or extra CLI args.

set -euo pipefail

MODEL="${1:-${MODEL_PATH:-}}"
if [[ -z "$MODEL" ]]; then
    echo "Usage: $0 <model_path_or_hf_id> [extra vllm serve args...]" >&2
    exit 2
fi
shift || true

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-zgcm-1.5}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
USER_SET_MEM_UTIL="${GPU_MEMORY_UTILIZATION:+1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-${DEFAULT_GPU_MEMORY_UTILIZATION:-0.90}}"
AUTO_VRAM_GUARD="${AUTO_VRAM_GUARD:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
TEXT_ONLY="${TEXT_ONLY:-0}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
LOAD_STRATEGY="${LOAD_STRATEGY:-prefetch}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
MM_MIN_PIXELS="${MM_MIN_PIXELS:-65536}"
MM_MAX_PIXELS="${MM_MAX_PIXELS:-1048576}"
if [[ -z "${MM_LIMIT:-}" ]]; then
    MM_LIMIT='{"image":128,"video":0}'
fi
GDN_PREFILL_BACKEND="${GDN_PREFILL_BACKEND:-auto}"

# Desktop / WSL2 VRAM guard: if display/OS processes already occupy part of GPU memory
# and GPU_MEMORY_UTILIZATION was not manually pinned, clamp utilization below current free ratio
# so vLLM never aborts at startup with "Free memory on device is less than desired utilization".
if [[ "$AUTO_VRAM_GUARD" == "1" && -z "$USER_SET_MEM_UTIL" ]]; then
    mem_line="$(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    if [[ "$mem_line" =~ ^([0-9]+),([0-9]+)$ ]]; then
        free_mib="${BASH_REMATCH[1]}"
        total_mib="${BASH_REMATCH[2]}"
        if (( total_mib > 0 )); then
            adjusted="$(awk -v f="$free_mib" -v t="$total_mib" -v u="$GPU_MEMORY_UTILIZATION" 'BEGIN {
                free_ratio = f / t;
                safe = free_ratio - 0.03;
                if (free_ratio < u + 0.01 && safe >= 0.75 && safe < u) {
                    printf "%.2f", safe;
                }
            }')"
            if [[ -n "$adjusted" ]]; then
                echo "[zgcm-infer] Detected ${free_mib}/${total_mib} MiB free VRAM (desktop/shared GPU); adjusting GPU_MEMORY_UTILIZATION ${GPU_MEMORY_UTILIZATION} -> ${adjusted}." >&2
                GPU_MEMORY_UTILIZATION="$adjusted"
            fi
        fi
    fi
fi

# Raise open-file limit for high-concurrency / multi-replica serving.
ulimit -n 65535 2>/dev/null || true

export ZGCM_INFER_MXFP4_MODE="${ZGCM_INFER_MXFP4_MODE:-auto}"
if [[ "$ZGCM_INFER_MXFP4_MODE" == "w4a8" ]]; then
    export ZGCM_INFER_W8_BACKEND="${ZGCM_INFER_W8_BACKEND:-humming}"
else
    export ZGCM_INFER_W8_BACKEND="${ZGCM_INFER_W8_BACKEND:-auto}"
fi
export ZGCM_INFER_W4A8_SCALE_MODE="${ZGCM_INFER_W4A8_SCALE_MODE:-row}"
export ZGCM_INFER_MODEL_PROFILE="${ZGCM_INFER_MODEL_PROFILE:-auto}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# vLLM 0.31 may resolve its AOT directory before loading general plugins.
# Isolate cache namespace by active precision profile before frontend imports vLLM.
case "${ZGCM_INFER_DISABLE:-0}" in
    1|true|True|TRUE|yes|Yes|YES) ;;
    *) VLLM_CACHE_ROOT="$(python -m zgcm_infer.cache_root)"; export VLLM_CACHE_ROOT ;;
esac

extra_args=()
if [[ "$KV_CACHE_DTYPE" != "auto" ]]; then
    extra_args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
fi

if [[ "$ENABLE_PREFIX_CACHING" == "0" ]]; then
    extra_args+=(--no-enable-prefix-caching)
elif [[ "$ENABLE_PREFIX_CACHING" == "1" ]]; then
    extra_args+=(--enable-prefix-caching)
fi

if [[ "$ENFORCE_EAGER" == "1" ]]; then
    extra_args+=(--enforce-eager)
fi

if [[ "$TEXT_ONLY" == "1" ]]; then
    extra_args+=(--language-model-only)
else
    extra_args+=(
        --limit-mm-per-prompt "$MM_LIMIT"
        --mm-processor-kwargs "{\"min_pixels\":${MM_MIN_PIXELS},\"max_pixels\":${MM_MAX_PIXELS}}"
    )
fi

if [[ -n "$REASONING_PARSER" && "$REASONING_PARSER" != "none" ]]; then
    extra_args+=(--reasoning-parser "$REASONING_PARSER")
fi

if [[ -n "$TOOL_CALL_PARSER" && "$TOOL_CALL_PARSER" != "none" ]]; then
    extra_args+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
fi

if [[ "$GDN_PREFILL_BACKEND" == "triton" ]]; then
    extra_args+=(--additional-config '{"gdn_prefill_backend":"triton"}')
fi

if [[ -n "$LOAD_STRATEGY" && "$LOAD_STRATEGY" != "auto" && "$LOAD_STRATEGY" != "none" ]]; then
    extra_args+=(--safetensors-load-strategy "$LOAD_STRATEGY")
fi

if [[ -f "$MODEL/chat_template.jinja" ]]; then
    extra_args+=(--chat-template "$MODEL/chat_template.jinja")
fi

exec vllm serve "$MODEL" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --dtype bfloat16 \
    --tensor-parallel-size "$TP_SIZE" \
    --data-parallel-size "$DP_SIZE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --enable-chunked-prefill \
    "${extra_args[@]}" \
    "$@"
