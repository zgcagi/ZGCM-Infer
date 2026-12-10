# ZGCM-1.5-27B (Qwen3.8-27B) Deployment Guide

**[中文部署教程](README_zh.md)** · **[单卡 H100 极速上手](../../docs/deploy-per-token.md)** · [Back to Repository Root](../../README.md)

This guide walks you through serving the packed mixed-precision MXFP4 checkpoint **[`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4)** (`~17.69 GiB` packed weights vs. `~50.5 GiB` in BF16; 340 MXFP4 projections + 61 W8A16 projections) with `ZGCM-Infer`—with **one 80 GB H100 GPU** as the primary full-256K W4A8 deployment target, plus turnkey W4A16 support on 24 GB / 32 GB GPUs.

---

## 1. Pick Your Deployment Recipe

| Your Hardware | Recommended Script | Default Precision Mode | Max Context | Notes |
| --- | --- | --- | --- | --- |
| **1×80 GB H100 / H200 / H800 (Recommended)** | `recipes/qwen38-27b/serve_1x80g.sh` | **`w4a8`** | **256K** | Full multimodal + `<think>` reasoning + tool calling on **one GPU** (`~49.3 GiB` free KV cache, prefix caching on) |
| **1×80 GB A100 (SM80)** | `recipes/qwen38-27b/serve_1x80g.sh` | `auto` (W4A16 fallback) | **256K** | Automatically detects non-Hopper GPU and switches to W4A16 |
| **1×32 GB GPU** | `recipes/qwen38-27b/serve_1x32g.sh` | `auto` (W4A16) | **128K** | Single-GPU multimodal + reasoning |
| **1×24 GB GPU (e.g. RTX 4090)** | `recipes/qwen38-27b/serve_1x24g.sh` | `auto` (W4A16) | **32K** (`64K` w/ FP8 KV) | Defaults to `TEXT_ONLY=1` for generous KV headroom |

---

## 2. Step-by-Step Setup (Single H100 80 GB)

### Step 1: Prepare your Python / vLLM environment

Ensure your Linux CUDA 12.x environment has:
- Python `>= 3.10`
- `vllm >= 0.31.0`
- `humming-kernels >= 0.1.16`

### Step 2: Install `ZGCM-Infer` and run `doctor`

Use `--no-deps` so `pip` never overwrites your CUDA-matched PyTorch or vLLM installation:

```bash
git clone https://github.com/zgcagi/ZGCM-Infer.git
cd ZGCM-Infer
python -m pip install --no-deps -e .
python -m zgcm_infer.doctor
```

Example output on an H100 host:
```text
ZGCM-Infer Doctor (zgcm-infer 0.2.1, Python 3.12.x)
------------------------------------------------------------------------
[OK   ] vllm                   0.31.0
[OK   ] humming-kernels        0.1.16
[OK   ] vllm.general_plugins   zgcm_infer registered
[INFO ] model_profiles         active=qwen38_27b (available: qwen38_27b)
[OK   ] gpus                   1x detected - GPU0: NVIDIA H100 80GB HBM3 (79.2 GiB, SM90)
[INFO ] backend                cuda_sm90 (sm90_w4a8=True)
------------------------------------------------------------------------
Recommended mode   : w4a8
Recommended launch : bash recipes/qwen38-27b/serve_1x80g.sh <MODEL_PATH>
Notes              : Full 256K multimodal serving on one 80 GB GPU (SM90 W4A8).
```

### Step 3: Download the MXFP4 checkpoint from Hugging Face

While [`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) is private, log in once with an authorized Hugging Face account:

```bash
hf auth login  # required once while the repository is private
export MODEL_PATH="$HOME/models/ZGCM-1.5-27B-MXFP4"
hf download zgcagi/ZGCM-1.5-27B-MXFP4 --local-dir "$MODEL_PATH"
```

### Step 4: Start the server on one H100

```bash
# On a multi-GPU host, isolate your assigned card with CUDA_VISIBLE_DEVICES=0
bash recipes/qwen38-27b/serve_1x80g.sh "$MODEL_PATH"
```

*(Equivalent convenience alias: `bash scripts/serve_per_token.sh "$MODEL_PATH"`.)*

Check the startup log for:
```text
ZGCM_INFER_ACTIVE profile=qwen38_27b mxfp4_mode=w4a8 w8_backend=humming scale_mode=row dynamo_patch=True
```

---

## 3. Additional Launch Recipes

### 3.1 Consumer & Workstation GPUs (24 GB / 32 GB)

```bash
# Single 24 GB GPU (32K context, text-only default)
bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# Single 24 GB GPU at 64K context using FP8 KV cache
KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=65536 \
  bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# Single 32 GB GPU (128K context, multimodal enabled)
bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"

```

The H100 budget test completed 131,040 input + 32 output tokens with BF16 KV at 30.29 GiB peak. Consumer GPUs use a different kernel. If desktop memory is tight, set `MAX_MODEL_LEN=65536`. For an experimental single-request 256K text profile with FP8 KV, use the following command. Full-window generation on a 32 GB consumer GPU remains unverified.

```bash
KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=262144 TEXT_ONLY=1 MAX_NUM_SEQS=1 bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"
```

### 3.2 Direct `vllm serve` (for Docker / Kubernetes)

```bash
export VLLM_PLUGINS=zgcm_infer
export ZGCM_INFER_MODEL_PROFILE=qwen38_27b
export ZGCM_INFER_MXFP4_MODE=w4a8
export ZGCM_INFER_W8_BACKEND=humming
export ZGCM_INFER_W4A8_SCALE_MODE=row
export VLLM_CACHE_ROOT="$(python -m zgcm_infer.cache_root)"

vllm serve "$MODEL_PATH" \
    --served-model-name zgcm-1.5 \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 262144 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --safetensors-load-strategy prefetch \
    --chat-template "$MODEL_PATH/chat_template.jinja" \
    --limit-mm-per-prompt '{"image":128,"video":0}' \
    --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":1048576}' \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
```

## 4. Verify & Call Your Deployment

### 4.1 Zero-Dependency Smoke Test

Once `curl --fail http://127.0.0.1:8000/health` succeeds, run:

```bash
python examples/smoke_test.py --base-url http://127.0.0.1:8000 --multimodal
```

### 4.2 Python OpenAI SDK Examples

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

# 1. Reasoning chat (disable thinking via extra_body={"chat_template_kwargs": {"enable_thinking": False}})
resp = client.chat.completions.create(
    model="zgcm-1.5",
    messages=[{"role": "user", "content": "Solve x^2 - 5x + 6 = 0."}],
    temperature=0.0,
    max_tokens=512,
)
print("Reasoning:", getattr(resp.choices[0].message, "reasoning_content", None))
print("Answer:", resp.choices[0].message.content)

# 2. Vision input (when TEXT_ONLY=0)
resp_mm = client.chat.completions.create(
    model="zgcm-1.5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe what you see in this image."},
            {"type": "image_url", "image_url": {"url": "https://example.com/sample.png"}},
        ],
    }],
    max_tokens=256,
)
print(resp_mm.choices[0].message.content)
```

---

## 5. Common Environment Overrides

| Variable | Default (1×80 GB) | Example Override | Effect |
| --- | --- | --- | --- |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | `PORT=8080` | Bind address and port |
| `SERVED_MODEL_NAME` | `zgcm-1.5` | `SERVED_MODEL_NAME=qwen3.8-27b` | Model ID exposed by `/v1/models` |
| `MAX_MODEL_LEN` | `262144` | `MAX_MODEL_LEN=65536` | Context limit (prompt + completion) |
| `KV_CACHE_DTYPE` | `auto` | `KV_CACHE_DTYPE=fp8` | Enable FP8 KV cache (~2× KV capacity) |
| `TEXT_ONLY` | `0` (`1` on 24G) | `TEXT_ONLY=1` | Skip vision encoder (`--language-model-only`) to save VRAM |
| `ENABLE_PREFIX_CACHING` | `1` | `ENABLE_PREFIX_CACHING=0` | Toggle automatic prefix caching |
| `GPU_MEMORY_UTILIZATION` | `0.90` | `GPU_MEMORY_UTILIZATION=0.85` | vLLM VRAM allocation fraction |
| `ZGCM_INFER_MXFP4_MODE` | `w4a8` (SM90) | `ZGCM_INFER_MXFP4_MODE=auto` | `w4a8`, `auto`, `w4a16` |

---

## 6. Troubleshooting FAQ

1. **`ZGCM_INFER_ACTIVE` does not appear in vLLM startup logs**
   - Make sure `pip install --no-deps -e .` was run in the exact same Python environment as `vllm`, and check with `python -m zgcm_infer.doctor`.
2. **`RuntimeError: ZGCM_INFER_MXFP4_MODE=w4a8 requires SM90 GPU`**
   - You forced `w4a8` on a non-Hopper GPU (A100 / RTX 4090 / RTX 5090). Unset `ZGCM_INFER_MXFP4_MODE` or set `ZGCM_INFER_MXFP4_MODE=auto` so the plugin selects W4A16 automatically.
3. **OOM on a 24 GB GPU**
   - Keep `TEXT_ONLY=1` and `MAX_MODEL_LEN=32768`, or add `KV_CACHE_DTYPE=fp8` for 64K context. Verify no other process holds GPU memory (`nvidia-smi`).
4. **Switched quantization modes and hit a compile-cache mismatch**
   - Use the provided recipes or export `VLLM_CACHE_ROOT="$(python -m zgcm_infer.cache_root)"` before starting `vllm serve`.
