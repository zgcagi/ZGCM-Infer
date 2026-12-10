# ZGCM-1.5-27B-MXFP4 (W4A8)

Serve [ZGCM-1.5-27B-MXFP4](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) on a single GPU with vLLM. The same 19 GB checkpoint supports per-token W4A8 on Hopper (SM90) and W4A16 on supported workstation GPUs.

ZGCM Team · Zhongguancun Academy · Zhongguancun Institute of Artificial Intelligence

[Model repository](https://github.com/zgcagi/ZGCM-1.5) · [Project page](https://zgcagi.github.io/ZGCM-1.5/) · [Deployment guide](recipes/qwen38-27b/README.md) · [部署教程（中文）](docs/deploy-per-token.md)

<a name="deploy-on-one-h100"></a>

## Single-GPU quickstart

Start in a Linux environment with Python 3.10+, CUDA-compatible PyTorch, vLLM and `humming-kernels>=0.1.16`. The reference setup uses vLLM 0.31.0. Install the plugin and download the public checkpoint.

```bash
git clone https://github.com/zgcagi/ZGCM-Infer.git
cd ZGCM-Infer
python -m pip install --no-deps -e .

export MODEL_PATH="$HOME/models/ZGCM-1.5-27B-MXFP4"
hf download zgcagi/ZGCM-1.5-27B-MXFP4 --local-dir "$MODEL_PATH"
```

Run the command for your GPU in the same shell.

| Single GPU | Launch command | Default |
| --- | --- | --- |
| 24 GB workstation (e.g. RTX 4090) | `bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"` | W4A16 · 32K · text |
| 32 GB workstation (e.g. RTX 5090) | `bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"` | W4A16 · 128K |
| 80 GB Hopper (SM90) | `bash scripts/serve_per_token.sh "$MODEL_PATH"` | Per-token W4A8 · 256K |

When the server is ready, check the OpenAI-compatible endpoint from a second shell. The default model ID is `zgcm-1.5`. For a vision-enabled preset, add `--multimodal` to the smoke test.

```bash
curl --fail http://127.0.0.1:8000/v1/models
python examples/smoke_test.py --base-url http://127.0.0.1:8000
```

## GPU memory budgets & workstation presets

| Hardware | Precision & capabilities | Context (`PRESET` / `TOPOLOGY`) | Recipe |
| --- | --- | --- | --- |
| **1×80 GB Hopper (SM90)** | Dynamic FP8 per token (`w4a8`), Vision + Tools + `<think>` | **256K** | [serve_1x80g.sh](recipes/qwen38-27b/serve_1x80g.sh) |
| **1×32 GB GPU** (e.g. RTX 5090) | BF16 (`W4A16`), Vision + Tools + `<think>` | **128K** (`PRESET=64k` / `PRESET=256k` experimental w/ FP8 KV) | [serve_1x32g.sh](recipes/qwen38-27b/serve_1x32g.sh) |
| **2×32 GB GPUs** (e.g. 2×RTX 5090) | BF16 (`W4A16`), Vision + Tools + `<think>` | **64K** (`TOPOLOGY=dp2` zero-comm) / **256K** (`tp2`) | [serve_2x32g.sh](recipes/qwen38-27b/serve_2x32g.sh) |
| **1×24 GB GPU** (RTX 3090 / 4090 / L4) | BF16 (`W4A16`), Tools + `<think>` (+ optional Vision) | **32K** (`PRESET=64k` / `multimodal` / `low_vram`) | [serve_1x24g.sh](recipes/qwen38-27b/serve_1x24g.sh) |
| **2×24 GB GPUs** (2×RTX 3090 / 4090) | BF16 (`W4A16`), Vision + Tools + `<think>` | **128K** (`TOPOLOGY=tp2`) / **32K–64K** (`dp2`) | [serve_2x24g.sh](recipes/qwen38-27b/serve_2x24g.sh) |
| **4×24 GB GPUs** (4×RTX 4090 / L4) | BF16 (`W4A16`), Vision + Tools + `<think>` | **128K** (`TOPOLOGY=tp2_dp2`) / **32K–64K** (`dp4`) | [serve_4x24g.sh](recipes/qwen38-27b/serve_4x24g.sh) |

On an 80 GB Hopper GPU with a capped memory budget, BF16 KV completed 131,040 input + 32 output tokens at a 30.29 GiB peak. FP8 KV completed 65,500 + 32 at 21.67 GiB. Consumer GPUs use different kernels. Full-window 256K generation on a 32 GB consumer GPU remains unverified.

All recipes use the same 18.99 GB model download, keep `<think>` reasoning (`qwen3`) and coding tool calls (`qwen3_coder`) enabled, and automatically adjust `gpu-memory-utilization` on desktop Linux / WSL2 GPUs when display processes occupy VRAM. See the [English deployment guide](recipes/qwen38-27b/README.md) or [中文部署教程](recipes/qwen38-27b/README_zh.md) for copy-paste workstation presets.

## Evaluation Results

These results were measured using W4A8 with dynamic per-token FP8 activations, 256K context and eight Hopper GPUs (TP2 × DP4). Percentages are shown except for GDPval-AA v2 Elo and the first ALE metric.

| Benchmark | **ZGCM-1.5-27B-MXFP4 (W4A8)** |
| --- | ---: |
| **Software Engineering & Terminal** | |
| DeepSWE v1.1 | **52.51** *(53.1 / 53.1 / 51.3)* |
| NL2Repo (OpenHands) | **48.41** |
| SWE Atlas QnA | **56.45** |
| Terminal-Bench 2.1 | **80.90** |
| **Professional & Financial Research** | |
| GDPval-AA v2 (Elo) | **1573** |
| AutomationBench (Pass@1) | **51.83** |
| APEX-Agents 1.0 (Mean / Pass@1) | **45.11 / 31.67** |
| APEX-Agents 1.1 (Mean / Pass@1) | **70.06 / 59.17** |
| FrontierFinance | **58.68** |
| **Tool Use & Procedural Skills** | |
| Toolathlon-Verified (Pass@1) | **68.52** |
| SkillsBench | **50.72** |
| **Document & Workspace Workflows** | |
| Workspace-Bench (Success / Micro Rubric) | **11.34 / 56.97** |
| Workspace-Bench-Lite (Success / Micro Rubric) | **19.00 / 63.08** |
| **Biological Data Analysis** | |
| BioMysteryBench | **59.55** |
| **Out-of-Distribution & Held-Out Benchmarks** | |
| SWE-bench Verified | **73.00** |
| SWE-bench Multilingual | **68.00** |
| SWE-bench Pro | **55.50** |
| MLE-bench | **27.27** |
| TerminalWorld | **52.69** |
| ALE (Score / Pass Rate) | **41.29 / 15.24** |
| OfficeQA-Pro V2 | **47.78** |
| JobBench | **48.83** |
| BankerTool (Pass@1) | **22.00** |
| HLE w/ Tools | **46.30** |

## Development

```bash
python -m pip install --no-deps -e .
python -m pytest -q
```

The plugin registers through `vllm.general_plugins`. It builds on [vLLM](https://github.com/vllm-project/vllm), [Humming](https://github.com/vllm-project/humming) and [compressed-tensors](https://github.com/vllm-project/compressed-tensors). The code is licensed under the [Apache License 2.0](LICENSE).
