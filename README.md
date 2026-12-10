# ZGCM-1.5-27B-MXFP4 (W4A8)

Run ZGCM-1.5-27B on a single GPU with vLLM using the [19 GB MXFP4 checkpoint](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4).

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

| GPU memory | Launch command | Default precision |
| --- | --- | --- |
| 24 GB | `bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"` | W4A16 |
| 32 GB | `bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"` | W4A16 |
| 80 GB | `bash recipes/qwen38-27b/serve_1x80g.sh "$MODEL_PATH"` | Auto (W4A8 or W4A16) |

When the server is ready, check the OpenAI-compatible endpoint from a second shell. The default model ID is `zgcm-1.5`. For a vision-enabled preset, add `--multimodal` to the smoke test.

```bash
curl --fail http://127.0.0.1:8000/v1/models
python examples/smoke_test.py --base-url http://127.0.0.1:8000
```

## GPU memory budgets & workstation presets

The 24 GB preset defaults to 32K context for text, and the 32 GB preset defaults to 128K. For memory measurements, vision settings and multi-GPU commands, see the [English deployment guide](recipes/qwen38-27b/README.md) or [中文部署教程](recipes/qwen38-27b/README_zh.md).

## Evaluation Results

These results were measured using W4A8 with dynamic per-token FP8 activations, 256K context and eight GPUs (TP2 × DP4). Percentages are shown except for GDPval-AA v2 Elo and the first ALE metric.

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
