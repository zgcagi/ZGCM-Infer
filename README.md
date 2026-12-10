# ZGCM-1.5-27B-MXFP4 (W4A8)

Use ZGCM-Infer to serve ZGCM-1.5-27B on **one H100 80 GB** with per-token W4A8 in vLLM. The packed checkpoint uses MXFP4 weights for 340 projections and W8A16 for 61 projections. On each W4 projection, Humming computes one FP8 E4M3 activation scale per input token. The `row` setting controls weight-scale fusion.

ZGCM Team · Zhongguancun Academy · Zhongguancun Institute of Artificial Intelligence

[Model repository](https://github.com/zgcagi/ZGCM-1.5) · [Project page](https://zgcagi.github.io/ZGCM-1.5/) · [Deployment guide](recipes/qwen38-27b/README.md) · [部署教程（中文）](docs/deploy-per-token.md)

## Deploy on one H100

Start with a Linux environment containing a CUDA-matched PyTorch installation, vLLM and Humming. The reference setup used H100 80 GB and vLLM 0.31.0. The plugin requires Python 3.10+ and `humming-kernels>=0.1.16`. Use the [MXFP4 checkpoint](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) for this recipe. While the repository is private, sign in with a Hugging Face account that has read access.

```bash
git clone https://github.com/zgcagi/ZGCM-Infer.git
cd ZGCM-Infer
python -m pip install --no-deps -e .

hf auth login  # once per environment for private model access
export MODEL_PATH="$HOME/models/ZGCM-1.5-27B-MXFP4"
hf download zgcagi/ZGCM-1.5-27B-MXFP4 --local-dir "$MODEL_PATH"

bash scripts/serve_per_token.sh "$MODEL_PATH"
```

The launcher runs one model replica on one GPU (TP1, DP1). It enables prefix caching and sets a 262,144-token context limit for the prompt and completion combined. On a shared host, use `CUDA_VISIBLE_DEVICES` to select your assigned GPU. Look for `ZGCM_INFER_ACTIVE profile=qwen38_27b mxfp4_mode=w4a8 w8_backend=humming scale_mode=row` in the vLLM log. The OpenAI-compatible model ID defaults to `zgcm-1.5`.

When the server is ready, run the following in a second shell.

```bash
curl --fail http://127.0.0.1:8000/v1/models
python examples/smoke_test.py --base-url http://127.0.0.1:8000 --multimodal
```

## Single-GPU memory budgets

| GPU | Activation precision | Default context | Recipe |
| --- | --- | ---: | --- |
| H100 80 GB | Dynamic FP8 per token | 256K | [Hopper](recipes/qwen38-27b/serve_1x80g.sh) |
| 32 GB consumer GPU | BF16 (W4A16) | 128K | [32 GB](recipes/qwen38-27b/serve_1x32g.sh) |
| 24 GB consumer GPU | BF16 (W4A16), text only | 32K | [24 GB](recipes/qwen38-27b/serve_1x24g.sh) |

With a 32 GB budget on an H100, W4A8 with BF16 KV completed 131,040 input tokens plus 32 output tokens at a 30.29 GiB peak. With a 24 GB budget, FP8 KV completed 65,500 plus 32 at 21.67 GiB. Consumer cards use a different kernel and available memory varies. For more headroom on a desktop, set `MAX_MODEL_LEN=65536` on the 32 GB recipe. On 32 GB, a 256K single-request text profile with FP8 KV is experimental. See the [workstation recipes](recipes/qwen38-27b/README.md).

The three recipes use the same 18.99 GB model download. Available KV cache depends on the GPU, runtime and context length.

## Evaluation Results

These results were measured using W4A8 with dynamic per-token FP8 activations, 256K context and an 8×H100 evaluation service (TP2 × DP4). The deployment guide defaults to one H100. Percentages are shown except for GDPval-AA v2 Elo and the first ALE metric.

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
