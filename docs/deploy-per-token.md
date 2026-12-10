# 在一张 H100 (80 GB) 上部署 ZGCM-1.5-27B W4A8

只需 **一张 H100 80 GB**，即可使用 `ZGCM-Infer` 以 W4A8 模式完整运行 **[`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4)**（打包后权重约 `17.69 GiB`，包含 340 个 MXFP4 投影与 61 个 W8A16 投影），单卡支持 **256K 上下文、多模态图片输入、`<think>` 思考链与函数工具调用**。

> 更完整的多档显卡配置（24 GB 默认 32K、FP8 KV 可尝试 64K；32 GB 默认 128K BF16 KV；以及 A100）、SDK 示例与排障说明见 **[完整中文部署教程](../recipes/qwen38-27b/README_zh.md)**。

## 1. 安装插件与环境自检

在已有 `vllm >= 0.31.0` 和 `humming-kernels >= 0.1.16` 的 Python 环境中执行（`--no-deps` 保持现有 PyTorch / vLLM 环境不变）：

```bash
git clone https://github.com/zgcagi/ZGCM-Infer.git
cd ZGCM-Infer
python -m pip install --no-deps -e .
python -m zgcm_infer.doctor
```

确认输出中 `vllm.general_plugins` 显示 `zgcm_infer registered`，且目标 H100 计算能力为 `SM90`。

## 2. 下载权重并单卡启动

模型仓处于私有（private）期间，首次下载前请先使用具有读取权限的 Hugging Face 账号执行 `hf auth login`：

```bash
hf auth login  # 模型仓私有期间首次下载执行一次
export MODEL_PATH="$HOME/models/ZGCM-1.5-27B-MXFP4"
hf download zgcagi/ZGCM-1.5-27B-MXFP4 --local-dir "$MODEL_PATH"

# 单卡启动（共享机器可通过 CUDA_VISIBLE_DEVICES=0 指定显卡）
bash recipes/qwen38-27b/serve_1x80g.sh "$MODEL_PATH"
```

（也可直接运行等效快捷脚本：`bash scripts/serve_per_token.sh "$MODEL_PATH"`。）

服务默认以单卡单副本（`TP=1, DP=1`）加载模型，启用前缀缓存，输入与生成共享 `262,144` token 上下文上限，每轮调度预填充预算为 `8,192` tokens。日志中应出现：

```text
ZGCM_INFER_ACTIVE profile=qwen38_27b mxfp4_mode=w4a8 w8_backend=humming scale_mode=row dynamo_patch=True
```

## 3. 验证文本、工具与图片

另开终端，待健康检查返回 `200` 后执行一键冒烟测试：

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
python examples/smoke_test.py --base-url http://127.0.0.1:8000 --multimodal
```

在支持 OpenAI 接口的评测或应用客户端中，将 `base_url` 设为 `http://<部署机地址>:8000/v1`，默认 `model` 为 `zgcm-1.5`。

- [查看 24 项下游评测成绩](../README.md#evaluation-results)
- [查看完整中英文部署文档](../recipes/qwen38-27b/README_zh.md)
