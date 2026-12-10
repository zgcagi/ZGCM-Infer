# ZGCM-1.5-27B (Qwen3.8-27B) 中文部署教程

**[English Guide](README.md)** · **[单卡 H100 极速上手](../../docs/deploy-per-token.md)** · [返回仓库主页](../../README.md)

本教程介绍如何使用 `ZGCM-Infer` 部署 **[`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4)** 混合精度打包权重（340 个 MXFP4 投影 + 61 个 W8A16 投影，权重仅约 `17.69 GiB`，相比 BF16 的 `~50.5 GiB` 节省逾 60% 显存）。**推荐直接在一张 80 GB H100 上单卡运行 W4A8**，即可完整开启 **256K 上下文、多模态识图、`<think>` 思考链与工具调用**；同时也支持 24 GB / 32 GB 消费级显卡自动以 W4A16 运行。

---

## 1. 按显卡选择一键启动脚本

| 你的硬件配置 | 推荐启动脚本 | 默认精度模式 | 默认上下文 | 说明 |
| --- | --- | --- | --- | --- |
| **1×80 GB H100 / H200 / H800（主力推荐）** | `recipes/qwen38-27b/serve_1x80g.sh` | **`w4a8`** | **256K** | **单卡即可跑满 256K 多模态 + 思考链 + 工具调用**（空闲 KV 显存约 `49.3 GiB`，默认开启前缀缓存） |
| **1×80 GB A100 (SM80)** | `recipes/qwen38-27b/serve_1x80g.sh` | `auto`（自动回退 W4A16） | **256K** | 自动识别非 Hopper 架构并平滑切换 W4A16 |
| **1×32 GB 显卡** | `recipes/qwen38-27b/serve_1x32g.sh` | `auto` (W4A16) | **128K** | 单卡支持多模态 + 128K 上下文 |
| **1×24 GB 显卡（如 RTX 4090）** | `recipes/qwen38-27b/serve_1x24g.sh` | `auto` (W4A16) | **32K**（开 FP8 KV 可升 **64K**） | 默认开启 `TEXT_ONLY=1` 预留充足 KV 显存 |

---

## 2. 单张 H100 (80 GB) 四步部署

### 第一步：准备基础环境并安装插件

请确保当前 CUDA 12.x Python 环境中已安装 Python `>= 3.10`、`vllm >= 0.31.0` 与 `humming-kernels >= 0.1.16`。安装插件时加上 `--no-deps`，避免覆盖环境中已匹配好 CUDA 的 PyTorch 与 vLLM：

```bash
git clone https://github.com/zgcagi/ZGCM-Infer.git
cd ZGCM-Infer
python -m pip install --no-deps -e .
python -m zgcm_infer.doctor
```

### 第二步：从 Hugging Face 下载 MXFP4 打包权重

在 [`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4) 处于私有（private）访问阶段期间，请先用具有读取权限的 Hugging Face 账号登录一次：

```bash
hf auth login  # 模型仓私有期间首次下载需执行一次
export MODEL_PATH="$HOME/models/ZGCM-1.5-27B-MXFP4"
hf download zgcagi/ZGCM-1.5-27B-MXFP4 --local-dir "$MODEL_PATH"
```

### 第三步：单卡一键启动 W4A8 服务

```bash
# 在多人共享服务器上可通过 CUDA_VISIBLE_DEVICES=0 指定分配给你的单张显卡
bash recipes/qwen38-27b/serve_1x80g.sh "$MODEL_PATH"
```

（兼容快捷脚本 `bash scripts/serve_per_token.sh "$MODEL_PATH"` 与上述命令完全等效。）

启动日志中看到如下输出即代表 W4A8 插件已生效：
```text
ZGCM_INFER_ACTIVE profile=qwen38_27b mxfp4_mode=w4a8 w8_backend=humming scale_mode=row dynamo_patch=True
```

### 第四步：一键冒烟验证（文本 / 思考链 / 工具 / 多模态图片）

等待 `curl --fail http://127.0.0.1:8000/health` 返回成功后，在另一终端运行：

```bash
curl --fail http://127.0.0.1:8000/v1/models
python examples/smoke_test.py --base-url http://127.0.0.1:8000 --multimodal
```

---

## 3. 其他硬件启动示例

### 3.1 24 GB / 32 GB 消费级与工作站显卡

```bash
# 单卡 24 GB（默认 32K 纯文本）
bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# 单卡 24 GB 开启 FP8 KV Cache 升至 64K 上下文
KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=65536 \
  bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# 单卡 32 GB（128K 多模态）
bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"

```

H100 限显存实测中，32 GB 档用 BF16 KV 完成了 131,040 输入 + 32 输出，峰值 30.29 GiB；24 GB 档用 FP8 KV 完成了 65,500 输入 + 32 输出，峰值 21.67 GiB。消费卡使用不同内核，桌面显存紧张时可将 32 GB 档设为 `MAX_MODEL_LEN=65536`。以下是 32 GB 单并发 256K 纯文本实验配置，消费卡满窗生成待验证。

```bash
KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=262144 TEXT_ONLY=1 MAX_NUM_SEQS=1 bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"
```

## 4. OpenAI Python SDK 调用示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="zgcm-1.5",
    messages=[{"role": "user", "content": "请用两句话说明单卡 W4A8 部署在显存与吞吐上的优势。"}],
    temperature=0.0,
    max_tokens=512,
)
print("思考过程:", getattr(resp.choices[0].message, "reasoning_content", None))
print("最终回答:", resp.choices[0].message.content)
```
（如需关闭思考链直接输出回答，可在 `create(...)` 中传入 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`。）

---

## 5. 常见问题排查（FAQ）

1. **日志中看不到 `ZGCM_INFER_ACTIVE`**
   - 请确认执行 `python -m pip install --no-deps -e .` 的 Python 与启动 `vllm` 的环境一致，并运行 `python -m zgcm_infer.doctor` 自检。
2. **报错 `ZGCM_INFER_MXFP4_MODE=w4a8 requires SM90 GPU`**
   - 在非 Hopper 显卡（如 A100 / 4090 / 5090）上手动强制指定了 `w4a8`。取消该环境变量或设为 `ZGCM_INFER_MXFP4_MODE=auto` 即可自动切换至 W4A16。
3. **24 GB 显卡显存不足（OOM）**
   - 请确认没有其他进程占用显存（`nvidia-smi`），保持 `TEXT_ONLY=1` 与 `MAX_MODEL_LEN=32768`，或加 `KV_CACHE_DTYPE=fp8`。
4. **[查看 ZGCM-1.5-27B-MXFP4 (W4A8) 完整 24 项下游评测成绩](../../README.md#evaluation-results)**
