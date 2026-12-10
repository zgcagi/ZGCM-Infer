# ZGCM-1.5-27B (Qwen3.8-27B) 中文部署教程

**[English Guide](README.md)** · **[单卡 H100 极速上手](../../docs/deploy-per-token.md)** · [返回仓库主页](../../README.md)

本教程介绍如何使用 `ZGCM-Infer` 部署 **[`zgcagi/ZGCM-1.5-27B-MXFP4`](https://huggingface.co/zgcagi/ZGCM-1.5-27B-MXFP4)** 混合精度打包权重（340 个 MXFP4 投影 + 61 个 W8A16 投影，权重仅约 `17.69 GiB`，相比 BF16 的 `~50.5 GiB` 节省逾 60% 显存）。**推荐直接在一张 80 GB H100 上单卡运行 W4A8**，即可完整开启 **256K 上下文、多模态识图、`<think>` 思考链与工具调用**；同时也支持 24 GB / 32 GB 消费级显卡自动以 W4A16 运行。

---

## 1. 按显卡选择一键启动脚本

| 你的硬件配置 | 推荐启动脚本与预设 | 默认精度 | 上下文与能力 | 说明 |
| --- | --- | --- | --- | --- |
| **1×80 GB H100 / H200 / H800（主力推荐）** | `recipes/qwen38-27b/serve_1x80g.sh` | **`w4a8`** | **256K** · 多模态 + 工具 + 思考链 | **单卡跑满 256K 全功能**（空闲 KV 约 `49.3 GiB`，默认开前缀缓存） |
| **1×80 GB A100 (SM80)** | `recipes/qwen38-27b/serve_1x80g.sh` | `auto` (W4A16) | **256K** · 多模态 + 工具 + 思考链 | 自动识别非 Hopper 架构并平滑切换 W4A16 |
| **1×32 GB 显卡（如 RTX 5090）** | `recipes/qwen38-27b/serve_1x32g.sh` | `auto` (W4A16) | **128K**（`PRESET=64k` / `256k`）· 多模态 | 256K FP8 KV 为实验档，消费卡满窗生成待验证 |
| **2×32 GB 显卡（如双 RTX 5090）** | `recipes/qwen38-27b/serve_2x32g.sh` | `auto` (W4A16) | **64K**（`TOPOLOGY=dp2`）或 **256K**（`tp2`） | 默认零通信 DP2 高吞吐；`TOPOLOGY=tp2` 跑原生 BF16 KV 256K |
| **1×24 GB 显卡（RTX 3090 / 4090 / L4）** | `recipes/qwen38-27b/serve_1x24g.sh` | `auto` (W4A16) | **32K**（`PRESET=64k` / `multimodal` / `low_vram`） | 全预设均保留 `<think>` 与工具调用；内置桌面/WSL2 显存余量自适应保护 |
| **2×24 GB 显卡（双 3090 / 4090）** | `recipes/qwen38-27b/serve_2x24g.sh` | `auto` (W4A16) | **128K** · 多模态识图（`TOPOLOGY=tp2`） | 权重切分至 `~8.7 GiB/卡`（每卡 `>12 GiB` KV）；或 `TOPOLOGY=dp2` 零通信双副本 |
| **4×24 GB 显卡（四卡 4090 / L4）** | `recipes/qwen38-27b/serve_4x24g.sh` | `auto` (W4A16) | **128K** · 多模态识图（`TOPOLOGY=tp2_dp2`） | 两组 TP2 副本并行；或 `TOPOLOGY=dp4` 四副本零通信高吞吐 |

H100 限显存预算实测，32 GB BF16 KV 完成 131,040 输入 + 32 输出（峰值 30.29 GiB），24 GB FP8 KV 完成 65,500 输入 + 32 输出（21.67 GiB）。消费卡使用不同的内核，32 GB FP8 KV 的 256K 满窗仍待真机验证。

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

### 3.1 24 GB / 32 GB 消费级与工作站场景实战手册（RTX 3090 / 4090 / 5090 / L4 / A10G）

针对本地工作站与个人开发者的常见痛点，所有 24 GB / 32 GB 脚本**默认均开启 `<think>` 思考链解析（`qwen3`）与代码 Agent 工具调用（`qwen3_coder`）**，并内置**桌面系统 / WSL2 剩余显存自适应保护**（当显示器或桌面系统占用了 1–2 GiB 显存时自动下调 `gpu-memory-utilization`，避免启动报错）。

#### 单张 24 GB 显卡（`serve_1x24g.sh`）
```bash
# 默认预设（PRESET=32k）：32K 上下文，BF16 KV，支持思考链 + 工具调用（峰值约 21.6 GiB）
bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# 64K 长上下文预设（自动启用 FP8 KV Cache，显存占用不变、上下文翻倍）
PRESET=64k bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# 单卡 24 GB 开启多模态识图 + 工具调用（16K 上下文 + FP8 KV + 限制单图像素预算）
PRESET=multimodal bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"

# Windows WSL2 / 带显示器的桌面 Linux（系统已占用 1–2 GiB 显存时，自动开 FP8 KV + eager 省去图显存）
PRESET=low_vram bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"
```

#### 双卡与四卡 24 GB（`serve_2x24g.sh`、`serve_4x24g.sh`）
```bash
# 双卡 24 GB（默认 TOPOLOGY=tp2）：每卡权重仅 ~8.7 GiB，留出 >12 GiB/卡 KV，完整开启多模态 + 128K 上下文
bash recipes/qwen38-27b/serve_2x24g.sh "$MODEL_PATH"

# 若消费级主板开启了 IOMMU/ACS 导致双卡 TP2 启动卡在 NCCL 初始化，加上 NCCL_P2P_DISABLE=1：
NCCL_P2P_DISABLE=1 bash recipes/qwen38-27b/serve_2x24g.sh "$MODEL_PATH"

# 双卡 24 GB 零通信 DP2 模式（完全不走 PCIe P2P，两张卡独立提供双倍并发）：
TOPOLOGY=dp2 KV_CACHE_DTYPE=fp8 MAX_MODEL_LEN=65536 \
  bash recipes/qwen38-27b/serve_2x24g.sh "$MODEL_PATH"

# 四卡 24 GB：默认 TOPOLOGY=tp2_dp2（128K 多模态双副本），或 TOPOLOGY=dp4（四副本零通信高吞吐）
bash recipes/qwen38-27b/serve_4x24g.sh "$MODEL_PATH"
```

#### 单卡与双卡 32 GB（`serve_1x32g.sh`、`serve_2x32g.sh`，如 RTX 5090）
```bash
# 单卡 32 GB 默认 128K，使用 BF16 KV
bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"

# 桌面显存紧张时可回退到 64K
PRESET=64k bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"

# 单卡 32 GB 尝试 256K FP8 KV，纯文本单并发
TEXT_ONLY=1 MAX_NUM_SEQS=1 PRESET=256k bash recipes/qwen38-27b/serve_1x32g.sh "$MODEL_PATH"

# 双卡 32 GB：默认零通信 DP2，或 TOPOLOGY=tp2（原生 BF16 KV 跑满 256K）
bash recipes/qwen38-27b/serve_2x32g.sh "$MODEL_PATH"
TOPOLOGY=tp2 bash recipes/qwen38-27b/serve_2x32g.sh "$MODEL_PATH"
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

### 4.1 接入本地代码 Agent 与对话客户端（OpenHands / Cline / Roo Code / Open WebUI）

所有启动脚本（包括 24 GB 单卡预设）均已默认开启 `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`，可直接接入兼容 OpenAI 接口的 Agent 与前端：

- **API 地址 (`base_url`)**：`http://<部署机IP>:8000/v1`
- **API Key**：填任意非空字符串（如 `EMPTY`）
- **模型名 (`model`)**：`zgcm-1.5`（启动时可通过 `SERVED_MODEL_NAME=...` 自定义）

---

## 5. 常见问题排查（FAQ）

1. **日志中看不到 `ZGCM_INFER_ACTIVE`**
   - 请确认执行 `python -m pip install --no-deps -e .` 的 Python 与启动 `vllm` 的环境一致，并运行 `python -m zgcm_infer.doctor` 自检。
2. **报错 `ZGCM_INFER_MXFP4_MODE=w4a8 requires SM90 GPU`**
   - 在非 Hopper 显卡（如 A100 / 4090 / 5090）上手动强制指定了 `w4a8`。取消该环境变量或设为 `ZGCM_INFER_MXFP4_MODE=auto` 即可自动切换至 W4A16。
3. **24 GB 桌面显卡 / WSL2 提示显存不足（`Free memory on device is less than desired GPU memory utilization`）**
   - 启动脚本会自动检测剩余空闲显存并下调比例；若宿主机桌面或浏览器占用了超过 2 GiB 显存，请直接使用 `PRESET=low_vram bash recipes/qwen38-27b/serve_1x24g.sh "$MODEL_PATH"`（自动启用 FP8 KV 与 `--enforce-eager` 省去 CUDA Graph 显存）。
4. **消费级主板双卡/四卡 3090/4090 跑 `TP=2` 卡在 NCCL 初始化**
   - 消费级 PCIe 主板开启 IOMMU/ACS 时可能阻断显卡间直接 P2P 通信。在命令前加上 `NCCL_P2P_DISABLE=1` 即可解决，或改用零通信数据并行（`TOPOLOGY=dp2` / `TOPOLOGY=dp4`）。
5. **[查看 ZGCM-1.5-27B-MXFP4 (W4A8) 完整 24 项下游评测成绩](../../README.md#evaluation-results)**
