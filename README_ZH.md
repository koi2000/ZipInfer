<div align="center">

# ZipInfer

**基于 [FreeToken](https://github.com/FlashML-org/FreeToken) 的单卡高保真压缩大模型推理引擎**

[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0A66C2.svg)](https://koi2000.github.io/ZipInfer/zh/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)

[English](README.md) | **简体中文** | [在线文档](https://koi2000.github.io/ZipInfer/zh/) | [性能与精度](docs/BENCHMARKS.md) | [更新日志](CHANGELOG.md)

</div>

**ZipInfer** 让单张 RTX 4090（24 GiB）在不做 4-bit 权重量化的前提下，快速运行 52 到 335 GiB 的 BF16 / FP8 模型（`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`、`Qwen3.8-27B` 等），支持 4K 到 1M 上下文，也兼容 12 到 16 GiB 小显存卡和 64 GiB 内存主机。端到端加速计算仍存在微小数值误差，核心目标是在不降到低比特量化的前提下尽量保留原模型精度。

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="90%" alt="ZipInfer 架构图"/>
</p>

## 核心特性

- **Zip 压缩缓解显存与 PCIe 带宽不足**：通过 `OS-ZipFloat` / `ZipKV` 将权重与 KV 体积压掉约 28% 到 30%，不做 4-bit 权重量化；CPU 混合侧直接在 AVX2 寄存器里边解边算。
- **多精度 Tensor Core 拉高 Prefill 算力**：按块 2 的幂次平移进入 4090 满速 FP16 累加单元（`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`），防溢出并尽量保留精度。
- **动态 CUDA VMM 显存池与按层长文本扫描**：KV 缓存、MoE 槽位与 Layer-First 残差动态共享 2 MiB 物理页（0 次 CUDA Graph 重录），避免默认 Chunk-First 通过 PCIe 反复加载权重。
- **投机解码全链路 Verify CUDA Graph**：原生支持 `MTP` 与 `DFlash2` 验证阶段录图，零回退 eager。
- **开箱即用 Agent 与多模态**：完整兼容 OpenAI（`/v1/chat/completions`, `/v1/responses`）与 Anthropic（`/v1/messages`）接口，Radix 缓存增量预填充 + 视觉流式编码，实机支持 Claude Code 与 Codex CLI。
- **零碎片配置**：统一由单一总开关 `ZIPINFER_MODE=auto | deterministic | off` 控制。

## 与原生 FreeToken 对比（1× RTX 4090 24 GiB）

> **模式说明**：`hybrid` 模式会把显存装不下的冷专家交给主机多核 CPU 一起算（以下数据测于 4090 + 64 核 CPU，速度与 CPU 核数和内存带宽相关）。普通桌面 CPU 可走不依赖多核 CPU 的纯 GPU Offload（`0T`），下面分开列出。生成速度均按纯 Decode 阶段统计。

| 场景 | 模型 | FreeToken (`off`) | **ZipInfer (`auto`)** |
| :--- | :--- | :--- | :--- |
| **`hybrid` · 单并发 (`B=1`)** | `Qwen4-35B-A3B` (106G BF16) | 56.6 tok/s | **87.2 tok/s**（开 MTP **109.9**） |
| **`hybrid` · 4 并发聚合 (`B=4`)** | `Qwen4-35B-A3B` (106G BF16) | 103.7 tok/s *(仅 3 路)* | **220.2 tok/s**（开 MTP **238.3**） |
| **`hybrid` · 单并发 / 4 并发** | `Qwen3.8-Flash-Next-FP8` (129G) | 37.9 / 77.9 tok/s *(3 路)* | **46.4 / 112~134 tok/s**（MTP **49.6**） |
| **`hybrid` · 12K Agent 缓存增量 TTFT** | `Qwen4-35B` / `Qwen3.8-FP8` | 2.59 秒 / 4.40 秒 | **0.25 秒 / 0.34 秒** |
| **`hybrid` · 128K 长上下文预填充** | `Qwen4-35B` / `Qwen3.8-FP8` | 24.1 秒 / 68.0 秒 *(分块)* | **9.97 秒 / 14.70 秒**（支持至 1M） |
| **纯 GPU `0T` · `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B` (106G BF16) | 18.2 / 46.4 / 47.3 tok/s | **19.6**（MTP **36.1**）/ **71.0 / 118.6 tok/s** |
| **纯 GPU `0T` · 64K 预填充** | `Qwen4-35B-A3B` (106G BF16) | 42.1 秒 | **11.8 秒** |
| **稠密换层 · 4K 首字 / 主机内存** | `Qwen3.8-27B` (52G BF16) | 2.74 秒 / 90.0 GiB | **1.35 秒 / 41.8 GiB**（`B=4` MTP `14.9` tok/s） |
| **12~16G 小显存上限 / 64G 内存** | `Qwen4-35B-A3B` (106G BF16) | 启动即 OOM | **0 OOM**（峰值内存 `57.9 GiB`，`B=4` `35.9~57.3`） |

实机 Agent 验收（`benchmarks/zipinfer/bench_real_agent_eval.py --run-cli`）：`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next-FP8` 在 BFCL（`12/12`）、SWE `pytest`（`3/3`）、多模态（`8/8`）及实机 **Claude Code** / **Codex CLI** 上均 **100% 通过**。完整对比（含 vLLM/SGLang、1M 上下文、248K 词表精度与 [MiniMax-H3 音视频插件](docs/DIFFUSION_H3.md)）见 [性能与精度总表](docs/BENCHMARKS.md)。

## 快速开始

直接加载标准 HuggingFace BF16 / FP8 目录即可启动，无需提前量化：

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"

# 按本机显存、内存与目标并发自动规划并启动
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --ctx 131072 --concurrency 4

# 可选：开启 MTP 投机解码（全链路 Verify CUDA Graph）
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
  --speculative-algorithm mtp --speculative-num-steps 1

# 一键接入本地 Claude Code 或 Codex CLI
zipinfer launch claude --server http://127.0.0.1:1919
zipinfer launch codex  --server http://127.0.0.1:1919
```

## 文档

完整可检索在线文档站：**[https://koi2000.github.io/ZipInfer/zh/](https://koi2000.github.io/ZipInfer/zh/)**

- [安装指南](docs/install.md) 与 [快速上手](docs/quickstart.md)
- [低显存（12/16G）与 64G 内存兼容指南](docs/hardware_compatibility.md)
- [Agent 与多模态接入（Claude Code / Codex / Cline / Aider）](docs/AGENT_INTEGRATION.md)
- [系统架构](docs/ARCHITECTURE.md) 与 [投机解码（MTP / DFlash2）](docs/SPECULATIVE_DECODING.md)
- [性能与精度总表](docs/BENCHMARKS.md) 与 [基准复现脚本](benchmarks/zipinfer/README.md)
- [权重转换脚本 (`convert_to_zipfloat.py`)](docs/MODEL_CONVERSION.md)、[MiniMax-H3 扩散插件](docs/DIFFUSION_H3.md) 与 [Profiling / 热更新](docs/PROFILING_AND_HOTRELOAD.md)
- [CLI 参考](docs/cli.md) 与 [环境变量 / Python API](docs/ENV_REFERENCE.md)

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源，核心引擎构建于 [FreeToken](https://github.com/FlashML-org/FreeToken)。
