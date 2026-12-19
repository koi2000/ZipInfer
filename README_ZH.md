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

- **双终版引擎（纯 GPU 无 CPU `offload 0T` & 全指令集自适配 `hybrid`）**：无 CPU 终版集成跨层无损 Lookahead 预取（`M3-b`）与高 miss 动态 `B>=4` 双微批 Ping-Pong（`M3-c`）；Hybrid 终版支持启动冷 DRAM 带宽自动标定、零寄存器溢出 AVX2 与 **零 `SIGILL` SSE2/SSE4.2** 向量化 CPU MoE，并在小 miss 场景无缝回落零气泡 `0T` CUDA Graph 快路径，确保老旧无 AVX CPU 全场景不弱于纯 GPU `offload`。
- **Zip 压缩缓解显存与 PCIe 带宽不足**：通过 `OS-ZipFloat` / `ZipKV` 将权重与 KV 体积压掉约 28% 到 30%，不做 4-bit 权重量化；CPU 混合侧直接在 AVX2 / SSE 寄存器里边解边算。
- **多精度 Tensor Core 拉高 Prefill 算力**：按块 2 的幂次平移进入 4090 满速 FP16 累加单元（`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`），防溢出并尽量保留精度。
- **动态 CUDA VMM 显存池与虚拟全上下文**：KV 缓存、MoE 槽位与 Layer-First 残差动态共享 2 MiB 物理页（0 次 CUDA Graph 跳过），自动支持模型全上下文容量，避免默认 Chunk-First 通过 PCIe 反复加载权重。
- **投机解码全链路 Verify CUDA Graph**：原生支持 `MTP` 与 `DFlash2` 验证阶段录图，零回退 eager。
- **开箱即用 Agent 与多模态**：完整兼容 OpenAI（`/v1/chat/completions`, `/v1/responses`）与 Anthropic（`/v1/messages`）接口，Radix 缓存增量预填充 + 视觉流式编码，实机支持 Claude Code 与 Codex CLI。
- **零碎片配置**：统一由单一总开关 `ZIPINFER_MODE=auto | deterministic | off` 控制。

## 双终版核心性能（1× RTX 4090 24 GiB）

> **双终版说明**：**终版 A（无 CPU 纯 GPU `0T`）** 使用 `--moe-strategy offload`，不占用主机 CPU 算力；**终版 B（Hybrid 全栈协同）** 使用 `--moe-strategy hybrid`，启动自动识别宿主 AVX2/AVX-512 或无 AVX（SSE2/SSE4.2）与核心数（以下数据测于 1× RTX 4090 + Threadripper PRO 5995WX，54 组实测全程 `graph_skips = 0`）。完整双基线矩阵（`HEAD`、`0T`、`AVX2`、`SSE4.2 60T/16T/8T`、`SSE2 16T/8T`、`32K/54.5K`、`MTP k=1`、`DFlash2` 与 248K 词表精度）见 [性能与精度总表](docs/BENCHMARKS.md) 与 [`results/zipinfer_dual_final_matrix_202612.json`](results/zipinfer_dual_final_matrix_202612.json)。

| 场景（`1× RTX 4090`） | 模型 | 无 CPU 终版 `0T`（终版 A） | **Hybrid AVX2（终版 B）** | 无 AVX `SSE4.2 16T / SSE2 8T` |
| :--- | :--- | :--- | :--- | :--- |
| **纯解码 `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B` (BF16) | `67.9 / 143.0 / 183.6` tok/s | **`86.4 / 239.0 / 392.1`** tok/s | `65.6–69.0 / 171–218 / 288–306` |
| **投机解码 `MTP k=1` (`B=1 / B=4`)** | `Qwen4-35B-A3B` (BF16) | `78.2 / 167.8` tok/s | **`114.4 / 311.8`** tok/s（`54.5K` `92.8`） | `91.4 / 259.1` · `83.8 / 247.7` |
| **投机解码 `DFlash2` (`B=1 / B=4`)** | `Qwen4-35B-A3B` (BF16) | `65.2 / 56.0` tok/s | **`147.6 / 269.1`** tok/s（较上代 `+50%`） | `99.2 / 176.8` · `85.0 / 131.0` |
| **纯解码 `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B-FP8` | `90.9 / 265.9 / 411.0` tok/s | **`96.4 / 289.4 / 489.2`** tok/s | `93.1 / 265.6 / 461.4` · `93.2 / 263.9 / 423.4` |
| **投机解码 `MTP / DFlash2` (`B=1 / B=4`)** | `Qwen4-35B-A3B-FP8` | `118.0 / 344.4` · `118.6 / 205.0` | **`128.8 / 374.8`** · **`155.0 / 366.0`** | `122.5–145.7` (`B1`) · `285–388` (`B4`) |
| **纯解码 `B=1 / B=4 / B=8`** | `Qwen3.8-Flash-Next-FP8` (80B) | `20.3 / 61.8 / 52.0` tok/s | **`44.0 / 143.3 / 159.5`** tok/s | `38.7 / 95.8 / 101.5` · `32.6 / 71.5 / 72.3` |
| **投机解码 `MTP / DFlash2` (`B=1 / B=4`)** | `Qwen3.8-Flash-Next-FP8` (80B) | `18.0 / 28.4` · `9.4 / 19.1` | **`55.0 / 164.8`** · **`67.2 / 135.0`** | `41.8–41.9` (`B1`) · `59.6–90.4` (`B4`) |
| **长上下文 `54.5K` / `128K` 预填充** | `Qwen4-35B` / `Qwen3.8-FP8` | `4.51 秒` / `9.38 秒`（`54.5K`） | **`9.97 秒 / 14.70 秒`**（`128K`，支持至 `1M`） | `0` 图跳过，虚拟全上下文 |
| **12K Agent 缓存增量 TTFT** | `Qwen4-35B` / `Qwen3.8-FP8` | — | **`0.25 秒 / 0.34 秒`**（较冷启提速 `10×–13×`） | — |
| **32K 多并发 `B=4`（`PLE` 分块修复）** | `Qwen3.8-Flash-Next-FP8` (80B) | **`46.12`** tok/s（`75.1%` 命中，`0` OOM） | `0` MoE 槽位损失（`1,793` 槽位） | `graph_skips = 0`，`96/96` 贪心一致 |

### 精度验证与硬门禁（248K 全词表 + 零 `SIGILL`）

- **248,320 全词表对齐（对比 `HEAD 91f3f2d`）**：
  - `Qwen4-35B-A3B`（ZipBF16）：**`100.0%` Top-1**，`32/32`（`B1`）/ `128/128`（`B4`）贪心全一致，平均 $D_{\text{KL}} = 2.8\times 10^{-4}\text{–}4.6\times 10^{-3}$。
  - `Qwen4-35B-A3B-FP8`：**`100.0%` Top-1**，`32/32` / `128/128` 贪心全一致，`32K` `Final A` 对比 `HEAD` **`KL = 0.0`**。
  - `Qwen3.8-Flash-Next-FP8`：**`100.0%` Top-1（`B1`）**，`32K` `Final A` **`24/24`（`B1`, `KL = 0.0`）/ `96/96`（`B4`, `KL = 7.98e-6`）贪心全一致**。
- **无 AVX 零 `SIGILL` 反汇编审计（`objdump -d`）**：全部 `SSE2` / `SSE4.2` 非 AVX 产物共审计 **252,165 条指令**，**`0` 条 AVX/AVX2/FMA/AVX-512 违规指令**；`pytest` 全量 **`117 passed, 0 failed`**。
- **实机 Agent 验收（`benchmarks/zipinfer/bench_real_agent_eval.py --run-cli`）**：`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next-FP8` 在 BFCL（`12/12`）、SWE `pytest`（`3/3`）、多模态（`8/8`）及实机 **Claude Code** / **Codex CLI** 上均 **100% 通过**。

### 测试机器配置与兼容范围

| 组件 | 主评测机器配置 | 兼容与低配扩展 |
| :--- | :--- | :--- |
| **GPU** | `1× NVIDIA RTX 4090`（`24,564 MiB` GDDR6X，SM89，`450 W` TDP） | 支持 `12–16 GiB` 显存卡（RTX 3060/4070/4080/5080，SM80–SM120），由 `--moe-cache-auto` + `UnifiedVMMPool` 动态复用 |
| **主机 CPU** | `AMD Ryzen Threadripper PRO 5995WX`（64 核 128 线程，`256 MiB` L3，AVX2/FMA） | 全 x86-64 兼容：`AVX-512` / `AVX2`（自动 `hybrid`）、无 AVX 老旧 `SSE4.2` / `SSE2`（`0 SIGILL`）、或低核 CPU（纯 GPU `--moe-strategy offload` `0T`） |
| **PCIe / 主机内存** | PCIe Gen4 x16（pinned H2D `~25 GB/s`），`503 GiB` DDR4 ECC | PCIe Gen3/Gen4/Gen5；35B 模型最低 `64 GiB` 内存（80B FP8 建议 `>= 128 GiB`） |
| **软件栈** | Linux，NVIDIA 驱动 `580.159.04`，CUDA `13.0 / 13.2`，PyTorch `2.11.0+cu130` | CUDA `12.4+`，Python `3.10–3.12`（详见 [低显存与内存兼容指南](docs/hardware_compatibility.md)） |

完整对比（含 vLLM/SGLang、1M 上下文、248K 词表精度、零 `SIGILL` 审计与 [MiniMax-H3 音视频插件](docs/DIFFUSION_H3.md)）见 [性能与精度总表](docs/BENCHMARKS.md)。

## 快速开始

直接加载标准 HuggingFace BF16 / FP8 目录即可启动，无需提前量化：

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"

# 按本机显存、CPU ISA/核数、内存与目标并发自动规划并启动
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --ctx 131072 --concurrency 4

# 终版 A：无 CPU 纯 GPU 版（0T，不依赖主机多核 CPU，内置 M3-b 跨层预取 + M3-c 双微批 Ping-Pong）
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy offload --moe-cache-auto --num-tokens 131072

# 终版 B：Hybrid 全栈协同版（自动适配 AVX2 / SSE4.2 / SSE2 + 启动冷 DRAM 标定 + MTP k=1）
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
  --speculative-algorithm mtp --speculative-num-steps 1

# 5 秒零依赖协议体检 + 一键接入本地 Claude Code 或 Codex CLI
python scripts/check_agent_endpoint.py --base-url http://127.0.0.1:1919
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
