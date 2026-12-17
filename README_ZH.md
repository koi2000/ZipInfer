<div align="center">

# ZipInfer

**面向单张 RTX 4090 的高保真压缩大模型推理引擎（基于 FreeToken，支持 4K 到 1M 上下文、多模态与 Agent 场景）**

[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0A66C2.svg)](https://koi2000.github.io/ZipInfer/zh/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)

[English](README.md) | **简体中文** | [在线文档网站](https://koi2000.github.io/ZipInfer/zh/) | [更新日志](CHANGELOG.md)

</div>

**ZipInfer** 基于开源推理引擎 [FreeToken](https://github.com/FlashML-org/FreeToken) 深度改造，目标是让单张 RTX 4090（24 GiB 显存）在不做有损 4-bit 权重量化的前提下，把百 GB 级别的前沿模型（如 106 GiB `Qwen4-35B-A3B`、129 GiB FP8 / 335 GiB BF16 `Qwen3.8-Flash-Next`、52 GiB `Qwen3.8-27B`）跑快、跑稳，同时兼容 12 到 16 GiB 显存卡和 64 GiB 内存主机。

默认只需要单一总开关 `ZIPINFER_MODE=auto`（关闭对比原生基线时设为 `off`，需要严格确定性时设为 `deterministic`），不需要手动配置一堆碎片环境变量。

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="94%" alt="ZipInfer 架构图"/>
</p>

## 和原生 FreeToken 的对比（1× RTX 4090 24 GiB）

先说明测试环境与模式差异：

- **hybrid 混合模式（需要多核 CPU 协同）**：热专家留在 GPU 显存里算，显存装不下的冷专家由主机多核 CPU 原地计算，免去走 PCIe 搬运。以下 hybrid 数据测于单张 RTX 4090 + 64 核 Threadripper CPU；如果你的主机 CPU 核数较少（例如 8 核或 16 核），hybrid 速度会相应受 CPU 核数与内存带宽影响。
- **纯 GPU Offload 模式（`0T`，不用 CPU 算 MoE）**：所有专家都在 GPU 上计算，不依赖大核数 CPU，适合普通桌面处理器环境。
- **精度口径**：权重与 KV 存储使用 `OS-ZipFloat` / `ZipKV` 紧凑编码（不做低比特权重量化，可精确还原存储权重），默认 `auto` 模式的预填充计算使用低精度 Tensor Core 加速，整体端到端推理仍存在微小数值误差，目标是尽可能保留原始模型的数值精度（全 248K 词表 KL 散度低于有损 FP8/NVFP4，实机工具调用与 `pytest` 100% 通过）；需要确定性计算可切 `ZIPINFER_MODE=deterministic`。

### 1. hybrid 混合模式（单张 4090 + 多核 CPU 协同，开启视觉）

| 常见场景 | `Qwen4-35B-A3B` (106G BF16)<br>FreeToken (`off`) vs **ZipInfer (`auto`)** | `Qwen3.8-Flash-Next-FP8` (129G FP8)<br>FreeToken (`off`) vs **ZipInfer (`auto`)** |
| :--- | :--- | :--- |
| 单路生成 (`B=1` 纯 Decode) | 56.6 vs **87.2 tok/s**（开 MTP 达 **109.9 tok/s**） | 37.9 vs **46.4 tok/s**（开 MTP **49.6 tok/s**） |
| 4 路并发 (`B=4` 聚合吞吐) | 默认 KV 仅并发 3 路（103.7 tok/s） vs **4 路 220.2 tok/s**（开 MTP **238.3 tok/s**） | 默认 KV 仅并发 3 路（77.9 tok/s） vs **4 路 112 到 134 tok/s** |
| 12K 多轮 Agent 缓存命中增量 TTFT | 2.59 秒 vs **0.25 秒**（快 10.3 倍） | 4.40 秒（优化前） vs **0.34 秒**（快 12.8 倍） |
| 512 / 2K 短中文本冷启动 | 0.40 秒 / 1.42 秒 vs **0.39 秒 / 0.67 秒** | 4.42 秒 / 4.42 秒 vs **0.88 秒 / 1.47 秒** |
| 128K 长上下文预填充 | 24.06 秒（优化前） vs **9.97 秒**（原生默认超 8K 上限） | 67.96 秒（优化前） vs **14.70 秒**（原生默认超 8K 上限） |
| 实机 Agent 验收（BFCL + SWE `pytest` + 视觉 + Claude Code & Codex CLI） | 全过，4 套总耗时 241.1 秒 vs **117.5 秒**（Claude Code 34.8 秒降到 **11.1 秒**） | **100% 全过**（BFCL 12/12、SWE 3/3、视觉 8/8、两个 CLI 全过，总耗时 **275.8 秒**） |

### 2. 纯 GPU Offload（不靠多核 CPU）与低配机器兼容

| 场景 | 原生 FreeToken | **ZipInfer** |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B` 纯 GPU Offload (`0T`) 4K `B=4` / `B=8` | 46.4 / 47.3 tok/s | **71.0 / 118.6 tok/s** |
| `Qwen4-35B-A3B` 纯 GPU Offload (`0T`) 64K 预填充 | 42.1 秒 | **11.8 秒** |
| `Qwen3.8-27B`（52G 稠密 BF16）4K 首字延迟 / 主机峰值内存 | 2.74 秒 / 90.0 GiB | **1.35 秒 / 41.8 GiB** |
| 模拟 12G / 16G 显存跑 `Qwen4-35B-A3B` | 启动即 OOM | **零 OOM 稳定运行**（峰值主机内存 57.9 GiB，不到 64G） |
| 335.3 GiB BF16 `Qwen3.8-Flash-Next`（零磁盘流式） | 24G 显存 OOM | **170 GiB 主机内存 + 0 B 额外磁盘可运行**（支持至 1M 上下文） |

更完整的并发、1M 长上下文、248K 词表精度、Green Context 混布、低显存矩阵以及 `MiniMax-H3` 音视频扩散插件数据，请看 [性能与精度总表](docs/BENCHMARKS.md) 与 [`results/`](results/) 下的原始 JSON 文件。

## 主要做了哪些改动

1. **权重与 KV 紧凑编码 (`OS-ZipFloat`)**：针对 BF16 指数集中的特点做 3-bit 查表编码，显存、主机内存和 PCIe 搬运量直接少 28% 到 30%，加载时还原回原权重而无需 4-bit 量化。CPU 混合模式下直接在 AVX2 寄存器里边解边算（比读原生 BF16 快 1.39 倍），多 token 冷扫描启用 `_MM_HINT_NTA` 保护 L3 缓存。
2. **调动 4090 闲置 Tensor Core (`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`)**：通过按块 2 的幂次指数平移，把数据安全送进 4090 满速的 FP16 累加 Tensor Core（BF16 330T、FP8 660T），算完一小块再汇总到 FP32，消除溢出并显著加快预填充。
3. **动态统一显存池 (`UnifiedVMMPool`) 与 Radix 下的按层预填充**：基于 2 MiB CUDA VMM 物理页和固定虚拟地址，KV 缓存、MoE 专家缓存和 Prefill 临时残差共享显存池，扩缩容过程零 CUDA Graph 重录，显存不足时冷 KV 页自动溢流到主机内存。同时打通 Radix 缓存下的 Layer-First 扫描，长上下文只需扫一遍权重，且残差留在显存里不走 PCIe。
4. **面向 Agent 的稀疏预填充与视觉加速**：去掉每层清理缓存时的隐式主机同步，将 CPU/GPU 三路稀疏分流扩展到 FP8 和 BF16（覆盖到 4096 token），让多轮缓存命中的短增量请求不再全量搬运冷专家；Decode 跨 64 token 边界自动写回状态快照；视觉编码器支持无损流式搬运、多图 Varlen 注意力和 256 MB Host LRU 缓存。
5. **全链路投机解码 Verify CUDA Graph**：为 GQA 和 QSA 注意力后端补齐 Verify 阶段 CUDA Graph 捕获（支持 MTP 与含因果掩码的 DFlash2），零回退 eager。

## 快速开始

直接加载标准 HuggingFace 的 BF16 或 FP8 权重目录即可启动，不需要预先量化。

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"

# 1. 按本机显存、内存与目标上下文自动规划并启动服务
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --ctx 131072 --concurrency 4

# 2. 如果要开启 MTP 投机解码（B=1 达 109.9 tok/s，B=4 达 238.3 tok/s）
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
  --max-running-req 4 --mm-encoder-weights host \
  --speculative-algorithm mtp --speculative-num-steps 1

# 3. 一键接入本地 Claude Code 或 Codex CLI
zipinfer launch claude --server http://127.0.0.1:1919
zipinfer launch codex  --server http://127.0.0.1:1919
```

想提前离线生成 MoE 缓存，或者把稠密模型无损压缩归档 / 逐比特还原，可以使用 [`scripts/convert_to_zipfloat.py`](scripts/convert_to_zipfloat.py)（支持 GPU 和纯 CPU），具体用法见 [无损权重转换手册](docs/MODEL_CONVERSION.md)。

## 文档网站与进阶指南

完整文档已发布至在线文档网站 **[https://koi2000.github.io/ZipInfer/zh/](https://koi2000.github.io/ZipInfer/zh/)**（[English](https://koi2000.github.io/ZipInfer/)）：

- [安装指南](docs/install.md) 与 [快速上手](docs/quickstart.md)
- [低显存与受限内存自动规划 (`hardware_compatibility.md`)](docs/hardware_compatibility.md)
- [系统架构与源码索引 (`ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [投机解码 MTP 与 DFlash2 指南 (`SPECULATIVE_DECODING.md`)](docs/SPECULATIVE_DECODING.md)
- [Claude Code / Codex / 多模态 Agent 接入指南 (`AGENT_INTEGRATION.md`)](docs/AGENT_INTEGRATION.md)
- [性能与精度总表 (`BENCHMARKS.md`)](docs/BENCHMARKS.md) 与 [低配实测报告 (`EXPERIMENT_PLAN.md`)](docs/EXPERIMENT_PLAN.md)
- [MiniMax-H3 音视频加速插件 (`DIFFUSION_H3.md`)](docs/DIFFUSION_H3.md)
- [6 场景 Profiling 与免重启热更新 (`PROFILING_AND_HOTRELOAD.md`)](docs/PROFILING_AND_HOTRELOAD.md)
- [环境变量与 Python API 参考 (`ENV_REFERENCE.md`)](docs/ENV_REFERENCE.md) 与 [CLI 参数 (`cli.md`)](docs/cli.md)
- [基准复现脚本目录 (`benchmarks/zipinfer/README.md`)](benchmarks/zipinfer/README.md) 与 [更新日志 (`CHANGELOG.md`)](CHANGELOG.md)

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源，核心引擎构建于开源项目 [FreeToken](https://github.com/FlashML-org/FreeToken)。
