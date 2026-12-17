---
title: ZipInfer 中文文档主页
---

# ZipInfer

**面向单张 RTX 4090 的高保真压缩大模型推理引擎（基于 FreeToken，支持 4K 到 1M 上下文、多模态与 Agent 场景）**

<div class="zi-cta">
  <a class="md-button md-button--primary" href="../quickstart/">快速开始</a>
  <a class="md-button" href="../BENCHMARKS/">性能与精度实测</a>
  <a class="md-button" href="../ARCHITECTURE/">系统架构</a>
  <a class="md-button" href="../AGENT_INTEGRATION/">Agent 与多模态接入</a>
</div>

**ZipInfer** 基于开源引擎 [FreeToken](https://github.com/FlashML-org/FreeToken) 改造，目的是让单张 RTX 4090（24 GiB）在不做 4-bit 有损权重量化的情况下，顺畅运行 52 到 335 GiB 的前沿 BF16 / FP8 大模型，并直接支持本地 Claude Code、Codex CLI 等编码 Agent，同时向下兼容 12 到 16 GiB 显存卡与 64 GiB 内存主机。

默认只有一个总开关 `ZIPINFER_MODE=auto`（`off` 为原生 FreeToken 基线，`deterministic` 为批不变确定性模式），开箱即用。

![ZipInfer 架构图](../figures/fig1_architecture.png)

## 和原生 FreeToken 的主要场景对比（1× RTX 4090 24 GiB）

!!! note "关于 hybrid 模式的 CPU 说明"
    下面的 **hybrid 模式** 会同时使用 GPU 和主机多核 CPU：热专家留在显存里由 GPU 计算，显存装不下的冷专家交给 CPU 原地算，省去走 PCIe 搬运。测试主机为 RTX 4090 + 64 核 Threadripper CPU，因此 hybrid 模式的绝对速度与主机 CPU 核数及内存带宽相关。普通桌面 CPU 也可以选择纯 GPU Offload（`0T`），下面同时列出了两种模式的结果。

### 1. hybrid 混合模式（4090 + 多核 CPU，开启视觉）

| 使用场景 | `Qwen4-35B-A3B` (106G BF16)<br>FreeToken (`off`) vs **ZipInfer (`auto`)** | `Qwen3.8-Flash-Next-FP8` (129G FP8)<br>FreeToken (`off`) vs **ZipInfer (`auto`)** |
| :--- | :--- | :--- |
| 单路生成 (`B=1` 纯 Decode) | 56.6 vs **87.2 tok/s**（开 MTP **109.9 tok/s**） | 37.9 vs **46.4 tok/s**（开 MTP **49.6 tok/s**） |
| 4 路并发 (`B=4` 聚合吞吐) | 仅并发 3 路（103.7 tok/s） vs **4 路 220.2 tok/s**（开 MTP **238.3 tok/s**） | 仅并发 3 路（77.9 tok/s） vs **4 路 112 到 134 tok/s** |
| 12K 多轮 Agent 缓存命中增量 TTFT | 2.59 秒 vs **0.25 秒** | 4.40 秒（优化前） vs **0.34 秒** |
| 512 / 2K 冷启动 TTFT | 0.40 秒 / 1.42 秒 vs **0.39 秒 / 0.67 秒** | 4.42 秒 / 4.42 秒 vs **0.88 秒 / 1.47 秒** |
| 128K 长上下文预填充 | 24.06 秒（优化前） vs **9.97 秒** | 67.96 秒（优化前） vs **14.70 秒** |
| 实机 Agent（BFCL + SWE `pytest` + 视觉 + Claude Code & Codex CLI） | 全过，总耗时 241.1 秒 vs **117.5 秒**（Claude Code 34.8 秒降到 **11.1 秒**） | **100% 全过**（BFCL 12/12、SWE 3/3、视觉 8/8、两个 CLI 全过） |

### 2. 纯 GPU Offload（不用 CPU 算 MoE）与小配置兼容

- **`Qwen4-35B-A3B` 纯 GPU Offload (`0T`)**：4 路并发生成从 FreeToken 的 46.4 tok/s 提到 **71.0 tok/s**，8 路并发从 47.3 tok/s 提到 **118.6 tok/s**，64K 预填充从 42.1 秒降到 **11.8 秒**。
- **`Qwen3.8-27B`（52G 稠密 BF16）**：4K 首字延迟从 2.74 秒降到 **1.35 秒**，主机峰值内存从 90.0 GiB 降到 **41.8 GiB**。
- **低显存与受限内存**：27B / 35B / 106B 三款 BF16 模型主机峰值内存均压进 **64 GiB 以内**；模拟 12G / 16G 显存上限下 36/36 项测试零 OOM（原生 FreeToken 启动 `Qwen4-35B` 直接 OOM）。

## 我们做的核心改动

1. **权重与 KV 紧凑存储 (`OS-ZipFloat` / `ZipKV`)**：权重和 KV 体积减少约 28% 到 30%，无需低比特权重量化，端到端计算仍存在微小数值误差但尽可能保留原始精度；CPU 混合侧通过寄存器融合 AVX2 直接解压乘加，配合多 token 冷扫描的非临时预取保护 L3 缓存。
2. **闲置 Tensor Core 预填充 (`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`)**：按块 2 的幂次指数平移进入 4090 满速 FP16 累加单元再排空至 FP32，兼顾预填充算力与数值保真度。
3. **动态统一显存池 (`UnifiedVMMPool`) 与 Radix 按层扫描**：用 2 MiB CUDA VMM 物理页在固定虚拟地址上动态分配 KV、MoE 槽位与 Prefill 残差，全程 0 次 CUDA Graph 重录，128K 预填充无需反复搬运权重与激活。
4. **Agent 多轮稀疏预填充与视觉加速**：消除每层清理缓存时的主机同步，冷专家交给 CPU 原地算、热专家走 GPU；支持多轮 Decode 边界状态快照与 ViT 压缩流式搬运。
5. **全链路投机解码 Verify CUDA Graph**：GQA 与 QSA 后端均原生支持 Verify 阶段录图（MTP 与 DFlash2 零跳过）。

## 文档导航

| 主题 | 文档链接 | 内容摘要 |
| :--- | :--- | :--- |
| 安装与快速开始 | [Installation](../install.md) · [Quickstart](../quickstart.md) | CUDA 12.4/13.2 安装、一键启动器与首次请求 |
| 低显存与受限内存兼容 | [Hardware Compatibility](../hardware_compatibility.md) | 12/16/24 GiB 显存与 32 到 64 GiB 内存自动规划 |
| 系统架构与源码索引 | [Architecture](../ARCHITECTURE.md) | 核心子系统、VMM 内存池、多精度 TC 与源码位置 |
| 无损权重转换手册 | [Model Conversion](../MODEL_CONVERSION.md) | `OS-ZipFloat` 字节规范与 GPU/CPU 离线转换校验 |
| 投机解码指南 | [Speculative Decoding](../SPECULATIVE_DECODING.md) | MTP 与 DFlash2 全链路 Verify CUDA Graph 部署与实测 |
| Agent 与多模态接入 | [Agent Integration](../AGENT_INTEGRATION.md) | Claude Code、Codex CLI、OpenCode、Cline、Cursor 接入教程 |
| MiniMax-H3 音视频加速 | [MiniMax-H3 DiT](../DIFFUSION_H3.md) | 37.8B FL2VA 多精度与双卡 `ZipPipe-SHM` 插件指南 |
| Profiling 与免重启热更新 | [Profiling & Hot-Reload](../PROFILING_AND_HOTRELOAD.md) | 6 场景瓶颈画像与 `ZIPINFER_DEV_HOTRELOAD=1` 迭代流 |
| 性能与精度总表 | [Benchmarks Hub](../BENCHMARKS.md) · [E1–E4 Report](../EXPERIMENT_PLAN.md) | 完整对比图表、248K $D_{\text{KL}}$ 精度表与复现命令 |
| CLI 与环境变量参考 | [CLI](../cli.md) · [Env & Python API](../ENV_REFERENCE.md) | `ZIPINFER_MODE`、高级覆写与 Python 接口 |
