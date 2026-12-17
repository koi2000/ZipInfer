---
title: ZipInfer 中文文档主页
---

# ZipInfer 中文文档

**面向单张 RTX 4090 与低显存 / 受限内存环境的无损权重压缩前沿大模型高性能推理引擎（27B–335.3 GiB · 4K–1M 上下文 · 0 比特误差权重与 KV 存储）**

<div class="zi-cta">
  <a class="md-button md-button--primary" href="../quickstart/">快速开始</a>
  <a class="md-button" href="../BENCHMARKS/">性能与精度实测</a>
  <a class="md-button" href="../ARCHITECTURE/">系统架构</a>
  <a class="md-button" href="../AGENT_INTEGRATION/">Agent 与多模态接入</a>
</div>

<div class="zi-kpi-row">
  <div class="zi-kpi">
    <div class="zi-kpi-val">4.62× / 2.41×</div>
    <div class="zi-kpi-lbl">128K 长上下文预填充加速（7,983 / 11,770 tok/s，0 MiB 激活 PCIe）</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">12.78×</div>
    <div class="zi-kpi-lbl">12K Agent Radix 增量 TTFT 加速（FP8：4,396 → 344 ms）</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">109.9 / 238.3 tok/s</div>
    <div class="zi-kpi-lbl">Qwen4-35B MTP Verify CUDA Graph（B=1 / B=4 聚合，0 跳过）</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">100% PASS</div>
    <div class="zi-kpi-lbl">BFCL + SWE pytest + 多模态 + 实机 Claude Code &amp; Codex CLI</div>
  </div>
</div>

![ZipInfer 单卡无损推理架构图](../figures/fig1_architecture.png)

---

## 核心架构升级（零环境变量默认体验：`ZIPINFER_MODE=auto`）

**ZipInfer** 基于开源引擎 [FreeToken](https://github.com/FlashML-org/FreeToken) 深度重构，默认仅需单一顶层开关 **`ZIPINFER_MODE=auto | deterministic | off`** 即可自动开启全栈单卡优化，无需手动拼接数十个碎片化环境变量：

1. **0 比特无损权重编码与零缓冲 Host AVX2 MoE**：`OS-ZipFloat` 3-bit Top-7 指数查找表（`~11.47 bits/param`，显存/内存/PCIe 直降 `28%–30%`，GPU 比 `DFloat11` 快 `4.19×`）+ 寄存器融合 AVX2 `vpshufb`（比原生 BF16 AVX2 快 `1.39×`）+ 5995WX 256 MiB L3 非临时预取 `_MM_HINT_NTA`（仅对 `m >= 3` 冷专家扫描保护热集）。
2. **闲置硅片多精度 Tensor Core 预填充**：`ZipScale-FP16`（`323.6 TFLOPS` `HMMA.F16`，`150,000×` 异常值下 `0% NaN`）、`ZipScale-FP8`（`448/2^k` 精确网格 `mma.f16.e4m3.e4m3.f16`，L0 实测 **`391.6 TFLOPS`**）、`ZipMP-4Pipe`（最高 `219.5 TFLOPS`）与零 `atomicAdd` 的 `K128` BF16 MoE。
3. **统一 CUDA VMM 动态显存池（`UnifiedVMMPool`）**：以 2 MiB CUDA Driver VMM 物理 Slab 与固定虚拟地址统一调度 KV Cache、MoE Expert Cache 与 Prefill 瞬态残差流，`4K → 128K → 1M` 全程 **`0` 次 CUDA Graph 重录**，触底时自动按页无缝溢流至 Pinned Host RAM。
4. **Layer-First + `HybridRadixCache` + 零激活 PCIe**：解除 Radix 缓存下 Layer-First 禁用，支持 `start_offset >= 0` 与 `×64` GDN+PLE 快照写回，并通过 `UnifiedVMM` LIFO 临时借用显存驻留残差流（`act_pcie = 0.0 MiB`），将 128K 预填充从 PCIe 瓶颈彻底转移为 GPU 算力受限（`Qwen3.8-FP8` `67.96s → 14.70s` **`4.62×`**、`Qwen4-35B` `24.06s → 9.97s` **`2.41×`**）。
5. **零同步失效 + 三路重尾稀疏预填充（`T <= 4096`）**：Triton 0-sync `invalidate_prefill_slots` 消除 48×/40× `cudaStreamSynchronize` 停顿；同时打通 `fp8_block` 与 `zip_bf16_blob` 的 CPU/PCIe/Hit-D2D 三路并发稀疏预填充，`Qwen3.8-FP8` 12K 缓存增量提速 **`12.78×`**（`4,396 → 344 ms`）、512/2K 冷预填充提速 **`5.03×` / `3.00×`**。
6. **全链路投机解码 Verify CUDA Graph（`MTP` &amp; `DFlash2`）**：为 `ZipGQAAttnBackend` 与 `ZipQSASparseAttnBackend` 打通原生 `phase="verify"` CUDA Graph（含 `DFlash2` `is_causal` 与 `OS-ZipFloat` 草稿压缩），**`0` 次回退 eager**；`Qwen4-35B + mtp_k1` 达 **`109.94 tok/s`**（`B=1`）/ **`238.3 tok/s`**（`B=4` 聚合），`Qwen3.8-FP8 + dflash2` 在 54.5K 上下文达 **`51.74 tok/s`**。
7. **单卡弹性 Green Context P/D 与多模态 ViT 加速**：`1.41 μs` 零重建三流切换破解 32-SM ALU 悬崖（P99 TPOT 降 `10.3×–19.1×`）；Vision Encoder 集成 `OS-ZipFloat` 异步双缓冲 PCIe 流式搬运（`1.33×` 减量）、Varlen FlashAttention 与 `256 MiB` Pinned-Host LRU `EncoderCache`。
8. **生产级 Agent 生态与 `MiniMax-H3` 音视频扩散插件**：完整兼容 OpenAI（`/v1/chat/completions`, `/v1/responses`）与 Anthropic（`/v1/messages`）协议，双主力模型在实机 **Claude Code `2.1.197`** 与 **Codex CLI `0.171.0`** 带图+`pytest` 评测中实现 **100% PASS**；同时内置零侵入 `MiniMax-H3`（37.8B FL2VA DiT）多精度加速插件（单卡 `3.08×` / 去噪破百秒，双卡 `ZipPipe-SHM` 破 60 秒）。

---

## 双主力模型最新端到端验收（1× RTX 4090 24 GiB，独占串行）

| 指标（`ZIPINFER_MODE=auto`，开启 Vision） | `Qwen3.8-Flash-Next-FP8` (48L 512E) | `Qwen4-35B-A3B` (40L 256E BF16) |
| :--- | :---: | :---: |
| **冷启动就绪 (`boot_s`) / 峰值显存** | `92.9 s` / `23,413 MiB` | `41.3 s` / `23,293 MiB` |
| **S4 128K 预填充 (`TTFT` / 吞吐 / 加速)** | **`14.70 s`** (`7,983 tok/s`, **`4.62×`**) | **`9.97 s`** (`11,770 tok/s`, **`2.41×`**) |
| **S5 12K Radix 增量 (`99.5%–99.6%` 命中)** | **`344.1 ms`** (**`12.78×`** vs 优化前) | **`198.4 ms`** (冷启动 `1,634.6 ms`) |
| **`B=1` 纯解码 (`auto` / `mtp_k1` / `54.5K`)** | `46.4` / **`49.6 tok/s`** (`54.5K DFlash2`: **`51.7`**) | `87.2` / **`109.9 tok/s`** (`54.5K mtp_k1`: **`83.7`**) |
| **`B=4` 并发聚合解码 (`auto` / `mtp_k1`)** | `112.2` / **`114.2 tok/s`** (`S2`: **`134.2`**) | `220.2` / **`238.3 tok/s`** (`S2`: **`225.8`**) |
| **Suite 1 BFCL 工具调用 (12 项 + 12.8K 前缀)** | **`12/12 (100%)`** (`cold 5.26s → cached 569ms`, `9.25×`) | **`12/12 (100%)`** (`cold 2.51s → cached 250ms`, `10.02×`) |
| **Suite 2 沙箱 SWE 编程 (`pytest`, 防篡改)** | **`3/3 (100%)`** (`msg_start 20/20`, 缓存保留 `97.4%`) | **`3/3 (100%)`** (`msg_start 14/14`, 缓存保留 `96.6%`) |
| **Suite 3 多模态 Vision + 缓存 + 3 图批处理** | **`8/8 (100%)`** (`T2 892ms`, `3图 1,291ms`) | **`8/8 (100%)`** (`T2 262ms`, `3图 550ms`) |
| **Suite 4 实机 `Claude Code` &amp; `Codex CLI`** | **`PASS (30.8s)` · `PASS (38.8s)`** | **`PASS (11.1s)` · `PASS (15.8s)`** |

---

## 文档导航

| 主题 | 文档链接 | 内容摘要 |
| :--- | :--- | :--- |
| **安装与快速开始** | [Installation](../install.md) · [Quickstart](../quickstart.md) | CUDA 12.4/13.2 安装、一键启动器与首次请求 |
| **低显存 / 受限内存兼容** | [Hardware Compatibility](../hardware_compatibility.md) | 12/16/24 GiB 显存与 32/64 GiB 内存自动规划 (`SolvePlanner`) |
| **系统架构与算子全景** | [Architecture](../ARCHITECTURE.md) | 9 大核心支柱、VMM 内存池、多精度 TC、ViT 与源码索引 |
| **无损权重转换手册** | [Model Conversion](../MODEL_CONVERSION.md) | `OS-ZipFloat` 字节规范与 GPU/CPU 离线转换及 0-bit 校验 |
| **投机解码指南** | [Speculative Decoding](../SPECULATIVE_DECODING.md) | MTP 与 DFlash2 全链路 Verify CUDA Graph 部署与调优 |
| **Agent 与多模态接入** | [Agent Integration](../AGENT_INTEGRATION.md) | Claude Code、Codex CLI、OpenCode、Cline、Cursor、Aider 实战 |
| **MiniMax-H3 音视频加速** | [MiniMax-H3 DiT](../DIFFUSION_H3.md) | 37.8B FL2VA 多精度与双卡 `ZipPipe-SHM` 加速全谱 |
| **Profiling 与免重启热更新** | [Profiling &amp; Hot-Reload](../PROFILING_AND_HOTRELOAD.md) | 6 场景瓶颈画像与 `ZIPINFER_DEV_HOTRELOAD=1` 秒级迭代 |
| **性能与精度总表** | [Benchmarks Hub](../BENCHMARKS.md) · [E1–E4 Report](../EXPERIMENT_PLAN.md) | 全部对比图表、瓶颈转移证据、248K $D_{\text{KL}}$ 与复现命令 |
| **CLI 与环境变量参考** | [CLI](../cli.md) · [Env &amp; Python API](../ENV_REFERENCE.md) | `ZIPINFER_MODE`、高级覆写与 Python 模块接口 |
