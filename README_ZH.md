<div align="center">

# ZipInfer

**面向单张 RTX 4090 与低显存/受限内存环境的无损权重压缩前沿大模型高性能推理引擎（27B–335 GiB · 4K–1M 上下文 · 0 比特误差权重与 KV 存储）**

[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0A66C2.svg)](https://koi2000.github.io/ZipInfer/zh/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)
[![GPU](https://img.shields.io/badge/Flagship-1x%20RTX%204090%20(24%20GiB)%20%7C%2012--16%20GiB%20Compat-orange.svg)](#低显存与受限内存自动兼容一键启动器)

[English](README.md) | **简体中文** | [在线文档网站](https://koi2000.github.io/ZipInfer/zh/) | [更新日志](CHANGELOG.md)

</div>

---

**ZipInfer** 是一个基于 [FreeToken](https://github.com/FlashML-org/FreeToken) 深度重构的**单卡无损权重存储高性能推理引擎**，直接对标 FreeToken / vLLM / SGLang：
- **极致榨干单张 4090（24 GiB）**：通过 **`OS-ZipFloat`** 0 比特误差权重与 KV 存储压缩，结合经 248K 全词表 $D_{\text{KL}}$ 与标准数据集验证的近无损闲置硅片 Tensor Core 预填充（`ZipScale-FP16` / `ZipMP-4Pipe` / `ZipDet`），**无需有损权重量化**，即可在单张消费级 GPU 上高效运行 **52–335.3 GiB 前沿 BF16 稠密与 MoE 大模型**，支持 **4K–1M 长上下文**与 **多并发在线服务**。
- **低显存与受限内存全场景兼容**：内置硬件感知规划器（[`zipinfer_profile.py`](python/freetoken/zipinfer_profile.py) + [`scripts/zipinfer_launch.py`](scripts/zipinfer_launch.py)），自动适配 **12 GiB / 16 GiB / 24 GiB 显存**、**32 GiB / 64 GiB / 128+ GiB 主机内存**以及消费级/数据中心不同 GPU 架构。

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="96%" alt="ZipInfer 单卡无损推理架构图"/>
</p>

## 六大单卡无损 `Zip*` 核心优化

1. **无损权重压缩（`OS-ZipFloat` + 链路专用 `ZipFP8` + 零缓冲 AVX2 Host MoE）**：
   - 3-bit Top-7 指数查找表（`~11.47 bits/param`），显存、内存与 PCIe H2D 传输减少 **`28%–30%`**，**0 比特误差**；GPU 侧比 `DFloat11` 快 **`4.19×`**、避免 `ZipServ` 的多峰膨胀；CPU 混合解码通过零缓冲 AVX2 `vpshufb` 实现 **`1.39×` 加速**（比 ZSTD 快 `4.3×–5.5×`）。
2. **闲置硅片 Tensor Core 预填充（`ZipScale-FP16` + `ZipMP-4Pipe` 自适应双模）**：
   - 利用 AD102 闲置硅片协同定律（仅以 **0.96%** 的闲置 FP32 CUDA Core 排空累加器，解锁 **`+156.2 TFLOPS`** 满速 `HMMA.F16.F16`，**`62.5×` 杠杆**）；`0 B` 共享内存读取 `<1%` 压缩元数据完成精确 2 的幂次缩放，在 **`150,000×` 异常值**下 **`0% NaN`**，比无损 3-Pass `MSD/EmuGEMM-I` 快 **`1.18×–2.07×`**，误差比有损 `MSD-W8A16` 低 **`2.8×–7.3×`**；宽 $N$ 与分组 MoE 自动联动 24-kernel 零溢出 `ZipMP-4Pipe`（E2E 最高 **`219.5 TFLOPS`**）。
3. **单卡 4K–1M 超长上下文栈（`ZipKV`/`ZipIdx` + TC 精确 `PageMax` + Layer-First + `ZipAct` + `SolvePlanner`）**：
   - 溢出受控分层无损压缩 KV 池（`vram_zip` ↔ `host_zip`）、零误差两阶段 Tensor-Core `PageMax` 稀疏注意力、按层瞬态 KV 预填充与 4-bit 指数查找表无损激活压缩（含逃逸指数），单张 24 GiB 4090 即可将 **250 GiB BF16 `Qwen3.8-Flash-Next`** 与 **106 GiB BF16 `Qwen4-35B-A3B`** 推至 **1M 上下文**。
4. **低显存 / 受限内存兼容与流式压缩常驻**：
   - **流式压缩常驻（Streaming Compressed Residency）** 消除加载显存尖峰，将 52 GiB `Qwen3.8-27B` 常驻层数从 `20` 提升至 **`24–30` 层**（KV 容量 **`2.8×–3.4×`**）；低内存场景自动开启 **Disk PLE** 与纯压缩 0T Offload，低显存（12–16 GiB）自动切换 `host_zip` 保护专家槽位，避免 OOM。
5. **单卡弹性 Green Context P/D（`ElasticZipPD` + SM 重平衡 + `GreenPDMoeStager`）**：
   - 破解融合解压导致的 **32-SM ALU 悬崖（`-42%` 至 `-46%` 带宽暴跌）**；常驻三流零重建 `cudaEvent` 切换仅 **`1.41 μs`**（比动态 `cuGreenCtxCreate` 重建 `3.439 ms` 快 **`2,436×`**），单相零损失，稠密 27B 突发 P+D 达成 **`100% TPOT <= 30 ms` SLO**，Offload MoE 的 P99 TPOT 降低 **`10.3×–19.1×`**，全面领先 `semi-PD`、`Nexus`、`Bullet`、`DuetServe` 与 `Sarathi`。
6. **并发门控 Offload 投机解码（`MTP` & `DFlash2`）**：
   - 打通稠密换层 MTP（52 GiB 27B `B=8` 达 **`27.86 tok/s`**）与 335.3 GiB 总检查点 MoE DFlash2（16K `B=4` 达 **`14.54 tok/s`**，1M FP8 达 **`57.13 tok/s`**），权重存储 0 比特无损（27B MTP 在 4K 与非投机贪心 SHA 完全一致，16K/32K 16G 与 24G MTP 互一致，相对非投机 16K/32K 存在差异）。

---

## 核心实测性能总览（1× RTX 4090 24 GiB，前沿 27B–335.3 GiB 模型）

### 真实在线 HTTP/SSE Agent、多模态与音视频扩散模型实测（`Qwen4-35B-A3B` · `Qwen3.8-Flash-Next` · `MiniMax-H3`）

通过 [`benchmarks/zipinfer/bench_real_agent_eval.py`](benchmarks/zipinfer/bench_real_agent_eval.py) 在**真实在线 HTTP 服务（开启 Vision `--mm-encoder-weights host`、`HybridRadixCache`、清理遗留 `FREETOKEN_*` 环境变量、真实客户端 SSE TTFT 与隔离目录防篡改 `pytest` 门禁）**下完成端到端对比（精度与数据口径说明：① `OS-ZipFloat` 权重与 `ZipKV` 存储为严格 **0 比特无损**；默认 `ZIPINFER_MODE=auto` 的 `ZipScale-FP16` 预填为**近无损计算**，确定性稠密算子用 `ZIPINFER_MODE=deterministic`［配 `zipinfer_launch.py --deterministic` 开启 `--router-batch-invariant` 与纯 GPU Offload；专家缓存冷启动 LRU 仍可能引入 1-ULP 漂移］；而 **`MiniMax-H3` INT8/SCM 扩散加速为近似有损计算**［`23.01–23.34 dB` PSNR，`mp4_bit_exact=false`］。② `Qwen4-35B-A3B` `auto`/`off` JSON 采用最新加固 Schema［含 `/proc/{pid}` 校验、0.5 s 峰值显存轮询、`server_boot_s`、`test_tampered: false`］；`results/zipinfer_real_agent_qwen38_flash_next_auto.json` 为上一版 Schema 记录［无 `/proc` 快照与峰值轮询，结束采样 `24,047 MiB`，`swe_02` 保留率按旧式舍入为 `95.3%`］，且其 `off` 24G OOM 依据来自离线套件 `results/zipinfer_agent_qwen38_flash_next_off.json`［`9.96 > 9.81 GiB`］）：

- **Agent 与多模态专项优化**：`HybridRadixCache` Decode 阶段 `×64` 边界 GDN+PLE 自动快照（跨轮保留 95%+ 已解码助手 token）、有界 Pinned-Host LRU `EncoderCache`（256 MiB / 0 B 显存）+ 多图单次 ViT 批处理（`encode_batch`）+ 62-bit 图像哈希防碰撞（`mm_pad_span`）、活跃稀疏预填三路并行（63 核 AVX2 CPU + `prefill_copy_stream` 异步 PCIe H2D + 1 TB/s Hit-D2D，常驻 Pinned D2H）、以及 Claude Code（`message_start` 真实用量、`is_error`）与 Codex CLI（`custom`/`local_shell` 工具、`reasoning_output_tokens`、`<think>` 防误重入）全协议修复。

| 指标（单张 RTX 4090，开启 Vision，真实客户端 HTTP/SSE，`ZIPINFER_MODE=auto`） | `Qwen4-35B-A3B` 原生 (`off`) | **`Qwen4-35B-A3B` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next-FP8` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next` BF16 (`auto`, `0 B` 磁盘)** |
| :--- | ---: | ---: | ---: | ---: |
| **冷启动就绪 (`server_boot_s`) / 峰值显存** | `44.32 s` / `23,303 MiB` | **`41.33 s` / `23,293 MiB`** | **`92.85 s` / `23,413 MiB`** | `281.0 s` / `24,047 MiB` *(`off` OOM)* |
| **主机峰值内存 (`VmHWM`, 整机进程树)** | `65.5 GiB` | **`55.1 GiB`** | **`125.2 GiB`** | `172.7 GiB` *(vs 335.3 GiB 原始)* |
| **S1 BFCL 工具调用精度（12 任务）** | `12/12 (100%)` | **`12/12 (100%)`** | **`12/12 (100%)`** | `11/12 (91.7%)` |
| **S1 12.7K–12.9K 冷启动 / 缓存增量客户端 TTFT** | `6,498.8 / 2,588.8 ms` | **`2,508.4 / 250.4 ms`** *(增量 **`10.34×`** vs off)* | **`5,262.9 / 568.8 ms`** *(**`9.25×`** vs 冷启动)* | `15,014.8 / 700.2 ms` *(21.44×)* |
| **S2 交互式 SWE-Agent（3 仓防篡改 `pytest`）** | `3/3 (100%)` | **`3/3 (100%)`** *(14/14 `msg_start`, `95.5–98.5%` 缓存)* | **`3/3 (100%)`** *(20/20 `msg_start`, `97.3–97.5%` 缓存)* | `3/3 (100%)` *(16/16 `msg_start`)* |
| **S3 多模态 Vision-Agent（8 项 PNG 测试）** | `8/8 (100%)` | **`8/8 (100%)`** *(T2 `261.7 ms`, 3 图 `550.2 ms`)* | **`8/8 (100%)`** *(T2 `892.3 ms`, 3 图 `1,290.7 ms`)* | `8/8 (100%)` *(T2 `891.2 ms`, 3 图 `1,756.5 ms`)* |
| **S4 真实 `Claude Code 2.1.197`（PNG + `pytest`）** | `34.81 s` *(PASS)* | **`11.11 s`** *(PASS, 7 轮, `9,664` 缓存, **`3.13×`**)* | **`30.82 s`** *(PASS, 7 轮, `8,384` 缓存)* | `70.89 s` *(PASS, 8 轮)* |
| **S4 真实 `Codex CLI 0.171.0`（PNG + `pytest`）** | `17.64 s` *(PASS)* | **`15.77 s`** *(PASS, `19,264` 缓存, reasoning ✓)* | **`38.85 s`** *(PASS, `24,448` 缓存, reasoning ✓)* | `58.98 s` *(PASS)* |
| **全部 4 套真实基准总墙钟耗时** | `241.13 s` | **`117.48 s` (`2.05×` 端到端)** | **`275.80 s`** | `409.91 s` |

- **最新 Profiling 主导 6 场景瓶颈转移与全链路投机 Verify CUDA Graph（`UnifiedVMMPool` + Layer-First Radix 零激活 PCIe + 3-Way `T<=4096` + L3 `_MM_HINT_NTA` + `ZipScale-FP8` `391.6T`，全部 **`0` 次 Graph 跳过**）**：
  - **`Qwen3.8-Flash-Next-FP8`**：128K 预填充 **`67.96 s → 14.70 s`（`4.62×`, `7,983 tok/s`, `act_pcie = 0.0 MiB`）**；12K Radix 增量 **`4,396 → 344 ms`（`12.78×`）**；512/2K 冷预填充 **`5.03×` / `3.00×`**；`B=1` `mtp_k1` 达 **`49.6 tok/s`**、54.5K `dflash2` 达 **`51.7 tok/s`**、`S2 B=4` 达 **`134.2 tok/s`**。
  - **`Qwen4-35B-A3B`**：128K 预填充 **`24.06 s → 9.97 s`（`2.41×`, `11,770 tok/s`, `act_pcie = 0.0 MiB`）**；2K 冷预填充 **`2.13×`**；`mtp_k1` `B=1` 达 **`109.9 tok/s`（`1.94×` vs off）**、`B=4` 聚合达 **`238.3 tok/s`**、54.5K 达 **`83.7 tok/s`**。
  - 详见 [性能与精度总表](docs/BENCHMARKS.md)、[投机解码指南](docs/SPECULATIVE_DECODING.md) 与 `results/` 可审计 JSON。

- **新增模型：`MiniMax-H3`（37.8B FL2VA 联合音视频 DiT，多精度 `ZipScale-FP16` / `ZipMP` / `ZipTC INT8·INT4` + `ZipPipe-SHM`，零修改 SGLang `site-packages`）**：内置 8 个自包含 SM89 扩散核（[`python/freetoken/kernel/csrc/ziph3/`](python/freetoken/kernel/csrc/ziph3/)）并通过 [`ziph3_mp_gemm.py`](python/freetoken/diffusion/minimax_h3/ziph3_mp_gemm.py) 直接接入 `ZipScale-FP16` 与四流水 `ZipMP` 多精度核，搭配 `sitecustomize.py` 运行时插件与单开关 CLI [`scripts/zipinfer_h3.py`](scripts/zipinfer_h3.py)（支持单卡与双卡 `ZipPipe-SHM` 历史破 60 秒档位：`--gpus 0,1 --mode fast` 对应双卡 `58.90 s / 23.95 dB`，`--mode rdt` 对应 `54.95 s / 23.17 dB`，50-NFE 对应 `150.76 s`）。以下为**单张 RTX 4090（`768p / 20-NFE`）**实测全谱（主指标为生成阶段耗时 `stages.perf_total_s`；单次冷启动进程墙钟 `proc_wall_s` 另含权重加载与在线打包/量化；所有加速档位均属近似有损计算 `mp4_bit_exact=false`）：
  - `--mode zipscale`（全 50 层 0-bit 尾数无损 `ZipScale-FP16` 330-TF + `V3+++`，20/20 零跳步）：生成 **`256.99 s`**（`1.44×` vs BF16，中位单步 `11.37 s`，峰值显存 `16.30 / 18.42 GiB`），**`Global/Mean PSNR = 25.09 / 25.34 dB`**（单卡最高画质！）、**`SSIM = 0.8231`**、`Audio MAD = 0.00311`。
  - `--mode zipmp`（全 50 层四流水 `ZipMP dualspw` `INT8 + 2×2:4 SpINT4 + 2% BF16` + `V3+++`，20/20 零跳步）：生成 **`251.56 s`**（`1.47×`，中位单步 `10.40 s`，权重压缩 `0.81×`，峰值显存最低 **`15.50 / 17.60 GiB`**），`PSNR = 21.76 / 22.64 dB`、**`SSIM = 0.8082`**、`Audio MAD = 0.00394`。
  - `--mode ultrafid`（`P6+++` INT8 20/20 零跳步）：生成 **`187.80 s`**（`1.97×`，Denoise `169.26 s`，`proc_wall_s = 743.02 s`，峰值显存 `17.52 / 19.98 GiB`），`PSNR = 23.34 / 23.72 dB`、`SSIM = 0.7832`、`Audio MAD = 0.00274`。
  - `--mode auto`（`P6+++` Goldilocks SCM-6，14/20 步）：生成 **`141.36 s`**（`2.62×`，Denoise `119.56 s`，`proc_wall_s = 756.27 s`，峰值显存 `19.04 / 21.29 GiB`），`PSNR = 23.01 / 23.08 dB`、`SSIM = 0.7348`、`Audio MAD = 0.00288`。
  - `--mode fast`（**`L0 ZipScale-FP16` 锚定** + `L1..49` P6+++ INT8 + Goldilocks SCM-8，12/20 步）：生成 **`134.81 s`**（`2.75×`，Denoise `116.30 s`，`proc_wall_s = 591.56 s`，峰值显存 `17.63 / 21.99 GiB`），**`PSNR = 23.93 / 24.06 dB`**（仅第 0 层切 `ZipScale-FP16` 即提升 `+5.88 dB`！）、**`SSIM = 0.7644`**、`Audio MAD = 0.00742`。
  - `--mode turbo`（`L0 ZipScale-FP16` + `L1..49` 双精度 INT4/INT8 + **单卡 `V5-Full` INT4 Attn** + SCM-8，12/20 步）：生成 **`120.32 s`**（**`3.08×`**，**去噪首次单卡破百秒至 `98.69 s`**，中位单步 **`5.71 s`**，`proc_wall_s = 748.84 s`，峰值显存 `17.78 / 21.66 GiB`），`PSNR = 21.22 / 21.35 dB`、`SSIM = 0.6709`。
  - 可审计单卡 JSON：[`zipscale`](results/zipinfer_h3_1gpu_768p_20nfe_zipscale.json)、[`zipmp`](results/zipinfer_h3_1gpu_768p_20nfe_zipmp.json)、[`ultrafid`](results/zipinfer_h3_1gpu_768p_20nfe_ultrafid.json)、[`auto`](results/zipinfer_h3_1gpu_768p_20nfe_auto.json)、[`fast`](results/zipinfer_h3_1gpu_768p_20nfe_fast.json)、[`turbo`](results/zipinfer_h3_1gpu_768p_20nfe_turbo.json)。

- **可选开发态免重启热更新（`ZIPINFER_DEV_HOTRELOAD=1`，默认关闭零开销）**：[`scripts/hot_reload_eval.py`](scripts/hot_reload_eval.py) + [`python/freetoken/dev_hotreload.py`](python/freetoken/dev_hotreload.py) + [`python/freetoken/weight_holder.py`](python/freetoken/weight_holder.py) 提供本地 `0600` Unix Socket 免重启算子/模块热更新闭环（`~1.0 s` 完成热重载、0 次权重重载、L0 寄存器溢出/越界门禁、失败自动原子回滚）。

- **对标上游 `FreeToken` / `vLLM v0.34.0` / `SGLang v0.5.23`（全精度 BF16）**：
  - `Qwen3.8-27B`（52 GiB 稠密）：Draft OFF 4K `B=1` TTFT **`1.35 s`**（比 FreeToken 快 `2.03×`、SGLang `2.67×`、vLLM `44.5×`），30L 常驻达 `1.38 tok/s`（`1.91×`）；开启 MTP 后 `B=1..8` 达 **`2.80–27.86 tok/s`**（FreeToken/SGLang 均不支持或报错），权重存储 0 比特无损，评估提示贪心 SHA-256 与 vLLM/SGLang 对齐（近无损 `ZipScale-FP16` 在平局边界仍可能产生贪心 token 差异）。
  - `Qwen4-35B-A3B`（106 GiB MoE）：vLLM/SGLang 均无法在 4090 运行完整 BF16；ZipInfer 64K TTFT 加速 **`3.57×`**（`11.78 s` vs `42.06 s`），4K `B=8` Offload 达 **`118.61 tok/s`**（`2.51×`）、Hybrid 达 **`310.24 tok/s`**，原生 **1M 上下文达 `54.51 tok/s`**（FreeToken OOM）。
  - `Qwen3.6-35B-A3B`（67 GiB MoE）：4K `B=8` 达 **`324.5 tok/s`**（SGLang `58.15`、vLLM `21.38`），16K `B=8` 达 **`382.5 tok/s`**，64K `B=8` 达 **`199.0 tok/s`**。
  - `Qwen3.8-Flash-Next`（335.3 GiB BF16 MoE）：单张 24 GiB 卡上**唯一可完整加载运行 4K–1M BF16 权重的引擎**（其余引擎全部 OOM/超时），Hybrid BF16 在 **1M 上下文达 `27.85 tok/s`**。
- **对标最新低精度仿真与 Green Context 方案**：
  - 精度上在 `WikiText-2` / `GPQA-Diamond` / `MMLU-Pro` / `GSM8K` 全部 4 个前沿模型上取得最低 248K 全词表 $D_{\text{KL}}$（比 `MSD-W8A16` 低 `1.25×–1.56×`、官方 `FP8` 低 `1.56×–5.53×`、官方 `NVFP4` 低 `8.45×–36.75×`，`Qwen4-35B` `GSM8K` CoT **`93.75%`** 高出官方 FP8 **`+6.25 pp`**）。
  - 在线 P+D 上比 `DuetServe` 避免 32-SM 悬崖（27B S5 P99 `89 vs 219 ms`；`Qwen4-35B` 中位 TPOT `66.9 vs 114.9 ms`），比 `Bullet` 快 `1.86×` TTFT，比 `Sarathi` 在 MoE 上快 **`6.1×–6.5×`** TTFT。

- **模拟低显存（12 / 16 / 24 GiB）与主机内存 `VmHWM` 遥测实测兼容**：
  - **64 GiB 内存以内稳定运行（`VmHWM` 峰值进程内存遥测，非 cgroup 硬限）**：52 GiB `Qwen3.8-27B` 峰值主机内存（`VmHWM`）从 FreeToken 的 `89.99 GiB` 降至 **`41.75 GiB`（节省 `-48.2 GiB`）**；67 GiB `Qwen3.6-35B` 降至 **`49.34 GiB`**（FreeToken 实测 `66.45 GiB`）；106 GiB `Qwen4-35B` 降至 **`57.88 GiB`**（Hybrid 40T 仅 `53.90 GiB`），三款 27B–106B 全精度 BF16 模型全部稳健落入 **64 GiB 内存**！
  - **模拟 12 / 16 GiB 显存上限（4090 上通过 `memory_ratio=0.425/0.567` 验证显存容量与防 OOM 能力；E1–E4 基线记录于 `63c015e`）**：FreeToken 在 `Qwen3.8-27B`（10/12 项 OOM）和 `Qwen4-35B`（12G/16G 启动即 `OOM_INIT`）大面积崩溃；ZipInfer **36/36 全部零 OOM 稳定运行**——在模拟 12 GiB 上限下，ZipInfer 在三款模型的 4K `B=1` 上全面超越 24 GiB FreeToken（`Qwen4-35B` 4K `B=4` 亦达 `35.90` vs `34.63 tok/s`，256K TTFT 加速 **`3.60×`**；`Qwen3.6-35B` 4K `B=4`/16K/64K 解码吞吐仍受限于显存专家槽位数；16 GiB 开启 MTP 的 27B 达 **`12.00 tok/s`**，24 GiB 达 **`15.31 tok/s`**）。`Qwen3.8-27B` E1 在 4K（原生可运行项）与原生贪心 SHA 一致（16K/32K 原生 OOM，ZipInfer 跨档位互一致），`Qwen4-35B` 与原生一致，`Qwen3.6-35B` 随档位存在微小数值漂移。
  - **335.3 GiB 零磁盘流式压缩**：`Qwen3.8-Flash-Next`（`335.3 GiB` 磁盘总检查点：`229.7 GiB` MoE 专家［`225.0 GiB` 路由专家 → `161.2 GiB` 内存 `OS-ZipFloat`］+ `95.4 GiB` Disk PLE + `10.2 GiB` 稠密/词表/视觉；E3 `load_s=295.62 s`）通过 `FREETOKEN_Q38_ZIP_BF16_CACHE_DIR=memory` 直接流式编码至 **`169.98 GiB` 主机内存 `VmHWM`（0 B 额外磁盘占用）** + 零缓冲 AVX2 40T 混合解码，单卡 24 GiB 下 4K–64K 达 **`25.48–37.12 tok/s`**（其余引擎全部 OOM/崩溃）。

- **历史多模态 VLM 全链路与内核验证记录（前期快照 `599d1ca`，原始 JSON 位于仓外；当前三大目标模型可审计 JSON 见上方 `results/`）**：
  - 支持原生 **OpenAI API**（`/v1/chat/completions`、`/v1/responses`、`/v1/models` 暴露 `input_modalities`）与 **Anthropic API**（`/v1/messages`），全链路（`AutoConfig`/`AutoTokenizer`/`AutoImageProcessor`）默认关闭 `FREETOKEN_TRUST_REMOTE_CODE=0`，一键接入 **Claude Code、Codex CLI、OpenCode、Cline/Roo Code、Cursor、Aider、OpenHands、LangChain**（详见 [`docs/AGENT_INTEGRATION.md`](docs/AGENT_INTEGRATION.md)）。
  - 4 款旗舰多模态大模型（`Qwen4-35B-A3B` 106G、`Qwen3.8-Flash-Next` 335.3G 零磁盘、`Qwen3.8-27B` 52G 稠密、`Qwen3.6-35B-A3B` 67G + 显式验证 `ZipMHAKVCache`）全部在单张 RTX 4090 上通过 **8 项加固在线 HTTP 实测**（断言 `"image"` 模态、PNG 红蓝方块视觉识别、OpenAI 工具调用+推理 SSE 流、多轮 Agent `hybrid_radix` 前缀缓存命中 **`97.2%–98.8%`**［2K 短提示下 MoE 固定专家扫描使 `prompt_ms` 变化为 `0.0%–0.4%`，稠密 27B 为 **`-8.0%`**］、Anthropic `/v1/messages` `thinking`+`tool_use`、4 路并发混合长度+图文精确答案、13K 多块长上下文精确检索 `CATALOG-7749-OMEGA`、OpenAI `/v1/responses` 原生协议，且 `hybrid_radix` 下 `Layer-First` 触发次数为 `0`）；JSON 可审计整机进程树总 RSS（`VmHWM`）：`Qwen3.8-27B` 仅 **`37.42 GiB`**（`44.56G`），`Qwen3.6-35B-A3B` **`50.22 GiB`**（`50.45G`），`Qwen4-35B-A3B` **`51.78 GiB`**（`51.83G`），`Qwen3.8-Flash-Next` 零磁盘流式 **`167.30 GiB`**（`172.55G`），三款 MoE 均全程保持 CUDA Graphs `[1, 2, 4]` 生效零失效。
  - 明确区分**引擎主链路已接入**与**可选/独立验证内核**（代码提交 `599d1ca`，详见 [`tests/test_zip_kernels_gpu.py`](tests/test_zip_kernels_gpu.py) 与 [`benchmarks/zipinfer/bench_ablation_zipl2_zipdet.py`](benchmarks/zipinfer/bench_ablation_zipl2_zipdet.py)）：
    - **主链路已接入**：`ZipDet`（`FREETOKEN_ZIPMP_MODE=zipdet`，同时接入 `zipmp_linear_from_zf` 与 `zipmp_apply_layer`，两入口亦支持近似 INT8/INT4 稠密 `exact` 路径［精确 cuBLAS 请用 `bf16`］并对未知模式直接抛 `ValueError`；含 bias `M=1..128` 0 比特差异，`M=4096` 中位实测 **`252.0–274.5 TFLOPS`**，对比 cuBLAS BF16 `146.5–148.6 TFLOPS` 与 `7–6,980` 比特差异；`Qwen4-35B-A3B --deterministic` 在 `T=0.0, top_k=1` 预热后达成 `3/3` `B=1` 自洽与 **`B=1 == B=4` 224/224 字符逐字一致**）、`ZipKV4` 饱和哨兵（`is_raw=2 / 0xFFFFFFFF` 绝不复用 slot 0）与 `ZipMHAKVCache` 多 microbatch 同步扩容、以及 `ByteWeave` `zf_codec`（`1.425×` 0 比特误差）。
    - **默认关闭的可选实验特性**：`ZipL2`（`--l2-persist`，4090 上配置 `24.75 MiB` 硬件 L2 前缀持久化窗口，覆盖 `1,500 MiB` FP32 GDN 状态池的 `1.65%` 前缀；20 轮交替 A/B 实测 `128 MiB` 污染后 `24.75 MiB` 前缀读取延迟降 **`-63.64%`**、`1,500 MiB` 全池扫描降 **`-1.37%`**，符合 Amdahl 定律故保持默认关闭）。
    - **已通过 GPU 验证的独立库模块**（未默认接入 HTTP 主循环）：`ZipGDN` 状态快照压缩（`1.420×` 0 比特误差）、`ZipFP8-Pair5`（高斯分布 `1.228×` 0 比特误差 + 高熵自动回退 `raw_fp8` 防膨胀）、`CertLOD-LMHead` 248K 词表剪枝（`B=1/4/8` 0 Top-1 误差 + 精确 tie-break + P0/P1 饱和自动回退 BF16）。

<p align="center">
  <img src="docs/figures/fig9_low_vram_and_ram_compat.png" width="98%" alt="ZipInfer 低显存（12/16/24 GiB）与受限内存实测兼容对比"/>
</p>

完整数据表格与图表见英文主页 [`README.md`](README.md)。

---

## 低显存与受限内存自动兼容（一键启动器）

使用 [`scripts/zipinfer_launch.py`](scripts/zipinfer_launch.py) 自动根据显存（12 / 16 / 24 GiB）、主机内存（32 / 64 / 128+ GiB）、目标上下文长度与并发度生成最优无损配置：

```bash
# 纯 CPU 预览 16 GiB 显存 + 64 GiB 内存运行 106 GiB Qwen4-35B-A3B (64K, B=4) 的自动规划方案：
python scripts/zipinfer_launch.py \
    --model "$MODEL_ROOT/Qwen4-35B-A3B" \
    --vram-gib 16 --host-ram-gib 64 --ctx 65536 --concurrency 4 --green-pd --dry-run

# 直接在本机一键启动：
python scripts/zipinfer_launch.py \
    --model "$MODEL_ROOT/Qwen3.8-27B" --ctx 32768 --concurrency 4
```

---

## 模型无损压缩转换脚本（`scripts/convert_to_zipfloat.py`）

ZipInfer 支持**直接加载标准 HuggingFace BF16 `.safetensors`**（无需预先量化）。同时提供独立的双后端（GPU / 纯 CPU 零 GPU）离线无损转换与 0 比特校验工具 [`scripts/convert_to_zipfloat.py`](scripts/convert_to_zipfloat.py)：

```bash
# 1. 离线预构建 MoE 2-Blob OS-ZipFloat 专家缓存（支持 GPU 或 --backend cpu，启动秒加载）
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen4-35B-A3B" \
    --mode moe --cache-dir ~/.cache/freetoken/zf_bf16_cache --verify

# 2. 稠密 BF16 模型无损压缩归档（~11.47 bits/param，体积缩减 ~28-30%，0 比特误差）
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen3.8-27B" \
    --output "$MODEL_ROOT/Qwen3.8-27B-OSZipFloat" \
    --mode dense --backend cpu --verify

# 3. 从 OS-ZipFloat 归档逐比特无损还原标准 HuggingFace BF16 .safetensors
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen3.8-27B-OSZipFloat" \
    --output "$MODEL_ROOT/Qwen3.8-27B-Restored" \
    --decompress --verify

# 4. 纯 CPU 单元测试（无需 GPU）
CUDA_VISIBLE_DEVICES="" python tests/test_convert_zipfloat_cpu.py
CUDA_VISIBLE_DEVICES="" python tests/test_zipinfer_profile_cpu.py
```

---

## 文档网站与完整文档体系

在线浏览完整可检索 GitHub Pages 文档网站：**[https://koi2000.github.io/ZipInfer/zh/](https://koi2000.github.io/ZipInfer/zh/)**（[English](https://koi2000.github.io/ZipInfer/)），或直接阅读 `docs/`：

- [`docs/quickstart.md`](docs/quickstart.md) &amp; [`docs/install.md`](docs/install.md) — 安装指南与零环境变量 `ZIPINFER_MODE=auto` 快速上手
- [`docs/hardware_compatibility.md`](docs/hardware_compatibility.md) — **低显存（12/16 GiB）、受限内存（32–64 GiB）、`UnifiedVMMPool` 与一键自动规划器**
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 9 大核心支柱系统架构与 CUDA/Python 源码全景索引
- [`docs/SPECULATIVE_DECODING.md`](docs/SPECULATIVE_DECODING.md) — **MTP 与 DFlash2 全链路 Verify CUDA Graph 指南**
- [`docs/AGENT_INTEGRATION.md`](docs/AGENT_INTEGRATION.md) — **多模态与主流 Agent 接入指南**（Claude Code / Codex CLI / OpenCode / Cline / Cursor / Aider / OpenHands）
- [`docs/DIFFUSION_H3.md`](docs/DIFFUSION_H3.md) — **`MiniMax-H3` 音视频扩散模型多精度加速指南**（`scripts/zipinfer_h3.py`）
- [`docs/PROFILING_AND_HOTRELOAD.md`](docs/PROFILING_AND_HOTRELOAD.md) — **6 场景瓶颈 Profiling 驱动与 `ZIPINFER_DEV_HOTRELOAD=1` 秒级免重启热更新**
- [`docs/MODEL_CONVERSION.md`](docs/MODEL_CONVERSION.md) — `OS-ZipFloat` 字节布局与 GPU/CPU 无损模型转换手册
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) &amp; [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — 完整性能对比、瓶颈转移证据、248K 精度与 E1–E4 报告
- [`docs/ENV_REFERENCE.md`](docs/ENV_REFERENCE.md) &amp; [`docs/cli.md`](docs/cli.md) — 统一 `ZIPINFER_MODE`、CLI 参数与 Python API 文档
- [`benchmarks/zipinfer/README.md`](benchmarks/zipinfer/README.md) — 全套参数化实验复现脚本
- [`CHANGELOG.md`](CHANGELOG.md) — 版本更新日志（`v0.1.0 → v0.2.2`）

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源。
