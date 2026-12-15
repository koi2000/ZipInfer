<div align="center">

# ZipInfer

**Squeezing Every Drop of a Single GPU for Lossless-Weight Frontier LLM Serving (27B–335 GiB, 4K–1M Context, Bit-Exact Weight & KV Storage)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)
[![GPU](https://img.shields.io/badge/Flagship-1x%20RTX%204090%20(24%20GiB)%20%7C%2012--16%20GiB%20Compat-orange.svg)](#hardware-compatibility--auto-planner)
[![Models](https://img.shields.io/badge/Frontier%20BF16%2FFP8-27B%20--%20336B%20%7C%20Up%20to%201M%20Ctx-purple.svg)](#performance--experimental-results)

**English** | [简体中文](README_ZH.md)

</div>

---

**ZipInfer** is a unified, **single-GPU lossless-weight LLM inference engine** built on [FreeToken](https://github.com/FlashML-org/FreeToken), engineered to squeeze maximum compute, memory capacity, PCIe throughput, and tail-latency isolation out of **one RTX 4090 (24 GiB)** — while adapting gracefully down to **lower-VRAM GPUs (12–16 GiB)** and **memory-constrained hosts (32–64 GiB RAM)** across **4K to 1M contexts** and **multi-user concurrency (`B = 1..8+`)**.

Unlike quantization-only stacks that compress weights via lossy 4-bit/8-bit approximations, **ZipInfer stores and transfers model weights & KV caches strictly bit-exact (0 bit mismatches)** via **`OS-ZipFloat`** and pairs that single compressed weight copy with verified near-lossless idle-silicon Tensor Core prefill (`ZipScale-FP16` / `ZipMP-4Pipe` / `ZipDet`, full accuracy & 248K-vocab $D_{\text{KL}}$ audited in [§5](#5-standard-dataset-accuracy--exact-248k-vocab-numerical-fidelity)).

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="96%" alt="ZipInfer Single-GPU Lossless Architecture"/>
</p>

## Why ZipInfer? (Unified Single-GPU `Zip*` Stack vs. FreeToken / vLLM / SGLang)

| Pillar | Core Mechanism in **ZipInfer** | Key Verified Gain on 1× RTX 4090 |
| :--- | :--- | :--- |
| **1. Lossless Weight Coding** | **`OS-ZipFloat`** (3-bit Top-7 LUT, `~11.47 bits/param`) + Link-Only **`ZipFP8`** + **Zero-Buffer AVX2 `vpshufb`** host MoE | **`-28%` to `-30%` VRAM/RAM/PCIe**, **0 bit mismatches**, **`4.19×` faster** than `DFloat11`, **`1.39×` faster** host AVX2 MoE than raw BF16 (`4.3×–5.5×` vs. ZSTD) |
| **2. Idle-Silicon TC Prefill** | **`ZipScale-FP16`** (`0 B` SMEM metadata exponent shift into full-rate `323.6 TFLOPS` `HMMA.F16.F16` + `0.96%` idle-FP32 drain = **`62.5×` leverage**) + **`ZipMP-4Pipe`** adaptive dual-regime | **`1.18×–2.07×` faster** than lossless 3-pass `MSD/EmuGEMM-I`, **`2.8×–7.3×` lower error** than lossy `MSD-W8A16`, **`0.0% NaN`** under **`150,000×` outliers**, up to **`219.5 TFLOPS`** E2E |
| **3. 4K → 1M Long Context** | Tiered lossless **`ZipKV`/`ZipIdx`** (`vram_zip` ↔ `host_zip`), TC-exact **`PageMax`** (`0` mismatches, `32–64 MiB` scratch), **Layer-First Transient Prefill**, & **`ZipAct`** | Serves **250 GiB BF16 & 129 GiB FP8 `Qwen3.8-Flash-Next`** and **106 GiB `Qwen4-35B-A3B`** up to **1M context** on 1× 24 GiB GPU where `FreeToken`/`vLLM`/`SGLang` OOM |
| **4. Low-VRAM & Low-RAM Compat** | Closed-form **`SolvePlanner`**, zero-peak **Streaming Compressed Residency**, **Disk PLE**, zero-disk `CACHE_DIR=memory` stream, & **`zipinfer_launch.py`** | Keeps **27B (`41.8 GiB` `VmHWM`, `-48 GiB`), 35B (`49.3 GiB`), & 106B (`57.9 GiB`)** `< 64 GiB` RAM, and **`335.3 GiB` Flash-Next (`229.7G` MoE experts + `95.4G` Disk PLE + `10.2G` dense/embed/vision) in `170.0 GiB` (`0 B` disk)**; under simulated `12 GiB` VRAM caps on 4090, beats `24 GiB` `FreeToken` on 4K `B=1` across all 3 models with **0 OOM** |
| **5. Elastic Single-GPU P/D** | SM-rebalanced CUDA Green Contexts (`80:48` / `64:64`, resolving the **`-42%` to `-46%` 32-SM ALU cliff**), zero-rebuild 3-stream **`1.41 μs` handoff (`2,436×` vs. `cuGreenCtxCreate`)**, & **`GreenPDMoeStager`** | **0% solo regression**, **`100% TPOT <= 30 ms` SLO** on dense 27B bursty P+D, **`10.3×–19.1×` lower P99 TPOT** & **`2.1×–3.0×` higher multi-user decode** on offloaded MoEs; beats `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, & `Sarathi` |
| **6. Eager Offloaded Speculation** | Concurrency-gated **MTP** (dense-swap & MoE) and block-diffusion **DFlash2** (verified lossless weight storage; 4K exact parity) | Up to **`27.86 tok/s`** (`B=8`) on 52 GiB `Qwen3.8-27B`, **`49.46 tok/s`** (`B=2`) on 106 GiB `Qwen4-35B`, **`57.13 tok/s`** at **1M context** on `Qwen3.8-FP8` |
| **7. Production Multimodal & Agent Stack** | Native **OpenAI** (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) + **Anthropic** (`/v1/messages`) + host-streamed ViT + **`hybrid_radix`** prefix cache + **`ZipDet`** (engine-wired) + opt-in **`ZipL2`** & standalone verified **`ZipGDN`/`CertLOD`/`ZipFP8-Pair5`** | **8/8 (100%) hardened live HTTP pass** across all 4 flagship VLMs (**27B–336B**), **`97.2%–98.8%` Radix cached-token hits**, out-of-the-box **Claude Code / Codex CLI / OpenCode / Cline / Aider** |

---

## Performance & Experimental Results

All results below are measured on **1× NVIDIA RTX 4090 (24 GiB GDDR6X, SM89, 128 SMs, 450 W TDP)** over PCIe 4.0 x16 (CUDA 13.2) strictly on **frontier 27B–336B models**.

### 1. End-to-End Frontier BF16 Serving vs. Upstream `FreeToken`, `vLLM v0.34.0`, & `SGLang v0.5.23`

Matched-protocol evaluation (distinct non-repeating prompts, prefix caching OFF, greedy `T=0`). Cell format: **`TTFT (s) / Aggregate Decode (tok/s)`**.

<p align="center">
  <img src="docs/figures/fig5_sota_concurrency.png" width="98%" alt="Concurrency Scaling vs FreeToken, vLLM, and SGLang"/>
</p>

#### (a) `Qwen3.8-27B` (52 GiB BF16 Dense) — Exact Greedy SHA-256 Parity (`52d8b3fbf6f1871d`) vs. `vLLM` & `SGLang`

| Engine | Draft | 4K `B=1` | 4K `B=2` | 4K `B=4` | 4K `B=8` | 16K `B=1` | 32K `B=1` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vLLM v0.34.0` (UVA 38G) | OFF | 60.02 / 0.44 | 121.96 / 1.02 | — *(timeout)* | — | — | — |
| `SGLang v0.5.23` (Offload 38G) | OFF | 3.60 / 0.59 | 6.11 / 1.18 | 11.96 / 2.37 | 24.02 / 4.74 | 12.22 / 0.60 | 25.01 / 0.59 |
| Upstream `FreeToken` (Swap44) | OFF | 2.74 / 0.71 | 5.44 / 0.81 | 10.89 / 2.90 | OOM | 11.17 / 0.73 | OOM |
| **`ZipInfer` (24L Res, Ours)** | OFF | **1.35 / 1.17** | **2.63 / 2.30** | **5.29 / 4.58** | **10.61 / 9.18** | **5.51 / 1.17** | **11.75 / 1.17** |
| Upstream `FreeToken` / `SGLang` | MTP | Unsup. / Init Err | Unsup. / Init Err | Unsup. / Init Err | Unsup. / Init Err | Unsup. / Init Err | Unsup. / Init Err |
| `vLLM v0.34.0` (UVA 38G) | MTP | 60.09 / 1.41 | 124.18 / 2.31 | — *(timeout)* | — | — | — |
| **`ZipInfer` (22L Res, Ours)** | **MTP** | **1.40 / 2.80** | **2.73 / 6.88** | **5.42 / 14.89** | **10.88 / 27.86** | **5.81 / 4.06** | **11.87 / 3.03** |

> At 30L Streaming Compressed Residency (4K `B=1`, Draft OFF), `ZipInfer` reaches **1.31 s TTFT / 1.38 tok/s** (`1.91×` faster decode than upstream Swap44).

#### (b) `Qwen4-35B-A3B` (106 GiB BF16 MoE, 40L 256E) — 100% Bit-Exact Parity Across 4K–64K

| Engine (0T Offload Protocol) | Draft | 4K `B=1` | 4K `B=2` | 4K `B=4` | 4K `B=8` | 16K `B=4` | 32K `B=1` | 64K `B=1` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vLLM v0.34.0` / `SGLang v0.5.23` | OFF/MTP | *Loader Err / SM89 SMEM Limit (131 KiB > 101 KiB) / Paged-Expert Spec Unsup.* | | | | | | |
| Raw `FreeToken` (BF16 + Disk PLE) | OFF | 3.60 / 18.17 | 5.25 / 33.84 | 10.52 / 46.43 | 21.02 / 47.30 | 42.07 / 42.93 | 21.05 / 18.44 | 42.06 / 17.50 |
| **`ZipInfer` (Ours)** | OFF | **2.05** / 19.63 | **3.96** / 37.81 | **7.91 / 71.03** | **15.82 / 118.61** | **16.10 / 68.60** | **6.89** / 19.43 | **11.78** / 19.76 |
| Raw `FreeToken` (BF16 + Disk PLE) | MTP | 3.05 / 21.74 | 5.29 / 27.66 | 10.57 / 19.44 | 21.15 / 28.51 | 42.19 / 18.82 | 21.04 / 31.15 | 42.09 / 20.46 |
| **`ZipInfer` (Ours)** | **MTP** | 3.21 / **36.06** | 3.98 / **49.46** | 8.01 / 59.24 | 15.92 / 34.86 | 31.63 / 59.27 | 15.83 / **43.15** | 31.59 / **33.07** |

#### (c) `Qwen3.8-Flash-Next` (336 GiB BF16 MoE, 48L 512E) — Only Engine Serving 336 GiB BF16 on 1× 24 GiB GPU

| Engine | Draft | 4K `B=1` | 4K `B=2` | 4K `B=4` | 4K `B=8` | 16K `B=4` | 32K `B=1` | 64K `B=1` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream `FreeToken` / `vLLM` / `SGLang` / Raw `FreeToken` | OFF/DF | *VRAM OOM (`22.7 GiB` or `10.94 > 9.69 GiB`) / Init Timeout `>500s` / OS `SIGKILL -9`* | | | | | | |
| **`ZipInfer` (Ours)** | OFF | 8.11 / 10.42 | **13.95** / 10.37 | **27.95 / 12.32** | **56.36 / 9.60** | **42.38** / 8.57 | **17.05** / 8.95 | **29.53** / 9.11 |
| **`ZipInfer` (Ours)** | **DFlash2** | **8.01 / 10.83** | 14.13 / **12.97** | — *(draft idx)* | — *(ws OOM)* | 122.74 / **14.54** | 55.92 / **10.41** | 111.84 / **10.34** |

---

### 2. Single-GPU 4K → 1M Context Scaling & High-Concurrency Batching (1× RTX 4090)

Combining `OS-ZipFloat`, `ZipKV`/`ZipIdx`, TC-exact `PageMax`, Layer-First Transient Prefill, `ZipAct`, Zero-Buffer AVX2 Hybrid CPU MoE, and live `SolvePlanner` scales single-GPU serving cleanly to **1,048,576 tokens** and **`B=8` concurrent streams**:

#### (a) `Qwen3.8-Flash-Next` (250 GiB BF16 & 129 GiB FP8, 48L 512E) — 4K to 1M Context

| Context | `FreeToken` FP8 Hyb (TTFT / tok/s) | **`ZipInfer` FP8 Hyb** (TTFT / tok/s) | **`ZipInfer` FP8 + DFlash2** (tok/s) | `FreeToken` BF16 Hyb | **`ZipInfer` 250G BF16 Hyb** (TTFT / tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4.7 s / 36.21 | **4.92 s / 41.19** | **41.02** *(4.7 s)* | 24.15 tok/s | **8.2 s / 30.91** |
| **16K** | 18.6 s / 36.33 | **7.30 s / 41.46** | **36.58** *(7.9 s)* | 24.52 tok/s | **11.3 s / 32.10** |
| **64K** | 74.4 s / 35.71 | **16.21 s / 39.55** | **64.12** *(16.4 s)* | 23.33 tok/s | **30.8 s / 29.23** |
| **128K** | 149.0 s / 34.77 | **28.22 s / 38.48** | **31.03** *(27.9 s)* | OOM | **57.7 s / 28.54** |
| **256K** | 297.9 s / 34.29 | **53.37 s / 35.95** | **56.05** *(59.7 s)* | OOM | **114.4 s / 27.86** |
| **512K** | OOM | **107.83 s / 35.86** | **58.06** *(202.0 s)* | OOM | **238.9 s / 25.49** |
| **1M** | OOM | **223.39 s / 35.66** | **57.13** *(217.4 s)* | OOM | **514.1 s / 27.85** |

#### (b) `Qwen4-35B-A3B` (106 GiB BF16 & 57 GiB FP8, Native 1M) & `Qwen3.6-35B-A3B` (67 GiB BF16) Batching

| Model & Engine (1× RTX 4090) | 4K `B=1` | 4K `B=4` | 4K `B=8` | 64K `B=1` | 64K `B=8` | 1M `B=1` (Prefill / Dec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.6-35B` BF16 — `vLLM` (UVA 55G) | 12.81 tok/s | — | 21.38 tok/s | 12.60 tok/s | OOM | OOM |
| `Qwen3.6-35B` BF16 — `SGLang` (paged 48/L) | 32.49 tok/s | 72.41 tok/s | 58.15 tok/s | 22.48 tok/s | OOM | OOM |
| **`Qwen3.6-35B` BF16 — `ZipInfer` (0T / 40T Hyb)** | **53.5 / 71.1** | **130.7 / 167.7** | **150.3 / 324.5** | **48.0 / 57.0** | **197.5 / 199.0** | — *(16K B=8: **382.5 tok/s**)* |
| `Qwen4-35B` BF16 (106G) — Raw `FreeToken` (40T) | 55.48 tok/s | 139.92 tok/s | 223.67 tok/s | 51.73 tok/s | Timeout | OOM |
| **`Qwen4-35B` BF16 (106G) — `ZipInfer` (40T)** | **71.27 tok/s** | **186.51 tok/s** | **310.24 tok/s** | **66.08 tok/s** | **199.40 tok/s** | **4,944 tok/s / 54.51 tok/s** |
| **`Qwen4-35B` FP8 (57G) — `ZipInfer` (40T)** | **76.94 tok/s** | **223.32 tok/s** | **360.79 tok/s** | **74.16 tok/s** | **230.32 tok/s** | **8,022 tok/s / 61.45 tok/s** |
| **`Qwen4-35B` FP8 + `MTP k=3` — `ZipInfer`** | **114.30 tok/s** | — | — | **100.82 tok/s** | — | **79.04 tok/s** (`vLLM` OOM) |

---

### 3. Lossless Codec & Idle-Silicon Tensor Core Microbenchmarks (vs. `DFloat11`, `ZipServ`, `MSD`, `EmuGEMM-I`)

<p align="center">
  <img src="docs/figures/fig2_idle_silicon_and_zipscale.png" width="98%" alt="Idle-Silicon Law, Matrix H2H, and 150000x Outlier Stress"/>
</p>

#### (a) Lossless GPU & Host AVX2 Weight Codec Microbenchmarks (`0` Bit Mismatches)

| Benchmark | Raw BF16 | `DFloat11` | `ZipServ` (TBE) | Host `LZ4` / `ZSTD-3` | **`OS-ZipFloat` (`ZipInfer`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPU LM Head (`248320×2560`, `M=1` / `M=16`) | 1327.8 / 1382.2 µs | 3986.4 / 4102.6 µs | 1079.9 / 2892.8 µs | — | **950.9 / 1051.4 µs (`1.421×`)** |
| GPU Qwen3.6 MoE `gate_up` (`32×`, `M=1` / Ratio) | 143.0 µs / `1.000×` | 348.8 µs / `1.448×` | 115.0 µs / **`0.863×` (bloat)** | — | **101.8 µs / `1.435×`** |
| Host 40T DRAM-Cold MoE (64 experts, 400 MiB > L3) | 162.85 µs (`1.00×`) | — | — | 149.14 / 498.35 µs | **117.12 µs (`1.39×`, `1.399×` ratio)** |

#### (b) Real Frontier-Weight Tensor-Core Prefill H2H (`M=4096`, `200×` Outliers)

| Frontier Weight (`N × K`) | `Comp-BF16` (`DF11`/`ZipServ`) | `MSD-W8A16` (lossy W8) | `MSD-3Slice / EmuGEMM-I` | **`ZipMP-4Pipe` (Ours)** | **`ZipScale-FP16` (Ours)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** L0 `down` (`5120×17408`) | 155.5 T (`0`) | 210.8 T (`0.01133`) | 151.5 T (`0.00389`) | 171.8 T (`0.01286`) | **178.5 T (`0.00404`, `52.4%` exact)** |
| **Qwen3.8-27B** L0 `gate` (`17408×5120`) | 151.5 T (`0`) | 181.2 T (`0.00970`) | 128.7 T (`0.00292`) | **219.5 T** (`0.01095`) | **189.0 T (`0.00330`, `64.0%` exact)** |
| **Qwen3.8-27B** L0 `qkv` (`10240×5120`) | 151.6 T (`0`) | 177.6 T (`0.00972`) | 126.9 T (`0.00292`) | **217.3 T** (`0.01101`) | **190.2 T (`0.00330`, `64.0%` exact)** |
| **Qwen4-35B** L0 `qkv` (`8192×2048`) | 162.4 T (`0`) | 131.8 T (`0.01995`) | 91.5 T (`0.00150`) | **212.6 T** (`0.02264`) | **189.2 T (`0.00273`, `73.7%` exact)** |
| **Qwen3.8-Flash** L0 `qkv` (`10240×2560`) | 153.1 T (`0`) | 145.3 T (`0.01468`) | 101.5 T (`0.00142`) | **218.7 T** (`0.01663`) | **189.5 T (`0.00273`, `73.7%` exact)** |
| **`150,000×` Outlier Stress** (`peak=333,824`) | `Naive FP16`: **100% NaN** | `rel_L2=0.01095` (`17.2%`) | `rel_L2=0.00059` | `rel_L2=0.01245` (`15.2%`) | **`0% NaN`, `rel_L2=0.00155` (`85.8%`)** |

---

### 4. Single-GPU Elastic Green Context P/D vs. `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, & `Sarathi`

Zero-rebuild 3-stream `cudaEvent` handoff runs in **`1.41 μs`** vs. **`3.439 ms`** for `cuGreenCtxCreate` rebuild (**`2,436×` faster**), eliminating both static solo penalties and PyTorch allocator `cudaErrorContextIsDestroyed` faults.

<p align="center">
  <img src="docs/figures/fig3_green_pd_paradox.png" width="98%" alt="32-SM ALU Cliff and Qwen3.8-27B Bursty P+D Pareto"/>
</p>
<p align="center">
  <img src="docs/figures/fig8_elastic_green_vs_nogreen.png" width="98%" alt="ElasticZipPD vs Latest 2025-2026 Systems"/>
</p>

| Model & Workload | `Seq` (No Green) | `Sarathi` (`c=512`) | `semi-PD` (96:32) | `Nexus` (64:64) | `Bullet` (BF16) | `DuetServe` (96:32) | **`ZipInfer` (`ZipScale` / `ZipMP`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** S1 Solo 4K TTFT (ms) | 324.1 | 334.9 | 409.6 | 573.9 (`-1.77×`) | 344.6 | 331.3 | **316.0** *(Adaptive #1)* / 318.6 |
| **Qwen3.8-27B** S2 Solo Decode TPOT (ms) | 10.0 | 10.0 | 23.3 (`-2.33×`) | 12.4 | 10.0 | 10.0 | **10.0** *(0% loss)* |
| **Qwen3.8-27B** S4 Bursty TTFT / P99 / SLO30 | 330 / 341.6 / 93% | 555 / 70.8 / 54% | 445 / 29.2 / 100% | 681 / 15.8 / 100% | 980 / 24.3 / 100% | 492 / 31.2 / **44%** | **527 / 28.6 / 100%** *(80:48)* |
| **Qwen3.8-27B** S5 Multi `B=4` P99 (ms) / SLO100 | 374.9 / 93% | 100.5 / 44% | 111.2 / 70% | 64.5 / 100% | 82.3 / 100% | **219.0** / 68% | **89.0 / 100%** *(64:64)* |
| **Qwen3.6-35B** S5 `B=4` TTFT / P99 / Dec | 1936 / 1972 / 24.4 | 15,621 *(S4)* | 2700 / 114 / 65.5 | 2673 / 113 / 66.1 | 2668 / 107 / 66.9 | 2668 / 107 / 66.8 | **2410 / 103 / 73.0 (`2.99×`)** |
| **Qwen4-35B** S5 `B=4` TPOT50 / P99 / Dec | 46.7 / 2006 / 22.5 | 15,715 *(S4)* | **118.2** / 170 / 39.2 | 73.9 / 172 / 45.8 | 70.9 / 198 / 45.6 | **114.9** / 196 / 40.2 | **66.9 / 194 / 47.7 (`2.12×`)** |

---

### 5. Standard Dataset Accuracy & Exact 248K-Vocab Numerical Fidelity

<p align="center">
  <img src="docs/figures/fig7_dataset_accuracy_fidelity.png" width="98%" alt="Standard Dataset Accuracy and Exact Full-Vocab KL Divergence"/>
</p>

| Frontier Model | Precision Regime | WT2 PPL ↓ | Full 248K $D_{\text{KL}}$ ↓ | Top-1 Agree ↑ | GPQA (198) | MMLU-Pro (280) | GSM8K CoT (64) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Qwen3.8-27B** (52 GiB) | BF16 Ref | 6.8099 | 0 | 100.00% | 45.45 (100.0) | 58.57 (100.0) | — |
| | **`ZipInfer` (`ZipScale-FP16`)** | **6.8092** | **0.00087** | **98.81%** | 44.44 (**97.0**) | 59.29 (**97.9**) | — |
| | `MSD-W8A16` / `ZipMP-4Pipe` | 6.8305 / 6.8029 | 0.00135 / 0.00235 | 98.17% / 97.67% | 44.44 / **46.47** | **60.71** / 60.36 | — |
| | Official `FP8` / `NVFP4` | 6.8277 / 7.0394 | 0.00480 / 0.03188 | 96.70% / 91.03% | 44.44 (91.4/77.8) | 59.29 / 58.93 | — |
| **Qwen3.6-35B-A3B** (67 GiB) | BF16 Ref | 6.7150 | 0 | 100.00% | 42.42 (100.0) | 65.00 (100.0) | — |
| | **`ZipInfer` (Lossless MoE)** | **6.7160** | **0.00569** | **97.03%** | 42.93 (94.9) | 64.64 (**96.8**) | — |
| | `MSD-W8A16` / `NVFP4` | 6.7028 / 6.8601 | 0.00713 / 0.04808 | 96.49% / 90.04% | 42.93 / **43.94** | **65.36** / 64.29 | — |
| **Qwen4-35B-A3B** (106 GiB) | BF16 Ref | 7.5852 | 0 | 100.00% | 43.43 (100.0) | 59.29 (100.0) | 90.62 (100.0) |
| | **`ZipInfer` (Lossless MoE)** | 7.5948 | **0.02122** | **94.04%** | 41.41 (**84.8**) | 59.64 (**83.9**) | **93.75** *(2.46× faster)* |
| | `MSD-W8A16` / Official `FP8` | 7.5941 / 7.5907 | 0.02698 / 0.03317 | 93.30% / 92.72% | 41.41 / **43.94** | **60.36** / 58.93 | 93.75 / **87.50 (-6.25pp)** |
| **Qwen3.8-Flash** (336 GiB) | **`ZipInfer` BF16** vs. Official `FP8` | **3.4609** vs. 3.4724 | **0** vs. 0.04114 | **100%** vs. 93.83% | 44.44 vs. 44.44 | 63.57 vs. 64.64 | — |

---

### 6. Verified Simulated Low-VRAM (`12 / 16 / 24 GiB`), Host-RAM `VmHWM` Telemetry, & Full-Stack Synergy

Measured on commit `63c015e` via [`benchmarks/zipinfer/bench_low_vram_and_ram_compat.py`](benchmarks/zipinfer/bench_low_vram_and_ram_compat.py) and [`benchmarks/zipinfer/bench_unified_synergy.py`](benchmarks/zipinfer/bench_unified_synergy.py) with exact process peak Host RAM (`VmHWM`, telemetry-only, not cgroup-enforced) and simulated VRAM-budget tiers (`memory_ratio = 0.425 / 0.567 / 0.850` on RTX 4090 — validating VRAM capacity/OOM survival while retaining 4090 SM/HBM silicon). `B=4` TTFT reflects sequential cumulative prefill across 4 requests for both baseline and ZipInfer. See [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) for exact planner env provenance.

<p align="center">
  <img src="docs/figures/fig9_low_vram_and_ram_compat.png" width="98%" alt="Low-VRAM (12/16/24 GiB) and Constrained Host-RAM (64/192 GiB) Compatibility"/>
</p>

#### (a) Simulated Low-VRAM & Host-RAM `VmHWM` Matrix (vs. Unmodified BF16 `FreeToken`)

| Model | Sim VRAM Cap | Engine | Peak Alloc / Host `VmHWM` | KV Cap / MoE Slots | 4K `B=1` (TTFT / Dec) | 4K `B=4` (Cum. TTFT / Dec) | Long-Ctx TTFT / Dec | Greedy SHA-256 Parity |
| :--- | :---: | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`Qwen3.8-27B`** *(52 GiB Dense)* | 12 GiB | `FreeToken` *(fixed 6L)* | `10.52G / 89.99G` | `14,025` / — | 3.12 s / 0.56 | `OOM_BUDGET` | 16K/32K `OOM` | 4K: `7c2ed885` |
| | 12 GiB | **`ZipInfer` (4L)** | **`10.59G / 42.06G`** (`-47.9G`) | **`46,505` (`3.32×`)** | **1.37 s / 0.79** | **5.39 s / 3.14** | 32K: **11.83 s / 0.79** | 4K matches raw (`7c2ed885`); 16K/32K cross-tier identical (raw OOM) |
| | 16 GiB | `FreeToken` *(fixed 12L)* | `OOM_INIT` (`81.51G` RSS) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| | 16 GiB | **`ZipInfer` (11L / E3 +MTP)** | **`13.86G / 43.13G`** (`42.0G` E3) | **`42,802` / `49,393`** | **1.36 s / 0.89** (`3.34` MTP) | **5.35 s / 3.55** (**`12.00`** MTP) | 32K: **11.79 s / 0.89** (`2.71` MTP) | E1 4K=raw; E3 MTP 4K exact, 16/32K differs from non-MTP |
| | 24 GiB | `FreeToken` *(fixed 20L)* | `20.08G / 70.17G` | `8,232` / — | 2.73 s / 0.73 | `OOM_BUDGET` | 16K/32K `OOM` | 4K: `7c2ed885` |
| | 24 GiB | **`ZipInfer` (24L / E3 +MTP)** | **`20.43G / 41.75G`** (`-28.4G`) | **`44,264` (`5.38×`)** | **1.33 s / 1.18** (**`4.26`** MTP) | **5.27 s / 4.60** (**`15.31`** MTP) | 32K: **11.70 s / 1.18** (**`3.45`** MTP) | E1 4K=raw; E3 MTP 4K exact, 16/32K differs from non-MTP |
| **`Qwen3.6-35B`** *(67 GiB MoE)* | 12 GiB | `FreeToken` / **`ZipInfer`** | `66.45G` / **`50.30G`** `VmHWM` | `717` → **`1,406` (`1.96×`)** | 17.93 → **`26.92`** | 14.42 → **`26.58`** (`1.84×`) | 64K: 41.20 → **`10.82 s`** (`3.81×`, dec 13.96) | Tier-dependent SHA *(not bit-exact vs raw)* |
| | 16 GiB | `FreeToken` / **`ZipInfer`** | `66.42G` / **`49.34G`** `VmHWM` | `1,277` → **`1,952` (`1.53×`)** | 22.18 → **`27.97`** | 26.73 → **`42.08`** (`1.57×`) | 64K: 41.13 → **`10.81 s`** (`3.80×`, dec 26.17) | Tier-dependent SHA *(not bit-exact vs raw)* |
| | 24 GiB | `FreeToken` / **`ZipInfer`** | `66.44G` / **`49.34G`** `VmHWM` | `2,393` → **`3,456` (`1.44×`)** | 24.67 → **`29.10`** | 36.05 → **`65.15`** (`1.81×`) | 64K: 41.10 → **`10.81 s`** (`3.80×`, dec 27.03) | Tier-dependent SHA *(not bit-exact vs raw)* |
| **`Qwen4-35B`** *(106 GiB total)* | 12 GiB | `FreeToken` | `OOM_INIT` (`64.46G` `VmHWM`) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| | 12 GiB | **`ZipInfer` (E1 0T)** | **`11.14G / 57.89G`** | `264K` / **`1,245`** | **2.05 s / 15.17** | **7.85 s / 35.90** | 256K: **46.69 s / 12.28** | **Matches raw** (`b8cdf831`) |
| | 16 GiB | `FreeToken` | `OOM_INIT` (`64.50G` `VmHWM`) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| | 16 GiB | **`ZipInfer` (E1 0T)** | **`14.42G / 57.94G`** | `266K` / **`1,999`** | **2.02 s / 23.28** | **7.86 s / 57.34** | 256K: **43.45 s / 22.11** | **Matches raw** (`b8cdf831`) |
| | 24 GiB | `FreeToken` (E1 0T) | `20.12G / 64.50G` | `262K` / `1,569` | 2.65 s / 13.34 | 10.51 s / 34.63 | 256K: 168.16 s / 12.56 | `b8cdf831` |
| | 24 GiB | **`ZipInfer` (E1 0T)** | **`20.92G / 57.88G`** | `266K` / **`3,503` (`2.23×`)** | **2.02 s / 23.54** | **7.86 s / 75.05** | 256K: **43.86 s (`3.83×`) / 16.94** | **Matches raw** (`b8cdf831`) |
| | 24 GiB | **`ZipInfer` (E3 40T Hyb, 256G host)** | **`21.35G / 53.90G`** | `263K` / `2,669` | **2.03 s / 15.19** | **7.84 s / 66.42** (`B=8`: **`107.6`**) | 256K: **41.95 s (`4.01×` vs E1 0T raw) / 18.85** | **Matches raw** (`b8cdf831`) |
| **`Qwen3.8-Flash`** *(335.3G total: 229.7G MoE + 95.4G PLE + 10.2G dense/embed/vis)* | 24 GiB | **`ZipInfer` (E3 Zero-Disk 40T Hyb)** | **`21.31G / 169.98G` (`0 B` disk)** | `66.3K` / **`1,714`** | **7.07 s / 26.41** | **27.88 s / 37.12** | 64K: **24.20 s / 25.48** | Lossless weight codec *(raw OOMs)* |

> **Key Takeaways**: (1) Measured `VmHWM` for all three **27B / 35B / 106B BF16** models stays below **64 GiB** (`41.8 / 49.3 / 57.9 GiB`), whereas unmodified `FreeToken` measures `64.5–90.0 GiB` `VmHWM`. (2) Under simulated **12 GiB** VRAM caps on 4090, `ZipInfer` passes **36/36** of its cells with 0 OOM and beats `24 GiB` `FreeToken` on 4K `B=1` across all 3 models (`0.79` vs `0.73`, `26.92` vs `24.67`, `15.17` vs `13.34 tok/s`) and on `Qwen4-35B` 4K `B=4` (`35.90` vs `34.63`) & 256K TTFT (`3.60×`), while `24 GiB` `FreeToken` keeps higher decode on `Qwen3.6-35B` 4K `B=4` / 16K / 64K where extra VRAM holds more raw experts. (3) **`Qwen3.8-Flash-Next`** (`335.3 GiB` total checkpoint on disk: `229.7 GiB` MoE experts [`225.0 GiB` routed → `161.2 GiB` in-memory `OS-ZipFloat`] + `95.4 GiB` Disk PLE + `10.2 GiB` dense/embed/vision; §2's earlier 1M table evaluated the `250 GiB` non-PLE BF16 variant) streams directly into **`169.98 GiB`** `VmHWM` (`0 B` extra disk via `FREETOKEN_Q38_ZIP_BF16_CACHE_DIR=memory`, E3 `load_s=295.62 s`). (4) **Offline GPU converter parity (Phase E4, commit `63c015e`)** verified **0 bit mismatches** across 439 real `Qwen3.8-27B` dense tensors (`6.53 → 4.83 GiB`, `1.353×`) and matching 64-bit SHA-256 prefixes (`sha16`: `7686a8b72e2141f7`, `985b8d77f669092a`) with runtime MoE caches.

---

### 7. Hardened Live Production Multimodal, Agent Ecosystem, & Unified `ByteWeave → Zip*` Verification

Every flagship VLM (`27B–335.3 GiB` BF16) was verified end-to-end on clean code commit **`599d1ca` (`git_dirty=False`)** via the hardened [`tests/test_live_server_multimodal_agent.py`](tests/test_live_server_multimodal_agent.py) against live HTTP servers launched via [`scripts/zipinfer_launch.py`](scripts/zipinfer_launch.py) on **1× RTX 4090 (24 GiB)** (`FREETOKEN_TRUST_REMOTE_CODE=0` across config/tokenizer/image-processor, `Layer-First` guard active under `hybrid_radix` = `0` hits), recording process-tree RSS / `VmHWM` / GPU VRAM / auto-measured `startup_s` / TTFT telemetry directly inside each JSON artifact across 8 strict checks (`T1` `/v1/models` asserts `"image"`, `T2` Vision asserts red+blue+square, `T3` OpenAI SSE asserts `get_weather` + Tokyo + `has_reasoning_stream`, `T4` Multi-Turn `hybrid_radix` asserts `cached_tokens >= 1024` + accurate Rule 42 reply + `prompt_ms` non-regression, `T5` Anthropic `/v1/messages` asserts `stop_reason=="tool_use"` + `thinking`/`text` block + `README.md`, `T6` 4× Concurrent Mixed-Length + MM asserts exact `\b391\b`/`\b314\b`/`red`/log summary, `T7` ~13K Needle asserts exact `CATALOG-7749-OMEGA`, `T8` OpenAI `/v1/responses` asserts `list_dir` + `/workspace`):

| Flagship Frontier VLM (1× RTX 4090) | Auto Startup / CUDA Graphs | Auditable Total RSS (`VmHWM`) / VRAM | Vision `T2` | Multi-Turn Radix Hit `T4` *(TTFT `prompt_ms`)* | OpenAI + Anthropic + Responses (`T3`/`T5`/`T8`) | 4× Mixed+MM `T6` & 13K Needle `T7` | Suite Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** *(106 GiB total, `ZipQSAKVCache`)* | `37.2 s` / `[1, 2, 4]` ON | **`51.78 GiB`** (`51.83G`) / `22.20 GiB` | **PASS** (`3.12 s`) | **`1984 / 2041` (`97.21%`)** *(1952.3→1943.8 ms)* | **3/3 PASS** (`tool_calls`, `tool_use`, `function_call`) | **PASS** (`8.81 s` / `5.79 s`) | **8/8 (100%)** |
| **`Qwen3.8-Flash-Next`** *(335.3 GiB total, `memory` 0 B Disk)* | `304.4 s` (`279.1 s` encode) / `[1, 2, 4]` ON | **`167.30 GiB`** (`172.55G`) / `23.17 GiB` | **PASS** (`8.25 s`) | **`1984 / 2032` (`97.64%`)** *(6975.4→6962.2 ms)* | **3/3 PASS** (`tool_calls`, `tool_use`, `function_call`) | **PASS** (`23.74 s` / `15.40 s`) | **8/8 (100%)** |
| **`Qwen3.8-27B`** *(52 GiB Dense, Async Swap)* | `106.5 s` / Async Swap | **`37.42 GiB`** (`44.56G`) / `22.08 GiB` | **PASS** (`10.75 s`) | **`2008 / 2032` (`98.82%`)** *(1226.9→1129.3 ms)* | **3/3 PASS** (`tool_calls`, `tool_use`, `function_call`) | **PASS** (`56.63 s` / `16.23 s`) | **8/8 (100%)** |
| **`Qwen3.6-35B-A3B`** *(67 GiB MoE, explicit `ZipMHAKVCache`)* | `76.4 s` / `[1, 2, 4]` ON | **`50.22 GiB`** (`50.45G`) / `21.84 GiB` | **PASS** (`3.09 s`) | **`1984 / 2028` (`97.83%`)** *(1922.2→1921.8 ms)* | **3/3 PASS** (`tool_calls`, `tool_use`, `function_call`) | **PASS** (`6.73 s` / `4.31 s`) | **8/8 (100%)** |

> *Notes*: (1) All 3 MoE models captured and kept CUDA Graphs `[1, 2, 4]` active across the entire 8/8 suite (zero invalidations). (2) In `T4`, `hybrid_radix` achieved `97.2%–98.8%` cached-token reuse; on these short ~2K prompts on offloaded MoEs, per-layer active-expert sweeps impose a fixed ~1.9 s (`Qwen4`/`Qwen3.6`) or ~6.9 s (`Flash`) floor, so measured `prompt_ms` change is `0.0%–0.4%` on MoEs and **`-8.0%`** on dense `Qwen3.8-27B`.

- **Unified Kernel, Wiring, & Ablation GPU Verification (code commit `599d1ca`, `git_dirty=False`; [`tests/test_zip_kernels_gpu.py`](tests/test_zip_kernels_gpu.py) & [`benchmarks/zipinfer/bench_ablation_zipl2_zipdet.py`](benchmarks/zipinfer/bench_ablation_zipl2_zipdet.py))**:
  - **Engine-Wired `ZipDet` (`FREETOKEN_ZIPMP_MODE=zipdet`) & Dense `exact`**: Wired into both `zipmp_apply_layer` and `zipmp_linear_from_zf` (both entry points also dispatch true dense `exact` [`rel_L2=0.00240–0.00363`] and raise `ValueError` on invalid modes or missing dense packs — zero silent fallback). Verified **0 differing bits (`0-ULP`)** across `M=1, 4, 16, 64, 128` with bias (`rel_L2=0.00956`); at `M=4096` (`reps=10` median) via `zipmp_linear_from_zf`, reaches **`252.0–274.5 TFLOPS`** (`1.70×–1.86×` vs. cuBLAS `bf16` `146.5–148.6 TFLOPS` which showed `7–6,980` differing bits between `M=1` and `M=64`, `zipdet_calls=15`). Live E2E `--deterministic --cache-type naive` check on `Qwen4-35B-A3B` (`temperature=0.0, top_k=1`, prompt `> 64` tok, after 1× expert-cache warmup) verified `zipdet_log_activated=True`, `3/3` identical `B=1` hashes (`8904e382a1d7d443`), and **`B=1 == B=4` exact parity (`224/224` chars)** *(note: cold LRU misses during initial warmup can still introduce 1-ULP drift)*.
  - **Engine-Wired `ZipKV4` Overflow Sentinel & `ZipMHAKVCache` Sibling Sync**: Verified saturated overflow blocks write `ZIP_IS_RAW_SATURATED=2` / slot `0xFFFFFFFF` and decode to `NaN` (zero silent slot-0 aliasing), while `ZipMHAKVCache` syncs all sibling microbatch slabs (`[8192, 8192] → [16384, 16384]`) and raises `KVOverflowError` at `used >= cap`.
  - **Engine-Wired `ByteWeave` (`zf_codec`)**: Verified **`1.425×`** lossless (`0` bit mismatches).
  - **Opt-In Experimental `ZipL2` (`--l2-persist` / `FREETOKEN_ZIP_L2_PERSIST=1`, default OFF)**: Configures a `24.75 MiB` hardware L2 prefix window on RTX 4090 (`1.65%` prefix of the realistic `1,500 MiB` FP32 `Qwen4-35B` `LinearStatePool.recurrent_states`; `config_hit_ratio=1.0` is the CUDA access-policy parameter, not a hardware hit counter). A 20-round interleaved A/B micro-ablation after `128 MiB` L2 pollution verified **`-63.64%`** read latency inside the pinned `24.75 MiB` prefix (`0.0338 → 0.0123 ms`) and **`-1.37%`** across a full `1,500 MiB` pool sweep (`1.6425 → 1.6200 ms`), directly matching Amdahl's Law and explaining why it remains opt-in (`default OFF`).
  - **Standalone Verified Library Modules** *(verified on GPU; not auto-wired into the default HTTP serving loop)*:
    - **`ZipGDN` State Snapshot Codec**: **`1.420×`** lossless BF16 snapshot compression (`0` bit mismatches).
    - **`ZipFP8-Pair5` (`encode_fp8_pair5` / `decode_fp8_pair5`)**: **`1.228×`** lossless on Gaussian FP8 weights (`0` bit mismatches) with automatic `raw_fp8` passthrough fallback on high-entropy inputs where pair5 would bloat (`0.799×` attempted, `0` bit mismatches).
    - **`CertLOD-LMHead` (248K Vocab)**: Holds `W_bf16 + W_p0 + W_p1` (~2× BF16 memory); verified **0 Top-1 errors** & `< 1e-3` FP32 logit parity across `B=1, 4, 8` (`p0_surv=4, p1_surv=4` at `B=4`), deterministic exact tie-breaking (`winner_idx=42`), and exact `fallback=1` recovery on both forced P0 (`max_p0=2`) and P1 (`max_p1=2`) saturation.
- **One-Click Agent Launchers**: Connect **Claude Code**, **Codex CLI**, **OpenCode**, **Cline/Roo Code**, **Cursor**, **Aider**, **OpenHands**, and **LangChain** directly — see [`docs/AGENT_INTEGRATION.md`](docs/AGENT_INTEGRATION.md).

---

## Hardware Compatibility & Auto-Planner (`scripts/zipinfer_launch.py`)

**ZipInfer** ships a hardware-aware profile resolver ([`python/freetoken/zipinfer_profile.py`](python/freetoken/zipinfer_profile.py) + [`scripts/zipinfer_launch.py`](scripts/zipinfer_launch.py)) that automatically adapts to **tight VRAM (12–16 GiB)**, **tight Host RAM (32–64 GiB)**, **datacenter GPUs (A100/H100/L40S)**, **long contexts (4K–1M)**, and **high concurrency (`B=1..8+`)**:

| Hardware Envelope | Auto-Selected ZipInfer Strategy |
| :--- | :--- |
| **Flagship: 24 GiB RTX 4090 + 128–512 GiB RAM** | `ZipScale-FP16` (`2×` TC) + `24–30L` Dense Streaming Residency / Hybrid Zero-Buffer AVX2 MoE + `SolvePlanner` (`vram_zip` ↔ `host_zip` up to 1M) + Elastic `80:48`/`64:64` Green Contexts |
| **Low-VRAM: 16 GiB (RTX 4080 / 4070 TiS) or 12 GiB (RTX 4070)** | Auto-scales Dense resident layers (`10–16L` compressed) and shifts MoE KV cache to `host_zip` early so GPU expert slots stay above the thrashing floor (`>2,000` slots at 16 GiB on `Qwen4-35B`) |
| **Constrained Host RAM: 32–64 GiB RAM** | Automatically activates **Disk PLE** (offloading 38–95 GiB PLE tables to NVMe), switches MoE to **Compressed-Only 0T Offload** (avoiding dual raw+compressed RAM bloat), and gates MoE speculation off at `B >= 4` |
| **Datacenter GPUs (A100 / H100 / L40S)** | Auto-routes prefill to `ZipMP-4Pipe` / `OS-ZipFloat` while retaining 30% VRAM/PCIe savings, 1M `ZipKV`, and SM-rebalanced Green Contexts |

```bash
# Preview auto-resolved plan for ANY VRAM / RAM / context / concurrency (0 GPU needed):
python scripts/zipinfer_launch.py \
    --model "$MODEL_ROOT/Qwen4-35B-A3B" \
    --vram-gib 16 --host-ram-gib 64 --ctx 65536 --concurrency 4 --green-pd --dry-run

# Launch directly on your hardware:
python scripts/zipinfer_launch.py \
    --model "$MODEL_ROOT/Qwen3.8-27B" --ctx 32768 --concurrency 4
```

---

## Quickstart & Model Conversion Script

### 1. Installation

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
pip install -e ".[dev]" --no-build-isolation
```

Or run directly from source:

```bash
export PYTHONPATH="$(pwd)/python:${PYTHONPATH:-}"
export MODEL_ROOT="/path/to/your/hf_models"
```

### 2. Model Weights & Offline Lossless Converter (`scripts/convert_to_zipfloat.py`)

**Zero offline conversion is required to start** — ZipInfer loads standard HuggingFace BF16 `.safetensors` checkpoints directly (Dense models stream-compress at startup; MoE models auto-build their `OS-ZipFloat` 2-Blob cache on first launch).

To **pre-convert** MoE caches offline, archive **~30% smaller** lossless Dense checkpoints, restore bit-exact BF16 `.safetensors`, or verify **0-bit-mismatch** integrity (on **GPU** or **CPU-only** machines), use [`scripts/convert_to_zipfloat.py`](scripts/convert_to_zipfloat.py):

```bash
# (1) Pre-build runtime-ready 2-Blob OS-ZipFloat MoE expert cache (GPU or --backend cpu)
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen4-35B-A3B" \
    --mode moe --cache-dir ~/.cache/freetoken/zf_bf16_cache --verify

# (2) Losslessly compress any HuggingFace BF16 Dense checkpoint (~11.47 bits/param, 0 bit loss)
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen3.8-27B" \
    --output "$MODEL_ROOT/Qwen3.8-27B-OSZipFloat" \
    --mode dense --backend cpu --verify

# (3) Restore bit-exact HuggingFace BF16 .safetensors from an OS-ZipFloat archive
python scripts/convert_to_zipfloat.py \
    --model "$MODEL_ROOT/Qwen3.8-27B-OSZipFloat" \
    --output "$MODEL_ROOT/Qwen3.8-27B-Restored" \
    --decompress --verify

# (4) Pure-CPU unit tests (0 GPU required: codec + conversion + low-VRAM/RAM compatibility planner)
CUDA_VISIBLE_DEVICES="" python tests/test_convert_zipfloat_cpu.py
CUDA_VISIBLE_DEVICES="" python tests/test_zipinfer_profile_cpu.py
```

See [docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md) for exact byte layouts and FTW fast-load conversion.

---

## Documentation & Benchmarks

- [`docs/AGENT_INTEGRATION.md`](docs/AGENT_INTEGRATION.md) — **Multimodal & Agent Ecosystem Guide** (Claude Code, Codex CLI, OpenCode, Cline, Cursor, Aider, OpenHands, LangChain)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Complete system design & unified `ByteWeave → Zip*` CUDA/Python kernel map
- [`docs/MODEL_CONVERSION.md`](docs/MODEL_CONVERSION.md) — `OS-ZipFloat` specification & offline conversion guide
- [`docs/ENV_REFERENCE.md`](docs/ENV_REFERENCE.md) — Complete `FREETOKEN_*` env var & Python API reference
- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — Verified GPU experiment report covering Phases E1–E4 (Low-VRAM 12/16/24 GiB, Constrained RAM 64/192 GiB, Unified Stack Synergy, & Converter Parity)
- [`benchmarks/zipinfer/README.md`](benchmarks/zipinfer/README.md) — Parameterized reproduction suite for every benchmark & accuracy table

## License

Licensed under the [Apache License 2.0](LICENSE). Built upon the open-source [FreeToken](https://github.com/FlashML-org/FreeToken) inference engine.
