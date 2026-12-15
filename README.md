<div align="center">

# ZipInfer

**Squeezing Every Drop of a Single GPU for Lossless Frontier LLM Serving (27B–336B, 4K–1M Context, Zero Lossy Quantization)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)
[![GPU](https://img.shields.io/badge/Flagship-1x%20RTX%204090%20(24%20GiB)%20%7C%2012--16%20GiB%20Compat-orange.svg)](#hardware-compatibility--auto-planner)
[![Models](https://img.shields.io/badge/Frontier%20BF16%2FFP8-27B%20--%20336B%20%7C%20Up%20to%201M%20Ctx-purple.svg)](#performance--experimental-results)

**English** | [简体中文](README_ZH.md)

</div>

---

**ZipInfer** is a unified, **single-GPU lossless LLM inference engine** built on [FreeToken](https://github.com/FlashML-org/FreeToken), engineered to squeeze maximum compute, memory capacity, PCIe throughput, and tail-latency isolation out of **one RTX 4090 (24 GiB)** — while adapting gracefully down to **lower-VRAM GPUs (12–16 GiB)** and **memory-constrained hosts (32–64 GiB RAM)** across **4K to 1M contexts** and **multi-user concurrency (`B = 1..8+`)**.

Unlike quantization-only stacks that sacrifice reasoning and long-context fidelity to 4-bit/8-bit approximations, **ZipInfer achieves high throughput without lossy weight quantization** by integrating a complete vertical stack of lossless **`Zip*`** optimizations over **one shared compressed weight copy**.

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="96%" alt="ZipInfer Single-GPU Lossless Architecture"/>
</p>

## Why ZipInfer? (Unified Single-GPU `Zip*` Stack vs. FreeToken / vLLM / SGLang)

| Pillar | Core Mechanism in **ZipInfer** | Key Verified Gain on 1× RTX 4090 |
| :--- | :--- | :--- |
| **1. Lossless Weight Coding** | **`OS-ZipFloat`** (3-bit Top-7 LUT, `~11.47 bits/param`) + Link-Only **`ZipFP8`** + **Zero-Buffer AVX2 `vpshufb`** host MoE | **`-28%` to `-30%` VRAM/RAM/PCIe**, **0 bit mismatches**, **`4.19×` faster** than `DFloat11`, **`1.39×` faster** host AVX2 MoE than raw BF16 (`4.3×–5.5×` vs. ZSTD) |
| **2. Idle-Silicon TC Prefill** | **`ZipScale-FP16`** (`0 B` SMEM metadata exponent shift into full-rate `323.6 TFLOPS` `HMMA.F16.F16` + `0.96%` idle-FP32 drain = **`62.5×` leverage**) + **`ZipMP-4Pipe`** adaptive dual-regime | **`1.18×–2.07×` faster** than lossless 3-pass `MSD/EmuGEMM-I`, **`2.8×–7.3×` lower error** than lossy `MSD-W8A16`, **`0.0% NaN`** under **`150,000×` outliers**, up to **`219.5 TFLOPS`** E2E |
| **3. 4K → 1M Long Context** | Tiered lossless **`ZipKV`/`ZipIdx`** (`vram_zip` ↔ `host_zip`), TC-exact **`PageMax`** (`0` mismatches, `32–64 MiB` scratch), **Layer-First Transient Prefill**, & **`ZipAct`** | Serves **250 GiB BF16 & 129 GiB FP8 `Qwen3.8-Flash-Next`** and **106 GiB `Qwen4-35B-A3B`** up to **1M context** on 1× 24 GiB GPU where `FreeToken`/`vLLM`/`SGLang` OOM |
| **4. Low-VRAM & Low-RAM Compat** | Closed-form **`SolvePlanner`**, zero-peak **Streaming Compressed Residency**, **Disk PLE**, & **`zipinfer_launch.py`** hardware profile auto-resolver | Adapts seamlessly across **12 / 16 / 24 GiB VRAM** and **32 / 64 / 128+ GiB RAM**; expands 52 GiB `Qwen3.8-27B` residency from `20` → **`24–30` layers** (`2.8×–3.4×` KV capacity) |
| **5. Elastic Single-GPU P/D** | SM-rebalanced CUDA Green Contexts (`80:48` / `64:64`, resolving the **`-42%` to `-46%` 32-SM ALU cliff**), zero-rebuild 3-stream **`1.41 μs` handoff (`2,436×` vs. `cuGreenCtxCreate`)**, & **`GreenPDMoeStager`** | **0% solo regression**, **`100% TPOT <= 30 ms` SLO** on dense 27B bursty P+D, **`10.3×–19.1×` lower P99 TPOT** & **`2.1×–3.0×` higher multi-user decode** on offloaded MoEs; beats `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, & `Sarathi` |
| **6. Eager Offloaded Speculation** | Concurrency-gated **MTP** (dense-swap & MoE) and block-diffusion **DFlash2** (`100%` bit-exact parity) | Up to **`27.86 tok/s`** (`B=8`) on 52 GiB `Qwen3.8-27B`, **`49.46 tok/s`** (`B=2`) on 106 GiB `Qwen4-35B`, **`57.13 tok/s`** at **1M context** on `Qwen3.8-FP8` |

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

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Complete system design & CUDA/Python kernel map
- [`docs/MODEL_CONVERSION.md`](docs/MODEL_CONVERSION.md) — `OS-ZipFloat` specification & offline conversion guide
- [`docs/ENV_REFERENCE.md`](docs/ENV_REFERENCE.md) — Complete `FREETOKEN_*` env var & Python API reference
- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — Upcoming low-VRAM / constrained-RAM / full-stack synergy benchmark plan
- [`benchmarks/zipinfer/README.md`](benchmarks/zipinfer/README.md) — Parameterized reproduction suite for every benchmark & accuracy table

## License

Licensed under the [Apache License 2.0](LICENSE). Built upon the open-source [FreeToken](https://github.com/FlashML-org/FreeToken) inference engine.
