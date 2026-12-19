# Benchmarks, Bottleneck-Shifting Re-Profile &amp; Accuracy Hub

All measurements below were collected on **1× NVIDIA RTX 4090 (24,564 MiB GDDR6X, SM89, 128 SMs, 450 W TDP)** + **AMD Ryzen Threadripper PRO 5995WX (64C/128T, 256 MiB L3, 503 GiB DDR4 ECC)** over PCIe 4.0 x16 (Driver `580.159.04`, CUDA `13.0/13.2`, PyTorch `2.11.0+cu130`) in **strictly serial, contention-free single-instance runs** on frontier **27B–335.3 GiB** models.

---

## 0. Dual Final Editions Matrix (`Final A: No-CPU 0T` &amp; `Final B: Hybrid AVX2 / SSE4.2 / SSE2`)

Unified same-methodology steady-state HTTP evaluation (`ZIPINFER_MODE=auto`, `--num-tokens 131072`, `1× RTX 4090`, AMD Threadripper PRO 5995WX 64C host, strictly serial, **54/54 runs with `graph_skips = 0`**). Auditable raw JSON: [`results/zipinfer_dual_final_matrix_202612.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_dual_final_matrix_202612.json).

**Launch commands (out-of-the-box auto ISA, thread count, cold-DRAM calibration &amp; VMM full-context)**:
```bash
# Final A — Pure-GPU No-CPU (0T): M3-b Cross-Layer Lookahead + M3-c Live Ping-Pong
python -m freetoken --model-path /path/to/model --moe-strategy offload --moe-cache-auto --num-tokens 131072

# Final B — Hybrid (auto AVX2 / SSE4.2 / SSE2): cold-DRAM calibration + zero-bubble 0T fast-path + M3-b Lookahead
python -m freetoken --model-path /path/to/model --moe-strategy hybrid  --moe-cache-auto --num-tokens 131072
# Optional speculative decoding (0 graph skips): --speculative-algorithm mtp --speculative-num-steps 1
# or: --speculative-algorithm dflash --speculative-draft-model-path /path/to/model-DFlash2
```

### (a) Pure Decode (`B=1/2/4/8`, `ctx=1K`), Long-Context (`32K / 54.5K`), &amp; Cold Prefill TTFT (`--max-running-req 8`)

#### `Qwen4-35B-A3B` (40L, 256E Full BF16 `OS-ZipFloat`, `moe_init=3,085` slots)
| Config | `B=1` tok/s (`TPOT`) | `B=2` agg | `B=4` agg (vs `HEAD` / `0T`) | `B=8` agg (vs `HEAD` / `0T`) | `32K` / `54.5K` tok/s | `1K / 4K / 54.5K` TTFT | `hit% (B1)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HEAD (91f3f2d)` SOTA** | `85.88` (`11.64 ms`) | `146.20` | `233.84` (`1.00×` / `1.63×`) | `355.12` (`1.00×` / `1.93×`) | `78.64` / `78.48` | `592 / 1471 / 4497 ms` | `80.5%` |
| **`Final A: No-CPU (0T)`** | `67.94` (`14.72 ms`) | `98.40` | `143.04` (`0.61×` / `1.00×`) | `183.60` (`0.52×` / `1.00×`) | `71.62` / `64.11` | `1448 / 1469 / 4515 ms` | `88.8%` |
| **`Final B: Hybrid AVX2 (auto)`** | **`86.41`** (`11.57 ms`) | `145.84` | **`238.96`** (`1.02×` / `1.67×`) | **`392.08`** (**`1.10×`** / **`2.14×`**) | `77.35` / **`81.80`** | `652 / 1468 / 4506 ms` | `79.9%` |
| `Final B: SSE4.2 60T (auto)` | `77.62` (`12.88 ms`) | `132.32` | `230.48` (`0.99×` / `1.61×`) | `365.52` (`1.03×` / `1.99×`) | `75.36` / `78.17` | `701 / 1469 / 4508 ms` | `87.9%` |
| `Final B: SSE4.2 16T` | `65.59` (`15.25 ms`) | `107.30` | `217.60` (`0.93×` / `1.52×`) | `305.52` (`0.86×` / `1.66×`) | `69.48` / `68.03` | `848 / 1474 / 4502 ms` | `89.0%` |
| `Final B: SSE4.2 8T` | `68.51` (`14.60 ms`) | `111.52` | `178.32` (`0.76×` / `1.25×`) | `265.20` (`0.75×` / `1.44×`) | `67.97` / `70.75` | `980 / 1467 / 4518 ms` | `90.0%` |
| `Final B: SSE2 16T` | `69.04` (`14.48 ms`) | `120.32` | `200.96` (`0.86×` / `1.40×`) | `306.96` (`0.86×` / `1.67×`) | `67.29` / `68.34` | `876 / 1477 / 4509 ms` | `89.3%` |
| `Final B: SSE2 8T` | `63.98` (`15.63 ms`) | `100.54` | `171.24` (`0.73×` / `1.20×`) | `288.08` (`0.81×` / `1.57×`) | `69.34` / `71.07` | `980 / 1471 / 4522 ms` | `88.1%` |

#### `Qwen4-35B-A3B-FP8` (40L, 256E `fp8_block`, high residency `~45%`)
| Config | `B=1` tok/s (`TPOT`) | `B=2` agg | `B=4` agg (vs `HEAD` / `0T`) | `B=8` agg (vs `HEAD` / `0T`) | `32K` / `54.5K` tok/s | `1K / 4K / 54.5K` TTFT | `hit% (B1)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HEAD (91f3f2d)` SOTA** | `87.60` (`11.42 ms`) | `157.48` | `289.48` (`1.00×` / `1.09×`) | `486.40` (`1.00×` / `1.18×`) | `91.62` / `90.17` | `461 / 789 / 3681 ms` | `70.7%` |
| **`Final A: No-CPU (0T)`** | `90.92` (`11.00 ms`) | `159.08` | `265.88` (`0.92×` / `1.00×`) | `411.04` (`0.85×` / `1.00×`) | `89.83` / `93.52` | `773 / 790 / 3682 ms` | `95.5%` |
| **`Final B: Hybrid AVX2 (auto)`** | **`96.40`** (`10.37 ms`) | **`172.02`** | **`289.40`** (`1.00×` / `1.09×`) | **`489.20`** (`1.01×` / `1.19×`) | **`95.56`** / **`94.87`** | `431 / 790 / 3675 ms` | `84.4%` |
| `Final B: SSE4.2 60T (auto)` | `92.18` (`10.85 ms`) | `152.76` | `271.32` (`0.94×` / `1.02×`) | `472.48` (`0.97×` / `1.15×`) | `90.58` / `93.38` | `406 / 791 / 3688 ms` | `95.9%` |
| `Final B: SSE4.2 16T` | `93.06` (`10.75 ms`) | `160.02` | `265.64` (`0.92×` / `1.00×`) | `461.44` (`0.95×` / `1.12×`) | `91.05` / `94.02` | `475 / 790 / 3682 ms` | `95.4%` |
| `Final B: SSE4.2 8T` | `91.91` (`10.88 ms`) | `152.22` | `269.52` (`0.93×` / `1.01×`) | `444.48` (`0.91×` / `1.08×`) | `89.92` / `93.68` | `569 / 806 / 3678 ms` | `96.0%` |
| `Final B: SSE2 16T` | `94.06` (`10.63 ms`) | `160.64` | `278.68` (`0.96×` / `1.05×`) | `467.60` (`0.96×` / `1.14×`) | `90.25` / `93.23` | `492 / 790 / 3681 ms` | `95.7%` |
| `Final B: SSE2 8T` | `93.17` (`10.73 ms`) | `161.40` | `263.92` (`0.91×` / `0.99×`) | `423.36` (`0.87×` / `1.03×`) | `90.89` / `93.86` | `537 / 790 / 3683 ms` | `95.6%` |

#### `Qwen3.8-Flash-Next-FP8` (48L, 512E `fp8_block`, low residency `~7.3%`, PCIe-bound)
| Config | `B=1` tok/s (`TPOT`) | `B=2` agg | `B=4` agg (vs `HEAD` / `0T`) | `B=8` agg (vs `HEAD` / `0T`) | `32K` / `54.5K` tok/s | `1K / 4K / 54.5K` TTFT | `hit% (B1)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HEAD (91f3f2d)` SOTA** | `44.40` (`22.52 ms`) | `79.10` | `140.12` (`1.00×` / `2.27×`) | `138.96` (`1.00×` / `2.67×`) | `42.79` / `42.24` | `1419 / 4525 / 9394 ms` | `44.3%` |
| **`Final A: No-CPU (0T)`** | `20.25` (`49.39 ms`) | `22.90` | `61.76` (`0.44×` / `1.00×`) | `52.00` (`0.37×` / `1.00×`) | `20.09` / `19.68` | `4510 / 4527 / 9378 ms` | `67.3%` |
| **`Final B: Hybrid AVX2 (auto)`** | `44.00` (`22.73 ms`) | `73.12` | **`143.28`** (`1.02×` / **`2.32×`**) | **`159.52`** (**`1.15×`** / **`3.07×`**) | `42.62` / **`42.25`** | **`1380`** / `4525 / 9384 ms` | **`57.9%`** |
| `Final B: SSE4.2 60T (auto)` | `43.88` (`22.79 ms`) | **`79.58`** | `141.80` (`1.01×` / `2.30×`) | `159.44` (`1.15×` / `3.07×`) | `42.56` / `41.58` | `1431 / 4523 / 9397 ms` | `58.0%` |
| `Final B: SSE4.2 16T` | `38.71` (`25.83 ms`) | `51.70` | `95.84` (`0.68×` / **`1.55×`**) | `101.52` (`0.73×` / **`1.95×`**) | `37.46` / `36.42` | `1920 / 4523 / 9376 ms` | `60.6%` |
| `Final B: SSE4.2 8T` | `31.85` (`31.40 ms`) | `44.66` | `68.28` (`0.49×` / **`1.11×`**) | `70.72` (`0.51×` / **`1.36×`**) | `31.56` / `30.59` | `2635 / 4525 / 9379 ms` | `61.0%` |
| `Final B: SSE2 16T` | `36.92` (`27.09 ms`) | `64.22` | `90.76` (`0.65×` / **`1.47×`**) | `97.52` (`0.70×` / **`1.88×`**) | `37.60` / `36.29` | `1970 / 4523 / 9372 ms` | `60.1%` |
| `Final B: SSE2 8T` | `32.58` (`30.69 ms`) | `46.20` | `71.52` (`0.51×` / **`1.16×`**) | `72.32` (`0.52×` / **`1.39×`**) | `31.81` / `31.00` | `2523 / 4525 / 9375 ms` | `61.0%` |

### (b) Speculative Decoding (`MTP k=1` &amp; `DFlash2`, `--max-running-req 4`, `0` Graph Skips)

| Model · Spec | Config | `B=1` tok/s (`TPOT`) | `B=2` agg | `B=4` agg (vs `HEAD` / `0T`) | `54.5K` tok/s | `AL (B1)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-BF16` · `MTP k=1`** | `HEAD (91f3f2d)` | `112.36` (`8.90 ms`) | `179.86` | `248.00` (`1.00×` / `1.48×`) | `84.41` | `1.939` |
| | `Final A: No-CPU (0T)` | `78.22` (`12.79 ms`) | `112.36` | `167.84` (`0.68×` / `1.00×`) | `70.01` | `1.740` |
| | **`Final B: AVX2 (auto)`** | **`114.35`** (`8.74 ms`) | **`198.50`** | **`311.84`** (**`1.26×`** / **`1.86×`**) | **`92.82`** | `1.868` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `91.42` / `83.84` | `157.16` / `138.64` | `259.12` / `247.72` (`1.54×` / `1.48× 0T`) | `86.09` / `75.47` | `1.814` / `1.868` |
| **`Qwen4-BF16` · `DFlash2`** | `HEAD (91f3f2d)` | `99.79` (`10.02 ms`) | `153.90` | `179.68` (`1.00×` / `3.21×`) | `70.05` | `1.282` |
| | `Final A: No-CPU (0T)` | `65.18` (`15.34 ms`) | `69.50` | `56.04` (`0.31×` / `1.00×`) | `53.33` | `1.488` |
| | **`Final B: AVX2 (auto)`** | **`147.60`** (`6.78 ms`) | **`166.30`** | **`269.12`** (**`1.50×`** / **`4.80×`**) | **`78.73`** | `1.488` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `99.16` / `84.98` | `154.80` / `110.86` | `176.76` / `130.96` (`3.15×` / `2.34× 0T`) | `70.16` / `55.27` | `1.365` / `1.338` |
| **`Qwen4-FP8` · `MTP k=1`** | `HEAD (91f3f2d)` | `119.26` (`8.38 ms`) | `212.78` | `288.56` (`1.00×` / `0.84×`) | `115.44` | `1.855` |
| | `Final A: No-CPU (0T)` | `118.02` (`8.47 ms`) | `199.54` | `344.40` (`1.19×` / `1.00×`) | `101.41` | `1.855` |
| | **`Final B: AVX2 (auto)`** | **`128.83`** (`7.76 ms`) | **`245.60`** | **`374.76`** (**`1.30×`** / `1.09×`) | **`118.79`** | `1.814` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `122.47` / `122.87` | `225.64` / `219.22` | `388.00` / `372.76` (`1.13×` / `1.08× 0T`) | `107.67` / `110.77` | `1.882` / `1.882` |
| **`Qwen4-FP8` · `DFlash2`** | `HEAD (91f3f2d)` | `140.25` (`7.13 ms`) | `201.44` | `286.56` (`1.00×` / `1.40×`) | `102.38` | `1.293` |
| | `Final A: No-CPU (0T)` | `118.62` (`8.43 ms`) | `178.92` | `205.00` (`0.72×` / `1.00×`) | `70.71` | `1.338` |
| | **`Final B: AVX2 (auto)`** | **`154.99`** (`6.45 ms`) | **`248.30`** | **`366.00`** (**`1.28×`** / **`1.79×`**) | **`107.77`** | `1.293` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `145.65` / `138.31` | `251.00` / `226.38` | `347.24` / `285.04` (`1.69×` / `1.39× 0T`) | `103.25` / `93.67` | `1.273` / `1.263` |
| **`Qwen3.8-FP8` · `MTP k=1`** | `HEAD (91f3f2d)` | `53.25` (`18.78 ms`) | `86.56` | `120.28` (`1.00×` / `4.23×`) | `48.91` | `1.868` |
| | `Final A: No-CPU (0T)` | `17.99` (`55.60 ms`) | `34.46` | `28.44` (`0.24×` / `1.00×`) | `17.20` | `1.841` |
| | **`Final B: AVX2 (auto)`** | **`54.98`** (`18.19 ms`) | **`90.74`** | **`164.76`** (**`1.37×`** / **`5.79×`**) | **`49.18`** | `1.882` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `41.80` / `36.15` | `78.16` / `54.04` | `90.40` / `73.52` (`3.18×` / `2.59× 0T`) | `38.82` / `32.99` | `1.855` / `1.855` |
| **`Qwen3.8-FP8` · `DFlash2`** | `HEAD (91f3f2d)` | `60.57` (`16.51 ms`) | `74.78` | `131.76` (`1.00×` / `6.91×`) | `53.17` | `1.488` |
| | `Final A: No-CPU (0T)` | `9.35` (`106.94 ms`) | `12.48` | `19.08` (`0.14×` / `1.00×`) | `8.62` | `1.442` |
| | **`Final B: AVX2 (auto)`** | **`67.19`** (`14.88 ms`) | **`102.46`** | **`135.04`** (`1.02×` / **`7.08×`**) | `53.00` | `1.483` |
| | `Final B: SSE4.2 16T / SSE2 8T` | `41.94` / `27.66` | `49.04` / `34.68` | `59.56` / `37.00` (`3.12×` / `1.94× 0T`) | `32.77` / `21.51` | `1.488` / `1.483` |

### (c) Quality Parity (248K Full-Vocab KL &amp; Top-1), Pytest &amp; Zero-`SIGILL` Audit
- **Unit Tests (`pytest`)**: **`117 passed, 28 skipped, 0 failed`** across all CPU/MoE/No-AVX/Lookahead/Ping-Pong/VMM/Profile/Graph suites.
- **Zero-`SIGILL` Disassembly Audit (`objdump -d`)**: **`0` AVX/AVX2/FMA/AVX-512 violations** across **252,165 audited instructions** (`_cpu_moe.so` non-AVX symbols `17,059` + all non-AVX-tagged symbols `103,045`, `ggml_cpu/_x64.so` `66,321`, `ggml_cpu/_sse42.so` `65,740`).
- **Full 248,320-Vocab Parity vs. `HEAD (91f3f2d)`** across `Final A (0T)`, `Final B (AVX2)`, `Final B (SSE4.2 16T)`, and `Final B (SSE2 8T)`:
  - `Qwen4-35B-A3B` (ZipBF16): **`100.0%` Top-1** &amp; **`32/32` (`B1`) / `128/128` (`B4`) exact greedy match**, mean $D_{\text{KL}} = 2.8\times 10^{-4}\text{–}4.6\times 10^{-3}$.
  - `Qwen4-35B-A3B-FP8`: **`100.0%` Top-1** &amp; **`32/32` (`B1`) / `128/128` (`B4`) exact greedy match**, mean $D_{\text{KL}} = 4.4\times 10^{-4}\text{–}3.5\times 10^{-3}$.
  - `Qwen3.8-Flash-Next-FP8`: **`100.0%` Top-1 (`B1`)** / **`93.8–98.4%` Top-1 (`B4`)**, live HTTP `B1/B2/B4` 200-char greedy exact match.

### (d) 32K Long-Context `PLELayer` Chunked Prefill Fix & Exposed `pcieW` Audit (`results/zipinfer_stage12_ple_32k_pciew.json`)
- **Chunked In-Place `PLELayer._prefill_conv` (`ple.py`)**: Cuts transient conv peak VRAM from **`703.4 MiB → 302.0 MiB`** (`max_diff_y = 0.0`, `max_diff_state = 0.0`), eliminating `Qwen3.8-Flash-Next-FP8` `Final A (0T)` `32K_B4` `142 MiB` OOM with **0 MoE slots lost** (`1,793` slots, `graph_skips = 0`):
  - Live HTTP Stress (`Final A 0T`): `1K_B8 = 74.08 tok/s` (`62.48%` hit), `32K_B1 = 20.24 tok/s` (`65.88%` hit), **`32K_B4 = 46.12 tok/s`** (`75.08%` hit, `graph_skips = 0`).
- **32K CUDA-Event Exposed `pcieW` & Greedy Parity (`Final A 0T` vs `HEAD 0T`)**:
  - `Qwen4-35B-A3B-FP8` (`32K`, `43.9%` residency): `B=1` `65.95 tok/s` (`pcieW = 0.46 ms/step`, `24/24` greedy, `KL = 0.0`), `B=4` `202.09 tok/s` (`pcieW: 0.38 → 0.31 ms/step`, `96/96` greedy, `KL = 0.0`).
  - `Qwen3.8-Flash-Next-FP8` (`32K`, `7.06%` residency): `B=4` `M3-c` Ping-Pong cuts exposed `pcieW` **`267.14 → 225.09 ms/step`** (`hit%: 20.54% → 28.23%`, `96/96` greedy, `KL = 7.98e-6`).
- **Honest No-Go Disclosure**: `Split-Active Hybrid (Warm GateUp + CPU Down-Only)` rejected — carving 25% VRAM into `Warm` increases total non-Hot weight traffic in `8/9` real scenarios (`+0.5%` to `+24.0%`) and adds `+3.1–3.7 ms/step` serial critical-path bubble.

---

## 1. Profiling-Driven 6-Scene Bottleneck Shifting (`S1`–`S6`, `ZIPINFER_MODE=auto`)

Reproduced via [`scripts/profile_bottlenecks.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/profile_bottlenecks.py) comparing pre-Wave-1 `auto` baseline against the unified Wave 1–3 release (`G1` Layer-First under `HybridRadixCache` + `G2` `UnifiedVMM` transient VRAM residuals + `G3` zero-sync Triton invalidation + `G4` 3-Way heavy-tail sparse prefill `T<=4096` + `G4b` FP8 `auto_frac=0.16` + `G6b` 5995WX L3 `_MM_HINT_NTA`).

### (a) `Qwen3.8-Flash-Next-FP8` (48L, 512E FP8 MoE + BF16 Dense/GDN/QSA, 2,360 init GPU slots)

| Scene | Metric | Pre-Wave Baseline | **Final Release (`auto`)** | Speedup | Measured Bottleneck Shift |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`S1` 4K `B=1`** | TTFT / Decode TPOT | `5,287.6 ms` / `23.823 ms` (`41.98 t/s`) | **`2,214.8 ms` / `22.925 ms` (`43.62 t/s`)** | **`2.39×`** / **`+3.9%`** | `fast_index_copy_multi` `46.5%` wall → `auto_frac=0.16` (`1.01 → 0.59 fetch/L`) |
| **`S2` 4K `B=4`** | avgTTFT / TPOT (agg) | `6,411.4 ms` / `33.666 ms` (`118.8 t/s`) | **`4,348.6 ms` / `29.803 ms` (`134.2 t/s`)** | **`1.47×`** / **`+13.0%`** | `fast_index_copy_multi` `66.8%` wall → `0.16` + L3 `_MM_HINT_NTA` |
| **`S3` Cold PF** | `512` / `2K` / `7K` TTFT | `4,421` / `4,424` / `4,500 ms` | **`879.0` / `1,474.2` / `4,472.2 ms`** | **`5.03×` / `3.00×` / `1.01×`** | `S3_2K` `91.2%` `cudaStreamSynchronize` + full PCIe sweep → 0-sync + 3-Way split |
| **`S4` 32K Ctx** | TTFT (`tok/s`) / TPOT | `17.98 s` (`1,551 t/s`) / `23.94 ms` | **`4.88 s` (`5,718 t/s`) / `23.29 ms`** | **`3.69×`** / **`+2.8%`** | `SW_Power_Cap 0.0% (153W) → 27.3% (288W)`, `graph_recapture = 0` |
| **`S4` 128K Ctx** | TTFT (`tok/s`) / TPOT | `67.96 s` (`1,726 t/s`) / `24.48 ms` | **`14.70 s` (`7,983 t/s`) / `24.47 ms`** | **`4.62×`** / parity | **`88.1%` PCIe-H2D (`0.4%` TDP, 161W) → GPU-Compute (`64.3%` TDP, 376W), `act_pcie = 0.0 MiB`** |
| **`S5` Agent+MM** | `12K` cold / delta (`99.6%` hit) | `9,075.3 ms` / `4,396.3 ms` | **`4,616.6 ms` / `344.1 ms`** | **`1.97×`** / **`12.78×`** | 12K Radix delta hits `13.42×` vs. cold; `1img` **`3.63×`** (`1,224 ms`), `3img` **`2.33×`** (`1,987 ms`) |
| **`S6` Mixed P+D** | Burst P99 ITL / base P50 | `4,541.3 ms` / — | **`2,124.9 ms` / `21.49 ms`** | **`2.14×`** | Burst 3.8K prefill stall halved |

### (b) `Qwen4-35B-A3B` (40L, 256E Full BF16 `OS-ZipFloat` MoE + GDN/GQA, 3,419 init GPU slots)

| Scene | Metric | Pre-Wave Baseline | **Final Release (`auto`)** | Speedup | Measured Bottleneck Shift |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`S1` 4K `B=1`** | TTFT / Decode TPOT | `2,053.1 ms` / `14.452 ms` (`69.20 t/s`) | **`1,317.3 ms` / `14.211 ms` (`70.37 t/s`)** | **`1.56×`** / **`+1.7%`** | Keeps `auto_frac=0.26` (`hit 63.23%`), zero regression |
| **`S2` 4K `B=4`** | avgTTFT / TPOT (agg) | `2,526.5 ms` / `17.931 ms` (`223.1 t/s`) | **`1,737.5 ms` / `17.719 ms` (`225.8 t/s`)** | **`1.45×`** / **`+1.2%`** | `hit 85.73%`, L3 `_MM_HINT_NTA` cold-scan protection |
| **`S3` Cold PF** | `512` / `2K` / `7K` TTFT | `403.5` / `1,415.4` / `1,478.0 ms` | **`391.3` / `665.6` / `1,468.0 ms`** | **`1.03×` / `2.13×` / `1.01×`** | `S3_2K` `80.6%` `cudaStreamSynchronize` → 0-sync + 3-Way split up to `4K` |
| **`S4` 32K Ctx** | TTFT (`tok/s`) / TPOT | `5.91 s` (`4,722 t/s`) / `12.13 ms` | **`2.67 s` (`10,465 t/s`) / `11.95 ms`** | **`2.21×`** / **`+1.5%`** | `SW_Power_Cap 0.0% (226W) → 46.2% (342W)`, `graph_recapture = 0` |
| **`S4` 128K Ctx** | TTFT (`tok/s`) / TPOT | `24.06 s` (`4,877 t/s`) / `13.08 ms` | **`9.97 s` (`11,770 t/s`) / `13.55 ms`** | **`2.41×`** / `-3.5%` | **`94.7%` PCIe-H2D (`0.0%` TDP, 234W) → GPU-Compute (`42.1%` TDP, 368W), `act_pcie = 0.0 MiB`** |
| **`S5` Agent+MM** | `12K` cold / `1img` / `3img` | `3,034` / `1,436` / `1,457 ms` | **`1,635` / `585` / `796 ms`** | **`1.86×` / `2.45×` / `1.83×`** | `12K` Radix delta (`99.5%` hit) **`198.4 ms`** |
| **`S6` Mixed P+D** | base P50 / Burst P99 ITL | `12.69 ms` / `1,458.7 ms` | **`11.27 ms` / `1,065.2 ms`** | **`+12.6%`** / **`1.37×`** | `SLO <= 30ms = 99.5%` |

Auditable artifacts: [`zipinfer_reprofile_qwen38_fp8_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_reprofile_qwen38_fp8_auto.json), [`zipinfer_reprofile_qwen4_bf16_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_reprofile_qwen4_bf16_auto.json).

---

## 2. Live HTTP/SSE Agent, Multimodal &amp; Real CLI Acceptance (100% PASS)

Reproduced via [`benchmarks/zipinfer/bench_real_agent_eval.py`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/bench_real_agent_eval.py) `--run-cli` (Vision ON, scrubbed env, `/proc/{pid}` verified server snapshot, 0.5 s peak VRAM poller, isolated tamper-proof ground-truth `pytest`):

| Suite / Metric (`1× RTX 4090 24 GiB`, Vision ON) | `Qwen4-35B-A3B` Vanilla (`off`) | **`Qwen4-35B-A3B` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next-FP8` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next` BF16 (`auto`, `0 B` Disk)** |
| :--- | ---: | ---: | ---: | ---: |
| **Cold Boot (`server_boot_s`) / Peak VRAM** | `44.32 s` / `23,303 MiB` | **`41.33 s` / `23,293 MiB`** | **`92.85 s` / `23,413 MiB`** | `281.0 s` / `24,047 MiB` *(off OOMs)* |
| **Process-Tree Host RAM (`VmHWM`)** | `65.5 GiB` | **`55.1 GiB`** | **`125.2 GiB`** | `172.7 GiB` *(vs 335.3 GiB raw)* |
| **S1 BFCL Tool-Calling (12 tasks)** | `12/12 (100%)` | **`12/12 (100%)`** | **`12/12 (100%)`** | `11/12 (91.7%)` |
| **S1 12.7K–12.9K Cold Turn-0 / Cached Delta TTFT** | `6,498.8 / 2,588.8 ms` | **`2,508.4 / 250.4 ms`** *(**10.02×** vs cold, **10.34×** vs off)* | **`5,262.9 / 568.8 ms`** *(**9.25×** vs cold)* | `15,014.8 / 700.2 ms` *(21.44× vs cold)* |
| **S2 Interactive SWE `pytest` (3 repos, untampered)** | `3/3 (100%)` | **`3/3 (100%)`** *(14/14 `msg_start`, `95.5–98.5%` cache)* | **`3/3 (100%)`** *(20/20 `msg_start`, `97.3–97.5%` cache)* | `3/3 (100%)` *(16/16 `msg_start`)* |
| **S3 Multimodal Vision + Cache + 3× ViT Batch** | `8/8 (100%)` | **`8/8 (100%)`** *(T2 `261.7 ms`, 3×ViT `550.2 ms`)* | **`8/8 (100%)`** *(T2 `892.3 ms`, 3×ViT `1,290.7 ms`)* | `8/8 (100%)` *(T2 `891.2 ms`, 3×ViT `1,756.5 ms`)* |
| **S4 Live `Claude Code 2.1.197` (PNG + `pytest`)** | `34.81 s` (PASS) | **`11.11 s` (PASS, 7 turns, `9,664` cache)** | **`30.82 s` (PASS, 7 turns, `8,384` cache)** | `70.89 s` (PASS, 8 turns) |
| **S4 Live `Codex CLI 0.171.0` (PNG + `pytest`)** | `17.64 s` (PASS) | **`15.77 s` (PASS, `19,264` cache, reasoning ✓)** | **`38.85 s` (PASS, `24,448` cache, reasoning ✓)** | `58.98 s` (PASS) |
| **All 4 Suites Combined Wall Time** | `241.13 s` | **`117.48 s` (`2.05×` vs off)** | **`275.80 s`** | `409.91 s` |

Auditable JSONs: [`zipinfer_real_agent_qwen4_35b_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen4_35b_auto.json), [`zipinfer_real_agent_qwen4_35b_off.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen4_35b_off.json), [`zipinfer_real_agent_qwen38_flash_next_fp8_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen38_flash_next_fp8_auto.json), [`zipinfer_real_agent_qwen38_flash_next_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen38_flash_next_auto.json).

---

## 3. Speculative Decoding (`MTP` &amp; `DFlash2` Verify CUDA Graphs)

All 8 configurations (`off`, `auto`, `mtp_k1`, `dflash2` × 2 models) achieved **`0` CUDA Graph skips** and **`0` errors**. See [Speculative Decoding Guide](SPECULATIVE_DECODING.md) for the full `B=1/2/4` and `54.5K` tables (`Qwen4-35B + mtp_k1`: **`109.9 tok/s`** B=1 / **`238.3 agg tok/s`** B=4; `Qwen3.8-FP8 + dflash2`: **`51.7 tok/s`** at 54.5K).

---

## 4. End-to-End Frontier BF16 Serving vs. `FreeToken`, `vLLM v0.34.0`, &amp; `SGLang v0.5.23`

![Concurrency Scaling vs FreeToken, vLLM, and SGLang](figures/fig5_sota_concurrency.png)

![Context Scaling up to 1M Tokens](figures/fig6_sota_context_scaling.png)

### Key Highlights (`1× RTX 4090`, Prefix Caching OFF, Greedy `T=0`)
- **`Qwen3.8-27B` (52 GiB BF16 Dense)**: `4K B=1` TTFT **`1.35 s`** (`2.03×` vs FreeToken, `2.67×` vs SGLang, `44.5×` vs vLLM); with MTP reaches **`2.80–27.86 tok/s`** across `B=1..8` (FreeToken/SGLang unsupported/error).
- **`Qwen4-35B-A3B` (106 GiB BF16 MoE)**: vLLM/SGLang fail on SM89 BF16; ZipInfer hits **`310.2 tok/s`** (`B=8` 40T Hybrid) and scales to **1M context at `54.51 tok/s`** BF16 / **`79.04 tok/s`** FP8+MTP (where FreeToken/vLLM OOM).
- **`Qwen3.8-Flash-Next` (250–335.3 GiB BF16 &amp; 129 GiB FP8)**: Only engine serving full BF16 4K–1M on 1× 24 GiB GPU (**`27.85 tok/s`** BF16 and **`57.13 tok/s`** FP8+DFlash2 at **1M context**).

---

## 5. Idle-Silicon Tensor Core &amp; Codec Microbenchmarks

![Idle-Silicon Law, Matrix H2H, and 150,000x Outlier Stress](figures/fig2_idle_silicon_and_zipscale.png)

- **`OS-ZipFloat` Codec (0-bit lossless)**: LM-Head `950.9 µs` (`4.19×` faster than `DFloat11` `3,986 µs`); Host 40T DRAM-cold MoE `117.1 µs` (`1.39×` vs raw BF16, `4.3×–5.5×` vs ZSTD-3).
- **`ZipScale-FP16` (`323.6 TFLOPS`) &amp; `ZipMP-4Pipe` (`219.5 TFLOPS` E2E)**: `1.18×–2.07×` faster than lossless 3-pass `MSD/EmuGEMM-I`, `2.8×–7.3×` lower error than lossy `MSD-W8A16`, **`0.0% NaN` at `150,000×` SwiGLU outliers**.
- **`ZipScale-FP8` (`448 / 2^k` `mma.f16.e4m3.e4m3.f16`)**: **`391.6 TFLOPS`** L0 verified (`1.24×–1.75×` vs Triton FP32-acc, `+23%` vs cuBLASLt `_scaled_mm`, `cos_sim = 0.9999992`, `STACK:0, LOCAL:0`).
- **27B Ablation**:

![Qwen3.8-27B Ablation](figures/fig4_qwen38_27b_ablation.png)

---

## 6. Elastic Green Context P/D vs. `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, &amp; `Sarathi`

![32-SM ALU Cliff and Qwen3.8-27B Bursty P+D Pareto](figures/fig3_green_pd_paradox.png)

![ElasticZipPD vs Latest 2025-2026 Systems](figures/fig8_elastic_green_vs_nogreen.png)

- Zero-rebuild 3-stream `cudaEvent` handoff executes in **`1.41 μs`** (`2,436×` faster than `3.439 ms` `cuGreenCtxCreate`), achieving `0%` solo loss, **`100% TPOT <= 30 ms` SLO** on dense 27B bursty P+D, and **`10.3×–19.1×` lower P99 TPOT** on offloaded MoEs.

---

## 7. Standard Dataset Accuracy &amp; Exact 248K-Vocab Numerical Fidelity

![Standard Dataset Accuracy and Exact Full-Vocab KL Divergence](figures/fig7_dataset_accuracy_fidelity.png)

| Frontier Model | Precision Regime | WT2 PPL ↓ | Full 248K $D_{\text{KL}}$ ↓ | Top-1 Agree ↑ | GPQA (198) | MMLU-Pro (280) | GSM8K CoT (64) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Qwen3.8-27B** *(52 GiB)* | BF16 Ref | 6.8099 | 0 | 100.00% | 45.45 | 58.57 | — |
| | **`ZipInfer` (`ZipScale-FP16`)** | **6.8092** | **0.00087** | **98.81%** | 44.44 | 59.29 | — |
| | `MSD-W8A16` / Official `FP8` / `NVFP4` | 6.8305 / 6.8277 / 7.0394 | 0.00135 / 0.00480 / 0.03188 | 98.17% / 96.70% / 91.03% | 44.44 / 44.44 / 44.44 | 60.71 / 59.29 / 58.93 | — |
| **Qwen3.6-35B-A3B** *(67 GiB)* | BF16 Ref | 6.7150 | 0 | 100.00% | 42.42 | 65.00 | — |
| | **`ZipInfer` (Lossless MoE)** | **6.7160** | **0.00569** | **97.03%** | 42.93 | 64.64 | — |
| | `MSD-W8A16` / `NVFP4` | 6.7028 / 6.8601 | 0.00713 / 0.04808 | 96.49% / 90.04% | 42.93 / 43.94 | 65.36 / 64.29 | — |
| **Qwen4-35B-A3B** *(106 GiB)* | BF16 Ref | 7.5852 | 0 | 100.00% | 43.43 | 59.29 | 90.62 |
| | **`ZipInfer` (Lossless MoE)** | 7.5948 | **0.02122** | **94.04%** | 41.41 | 59.64 | **93.75** *(2.46× faster)* |
| | `MSD-W8A16` / Official `FP8` | 7.5941 / 7.5907 | 0.02698 / 0.03317 | 93.30% / 92.72% | 41.41 / 43.94 | 60.36 / 58.93 | 93.75 / **87.50 (-6.25pp)** |
| **Qwen3.8-Flash** *(335.3 GiB)* | **`ZipInfer` BF16** vs. Official `FP8` | **3.4609** vs. 3.4724 | **0** vs. 0.04114 | **100%** vs. 93.83% | 44.44 vs. 44.44 | 63.57 vs. 64.64 | — |

---

## 8. Reproduction Suite

Full parameterized commands live in [`benchmarks/zipinfer/README.md`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/README.md). Quick commands:

```bash
export PYTHONPATH="$(pwd)/python:${PYTHONPATH:-}"
export MODEL_ROOT="/path/to/your/hf_models"

# 1. Unified 6-scene bottleneck profile
CUDA_VISIBLE_DEVICES=0 python scripts/profile_bottlenecks.py \
  --model-path "$MODEL_ROOT/Qwen4-35B-A3B" --model-tag qwen4_bf16 --mode auto

# 2. Live Agent + Multimodal + Real Claude Code & Codex CLI E2E
python benchmarks/zipinfer/bench_real_agent_eval.py \
  --base-url http://127.0.0.1:1919 --model Qwen4-35B-A3B --run-cli

# 3. Standard dataset accuracy & exact 248K-vocab KL divergence
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/eval_accuracy_suite.py --model qwen4_35b
```
