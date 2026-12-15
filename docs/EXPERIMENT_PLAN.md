# ZipInfer GPU Validation & Compatibility Report (Phases E1–E4)

> **Status**: **ALL 4 PHASES (E4, E1, E2, E3) COMPLETED & VERIFIED ON DEDICATED RTX 4090 (24 GiB, CUDA 13.2)**
> All runs executed contention-free on an independent PCIe 4.0 x16 RTX 4090 with greedy (`T=0`) 64-bit SHA-256 prefix (`sha16`) verification and Linux `/proc/self/status` peak host RAM (`VmHWM`) telemetry.
> **Commit Provenance & Methodological Notes**:
> 1. **Commit Snapshot**: Phases E1–E4 below were recorded on commit `63c015e` (prior to the subsequent multimodal/agent/kernel hardening commits); specifically, current `HEAD`'s `resolve_zipinfer_plan()` additionally enables `FREETOKEN_ZIPMP_MOE=1` / `FREETOKEN_ZIPMP_MOE_SUPERBATCH=1` (and `FREETOKEN_Q38_DECODE_OVERLAP=1` / `FREETOKEN_Q38_VERIFY_OPT=1` on Qwen4) relative to the earlier E1 Qwen3.6/Qwen4 snapshots, whereas E3's `resolved_env` matches `HEAD` planner. All hardened live multimodal+agent, kernel, and ablation suites in `README.md` §7 are verified on the latest code commit (`git_dirty=False`).
> 2. **Simulated Low-VRAM Tiers**: `12 GiB` and `16 GiB` tiers are **simulated VRAM-budget caps** (`memory_ratio = 0.425 / 0.567`) on a 24 GiB RTX 4090 (retaining 4090 SM count and HBM bandwidth; they validate VRAM capacity/OOM survival and relative slot scaling rather than actual RTX 4070/4080 silicon speeds).
> 3. **Host-RAM Telemetry & `B=4` TTFT**: `64 GiB` / `192 GiB` Host-RAM tiers are **post-hoc `VmHWM` telemetry checks** (not hard `cgroup`/`RLIMIT_AS` caps). `B=4` TTFT in E1/E3 reports sequential cumulative prefill across the 4 requests (identical protocol for both baseline and ZipInfer).

---

## Executive Summary

| Phase | Validation Scope | Outcome | Headline Verified Result |
| :--- | :--- | :---: | :--- |
| **Phase E4** | Offline Converter GPU Parity (`scripts/convert_to_zipfloat.py`) | **PASS (100%)** | `Qwen4-35B` MoE L0–L1 (`3.00 → 2.23 GiB`, `1.347×`) **0 bit mismatches** & matching 64-bit SHA-256 prefix (`sha16`: `7686a8b72e2141f7`, `985b8d77f669092a`) to runtime cache; `Qwen3.8-27B` Dense 2 full shards (`6.53 → 4.83 GiB`, `1.353×`, 439 tensors) **100% bit-exact restore**; `FREETOKEN_ZIPMP=0` invariance verified. |
| **Phase E1** | Simulated Low-VRAM Compatibility (`12 / 16 / 24 GiB` VRAM caps on 4090) | **PASS (36/36 ZipInfer cells)** | `ZipInfer` passes **36/36** of its workload cells across `Qwen3.8-27B`, `Qwen3.6-35B`, and `Qwen4-35B` up to `256K` with **0 OOM** (vs. `FreeToken` failing 10/12 on 27B with fixed raw layer splits and `OOM_INIT` at 12G & 16G on `Qwen4-35B`). At `12 GiB` simulated VRAM, `ZipInfer` surpasses `24 GiB` `FreeToken` on 4K `B=1` across all 3 models (`0.79` vs `0.73`, `26.92` vs `24.67`, `15.17` vs `13.34 tok/s`) and on `Qwen4-35B` 4K `B=4` (`35.90` vs `34.63`) & 256K TTFT (`3.60×`), while `24 GiB` `FreeToken` retains higher decode on `Qwen3.6-35B` 4K `B=4` / 16K / 64K where extra VRAM holds more raw experts. |
| **Phase E2** | Host-RAM `VmHWM` Telemetry (`<64 GiB` & `<192 GiB` footprints) | **PASS (100%)** | Measured peak `VmHWM` slashed from `89.99 → 41.75 GiB` (`-48.2 GiB`) on 52 GiB 27B, `66.45 → 49.34 GiB` on 67 GiB `Qwen3.6-35B`, `64.50 → 57.88 GiB` (`53.90 GiB` Hybrid) on 106 GiB `Qwen4-35B` (all `< 64 GiB`!), and **`169.98 GiB` (`0 B` disk cache)** on `Qwen3.8-Flash-Next` (`335.3 GiB` total checkpoint: `229.7 GiB` MoE experts + `95.4 GiB` Disk PLE + `10.2 GiB` dense/embed/vision). |
| **Phase E3** | Full Unified Single-GPU Stack Synergy (`MTP` + `Hybrid AVX2` + `256K`) | **PASS (100%)** | Zero feature-interaction conflicts: `Qwen3.8-27B` + `MTP k=3` hits **`12.00 tok/s`** (16 GiB cap) & **`15.31 tok/s`** (24 GiB) in `41.9 GiB` RAM; `Qwen4-35B` full stack + 40T AVX2 Hybrid (256G host config) hits **`107.56 tok/s`** (`B=8`) & **`41.95 s`** 256K TTFT (`4.01×` vs E1 0T raw `FreeToken` `168.16 s`, `1.05×` vs E1 0T `ZipInfer` `43.86 s`); `Qwen3.8-Flash-Next` hits **`25.48–37.12 tok/s`** (`4K–64K`). |

<p align="center">
  <img src="figures/fig9_low_vram_and_ram_compat.png" width="98%" alt="ZipInfer Low-VRAM and Constrained-RAM Verified Results"/>
</p>

---

## Phase E1 & E2: Verified Low-VRAM (`12 / 16 / 24 GiB`) & Constrained Host-RAM Matrix

Reproduced via `benchmarks/zipinfer/bench_low_vram_and_ram_compat.py` (`mem_ratio = 0.425 / 0.567 / 0.850` matching 85% usable VRAM of 12 / 16 / 24 GiB GPUs).

### E1-1 + E2-1: `Qwen3.8-27B` (52 GiB BF16 Dense)

| VRAM Tier | Engine | Resident Layers | Peak Alloc / Host RSS (`VmHWM`) | KV Capacity (tok) | 4K `B=1` | 4K `B=4` | 16K `B=1` | 32K `B=1` | Greedy SHA-256 |
| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 12 GiB | `FreeToken` | 6L | `10.52G / 89.99G` | 14,025 | 3.12 s / 0.56 | `OOM_BUDGET` | `OOM_BUDGET` | `OOM_BUDGET` | 4K: `7c2ed885` |
| 12 GiB | **`ZipInfer`** | **4L (ZF)** | **`10.59G / 42.06G`** | **46,505 (`3.32×`)** | **1.37 s / 0.79** | **5.39 s / 3.14** | **5.57 s / 0.79** | **11.83 s / 0.79** | 4K matches raw (`7c2ed885`); 16K/32K cross-tier identical (`25b6358a`/`62c2d8ad`, raw OOM) |
| 16 GiB | `FreeToken` | 12L | `OOM_INIT` (`81.51G`) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| 16 GiB | **`ZipInfer`** | **11L (ZF)** | **`13.86G / 43.13G`** | **42,802** | **1.36 s / 0.89** | **5.35 s / 3.55** | **5.54 s / 0.89** | **11.79 s / 0.89** | 4K matches raw (`7c2ed885`); 16K/32K cross-tier identical (`25b6358a`/`62c2d8ad`, raw OOM) |
| 24 GiB | `FreeToken` | 20L | `20.08G / 70.17G` | 8,232 | 2.73 s / 0.73 | `OOM_BUDGET` | `OOM_BUDGET` | `OOM_BUDGET` | 4K: `7c2ed885` |
| 24 GiB | **`ZipInfer`** | **24L (ZF)** | **`20.43G / 41.75G`** | **44,264 (`5.38×`)** | **1.33 s / 1.18** | **5.27 s / 4.60** | **5.48 s / 1.18** | **11.70 s / 1.18** | 4K matches raw (`7c2ed885`); 16K/32K cross-tier identical (`25b6358a`/`62c2d8ad`, raw OOM) |

### E1-2: `Qwen3.6-35B-A3B` (67 GiB BF16 MoE, 40L 256E)

| VRAM Tier | Engine | Peak Alloc / Host RSS (`VmHWM`) | GPU MoE Slots | 4K `B=1` | 4K `B=4` | 16K `B=1` | 64K `B=1` |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| 12 GiB | `FreeToken` | `10.44G / 66.45G` | 717 | 2.57 s / 17.93 | 10.25 s / 14.42 | 10.26 s / 21.20 | 41.20 s / 19.09 |
| 12 GiB | **`ZipInfer`** | **`10.76G / 50.30G`** | **1,406 (`1.96×`)** | **1.99 s / 26.92** | **7.65 s / 26.58** | **3.36 s / 22.82** | **10.82 s (`3.81×`)** / 13.96 |
| 16 GiB | `FreeToken` | `13.72G / 66.42G` | 1,277 | 2.57 s / 22.18 | 10.24 s / 26.73 | 10.24 s / 24.01 | 41.13 s / 20.91 |
| 16 GiB | **`ZipInfer`** | **`14.05G / 49.34G`** | **1,952 (`1.53×`)** | **1.97 s / 27.97** | **7.66 s / 42.08** | **3.36 s / 28.41** | **10.81 s / 26.17** |
| 24 GiB | `FreeToken` | `20.26G / 66.44G` | 2,393 | 2.57 s / 24.67 | 10.23 s / 36.05 | 10.24 s / 25.35 | 41.10 s / 21.90 |
| 24 GiB | **`ZipInfer`** | **`20.50G / 49.34G`** | **3,456 (`1.44×`)** | **1.97 s / 29.10** | **7.64 s / 65.15** | **3.35 s / 28.86** | **10.81 s / 27.03** |

> **Greedy SHA-256 Note on `Qwen3.6-35B-A3B`**: While `OS-ZipFloat` weight compression is 0-bit exact, `Qwen3.6-35B-A3B` under `ZipInfer` runs `ZipScale-FP16` / `ZipMP` prefill and tiered KV/MoE paths whose BF16 accumulation order differs from unmodified raw `FreeToken` (`4fd1aaf9`), yielding distinct greedy SHA-256 hashes across VRAM tiers (`f604803b` / `52a44be7` / `5f215177` at 4K `B=1`) — it is **NOT** bit-exact across tiers or vs. raw `FreeToken` (see `README.md` §5 for WikiText-2 / GPQA / MMLU-Pro accuracy parity).

### E1-3 + E2-2: `Qwen4-35B-A3B` (106 GiB BF16 MoE, 40L 256E, 64 GiB RAM Ceiling)

| VRAM Tier | Engine | Peak Alloc / Host RSS (`VmHWM`) | KV Cap / MoE Slots | 4K `B=1` | 4K `B=4` | 64K `B=1` | 256K `B=1` | Greedy SHA-256 |
| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| 12 GiB | `FreeToken` | `OOM_INIT` (`64.46G`) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| 12 GiB | **`ZipInfer`** | **`11.14G / 57.89G`** | `264.6K` / **1,245** | **2.05 s / 15.17** | **7.85 s / 35.90** | **17.48 s / 11.17** | **46.69 s / 12.28** | **Exact** |
| 16 GiB | `FreeToken` | `OOM_INIT` (`64.50G`) | — | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | `OOM_INIT` | — |
| 16 GiB | **`ZipInfer`** | **`14.42G / 57.94G`** | `266.9K` / **1,999** | **2.02 s / 23.28** | **7.86 s / 57.34** | **12.16 s / 22.81** | **43.45 s / 22.11** | **Exact** |
| 24 GiB | `FreeToken` | `20.12G / 64.50G` | `262.9K` / 1,569 | 2.65 s / 13.34 | 10.51 s / 34.63 | 42.06 s / 13.33 | 168.16 s / 12.56 | `b8cdf831` |
| 24 GiB | **`ZipInfer`** | **`20.92G / 57.88G`** | `266.9K` / **3,503 (`2.23×`)** | **2.02 s / 23.54** | **7.86 s / 75.05** | **12.80 s / 17.07** | **43.86 s / 16.94** | **Exact** |

---

## Phase E2-3 & E3: Full Unified Single-GPU Stack Synergy & Zero-Disk 335.3 GiB Offload

Recorded on commit `63c015e` via `benchmarks/zipinfer/bench_unified_synergy.py` (whose `resolved_env` matches `HEAD` planner):

| Case | Model & Hardware Envelope | Peak Alloc / Host RSS (`VmHWM`) | KV Cap / MoE Slots | Verified Workloads (`TTFT / Aggregate Decode tok/s`) | Parity |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **E3-1a** | `Qwen3.8-27B` + **`MTP k=3`** (`16 GiB` sim VRAM, `64 GiB` RAM, `8L` res) | `14.70G / 42.02G` | `49,393` / — | 4K `B=1`: **1.43 s / 3.34** (`Acc=4.0`), 4K `B=4`: **5.48 s / 12.00**, 16K: **5.60 s / 2.50**, 32K: **11.90 s / 2.71** | 4K matches E1 (`7c2ed885`); 16G=24G MTP identical (`dfd1e234`/`b6121e33`), differs from non-MTP E1 at 16K/32K |
| **E3-1b** | `Qwen3.8-27B` + **`MTP k=3`** (`24 GiB` VRAM, `64 GiB` RAM, `21L` res) | `20.53G / 41.87G` | `50,197` / — | 4K `B=1`: **1.37 s / 4.26** (`Acc=4.0`), 4K `B=4`: **5.40 s / 15.31**, 16K: **5.55 s / 3.19**, 32K: **11.81 s / 3.45** | 4K matches E1 (`7c2ed885`); 16G=24G MTP identical (`dfd1e234`/`b6121e33`), differs from non-MTP E1 at 16K/32K |
| **E3-2** | `Qwen4-35B-A3B` Full Stack + **40T Zero-Buffer AVX2 Hybrid** (`24 GiB` VRAM, 256G host) | `21.35G / 53.90G` | `263.1K` / `2,669` | 4K `B=1`: **2.03 s / 15.19**, 4K `B=4`: **7.84 s / 66.42**, 4K `B=8`: **15.67 s / 107.56**, 64K: **14.84 s / 17.02**, 256K: **41.95 s / 18.85** (`4.01×` vs E1 0T raw `168.16 s`) | Matches E1 raw (`b8cdf831`, `b0a4a2d8`, `ea8bd268`) |
| **E2-3 / E3-4** | `Qwen3.8-Flash-Next` (`335.3 GiB` total checkpoint: `229.7 GiB` MoE experts + `95.4 GiB` Disk PLE + `10.2 GiB` dense/embed/vision; `CACHE_DIR=memory` **0 B disk**, 40T AVX2 Hybrid) | **`21.31G / 169.98G`** (`0 B` disk!) | `66.3K` / `1,714` | Full load+encode `225.0 → 161.2 GiB` (`1.395×` routed experts) in `295.62 s` (`load_s`); 4K `B=1`: **7.07 s / 26.41**, 4K `B=4`: **27.88 s / 37.12**, 32K: **17.57 s / 25.64**, 64K: **24.20 s / 25.48** | Lossless weight codec (no 24G raw BF16 baseline possible; raw OOMs) |

---

## Phase E4: Offline Conversion Script GPU Parity Verification

- **E4-1 (`Qwen4-35B-A3B`, MoE Layers 0–1, `--backend cuda --verify`)**: Encoded `3.00 → 2.23 GiB` (`1.347×` lossless) in `7.7 s`; verified **0 bit mismatches** against independent CPU decoder; 64-bit SHA-256 prefix (`sha16`) matched production runtime cache (`layer0_gu = 7686a8b72e2141f7`, `layer0_dn = 985b8d77f669092a`).
- **E4-2 (`Qwen3.8-27B`, Dense 2 full shards, 439 tensors, `--backend cuda --verify` + `--decompress --verify`)**: Compressed `6.53 → 4.83 GiB` (`1.353×` lossless) in `44.5 s`; CPU restored all 439 tensors in `102.5 s` with **0 bit mismatches** across all 439 tensors (`verified_bit_exact=true`).
- **E4-3 (`FREETOKEN_ZIPMP=0` invariance)**: Verified `zipmp_enabled() == False` and zero runtime overhead when opt-in flags are OFF.
