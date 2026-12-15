# ZipInfer Architecture Overview

**ZipInfer** unifies six single-GPU lossless acceleration pillars around **one shared `OS-ZipFloat` weight representation** (`~11.47 bits/parameter`), enabling 52–336 GiB frontier BF16/FP8 dense and MoE models to run at high throughput across **4K to 1M contexts** on a single RTX 4090 (24 GiB) while scaling gracefully down to 12–16 GiB VRAM and 32–64 GiB host RAM.

<p align="center">
  <img src="figures/fig1_architecture.png" width="96%" alt="ZipInfer End-to-End Architecture"/>
</p>

---

## 1. Lossless Weight Compression & Zero-Buffer Host AVX2 MoE

- **Source**: [`python/freetoken/moe/zip_bf16_moe_q38.py`](../python/freetoken/moe/zip_bf16_moe_q38.py), [`python/freetoken/moe/zipfloat/`](../python/freetoken/moe/zipfloat/), [`python/freetoken/kernel/csrc/cpu_moe/kernels/zip_bf16_blob.cpp`](../python/freetoken/kernel/csrc/cpu_moe/kernels/zip_bf16_blob.cpp)
- **`OS-ZipFloat` (3-bit Top-7 Exponent LUT)**: Splits BF16 into raw 8-bit sign+mantissa (`p8`), 3-bit little-endian exponent code bit-planes (`ec`), per-block 7-entry frequent-exponent LUT (`lut`), escape prefix sums (`eo`), and raw escape exponents (`esc`). Achieves `~11.47 bits/param` (`-28%` to `-30%` bytes, **0 bit mismatches** across all IEEE-754 bit patterns including `NaN`/`Inf`/`±0`/subnormals) and avoids variable-length Huffman serialization (`4.19×` faster than `DFloat11` on LM head; immune to `ZipServ`'s multimodal bloat).
- **Link-Only `ZipFP8`**: Compresses FP8 expert misses strictly over PCIe 4.0 (`1.14×` ratio, `1.13×–1.17×` PCIe speedup) while decoding inline back to raw FP8 in VRAM where HBM bandwidth dominates.
- **Zero-Buffer AVX2 `vpshufb` Host MoE**: Decodes compressed BF16 experts directly in AVX2 registers with `vpshufb` LUT lookups and multi-token FP32 FMA, running `1.39×` faster than raw BF16 AVX2 (`117.12 µs` vs. `162.85 µs` across 64 DRAM-cold experts) and `4.3×–5.5×` faster than buffered ZSTD.

---

## 2. Idle-Silicon Tensor Core Prefill (`ZipScale-FP16` + `ZipMP-4Pipe`)

- **Source**: [`python/freetoken/kernel/csrc/zipmp/zipscale_sm89.cu`](../python/freetoken/kernel/csrc/zipmp/zipscale_sm89.cu), [`python/freetoken/kernel/csrc/zipmp/zipmp_sm89.cu`](../python/freetoken/kernel/csrc/zipmp/zipmp_sm89.cu), [`python/freetoken/kernel/zipscale.py`](../python/freetoken/kernel/zipscale.py), [`python/freetoken/kernel/zipmp.py`](../python/freetoken/kernel/zipmp.py)
- **AD102 Idle-Silicon Co-Execution Law**: Direct GEMM splitting across Tensor Cores and FP32 CUDA cores loses `-17.4` to `-79.0 TFLOPS` to warp-scheduler issue contention; devoting just **0.96% (`2.5 TFLOPS`)** of idle FP32 CUDA cores to draining FP16 accumulators into FP32 once per `B_K = 64` unlocks **`+156.2 TFLOPS`** of idle `HMMA.16816.F16.F16` throughput (**`62.5×` silicon leverage**).
- **Zero-SMEM `ZipScale-FP16`**: Scans `<1%` metadata (`lut[0..6]` + `escoff`) in **`0 B` shared memory** (`STACK:0, LOCAL:0`) to apply exact power-of-two exponent shifts into FP16 without outlier peeling, guaranteeing **`0.0% NaN/Inf` even at `150,000×` SwiGLU outliers** (`max|x| = 333,824`).
- **Adaptive Dual-Regime Selector**: Pairs `ZipScale-FP16` (dominant on large-$K$ `down_proj`, strict numerical fidelity, and dense concurrent P+D) with 24-kernel zero-spill `ZipMP-4Pipe` (dominant on wide-$N$ solo projections at `212.6–219.5 TFLOPS` E2E, datacenter GPUs without 2× `FP16-F16`, and grouped MoE multi-user prefill) over one shared `OS-ZipFloat` tensor.

---

## 3. Single-GPU 4K–1M Long-Context Stack (`ZipKV`, `PageMax`, Layer-First, `ZipAct`)

- **Source**: [`python/freetoken/attention/qsa_zip_tiered.py`](../python/freetoken/attention/qsa_zip_tiered.py), [`python/freetoken/attention/gqa_zip_tiered.py`](../python/freetoken/attention/gqa_zip_tiered.py), [`python/freetoken/kernel/triton/qsa/tc_pagemax.py`](../python/freetoken/kernel/triton/qsa/tc_pagemax.py), [`python/freetoken/models/qwen4_exp/layer_first_prefill.py`](../python/freetoken/models/qwen4_exp/layer_first_prefill.py)
- **Overflow-Guarded Tiered `ZipKV` / `ZipIdx`**: Compresses KV caches and sparse attention indexers losslessly (`1.28×–1.38×`) with pre-commit overflow bounds checking and automatic spillover between `vram_zip` and pinned `host_zip` tiers.
- **Two-Stage Tensor-Core-Exact `PageMax`**: Evaluates sparse indexer scores over `16K–1M` contexts with `0` Tensor Core mismatches using only `32–64 MiB` of aliased scratch (cutting 1M prefill TTFT by `>100 s`).
- **Layer-First Transient Prefill + `ZipAct`**: Streams each offloaded MoE layer once across the full prompt with $O(B \cdot L)$ peak KV and 4-bit lossless `ZipAct` activation compression.

---

## 4. Hardware-Aware Compatibility (`SolvePlanner`, `zipinfer_profile`, Streaming Residency)

- **Source**: [`python/freetoken/zip_planner.py`](../python/freetoken/zip_planner.py), [`python/freetoken/zipinfer_profile.py`](../python/freetoken/zipinfer_profile.py), [`python/freetoken/models/dense_swap.py`](../python/freetoken/models/dense_swap.py), [`scripts/zipinfer_launch.py`](../scripts/zipinfer_launch.py)
- **Closed-Form `SolvePlanner`**: Jointly budgets GPU MoE slots, `vram_zip` vs. `host_zip` KV residency, and cross-layer prefetch width $K^* \in \{0, 4\}$ using a unified physical `(T_link, T_host)` latency model.
- **Zero-Peak Streaming Compressed Residency**: Loads dense BF16 layers on CPU, stream-encodes directly into VRAM `OS-ZipFloat`, and frees host BF16 immediately — raising `Qwen3.8-27B` residency from `20` to `24–30` layers on 24 GiB (`10–16` layers on 12–16 GiB cards) and expanding KV capacity by `2.8×–3.4×`.
- **Constrained Host-RAM Protection**: Automatically enables **Disk PLE** (keeping 38–95 GiB PLE tables on NVMe) and compressed-only 0T offload whenever host RAM is tight (`32–64 GiB`).

---

## 5. Single-GPU Elastic Green Context P/D (`ElasticZipPD` & `GreenPDMoeStager`)

- **Source**: [`python/freetoken/engine/green_pd.py`](../python/freetoken/engine/green_pd.py)
- **Resolving the 32-SM ALU Cliff**: Rebalances SM splits to `80:48` or `64:64` so fused `OS-ZipFloat` decode recovers full `704–774 GB/s` bandwidth (avoiding the `-42%` to `-46%` 32-SM cliff seen in `semi-PD` and `DuetServe`).
- **Zero-Rebuild 3-Stream Routing**: Maintains persistent `full_stream` (128 SMs), `prefill_stream` ($S_P$), and `decode_stream` ($S_D$) with a **`1.41 μs` `cudaEvent` handoff** (`2,436×` faster than `3.439 ms` `cuGreenCtxCreate` rebuilds, with zero allocator context-destruction crashes).
- **`GreenPDMoeStager`**: Isolates MoE prefill onto a 2-slot async compressed H2D staging ring while decode serves GPU-cached compressed experts untouched (`10.3×–19.1×` P99 TPOT reduction).

---

## 6. Hardware-Native Comparator Baselines

- **Source**: [`python/freetoken/kernel/msd_baseline.py`](../python/freetoken/kernel/msd_baseline.py)
- Faithful SM89 Triton + `torch._int_mm` (`563–622 TOPS`) implementations of `MSD-W8A16` (`arXiv:2605.13915`) and lossless 3-pass `MSD-3Slice / EmuGEMM-I` (`arXiv:2606.25453`).
