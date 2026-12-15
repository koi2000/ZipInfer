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

---

## 7. Unified `ByteWeave → Zip*` Kernel Stack, Multimodal VLMs, & Agent Serving

- **Engine-Wired Runtime Modules**:
  - **ByteWeave Generic BF16 H2D (`FREETOKEN_ZIPFLOAT_H2D`)**: [`python/freetoken/moe/zipfloat/`](../python/freetoken/moe/zipfloat/) — lossless exponent-compressed H2D expert transfers for generic non-Qwen BF16 MoEs (`1.425×` verified bit-exact).
  - **`ZipDet` 0-ULP Batch-Invariant Dense TC Linear**: [`python/freetoken/kernel/zipdet.py`](../python/freetoken/kernel/zipdet.py) + [`zipdet_cuda.cu`](../python/freetoken/kernel/csrc/zipdet/zipdet_cuda.cu) — wired into both `zipmp_apply_layer()` and `zipmp_linear_from_zf()` (`FREETOKEN_ZIPMP_MODE=zipdet`, with true dense `exact` and strict `ValueError` on invalid modes); verified **0 differing bits** across `M=1, 4, 16, 64, 128` (`252.0–274.5 TFLOPS` at `M=4096` median, `rel_L2=0.00956`, vs. standard cuBLAS BF16 which shows `7–6,980` differing bits between `M=1` and `M=64`), and verified E2E `B=1 == B=4` exact match on `Qwen4-35B-A3B` (`T=0.0, top_k=1`) after expert-cache warmup.
  - **`ZipL2` Opt-In Hardware L2 Prefix Window (`FREETOKEN_ZIP_L2_PERSIST=1`)**: [`python/freetoken/kernel/zip_l2.py`](../python/freetoken/kernel/zip_l2.py) — opt-in CUDA `cudaAccessPolicyWindow` configuring up to 50% of persisting L2 budget (`24.75 MiB` on RTX 4090, covering a `~0.7%–1.7%` prefix of the full `1.46–3.52 GiB` FP32 `LinearStatePool.recurrent_states`; `config_hit_ratio=1.0` is the CUDA access-policy parameter, not a hardware L2 hit counter; default OFF — 20-round interleaved A/B micro-ablation in `benchmarks/zipinfer/bench_ablation_zipl2_zipdet.py` measures `-63.64%` inside the `24.75 MiB` prefix and `-1.37%` across a full `1,500 MiB` pool sweep).
- **Standalone Verified Library Modules** *(unit-tested on GPU via `tests/test_zip_kernels_gpu.py`; not auto-wired into the default HTTP serving loop)*:
  - **`ZipGDN` State Snapshot Codec**: [`python/freetoken/kernel/zip_l2.py`](../python/freetoken/kernel/zip_l2.py) — `OS-ZipFloat` BF16 GDN state snapshot compression (`1.420×` lossless, `0` bit mismatches).
  - **Link-Only `ZipFP8-Pair5`**: [`python/freetoken/kernel/zipfp8.py`](../python/freetoken/kernel/zipfp8.py) + `zip_fp8_pair5.cu` — packed 5-bit pair exponent coding (`~1.13×–1.23×` depending on tensor distribution; `1.228×` on Gaussian FP8 weights in `test_zip_kernels_gpu.py`, automatic `raw_fp8` passthrough fallback on high-entropy inputs where pair5 would bloat, `0` bit mismatches across all regimes).
  - **`CertLOD-LMHead` (248K Vocab)**: [`python/freetoken/kernel/certlod.py`](../python/freetoken/kernel/certlod.py) + [`zipcert_kernels.cu`](../python/freetoken/kernel/csrc/zipcert/zipcert_kernels.cu) — exact Top-1 progressive pruning (`P0 → P01 → BF16`, holding `W_bf16 + W_p0 + W_p1` ~2× BF16 memory, `0` Top-1 errors across `B=1/4/8` & exact tie-breaks, with automatic BF16 fallback on both P0 and P1 saturation).
- **Production Multimodal & Agent API**: Native OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models` with `input_modalities`) and Anthropic (`/v1/messages`) routes with auto-detected `qwen3_coder` / `qwen3` tool & reasoning parsers, host-streamed ViT (`--mm-encoder-weights host`, ~0 GiB persistent VRAM), automatic `tokenizer-compat` Jinja fallback for `Qwen4-35B-A3B` (`FREETOKEN_TRUST_REMOTE_CODE=0` across config/tokenizer/image-processor by default), self-healing `ZipKV` overflow expansion (`ZIP_IS_RAW_SATURATED` sentinel preventing slot-0 aliasing), and multi-turn `hybrid_radix` prefix caching (`97.2%–98.8%` cached-token hit rate verified across all 4 flagship VLMs). See [`docs/AGENT_INTEGRATION.md`](AGENT_INTEGRATION.md).
