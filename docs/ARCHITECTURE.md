# ZipInfer Architecture Overview

**ZipInfer** unifies nine production-verified single-GPU acceleration pillars around **one shared 0-bit lossless `OS-ZipFloat` weight representation** (`~11.47 bits/parameter`) and a **single zero-config master knob (`ZIPINFER_MODE=auto | deterministic | off`)**, enabling **27B–335.3 GiB** frontier BF16/FP8 dense, MoE, Multimodal VLM, and Audio-Video DiT models to run across **4K–1M contexts** on a single RTX 4090 (24 GiB) while adapting down to 12–16 GiB VRAM and 32–64 GiB host RAM.

![ZipInfer End-to-End Architecture](figures/fig1_architecture.png)

---

## 1. Lossless Weight Compression &amp; Zero-Buffer Host AVX2 MoE

- **Source**: [`zip_bf16_moe_q38.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/moe/zip_bf16_moe_q38.py), [`moe/zipfloat/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/moe/zipfloat), [`zip_bf16_blob.cpp`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/cpu_moe/kernels/zip_bf16_blob.cpp), [`fp8_block.cpp`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/cpu_moe/kernels/fp8_block.cpp)
- **`OS-ZipFloat` (3-bit Top-7 Exponent LUT)**: Splits BF16 into raw 8-bit sign+mantissa (`p8`), 3-bit little-endian exponent code bit-planes (`ec`), per-block 7-entry frequent-exponent LUT (`lut`), escape prefix sums (`eo`), and raw escape exponents (`esc`). Achieves `~11.47 bits/param` (`-28%` to `-30%` bytes, **0 bit mismatches** across all IEEE-754 bit patterns including `NaN`/`Inf`/`±0`/subnormals) and runs `4.19×` faster than `DFloat11` on LM head while avoiding `ZipServ`'s multimodal bloat.
- **Zero-Buffer AVX2 `vpshufb` + 256 MiB L3 Non-Temporal Prefetch (`_MM_HINT_NTA`)**: Decodes compressed BF16 experts directly in AVX2 registers (`1.39×` faster than raw BF16 AVX2; `4.3×–5.5×` faster than buffered ZSTD). Multi-token (`m >= 3`) cold expert scans use `_MM_HINT_NTA` across both `fp8_block.cpp` and `zip_bf16_blob.cpp` (`+5.5%` cold DDR bandwidth and `3.0×` hot L3 retention on 5995WX) while warm `B=1/2` decode keeps `_MM_HINT_T0`.
- **Link-Only `ZipFP8`**: Compresses FP8 expert misses strictly over PCIe (`1.14×–1.23×`, automatic raw fallback on high-entropy tensors, `0` bit mismatches) while keeping raw FP8 in VRAM where HBM bandwidth and `fp8_tc16_moe_*<M_TILES>` (`M=1` `2.81×`) dominate.

---

## 2. Idle-Silicon Multi-Precision Tensor Core Prefill

- **Source**: [`zipscale_sm89.cu`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/zipmp/zipscale_sm89.cu), [`zipmp_sm89.cu`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/zipmp/zipmp_sm89.cu), [`zipscale.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/zipscale.py), [`zipmp.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/zipmp.py), [`fp8_blockscale_moe.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/triton/fp8_blockscale_moe.py)
- **AD102 Idle-Silicon Co-Execution Law**: Devoting just **0.96% (`2.5 TFLOPS`)** of idle FP32 CUDA cores to draining FP16 accumulators into FP32 once per block unlocks **`+156.2 TFLOPS`** of full-rate `HMMA.16816.F16.F16` throughput (**`62.5×` silicon leverage**).
- **Zero-SMEM `ZipScale-FP16` (`323.6 TFLOPS`)**: Scans `<1%` `OS-ZipFloat` metadata (`lut[0..6]` + `escoff`) in **`0 B` shared memory** (`STACK:0, LOCAL:0`) to apply exact power-of-two exponent shifts into FP16 without outlier peeling, guaranteeing **`0.0% NaN/Inf` even at `150,000×` SwiGLU outliers** (`max|x| = 333,824`).
- **`ZipScale-FP8` (`391.6 TFLOPS`, `448 / 2^k` Exact Grid)**: Breaks RTX 4090's 330-TFLOPS FP8-acc-FP32 wall via exponent-anchored `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (provable 0 overflow per `K=128` block, `cos_sim = 0.9999992`, `1.24×–1.75×` vs Triton FP32-acc, `+23%` vs cuBLASLt `_scaled_mm`, `STACK:0, LOCAL:0`), engaging automatically on FP8 Dense layers and high-`m_avg` Layer-First MoE SuperBatches (`m_avg >= 64`).
- **`ZipMP-4Pipe` (`219.5 TFLOPS` E2E) &amp; Zero-`atomicAdd` `K128` BF16 MoE**: Adaptive selector pairs `ZipScale-FP16` with 24-kernel zero-spill `ZipMP-4Pipe` (`1× INT8 + 2× 2:4 SpINT4 + 2% BF16 peel`) and zero-`atomicAdd` `K128` MoE (`1.39×–1.48×`).

---

## 3. Dynamic CUDA VMM Unified Buffer Pool (`UnifiedVMMPool`)

- **Source**: [`unified_vmm_pool.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/engine/unified_vmm_pool.py), [`offload_cache.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/moe/offload_cache.py), [`offload_kernels.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/moe/offload_kernels.py)
- **Fixed-VA Elastic 2 MiB Slabs**: Reserves fixed contiguous virtual address ranges via CUDA Driver VMM (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemUnmap`) for MoE banks, KV pools (`k_zip_pool`, `v_zip_pool`, overflow slabs), and transient Layer-First prefill buffers.
- **Zero CUDA Graph Recaptures**: `OffloadMoeCache` kernels read `active_slots_gpu` directly on device while base addresses never move — scaling smoothly `4K → 32K → 128K → 1M → 4K` with **`0` CUDA Graph recaptures**.
- **Seamless Per-Page Host Spillover &amp; Hysteresis Reclaim**: Once MoE reaches `min_moe_slots` (`>= 2 * E`), additional cold KV pages spill cleanly into pinned Host RAM (`vram_zip ↔ host_zip` hybrid residency); when requests finish, slabs automatically return to `OffloadMoeCache`.
- **Transient Prefill VRAM Borrowing (`borrow_transient_vram`)**: LIFO borrows idle MoE slabs during Layer-First prefill to keep `lf.residual` and `lf.sb` entirely in VRAM (**`0.0 MiB` activation PCIe**), returning slabs atomically in `finally:`.

---

## 4. Single-GPU 4K–1M Long-Context Stack &amp; `HybridRadixCache` Layer-First

- **Source**: [`qsa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/qsa_zip_tiered.py), [`gqa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/gqa_zip_tiered.py), [`tc_pagemax.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/triton/qsa/tc_pagemax.py), [`layer_first_prefill.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/qwen4_exp/layer_first_prefill.py), [`scheduler/prefill.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/scheduler/prefill.py), [`scheduler/cache.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/scheduler/cache.py)
- **Layer-First + `HybridRadixCache`**: Streams each offloaded MoE layer once (`1×` instead of `C×`) even when `--cache-type radix` is active, supporting `start_offset >= 0`, `×64` `mamba_ping_pong` GDN+PLE checkpoint writeback, and fragmented-page QSA guards. Shifts 128K prefill from `88%–95%` PCIe-bound to GPU-compute-bound (`4.62×` FP8, `2.41×` BF16).
- **Overflow-Guarded Tiered `ZipKV` / `ZipIdx`**: Lossless (`1.28×–1.50×`) KV/indexer compression with `ZIP_IS_RAW_SATURATED=2` sentinel (zero silent slot-0 aliasing) and sibling microbatch slab synchronization.
- **Two-Stage Tensor-Core-Exact `PageMax`**: `0 / 2,097,152` selection mismatches at `149.7 TFLOPS` (`7.86×` speedup, `32–64 MiB` scratch).
- **`HybridRadixCache` Decode-Boundary `×64` Snapshotting**: Retains `95%–98.5%` of decoded assistant tokens across multi-turn Agent loops.

---

## 5. Zero-Sync Invalidation &amp; 3-Way Heavy-Tail Sparse Prefill (`T <= 4096`)

- **Source**: [`offload_kernels.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/moe/offload_kernels.py), [`offload_cache.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/moe/offload_cache.py), [`layers/moe.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/layers/moe.py), [`engine/engine.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/engine/engine.py)
- **Zero-Sync Triton `invalidate_prefill_slots`**: Eliminated 48×/40× `cudaStreamSynchronize` host stalls in `_invalidate_prefill_buffer` (which accounted for `80.6%–91.2%` of 2K cold prefill latency).
- **3-Way Concurrent Heavy-Tail Split (`fp8_block` &amp; `zip_bf16_blob`, `17 <= T <= 4096`)**: Overlaps 63-core AVX2 CPU compute for light-tail cold experts (`kMaxMultiTokens=16` group-read cost model + masked `-1 → num_experts` FP8 routing), coalesced `prefill_copy_stream` PCIe H2D for heavy misses, and 1 TB/s HBM D2D for VRAM-resident hits, with a side-effect-free makespan gate.
- **Residency-Aware Hybrid Decode Fetch Ratio**: Uses `auto_frac = 0.16` on low-residency `fp8_block` (cutting UVA over-fetch for `+13.0%` `B=4` decode) and `0.26` on higher-residency `bf16` (preserving LRU warm-up).

---

## 6. Full-Chain Speculative Verify CUDA Graphs (`MTP` &amp; `DFlash2`)

- **Source**: [`gqa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/gqa_zip_tiered.py), [`qsa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/qsa_zip_tiered.py), [`spec/mtp/zip_draft.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/spec/mtp/zip_draft.py), [`models/dflash/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/models/dflash)
- Native `phase="verify"` CUDA Graph capture (`B ∈ [1, 2, 4] × rows = k+1` or `8`) stacked with MTP `extend_graphs`/`chain_graphs` and DFlash2 `_graphs`/`_inject_graphs` (including compile-time `IS_CAUSAL` in `ring_attention`). See [Speculative Decoding Guide](SPECULATIVE_DECODING.md).

---

## 7. Elastic Single-GPU Green Context P/D (`ElasticZipPD` &amp; `GreenPDMoeStager`)

- **Source**: [`green_pd.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/engine/green_pd.py)
- Rebalances SM splits (`80:48` / `64:64`) to avoid the `-42%` to `-46%` 32-SM ALU cliff on fused compressed decode; executes zero-rebuild 3-stream `cudaEvent` handoff in **`1.41 μs`** (`2,436×` vs. `cuGreenCtxCreate`), cutting offloaded MoE P99 TPOT by **`10.3×–19.1×`**.

---

## 8. Multimodal ViT Acceleration, `ZipDet`, `CertLOD-LMHead`, &amp; `SolvePlanner`

- **Vision Encoder (`Qwen3VLVisionModel`)**: [`models/qwen3_vl/vision.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/qwen3_vl/vision.py), [`weight_stream.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/weight_stream.py), [`mm/encoder_cache.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/mm/encoder_cache.py) — `OS-ZipFloat` async double-buffered PCIe streaming (`~823 → ~615 MiB`, `1.33×` lossless), Varlen FlashAttention for multi-image batching (`encode_batch`), `256 MiB` pinned-host LRU `EncoderCache` (`0 B` VRAM), and 62-bit SHA-256 `mm_pad_span` image identity.
- **`ZipDet` 0-ULP Batch-Invariant Dense TC**: [`zipdet.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/zipdet.py) + [`zipdet_cuda.cu`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/zipdet/zipdet_cuda.cu) — active under `ZIPINFER_MODE=deterministic` (`0` differing bits across `M=1..128`, `252–275 TFLOPS` at `M=4096`).
- **`CertLOD-ZipFloat` 248K LM-Head**: [`certlod.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/certlod.py) + [`zipcert_kernels.cu`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/csrc/zipcert/zipcert_kernels.cu) — exact Top-1 progressive pruning (`0` Top-1 errors, A/B verified net positive `+0.406 ms/step` even on slot-constrained `Qwen3.8-FP8`).
- **Hardware Compatibility (`SolvePlanner` &amp; `zipinfer_profile`)**: [`zip_planner.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/zip_planner.py), [`zipinfer_profile.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/zipinfer_profile.py), [`dense_swap.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/dense_swap.py). See [Hardware Compatibility](hardware_compatibility.md).

---

## 9. `MiniMax-H3` Audio-Video DiT Diffusion Stack

- **Source**: [`kernel/csrc/ziph3/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/kernel/csrc/ziph3), [`diffusion/minimax_h3/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/diffusion/minimax_h3), [`scripts/zipinfer_h3.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/zipinfer_h3.py).
- Full multi-precision `ZipScale-FP16` / `ZipMP` / `P6+++ INT8` / `2S-FWHT INT4` + `V3+++`/`V5-Full` Attention + Goldilocks step caching + 2-GPU `ZipPipe-SHM` (`18 GB/s`). See [MiniMax-H3 Audio-Video DiT Guide](DIFFUSION_H3.md).
