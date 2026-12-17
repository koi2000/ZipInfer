# Changelog

All notable releases and verified milestones of **ZipInfer** are documented here.

---

## [v0.2.2] — Unified Profiling-Driven Single-GPU Release (2026-12-17)

### Highlights
- **Unified Zero-Config Runtime (`ZIPINFER_MODE=auto | deterministic | off`)**: Consolidated all verified lossless codecs, SM89 Tensor-Core prefill kernels, dynamic VMM memory management, speculative Verify CUDA Graphs, Vision Encoder acceleration, and Agent optimizations under a single default-on knob with zero fragmented environment variables required.
- **Dynamic CUDA VMM Unified Buffer Pool (`UnifiedVMMPool`)**: Eliminated static KV vs. MoE VRAM partitioning via 2 MiB CUDA Driver VMM slabs with fixed virtual addresses (`0` CUDA Graph recaptures across `4K → 128K → 1M` elastic scaling and seamless per-page Host spillover).
- **Layer-First + `HybridRadixCache` + Zero-Activation-PCIe VRAM Borrowing (`G1`/`G2`)**:
  - Unblocked Layer-First transient prefill under `HybridRadixCache` with `start_offset >= 0` and `×64` GDN+PLE checkpoint writeback.
  - Added LIFO `UnifiedVMMController.borrow_transient_vram()` for Layer-First residual streams (`lf.residual`, `lf.sb`), driving activation PCIe round-trips to **`0.0 MiB`** and shifting 128K prefill from PCIe-bound to GPU-compute-bound:
    - `Qwen3.8-Flash-Next-FP8` 128K TTFT: `67.96 s → 14.70 s` (**`4.62×`**, `7,983 tok/s`, `SW_Power_Cap 0.4% → 64.3%`).
    - `Qwen4-35B-A3B` 128K TTFT: `24.06 s → 9.97 s` (**`2.41×`**, `11,770 tok/s`, `SW_Power_Cap 0.0% → 42.1%`).
- **Zero-Sync Prefill Invalidation & 3-Way Heavy-Tail Sparse Prefill (`G3`/`G4`/`G4b`/`G6b`)**:
  - Replaced `_invalidate_prefill_buffer`'s 48×/40× `cudaStreamSynchronize` host stalls with zero-sync Triton `invalidate_prefill_slots` + recycled VMM slab zeroing (`compute-sanitizer 0 errors`).
  - Extended 3-Way CPU+GPU+Hit-D2D sparse prefill to both `fp8_block` (with masked `-1 → num_experts` routing) and `zip_bf16_blob` up to `T = 4096`, delivering **`12.78×`** faster 12K Radix delta TTFT (`4,396 → 344 ms`) and **`5.03×`** faster 512-token cold prefill on `Qwen3.8-Flash-Next-FP8`.
  - Tuned residency-aware hybrid fetch ratio (`auto_frac=0.16` for `fp8_block`, `+13.0%` on `B=4` decode; kept `0.26` for `bf16`) and added 5995WX 256 MiB L3 non-temporal `_MM_HINT_NTA` prefetching strictly on multi-token (`m >= 3`) cold CPU MoE scans.
- **Full-Chain Speculative Verify CUDA Graphs (`MTP` & `DFlash2`)**:
  - Added native `phase="verify"` CUDA Graph capture to `ZipGQAAttnBackend` and `ZipQSASparseAttnBackend` plus `is_causal` support in `DFlash2` (`ring_attention`), achieving **`0` graph skips** and **`0` errors** across `off/auto/mtp_k1/dflash2`.
  - `Qwen4-35B-A3B + mtp_k1`: **`109.94 tok/s`** (`B=1`, `9.10 ms` TPOT) and **`238.3 agg tok/s`** (`B=4`); `Qwen3.8-Flash-Next-FP8 + dflash2`: **`51.74 tok/s`** at `54.5K` context.
- **FP8 Compute & Vision Encoder Upgrades**:
  - Added `ZipScale-FP8` (`448 / 2^k` exponent-anchored `mma.f16.e4m3.e4m3.f16`, **`391.6 TFLOPS`** L0 verified, `0` overflow, `STACK:0, LOCAL:0`) and FP8 `fp8_tc16_moe_*<M_TILES>` (`M=1` `2.81×`).
  - Added `OS-ZipFloat` async double-buffered PCIe streaming (`1.33×` weight reduction) + Varlen FlashAttention + `256 MiB` pinned-host LRU `EncoderCache` for `Qwen3VLVisionModel`.
- **100% Live Agent + Multimodal + Real CLI Acceptance**:
  - Both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next-FP8` pass **100%** across all 4 suites of `benchmarks/zipinfer/bench_real_agent_eval.py --run-cli`: `12/12` BFCL, `3/3` tamper-proof SWE `pytest`, `8/8` multimodal PNG OCR/cache/batching, and live **Claude Code `2.1.197`** + **Codex CLI `0.171.0`** (`--setting-sources ""` isolation added for Claude Code).
- **Developer Tooling & Documentation Website**:
  - Added unified 6-scene bottleneck profiler (`scripts/profile_bottlenecks.py`), opt-in zero-restart hot-reload control plane (`ZIPINFER_DEV_HOTRELOAD=1`, `python/freetoken/dev_hotreload.py`, `python/freetoken/weight_holder.py`, `scripts/hot_reload_eval.py`), and the **MkDocs Material GitHub Pages documentation site** (`.github/workflows/docs.yml`).

---

## [v0.2.1] — Multi-Precision `MiniMax-H3` DiT, Agent Protocol Hardening, & `ZipDet` (2026-12-16)
- Integrated `MiniMax-H3` (37.8B FL2VA Audio-Video DiT) via zero-invasive `sitecustomize.py` `MetaPathFinder` plugin and single-knob CLI `scripts/zipinfer_h3.py` (`zipscale`, `zipmp`, `ultrafid`, `auto`, `fast`, `turbo`, 2-GPU `ZipPipe-SHM`).
- Hardened Anthropic `/v1/messages` (`message_start` cache usage, `is_error`), OpenAI `/v1/responses` (Codex `custom`/`local_shell`, `reasoning_output_tokens`), and `HybridRadixCache` decode-boundary `×64` snapshotting.
- Verified 0-ULP batch-invariant `ZipDet`, `ZipKV4` overflow sentinel, and `ZipL2` interleaved A/B ablation.

---

## [v0.2.0] — Low-VRAM (12/16 GiB) & Constrained-RAM (64 GiB) Compatibility (2026-12-15)
- Added `SolvePlanner`, `zipinfer_profile.py`, Streaming Compressed Residency, Disk PLE, zero-disk `ZIPINFER_CACHE_DIR=memory`, and `scripts/zipinfer_launch.py`.
- Added offline GPU/CPU lossless converter (`scripts/convert_to_zipfloat.py`) with 0-bit verification.
- Verified Phases E1–E4 (`36/36` simulated 12/16/24 GiB cells with 0 OOM; `<64 GiB` `VmHWM` on 27B/35B/106B BF16; `170 GiB` RAM / `0 B` disk on 335.3 GiB `Qwen3.8-Flash-Next`).

---

## [v0.1.0] — Initial Open-Source Release of ZipInfer
- Initial unified single-GPU lossless stack: `OS-ZipFloat`, Zero-Buffer AVX2 `vpshufb` Host MoE, `ZipScale-FP16`, `ZipMP-4Pipe`, `ZipKV`/`ZipIdx`, TC-exact `PageMax`, and `ElasticZipPD` Green Contexts.
