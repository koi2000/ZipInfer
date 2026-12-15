# ZipInfer GPU Experiment Plan (Pending GPU Authorization)

> **Status**: **PREPARED — NOT YET EXECUTED** (GPU 0 & GPU 1 strictly idle at `0 MiB / 0%`).
> Execution starts ONLY when explicitly approved. All runs will execute **strictly single-GPU contention-free** (`CUDA_VISIBLE_DEVICES=0`, sibling GPU idle) to guarantee clean PCIe 4.0 DMA and host DRAM timing.

---

## Objectives

Validate **ZipInfer** as a complete, drop-in, lossless single-GPU inference engine competing head-on with **FreeToken**, **vLLM**, and **SGLang** across **four critical dimensions**:
1. **Low-VRAM Compatibility (12 GiB & 16 GiB vs. 24 GiB)** — Prove zero-OOM graceful degradation across contexts (`4K–256K`) and concurrencies (`B=1..8`) where baseline engines crash with `OOM_BUDGET`.
2. **Constrained Host-RAM Compatibility (32 GiB / 64 GiB / 128 GiB)** — Prove bounded RSS, Disk PLE + compressed-only 0T offload stability, and zero OS `SIGKILL` under tight host memory budgets.
3. **Full Unified Single-GPU `Zip*` Stack Synergy (`4K–1M × B=1..8`)** — Measure the end-to-end combined speedup of running `OS-ZipFloat` + `ZipScale-FP16`/`ZipMP-4Pipe` + `ZipKV`/`PageMax`/`Layer-First`/`ZipAct` + `ElasticZipPD` + concurrency-gated `MTP`/`DFlash2` together on `1× RTX 4090` vs. upstream `FreeToken`.
4. **Offline Converter GPU End-to-End Parity** — Verify `scripts/convert_to_zipfloat.py --backend cuda --verify` produces byte-identical MoE 2-Blob caches and Dense `.zf.safetensors` archives against the runtime CUDA kernels.

---

## Phase E1: Low-VRAM Compatibility Matrix (Simulated 12 GiB & 16 GiB vs. 24 GiB on RTX 4090)

**Methodology**: Use exact VRAM budget capping (`--mem-ratio 0.50` ≈ 12 GiB usable / `0.425` ≈ 10.2 GiB usable; `--mem-ratio 0.67` ≈ 16 GiB card @ 85% = 13.6 GiB usable; `--mem-ratio 0.85` ≈ 24 GiB RTX 4090 = 20.4 GiB usable) alongside `scripts/zipinfer_launch.py` auto-resolved settings.

| Test ID | Model | Simulated VRAM Tier | Contexts × Concurrency | Baseline (`FreeToken` BF16) | **ZipInfer Auto-Plan** | Key Metrics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E1-1** | `Qwen3.8-27B` (52 GiB Dense) | 12 GiB / 16 GiB / 24 GiB | `{4K, 16K, 32K} × {B=1, 2, 4}` | Swap54 / Swap48 / Swap44 (expected OOM @ 12G/16G `B>=2` or `32K`) | Streaming Compressed Residency (`10L / 16L / 24L` res) + `ZipScale-FP16` + Compressed Async Swap + MTP | Peak VRAM, Max KV Tokens, TTFT, Decode tok/s, Greedy SHA-256 parity |
| **E1-2** | `Qwen3.6-35B-A3B` (67 GiB MoE) | 12 GiB / 16 GiB / 24 GiB | `{4K, 16K, 64K} × {B=1, 4, 8}` | Raw BF16 Offload/Hybrid | `OS-ZipFloat` 2-Blob + `SolvePlanner` (`vram_zip` ↔ `host_zip`) + Layer-First | GPU MoE Slots, OOM avoidance, TTFT, Aggregate Decode tok/s, SHA-256 |
| **E1-3** | `Qwen4-35B-A3B` (106 GiB MoE) | 12 GiB / 16 GiB / 24 GiB | `{4K, 64K, 256K} × {B=1, 4, 8}` | Raw BF16 + Disk PLE | `OS-ZipFloat` 2-Blob + `ZipKV` (`host_zip` at tight VRAM) + `TC PageMax` + `ZipScale-FP16` | GPU MoE Slots (`>2,000` @ 16G), TTFT, Decode tok/s, SHA-256 |

- **Estimated Runtime**: ~45–60 min (single GPU, sequential).

---

## Phase E2: Constrained Host-RAM Compatibility Matrix (32 GiB / 64 GiB / 128 GiB)

**Methodology**: Measure exact peak process RSS (`/proc/<pid>/status` `VmHWM`), pinned memory bytes, and wall-clock load time under `zipinfer_launch.py --host-ram-gib {32, 64, 128}` (optionally enforced via Linux cgroup v2 `MemoryHigh`/`MemoryMax` if available, or monitored strictly against target ceilings).

| Test ID | Model | Target Host RAM Budget | ZipInfer Compatibility Mode | Baseline Failure Mode | Success Criteria |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **E2-1** | `Qwen3.8-27B` (52 GiB Dense) | **48 GiB / 64 GiB** | Zero-peak `Streaming Compressed Residency` (`~37 GiB` total compressed) + incremental shard free | Standard BF16 load spikes `>60 GiB` RAM + `>24 GiB` VRAM | Peak Host RSS `< 42 GiB`, Peak VRAM `< 20.4 GiB`, 0 OOM, identical SHA-256 |
| **E2-2** | `Qwen4-35B-A3B` (106 GiB MoE) | **64 GiB** | Compressed-only 0T Offload (`~46 GiB` 2-Blob `OS-ZipFloat`) + **Disk PLE** (`38 GiB` PLE stays on NVMe) | Uncompressed BF16 + PLE requires `>110 GiB` RAM (`SIGKILL -9`) | Peak Host RSS `< 58 GiB`, stable 4K–256K serving, 100% bit-exact parity |
| **E2-3** | `Qwen3.8-Flash-Next` (336 GiB MoE) | **192 GiB** | Compressed-only 0T Offload (`161.2 GiB` 2-Blob) + **Disk PLE** (`95 GiB` PLE on NVMe, 0 pinned raw copy) | Uncompressed BF16 requires `>340 GiB` RAM | Peak Host RSS `< 180 GiB`, 4K–64K stable serving |

- **Estimated Runtime**: ~30–40 min.

---

## Phase E3: Full Unified `ZipInfer` Single-GPU Synergy Matrix (`4K–1M × B=1..8`)

Validate that turning on **ALL** `ZipInfer` single-GPU optimizations simultaneously (`OS-ZipFloat` + `ZipScale-FP16`/`ZipMP-4Pipe` + `ZipKV`/`PageMax`/`Layer-First`/`ZipAct` + `ElasticZipPD` + concurrency-gated `MTP`/`DFlash2`) has **zero feature interaction conflicts** and delivers maximum end-to-end throughput vs. upstream `FreeToken`:

| Test ID | Model | Context Sweep | Concurrency Sweep | Enabled Unified Stack |
| :--- | :--- | :--- | :--- | :--- |
| **E3-1** | `Qwen3.8-27B` (52 GiB Dense) | `4K, 16K, 32K, 64K` | `B = 1, 2, 4, 8` | Streaming Residency + `ZipScale-FP16` / `Adaptive` + Compressed Async Swap + Eager MTP + `ElasticZipPD` |
| **E3-2** | `Qwen4-35B-A3B` (106 GiB BF16 MoE) | `4K, 64K, 256K, 1M` | `B = 1, 2, 4, 8` | `OS-ZipFloat` 2-Blob + `ZipScale-FP16` + `ZipKV`/`PageMax`/`Layer-First`/`ZipAct` + `SolvePlanner` + Hybrid AVX2 + `MTP` (`B<=2`) |
| **E3-3** | `Qwen3.6-35B-A3B` (67 GiB BF16 MoE) | `4K, 16K, 64K, 256K` | `B = 1, 2, 4, 8` | `OS-ZipFloat` 2-Blob + `ZipScale`/`ZipMP` + `ZipGQAKVCache` + Layer-First + `ElasticZipPD` (`B=4` P+D) |
| **E3-4** | `Qwen3.8-Flash-Next` (336 GiB BF16 MoE) | `4K, 32K, 64K, 256K, 1M` | `B = 1, 2, 4` | `OS-ZipFloat` 2-Blob + `ZipKV`/`PageMax`/`Layer-First` + Disk PLE + `DFlash2` (`B<=2`) |

- **Estimated Runtime**: ~75–90 min total (executed strictly sequentially on GPU 0).

---

## Phase E4: Offline Conversion Script GPU End-to-End Parity Verification

| Test ID | Command | Verification Target |
| :--- | :--- | :--- |
| **E4-1** | `python scripts/convert_to_zipfloat.py --model $MODEL_ROOT/Qwen4-35B-A3B --mode moe --layers 0-1 --backend cuda --verify` | Assert 0 bit mismatches between CUDA-encoded 2-Blob `.bin` files and CPU independent decoder, and confirm direct load by `zip_bf16_moe_q38.py`. |
| **E4-2** | `python scripts/convert_to_zipfloat.py --model $MODEL_ROOT/Qwen3.8-27B --output /tmp/q27_zf --mode dense --backend cuda --verify` + `--decompress --verify` | Confirm ~1.39× lossless size reduction on real 52 GiB checkpoint and exact SHA-256 match of restored `.safetensors`. |
| **E4-3** | `FREETOKEN_ZIPMP=0` invariance check | Assert `zipmp_enabled() == False` and zero runtime overhead when all opt-in flags are OFF. |

- **Estimated Runtime**: ~10 min.

---

## Execution Protocol & Deliverables Once Approved

1. Run Phases **E4 → E1 → E2 → E3** sequentially on **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`, GPU 1 idle).
2. Save all structured JSON outputs under `results/` (`low_vram_compat_*.json`, `constrained_ram_*.json`, `unified_synergy_*.json`).
3. Update `README.md` and `README_ZH.md` with the new verified Low-VRAM (`12 / 16 GiB`) and Constrained-RAM (`32 / 64 GiB`) performance tables, generate comparison charts in `docs/figures/`, and push the updated release commit to `github.com/koi2000/ZipInfer`.
