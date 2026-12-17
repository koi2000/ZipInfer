# Hardware Compatibility & Auto-Planner

**ZipInfer** is engineered for **1× RTX 4090 (24 GiB)** as its flagship target while automatically adapting to **lower-VRAM GPUs (12–16 GiB)**, **memory-constrained hosts (32–64 GiB RAM)**, and **datacenter GPUs (A100 / H100 / L40S)** via [`zipinfer_profile.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/zipinfer_profile.py), [`zip_planner.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/zip_planner.py), and [`scripts/zipinfer_launch.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/zipinfer_launch.py).

![Low-VRAM (12/16/24 GiB) and Constrained Host-RAM Compatibility](figures/fig9_low_vram_and_ram_compat.png)

---

## 1. Hardware Envelope Matrix

| Hardware Profile | Auto-Selected ZipInfer Strategy | Verified Capability |
| :--- | :--- | :--- |
| **Flagship: 24 GiB RTX 4090 + 128–512 GiB RAM** | `ZIPINFER_MODE=auto`: `UnifiedVMMPool` (2 MiB dynamic KV↔MoE↔Prefill slabs) + `ZipScale-FP16`/`ZipScale-FP8` + Hybrid Zero-Buffer AVX2 (`_MM_HINT_NTA` cold scan) + `HybridRadixCache` Layer-First + Full Verify CUDA Graphs | Serves `Qwen4-35B-A3B` (106 GiB) & `Qwen3.8-Flash-Next` (129 GiB FP8 / 335.3 GiB BF16) up to **1M context** and `B=8` concurrency |
| **Low-VRAM: 16 GiB (RTX 4080 / 4070 TiS) or 12 GiB (RTX 4070)** | Auto-scales compressed Dense resident layers (`10–16L` on 16 GiB, `4L` on 12 GiB); shifts MoE KV spillover to `host_zip` early so GPU expert slots stay above the thrashing floor | `36/36` simulated `12 / 16 GiB` cells pass with **0 OOM**; beats 24 GiB vanilla `FreeToken` on 4K `B=1` across `Qwen3.8-27B`, `Qwen3.6-35B`, and `Qwen4-35B` |
| **Constrained Host RAM: 32–64 GiB RAM** | Enables **Disk PLE** (offloading 38–95 GiB PLE tables to NVMe via `O_DIRECT` pread-pool), selects Compressed-Only `0T` Offload (avoiding dual raw+compressed RAM copies), and gates MoE speculation off at `B >= 4` | Peak host `VmHWM` stays `< 64 GiB` across all three 27B–106B BF16 models (`41.8 / 49.3 / 57.9 GiB` vs. `64.5–90.0 GiB` vanilla) |
| **Zero-Disk Large RAM (`>= 256 GiB`)** | `ZIPINFER_CACHE_DIR=memory` streams 2-Blob `OS-ZipFloat` directly into pinned host RAM with **0 B extra disk writes** | Serves `335.3 GiB` BF16 `Qwen3.8-Flash-Next` in `170.0 GiB` `VmHWM` (`0 B` disk cache) |
| **Datacenter GPUs (A100 / H100 / L40S)** | Auto-routes dense prefill to `ZipMP-4Pipe` (`dualspw_g256`) where native 2× FP16-F16 is absent, while keeping 30% `OS-ZipFloat` VRAM/PCIe savings, `UnifiedVMMPool`, and 1M `ZipKV` | Full drop-in compatibility across SM80 / SM89 / SM90 |

---

## 2. Dynamic CUDA VMM Unified Buffer Pool (`UnifiedVMMPool`)

Previously, single-GPU offloaded inference had to statically partition remaining VRAM between KV cache and MoE expert cache at startup: reserving VRAM for 128K–1M KV starved short-context MoE slot residency, while reserving VRAM for MoE slots caused OOM on long prompts.

**`UnifiedVMMPool`** ([`unified_vmm_pool.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/engine/unified_vmm_pool.py)) eliminates static partitioning using CUDA Driver Virtual Memory Management (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemUnmap` at `2 MiB` physical slab granularity):

```mermaid
flowchart LR
    Pool["Unified Physical VRAM Pool<br/>(2 MiB CUDA VMM Slabs)"]
    Pool -->|"Short ctx: max slots"| MoE["OffloadMoeCache<br/>(Fixed VA, active_slots_gpu)"]
    Pool -->|"Context grows: borrow slabs"| KV["ZipQSA / ZipMHA KV Cache<br/>(Fixed VA, vram_zip ↔ host_zip)"]
    Pool -->|"Layer-First prefill: LIFO borrow"| LF["Transient Prefill Residuals<br/>(lf.residual + lf.sb = 0 MiB Act-PCIe)"]
    MoE -.->|"MoE hits min_moe_slots floor"| Host["Pinned Host KV Spillover<br/>(Up to 1M ctx, 0 OOM)"]
```

- **Zero CUDA Graph Recaptures**: Every bank reserves a fixed contiguous virtual address (VA) range at startup; physical slabs remap underneath while base pointers never change. `OffloadMoeCache` kernels read `active_slots_gpu` from device memory.
- **Hysteresis &amp; Automatic Reclaim**: When long requests complete and RadixCache frees pages, physical slabs automatically return to `OffloadMoeCache`, immediately restoring peak short-context decode speed.
- **Transient Prefill Borrowing**: During Layer-First prefill (`> 8K` tokens), `UnifiedVMMController.borrow_transient_vram()` temporarily lends idle MoE slabs to hold residual activations in VRAM (`0.0 MiB` activation PCIe traffic) and returns them in LIFO order inside `finally:`.
- **Automatic Fallback**: Environments without CUDA VMM support fall back transparently to static allocation.

---

## 3. Preview &amp; Launch with `scripts/zipinfer_launch.py`

You can inspect the exact auto-resolved plan for **any** hardware envelope on a CPU-only machine using `--dry-run`:

```bash
# Preview plan for 16 GiB VRAM + 64 GiB Host RAM serving 106 GiB Qwen4-35B-A3B at 64K, B=4
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --vram-gib 16 --host-ram-gib 64 \
  --ctx 65536 --concurrency 4 --green-pd --dry-run

# Launch directly on local hardware (auto-detects GPU VRAM, SM arch, and Host RAM)
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 1919 \
  --ctx 131072 --concurrency 4
```

### Common Launch Recipes

=== "24 GiB GPU + 64 GiB RAM (Dense 27B)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen3.8-27B \
      --host-ram-gib 64 --ctx 32768 --concurrency 4
    ```
    *Result*: Streaming Compressed Residency keeps `24–30` layers in VRAM `OS-ZipFloat` with `41.8 GiB` peak `VmHWM` (`-48.2 GiB` vs. vanilla FreeToken).

=== "12–16 GiB GPU (MoE 35B / 106 GiB)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen4-35B-A3B \
      --vram-gib 16 --host-ram-gib 64 --ctx 65536 --concurrency 2
    ```
    *Result*: `1,999` GPU MoE slots at 16 GiB (`1,245` at 12 GiB), `57.9 GiB` `VmHWM`, `0 OOM` up to `256K`.

=== "Zero-Disk 335.3 GiB Flash-Next (≥ 256 GiB RAM)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen3.8-Flash-Next \
      --ctx 65536 --concurrency 2 --cache-dir memory
    ```
    *Result*: Stream-encodes 229.7 GiB MoE experts into `170.0 GiB` pinned RAM with `0 B` extra disk writes + Disk PLE (`95.4 GiB` on NVMe).

=== "Strict Deterministic Mode (`ZipDet`)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen4-35B-A3B \
      --ctx 32768 --concurrency 4 --deterministic
    ```
    *Result*: Sets `ZIPINFER_MODE=deterministic` (`ZipDet` 0-ULP batch-invariant dense TC, `--router-batch-invariant`, pure-GPU MoE offload, per-image ViT encode).

---

## 4. Closed-Form `SolvePlanner`

For manual or programmatic inspection, [`freetoken.zip_planner`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/zip_planner.py) exposes the closed-form placement equations (`0.62%–0.66%` MAPE):

- **Sparse QSA models** (e.g., `Qwen3.8-Flash-Next`): Prioritize VRAM for MoE expert slots and spill cold KV pages to `host_zip` early because QSA only touches selected top-$k$ pages per step.
- **Dense GQA models** (e.g., `Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`): Keep active KV pages in `vram_zip` via `UnifiedVMMPool` while preserving the MoE slot floor (`min_moe_slots >= 2 * E`).

See the full verified Phase E1–E4 experimental tables in [Low-VRAM &amp; RAM Report (E1–E4)](EXPERIMENT_PLAN.md).
