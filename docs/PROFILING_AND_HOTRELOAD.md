# Profiling-Driven Optimization &amp; Zero-Restart Hot-Reload

ZipInfer ships three first-class developer workflows designed to make single-GPU kernel and engine iteration fast, scientific, and regression-free:

1. **Unified 6-Scene Closed Macro Bottleneck Profiler** ([`scripts/profile_bottlenecks.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/profile_bottlenecks.py))
2. **Six-Plane Multi-Resource Hardware Profiler** (`nsys` + `ncu` + Roofline + A/B Regression Gate: [`freetoken.profiling`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/profiling/__init__.py), [`scripts/profile_resources.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/profile_resources.py))
3. **Zero-Restart Developer Hot-Reload &amp; Weight Holder** (`ZIPINFER_DEV_HOTRELOAD=1`, [`dev_hotreload.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/dev_hotreload.py), [`weight_holder.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/weight_holder.py), [`scripts/hot_reload_eval.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/hot_reload_eval.py))

---

## 1. Unified 6-Scene Bottleneck Profiling (`scripts/profile_bottlenecks.py`)

Before writing or modifying any kernel, profile the live serving stack across all six canonical workloads to identify the dominant bottleneck among six hardware classes (`PCIe-H2D/D2H`, `CPU-DDR`, `GPU-HBM`, `GPU-Compute`, `VRAM-Slot`, `Host-Sync/Graph`) and compute Amdahl speedup ceilings:

| Scene | Workload | Primary Bottleneck Exposed |
| :--- | :--- | :--- |
| **`S1`** | `4K`, `B=1` Decode | GPU-HBM bandwidth + VRAM slot residency + PCIe/CPU hybrid balance |
| **`S2`** | `4K`, `B=4` Concurrent Decode | Unique-expert fan-out, CPU DDR bandwidth, &amp; L3 cache thrashing |
| **`S3`** | `512 / 2K / 7K` Cold Prefill | Short/medium cold PCIe weight streaming &amp; host-sync stalls |
| **`S4`** | `32K / 128K` Long-Context | Chunk-First vs. Layer-First PCIe, VMM slab borrowing, &amp; `SW_Power_Cap` compute shift |
| **`S5`** | `12K` Multi-Turn Radix + 1×/3× Image ViT | Radix prefix delta latency &amp; Vision Encoder PCIe streaming |
| **`S6`** | Mixed Prefill + Decode Burst | P99 ITL tail-latency isolation &amp; `SLO <= 30 ms` compliance |

### Running a Full 6-Scene Profile

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python \
python scripts/profile_bottlenecks.py \
  --model-path /path/to/Qwen4-35B-A3B \
  --model-tag qwen4_bf16 \
  --mode auto \
  --out /tmp/qwen4_profile.json
```

The profiler collects:
- Per-scene client TTFT, pure overlap-window single-request TPOT, and aggregate tok/s
- Engine MoE telemetry (`hit%`, `miss/L`, `fetch/L`, `cpu/L`), VMM slab switches, Layer-First activations, and CUDA Graph skips
- Background `nvidia-smi` power draw, SM clocks, peak VRAM, GPU utilization, and `SW_Power_Cap` throttling share
- Automated Amdahl bottleneck diagnosis for every scene

---

## 2. Six-Plane Multi-Resource Hardware Profiler (`scripts/profile_resources.py`)

Macro timing alone cannot tell whether a kernel is bound by `BF16->FP32` Tensor Core ceiling (vs. `FP16->FP16` / `FP8` / `INT8` / `2:4 SpINT4`), `FP32/INT32/SFU` CUDA Core sub-pipes, `DRAM / L2 / L1 / Local-Spill` memory hierarchy, Warp Scheduler instruction issue stalls, `PCIe / UVA Sysmem` transfers, or `CPU MoE / Host Sync` GPU idle bubbles.

`freetoken.profiling` implements a closed-loop **Profiling-Driven Optimization Pipeline**:

1. **Hardware Multi-Precision Ceiling Model (`hardware_spec.py`)**: Auto-detects GPU SM architecture, clocks, DRAM/L2/SMEM bandwidth, PCIe Gen/lanes, CPU cores/DDR, and computes exact theoretical ceilings and Roofline ridge points for every Tensor Core precision (`FP16->FP16`, `BF16->FP32`, `FP8->FP16`, `FP8->FP32`, `INT8`, `2:4 SpINT8`, `2:4 SpINT4`, `TF32`) and CUDA Core sub-pipe (`FP32 FMA`, `INT32 ALU`, `FP16x2`, `SFU/XU`).
2. **Stage 1 — Multi-Stream Timeline (`nsys_collector.py`)**: Captures CUDA Graph node launches (`--cuda-graph-trace=node`), Copy Engine H2D/D2H bandwidth, multi-stream compute||copy overlap, micro-kernel (`<8 us`) overhead, sync API stalls, and exact GPU Active Union vs. GPU Idle Bubble%.
3. **Stage 2 — 43-Counter Per-Kernel Attribution (`ncu_collector.py`)**: Auto-targets top-K hotspot kernels (including CUDA Graph nodes via `--graph-profiling node`) and collects all 6 resource planes simultaneously, classifying every kernel into 11 actionable bottleneck types and mapping it to ZipInfer subsystems (`GDN`, `QSA`, `Dense_ZipScale_TC`, `MoE_ZipBF16_GPU`, `MoE_FP8_GPU`, `MoE_PCIe_Copy`, `LMHead_ZipFloat`, `MTP_Spec`, `MegaKernel`).
4. **Stage 3 — Amdahl Playbook &amp; Before/After Regression Gate (`bottleneck_engine.py`)**: Ranks optimizations by end-to-end Amdahl wall-time impact and diffs JSON reports before/after every kernel change.

### Common Commands

```bash
# Inspect exact multi-precision Tensor Core, CUDA Core, Memory & PCIe ceilings for GPU 0
PYTHONPATH=python python scripts/profile_resources.py hw --gpu 0

# Full 2-stage (nsys + ncu) steady-state decode profile of an Engine checkpoint
PYTHONPATH=python python scripts/profile_resources.py full \
  --engine-model /path/to/Qwen4-35B-A3B \
  --workload decode --batch-size 1 --ctx-len 4096 \
  --spec-algo mtp --spec-steps 1 \
  --gpu 0 --out-dir /tmp/zipinfer_prof/qwen4_b1_mtp

# Fast Stage-1 timeline-only capture on large pinned-host MoE checkpoints (70-335 GiB)
PYTHONPATH=python python scripts/profile_resources.py timeline \
  --engine-model /path/to/Qwen3.8-Flash-Next-FP8 \
  --workload decode --batch-size 4 --ctx-len 4096 \
  --spec-algo mtp --spec-steps 1 \
  --gpu 0 --out-dir /tmp/zipinfer_prof/qwen38_b4_mtp

# Zero-OOM Stage-2 NCU 43-counter kernel suite (<2 GiB VRAM, avoids 160 GiB UVA host-save bloat)
PYTHONPATH=python python scripts/profile_resources.py suite \
  --arch qwen38_fp8 --phase all --gpu 0 --out-dir /tmp/zipinfer_prof/ncu_suite_qwen38_fp8

# Fuse full-engine Stage-1 nsys timeline + Stage-2 NCU counters into one 6-plane bottleneck report
PYTHONPATH=python python scripts/profile_resources.py fuse \
  --name qwen38_b4_mtp \
  --nsys-sqlite /tmp/zipinfer_prof/qwen38_b4_mtp/nsys_trace.sqlite \
  --ncu-csv /tmp/zipinfer_prof/ncu_suite_qwen38_fp8/ncu_raw.csv \
  --macro-json /tmp/zipinfer_prof/qwen38_b4_mtp/macro.json \
  --out-dir /tmp/zipinfer_prof/fused_qwen38_b4_mtp

# Before vs. After regression gate after editing a kernel
PYTHONPATH=python python scripts/profile_resources.py compare \
  --baseline /tmp/zipinfer_prof/before/report.json \
  --candidate /tmp/zipinfer_prof/after/report.json
```

---

## 3. Opt-In Zero-Restart Hot-Reload (`ZIPINFER_DEV_HOTRELOAD=1`)

Reloading and re-encoding 106–335 GiB checkpoints after every CUDA edit wastes minutes per iteration. ZipInfer provides a **strictly opt-in** (`default OFF`, **0 overhead in production**) hot-reload plane:

```mermaid
flowchart LR
    Edit["Edit CUDA / Triton / Python Kernel"] --> L0["L0 Isolated Sandbox<br/>Real weights + cuobjdump STACK:0/LOCAL:0<br/>+ compute-sanitizer memcheck 0 err"]
    L0 -->|"PASS"| Sock["Local 0600 Unix Socket<br/>(dev_hotreload.py)"]
    Sock -->|"Recompile versioned .so<br/>Rebind _EXT & selective B=[1,4] Graph"| Smoke["In-Engine E2E Smoke<br/>Greedy Parity + Live TTFT/TPOT"]
    Smoke -->|"Regression / Exception"| Rollback["Atomic Rollback<br/>to Previous Snapshot"]
    Smoke -->|"PASS"| Done["0 Weight Reloads (~1 s!)"]
```

### Key Properties
- **Zero Production Overhead**: Disabled by default (`ZIPINFER_DEV_HOTRELOAD=0`); spawns zero threads and zero sockets in production.
- **Owner-Only Local Control Plane**: Binds a `0600`-permission Unix domain socket locally.
- **Zero Weight Reloads**: Keeps VRAM `OS-ZipFloat` / `CertLOD P0` tensors, pinned-host MoE 2-Blob banks, Dense Swap buffers, and KV pools resident while hot-swapping versioned CUDA extensions (`zipscale_sm89.cu`, `zipcert_kernels.cu`, `gdn_horizon_sm89.cu`, `zip_q38_megakernel.cu`, `zip_kv_qsa.cu`) or reloading Triton/Python modules.
- **Selective Dev Graph Recapture &amp; Atomic Rollback**: Recaptures only dev batch sizes (e.g., `B=[1, 4]`), executes a built-in fixed-prompt greedy parity + TTFT/TPOT smoke check, and atomically rolls back on any mismatch or exception.
- **Crash-Resilient `weight_holder.py` (Phase 2 Daemon)**: Exports VRAM `OS-ZipFloat` / `CertLOD P0` buffers over CUDA VMM/IPC (`cuMemExportToShareableHandle` / `cudaIpcGetMemHandle`) and pinned-host MoE 2-Blob weights in POSIX Shared Memory (`/dev/shm` or `memfd_create`), allowing a worker to recover in `1–2 s` after a `cudaErrorIllegalAddress` crash without reloading weights from disk.

### Example Developer Workflow

```bash
# 1. Start persistent dev server with hot-reload control plane enabled
ZIPINFER_DEV_HOTRELOAD=1 CUDA_VISIBLE_DEVICES=0 \
python -m freetoken --model-path /path/to/Qwen4-35B-A3B --moe-strategy hybrid --moe-cache-auto

# 2. After editing a CUDA/Triton kernel, run L0 gates -> L1 live hot-reload -> E2E smoke check
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python \
python scripts/hot_reload_eval.py --target zipscale_sm89 --socket /tmp/zipinfer_hotreload.sock
```

> **Public Repo Hygiene**: Local ledger files (`*rsi_ledger*.jsonl`), Unix sockets (`*.sock`), and compiled `.so` artifacts are automatically excluded by `.gitignore`.
