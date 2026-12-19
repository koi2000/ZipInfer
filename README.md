<div align="center">

# ZipInfer

**Single-GPU high-fidelity compressed LLM inference engine built on [FreeToken](https://github.com/FlashML-org/FreeToken)**

[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0A66C2.svg)](https://koi2000.github.io/ZipInfer/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg)](docs/install.md)

**English** | [简体中文](README_ZH.md) | [Documentation](https://koi2000.github.io/ZipInfer/) | [Benchmarks](docs/BENCHMARKS.md) | [Changelog](CHANGELOG.md)

</div>

**ZipInfer** lets a single RTX 4090 (24 GiB) run 52–335 GiB BF16/FP8 models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3.8-27B`, etc.) across 4K to 1M contexts without 4-bit weight quantization, while also scaling down to 12–16 GiB GPUs and 64 GiB RAM hosts. It preserves numerical accuracy as closely as possible (accelerated prefill compute still introduces minor numerical differences vs. unaccelerated BF16 reference).

<p align="center">
  <img src="docs/figures/fig1_architecture.png" width="90%" alt="ZipInfer Architecture"/>
</p>

## Highlights

- **Dual Final Editions (`offload` Pure-GPU `0T` & `hybrid` AVX2 / No-AVX SSE2·SSE4.2)**: Pure-GPU `0T` pairs lossless cross-layer Lookahead prefetch (`M3-b`) with live-gated `B>=4` Ping-Pong (`M3-c`); `hybrid` auto-calibrates cold-DRAM vs. PCIe bandwidth at startup, uses zero-spill AVX2 or **zero-`SIGILL` SSE2/SSE4.2** vectorized CPU MoE kernels, and drops to a zero-bubble `0T` CUDA Graph fast path on small-miss bursts so non-AVX CPUs never run slower than `offload`.
- **Compact weight & KV encoding (`OS-ZipFloat` / `ZipKV`)**: Cuts VRAM, host RAM, and PCIe traffic by ~28–30% without 4-bit weight quantization, with register-fused AVX2 & SSE2/SSE4.2 decoding for host CPU MoE.
- **Multi-precision Tensor Core prefill**: Unlocks full-rate SM89 FP16-accumulated Tensor Cores (`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`) with per-block exponent scaling to prevent overflow.
- **Dynamic CUDA VMM pool & virtual full-context**: Shares 2 MiB physical slabs across KV cache, MoE slots, and Layer-First prefill residuals with automatic virtual full-context planning and `0` CUDA Graph skips.
- **Full-chain speculative Verify CUDA Graphs**: Native CUDA Graph capture for both `MTP` and `DFlash2` verification (`0` eager fallbacks).
- **Agent & multimodal ready**: OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) APIs, Radix prefix caching with fast sparse delta prefill, host-streamed ViT, and out-of-the-box Claude Code & Codex CLI support.
- **Zero-config default**: Controlled by a single knob (`ZIPINFER_MODE=auto | deterministic | off`).

## Performance Summary (1× RTX 4090 24 GiB)

> **Dual Editions**: **`Final A: Pure-GPU (0T)`** (`--moe-strategy offload`) needs zero CPU compute and fits any host CPU; **`Final B: Hybrid`** (`--moe-strategy hybrid`) automatically adapts to AVX2/AVX-512 and non-AVX SSE2/SSE4.2 CPUs (measured on a 64C Threadripper PRO 5995WX; `0` CUDA Graph skips across all 54 runs). Full dual-baseline tables (`HEAD`, `0T`, `AVX2`, `SSE4.2 60T/16T/8T`, `SSE2 16T/8T`, `MTP k=1`, `DFlash2`, `32K/54.5K`) live in [Benchmarks & Accuracy](docs/BENCHMARKS.md) and [`results/zipinfer_dual_final_matrix_202612.json`](results/zipinfer_dual_final_matrix_202612.json).

| Scenario (`1× RTX 4090`) | Model | Pure-GPU `0T` (`Final A`) | **Hybrid AVX2 (`Final B`)** | No-AVX `SSE4.2 16T / SSE2 8T` |
| :--- | :--- | :--- | :--- | :--- |
| **Pure Decode `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B` (BF16) | `67.9 / 143.0 / 183.6` tok/s | **`86.4 / 239.0 / 392.1`** tok/s | `65.6–69.0 / 171–218 / 288–306` |
| **Speculative `MTP k=1` (`B=1 / B=4`)** | `Qwen4-35B-A3B` (BF16) | `78.2 / 167.8` tok/s | **`114.4 / 311.8`** tok/s (`92.8` @ 54.5K) | `91.4 / 259.1` · `83.8 / 247.7` |
| **Speculative `DFlash2` (`B=1 / B=4`)** | `Qwen4-35B-A3B` (BF16) | `65.2 / 56.0` tok/s | **`147.6 / 269.1`** tok/s (`+50%` vs prev) | `99.2 / 176.8` · `85.0 / 131.0` |
| **Pure Decode `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B-FP8` | `90.9 / 265.9 / 411.0` tok/s | **`96.4 / 289.4 / 489.2`** tok/s | `93.1 / 265.6 / 461.4` · `93.2 / 263.9 / 423.4` |
| **Speculative `MTP / DFlash2` (`B=1 / B=4`)** | `Qwen4-35B-A3B-FP8` | `118.0 / 344.4` · `118.6 / 205.0` | **`128.8 / 374.8`** · **`155.0 / 366.0`** | `122.5–145.7` (`B1`) · `285–388` (`B4`) |
| **Pure Decode `B=1 / B=4 / B=8`** | `Qwen3.8-Flash-Next-FP8` (80B) | `20.3 / 61.8 / 52.0` tok/s | **`44.0 / 143.3 / 159.5`** tok/s | `38.7 / 95.8 / 101.5` · `32.6 / 71.5 / 72.3` |
| **Speculative `MTP / DFlash2` (`B=1 / B=4`)** | `Qwen3.8-Flash-Next-FP8` (80B) | `18.0 / 28.4` · `9.4 / 19.1` | **`55.0 / 164.8`** · **`67.2 / 135.0`** | `41.8–41.9` (`B1`) · `59.6–90.4` (`B4`) |
| **Long Context `54.5K` / `128K` Prefill** | `Qwen4-35B` / `Qwen3.8-FP8` | `4.51 s` / `9.38 s` (`54.5K`) | **`9.97 s / 14.70 s`** (`128K`, up to `1M`) | `0` graph skips, virtual full-ctx |
| **12K Agent Cached Delta TTFT** | `Qwen4-35B` / `Qwen3.8-FP8` | — | **`0.25 s / 0.34 s`** (`10×–13×` vs cold) | — |
| **32K Multi-Req `B=4` (`PLE` Chunked Fix)** | `Qwen3.8-Flash-Next-FP8` (80B) | **`46.12`** tok/s (`75.1%` hit, `0` OOM) | `0` MoE slots lost (`1,793` slots) | `graph_skips = 0`, `96/96` greedy match |

### Accuracy & Verification Gates (248K Full-Vocab + Zero-`SIGILL`)

- **Full 248,320-Vocab Logit Parity vs. `HEAD (91f3f2d)`**:
  - `Qwen4-35B-A3B` (ZipBF16): **`100.0%` Top-1** & **`32/32` (`B1`) / `128/128` (`B4`) exact greedy match**, mean $D_{\text{KL}} = 2.8\times 10^{-4}\text{–}4.6\times 10^{-3}$.
  - `Qwen4-35B-A3B-FP8`: **`100.0%` Top-1**, **`32/32` / `128/128` greedy match**, `32K` `Final A` vs `HEAD` **`KL = 0.0`**.
  - `Qwen3.8-Flash-Next-FP8`: **`100.0%` Top-1 (`B1`)**, `32K` `Final A` **`24/24` (`B1`, `KL = 0.0`) / `96/96` (`B4`, `KL = 7.98e-6`) exact greedy match**.
- **Zero-`SIGILL` Disassembly Audit (`objdump -d`)**: **`0` AVX/AVX2/FMA/AVX-512 instructions** across **252,165 audited instructions** in all `SSE2` / `SSE4.2` non-AVX binaries; **`117 passed, 0 failed`** `pytest` suite.
- **Live Agent E2E (`benchmarks/zipinfer/bench_real_agent_eval.py --run-cli`)**: **100% pass** on both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next-FP8` across BFCL (`12/12`), SWE `pytest` (`3/3`), Multimodal (`8/8`), and real **Claude Code** + **Codex CLI**.

### Reference Testbed & Supported Machine Configurations

| Component | Primary Benchmark Machine | Minimum / Compatible Configurations |
| :--- | :--- | :--- |
| **GPU** | `1× NVIDIA RTX 4090` (`24,564 MiB` GDDR6X, SM89, `450 W` TDP) | `12–16 GiB` NVIDIA GPUs (RTX 3060/4070/4080/5080, SM80–SM120) via `--moe-cache-auto` & `UnifiedVMMPool` |
| **Host CPU** | `AMD Ryzen Threadripper PRO 5995WX` (64C/128T, `256 MiB` L3, AVX2/FMA) | Any x86-64 CPU: `AVX-512` / `AVX2` (auto `hybrid`), legacy `SSE4.2` / `SSE2` (`0 SIGILL`), or low-core CPUs (`--moe-strategy offload` `0T`) |
| **PCIe / Host RAM** | PCIe Gen4 x16 (`~25 GB/s` pinned H2D), `503 GiB` DDR4 ECC | PCIe Gen3/Gen4/Gen5; `>= 64 GiB` Host RAM for 35B models (`>= 128 GiB` for 80B FP8) |
| **Software Stack** | Linux, NVIDIA Driver `580.159.04`, CUDA `13.0 / 13.2`, PyTorch `2.11.0+cu130` | CUDA `12.4+`, Python `3.10–3.12` (see [Hardware Compatibility](docs/hardware_compatibility.md)) |

See [Benchmarks & Accuracy](docs/BENCHMARKS.md) for full tables, vLLM/SGLang comparisons, 248K-vocab KL divergence, and [MiniMax-H3 DiT](docs/DIFFUSION_H3.md).

## Quickstart

Loads standard HuggingFace BF16 or FP8 checkpoints directly (no offline quantization required):

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"

# Auto-configure for your GPU VRAM, host CPU ISA/cores, host RAM, and context length
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --ctx 131072 --concurrency 4

# Final A — Pure-GPU No-CPU edition (0T, works on any CPU, M3-b Lookahead + M3-c Ping-Pong)
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy offload --moe-cache-auto --num-tokens 131072

# Final B — Hybrid edition (auto AVX2 / SSE4.2 / SSE2 + cold-DRAM calibration + MTP k=1)
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
  --speculative-algorithm mtp --speculative-num-steps 1

# Connect coding agents directly to the local server (and verify wire compliance in 5s)
python scripts/check_agent_endpoint.py --base-url http://127.0.0.1:1919
zipinfer launch claude --server http://127.0.0.1:1919
zipinfer launch codex  --server http://127.0.0.1:1919
```

## Documentation

Full searchable docs live at **[https://koi2000.github.io/ZipInfer/](https://koi2000.github.io/ZipInfer/)**:

- [Installation](docs/install.md) & [Quickstart](docs/quickstart.md)
- [Hardware Compatibility (12/16 GiB VRAM & 64 GiB RAM)](docs/hardware_compatibility.md)
- [Agent & Multimodal Integration (Claude Code, Codex, Cline, Aider)](docs/AGENT_INTEGRATION.md)
- [System Architecture](docs/ARCHITECTURE.md) & [Speculative Decoding (MTP / DFlash2)](docs/SPECULATIVE_DECODING.md)
- [Benchmarks & Accuracy](docs/BENCHMARKS.md) & [Reproduction Suite](benchmarks/zipinfer/README.md)
- [Model Conversion (`convert_to_zipfloat.py`)](docs/MODEL_CONVERSION.md), [MiniMax-H3 DiT](docs/DIFFUSION_H3.md), & [Profiling / Hot-Reload](docs/PROFILING_AND_HOTRELOAD.md)
- [CLI Reference](docs/cli.md) & [Environment / Python API](docs/ENV_REFERENCE.md)

## License

Apache License 2.0 ([LICENSE](LICENSE)). Built on [FreeToken](https://github.com/FlashML-org/FreeToken).
