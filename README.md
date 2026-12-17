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

- **Compact weight & KV encoding (`OS-ZipFloat` / `ZipKV`)**: Cuts VRAM, host RAM, and PCIe traffic by ~28–30% without 4-bit weight quantization, with register-fused AVX2 decoding for host CPU MoE.
- **Multi-precision Tensor Core prefill**: Unlocks full-rate SM89 FP16-accumulated Tensor Cores (`ZipScale-FP16` / `ZipScale-FP8` / `ZipMP-4Pipe`) with per-block exponent scaling to prevent overflow.
- **Dynamic CUDA VMM pool & single-pass long context**: Shares 2 MiB physical slabs across KV cache, MoE slots, and Layer-First prefill residuals with zero CUDA Graph recaptures, avoiding repeated weight loads over PCIe.
- **Full-chain speculative Verify CUDA Graphs**: Native CUDA Graph capture for both `MTP` and `DFlash2` verification (`0` eager fallbacks).
- **Agent & multimodal ready**: OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) APIs, Radix prefix caching with fast sparse delta prefill, host-streamed ViT, and out-of-the-box Claude Code & Codex CLI support.
- **Zero-config default**: Controlled by a single knob (`ZIPINFER_MODE=auto | deterministic | off`).

## Performance vs. FreeToken (1× RTX 4090 24 GiB)

> **Mode note**: `hybrid` runs hot experts on GPU and cold misses on the host multi-core CPU (measured with a 64-core Threadripper CPU; speed scales with CPU cores and DRAM bandwidth). On standard desktop CPUs, use pure GPU offload (`0T`), shown separately below. Generation throughput is pure decode speed.

| Scenario | Model | FreeToken (`off`) | **ZipInfer (`auto`)** |
| :--- | :--- | :--- | :--- |
| **`hybrid` · Single stream (`B=1`)** | `Qwen4-35B-A3B` (106G BF16) | 56.6 tok/s | **87.2 tok/s** (`109.9` w/ MTP) |
| **`hybrid` · 4 concurrent (`B=4` agg)** | `Qwen4-35B-A3B` (106G BF16) | 103.7 tok/s *(3-req cap)* | **220.2 tok/s** (`238.3` w/ MTP) |
| **`hybrid` · Single / 4-conc (`B=1 / B=4`)** | `Qwen3.8-Flash-Next-FP8` (129G) | 37.9 / 77.9 tok/s *(3-req)* | **46.4 / 112–134 tok/s** (`49.6` MTP) |
| **`hybrid` · 12K Agent cached delta TTFT** | `Qwen4-35B` / `Qwen3.8-FP8` | 2.59 s / 4.40 s | **0.25 s / 0.34 s** |
| **`hybrid` · 128K long-context prefill** | `Qwen4-35B` / `Qwen3.8-FP8` | 24.1 s / 68.0 s *(chunked)* | **9.97 s / 14.70 s** *(up to 1M ctx)* |
| **Pure GPU `0T` · `B=1 / B=4 / B=8`** | `Qwen4-35B-A3B` (106G BF16) | 18.2 / 46.4 / 47.3 tok/s | **19.6** (`36.1` MTP) / **71.0 / 118.6 tok/s** |
| **Pure GPU `0T` · 64K prefill** | `Qwen4-35B-A3B` (106G BF16) | 42.1 s | **11.8 s** |
| **Dense swap · 4K TTFT / Host RAM** | `Qwen3.8-27B` (52G BF16) | 2.74 s / 90.0 GiB | **1.35 s / 41.8 GiB** (`14.9` tok/s `B=4` MTP) |
| **12–16 GiB VRAM cap / 64 GiB RAM** | `Qwen4-35B-A3B` (106G BF16) | OOM on startup | **0 OOM** (`57.9 GiB` RAM, `35.9–57.3` `B=4`) |

Live Agent E2E (`benchmarks/zipinfer/bench_real_agent_eval.py --run-cli`): **100% pass** on both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next-FP8` across BFCL (`12/12`), SWE `pytest` (`3/3`), Multimodal (`8/8`), and real **Claude Code** + **Codex CLI**. See [Benchmarks & Accuracy](docs/BENCHMARKS.md) for full tables, vLLM/SGLang comparisons, 248K-vocab KL divergence, and [MiniMax-H3 DiT](docs/DIFFUSION_H3.md).

## Quickstart

Loads standard HuggingFace BF16 or FP8 checkpoints directly (no offline quantization required):

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"

# Auto-configure for your GPU VRAM, host RAM, context length, and concurrency
python scripts/zipinfer_launch.py \
  --model /path/to/Qwen4-35B-A3B \
  --ctx 131072 --concurrency 4

# Optional: enable MTP speculative decoding with full Verify CUDA Graph
python -m freetoken \
  --model-path /path/to/Qwen4-35B-A3B \
  --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
  --speculative-algorithm mtp --speculative-num-steps 1

# Connect coding agents directly to the local server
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
