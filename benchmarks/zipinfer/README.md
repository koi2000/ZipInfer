# ZipInfer Benchmark & Accuracy Reproduction Suite

All scripts in this directory are parameterized via environment variables so they run cleanly on any machine with zero hardcoded paths:

```bash
export MODEL_ROOT="/path/to/your/hf_models"                         # Directory containing HF BF16/FP8 checkpoints
export RESULTS_DIR="$(pwd)/results"                                 # Output directory for JSON results
export FREETOKEN_Q38_ZIP_BF16_CACHE_DIR="~/.cache/freetoken/zf_bf16_cache"
```

> **Contention-free measurement protocol**: Run all scripts on a dedicated GPU (`CUDA_VISIBLE_DEVICES=0`) with sibling GPUs idle so host PCIe 4.0 DMA and DRAM bandwidth are uncontended.

---

## Script Catalog

| Script | Description |
| :--- | :--- |
| `../../scripts/profile_bottlenecks.py` | **Unified 6-Scene Closed Bottleneck Profiler (`S1`–`S6`)**: Measures `4K B=1`, `4K B=4`, `512/2K/7K` cold prefill, `32K/128K` long-context, `12K` Radix + 1×/3× ViT, and Mixed P+D burst with MoE cache telemetry, VMM slab counters, `SW_Power_Cap` monitoring, and automated Amdahl bottleneck diagnosis. |
| `bench_real_agent_eval.py` | **Flagship Anti-Cheat Real Agent + Multimodal + Live CLI Suite** (live HTTP/SSE with Vision ON, scrubbed env, full process-tree `VmHWM` + peak VRAM + `git_head`): **S1** 12 BFCL structured tool-calling tasks over a 12.7K realistic system+16-tool prefix, **S2** 3 interactive sandboxed SWE `pytest` repos over `/v1/messages`, **S3** 8 multimodal PNG vision/radix/LRU/3-image ViT-batch/anti-alias/tool-image tests, and **S4** live `Claude Code` (`--setting-sources ""` isolated) & `Codex CLI` E2E acceptance. |
| `bench_phase1_phase2_e2e.py` | **Speculative Verify CUDA Graph &amp; Unified CUDA VMM E2E Suite**: Phase 1 compares non-MTP vs. MTP Verify CUDA Graph across `B=1/2/4`; Phase 2 steps a single persistent 1M-capable server `4K → 32K → 128K → 256K → 512K → 4K` with zero restarts and zero CUDA Graph recaptures. |
| `bench_agent_workloads.py` | **Offline Micro-Benchmark Suite** (`ZIPINFER_MODE=auto\|deterministic\|off`, scrubbed legacy `FREETOKEN_*` env, `--enable-vision`, `--reset-cache`): **W1** 8-turn `4K→5.8K`, **W2** `B=4` subagent fan-out, and **W3** `16K` ingestion on `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`. |
| `bench_h2h_vs_msd_emugemm.py` | Real frontier-weight matrix H2H (`M=4096`, `200×` outliers) and `150,000×` SwiGLU outlier stress comparing `ZipScale-FP16`, `ZipMP-4Pipe`, `Comp-BF16`, `MSD-W8A16`, and lossless 3-pass `MSD-3Slice / EmuGEMM-I`. |
| `bench_green_pd_alu_cliff.py` | 32-SM vs. 48-SM vs. 64-SM effective compressed-decode bandwidth probe across `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, and `Qwen3.8-Flash-Next`. |
| `bench_green_pd_dense27b.py` | `Qwen3.8-27B` 16L dense compute stack S1–S5 comparison against `Seq`, `Sarathi Chunked`, `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, `Elastic MSD-3Slice`, `Elastic ZipMP-4Pipe`, `Elastic Adaptive`, and `ElasticZipScale-PD`, plus `cuGreenCtxCreate` vs. 3-stream `cudaEvent` handoff microbenchmark. |
| `bench_green_pd_moe.py` | Full unmodified 40L offloaded MoE S1–S5 comparison on `Qwen3.6-35B-A3B` (67 GiB) and `Qwen4-35B-A3B` (106 GiB) across all 8 serving regimes. |
| `bench_sota_e2e.py` | Matched-protocol single-GPU E2E serving across concurrency (`B=1..8`), context length (`4K–64K`), and Draft OFF vs. MTP/DFlash2 against upstream `FreeToken`, `vLLM v0.34.0`, and `SGLang v0.5.23`. |
| `eval_accuracy_suite.py` | Standard dataset accuracy (`WikiText-2` PPL + exact 248K-vocab $D_{\text{KL}}$ + Top-1 agreement, `GPQA-Diamond`, `MMLU-Pro`, generative `GSM8K` CoT) across `BF16`, `ZipScale`, `MSD-W8A16`, `ZipMP-4Pipe`, official `FP8`, and official `NVFP4`. |
| `bench_low_vram_and_ram_compat.py` | Low-VRAM (`12 / 16 / 24 GiB`) & Constrained Host-RAM (`64 GiB`, exact `VmHWM`) compatibility benchmark comparing `ZipInfer` vs. unmodified `FreeToken` across `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, and `Qwen4-35B-A3B` up to `256K`. |
| `bench_unified_synergy.py` | Full-stack single-GPU synergy & zero-disk constrained-RAM verification (`Qwen3.8-27B` + MTP on 16/24 GiB, `Qwen4-35B-A3B` & `Qwen3.6-35B-A3B` Zero-Buffer AVX2 Hybrid 40T up to `B=8` / `256K`, `Qwen4-35B-FP8` + `MTP k=3` up to `B=8` / `64K`, and `335.3 GiB` `Qwen3.8-Flash-Next` in `170 GiB` RAM / `0 B` disk). |
| `bench_ablation_zipl2_zipdet.py` | Reproducible `M=4096` `zipmp_linear_from_zf` prefill ablation (`bf16` vs `zipscale` vs `zipdet` vs dense `exact`, verifying `zipdet_calls` and `0` differing bits) plus `20`-round interleaved A/B `ZipL2` micro-ablation on realistic `1,500 MiB` FP32 GDN recurrent state geometry. |
| `bench_gsm8k_frontier.py` | Reproducible 64-problem `openai/gsm8k` generative CoT (`T=0.0`, `bs=8`, non-thinking chat template) accuracy & BF16-agreement benchmark across `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next`. |
| `bench_multiturn_radix_scaling.py` | Long-context multi-turn Agent `hybrid_radix` prefix cache scaling benchmark (`4K` / `16K` / `32K`) measuring Turn-1 vs Turn-2 `prompt_ms` (TTFT), `cached_tokens`, `ttft_speedup_x`, and exact needle recall across all 4 flagship VLMs. |
| `bench_deterministic_e2e.py` | Multi-architecture end-to-end `--deterministic` repeatability benchmark (`T=0.0, top_k=1`, `3× B=1` + concurrent `B=4`) across Dense `Qwen3.8-27B`, `Qwen3.6-35B-A3B` (`ZipMHAKVCache`), and `Qwen4-35B-A3B` (`ZipQSAKVCache`). |
| `plot_low_vram_and_ram_compat.py` | Generates `docs/figures/fig9_low_vram_and_ram_compat.png` directly from verified `RESULTS_DIR` JSON files. |

---

## Example Commands

```bash
# 0. Flagship Production Agent Serving Suite (W1 Multi-Turn, W2 B=4 Subagent Fan-Out, W3 16K)
#    Zero manual per-kernel flags required (default ZIPINFER_MODE=auto; compare against --mode off)
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_agent_workloads.py \
    --model "$MODEL_ROOT/Qwen4-35B-A3B" --mode auto --out "$RESULTS_DIR/zipinfer_agent_qwen4_35b_auto.json"
CUDA_VISIBLE_DEVICES=0 ZIPINFER_CACHE_DIR=memory python benchmarks/zipinfer/bench_agent_workloads.py \
    --model "$MODEL_ROOT/Qwen3.8-Flash-Next" --mode auto --out "$RESULTS_DIR/zipinfer_agent_qwen38_flash_next_auto.json"

# 1. Frontier matrix H2H & 150,000x outlier stress
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_h2h_vs_msd_emugemm.py

# 2. Universal 32-SM ALU cliff across 4 frontier models
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_green_pd_alu_cliff.py

# 3. Dense 27B Green Context P/D vs. latest 2025-2026 systems
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_green_pd_dense27b.py

# 4. Full 40L offloaded MoE Green Context P/D (Qwen3.6-35B & Qwen4-35B)
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_green_pd_moe.py --model qwen36_35b
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_green_pd_moe.py --model qwen4_35b

# 5. End-to-end serving vs. vLLM / SGLang / Upstream FreeToken
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_sota_e2e.py --model qwen38_27b --engines ours_zipscale
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_sota_e2e.py --model qwen4_35b --engines ours_zipscale
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/bench_sota_e2e.py --model qwen38_flash_next --engines ours_zipscale

# 6. Standard dataset accuracy & full-vocab KL verification
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/eval_accuracy_suite.py --model qwen38_27b
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/eval_accuracy_suite.py --model qwen36_35b
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/eval_accuracy_suite.py --model qwen4_35b
```
