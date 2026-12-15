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
| `bench_h2h_vs_msd_emugemm.py` | Real frontier-weight matrix H2H (`M=4096`, `200×` outliers) and `150,000×` SwiGLU outlier stress comparing `ZipScale-FP16`, `ZipMP-4Pipe`, `Comp-BF16`, `MSD-W8A16`, and lossless 3-pass `MSD-3Slice / EmuGEMM-I`. |
| `bench_green_pd_alu_cliff.py` | 32-SM vs. 48-SM vs. 64-SM effective compressed-decode bandwidth probe across `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, and `Qwen3.8-Flash-Next`. |
| `bench_green_pd_dense27b.py` | `Qwen3.8-27B` 16L dense compute stack S1–S5 comparison against `Seq`, `Sarathi Chunked`, `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, `Elastic MSD-3Slice`, `Elastic ZipMP-4Pipe`, `Elastic Adaptive`, and `ElasticZipScale-PD`, plus `cuGreenCtxCreate` vs. 3-stream `cudaEvent` handoff microbenchmark. |
| `bench_green_pd_moe.py` | Full unmodified 40L offloaded MoE S1–S5 comparison on `Qwen3.6-35B-A3B` (67 GiB) and `Qwen4-35B-A3B` (106 GiB) across all 8 serving regimes. |
| `bench_sota_e2e.py` | Matched-protocol single-GPU E2E serving across concurrency (`B=1..8`), context length (`4K–64K`), and Draft OFF vs. MTP/DFlash2 against upstream `FreeToken`, `vLLM v0.34.0`, and `SGLang v0.5.23`. |
| `eval_accuracy_suite.py` | Standard dataset accuracy (`WikiText-2` PPL + exact 248K-vocab $D_{\text{KL}}$ + Top-1 agreement, `GPQA-Diamond`, `MMLU-Pro`, generative `GSM8K` CoT) across `BF16`, `ZipScale`, `MSD-W8A16`, `ZipMP-4Pipe`, official `FP8`, and official `NVFP4`. |
| `bench_low_vram_and_ram_compat.py` | Low-VRAM (`12 / 16 / 24 GiB`) & Constrained Host-RAM (`64 GiB`, exact `VmHWM`) compatibility benchmark comparing `ZipInfer` vs. unmodified `FreeToken` across `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, and `Qwen4-35B-A3B` up to `256K`. |
| `bench_unified_synergy.py` | Full-stack single-GPU synergy & zero-disk constrained-RAM verification (`Qwen3.8-27B` + MTP on 16/24 GiB, `Qwen4-35B-A3B` Zero-Buffer AVX2 Hybrid 40T up to `B=8` / `256K`, and `335.3 GiB` `Qwen3.8-Flash-Next` in `170 GiB` RAM / `0 B` disk). |
| `bench_ablation_zipl2_zipdet.py` | Reproducible `M=4096` `zipmp_linear_from_zf` prefill ablation (`bf16` vs `zipscale` vs `zipdet` vs dense `exact`, verifying `zipdet_calls` and `0` differing bits) plus `20`-round interleaved A/B `ZipL2` micro-ablation on realistic `1,500 MiB` FP32 GDN recurrent state geometry. |
| `plot_low_vram_and_ram_compat.py` | Generates `docs/figures/fig9_low_vram_and_ram_compat.png` directly from verified `RESULTS_DIR` JSON files. |

---

## Example Commands

```bash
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
