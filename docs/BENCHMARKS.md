# Benchmarks, Bottleneck-Shifting Re-Profile &amp; Accuracy Hub

All measurements below were collected on **1× NVIDIA RTX 4090 (24 GiB GDDR6X, SM89, 128 SMs, 450 W TDP)** over PCIe 4.0 x16 (CUDA 13.0–13.2) in **strictly serial, contention-free single-instance runs** on frontier **27B–335.3 GiB** models.

---

## 1. Profiling-Driven 6-Scene Bottleneck Shifting (`S1`–`S6`, `ZIPINFER_MODE=auto`)

Reproduced via [`scripts/profile_bottlenecks.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/profile_bottlenecks.py) comparing pre-Wave-1 `auto` baseline against the unified Wave 1–3 release (`G1` Layer-First under `HybridRadixCache` + `G2` `UnifiedVMM` transient VRAM residuals + `G3` zero-sync Triton invalidation + `G4` 3-Way heavy-tail sparse prefill `T<=4096` + `G4b` FP8 `auto_frac=0.16` + `G6b` 5995WX L3 `_MM_HINT_NTA`).

### (a) `Qwen3.8-Flash-Next-FP8` (48L, 512E FP8 MoE + BF16 Dense/GDN/QSA, 2,360 init GPU slots)

| Scene | Metric | Pre-Wave Baseline | **Final Release (`auto`)** | Speedup | Measured Bottleneck Shift |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`S1` 4K `B=1`** | TTFT / Decode TPOT | `5,287.6 ms` / `23.823 ms` (`41.98 t/s`) | **`2,214.8 ms` / `22.925 ms` (`43.62 t/s`)** | **`2.39×`** / **`+3.9%`** | `fast_index_copy_multi` `46.5%` wall → `auto_frac=0.16` (`1.01 → 0.59 fetch/L`) |
| **`S2` 4K `B=4`** | avgTTFT / TPOT (agg) | `6,411.4 ms` / `33.666 ms` (`118.8 t/s`) | **`4,348.6 ms` / `29.803 ms` (`134.2 t/s`)** | **`1.47×`** / **`+13.0%`** | `fast_index_copy_multi` `66.8%` wall → `0.16` + L3 `_MM_HINT_NTA` |
| **`S3` Cold PF** | `512` / `2K` / `7K` TTFT | `4,421` / `4,424` / `4,500 ms` | **`879.0` / `1,474.2` / `4,472.2 ms`** | **`5.03×` / `3.00×` / `1.01×`** | `S3_2K` `91.2%` `cudaStreamSynchronize` + full PCIe sweep → 0-sync + 3-Way split |
| **`S4` 32K Ctx** | TTFT (`tok/s`) / TPOT | `17.98 s` (`1,551 t/s`) / `23.94 ms` | **`4.88 s` (`5,718 t/s`) / `23.29 ms`** | **`3.69×`** / **`+2.8%`** | `SW_Power_Cap 0.0% (153W) → 27.3% (288W)`, `graph_recapture = 0` |
| **`S4` 128K Ctx** | TTFT (`tok/s`) / TPOT | `67.96 s` (`1,726 t/s`) / `24.48 ms` | **`14.70 s` (`7,983 t/s`) / `24.47 ms`** | **`4.62×`** / parity | **`88.1%` PCIe-H2D (`0.4%` TDP, 161W) → GPU-Compute (`64.3%` TDP, 376W), `act_pcie = 0.0 MiB`** |
| **`S5` Agent+MM** | `12K` cold / delta (`99.6%` hit) | `9,075.3 ms` / `4,396.3 ms` | **`4,616.6 ms` / `344.1 ms`** | **`1.97×`** / **`12.78×`** | 12K Radix delta hits `13.42×` vs. cold; `1img` **`3.63×`** (`1,224 ms`), `3img` **`2.33×`** (`1,987 ms`) |
| **`S6` Mixed P+D** | Burst P99 ITL / base P50 | `4,541.3 ms` / — | **`2,124.9 ms` / `21.49 ms`** | **`2.14×`** | Burst 3.8K prefill stall halved |

### (b) `Qwen4-35B-A3B` (40L, 256E Full BF16 `OS-ZipFloat` MoE + GDN/GQA, 3,419 init GPU slots)

| Scene | Metric | Pre-Wave Baseline | **Final Release (`auto`)** | Speedup | Measured Bottleneck Shift |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`S1` 4K `B=1`** | TTFT / Decode TPOT | `2,053.1 ms` / `14.452 ms` (`69.20 t/s`) | **`1,317.3 ms` / `14.211 ms` (`70.37 t/s`)** | **`1.56×`** / **`+1.7%`** | Keeps `auto_frac=0.26` (`hit 63.23%`), zero regression |
| **`S2` 4K `B=4`** | avgTTFT / TPOT (agg) | `2,526.5 ms` / `17.931 ms` (`223.1 t/s`) | **`1,737.5 ms` / `17.719 ms` (`225.8 t/s`)** | **`1.45×`** / **`+1.2%`** | `hit 85.73%`, L3 `_MM_HINT_NTA` cold-scan protection |
| **`S3` Cold PF** | `512` / `2K` / `7K` TTFT | `403.5` / `1,415.4` / `1,478.0 ms` | **`391.3` / `665.6` / `1,468.0 ms`** | **`1.03×` / `2.13×` / `1.01×`** | `S3_2K` `80.6%` `cudaStreamSynchronize` → 0-sync + 3-Way split up to `4K` |
| **`S4` 32K Ctx** | TTFT (`tok/s`) / TPOT | `5.91 s` (`4,722 t/s`) / `12.13 ms` | **`2.67 s` (`10,465 t/s`) / `11.95 ms`** | **`2.21×`** / **`+1.5%`** | `SW_Power_Cap 0.0% (226W) → 46.2% (342W)`, `graph_recapture = 0` |
| **`S4` 128K Ctx** | TTFT (`tok/s`) / TPOT | `24.06 s` (`4,877 t/s`) / `13.08 ms` | **`9.97 s` (`11,770 t/s`) / `13.55 ms`** | **`2.41×`** / `-3.5%` | **`94.7%` PCIe-H2D (`0.0%` TDP, 234W) → GPU-Compute (`42.1%` TDP, 368W), `act_pcie = 0.0 MiB`** |
| **`S5` Agent+MM** | `12K` cold / `1img` / `3img` | `3,034` / `1,436` / `1,457 ms` | **`1,635` / `585` / `796 ms`** | **`1.86×` / `2.45×` / `1.83×`** | `12K` Radix delta (`99.5%` hit) **`198.4 ms`** |
| **`S6` Mixed P+D** | base P50 / Burst P99 ITL | `12.69 ms` / `1,458.7 ms` | **`11.27 ms` / `1,065.2 ms`** | **`+12.6%`** / **`1.37×`** | `SLO <= 30ms = 99.5%` |

Auditable artifacts: [`zipinfer_reprofile_qwen38_fp8_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_reprofile_qwen38_fp8_auto.json), [`zipinfer_reprofile_qwen4_bf16_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_reprofile_qwen4_bf16_auto.json).

---

## 2. Live HTTP/SSE Agent, Multimodal &amp; Real CLI Acceptance (100% PASS)

Reproduced via [`benchmarks/zipinfer/bench_real_agent_eval.py`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/bench_real_agent_eval.py) `--run-cli` (Vision ON, scrubbed env, `/proc/{pid}` verified server snapshot, 0.5 s peak VRAM poller, isolated tamper-proof ground-truth `pytest`):

| Suite / Metric (`1× RTX 4090 24 GiB`, Vision ON) | `Qwen4-35B-A3B` Vanilla (`off`) | **`Qwen4-35B-A3B` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next-FP8` ZipInfer (`auto`)** | **`Qwen3.8-Flash-Next` BF16 (`auto`, `0 B` Disk)** |
| :--- | ---: | ---: | ---: | ---: |
| **Cold Boot (`server_boot_s`) / Peak VRAM** | `44.32 s` / `23,303 MiB` | **`41.33 s` / `23,293 MiB`** | **`92.85 s` / `23,413 MiB`** | `281.0 s` / `24,047 MiB` *(off OOMs)* |
| **Process-Tree Host RAM (`VmHWM`)** | `65.5 GiB` | **`55.1 GiB`** | **`125.2 GiB`** | `172.7 GiB` *(vs 335.3 GiB raw)* |
| **S1 BFCL Tool-Calling (12 tasks)** | `12/12 (100%)` | **`12/12 (100%)`** | **`12/12 (100%)`** | `11/12 (91.7%)` |
| **S1 12.7K–12.9K Cold Turn-0 / Cached Delta TTFT** | `6,498.8 / 2,588.8 ms` | **`2,508.4 / 250.4 ms`** *(**10.02×** vs cold, **10.34×** vs off)* | **`5,262.9 / 568.8 ms`** *(**9.25×** vs cold)* | `15,014.8 / 700.2 ms` *(21.44× vs cold)* |
| **S2 Interactive SWE `pytest` (3 repos, untampered)** | `3/3 (100%)` | **`3/3 (100%)`** *(14/14 `msg_start`, `95.5–98.5%` cache)* | **`3/3 (100%)`** *(20/20 `msg_start`, `97.3–97.5%` cache)* | `3/3 (100%)` *(16/16 `msg_start`)* |
| **S3 Multimodal Vision + Cache + 3× ViT Batch** | `8/8 (100%)` | **`8/8 (100%)`** *(T2 `261.7 ms`, 3×ViT `550.2 ms`)* | **`8/8 (100%)`** *(T2 `892.3 ms`, 3×ViT `1,290.7 ms`)* | `8/8 (100%)` *(T2 `891.2 ms`, 3×ViT `1,756.5 ms`)* |
| **S4 Live `Claude Code 2.1.197` (PNG + `pytest`)** | `34.81 s` (PASS) | **`11.11 s` (PASS, 7 turns, `9,664` cache)** | **`30.82 s` (PASS, 7 turns, `8,384` cache)** | `70.89 s` (PASS, 8 turns) |
| **S4 Live `Codex CLI 0.171.0` (PNG + `pytest`)** | `17.64 s` (PASS) | **`15.77 s` (PASS, `19,264` cache, reasoning ✓)** | **`38.85 s` (PASS, `24,448` cache, reasoning ✓)** | `58.98 s` (PASS) |
| **All 4 Suites Combined Wall Time** | `241.13 s` | **`117.48 s` (`2.05×` vs off)** | **`275.80 s`** | `409.91 s` |

Auditable JSONs: [`zipinfer_real_agent_qwen4_35b_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen4_35b_auto.json), [`zipinfer_real_agent_qwen4_35b_off.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen4_35b_off.json), [`zipinfer_real_agent_qwen38_flash_next_fp8_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen38_flash_next_fp8_auto.json), [`zipinfer_real_agent_qwen38_flash_next_auto.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_real_agent_qwen38_flash_next_auto.json).

---

## 3. Speculative Decoding (`MTP` &amp; `DFlash2` Verify CUDA Graphs)

All 8 configurations (`off`, `auto`, `mtp_k1`, `dflash2` × 2 models) achieved **`0` CUDA Graph skips** and **`0` errors**. See [Speculative Decoding Guide](SPECULATIVE_DECODING.md) for the full `B=1/2/4` and `54.5K` tables (`Qwen4-35B + mtp_k1`: **`109.9 tok/s`** B=1 / **`238.3 agg tok/s`** B=4; `Qwen3.8-FP8 + dflash2`: **`51.7 tok/s`** at 54.5K).

---

## 4. End-to-End Frontier BF16 Serving vs. `FreeToken`, `vLLM v0.34.0`, &amp; `SGLang v0.5.23`

![Concurrency Scaling vs FreeToken, vLLM, and SGLang](figures/fig5_sota_concurrency.png)

![Context Scaling up to 1M Tokens](figures/fig6_sota_context_scaling.png)

### Key Highlights (`1× RTX 4090`, Prefix Caching OFF, Greedy `T=0`)
- **`Qwen3.8-27B` (52 GiB BF16 Dense)**: `4K B=1` TTFT **`1.35 s`** (`2.03×` vs FreeToken, `2.67×` vs SGLang, `44.5×` vs vLLM); with MTP reaches **`2.80–27.86 tok/s`** across `B=1..8` (FreeToken/SGLang unsupported/error).
- **`Qwen4-35B-A3B` (106 GiB BF16 MoE)**: vLLM/SGLang fail on SM89 BF16; ZipInfer hits **`310.2 tok/s`** (`B=8` 40T Hybrid) and scales to **1M context at `54.51 tok/s`** BF16 / **`79.04 tok/s`** FP8+MTP (where FreeToken/vLLM OOM).
- **`Qwen3.8-Flash-Next` (250–335.3 GiB BF16 &amp; 129 GiB FP8)**: Only engine serving full BF16 4K–1M on 1× 24 GiB GPU (**`27.85 tok/s`** BF16 and **`57.13 tok/s`** FP8+DFlash2 at **1M context**).

---

## 5. Idle-Silicon Tensor Core &amp; Codec Microbenchmarks

![Idle-Silicon Law, Matrix H2H, and 150,000x Outlier Stress](figures/fig2_idle_silicon_and_zipscale.png)

- **`OS-ZipFloat` Codec (0-bit lossless)**: LM-Head `950.9 µs` (`4.19×` faster than `DFloat11` `3,986 µs`); Host 40T DRAM-cold MoE `117.1 µs` (`1.39×` vs raw BF16, `4.3×–5.5×` vs ZSTD-3).
- **`ZipScale-FP16` (`323.6 TFLOPS`) &amp; `ZipMP-4Pipe` (`219.5 TFLOPS` E2E)**: `1.18×–2.07×` faster than lossless 3-pass `MSD/EmuGEMM-I`, `2.8×–7.3×` lower error than lossy `MSD-W8A16`, **`0.0% NaN` at `150,000×` SwiGLU outliers**.
- **`ZipScale-FP8` (`448 / 2^k` `mma.f16.e4m3.e4m3.f16`)**: **`391.6 TFLOPS`** L0 verified (`1.24×–1.75×` vs Triton FP32-acc, `+23%` vs cuBLASLt `_scaled_mm`, `cos_sim = 0.9999992`, `STACK:0, LOCAL:0`).
- **27B Ablation**:

![Qwen3.8-27B Ablation](figures/fig4_qwen38_27b_ablation.png)

---

## 6. Elastic Green Context P/D vs. `semi-PD`, `Nexus`, `Bullet`, `DuetServe`, &amp; `Sarathi`

![32-SM ALU Cliff and Qwen3.8-27B Bursty P+D Pareto](figures/fig3_green_pd_paradox.png)

![ElasticZipPD vs Latest 2025-2026 Systems](figures/fig8_elastic_green_vs_nogreen.png)

- Zero-rebuild 3-stream `cudaEvent` handoff executes in **`1.41 μs`** (`2,436×` faster than `3.439 ms` `cuGreenCtxCreate`), achieving `0%` solo loss, **`100% TPOT <= 30 ms` SLO** on dense 27B bursty P+D, and **`10.3×–19.1×` lower P99 TPOT** on offloaded MoEs.

---

## 7. Standard Dataset Accuracy &amp; Exact 248K-Vocab Numerical Fidelity

![Standard Dataset Accuracy and Exact Full-Vocab KL Divergence](figures/fig7_dataset_accuracy_fidelity.png)

| Frontier Model | Precision Regime | WT2 PPL ↓ | Full 248K $D_{\text{KL}}$ ↓ | Top-1 Agree ↑ | GPQA (198) | MMLU-Pro (280) | GSM8K CoT (64) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Qwen3.8-27B** *(52 GiB)* | BF16 Ref | 6.8099 | 0 | 100.00% | 45.45 | 58.57 | — |
| | **`ZipInfer` (`ZipScale-FP16`)** | **6.8092** | **0.00087** | **98.81%** | 44.44 | 59.29 | — |
| | `MSD-W8A16` / Official `FP8` / `NVFP4` | 6.8305 / 6.8277 / 7.0394 | 0.00135 / 0.00480 / 0.03188 | 98.17% / 96.70% / 91.03% | 44.44 / 44.44 / 44.44 | 60.71 / 59.29 / 58.93 | — |
| **Qwen3.6-35B-A3B** *(67 GiB)* | BF16 Ref | 6.7150 | 0 | 100.00% | 42.42 | 65.00 | — |
| | **`ZipInfer` (Lossless MoE)** | **6.7160** | **0.00569** | **97.03%** | 42.93 | 64.64 | — |
| | `MSD-W8A16` / `NVFP4` | 6.7028 / 6.8601 | 0.00713 / 0.04808 | 96.49% / 90.04% | 42.93 / 43.94 | 65.36 / 64.29 | — |
| **Qwen4-35B-A3B** *(106 GiB)* | BF16 Ref | 7.5852 | 0 | 100.00% | 43.43 | 59.29 | 90.62 |
| | **`ZipInfer` (Lossless MoE)** | 7.5948 | **0.02122** | **94.04%** | 41.41 | 59.64 | **93.75** *(2.46× faster)* |
| | `MSD-W8A16` / Official `FP8` | 7.5941 / 7.5907 | 0.02698 / 0.03317 | 93.30% / 92.72% | 41.41 / 43.94 | 60.36 / 58.93 | 93.75 / **87.50 (-6.25pp)** |
| **Qwen3.8-Flash** *(335.3 GiB)* | **`ZipInfer` BF16** vs. Official `FP8` | **3.4609** vs. 3.4724 | **0** vs. 0.04114 | **100%** vs. 93.83% | 44.44 vs. 44.44 | 63.57 vs. 64.64 | — |

---

## 8. Reproduction Suite

Full parameterized commands live in [`benchmarks/zipinfer/README.md`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/README.md). Quick commands:

```bash
export PYTHONPATH="$(pwd)/python:${PYTHONPATH:-}"
export MODEL_ROOT="/path/to/your/hf_models"

# 1. Unified 6-scene bottleneck profile
CUDA_VISIBLE_DEVICES=0 python scripts/profile_bottlenecks.py \
  --model-path "$MODEL_ROOT/Qwen4-35B-A3B" --model-tag qwen4_bf16 --mode auto

# 2. Live Agent + Multimodal + Real Claude Code & Codex CLI E2E
python benchmarks/zipinfer/bench_real_agent_eval.py \
  --base-url http://127.0.0.1:1919 --model Qwen4-35B-A3B --run-cli

# 3. Standard dataset accuracy & exact 248K-vocab KL divergence
CUDA_VISIBLE_DEVICES=0 python benchmarks/zipinfer/eval_accuracy_suite.py --model qwen4_35b
```
