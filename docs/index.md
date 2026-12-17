---
title: ZipInfer — Single-GPU Lossless-Weight Frontier Inference Engine
hide:
  - navigation
---

<div class="zi-hero" markdown="1">

# ZipInfer

<p class="zi-subtitle">
<strong>Single-GPU high-fidelity compressed LLM, Multimodal, and Agent inference engine built on FreeToken.</strong> Runs <strong>27B to 335.3 GiB</strong> BF16/FP8 models across <strong>4K to 1M contexts</strong> on 1× RTX 4090 (24 GiB) without low-bit weight quantization, with automatic scaling down to 12–16 GiB VRAM and 32–64 GiB host RAM.
</p>

<div class="zi-badges">
  <a href="https://github.com/koi2000/ZipInfer/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache-2.0"></a>
  <a href="install/"><img src="https://img.shields.io/badge/CUDA-12.4%20%7C%2013.2-76B900.svg" alt="CUDA 12.4 | 13.2"></a>
  <a href="hardware_compatibility/"><img src="https://img.shields.io/badge/GPU-1x%20RTX%204090%20%7C%2012--16%20GiB%20Compat-orange.svg" alt="GPU Compat"></a>
  <a href="BENCHMARKS/"><img src="https://img.shields.io/badge/Frontier-27B%20--%20335.3%20GiB%20%7C%20Up%20to%201M%20Ctx-purple.svg" alt="Models"></a>
  <a href="AGENT_INTEGRATION/"><img src="https://img.shields.io/badge/Agents-Claude%20Code%20%26%20Codex%20100%25%20PASS-00b894.svg" alt="Agents"></a>
</div>

<div class="zi-cta">
  <a class="md-button md-button--primary" href="quickstart/">Get Started</a>
  <a class="md-button" href="BENCHMARKS/">Benchmarks &amp; Fidelity</a>
  <a class="md-button" href="ARCHITECTURE/">Architecture</a>
  <a class="md-button" href="zh/">简体中文</a>
</div>

</div>

<div class="zi-kpi-row">
  <div class="zi-kpi">
    <div class="zi-kpi-val">4.62× / 2.41×</div>
    <div class="zi-kpi-lbl">128K Prefill Speedup (7,983 / 11,770 tok/s, 0 MiB Act-PCIe)</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">12.78×</div>
    <div class="zi-kpi-lbl">12K Agent Radix Delta TTFT (4,396 → 344 ms on FP8)</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">109.9 / 238.3 tok/s</div>
    <div class="zi-kpi-lbl">Qwen4-35B MTP Verify Graph (B=1 / B=4 agg, 0 graph skips)</div>
  </div>
  <div class="zi-kpi">
    <div class="zi-kpi-val">100% PASS</div>
    <div class="zi-kpi-lbl">BFCL + SWE pytest + Multimodal + Live Claude Code &amp; Codex CLI</div>
  </div>
</div>

![ZipInfer Single-GPU Lossless Architecture](figures/fig1_architecture.png)

---

## Core Architectural Pillars

Built on the open-source [FreeToken](https://github.com/FlashML-org/FreeToken) runtime, **ZipInfer** uses compact weight/KV encoding (`OS-ZipFloat`, `~11.47 bits/param`, `-28%` to `-30%` bytes) and high-fidelity Tensor Core kernels to preserve numerical accuracy as closely as possible without low-bit weight quantization, all controlled through a **single knob (`ZIPINFER_MODE=auto | deterministic | off`)**:

<div class="zi-grid">
  <div class="zi-card">
    <h3>1. Lossless Weight &amp; Host AVX2 Coding</h3>
    <p><code>OS-ZipFloat</code> 3-bit Top-7 LUT (0 bit mismatches, 4.19× faster than DFloat11) + register-fused AVX2 <code>vpshufb</code> host MoE (1.39× faster than raw BF16) + 256 MiB L3 non-temporal <code>_MM_HINT_NTA</code> cold-scan protection.</p>
  </div>
  <div class="zi-card">
    <h3>2. Idle-Silicon Multi-Precision TC</h3>
    <p><code>ZipScale-FP16</code> (323.6 TFLOPS HMMA, 0% NaN at 150,000× outliers), <code>ZipScale-FP8</code> (391.6 TFLOPS <code>448/2^k</code> FP8-acc-FP16), <code>ZipMP-4Pipe</code> (219.5 TFLOPS), and zero-<code>atomicAdd</code> <code>K128</code> MoE.</p>
  </div>
  <div class="zi-card">
    <h3>3. Unified CUDA VMM Buffer Pool</h3>
    <p><code>UnifiedVMMPool</code> replaces static KV/MoE VRAM splits with 2 MiB CUDA Driver VMM slabs and fixed VAs — scaling 4K → 128K → 1M with <strong>0 CUDA Graph recaptures</strong> and seamless per-page Host spillover.</p>
  </div>
  <div class="zi-card">
    <h3>4. Zero-PCIe Layer-First + Radix Cache</h3>
    <p>Layer-First transient prefill works natively under <code>HybridRadixCache</code> (<code>×64</code> GDN+PLE snapshots) and borrows transient VMM VRAM for residuals — cutting activation PCIe to <strong>0.0 MiB</strong> and shifting 128K to Compute-Bound.</p>
  </div>
  <div class="zi-card">
    <h3>5. 3-Way Heavy-Tail Sparse Prefill</h3>
    <p>Zero-sync Triton slot invalidation + 3-way concurrent CPU/PCIe/HBM-Hit split across <code>fp8_block</code> and <code>zip_bf16_blob</code> up to <code>T=4096</code> — slashing 512–2K cold TTFT by <strong>2.13×–5.03×</strong> and 12K deltas by <strong>12.78×</strong>.</p>
  </div>
  <div class="zi-card">
    <h3>6. Full-Chain Speculative Verify Graphs</h3>
    <p>Native <code>phase="verify"</code> CUDA Graph capture for GQA &amp; QSA + <code>is_causal</code> <code>DFlash2</code> + <code>OS-ZipFloat</code> MTP draft (<strong>0 graph skips</strong>) reaching <strong>109.9 tok/s</strong> (B=1) / <strong>238.3 tok/s</strong> (B=4) on Qwen4-35B.</p>
  </div>
  <div class="zi-card">
    <h3>7. Elastic Green Context P/D &amp; ViT</h3>
    <p><code>1.41 μs</code> zero-rebuild 3-stream Green Context handoff (<code>10.3×–19.1×</code> lower P99 TPOT) + ViT <code>OS-ZipFloat</code> async double-buffered PCIe stream + Varlen FlashAttn + 256 MiB LRU <code>EncoderCache</code>.</p>
  </div>
  <div class="zi-card">
    <h3>8. Production Agents &amp; MiniMax-H3 DiT</h3>
    <p>Full OpenAI (<code>/v1/chat/completions</code>, <code>/v1/responses</code>) &amp; Anthropic (<code>/v1/messages</code>) compliance with 100% live <strong>Claude Code</strong> &amp; <strong>Codex CLI</strong> pass + multi-precision <code>MiniMax-H3</code> audio-video DiT plugin (<code>3.08×</code> 1G / sub-60s 2G).</p>
  </div>
</div>

---

## Quick Launch (Zero Extra Environment Variables)

=== "Flagship Qwen4-35B-A3B (106 GiB BF16)"

    ```bash
    # Hardware-aware auto-launcher (12/16/24 GiB VRAM, 32-512 GiB RAM, 4K-1M ctx)
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen4-35B-A3B \
      --ctx 131072 --concurrency 4
    ```

=== "Frontier Qwen3.8-Flash-Next-FP8 (129 GiB FP8)"

    ```bash
    python -m freetoken \
      --model-path /path/to/Qwen3.8-Flash-Next-FP8 \
      --moe-strategy hybrid --moe-cache-auto \
      --num-tokens 131072 --max-running-req 4 \
      --mm-encoder-weights host --tool-call-parser auto --reasoning-parser auto
    ```

=== "Speculative Decode (MTP / DFlash2)"

    ```bash
    # MTP k=1 with full Verify CUDA Graph (109.9 tok/s B=1, 238.3 agg tok/s B=4)
    python -m freetoken \
      --model-path /path/to/Qwen4-35B-A3B \
      --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
      --speculative-algorithm mtp --speculative-num-steps 1
    ```

=== "Connect Coding Agents"

    ```bash
    # One-click launchers for live local ZipInfer server
    zipinfer launch claude --server http://127.0.0.1:1919
    zipinfer launch codex  --server http://127.0.0.1:1919
    ```

---

## Verified Flagship Snapshot (1× RTX 4090 24 GiB, Serial Single-Instance)

| Model (`ZIPINFER_MODE=auto`, Vision ON) | 128K Prefill TTFT (`tok/s`) | 12K Agent Radix Delta | `B=1` Decode (`auto` / `mtp_k1`) | `B=4` Agg Decode (`auto` / `mtp_k1`) | BFCL / SWE / MM | Live Claude Code &amp; Codex CLI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.8-Flash-Next-FP8`** *(48L 512E)* | **14.70 s** *(7,983 t/s, **4.62×**)* | **344 ms** *(**12.78×**)* | **46.4 / 49.6 tok/s** *(54.5K DFlash2: **51.7**)* | **112.2 / 114.2 tok/s** *(S2: **134.2**)* | **12/12 · 3/3 · 8/8** | **PASS (`30.8s`) · PASS (`38.8s`)** |
| **`Qwen4-35B-A3B`** *(40L 256E BF16)* | **9.97 s** *(11,770 t/s, **2.41×**)* | **198 ms** *(cold `1.63s`)* | **87.2 / 109.9 tok/s** *(**1.94×** vs off)* | **220.2 / 238.3 tok/s** *(S2: **225.8**)* | **12/12 · 3/3 · 8/8** | **PASS (`11.1s`) · PASS (`15.8s`)** |

!!! info "Hardware Scope &amp; Precision Transparency"
    - **Hybrid CPU+GPU Mode (`--moe-strategy hybrid`)**: Hybrid runs hot experts on the GPU and computes cold expert misses in-place on the host CPU. Our hybrid numbers were measured on 1× RTX 4090 with a 64-core Threadripper CPU; on desktop CPUs with fewer cores, pure GPU offload (`0T`) is also supported and benchmarked separately in [Benchmarks](BENCHMARKS.md).
    - **Precision Note (`ZIPINFER_MODE=auto`)**: `OS-ZipFloat` / `ZipKV` compress stored weights and KV caches without low-bit weight quantization (~28–30% smaller), while accelerated Tensor Core prefill (`ZipScale-FP16` / `ZipScale-FP8`) still introduces minor numerical differences compared to unaccelerated BF16 reference (preserving numerical accuracy as closely as possible: `cos_sim >= 0.9999`, lowest full 248K-vocab $D_{\text{KL}}$ across baselines). Use `ZIPINFER_MODE=deterministic` for deterministic dense prefill, or `ZIPINFER_MODE=off` for unmodified FreeToken.
    - **`MiniMax-H3` Video DiT**: Accelerated diffusion modes use approximate compute (`mp4_bit_exact=false`, audited with PSNR / SSIM / Audio MAD in [MiniMax-H3 Guide](DIFFUSION_H3.md)).

---

## Explore the Documentation

- **[Installation](install.md)** &amp; **[Quickstart](quickstart.md)** — Zero-friction setup on CUDA 12.4/13.2.
- **[Hardware Compatibility &amp; Auto-Planner](hardware_compatibility.md)** — Run 27B–106B in `< 64 GiB` RAM and `12–16 GiB` VRAM with `0 OOM`.
- **[System Architecture](ARCHITECTURE.md)** — Full 9-pillar kernel &amp; engine blueprint with source maps.
- **[Speculative Decoding](SPECULATIVE_DECODING.md)** — MTP &amp; DFlash2 full-chain Verify CUDA Graph design &amp; tuning.
- **[Agent &amp; Multimodal Integration](AGENT_INTEGRATION.md)** — Production setup for Claude Code, Codex CLI, OpenCode, Cline, Cursor, Aider.
- **[Profiling &amp; Zero-Restart Hot-Reload](PROFILING_AND_HOTRELOAD.md)** — 6-scene closed bottleneck profiling and `~1 s` kernel hot-reloading.
- **[Benchmarks &amp; Accuracy Hub](BENCHMARKS.md)** — All verified tables, figures, bottleneck-shifting Re-Profiles, and reproduction commands.
