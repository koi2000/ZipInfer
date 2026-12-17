# MiniMax-H3 Audio-Video DiT Acceleration (`ZipInfer-H3`)

**ZipInfer** integrates a complete, zero-invasive SM89 acceleration plugin for **`MiniMax-H3` (37.8B FL2VA Joint Audio-Video Diffusion Transformer)** via [`python/freetoken/diffusion/minimax_h3/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/diffusion/minimax_h3), 8 self-contained SM89 CUDA/C++ kernels in [`python/freetoken/kernel/csrc/ziph3/`](https://github.com/koi2000/ZipInfer/tree/main/python/freetoken/kernel/csrc/ziph3), and a single-knob CLI launcher [`scripts/zipinfer_h3.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/zipinfer_h3.py).

!!! note "Zero-Invasive Runtime Integration"
    `python/freetoken/diffusion/minimax_h3/sitecustomize.py` installs a lightweight `MetaPathFinder` lazy hook that intercepts SGLang's diffusion modules strictly on import — requiring **zero edits to upstream SGLang `site-packages`**.

---

## 1. Multi-Precision SM89 Kernel Stack

At `768p` (`M = 32,640` joint audio-video tokens), `MiniMax-H3` is ~96% GPU compute-bound. ZipInfer exposes a continuous speed-vs-fidelity Pareto frontier compatible with SGLang's `LayerwiseOffloadManager`:

1. **0-Bit Mantissa-Loss `ZipScale-FP16` (`--mode zipscale`)**: Drives 330-TFLOPS SM89 `HMMA.16816.F16` with `K_chunk = 512` FP32 promotion (`0.26%` Rel-L2 under 30× activation spikes, `1.30×` faster than BF16). Also serves as the surgical **Layer-0 (`blocks.0`) precision anchor** in `--mode fast` and `--mode turbo`, lifting single-GPU SCM-8 Global PSNR by **`+5.88 dB`** (`18.05 → 23.93 dB`) and SSIM by **`+0.187`** (`0.577 → 0.764`).
2. **4-Pipe Heterogeneous `ZipMP` (`--mode zipmp`)**: Packs `1× INT8 + 2× 2:4 SpINT4 + 2% BF16 peel` into 6 zero-copy `.view(bfloat16)` tensors (`0.81×` weight footprint, lowest single-GPU peak VRAM at **`15.50 GiB`** allocated).
3. **`P6+++` INT8 &amp; `2S-FWHT` INT4 GEMMs**: `PerRow` + `Bk=128` Top-K64 INT8 (`ziptc_gemm_perrow.cu`, `ziptc_real_engine.cu`) and `800 TOPS` Hadamard-rotated INT4 (`ziptc_gemm_int4.cu`).
4. **Direct-NHD `V3+++` INT8 &amp; `V5-Full` INT4 Attention**: Eliminates transpose overhead with continuous FP32 accumulation (`V3+++`) and `566 TFLOPS` `U4×S4` attention (`V5-Full`, single-GPU &amp; Ring).
5. **FP32-Accumulated Fused DiT Pre-Ops (`ziptc_dit_fused.cu`)** + **Goldilocks Zero-Order Step Caching (`SCM-6 / SCM-8 / SCM-15 / RDT=0.16`)**.
6. **Full-Duplex POSIX-SHM DMA Ring (`ZipPipe-SHM`, `zippipe_shm_ring.cpp`)**: Achieves **`18 GB/s`** on `P2P=False` dual RTX 4090 hosts (vs. `4.4 GB/s` NCCL), unlocking **sub-60 s** 2-GPU `768p` generation.

---

## 2. Verified 1× RTX 4090 Speed-vs-Fidelity Frontier (`768p`, 20-NFE)

!!! info "Timing &amp; Fidelity Disclosure"
    Primary **Generation Stage Time (`perf_total_s`)** reports active generation stages (`TextEncoding + Denoising + Decoding`), matching SGLang's `perf.json`. One-shot CLI cold wall time (`proc_wall_s`) additionally includes checkpoint loading &amp; online packing (`591.6–806.4 s`). All accelerated diffusion modes are **approximate/lossy-compute (`mp4_bit_exact=false`)**, distinct from ZipInfer's 0-bit lossless LLM weight storage codec.

| Mode (`MiniMax-H3` 37.8B FL2VA, `768p`, 1× RTX 4090) | Steps Computed | **Gen Stage (`perf_total_s`)** | Denoise / Med Step | Peak VRAM (`alloc` / `res`) | **Global / Mean PSNR** | **Mean SSIM** | **Audio MAD** |
| :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: |
| *Ref: 1-GPU BF16 Exact (`raw20.mp4`, prior 4090 ref)* | *20 / 20* | *370.41 s* | *354.51 s / 17.74 s* | *—* | *∞* | *1.0000* | *0.00000* |
| *Ref: SageAttention 1.0.6 (prior 4090 ref)* | *20 / 20* | *295.99 s* | *277.60 s / 14.01 s* | *—* | *22.21 dB* | *0.7160* | *0.01450* |
| **`--mode zipscale`** *(All-50L `ZipScale-FP16` + `V3+++`)* | **20 / 20** | **256.99 s** *(1.44×)* | 236.98 s / 11.37 s | 16.30 / 18.42 GiB | **25.09 / 25.34 dB** *(Best)* | **0.8231** | **0.00311** |
| **`--mode zipmp`** *(All-50L 4-Pipe `ZipMP` + `V3+++`)* | **20 / 20** | **251.56 s** *(1.47×)* | 232.06 s / 10.40 s | **15.50 / 17.60 GiB** | 21.76 / 22.64 dB | **0.8082** | **0.00394** |
| **`--mode ultrafid`** *(`P6+++` INT8 0-Skip Dense)* | **20 / 20** | **187.80 s** *(1.97×)* | 169.26 s / 7.85 s | 17.52 / 19.98 GiB | **23.34 / 23.72 dB** | **0.7832** | **0.00274** |
| **`--mode auto`** *(`P6+++` Goldilocks SCM-6)* | **14 / 20** | **141.36 s** *(2.62×)* | 119.56 s / 7.74 s | 19.04 / 21.29 GiB | **23.01 / 23.08 dB** | 0.7348 | **0.00288** |
| **`--mode fast`** *(`L0 ZipScale` + INT8 + SCM-8)* | **12 / 20** | **134.81 s** *(2.75×)* | 116.30 s / 7.79 s | 17.63 / 21.99 GiB | **23.93 / 24.06 dB** | **0.7644** | 0.00742 |
| **`--mode turbo`** *(`L0 ZipScale` + Dual-INT4 + `V5-Full` + SCM-8)* | **12 / 20** | **120.32 s** *(**3.08×**)* | **98.69 s / 5.71 s** | 17.78 / 21.66 GiB | 21.22 / 21.35 dB | 0.6709 | 0.01566 |

> **2× RTX 4090 (`--gpus 0,1`, `ZipPipe-SHM` + AdaLN cache)**: `--mode auto`, `--mode fast`, and `--mode rdt` implement the host's prior verified **`66.27 s` (`24.69 dB`), `58.90 s` (`23.95 dB`), and `54.95 s` (`23.17 dB`)** 2-GPU recipes (and `150.76 s` vs. `914.76 s` BF16 at 50-NFE).

---

## 3. CLI Usage (`scripts/zipinfer_h3.py`)

```bash
export ZIPINFER_H3_MODEL="/path/to/MiniMax-H3"

# Highest-fidelity 0-bit mantissa-loss ZipScale-FP16 (1 GPU, 25.09 dB / 0.8231 SSIM)
python scripts/zipinfer_h3.py --gpus 0 --mode zipscale \
  --prompt "A cinematic aerial shot of a sunlit coastal cliff with crashing waves." \
  --output out_zipscale.mp4

# Balanced high-speed L0 ZipScale + INT8 + Goldilocks SCM-8 (134.81 s, 23.93 dB)
python scripts/zipinfer_h3.py --gpus 0 --mode fast \
  --prompt "A cinematic aerial shot of a sunlit coastal cliff with crashing waves." \
  --output out_fast.mp4

# Maximum 1-GPU speed: sub-100s denoise (120.32 s total, 3.08x)
python scripts/zipinfer_h3.py --gpus 0 --mode turbo \
  --prompt "A cinematic aerial shot of a sunlit coastal cliff with crashing waves." \
  --output out_turbo.mp4

# 2x RTX 4090 sub-60s ZipPipe-SHM mode
python scripts/zipinfer_h3.py --gpus 0,1 --mode fast \
  --adaln-cache-dir /path/to/adaln_caches \
  --prompt "A cinematic aerial shot of a sunlit coastal cliff with crashing waves." \
  --output out_2gpu_fast.mp4
```

Auditable JSON artifacts live under [`results/zipinfer_h3_1gpu_768p_20nfe_*.json`](https://github.com/koi2000/ZipInfer/tree/main/results) and kernel unit tests run via `pytest tests/test_ziph3_gpu.py`.
