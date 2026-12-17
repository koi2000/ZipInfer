#!/usr/bin/env python3
"""ZipInfer Unified Single-Knob Launcher & Quality Evaluator for MiniMax-H3 (37.8B FL2VA DiT).

Zero-invasive integration over untouched upstream SGLang Diffusion (`sglang generate`):
  - Single knob `--mode` covering the full lossless -> multi-precision -> sub-60s Pareto frontier:
      * `off`       : Pure BF16 Exact Baseline (zero ZipInfer diffusion hooks)
      * `exact_shm` : 0-Quantization Exact BF16 + 2-GPU ZipPipe-SHM DMA Ring (198.16 s on 2G)
      * `zipscale`  : 0-Bit Mantissa-Loss ZipScale-FP16 (330-TF HMMA) + Cont-V3+++ (0-skip)
      * `zipmp`     : 4-Pipe Multi-Precision ZipMP (INT8 + 2x 2:4 SpINT4 + 2% BF16 peel) + Cont-V3+++
      * `ultrafid`  : P6+++ UltraFid Dense (L0 ZipScale-FP16 + L1..49 INT8 + Cont-V3+++, 0-skip)
      * `auto`      : P6+++ Goldilocks SCM-6 (Pure INT8 + Cont-V3+++ + Zero-Order SCM-6; 66.27 s on 2G)
      * `fast`      : P6+++ Goldilocks SCM-8 (Sub-60s Near-Lossless; 58.90 s on 2G, 23.95 dB)
      * `rdt`       : P6+++ Taylor RDT=0.16 (54.95 s on 2G, 23.17 dB)
      * `turbo`     : Multi-Precision Dual-INT4 (qkv/fc1) + ZipScale-L0 + INT8 Guard + V5-Full INT4 Attn + SCM-8
      * `turbo_max` : Multi-Precision All-INT4 + ZipScale-L0 + INT8 Guard + V5-Full INT4 Attn + SCM-8
  - Automatically configures Single-GPU Direct-NHD V3+++/V5-Full (`--gpus 1`) OR 2-GPU Full-Duplex
    POSIX-SHM `ZipPipe-SHM` Ring Attention (`--gpus 0,1`).
  - Zero edits to upstream `sglang` site-packages; zero hardcoded user paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO_ROOT / "python" / "freetoken" / "diffusion" / "minimax_h3"

DEFAULT_PROMPT = (
    "At night, while their owner sleeps in a bedroom, three cats march in loudly "
    "playing tiny brass instruments, then abruptly file out."
)

# Mode -> (ZIPH3 env flags, SGLang Cache-DiT Goldilocks env flags)
_GOLDILOCKS_SCM6_20 = {
    "SGLANG_CACHE_DIT_ENABLED": "1",
    "SGLANG_CACHE_DIT_FN": "1",
    "SGLANG_CACHE_DIT_BN": "1",
    "SGLANG_CACHE_DIT_WARMUP": "7",
    "SGLANG_CACHE_DIT_MC": "1",
    "SGLANG_CACHE_DIT_SCM_COMPUTE_BINS": "7,1,1,1,1,1,2",
    "SGLANG_CACHE_DIT_SCM_CACHE_BINS": "1,1,1,1,1,1",
    "SGLANG_CACHE_DIT_SCM_POLICY": "static",
    "SGLANG_CACHE_DIT_TAYLORSEER": "0",
}

_GOLDILOCKS_SCM8_20 = {
    "SGLANG_CACHE_DIT_ENABLED": "1",
    "SGLANG_CACHE_DIT_FN": "1",
    "SGLANG_CACHE_DIT_BN": "1",
    "SGLANG_CACHE_DIT_WARMUP": "7",
    "SGLANG_CACHE_DIT_MC": "2",
    "SGLANG_CACHE_DIT_SCM_COMPUTE_BINS": "7,1,1,1,2",
    "SGLANG_CACHE_DIT_SCM_CACHE_BINS": "2,2,2,2",
    "SGLANG_CACHE_DIT_SCM_POLICY": "static",
    "SGLANG_CACHE_DIT_TAYLORSEER": "0",
}

_H3_MODES: dict[str, dict[str, str]] = {
    "off": {},
    "exact_shm": {
        "ZIPH3_GEMM": "off",
        "ZIPH3_ATTN": "off",
        "ZIPH3_RING_V3": "0",
        "ZIPH3_SHM_RING": "1",
    },
    "zipscale": {
        "ZIPH3_GEMM": "zipscale_all",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
    },
    "zipmp": {
        "ZIPH3_GEMM": "zipmp_dualspw",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
    },
    "ultrafid": {
        "ZIPH3_GEMM": "mp_zipscale_ultrafid",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
    },
    "auto": {
        "ZIPH3_GEMM": "mp_zipscale_ultrafid",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
        **_GOLDILOCKS_SCM6_20,
    },
    "fast": {
        "ZIPH3_GEMM": "mp_zipscale_ultrafid",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
        **_GOLDILOCKS_SCM8_20,
    },
    "rdt": {
        "ZIPH3_GEMM": "perrow_l0guard",
        "ZIPH3_ATTN": "v3_bk128",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
        "SGLANG_CACHE_DIT_ENABLED": "1",
        "SGLANG_CACHE_DIT_FN": "1",
        "SGLANG_CACHE_DIT_BN": "1",
        "SGLANG_CACHE_DIT_WARMUP": "5",
        "SGLANG_CACHE_DIT_RDT": "0.16",
        "SGLANG_CACHE_DIT_MC": "1",
        "SGLANG_CACHE_DIT_TAYLORSEER": "1",
        "SGLANG_CACHE_DIT_TS_ORDER": "1",
    },
    "turbo": {
        "ZIPH3_GEMM": "mp_zipscale_int4",
        "ZIPH3_ATTN": "v5_int4_full",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
        "ZIPH3_INT4_GEMM_ANCHOR": "4",
        "ZIPH3_INT4_GEMM_BACK": "2",
        "ZIPH3_INT4_GEMM_GUARD_LAST": "5",
        "ZIPH3_V5_ANCHOR": "4",
        "ZIPH3_V5_GUARD_LAST": "5",
        **_GOLDILOCKS_SCM8_20,
    },
    "turbo_max": {
        "ZIPH3_GEMM": "mp_zipscale_int4_all4",
        "ZIPH3_ATTN": "v5_int4_full",
        "ZIPH3_M_CHUNK": "16384",
        "ZIPH3_FUSED_QKROPE": "0",
        "ZIPH3_V3_PV_SKIP_TAU": "0.0",
        "ZIPH3_INT4_GEMM_ANCHOR": "4",
        "ZIPH3_INT4_GEMM_GUARD_LAST": "5",
        "ZIPH3_V5_ANCHOR": "4",
        "ZIPH3_V5_GUARD_LAST": "5",
        **_GOLDILOCKS_SCM8_20,
    },
}

_VALID_H3_MODES = tuple(_H3_MODES.keys())


def _git_meta() -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": head, "git_dirty": dirty}
    except Exception:
        return {"git_head": "unknown", "git_dirty": None}


def build_h3_env(
    base_env: dict[str, str],
    *,
    mode: str,
    gpus: str,
    steps: int,
    attn_override: str = "auto",
) -> dict[str, str]:
    """Construct a clean, reproducible subprocess environment for MiniMax-H3."""
    env = dict(base_env)
    # Scrub inherited ZIPH3_* and SGLANG_CACHE_DIT_* so `off` and tier runs stay isolated
    for k in list(env):
        if k.startswith(("ZIPH3_", "SGLANG_CACHE_DIT_")):
            env.pop(k, None)

    num_gpus = len([g for g in gpus.split(",") if g.strip()])
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["SGLANG_DIFFUSION_SYNC_STAGE_PROFILING"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["FLASHINFER_DISABLE_VERSION_CHECK"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"

    mode = _normalize_h3_mode(mode)
    mode_env = dict(_H3_MODES[mode])
    if attn_override and attn_override != "auto" and mode != "off":
        mode_env["ZIPH3_ATTN"] = "off" if attn_override == "exact" else attn_override

    if "ZIPH3_V5_ANCHOR" in mode_env or "ZIPH3_INT4_GEMM_ANCHOR" in mode_env:
        mode_env["ZIPH3_V5_STEPS"] = str(steps)

    # Exact verified 50-NFE Goldilocks SCM-15 schedule (150.76 s vs 914.76 s BF16 on 2x4090)
    scm_modes = ("auto", "fast", "turbo", "turbo_max")
    if steps == 50 and mode in scm_modes:
        mode_env["SGLANG_CACHE_DIT_WARMUP"] = "17"
        mode_env["SGLANG_CACHE_DIT_MC"] = "1"
        mode_env["SGLANG_CACHE_DIT_SCM_COMPUTE_BINS"] = "17,1,1,1,1,1,1,1,1,1,1,1,1,1,1,4"
        mode_env["SGLANG_CACHE_DIT_SCM_CACHE_BINS"] = "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1"
    elif steps != 20 and mode in scm_modes:
        # For non-20/50 custom step counts, disable fixed SCM mask to avoid step mismatch
        for k in list(mode_env):
            if k.startswith("SGLANG_CACHE_DIT_"):
                mode_env.pop(k, None)

    if mode != "off":
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PLUGIN_DIR}:{prev_pp}" if prev_pp else str(PLUGIN_DIR)
        if mode == "exact_shm":
            mode_env["ZIPH3_RING_V3"] = "0"
            mode_env["ZIPH3_SHM_RING"] = "1" if num_gpus >= 2 else "0"
            if num_gpus >= 2:
                env.setdefault("NCCL_P2P_DISABLE", "1")
        elif num_gpus >= 2:
            mode_env["ZIPH3_RING_V3"] = "1" if mode_env.get("ZIPH3_ATTN", "off") != "off" else "0"
            mode_env["ZIPH3_SHM_RING"] = "1"
            env.setdefault("NCCL_P2P_DISABLE", "1")
        else:
            mode_env["ZIPH3_RING_V3"] = "0"
            mode_env["ZIPH3_SHM_RING"] = "0"
        env.update(mode_env)
    elif num_gpus >= 2:
        env.setdefault("NCCL_P2P_DISABLE", "1")

    return env


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def evaluate_video_quality(cand_mp4: str, ref_mp4: str) -> dict[str, Any]:
    """Compute exact Global PSNR, Mean Frame PSNR, 8x8 Mean SSIM, and Audio MAD vs BF16 ref."""
    if not os.path.isfile(ref_mp4):
        return {"error": f"reference missing: {ref_mp4}"}
    import av
    import numpy as np

    def _decode(p: str):
        c = av.open(p)
        frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
        c.close()
        arr = np.stack(frames) if frames else None
        audio = None
        try:
            c = av.open(p)
            chunks = [fr.to_ndarray().reshape(-1) for fr in c.decode(audio=0)]
            c.close()
            if chunks:
                audio = np.concatenate(chunks)
        except Exception:
            audio = None
        return arr, audio

    def _ssim(a, b) -> float:
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        H, W = ya.shape
        H8, W8 = (H // 8) * 8, (W // 8) * 8
        ba = ya[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        bb = yb[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        mu_a, mu_b = ba.mean(axis=1), bb.mean(axis=1)
        va, vb = ba.var(axis=1), bb.var(axis=1)
        cov = ((ba - mu_a[:, None]) * (bb - mu_b[:, None])).mean(axis=1)
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        return float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))).mean())

    sha_c, sha_r = sha256_file(cand_mp4), sha256_file(ref_mp4)
    arr_c, aud_c = _decode(cand_mp4)
    arr_r, aud_r = _decode(ref_mp4)
    res: dict[str, Any] = {"cand_sha256": sha_c, "ref_sha256": sha_r, "mp4_bit_exact": sha_c == sha_r}
    if arr_c is not None and arr_r is not None and arr_c.shape == arr_r.shape:
        diff = np.abs(arr_c.astype(np.int16) - arr_r.astype(np.int16))
        mse = float((diff.astype(np.float64) ** 2).mean())
        psnrs, ssims = [], []
        for i in range(arr_c.shape[0]):
            fmse = float((diff[i].astype(np.float64) ** 2).mean())
            psnrs.append(float(10.0 * np.log10(255.0**2 / fmse)) if fmse > 0 else float("inf"))
            ssims.append(_ssim(arr_c[i], arr_r[i]))
        fin = [p for p in psnrs if np.isfinite(p)]
        res["video"] = {
            "frames": int(arr_c.shape[0]),
            "shape": list(arr_c.shape[1:]),
            "max_abs_diff": int(diff.max()),
            "mean_abs_diff": round(float(diff.mean()), 4),
            "global_psnr_db": round(float(10.0 * np.log10(255.0**2 / mse)), 3) if mse > 0 else float("inf"),
            "mean_frame_psnr_db": round(float(np.mean(fin)), 3) if fin else float("inf"),
            "mean_ssim": round(float(np.mean(ssims)), 4),
        }
    if aud_c is not None and aud_r is not None and aud_c.shape == aud_r.shape:
        ad = np.abs(aud_c.astype(np.float64) - aud_r.astype(np.float64))
        res["audio"] = {
            "max_abs_diff": round(float(ad.max()), 6),
            "mean_abs_diff": round(float(ad.mean()), 6),
        }
    return res


def parse_stage_timings(log_text: str, perf_path: Path) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    if perf_path.is_file():
        try:
            pj = json.loads(perf_path.read_text(encoding="utf-8"))
            if isinstance(pj, list) and pj:
                pj = pj[-1]
            if isinstance(pj, dict):
                for entry in pj.get("steps", []) or pj.get("stages", []) or pj.get("stage_metrics", []) or []:
                    name = entry.get("name") or entry.get("stage_name")
                    dur = entry.get("execution_time_ms") or entry.get("duration_ms")
                    if name and dur is not None:
                        stages[name] = round(float(dur) / 1000.0, 3)
                if "total_duration_ms" in pj:
                    stages["perf_total_s"] = round(float(pj["total_duration_ms"]) / 1000.0, 3)
                dsteps = [round(float(x["duration_ms"]) / 1000.0, 3) for x in pj.get("denoise_steps_ms", []) if "duration_ms" in x]
                if dsteps:
                    stages["denoise_steps_s"] = dsteps
                    stages["step0_s"] = dsteps[0]
                    stages["median_step_s"] = sorted(dsteps)[len(dsteps) // 2]
                mc = pj.get("memory_checkpoints", {}).get("after_forward", {})
                if "peak_reserved_mb" in mc:
                    stages["peak_reserved_mb"] = round(float(mc["peak_reserved_mb"]), 1)
                if "peak_allocated_mb" in mc:
                    stages["peak_allocated_mb"] = round(float(mc["peak_allocated_mb"]), 1)
        except Exception:
            pass
    for pat, key in [
        (r"MiniMaxH3TextEncodingStage.*?([0-9.]+)\s*(?:s|sec)", "TextEncoding_s"),
        (r"MiniMaxH3DenoisingStage.*?([0-9.]+)\s*(?:s|sec)", "Denoising_s"),
        (r"MiniMaxH3DecodingStage.*?([0-9.]+)\s*(?:s|sec)", "Decoding_s"),
        (r"Pixel generation completed in\s*([0-9.]+)\s*s", "pixel_gen_s"),
    ]:
        m = re.search(pat, log_text)
        if m:
            stages[key] = round(float(m.group(1)), 3)
    return stages


def _normalize_h3_mode(raw: str) -> str:
    """Normalize inherited global ZIPINFER_MODE values into valid H3 modes without crashing.

    Global ``deterministic`` / ``det`` / ``zipdet`` / ``off`` / ``baseline`` / ``0`` map to
    ``off`` (exact BF16 SGLang baseline) since MiniMax-H3 INT8/INT4 kernels are approximate compute.
    """
    m = (raw or "auto").strip().lower()
    if m in _H3_MODES:
        return m
    if m in ("on", "1", "true", "yes", "full"):
        return "auto"
    if m in ("deterministic", "det", "zipdet", "0", "false", "no", "baseline", "disabled"):
        return "off"
    raise ValueError(f"Unsupported MiniMax-H3 mode {raw!r} (expected one of {', '.join(_VALID_H3_MODES)})")


def _default_resident_layers(mode: str, num_gpus: int) -> int:
    # Single-GPU 768p holds M=32,640 activations + 5.2 GiB Video VAE on one 24 GiB card;
    # keep 1G residency compact (2-4 layers) to prevent CUDACachingAllocator OOM retries
    # while compute latency (5.7-7.8 s/step) completely hides async PCIe layer prefetch.
    if mode in ("off", "exact_shm"):
        return 0
    if mode == "zipscale":
        return 14 if num_gpus >= 2 else 2
    if mode == "zipmp":
        return 16 if num_gpus >= 2 else 2
    if mode == "turbo":
        return 16 if num_gpus >= 2 else 2
    if mode == "turbo_max":
        return 14 if num_gpus >= 2 else 2
    if mode == "rdt":
        return 20 if num_gpus >= 2 else 4
    if mode == "ultrafid":
        return 24 if num_gpus >= 2 else 4
    return 22 if num_gpus >= 2 else 4


def main() -> None:
    default_mode = _normalize_h3_mode(os.environ.get("ZIPINFER_MODE", "auto"))
    ap = argparse.ArgumentParser(description="ZipInfer MiniMax-H3 Single/Dual-GPU Accelerated Diffusion Launcher")
    ap.add_argument("--model-path", default=os.environ.get("ZIPINFER_H3_MODEL", ""), help="Path to MiniMax-H3 weights")
    ap.add_argument("--sglang-bin", default=os.environ.get("ZIPINFER_H3_SGLANG", shutil.which("sglang") or "sglang"))
    ap.add_argument("--mode", default=default_mode, choices=list(_VALID_H3_MODES))
    ap.add_argument("--attn", default="auto", choices=["auto", "exact", "v3_bk128", "v5_int4_full", "v5_int4_h"],
                    help="Optional attention backend override ('auto' uses mode default; 'exact' keeps BF16 FA2)")
    ap.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES (e.g. '1' for single GPU, '0,1' for 2-GPU ZipPipe-SHM)")
    ap.add_argument("--short-edge", type=int, default=768, choices=[256, 384, 768])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--resident-layers", type=int, default=-1, help="DiT resident VRAM layers (-1 = mode- & GPU-aware auto)")
    ap.add_argument("--adaln-cache-path", default="", help="Optional prebuilt AdaLN safetensors cache")
    ap.add_argument("--adaln-cache-dir", default=os.environ.get("ZIPINFER_H3_ADALN_CACHE_DIR", ""),
                    help="Optional directory containing adaln_t2va_{steps}nfe.safetensors")
    ap.add_argument("--adaln-online", action="store_true", help="Enable SGLang online AdaLN caching")
    ap.add_argument("--output-dir", default="", help="Output directory for output.mp4, perf.json, and run.log")
    ap.add_argument("--eval-ref", default="", help="Optional BF16 reference .mp4 for PSNR/SSIM/Audio MAD check")
    ap.add_argument("--out", default="", help="Optional JSON summary output path")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved command & environment without launching")
    args = ap.parse_args()

    if not args.model_path and not args.dry_run:
        ap.error("--model-path (or ZIPINFER_H3_MODEL) is required")

    env = build_h3_env(os.environ, mode=args.mode, gpus=args.gpus, steps=args.steps, attn_override=args.attn)
    num_gpus = len([g for g in args.gpus.split(",") if g.strip()])
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (Path("<OUTPUT_DIR>") if args.dry_run else Path(tempfile.mkdtemp(prefix="zipinfer_h3_")))
    )
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    cfg_json = out_dir / "config.json"
    perf_json = out_dir / "perf.json"
    log_path = out_dir / "run.log"

    resident_layers = (
        args.resident_layers
        if args.resident_layers >= 0
        else _default_resident_layers(args.mode, num_gpus)
    )
    cfg = {
        "model_path": args.model_path or "<MODEL_PATH>",
        "model_variant": "fl2va",
        "attention_backend": "fa",
        "performance_mode": "memory",
        "layerwise_offload_components": ["dit", "text_encoder"],
        "dit_offload_prefetch_size": 1,
        "dit_layerwise_resident_layers": resident_layers,
        "dit_layerwise_residency_policy": "leading",
        "dit_layerwise_residency_lifetime": "forward",
        "enable_torch_compile": False,
        "regional_compile": False,
        "enable_breakable_cuda_graph": False,
        "prompt": args.prompt,
        "task": "t2va",
        "conditions": [],
        "target": {"short_edge": args.short_edge, "aspect_ratio": "16:9", "duration_seconds": args.duration},
        "num_inference_steps": args.steps,
        "flow_shift": 12,
        "audio_flow_shift": 3,
        "seed": args.seed,
        "num_outputs_per_prompt": 1,
        "save_output": True,
    }
    # SGLang forces Cache-DiT OFF whenever quality=="exact"; only set exact for non-step-skipping modes.
    if env.get("SGLANG_CACHE_DIT_ENABLED") != "1":
        cfg["quality"] = "exact"

    adaln_cache_path = args.adaln_cache_path
    if not adaln_cache_path and args.adaln_cache_dir:
        cand = Path(args.adaln_cache_dir) / f"adaln_t2va_{args.steps}nfe.safetensors"
        if cand.is_file():
            adaln_cache_path = str(cand)

    cli_extra: list[str] = []
    if num_gpus > 1:
        cli_extra += ["--num-gpus", str(num_gpus), "--ring-degree", str(num_gpus), "--sp-degree", str(num_gpus)]
    if adaln_cache_path:
        cli_extra += ["--minimax-h3-adaln-cache-path", adaln_cache_path]
    elif args.adaln_online:
        cli_extra += ["--minimax-h3-adaln-online", "--minimax-h3-adaln-plan-width", "2"]

    sglang_entry = args.sglang_bin
    cmd_prefix = [sys.executable, sglang_entry] if os.path.isfile(sglang_entry) else [sglang_entry]
    cmd = [
        *cmd_prefix, "generate",
        "--model-path", args.model_path or "<MODEL_PATH>",
        "--config", str(cfg_json),
        "--perf-dump-path", str(perf_json),
        "--output-path", str(out_dir),
        "--output-file-name", "output.mp4",
        *cli_extra,
    ]

    if args.dry_run:
        plan = {
            "model": "MiniMax-H3",
            "mode": args.mode,
            "gpus": args.gpus,
            "num_gpus": num_gpus,
            "short_edge": args.short_edge,
            "steps": args.steps,
            "cmd": cmd,
            "env": {k: v for k, v in sorted(env.items()) if k.startswith(("ZIPH3_", "SGLANG_CACHE_DIT_", "CUDA_VISIBLE_DEVICES"))},
        }
        print(json.dumps(plan, indent=2))
        return

    cfg_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[ZipInfer-H3] Launching mode={args.mode} gpus={args.gpus} ({args.short_edge}p, {args.steps} NFE)...", flush=True)
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = round(time.perf_counter() - t0, 2)
    log_txt = log_path.read_text(errors="replace")

    out_mp4 = out_dir / "output.mp4"
    if not out_mp4.is_file():
        cands = list(out_dir.glob("*.mp4"))
        out_mp4 = cands[0] if cands else out_mp4

    stages_parsed = parse_stage_timings(log_txt, perf_json)
    dsteps = stages_parsed.get("denoise_steps_s") or []
    cached_steps = sum(1 for dt in dsteps if dt < 1.5) if env.get("SGLANG_CACHE_DIT_ENABLED") == "1" else 0
    computed_steps = max(0, len(dsteps) - cached_steps) if dsteps else args.steps
    attn_stats = None
    m_st = re.search(r"STATS_SUMMARY=(\{.*\})", log_txt)
    if m_st:
        try:
            attn_stats = json.loads(m_st.group(1))
        except Exception:
            pass
    gpu_name = None
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "-i", args.gpus.split(",")[0].strip(), "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        pass
    import hashlib
    import torch as _th

    summary: dict[str, Any] = {
        "model": "MiniMax-H3",
        "mode": args.mode,
        "gpus": args.gpus,
        "num_gpus": num_gpus,
        "gpu_name": gpu_name,
        "torch_version": _th.__version__,
        "cuda_version": _th.version.cuda,
        "short_edge": args.short_edge,
        "steps": args.steps,
        "computed_steps": computed_steps,
        "cached_steps": cached_steps,
        "resident_layers": resident_layers,
        "adaln_mode": "cache_path" if adaln_cache_path else ("online" if args.adaln_online else "none"),
        "prompt_sha256": hashlib.sha256(args.prompt.encode("utf-8")).hexdigest()[:16],
        "seed": args.seed,
        "returncode": proc.returncode,
        "proc_wall_s": wall_s,
        "timing_note": (
            "stages.perf_total_s measures all pipeline generation stages reported by perf.json "
            "(dominated by TextEncoding + Denoising + Decoding plus validation/latent prep); "
            "proc_wall_s additionally includes cold checkpoint load & online weight packing/quantization."
        ),
        "stages": stages_parsed,
        "plugin_stats": attn_stats,
        "env_snapshot": {k: v for k, v in sorted(env.items()) if k.startswith(("ZIPH3_", "SGLANG_CACHE_DIT_"))},
        **_git_meta(),
    }
    if out_mp4.is_file() and args.eval_ref:
        summary["quality"] = evaluate_video_quality(str(out_mp4), args.eval_ref)
        summary["quality"]["ref_basename"] = Path(args.eval_ref).name
    if proc.returncode != 0:
        summary["error_tail"] = log_txt[-2000:]

    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
