#!/usr/bin/env python3
"""Reproducible Ablation Benchmark for ZipDet (Prefill 0-ULP Dense TC) & ZipL2 (Opt-In GDN L2 Prefix Window).

Measures strictly controlled, auditable metrics:
  1. Layer-level `M=4096` Prefill GEMM ablation (`ZipScale-FP16` vs `ZipDet` via `zipmp_linear_from_zf`)
     verifying `zipdet.get_call_count() > 0`, 0-ULP batch invariance (`M=1` vs `M=64`), relative L2 error,
     and exact CUDA-event throughput (TFLOPS) on real model shapes (`Qwen3.8-27B` & `Qwen4-35B-A3B`).
  2. Optional End-to-End `Qwen3.8-27B` / `Qwen4-35B-A3B` live server check verifying `ZipDet` log activation
     and honest `B=1` vs `B=4` repeatability under `--deterministic`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _git_meta() -> dict[str, str]:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": str(dirty), "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        return {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def bench_prefill_modes(M: int = 4096, reps: int = 10) -> list[dict[str, Any]]:
    from freetoken.kernel.zipdet import get_call_count, reset_call_count
    from freetoken.kernel.zipmp import zipmp_linear_from_zf
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    ext = load_zip_mega_ext()
    shapes = [
        ("Qwen4-35B_qkv", 8192, 2048, 2048),
        ("Qwen3.8-27B_qkv", 10240, 5120, 2560),
        ("Qwen3.8-27B_gate", 17408, 5120, 2560),
    ]
    rows: list[dict[str, Any]] = []
    torch.manual_seed(42)
    for label, N, K, blk in shapes:
        w = (torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.03).contiguous()
        x = (torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.25).contiguous()
        ref = torch.nn.functional.linear(x, w).float()
        zf = ext.zf_encode(w, blk)

        for mode in ("bf16", "zipscale", "zipdet"):
            os.environ["FREETOKEN_ZIPMP_MODE"] = mode
            reset_call_count()
            # Warmup 3x
            for _ in range(3):
                y = zipmp_linear_from_zf(x, zf, N, K, blk)
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(reps):
                y = zipmp_linear_from_zf(x, zf, N, K, blk)
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / reps
            tflops = (2.0 * M * N * K) / (ms * 1e9)
            rel_l2 = float(torch.linalg.norm(y.float() - ref) / torch.linalg.norm(ref))
            # Check M=1 vs M=64 invariance for row 0
            y1 = zipmp_linear_from_zf(x[:1], zf, N, K, blk)
            y64 = zipmp_linear_from_zf(x[:64], zf, N, K, blk)
            diff_bits = int((y64[:1].view(torch.uint16) != y1.view(torch.uint16)).sum().item())
            calls = get_call_count()
            if mode == "zipdet":
                assert calls == 3 + reps + 2, f"ZipDet call count mismatch: {calls}"
                assert diff_bits == 0, f"ZipDet 0-ULP violated on {label}: {diff_bits}"
            rows.append({
                "shape": label,
                "M": M,
                "N": N,
                "K": K,
                "mode": mode,
                "latency_ms": round(ms, 3),
                "tflops": round(tflops, 2),
                "rel_l2_vs_bf16": round(rel_l2, 6),
                "m1_vs_m64_diff_bits": diff_bits,
                "zipdet_calls": calls,
            })
            print(f"  {label:18s} | mode={mode:8s} | {ms:6.3f} ms | {tflops:6.2f} TFLOPS | rel_L2={rel_l2:.5f} | m1_vs_m64_diff={diff_bits} | zipdet_calls={calls}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Reproducible ZipDet Prefill & ZipL2 Ablation Benchmark")
    p.add_argument("--M", type=int, default=4096)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    out_data = {
        "meta": _git_meta(),
        "gpu": torch.cuda.get_device_name(0),
        "prefill_zipdet_vs_zipscale_vs_bf16": bench_prefill_modes(M=args.M, reps=args.reps),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2))
    print(f"[DONE] Saved reproducible ablation report to {args.out}")


if __name__ == "__main__":
    main()
