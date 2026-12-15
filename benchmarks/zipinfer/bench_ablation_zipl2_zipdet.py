#!/usr/bin/env python3
"""Reproducible Ablation Benchmark for ZipDet (Prefill 0-ULP Dense TC) & ZipL2 (Opt-In GDN L2 Prefix Window).

Measures strictly controlled, auditable GPU micro-ablations (zero unimplemented claims):
  1. Layer-level `M=4096` Prefill GEMM ablation (`bf16` vs `zipscale` vs `zipdet` vs dense `exact` via
     `zipmp_linear_from_zf`) verifying `zipdet.get_call_count() > 0`, 0-ULP batch invariance (`M=1` vs `M=64`),
     relative L2 error, and per-rep CUDA-event mean/median/std latency & TFLOPS on real model shapes.
  2. Alternating A/B `ZipL2` hardware L2 persistence micro-ablation (`n=20` interleaved OFF/ON rounds)
     on the realistic `Qwen4-35B-A3B` FP32 `LinearStatePool.recurrent_states` geometry
     `[30, 25, 32, 128, 128]` (`1,500 MiB`), comparing repeated access latency on BOTH:
       (a) the pinned `24.8 MiB` (`1.65%`) prefix slice (with L2 streaming pollution in between), and
       (b) a full `1,500 MiB` pool sweep (where `98.35%` falls outside the L2 prefix window).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _git_meta() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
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

        for mode in ("bf16", "zipscale", "zipdet", "exact"):
            os.environ["FREETOKEN_ZIPMP_MODE"] = mode
            reset_call_count()
            for _ in range(3):
                y = zipmp_linear_from_zf(x, zf, N, K, blk)
            torch.cuda.synchronize()
            times_ms: list[float] = []
            for _ in range(reps):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                y = zipmp_linear_from_zf(x, zf, N, K, blk)
                e.record()
                torch.cuda.synchronize()
                times_ms.append(float(s.elapsed_time(e)))
            med_ms = statistics.median(times_ms)
            mean_ms = statistics.mean(times_ms)
            std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
            tflops = (2.0 * M * N * K) / (med_ms * 1e9)
            rel_l2 = float(torch.linalg.norm(y.float() - ref) / torch.linalg.norm(ref))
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
                "reps": reps,
                "median_ms": round(med_ms, 3),
                "mean_ms": round(mean_ms, 3),
                "std_ms": round(std_ms, 3),
                "tflops": round(tflops, 2),
                "rel_l2_vs_bf16": round(rel_l2, 6),
                "m1_vs_m64_diff_bits": diff_bits,
                "zipdet_calls": calls,
            })
            print(
                f"  {label:18s} | mode={mode:8s} | med={med_ms:6.3f}±{std_ms:.3f} ms | {tflops:6.2f} TFLOPS | "
                f"rel_L2={rel_l2:.5f} | m1_vs_m64_diff={diff_bits} | zipdet_calls={calls}",
                flush=True,
            )
    return rows


def bench_zipl2_ablation(rounds: int = 20) -> dict[str, Any]:
    """Alternating A/B (OFF/ON) latency micro-ablation on realistic 1,500 MiB FP32 GDN recurrent state pool."""
    from freetoken.kernel.zip_l2 import pin_tensor_in_l2, reset_l2_persistence

    stream = torch.cuda.current_stream()
    rec_pool = torch.randn((30, 25, 32, 128, 128), dtype=torch.float32, device="cuda")
    # 128 MiB streaming buffer larger than the 72 MiB RTX 4090 L2 to create realistic inter-step cache pressure
    pollute = torch.randn((32 * 1024 * 1024,), dtype=torch.float32, device="cuda")

    pin_info = pin_tensor_in_l2(rec_pool, stream=stream)
    prefix_elems = int((pin_info["pinned_mib"] * 1024 * 1024) // 4)
    prefix_view = rec_pool.view(-1)[:prefix_elems]
    reset_l2_persistence(stream=stream)
    torch.cuda.synchronize()

    def _measure_prefix_and_full() -> tuple[float, float]:
        # (a) Pollute L2 with 128 MiB stream, then sum the 24.8 MiB prefix slice twice
        _ = pollute.sum()
        s1 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        s1.record(stream)
        _ = prefix_view.sum()
        e1.record(stream)

        # (b) Full 1,500 MiB pool sweep (98.35% outside the 24.8 MiB prefix window)
        s2 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        s2.record(stream)
        _ = rec_pool.sum()
        e2.record(stream)
        torch.cuda.synchronize()
        return float(s1.elapsed_time(e1)), float(s2.elapsed_time(e2))

    # Warmup
    for _ in range(3):
        _measure_prefix_and_full()

    pref_off: list[float] = []
    pref_on: list[float] = []
    full_off: list[float] = []
    full_on: list[float] = []

    for r in range(rounds):
        order = ("off", "on") if (r % 2 == 0) else ("on", "off")
        for state in order:
            if state == "on":
                pin_tensor_in_l2(rec_pool, stream=stream)
                # Touch prefix once under PERSISTING policy before measuring post-pollution retention
                _ = prefix_view.sum()
                p_ms, f_ms = _measure_prefix_and_full()
                pref_on.append(p_ms)
                full_on.append(f_ms)
            else:
                reset_l2_persistence(stream=stream)
                _ = prefix_view.sum()
                p_ms, f_ms = _measure_prefix_and_full()
                pref_off.append(p_ms)
                full_off.append(f_ms)

    reset_l2_persistence(stream=stream)
    del rec_pool, pollute
    torch.cuda.empty_cache()

    def _summ(off_v: list[float], on_v: list[float]) -> dict[str, float]:
        med_off = statistics.median(off_v)
        med_on = statistics.median(on_v)
        return {
            "off_median_ms": round(med_off, 4),
            "off_mean_ms": round(statistics.mean(off_v), 4),
            "off_std_ms": round(statistics.stdev(off_v), 4),
            "on_median_ms": round(med_on, 4),
            "on_mean_ms": round(statistics.mean(on_v), 4),
            "on_std_ms": round(statistics.stdev(on_v), 4),
            "median_delta_pct": round(100.0 * (med_off - med_on) / max(med_off, 1e-6), 2),
        }

    res = {
        "rounds_interleaved_ab": rounds,
        "window_info": pin_info,
        "prefix_24m_after_128m_pollution": _summ(pref_off, pref_on),
        "full_1500m_pool_sweep": _summ(full_off, full_on),
    }
    print(
        f"  ZipL2 A/B ({rounds} interleaved rounds, {pin_info['pinned_mib']:.1f}/{pin_info['tensor_mib']:.1f} MiB = "
        f"{pin_info['window_coverage_pct']:.2f}% prefix): "
        f"prefix_24m {res['prefix_24m_after_128m_pollution']['off_median_ms']}->{res['prefix_24m_after_128m_pollution']['on_median_ms']} ms "
        f"({res['prefix_24m_after_128m_pollution']['median_delta_pct']:+.2f}%) | "
        f"full_1500m {res['full_1500m_pool_sweep']['off_median_ms']}->{res['full_1500m_pool_sweep']['on_median_ms']} ms "
        f"({res['full_1500m_pool_sweep']['median_delta_pct']:+.2f}%)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Reproducible ZipDet Prefill & ZipL2 Alternating A/B Micro-Ablation")
    p.add_argument("--M", type=int, default=4096)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--l2-rounds", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    out_data = {
        "meta": _git_meta(),
        "gpu": torch.cuda.get_device_name(0),
        "prefill_zipdet_vs_zipscale_vs_bf16": bench_prefill_modes(M=args.M, reps=args.reps),
        "zipl2_interleaved_ab_micro_ablation": bench_zipl2_ablation(rounds=args.l2_rounds),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2))
    print(f"[DONE] Saved reproducible ablation report to {args.out}")


if __name__ == "__main__":
    main()
