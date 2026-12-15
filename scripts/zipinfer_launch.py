#!/usr/bin/env python3
"""ZipInfer Smart Hardware-Aware Launcher & Dry-Run Profile Planner.

Auto-resolves optimal single-GPU ZipInfer lossless flags for your GPU VRAM (12/16/24/32+ GiB),
Host RAM (32/64/128/256+ GiB), target context length (4K..1M), and concurrency (B=1..16).

Examples:
  # Preview optimal RTX 4090 (24 GiB) plan for Qwen4-35B-A3B at 256K context (pure CPU dry-run):
  python scripts/zipinfer_launch.py --model /path/to/Qwen4-35B-A3B --ctx 262144 --concurrency 1 --dry-run

  # Preview low-VRAM (16 GiB RTX 4080) + 64 GiB RAM plan for 52 GiB Qwen3.8-27B:
  python scripts/zipinfer_launch.py --model /path/to/Qwen3.8-27B --vram-gib 16 --host-ram-gib 64 --ctx 16384 --dry-run

  # Launch ft serve directly with all auto-resolved ZipInfer optimizations:
  python scripts/zipinfer_launch.py --model /path/to/Qwen3.8-27B --ctx 32768 --concurrency 4
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

_REPO_PY = Path(__file__).resolve().parents[1] / "python"
if _REPO_PY.is_dir() and str(_REPO_PY) not in sys.path:
    sys.path.insert(0, str(_REPO_PY))

from freetoken.zipinfer_profile import (  # noqa: E402
    HostHardware,
    detect_host_ram_gib,
    infer_model_summary_from_config,
    resolve_zipinfer_plan,
)


def _detect_gpu_if_requested(vram_override: float | None, sm_override: int | None, cc_override: str | None) -> tuple[float, int, tuple[int, int]]:
    if vram_override is not None:
        vram = vram_override
        sm = sm_override or (128 if vram >= 24 else (76 if vram >= 16 else 46))
        cc = tuple(int(x) for x in cc_override.split(".")) if cc_override else (8, 9)
        return vram, sm, (cc[0], cc[1])
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3.0,
        ).strip()
        vram = round(float(out.splitlines()[0]) / 1024.0, 1)
    except Exception:
        vram = 24.0
    sm = sm_override or (128 if vram >= 24 else (76 if vram >= 16 else 46))
    cc = tuple(int(x) for x in cc_override.split(".")) if cc_override else (8, 9)
    return vram, sm, (cc[0], cc[1])


def main() -> None:
    p = argparse.ArgumentParser(description="ZipInfer Hardware-Aware Single-GPU Launcher & Planner")
    p.add_argument("--model", required=True, type=Path, help="Path to HuggingFace BF16/FP8 checkpoint directory")
    p.add_argument("--ctx", type=int, default=4096, help="Target context length (e.g., 4096, 65536, 262144, 1048576)")
    p.add_argument("--concurrency", type=int, default=1, help="Target concurrent batch size (e.g., 1, 2, 4, 8)")
    p.add_argument("--vram-gib", type=float, default=None, help="Override GPU VRAM in GiB (e.g., 12, 16, 24)")
    p.add_argument("--host-ram-gib", type=float, default=None, help="Override Host RAM in GiB (e.g., 32, 64, 128)")
    p.add_argument("--sm-count", type=int, default=None, help="Override GPU SM count (default: auto)")
    p.add_argument("--cc", type=str, default=None, help="Override CUDA compute capability, e.g. '8.9' or '9.0'")
    p.add_argument("--mem-ratio", type=float, default=0.85, help="GPU VRAM budget ratio (default: 0.85)")
    p.add_argument("--green-pd", action="store_true", help="Enable SM-rebalanced Elastic Green Context P/D")
    p.add_argument("--spec", action="store_true", help="Budget for speculative drafting (MTP / DFlash2)")
    p.add_argument("--cache-dir", type=str, default="~/.cache/freetoken/zf_bf16_cache", help="MoE OS-ZipFloat cache dir")
    p.add_argument("--dry-run", action="store_true", help="Print resolved ZipInfer plan & command without launching")
    p.add_argument("--json", action="store_true", help="Output plan as JSON (with --dry-run)")
    args, extra_cli = p.parse_known_args()

    vram, sm, cc = _detect_gpu_if_requested(args.vram_gib, args.sm_count, args.cc)
    host_ram = args.host_ram_gib if args.host_ram_gib is not None else detect_host_ram_gib()
    hw = HostHardware(
        vram_gib=vram,
        host_ram_gib=host_ram,
        sm_count=sm,
        compute_capability=cc,
        cpu_cores=os.cpu_count() or 16,
        mem_ratio=args.mem_ratio,
    )
    model = infer_model_summary_from_config(args.model)
    plan = resolve_zipinfer_plan(
        model,
        hw,
        target_ctx=args.ctx,
        concurrency=args.concurrency,
        enable_green_pd=args.green_pd,
        enable_spec=args.spec,
        cache_dir=args.cache_dir,
    )

    cmd = ["ft", "serve", str(args.model), *plan.cli_flags, *extra_cli]
    if args.dry_run:
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
            return
        print(f"=== ZipInfer Auto-Compatibility Plan ({model.name}) ===")
        print(f"  Hardware    : {hw.vram_gib:.1f} GiB VRAM (usable {hw.usable_vram_gib:.1f} GiB, SM{cc[0]}{cc[1]}, {hw.sm_count} SMs) | {hw.host_ram_gib:.0f} GiB RAM")
        print(f"  Workload    : ctx={args.ctx:,} | concurrency B={args.concurrency} | GreenPD={plan.green_pd_split}")
        if model.is_moe:
            print(f"  MoE Strategy: {plan.moe_strategy} | KV Tier={plan.kv_tier} | Est. GPU Slots={plan.predicted_moe_slots} | Prefetch K*={plan.prefetch_k}")
        else:
            print(f"  Dense Split : {plan.resident_dense_layers} resident compressed layers / {plan.staged_dense_layers} host-staged layers")
        print(f"  Speculation : {'RECOMMENDED' if plan.spec_recommended else 'GATE OFF'} ({plan.spec_reason})")
        for w in plan.warnings:
            print(f"  [NOTICE] {w}")
        env_prefix = " \\\n  ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(plan.env.items()))
        print("\nResolved Command:\n")
        print(f"  {env_prefix} \\\n  " + " ".join(shlex.quote(c) for c in cmd))
        return

    full_env = os.environ.copy()
    if os.path.isdir("/usr/local/cuda-13.2/bin"):
        full_env["CUDA_HOME"] = "/usr/local/cuda-13.2"
        full_env["PATH"] = "/usr/local/cuda-13.2/bin:" + full_env.get("PATH", "")
    full_env.update(plan.env)
    os.execvpe(cmd[0], cmd, full_env)


if __name__ == "__main__":
    main()
