#!/usr/bin/env python3
"""ZipInfer Smart Hardware-Aware Launcher & Agent/Multimodal Server CLI.

Auto-resolves optimal single-GPU ZipInfer lossless flags across:
  - GPU VRAM tiers (12 / 16 / 24 / 32+ GiB) & architectures (SM86/SM89/SM120 vs SM80/SM90)
  - Host RAM tiers (32 / 64 / 128 / 256+ GiB), Disk PLE, and zero-disk ``--cache-dir memory``
  - Multimodal inputs (Vision / Audio enabled by default via host-streamed encoders on <=24 GiB cards)
  - Agent workflows (OpenAI /v1/chat/completions, /v1/responses, Anthropic /v1/messages,
    Radix multi-turn prefix caching, auto tool-calling & reasoning parsers)
  - Arbitrary context lengths (4K .. 1M) & concurrencies (B = 1 .. 16)

Examples:
  # Preview RTX 4090 plan for Qwen4-35B-A3B (multimodal + agent radix cache, 0 GPU needed):
  python scripts/zipinfer_launch.py --model "$MODEL_ROOT/Qwen4-35B-A3B" --ctx 65536 --concurrency 4 --dry-run

  # Launch production Agent + Multimodal HTTP server (OpenAI + Anthropic Claude Code compatible):
  python scripts/zipinfer_launch.py --model "$MODEL_ROOT/Qwen4-35B-A3B" --host 0.0.0.0 --port 1919 --ctx 65536

  # Serve 336 GiB Qwen3.8-Flash-Next with 0 B extra disk cache on 192 GiB RAM:
  python scripts/zipinfer_launch.py --model "$MODEL_ROOT/Qwen3.8-Flash-Next" --cache-dir memory --ctx 65536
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
    detect_cpu_isa,
    detect_host_ram_gib,
    detect_physical_cpu_cores,
    infer_model_summary_from_config,
    resolve_zipinfer_plan,
)


def _detect_gpu_if_requested(
    vram_override: float | None,
    sm_override: int | None,
    cc_override: str | None,
    gpu_id: int = 0,
) -> tuple[float, int, tuple[int, int]]:
    if vram_override is not None:
        vram = vram_override
        sm = sm_override or (128 if vram >= 24 else (76 if vram >= 16 else 46))
        cc = tuple(int(x) for x in cc_override.split(".")) if cc_override else (8, 9)
        return vram, sm, (cc[0], cc[1])
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3.0,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        vram = round(float(parts[0]) / 1024.0, 1)
        if cc_override:
            cc = tuple(int(x) for x in cc_override.split("."))
        elif len(parts) >= 2 and "." in parts[1]:
            cc = tuple(int(x) for x in parts[1].split("."))
        else:
            cc = (8, 9)
    except Exception:
        vram = 24.0
        cc = tuple(int(x) for x in cc_override.split(".")) if cc_override else (8, 9)
    sm = sm_override or (128 if vram >= 24 else (76 if vram >= 16 else 46))
    return vram, sm, (cc[0], cc[1])


def build_launch_env(
    base_env: dict[str, str],
    plan_env: dict[str, str],
    *,
    gpu: int | None = None,
    enable_l2: bool = False,
    no_l2_persist: bool = False,
    deterministic: bool = False,
) -> dict[str, str]:
    """Build the final child-process environment with strict precedence:
    explicit CLI flags > planner defaults > inherited caller environment."""
    import glob
    import shutil

    full_env = dict(base_env)
    if gpu is not None:
        full_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if _REPO_PY.is_dir():
        prev_pp = full_env.get("PYTHONPATH", "")
        full_env["PYTHONPATH"] = f"{_REPO_PY}:{prev_pp}" if prev_pp else str(_REPO_PY)
    cuda_home = full_env.get("CUDA_HOME") or full_env.get("CUDA_PATH")
    if not cuda_home:
        torch_major = None
        try:
            import torch as _torch
            if getattr(_torch.version, "cuda", None):
                torch_major = str(_torch.version.cuda).split(".")[0]
        except Exception:
            pass
        if torch_major:
            cands = sorted(glob.glob(f"/usr/local/cuda-{torch_major}.*"), reverse=True)
            for cand in cands:
                if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
                    cuda_home = cand
                    break
        if not cuda_home and shutil.which("nvcc") is None and os.path.isfile("/usr/local/cuda/bin/nvcc"):
            cuda_home = "/usr/local/cuda"
    if cuda_home and os.path.isdir(os.path.join(cuda_home, "bin")):
        full_env["CUDA_HOME"] = cuda_home
        full_env["PATH"] = os.path.join(cuda_home, "bin") + ":" + full_env.get("PATH", "")

    # Scrub stale legacy per-kernel FREETOKEN_* flags so unified ZIPINFER_MODE is authoritative
    _legacy_scrub = (
        "FREETOKEN_ZIPMP", "FREETOKEN_ZIPMP_MODE", "FREETOKEN_ZIPMP_MOE",
        "FREETOKEN_ZIPMP_MOE_SUPERBATCH", "FREETOKEN_ZIPMP_DENSE_ZF",
        "FREETOKEN_ZIPMP_SWAP", "FREETOKEN_ZIPMP_STREAM_LOAD",
        "FREETOKEN_Q38_ZIP_DENSE", "FREETOKEN_Q38_ZIP_MEGA", "FREETOKEN_Q36_ZIP_DENSE",
        "FREETOKEN_Q38_ZIP_BF16_MOE", "FREETOKEN_Q38_LAYER_FIRST_PREFILL",
        "FREETOKEN_Q36_LAYER_FIRST", "FREETOKEN_Q38_TC_PAGEMAX", "FREETOKEN_Q38_ZIP_ACT",
        "FREETOKEN_Q38_DECODE_OVERLAP", "FREETOKEN_Q38_VERIFY_OPT",
    )
    for k in _legacy_scrub:
        full_env.pop(k, None)

    user_tunable_keys = {"ZIPINFER_KV_TIER", "FREETOKEN_Q36_ZIP_KV", "FREETOKEN_Q38_ZIP_KV"}
    for k, v in plan_env.items():
        if k in user_tunable_keys and k in full_env and full_env[k].strip() != "":
            continue
        full_env[k] = v
    if no_l2_persist or not enable_l2:
        full_env["FREETOKEN_ZIP_L2_PERSIST"] = "0"
    if deterministic:
        full_env["ZIPINFER_MODE"] = "deterministic"
    return full_env


def main() -> None:
    p = argparse.ArgumentParser(description="ZipInfer Hardware-Aware Single-GPU Agent & Multimodal Server Launcher")
    p.add_argument("--model", required=True, type=Path, help="Path to HuggingFace BF16/FP8 checkpoint directory")
    p.add_argument("--host", type=str, default="127.0.0.1", help="HTTP server bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=1919, help="HTTP server bind port (default: 1919)")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer/Anthropic API key")
    p.add_argument("--served-model-name", type=str, default=None, help="Public model ID exposed in /v1/models")
    p.add_argument("--gpu", type=int, default=None, help="Dedicated CUDA GPU index (sets CUDA_VISIBLE_DEVICES)")
    p.add_argument("--ctx", type=int, default=None, help="Target context length (default: auto = full model native context under Unified VMM)")
    p.add_argument("--kv-tier", choices=["auto", "vram_zip", "host_zip", "raw_host", "off"], default="auto", help="KV placement mode: 'auto' enables Unified VMM dynamic pooling (default); static tiers for A/B only")
    p.add_argument("--concurrency", type=int, default=2, help="Target concurrent batch size (default: 2)")
    p.add_argument("--cache-type", choices=["radix", "naive"], default="radix", help="Prefix cache mode (default: radix for agents)")
    p.add_argument("--mm-encoder-weights", choices=["auto", "host", "gpu"], default="auto", help="Multimodal encoder placement (default: auto)")
    p.add_argument("--text-only", action="store_true", help="Disable multimodal Vision/Audio encoders (--text-model-only)")
    p.add_argument("--vram-gib", type=float, default=None, help="Override GPU VRAM in GiB (e.g., 12, 16, 24)")
    p.add_argument("--host-ram-gib", type=float, default=None, help="Override Host RAM in GiB (e.g., 32, 64, 128)")
    p.add_argument("--sm-count", type=int, default=None, help="Override GPU SM count (default: auto)")
    p.add_argument("--cc", type=str, default=None, help="Override CUDA compute capability, e.g. '8.9' or '9.0'")
    p.add_argument("--mem-ratio", "--memory-ratio", dest="mem_ratio", type=float, default=0.85, help="GPU VRAM budget ratio (default: 0.85)")
    p.add_argument("--green-pd", action="store_true", help="Enable SM-rebalanced Elastic Green Context P/D")
    p.add_argument("--spec", action="store_true", help="Budget for speculative drafting (MTP / DFlash2)")
    p.add_argument("--deterministic", action="store_true", help="Enable ZipDet 0-ULP dense TC linear GEMMs + --router-batch-invariant + pure-GPU MoE offload + FREETOKEN_ZIPMP_MOE=0 (note: offloaded LRU MoEs may still drift 1-ULP while cache warms)")
    p.add_argument("--l2-persist", action="store_true", help="Opt-in experimental ZipL2 hardware L2 prefix window (~24.8 MiB prefix of GDN recurrent state)")
    p.add_argument("--no-l2-persist", action="store_true", help="Explicitly disable ZipL2 hardware L2 prefix window (overrides inherited FREETOKEN_ZIP_L2_PERSIST)")
    p.add_argument("--cache-dir", type=str, default="~/.cache/freetoken/zf_bf16_cache", help="MoE OS-ZipFloat cache dir (or 'memory' for 0 B disk)")
    p.add_argument("--dry-run", action="store_true", help="Print resolved ZipInfer plan & command without launching")
    p.add_argument("--json", action="store_true", help="Output plan as JSON (with --dry-run)")
    args, extra_cli = p.parse_known_args()

    detect_gpu = args.gpu if args.gpu is not None else 0
    vram, sm, cc = _detect_gpu_if_requested(args.vram_gib, args.sm_count, args.cc, gpu_id=detect_gpu)
    host_ram = args.host_ram_gib if args.host_ram_gib is not None else detect_host_ram_gib()
    hw = HostHardware(
        vram_gib=vram,
        host_ram_gib=host_ram,
        sm_count=sm,
        compute_capability=cc,
        cpu_cores=detect_physical_cpu_cores(),
        cpu_isa=detect_cpu_isa(),
        mem_ratio=args.mem_ratio,
    )
    model = infer_model_summary_from_config(args.model)
    enable_l2 = bool(args.l2_persist) and not bool(args.no_l2_persist)
    plan = resolve_zipinfer_plan(
        model,
        hw,
        target_ctx=args.ctx,
        concurrency=args.concurrency,
        enable_green_pd=args.green_pd,
        enable_spec=args.spec,
        cache_dir=args.cache_dir,
        cache_type=args.cache_type,
        multimodal=not args.text_only,
        mm_encoder_weights=args.mm_encoder_weights,
        deterministic=args.deterministic,
        enable_l2_persist=enable_l2,
        kv_tier_override=(None if args.kv_tier == "auto" else args.kv_tier),
    )

    server_flags = [
        "--model-path", str(args.model),
        "--host", args.host,
        "--port", str(args.port),
        "--max-running-requests", str(max(4, args.concurrency)),
    ]
    if args.api_key:
        server_flags.extend(["--api-key", args.api_key])
    if args.served_model_name:
        server_flags.extend(["--served-model-name", args.served_model_name])

    cmd = [sys.executable, "-m", "freetoken", *server_flags, *plan.cli_flags, *extra_cli]

    if args.dry_run:
        redacted_cmd: list[str] = []
        skip_next = False
        for tok in cmd:
            if skip_next:
                redacted_cmd.append("***")
                skip_next = False
                continue
            redacted_cmd.append(tok)
            if tok == "--api-key":
                skip_next = True
        if args.json:
            out_d = plan.to_dict()
            out_d["cmd"] = redacted_cmd
            print(json.dumps(out_d, indent=2))
            return
        ctx_tag = "model native" if args.ctx is None else "requested"
        print(f"=== ZipInfer Auto-Compatibility Plan ({model.name}) ===")
        print(f"  Hardware    : {hw.vram_gib:.1f} GiB VRAM (usable {hw.usable_vram_gib:.1f} GiB, SM{cc[0]}{cc[1]}, {hw.sm_count} SMs) | {hw.host_ram_gib:.0f} GiB RAM | {hw.cpu_cores} physical cores")
        print(f"  Server      : http://{args.host}:{args.port} (OpenAI + Anthropic /v1/messages) | PrefixCache={args.cache_type} | Vision={'ON' if (model.has_vision and not args.text_only) else 'OFF'}")
        print(f"  Workload    : ctx={plan.target_ctx:,} ({ctx_tag}) | concurrency B={args.concurrency} | GreenPD={plan.green_pd_split} | ZipL2={plan.env.get('FREETOKEN_ZIP_L2_PERSIST', '0')}")
        if model.is_moe:
            kv_desc = (
                f"{plan.kv_tier} (Unified VMM: dynamic 2 MiB slabs + full-context host backing)"
                if plan.kv_tier == "vmm_hybrid"
                else plan.kv_tier
            )
            print(f"  MoE Strategy: {plan.moe_strategy} | KV Tier={kv_desc} | Est. GPU Slots={plan.predicted_moe_slots} | Prefetch K*={plan.prefetch_k}")
        else:
            print(f"  Dense Split : {plan.resident_dense_layers} resident compressed layers / {plan.staged_dense_layers} host-staged layers")
        print(f"  Speculation : {'RECOMMENDED' if plan.spec_recommended else 'GATE OFF'} ({plan.spec_reason})")
        for w in plan.warnings:
            print(f"  [NOTICE] {w}")
        env_prefix = " \\\n  ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(plan.env.items()))
        print("\nResolved Command:\n")
        print(f"  {env_prefix} \\\n  " + " ".join(shlex.quote(c) for c in redacted_cmd))
        return

    full_env = build_launch_env(
        os.environ,
        plan.env,
        gpu=args.gpu,
        enable_l2=enable_l2,
        no_l2_persist=args.no_l2_persist,
        deterministic=args.deterministic,
    )
    os.execvpe(cmd[0], cmd, full_env)


if __name__ == "__main__":
    main()
