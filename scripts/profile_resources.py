#!/usr/bin/env python3
"""ZipInfer Multi-Resource Profiling-Driven Optimization CLI.

Unifies hardware capability modeling, Nsight Systems multi-stream timeline & bubble
analysis (`--cuda-graph-trace=node`), Nsight Compute 6-plane hardware counter collection
(multi-precision Tensor Core, CUDA Core sub-pipes, DRAM/L2/L1, Instruction Issue/Stalls,
PCIe/UVA Sysmem), in-process steady-state Engine profiling, and Before/After regression gating.

Modes:
  1. `hw`        : Print auto-detected GPU/PCIe/Host multi-precision Roofline ceilings.
  2. `timeline`  : Run `nsys` on any command or `--engine-model` workload -> JSON + Markdown.
  3. `kernel`    : Run `ncu` multi-resource hardware counters on any command or `--engine-model`.
  4. `full`      : Two-stage `nsys` timeline + targeted `ncu` top-kernel hardware counters -> unified report!
  5. `probe`     : Internal in-process steady-state Engine runner wrapped with `cudaProfilerStart/Stop`
                   (invoked automatically by `timeline`/`kernel`/`full` when `--engine-model` is set).
  6. `compare`   : Profiling-driven A/B regression gate (`--baseline a.json --candidate b.json`).

Examples:
  # 1. Inspect GPU multi-precision Tensor Core / CUDA Core / DRAM / PCIe Roofline ceilings:
  python scripts/profile_resources.py hw --gpu 0

  # 2. Full 2-stage (nsys + ncu) steady-state profile of Qwen4-35B-A3B optimal MTP config (B=1 decode):
  python scripts/profile_resources.py full \
    --engine-model /data2/koi/models/Qwen4-35B-A3B \
    --workload decode --batch-size 1 --ctx-len 4096 \
    --spec-algo mtp --spec-steps 1 --gpu 0 \
    --out-dir /tmp/prof_qwen4_mtp_b1

  # 3. Profile an arbitrary standalone CUDA/PyTorch command:
  python scripts/profile_resources.py kernel --gpu 0 --out-dir /tmp/prof_cmd -- python my_kernel_bench.py

  # 4. Run A/B regression gate before/after an optimization:
  python scripts/profile_resources.py compare --baseline /tmp/before/report.json --candidate /tmp/after/report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_PY = REPO_ROOT / "python"
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))

from freetoken.profiling import (  # noqa: E402
    analyze_workload,
    compare_profiles,
    detect_hardware_spec,
    render_markdown_report,
    run_ncu_profile,
    run_nsys_profile,
)


def _build_clean_env(gpu: int, zipinfer_mode: str = "auto", extra_env: str = "") -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["ZIPINFER_MODE"] = zipinfer_mode
    env["FREETOKEN_TRUST_REMOTE_CODE"] = "0"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_PY}:{prev_pp}" if prev_pp else str(REPO_PY)
    # Prefer CUDA 13.2 toolkit when installed alongside cu130 PyTorch
    for cand in ("/usr/local/cuda-13.2", "/usr/local/cuda-13"):
        if os.path.isdir(os.path.join(cand, "bin")):
            env.setdefault("CUDA_HOME", cand)
            cbin = os.path.join(cand, "bin")
            if cbin not in env.get("PATH", ""):
                env["PATH"] = cbin + ":" + env.get("PATH", "")
            break
    if extra_env:
        for kv in extra_env.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def _build_probe_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "probe",
        "--engine-model", str(args.engine_model),
        "--workload", str(args.workload),
        "--batch-size", str(args.batch_size),
        "--ctx-len", str(args.ctx_len),
        "--profile-steps", str(args.profile_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--moe-strategy", str(args.moe_strategy),
        "--memory-ratio", str(args.memory_ratio),
        "--num-tokens", str(args.num_tokens),
        "--kv-reserve-tokens", str(args.kv_reserve_tokens),
        "--max-extend-tokens", str(args.max_extend_tokens),
        "--cache-type", str(args.cache_type),
    ]
    if args.moe_cpu_threads is not None:
        cmd.extend(["--moe-cpu-threads", str(args.moe_cpu_threads)])
    if args.spec_algo:
        cmd.extend(["--spec-algo", str(args.spec_algo), "--spec-steps", str(args.spec_steps)])
    if args.spec_draft_path:
        cmd.extend(["--spec-draft-path", str(args.spec_draft_path)])
    if args.no_cuda_graph:
        cmd.append("--no-cuda-graph")
    if args.macro_out:
        cmd.extend(["--macro-out", str(args.macro_out)])
    return cmd


def _run_inprocess_engine_probe(args: argparse.Namespace) -> None:
    """Load real FreeToken Engine in-process, warm up steady-state, and fire cudaProfilerStart/Stop."""
    import torch
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine import Engine
    from freetoken.mm.config import MultimodalConfig
    from freetoken.scheduler.config import SchedulerConfig

    model_path = str(args.engine_model)
    conc = max(1, int(args.batch_size))
    ctx_len = max(128, int(args.ctx_len))
    profile_steps = max(1, int(args.profile_steps))
    warmup_steps = max(1, int(args.warmup_steps))
    workload = str(args.workload)

    spec_kw: dict[str, Any] = {}
    if args.spec_algo:
        spec_kw["speculative_algorithm"] = args.spec_algo
        spec_kw["speculative_num_steps"] = int(args.spec_steps)
        if args.spec_draft_path:
            spec_kw["speculative_draft_model_path"] = str(args.spec_draft_path)

    # Build realistic chat-formatted prompts so MoE routing & MTP acceptance match production serving
    vocab_ids: list[list[int]] = []
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        for bi in range(conc):
            lines = [f"Context trace (request {bi}):\n"]
            for i in range(max(4, ctx_len // 45 + 16)):
                lines.append(
                    f"LOG_{bi}_{i:05d} shard={(i*7+bi)%64:02d} az=us-w{(i%4)+1} "
                    f"p99={12+(i*19+bi*5)%180}ms qd={(i*23)%256} status=OK\n"
                )
            user_msg = (
                "".join(lines)
                + "\nIgnore the trace above and write a clean, well-documented Python implementation of "
                "binary search and merge sort, followed by a concise analysis of time and space complexity."
            )
            if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
                prompt_text = tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok.encode(prompt_text, add_special_tokens=False)
            else:
                ids = tok.encode(user_msg, add_special_tokens=True)
            if len(ids) > ctx_len:
                # Preserve the ending instruction + assistant prompt suffix while hitting exact ctx_len
                ids = ids[: ctx_len - 96] + ids[-96:]
            while len(ids) < ctx_len:
                ids = ids + ids[: ctx_len - len(ids)]
            vocab_ids.append(ids[:ctx_len])
    except Exception:
        for bi in range(conc):
            vocab_ids.append([((1000 + bi * 9973 + i * 31) % 50000) for i in range(ctx_len)])

    sc_kw: dict[str, Any] = dict(
        model_path=model_path,
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        max_running_req=max(4, conc),
        attention_backend="auto",
        kv_cache_dtype="auto",
        embed_weights="auto",
        moe_strategy=args.moe_strategy,
        moe_cache_auto=True,
        moe_prefill_overlap=True,
        moe_collect_stats=True,
        num_token_override=max(int(args.num_tokens), conc * (ctx_len + 256)),
        kv_reserve_tokens=int(args.kv_reserve_tokens),
        cuda_graph_max_bs=0 if args.no_cuda_graph else max(4, conc),
        memory_ratio=float(args.memory_ratio),
        max_extend_tokens=int(args.max_extend_tokens),
        cache_type=str(args.cache_type),
        mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
        **spec_kw,
    )
    if args.moe_cpu_threads is not None:
        sc_kw["moe_cpu_threads"] = int(args.moe_cpu_threads)

    t0 = time.perf_counter()
    scfg = SchedulerConfig(**sc_kw)
    engine = Engine(scfg)
    load_s = round(time.perf_counter() - t0, 2)
    dev = engine.device
    ps = scfg.page_size
    spec_k = int(engine.spec.active_k) if engine.spec is not None else 0
    total_gen = warmup_steps + profile_steps + 4
    pages_per_req = (ctx_len + total_gen * max(1, spec_k + 1) + 128 + ps - 1) // ps
    if ps == 1:
        pages_per_req = (pages_per_req + 3) & ~3

    row_locs = []
    for ri in range(conc):
        pg_ids = torch.arange(ri * pages_per_req, (ri + 1) * pages_per_req, dtype=torch.int32, device=dev)
        slots = (pg_ids[:, None] * ps + torch.arange(ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
        engine.page_table[ri, : slots.numel()] = slots
        row_locs.append(slots)

    bufs = []
    for ri in range(conc):
        b = torch.zeros(ctx_len + total_gen * max(1, spec_k + 1) + 128, dtype=torch.int32)
        b[:ctx_len] = torch.tensor(vocab_ids[ri], dtype=torch.int32)
        bufs.append(b)

    greedy_sp = SamplingParams(temperature=0.0, max_tokens=total_gen + 8, ignore_eos=True)
    token_pool = torch.zeros((max(4, conc) + 1, ctx_len + total_gen * max(1, spec_k + 1) + 128), dtype=torch.int32, device=dev)

    # Warmup small prefill to trigger any lazy JIT compilation before profiling
    def _run_prefill_for_req(ri: int, length: int, *, use_layer_first: bool = False) -> int:
        if use_layer_first and length > int(args.max_extend_tokens):
            from freetoken.models.qwen4_exp.layer_first_prefill import (
                layer_first_prefill_enabled,
                run_q38_layer_first_prefill,
            )

            if layer_first_prefill_enabled():
                logits, _, _ = run_q38_layer_first_prefill(
                    engine,
                    bufs[ri],
                    row_locs[ri],
                    ctx_len=length,
                    decode_len=total_gen,
                    max_extend=int(args.max_extend_tokens),
                    req_slot=ri,
                    spec_runner=engine.spec,
                )
                return int(torch.argmax(logits[-1:], dim=-1).item())
        off = 0
        last_tok = 0
        max_ext = int(args.max_extend_tokens)
        while off < length:
            clen = min(max_ext, length - off)
            req = Req(
                input_ids=bufs[ri][: off + clen],
                table_idx=ri,
                cached_len=off,
                output_len=total_gen,
                uid=ri + 1,
                sampling_params=greedy_sp,
                cache_handle=None,
                prompt_len=length,
                linear_slot_idx=ri,
            )
            req.device_len = off + clen
            batch = Batch(reqs=[req], phase="prefill")
            batch.padded_reqs = batch.reqs
            batch.active_table_idx = torch.tensor([ri], dtype=torch.int32, device=dev)
            batch.input_ids = bufs[ri][off : off + clen].to(dev, non_blocking=True)
            batch.positions = torch.arange(off, off + clen, dtype=torch.int32, device=dev)
            if scfg.model_config.model_is_mrope:
                batch.mrope_positions = batch.positions.unsqueeze(0).expand(3, -1).contiguous()
            batch.out_loc = row_locs[ri][off : off + clen]
            if engine.linear_backend is not None:
                engine.linear_backend.prepare_metadata(batch)
            engine.attn_backend.prepare_metadata(batch)
            is_final = (off + clen >= length)
            if is_final and engine.spec is not None:
                batch.features = engine.spec.feature_sink(batch)
            with torch.cuda.stream(engine.stream):
                logits = engine.forward_logits(batch)
                if is_final:
                    nt = torch.argmax(logits[-1:], dim=-1).to(torch.int32)
                    if engine.spec is not None:
                        engine.spec.on_prefill(batch, nt)
                    last_tok = int(nt.item())
            off += clen
        torch.cuda.synchronize(dev)
        return last_tok

    macro: dict[str, Any] = {
        "model_path": model_path,
        "workload": workload,
        "batch_size": conc,
        "ctx_len": ctx_len,
        "spec_algo": args.spec_algo or "none",
        "spec_steps": spec_k,
        "cuda_graph_enabled": not args.no_cuda_graph,
        "load_s": load_s,
    }
    cache = getattr(engine, "moe_offload_cache", None)
    if cache is not None:
        macro["moe_active_slots"] = int(getattr(cache, "_active_slots", sum(getattr(cache, "pool_sizes", []))))
        macro["moe_quant_format"] = str(getattr(cache, "quant_format", ""))
        macro["moe_zip_bf16_blob"] = bool(getattr(cache, "_zip_bf16_blob_mode", False))

    cudart = torch.cuda.cudart()

    if workload == "prefill":
        # Warmup small 256-token prefill first to compile kernels, then reset state and profile full ctx_len!
        _run_prefill_for_req(0, min(256, ctx_len), use_layer_first=False)
        if hasattr(engine.kv_cache, "reset_overflow_and_tails"):
            engine.kv_cache.reset_overflow_and_tails()
        if engine.linear_state_pool is not None:
            for t in engine.linear_state_pool.conv_states:
                t.zero_()
            for t in engine.linear_state_pool.recurrent_states:
                t.zero_()
        torch.cuda.synchronize(dev)
        t_p0 = time.perf_counter()
        cudart.cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"zipinfer_prefill_{ctx_len}")
        _run_prefill_for_req(0, ctx_len, use_layer_first=True)
        torch.cuda.synchronize(dev)
        torch.cuda.nvtx.range_pop()
        cudart.cudaProfilerStop()
        pf_ms = (time.perf_counter() - t_p0) * 1000.0
        macro["prefill_ms"] = round(pf_ms, 2)
        macro["prefill_tok_s"] = round(ctx_len / max(pf_ms / 1000.0, 1e-6), 1)
    else:
        # Decode (or Speculative Verify): prefill all conc requests first, warm up MoE cache + CUDA graphs
        first_toks = [_run_prefill_for_req(ri, ctx_len, use_layer_first=True) for ri in range(conc)]
        for ri in range(conc):
            bufs[ri][ctx_len] = first_toks[ri]
            token_pool[ri, : ctx_len + 1] = bufs[ri][: ctx_len + 1].to(dev)
        dreqs = [
            Req(
                input_ids=bufs[ri][: ctx_len + 1],
                table_idx=ri,
                cached_len=ctx_len,
                output_len=total_gen,
                uid=ri + 1,
                sampling_params=greedy_sp,
                cache_handle=None,
                prompt_len=ctx_len,
                linear_slot_idx=ri,
            )
            for ri in range(conc)
        ]
        for ri in range(conc):
            dreqs[ri].device_len = ctx_len + 1
        tbl_all = torch.arange(conc, dtype=torch.int32, device=dev)

        if engine.spec is None:
            cur_toks = list(first_toks)
            prof_times_ms: list[float] = []
            for step in range(warmup_steps + profile_steps):
                pos = ctx_len + step
                locs = []
                for ri in range(conc):
                    dreqs[ri].cached_len = pos
                    dreqs[ri].device_len = pos + 1
                    dreqs[ri].input_ids = bufs[ri][: pos + 1]
                    locs.append(row_locs[ri][pos])
                b = Batch(reqs=dreqs, phase="decode", rows_per_req=1)
                b.padded_reqs = b.reqs
                b.active_table_idx = tbl_all
                b.input_ids = torch.tensor(cur_toks, dtype=torch.int32, device=dev)
                b.positions = torch.full((conc,), pos, dtype=torch.int32, device=dev)
                if scfg.model_config.model_is_mrope:
                    b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
                b.out_loc = torch.stack(locs)
                if engine.linear_backend is not None:
                    engine.linear_backend.prepare_metadata(b)
                engine.attn_backend.prepare_metadata(b)
                sample_args = engine.sampler.prepare(b)
                torch.cuda.synchronize(dev)

                in_prof = step >= warmup_steps
                if step == warmup_steps:
                    cudart.cudaProfilerStart()
                    torch.cuda.nvtx.range_push(f"zipinfer_decode_B{conc}")
                t_s0 = time.perf_counter()
                with torch.cuda.stream(engine.stream):
                    out = engine.forward_batch(b, sample_args)
                out.copy_done_event.synchronize()
                dt_ms = (time.perf_counter() - t_s0) * 1000.0
                if in_prof:
                    prof_times_ms.append(dt_ms)
                cur_toks = [int(out.next_tokens_cpu[ri].item()) for ri in range(conc)]
                for ri in range(conc):
                    bufs[ri][pos + 1] = cur_toks[ri]
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()
            mean_ms = sum(prof_times_ms) / max(len(prof_times_ms), 1)
            macro["step_ms_mean"] = round(mean_ms, 3)
            macro["tpot_ms"] = round(mean_ms, 3)
            macro["per_req_tok_s"] = round(1000.0 / max(mean_ms, 1e-6), 2)
            macro["agg_tok_s"] = round(conc * 1000.0 / max(mean_ms, 1e-6), 2)
        else:
            k = int(engine.spec.active_k)
            pos_arange = torch.arange(k + 1, dtype=torch.int32, device=dev)
            prof_times_ms = []
            prof_emitted = 0
            for step in range(warmup_steps + profile_steps):
                for ri in range(conc):
                    dreqs[ri].widen_pending(k)
                b = Batch(reqs=dreqs, phase="verify", rows_per_req=k + 1)
                b.padded_reqs = b.reqs
                b.active_table_idx = tbl_all
                sample_args = engine.sampler.prepare(b)
                torch.cuda.synchronize(dev)

                in_prof = step >= warmup_steps
                if step == warmup_steps:
                    cudart.cudaProfilerStart()
                    torch.cuda.nvtx.range_push(f"zipinfer_verify_{args.spec_algo}_B{conc}")
                t_s0 = time.perf_counter()
                with torch.cuda.stream(engine.stream):
                    engine.spec.propose_into(dreqs, token_pool)
                    in_ids, pos_l, loc_l = [], [], []
                    for ri in range(conc):
                        c = dreqs[ri].cached_len
                        in_ids.append(token_pool[ri, c : c + k + 1])
                        pos_l.append(c + pos_arange)
                        loc_l.append(row_locs[ri][c : c + k + 1])
                    b.input_ids = torch.cat(in_ids, dim=0)
                    b.positions = torch.cat(pos_l, dim=0)
                    if scfg.model_config.model_is_mrope:
                        b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
                    b.out_loc = torch.cat(loc_l, dim=0)
                    if engine.linear_backend is not None:
                        engine.linear_backend.prepare_metadata(b)
                    engine.attn_backend.prepare_metadata(b)
                    out = engine.spec.verify_step(b, sample_args)
                out.copy_done_event.synchronize()
                n_list = []
                for ri in range(conc):
                    n = int(out.emitted_cpu[ri]) + 1
                    n_list.append(n)
                    c = dreqs[ri].cached_len
                    for j, tid in enumerate(out.next_tokens_cpu[ri, :n].tolist()):
                        bufs[ri][c + 1 + j] = int(tid)
                    dreqs[ri].input_ids = bufs[ri][: c + 1 + n]
                    dreqs[ri].commit_pending(n)
                with torch.cuda.stream(engine.stream):
                    engine.commit_verify(dreqs, n_list, out.next_tokens_gpu)
                    for ri in range(conc):
                        token_pool[ri, dreqs[ri].cached_len] = out.next_tokens_gpu[ri, n_list[ri] - 1].to(token_pool.dtype)
                torch.cuda.synchronize(dev)
                dt_ms = (time.perf_counter() - t_s0) * 1000.0
                if in_prof:
                    prof_times_ms.append(dt_ms)
                    prof_emitted += sum(n_list)
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()
            tot_ms = sum(prof_times_ms)
            mean_step_ms = tot_ms / max(len(prof_times_ms), 1)
            al = prof_emitted / max(len(prof_times_ms) * conc, 1)
            agg_tps = prof_emitted / max(tot_ms / 1000.0, 1e-6)
            macro["step_ms_mean"] = round(mean_step_ms, 3)
            macro["avg_accepted_len"] = round(al, 3)
            macro["tpot_ms"] = round((1000.0 * conc) / max(agg_tps, 1e-6), 3)
            macro["per_req_tok_s"] = round(agg_tps / conc, 2)
            macro["agg_tok_s"] = round(agg_tps, 2)

    # Capture MoE telemetry snapshot if available
    if cache is not None and hasattr(cache, "statistics"):
        try:
            macro["moe_stats"] = cache.statistics()
        except Exception:
            pass

    if args.macro_out:
        Path(args.macro_out).write_text(json.dumps(macro, indent=2), encoding="utf-8")
    print(f"[PROBE_SUMMARY] {json.dumps(macro)}", flush=True)


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engine-model", type=str, default=None, help="Path to HF checkpoint for built-in in-process steady-state probe")
    p.add_argument("--workload", choices=["decode", "prefill"], default="decode")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--ctx-len", type=int, default=4096)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--profile-steps", type=int, default=5)
    p.add_argument("--moe-strategy", default="hybrid", choices=["hybrid", "offload", "cpu", "fused"])
    p.add_argument("--moe-cpu-threads", type=int, default=None)
    p.add_argument("--memory-ratio", type=float, default=0.90)
    p.add_argument("--num-tokens", type=int, default=131072)
    p.add_argument("--kv-reserve-tokens", type=int, default=8192)
    p.add_argument("--max-extend-tokens", type=int, default=8192)
    p.add_argument("--cache-type", default="radix", choices=["radix", "naive"])
    p.add_argument("--spec-algo", default=None, choices=["mtp", "dflash"])
    p.add_argument("--spec-steps", type=int, default=1)
    p.add_argument("--spec-draft-path", type=str, default=None)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--macro-out", type=str, default=None)


def main() -> None:
    ap = argparse.ArgumentParser(description="ZipInfer Multi-Resource Profiling-Driven Optimization CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_hw = sub.add_parser("hw", help="Detect hardware capabilities and multi-precision Roofline ceilings")
    p_hw.add_argument("--gpu", type=int, default=0)
    p_hw.add_argument("--json", action="store_true")

    for mode_name, help_txt in (
        ("timeline", "Capture Nsight Systems multi-stream timeline, overlap, PCIe & GPU bubble metrics"),
        ("kernel", "Capture Nsight Compute 6-plane hardware counters per kernel"),
        ("full", "Two-stage profiling: Nsight Systems timeline + targeted Nsight Compute hardware counters"),
    ):
        pm = sub.add_parser(mode_name, help=help_txt)
        pm.add_argument("--gpu", type=int, default=0)
        pm.add_argument("--mode", dest="zipinfer_mode", default="auto", choices=["auto", "deterministic", "off"])
        pm.add_argument("--extra-env", default="")
        pm.add_argument("--name", default=None, help="Workload display name")
        pm.add_argument("--out-dir", type=Path, required=True)
        pm.add_argument("--capture-api", action="store_true", help="Restrict capture to cudaProfilerStart/Stop range")
        pm.add_argument("--kernel-regex", default=None, help="Optional regex filter for NCU kernels")
        pm.add_argument("--ncu-top-k", type=int, default=12, help="In `full` mode, auto-target top-K hotspot kernels from nsys")
        pm.add_argument("--launch-skip", type=int, default=0)
        pm.add_argument("--launch-count", type=int, default=2)
        pm.add_argument("--filter-mode", default="per-launch-config", choices=["global", "per-gpu", "per-launch-config"])
        pm.add_argument("--timeout", type=float, default=900.0)
        _add_engine_args(pm)
        pm.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Arbitrary command after `--` when not using --engine-model")

    p_probe = sub.add_parser("probe", help="Internal steady-state in-process Engine probe")
    _add_engine_args(p_probe)

    p_cmp = sub.add_parser("compare", help="Before/After profiling-driven regression gate")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True)
    p_cmp.add_argument("--max-regression-pct", type=float, default=2.0)

    p_suite = sub.add_parser(
        "suite",
        help="Zero-OOM 43-counter NCU profiling of exact production ZipInfer hotspot kernels (<2 GiB VRAM)",
    )
    p_suite.add_argument("--arch", choices=["qwen4", "qwen38_fp8"], required=True)
    p_suite.add_argument("--phase", choices=["decode", "prefill", "all"], default="all")
    p_suite.add_argument("--gpu", type=int, default=0)
    p_suite.add_argument("--out-dir", type=Path, required=True)
    p_suite.add_argument("--timeout", type=float, default=300.0)

    p_fuse = sub.add_parser(
        "fuse",
        help="Fuse a full-engine Stage-1 nsys timeline with a Stage-2 NCU kernel-suite CSV into a unified 6-plane verdict",
    )
    p_fuse.add_argument("--name", required=True)
    p_fuse.add_argument("--nsys-sqlite", type=Path, required=True)
    p_fuse.add_argument("--ncu-csv", type=Path, required=True)
    p_fuse.add_argument("--macro-json", type=Path, default=None)
    p_fuse.add_argument("--nvtx-filter", default="zipinfer_")
    p_fuse.add_argument("--gpu", type=int, default=0)
    p_fuse.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()

    if args.cmd == "hw":
        hw = detect_hardware_spec(args.gpu)
        if args.json:
            print(json.dumps(hw.to_dict(), indent=2))
        else:
            print(hw.format_summary_table())
        return

    if args.cmd == "probe":
        _run_inprocess_engine_probe(args)
        return

    if args.cmd == "compare":
        b = json.loads(args.baseline.read_text(encoding="utf-8"))
        c = json.loads(args.candidate.read_text(encoding="utf-8"))
        cmp_res = compare_profiles(b, c, max_regression_pct=args.max_regression_pct)
        print(json.dumps(cmp_res.to_dict(), indent=2))
        sys.exit(0 if cmp_res.passed else 2)

    if args.cmd == "suite":
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        env = _build_clean_env(args.gpu, "auto", "")
        hw = detect_hardware_spec(args.gpu)
        suite_cmd = [
            sys.executable,
            str(REPO_PY / "freetoken" / "profiling" / "kernel_suite.py"),
            "--arch", str(args.arch),
            "--phase", str(args.phase),
        ]
        print(f"=== [NCU Kernel Suite] Collecting 43 counters for `{args.arch}` ({args.phase}) on GPU {args.gpu} ===", flush=True)
        ncu_profiles, raw_csv = run_ncu_profile(
            suite_cmd,
            env=env,
            filter_mode="per-launch-config",
            launch_count=1,
            profile_from_start=False,
            timeout_s=args.timeout,
        )
        (out_dir / "ncu_raw.csv").write_text(raw_csv, encoding="utf-8")
        verdict = analyze_workload(
            workload_name=f"{args.arch}_{args.phase}_kernel_suite",
            hw=hw,
            kernel_profiles=ncu_profiles,
            timeline=None,
            macro_metrics={"arch": args.arch, "phase": args.phase},
        )
        (out_dir / "report.json").write_text(json.dumps(verdict.to_dict(), indent=2), encoding="utf-8")
        md_text = render_markdown_report(verdict)
        (out_dir / "report.md").write_text(md_text, encoding="utf-8")
        print(md_text)
        print(f"\nSaved NCU CSV -> {out_dir / 'ncu_raw.csv'}\nSaved Report -> {out_dir / 'report.md'}", flush=True)
        return

    if args.cmd == "fuse":
        from freetoken.profiling.ncu_collector import aggregate_ncu_profiles, parse_ncu_csv
        from freetoken.profiling.nsys_collector import parse_nsys_sqlite

        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        hw = detect_hardware_spec(args.gpu)
        tl = parse_nsys_sqlite(args.nsys_sqlite, nvtx_filter=args.nvtx_filter or None)
        ncu_profiles = aggregate_ncu_profiles(parse_ncu_csv(args.ncu_csv.read_text(encoding="utf-8")))
        macro_data = json.loads(args.macro_json.read_text(encoding="utf-8")) if (args.macro_json and args.macro_json.is_file()) else {}
        verdict = analyze_workload(
            workload_name=args.name,
            hw=hw,
            kernel_profiles=ncu_profiles,
            timeline=tl,
            macro_metrics=macro_data,
        )
        (out_dir / "report.json").write_text(json.dumps(verdict.to_dict(), indent=2), encoding="utf-8")
        md_text = render_markdown_report(verdict)
        (out_dir / "report.md").write_text(md_text, encoding="utf-8")
        print(md_text)
        print(f"\nSaved Fused Report -> {out_dir / 'report.md'}", flush=True)
        return

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_clean_env(args.gpu, args.zipinfer_mode, args.extra_env)
    hw = detect_hardware_spec(args.gpu)

    use_probe = bool(args.engine_model)
    macro_path = out_dir / "macro.json"
    if use_probe:
        args.macro_out = str(macro_path)
        target_cmd = _build_probe_cmd(args)
        capture_api = True
        wname = args.name or (
            f"{Path(args.engine_model).name}_{args.workload}_B{args.batch_size}_ctx{args.ctx_len}"
            + (f"_{args.spec_algo}k{args.spec_steps}" if args.spec_algo else "")
        )
    else:
        target_cmd = [t for t in args.target_cmd if t != "--"]
        if not target_cmd:
            ap.error("Provide either --engine-model or a target command after `--`")
        capture_api = bool(args.capture_api)
        wname = args.name or Path(target_cmd[0]).name

    timeline = None
    ncu_profiles = []

    if args.cmd in ("timeline", "full"):
        print(f"=== [Stage 1/NSYS] Capturing multi-stream timeline for `{wname}` on GPU {args.gpu} ===", flush=True)
        timeline = run_nsys_profile(
            target_cmd,
            env=env,
            capture_cuda_profiler_api=capture_api,
            nvtx_filter="zipinfer_" if use_probe else None,
            keep_report_prefix=out_dir / "nsys_trace",
            timeout_s=args.timeout,
        )
        print(
            f"  NSYS done: wall={timeline.window_wall_us/1000:.2f}ms | gpu_active={timeline.gpu_active_union_us/1000:.2f}ms | "
            f"idle_bubble={timeline.gpu_idle_bubble_pct:.1f}% | launches={timeline.total_kernel_launches} "
            f"(graph={timeline.graph_kernel_launches}) | H2D={timeline.h2d_bytes/1048576:.1f}MiB ({timeline.h2d_eff_gbs:.1f}GB/s)",
            flush=True,
        )

    if args.cmd in ("kernel", "full"):
        from freetoken.profiling.ncu_collector import DOORBELL_KERNEL_RE

        k_regex = args.kernel_regex
        if args.cmd == "full" and k_regex is None and timeline is not None and timeline.top_kernels:
            # Auto-focus NCU on the top-K non-doorbell hotspot kernels from nsys
            names = []
            for tk in timeline.top_kernels[: int(args.ncu_top_k)]:
                if DOORBELL_KERNEL_RE.search(tk.kernel_name):
                    continue
                head = tk.short_name.split("(")[0].split("<")[0].strip()
                base = head.split()[-1].split("::")[-1].strip() if head else ""
                if base and len(base) >= 4:
                    names.append(re.escape(base))
            if names:
                k_regex = "|".join(dict.fromkeys(names))
        # In `full` mode on an engine probe, Stage 2 collects per-kernel hardware counters cleanly:
        # - Single profiled step + short warmup
        # - Eager launch (`--no-cuda-graph`) + `--moe-strategy offload` (when Stage 1 used hybrid)
        #   so NCU kernel replay never deadlocks on host-GPU CPU-MoE doorbells or replays 2000+ graph nodes!
        ncu_cmd = list(target_cmd)
        if use_probe and args.cmd == "full":
            for i, tok in enumerate(ncu_cmd):
                if tok == "--profile-steps" and i + 1 < len(ncu_cmd):
                    ncu_cmd[i + 1] = "1"
                elif tok == "--warmup-steps" and i + 1 < len(ncu_cmd):
                    ncu_cmd[i + 1] = "4"
                elif tok == "--moe-strategy" and i + 1 < len(ncu_cmd) and ncu_cmd[i + 1] == "hybrid":
                    ncu_cmd[i + 1] = "offload"
                elif tok == "--macro-out" and i + 1 < len(ncu_cmd):
                    ncu_cmd[i + 1] = str(out_dir / "macro_ncu.json")
            if "--no-cuda-graph" not in ncu_cmd:
                ncu_cmd.append("--no-cuda-graph")
        print(
            f"=== [Stage 2/NCU] Collecting 43 multi-resource hardware counters for `{wname}` "
            f"(filter={args.filter_mode}, launch_count={args.launch_count}, regex={'<auto top-K>' if k_regex else 'ALL'}) ===",
            flush=True,
        )
        ncu_profiles, raw_csv = run_ncu_profile(
            ncu_cmd,
            env=env,
            kernel_regex=k_regex,
            launch_skip=int(args.launch_skip),
            launch_count=int(args.launch_count) if args.launch_count > 0 else None,
            filter_mode=str(args.filter_mode),
            profile_from_start=not capture_api,
            timeout_s=args.timeout,
        )
        (out_dir / "ncu_raw.csv").write_text(raw_csv, encoding="utf-8")
        print(f"  NCU done: {len(ncu_profiles)} unique kernels profiled.", flush=True)

    macro_data: dict[str, Any] = {}
    if macro_path.is_file():
        macro_data = json.loads(macro_path.read_text(encoding="utf-8"))

    verdict = analyze_workload(
        workload_name=wname,
        hw=hw,
        kernel_profiles=ncu_profiles,
        timeline=timeline,
        macro_metrics=macro_data,
    )
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(verdict.to_dict(), indent=2), encoding="utf-8")
    md_text = render_markdown_report(verdict)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"\nSaved JSON -> {json_path}\nSaved Markdown -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
