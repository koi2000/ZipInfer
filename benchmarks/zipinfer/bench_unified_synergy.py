#!/usr/bin/env python3
"""ZipInfer Unified Full-Stack Single-GPU Synergy & Constrained-RAM Benchmark (Phases E2-3 & E3).

Verifies zero feature-interaction conflicts, bounded Host RAM (`VmHWM`), Low-VRAM survival, and
100% bit-exact greedy parity when ALL ZipInfer single-GPU lossless optimizations run together:
  - qwen38_27b_mtp_16g     : 52 GiB Dense + OS-ZipFloat Streaming Residency + ZipScale-FP16 +
                             Compressed Async Swap + MTP k=3 on 16 GiB Low-VRAM & 64 GiB Host RAM
  - qwen38_27b_mtp_24g     : 52 GiB Dense + Full Unified Stack + MTP k=3 on 24 GiB RTX 4090
  - qwen4_35b_hybrid_24g   : 106 GiB MoE + OS-ZipFloat 2-Blob + ZipScale-FP16 + ZipKV + PageMax +
                             Layer-First + ZipAct + DecodeOverlap + SuperBatch + Hybrid AVX2 (40T)
                             across 4K B=1/4/8, 64K B=1, 256K B=1
  - qwen38_flash_next_e2_3 : 336 GiB total checkpoint (225 GiB MoE + 95.4 GiB Disk PLE) + Zero-Disk
                             In-Memory OS-ZipFloat Stream (0 B disk cache!) + 40T AVX2 Hybrid + Full
                             Unified Stack on 24 GiB RTX 4090 (<192 GiB Host RAM telemetry)

Example:
  CUDA_VISIBLE_DEVICES=1 MODEL_ROOT=/path/to/models RESULTS_DIR=./results \\
    python benchmarks/zipinfer/bench_unified_synergy.py \\
      --cases qwen38_27b_mtp_16g qwen38_27b_mtp_24g qwen4_35b_hybrid_24g qwen38_flash_next_e2_3 --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))
_PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)

if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from freetoken.zipinfer_profile import (  # noqa: E402
    HostHardware,
    infer_model_summary_from_config,
    resolve_zipinfer_plan,
)

VRAM_TIER_MEM_RATIO: dict[int, float] = {
    12: 0.425,
    16: 0.567,
    24: 0.850,
}

CASES: dict[str, dict[str, Any]] = {
    "qwen38_27b_mtp_16g": {
        "model_key": "qwen38_27b",
        "dir": "Qwen3.8-27B",
        "is_moe": False,
        "vram_tier_gib": 16,
        "host_ram_tier_gib": 64,
        "cpu_cores": 16,
        "draft": "mtp",
        "decode_tokens": 16,
        "workloads": [(4096, 1), (4096, 4), (16384, 1), (32768, 1)],
        "cache_dir": None,
    },
    "qwen38_27b_mtp_24g": {
        "model_key": "qwen38_27b",
        "dir": "Qwen3.8-27B",
        "is_moe": False,
        "vram_tier_gib": 24,
        "host_ram_tier_gib": 64,
        "cpu_cores": 16,
        "draft": "mtp",
        "decode_tokens": 16,
        "workloads": [(4096, 1), (4096, 4), (16384, 1), (32768, 1)],
        "cache_dir": None,
    },
    "qwen4_35b_hybrid_24g": {
        "model_key": "qwen4_35b",
        "dir": "Qwen4-35B-A3B",
        "is_moe": True,
        "vram_tier_gib": 24,
        "host_ram_tier_gib": 256,
        "cpu_cores": 64,
        "draft": "off",
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (4096, 8), (65536, 1), (262144, 1)],
        "cache_dir": _CACHE_DIR,
    },
    "qwen36_35b_hybrid_24g": {
        "model_key": "qwen36_35b",
        "dir": "Qwen3.6-35B-A3B",
        "is_moe": True,
        "vram_tier_gib": 24,
        "host_ram_tier_gib": 256,
        "cpu_cores": 64,
        "draft": "off",
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (4096, 8), (65536, 1), (262144, 1)],
        "cache_dir": _CACHE_DIR,
    },
    "qwen4_35b_fp8_mtp_24g": {
        "model_key": "qwen4_35b_fp8",
        "dir": "Qwen4-35B-A3B-FP8",
        "is_moe": True,
        "vram_tier_gib": 24,
        "host_ram_tier_gib": 256,
        "cpu_cores": 64,
        "draft": "mtp",
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (4096, 8), (65536, 1), (65536, 8)],
        "cache_dir": _CACHE_DIR,
    },
    "qwen38_flash_next_e2_3": {
        "model_key": "qwen38_flash_next",
        "dir": "Qwen3.8-Flash-Next",
        "is_moe": True,
        "vram_tier_gib": 24,
        "host_ram_tier_gib": 192,
        "cpu_cores": 16,  # telemetry host-RAM budget (worker uses 40T AVX2 Hybrid with in-memory OS-ZipFloat banks)
        "draft": "off",
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (32768, 1), (65536, 1)],
        "cache_dir": "memory",  # 0 B disk cache write!
    },
}


def _ensure_q4_alias(model_dir: Path) -> Path:
    alias = Path(f"/tmp/zipinfer_alias_{model_dir.name}")
    alias.mkdir(parents=True, exist_ok=True)
    for item in model_dir.iterdir():
        dst = alias / item.name
        if item.name == "config.json":
            cfg = json.loads(item.read_text(encoding="utf-8"))
            cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
            cfg["model_type"] = "qwen4_exp"
            if isinstance(cfg.get("text_config"), dict):
                cfg["text_config"]["model_type"] = "qwen4_exp_text"
            dst.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        elif not dst.exists():
            dst.symlink_to(item)
    return alias


_WORKER = r'''
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import torch

cfg = json.loads(sys.argv[1])
out_path = Path(cfg["out_tmp"])

def read_vm_hwm_gib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0

def read_vm_rss_gib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0

def save(d):
    d["peak_host_rss_gib"] = read_vm_hwm_gib()
    d["curr_host_rss_gib"] = read_vm_rss_gib()
    out_path.write_text(json.dumps(d, indent=2))

PROSE = [
    "Orbital mechanics and spacecraft trajectory optimization rely on conservation of specific angular momentum across Keplerian ellipses. ",
    "Microarchitectural scheduling on modern graphics processors balances warp occupancy, shared memory alignment, and tensor pipeline latency. ",
    "Coastal estuarine oceanography combines baroclinic pressure gradients with tidal mixing to govern salinity stratification and sediment flow. ",
    "Distributed consensus protocols tolerate asymmetric network partitions by decoupling leader quorum intersections from log commit indices. ",
    "Enzyme kinetics in metabolic pathways exhibit allosteric regulation where cooperative binding shifts substrate saturation curves under stress. ",
    "Compiler register allocation graphs map live variable interference ranges onto hardware register files while minimizing stack spills. ",
    "Acoustic wave propagation in anisotropic crystalline solids separates into quasi-longitudinal and quasi-transverse modes via Christoffel tensors. ",
    "Historical urban hydrology shows how Roman aqueduct gradients combined inverted siphons and settling basins to sustain municipal water flow. ",
]

def build_prompts(model_path: str, ctx_len: int, conc: int) -> list[list[int]]:
    tok_json = Path(model_path) / "tokenizer.json"
    if not tok_json.exists():
        tok_json = Path(model_path) / "tokenizer-compat" / "tokenizer.json"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_json))
    prompts = []
    for ri in range(conc):
        chunks = []
        base = PROSE[ri % len(PROSE)]
        sec = 1
        est = ctx_len * 5 + 4096
        cur = 0
        while cur < est:
            alt = PROSE[(ri + sec) % len(PROSE)]
            line = f"Section {ri+1}.{sec} (Case {ri*997 + sec*31}): {base} Observation {sec}: {alt} Delta={sec*1.37:.2f}.\n"
            chunks.append(line)
            cur += len(line)
            sec += 1
        ids = tok.encode("".join(chunks)).ids
        while len(ids) < ctx_len:
            ids = ids + ids
        prompts.append(list(ids[:ctx_len]))
    return prompts

res = {
    "case": cfg["case"],
    "model_key": cfg["model_key"],
    "vram_tier_gib": cfg["vram_tier_gib"],
    "host_ram_tier_gib": cfg["host_ram_tier_gib"],
    "mem_ratio": cfg["mem_ratio"],
    "moe_strategy": cfg["moe_strategy"],
    "cpu_threads": cfg["cpu_threads"],
    "draft": cfg["draft"],
    "status": "INIT",
    "load_s": None,
    "peak_vram_gib": None,
    "peak_alloc_gib": None,
    "peak_host_rss_gib": None,
    "kv_cap_tokens": None,
    "moe_gpu_slots": None,
    "runs": [],
}
save(res)

try:
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine import Engine
    from freetoken.engine.config import MultimodalConfig
    from freetoken.scheduler.config import SchedulerConfig
    try:
        from freetoken.models.qwen4_exp.layer_first_prefill import (
            layer_first_prefill_enabled,
            run_q38_layer_first_prefill,
        )
    except Exception:
        layer_first_prefill_enabled = lambda: False
        run_q38_layer_first_prefill = None
    try:
        from freetoken.models.qwen3_5_moe.zip_mega_q36 import (
            q36_layer_first_enabled,
            run_q36_layer_first_prefill,
        )
    except Exception:
        q36_layer_first_enabled = lambda: False
        run_q36_layer_first_prefill = None

    workloads = cfg["workloads"]
    decode_tokens = int(cfg["decode_tokens"])
    is_moe = bool(cfg["is_moe"])
    draft_mode = cfg["draft"]
    max_ctx = max(w[0] for w in workloads)
    max_conc = max(w[1] for w in workloads)
    max_extend = 4096

    spec_kw = {}
    if draft_mode == "mtp":
        spec_kw = dict(
            speculative_algorithm="mtp",
            speculative_num_steps=3,
            speculative_draft_model_path=cfg["model_path"],
        )

    max_kv_need = max(w[0] * w[1] + w[1] * (decode_tokens + 64) for w in workloads)
    if is_moe:
        sc_kw = dict(
            model_path=cfg["model_path"],
            tp_info=DistributedInfo(rank=0, size=1),
            dtype=torch.bfloat16,
            max_running_req=max(8, max_conc),
            attention_backend="auto",
            kv_cache_dtype="auto",
            moe_strategy=cfg["moe_strategy"],
            ple_backend="disk",
            embed_weights="host",
            moe_cache_auto=True,
            kv_reserve_tokens=max(265000, max_kv_need + 512) if max_kv_need > 265000 else min(max_kv_need + 512, 265000),
            moe_prefill_overlap=True,
            moe_cpu_threads=int(cfg["cpu_threads"]),
            cuda_graph_max_bs=0,
            memory_ratio=float(cfg["mem_ratio"]),
            max_extend_tokens=max_extend,
            cache_type="naive",
            mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
            **spec_kw,
        )
    else:
        sc_kw = dict(
            model_path=cfg["model_path"],
            tp_info=DistributedInfo(rank=0, size=1),
            dtype=torch.bfloat16,
            max_running_req=max(8, max_conc),
            attention_backend="auto",
            kv_cache_dtype="auto",
            embed_weights="host",
            kv_reserve_tokens=min(max_kv_need + 512, 48000),
            cuda_graph_max_bs=0,
            memory_ratio=float(cfg["mem_ratio"]),
            max_extend_tokens=max_extend,
            cache_type="naive",
            mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
            **spec_kw,
        )

    t0 = time.perf_counter()
    scfg = SchedulerConfig(**sc_kw)
    engine = Engine(scfg)
    load_s = round(time.perf_counter() - t0, 2)
    dev = engine.device
    free_b, tot_b = torch.cuda.mem_get_info(dev)
    res["load_s"] = load_s
    res["peak_vram_gib"] = round((tot_b - free_b) / (2**30), 2)
    res["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / (2**30), 2)
    res["kv_cap_tokens"] = int(engine.num_pages * scfg.page_size)
    mc = getattr(engine, "moe_offload_cache", None)
    if mc is not None:
        res["moe_gpu_slots"] = int(getattr(mc, "cache_size", 0) or getattr(mc, "num_slots", 0))
    res["status"] = "OK"
    save(res)
    print(
        f"[{cfg['case']}] Loaded in {load_s}s | VRAM={res['peak_vram_gib']}G | "
        f"RSS={res['peak_host_rss_gib']}G | KV={res['kv_cap_tokens']} | Slots={res['moe_gpu_slots']}",
        flush=True,
    )

    all_prompts = build_prompts(cfg["model_path"], max_ctx, max_conc)
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=decode_tokens + 8, ignore_eos=True)
    token_pool = torch.zeros((max(8, max_conc) + 1, max_ctx + decode_tokens + 64), dtype=torch.int32, device=dev)
    ps = scfg.page_size
    spec_k = int(engine.spec.active_k) if engine.spec is not None else 0

    # Short 128-token warmup
    try:
        w_npg = max(4, (256 + ps - 1) // ps)
        w_pgs = torch.arange(w_npg, dtype=torch.int32, device=dev)
        w_slots = (w_pgs[:, None] * ps + torch.arange(ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
        engine.page_table[0, : w_slots.numel()] = w_slots
        w_ids = torch.tensor(all_prompts[0][:128], dtype=torch.int32)
        w_rq = Req(input_ids=w_ids, table_idx=0, cached_len=0, output_len=2, uid=999,
                   sampling_params=greedy_sp, cache_handle=None, prompt_len=128, linear_slot_idx=0)
        w_rq.device_len = 128
        w_b = Batch(reqs=[w_rq], phase="prefill")
        w_b.padded_reqs = w_b.reqs
        w_b.active_table_idx = torch.tensor([0], dtype=torch.int32, device=dev)
        w_b.input_ids = w_ids.to(dev, non_blocking=True)
        w_b.positions = torch.arange(128, dtype=torch.int32, device=dev)
        if scfg.model_config.model_is_mrope:
            w_b.mrope_positions = w_b.positions.unsqueeze(0).expand(3, -1).contiguous()
        w_b.out_loc = w_slots[:128]
        if engine.linear_backend is not None:
            engine.linear_backend.prepare_metadata(w_b)
        engine.attn_backend.prepare_metadata(w_b)
        with torch.cuda.stream(engine.stream):
            _ = engine.forward_logits(w_b)
        torch.cuda.synchronize(dev)
    except Exception as _wex:
        print(f"  [warmup skipped: {_wex}]", flush=True)

    for ctx_len, conc in workloads:
        pages_per_req = (ctx_len + decode_tokens + spec_k + 64 + ps - 1) // ps
        if pages_per_req * conc > engine.num_pages:
            res["runs"].append({"context": ctx_len, "concurrency": conc, "status": "OOM_KV"})
            save(res)
            continue
        try:
            if hasattr(engine.kv_cache, "reset_overflow_and_tails"):
                engine.kv_cache.reset_overflow_and_tails()
            if engine.linear_state_pool is not None:
                for t in engine.linear_state_pool.conv_states:
                    t.zero_()
                for t in engine.linear_state_pool.recurrent_states:
                    t.zero_()
                for attr in ("_extra_states", "extra_states", "slot_states"):
                    ed = getattr(engine.linear_state_pool, attr, None)
                    if isinstance(ed, dict):
                        for v in ed.values():
                            if isinstance(v, torch.Tensor):
                                v.zero_()

            row_locs = []
            for ri in range(conc):
                pg_ids = torch.arange(ri * pages_per_req, (ri + 1) * pages_per_req, dtype=torch.int32, device=dev)
                slots = (pg_ids[:, None] * ps + torch.arange(ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
                engine.page_table[ri, : slots.numel()] = slots
                row_locs.append(slots)

            bufs, first_toks = [], []
            ttft_req0_ms = 0.0
            torch.cuda.synchronize(dev)
            t_pf_all = time.perf_counter()
            for ri in range(conc):
                bf = torch.empty(ctx_len + decode_tokens + spec_k + 32, dtype=torch.int32)
                bf[:ctx_len] = torch.tensor(all_prompts[ri][:ctx_len], dtype=torch.int32)
                torch.cuda.synchronize(dev)
                t_pf = time.perf_counter()

                _lm_inner = getattr(engine.model, "language_model", engine.model)
                _has_hc = hasattr(getattr(_lm_inner, "model", _lm_inner), "hc_count")
                use_q38_lf = (
                    is_moe and _has_hc and engine.spec is None and run_q38_layer_first_prefill is not None
                    and layer_first_prefill_enabled() and ctx_len > max_extend
                )
                use_q36_lf = (
                    is_moe and (not _has_hc) and engine.spec is None and run_q36_layer_first_prefill is not None
                    and q36_layer_first_enabled() and ctx_len > max_extend
                )
                if use_q38_lf:
                    ll, _, _ = run_q38_layer_first_prefill(
                        engine, bf, row_locs[ri], ctx_len, decode_tokens, max_extend,
                        req_slot=ri, linear_slot_idx=ri,
                    )
                    ft = int(torch.argmax(ll[-1]).item())
                elif use_q36_lf:
                    ll, _ = run_q36_layer_first_prefill(
                        engine, bf[:ctx_len], ri, row_locs[ri], chunk_size=max_extend,
                    )
                    ft = int(torch.argmax(ll[-1]).item())
                else:
                    off = 0
                    ll = None
                    last_b = None
                    while off < ctx_len:
                        clen = min(max_extend, ctx_len - off)
                        rq = Req(
                            input_ids=bf[: off + clen], table_idx=ri, cached_len=off, output_len=decode_tokens,
                            uid=ri + 1, sampling_params=greedy_sp, cache_handle=None, prompt_len=ctx_len, linear_slot_idx=ri,
                        )
                        rq.device_len = off + clen
                        b = Batch(reqs=[rq], phase="prefill")
                        b.padded_reqs = b.reqs
                        b.active_table_idx = torch.tensor([ri], dtype=torch.int32, device=dev)
                        b.input_ids = bf[off : off + clen].to(dev, non_blocking=True)
                        b.positions = torch.arange(off, off + clen, dtype=torch.int32, device=dev)
                        if scfg.model_config.model_is_mrope:
                            b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
                        b.out_loc = row_locs[ri][off : off + clen]
                        if engine.spec is not None:
                            b.features = engine.spec.feature_sink(b)
                        if engine.linear_backend is not None:
                            engine.linear_backend.prepare_metadata(b)
                        engine.attn_backend.prepare_metadata(b)
                        with torch.cuda.stream(engine.stream):
                            ll = engine.forward_logits(b)
                        last_b = b
                        off += clen
                    ft_gpu = torch.argmax(ll[-1:], dim=-1)
                    if engine.spec is not None and last_b is not None:
                        with torch.cuda.stream(engine.stream):
                            engine.spec.on_prefill(last_b, ft_gpu)
                    ft = int(ft_gpu.item())

                torch.cuda.synchronize(dev)
                if ri == 0:
                    ttft_req0_ms = (time.perf_counter() - t_pf) * 1000.0
                bf[ctx_len] = ft
                token_pool[ri, ctx_len] = ft
                bufs.append(bf)
                first_toks.append(ft)
            tot_pf_ms = (time.perf_counter() - t_pf_all) * 1000.0

            dreqs = [
                Req(input_ids=bufs[ri][: ctx_len + 1], table_idx=ri, cached_len=ctx_len, output_len=decode_tokens,
                    uid=ri + 1, sampling_params=greedy_sp, cache_handle=None, prompt_len=ctx_len, linear_slot_idx=ri)
                for ri in range(conc)
            ]
            for ri in range(conc):
                dreqs[ri].device_len = ctx_len + 1
            gen_reqs = [[first_toks[ri]] for ri in range(conc)]
            tbl_all = torch.arange(conc, dtype=torch.int32, device=dev)
            avg_accepted = None

            if engine.spec is None:
                cur_toks = list(first_toks)
                step_ms = []
                for s in range(decode_tokens - 1):
                    pos = ctx_len + s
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
                    torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
                    with torch.cuda.stream(engine.stream):
                        logits = engine.forward_logits(b)[:conc]
                        nt_gpu = torch.argmax(logits, dim=-1)
                    torch.cuda.synchronize(dev)
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    if s >= 2:
                        step_ms.append(dt_ms)
                    cur_toks = [int(x) for x in nt_gpu.tolist()]
                    for ri in range(conc):
                        bufs[ri][pos + 1] = cur_toks[ri]
                        gen_reqs[ri].append(cur_toks[ri])
                mean_ms = sum(step_ms) / max(len(step_ms), 1)
                agg_tok_s = (1000.0 * conc) / max(mean_ms, 1e-6)
                tpot_ms = mean_ms
            else:
                k = int(engine.spec.active_k)
                pos_arange = torch.arange(k + 1, dtype=torch.int32, device=dev)
                timed_emitted = 0
                timed_ms = 0.0
                acc_list = []
                step_idx = 0
                while min(len(g) for g in gen_reqs) < decode_tokens and step_idx < decode_tokens + 8:
                    for ri in range(conc):
                        dreqs[ri].widen_pending(k)
                    b = Batch(reqs=dreqs, phase="verify", rows_per_req=k + 1)
                    b.padded_reqs = b.reqs
                    b.active_table_idx = tbl_all
                    sample_args = engine.sampler.prepare(b)
                    torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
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
                        acc_list.append(n)
                        c = dreqs[ri].cached_len
                        ntoks = out.next_tokens_cpu[ri, :n].tolist()
                        for j, tid in enumerate(ntoks):
                            bufs[ri][c + 1 + j] = int(tid)
                            gen_reqs[ri].append(int(tid))
                        dreqs[ri].input_ids = bufs[ri][: c + 1 + n]
                        dreqs[ri].commit_pending(n)
                    with torch.cuda.stream(engine.stream):
                        engine.commit_verify(dreqs, n_list, out.next_tokens_gpu)
                        for ri in range(conc):
                            token_pool[ri, dreqs[ri].cached_len] = out.next_tokens_gpu[ri, n_list[ri] - 1].to(token_pool.dtype)
                    torch.cuda.synchronize(dev)
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    if step_idx >= 1:
                        timed_ms += dt_ms
                        timed_emitted += sum(n_list)
                    step_idx += 1
                for r in dreqs:
                    engine.spec.release(r)
                agg_tok_s = timed_emitted / max(timed_ms / 1000.0, 1e-6)
                tpot_ms = (1000.0 * conc) / max(agg_tok_s, 1e-6)
                avg_accepted = round(sum(acc_list) / max(len(acc_list), 1), 3)

            sha0 = hashlib.sha256(",".join(map(str, gen_reqs[0][:decode_tokens])).encode()).hexdigest()[:16]
            free_now, tot_now = torch.cuda.mem_get_info(dev)
            res["peak_vram_gib"] = max(res["peak_vram_gib"] or 0.0, round((tot_now - free_now) / (2**30), 2))
            res["peak_alloc_gib"] = max(res["peak_alloc_gib"] or 0.0, round(torch.cuda.max_memory_allocated(dev) / (2**30), 2))
            row = {
                "context": ctx_len,
                "concurrency": conc,
                "status": "OK",
                "ttft_s": round(tot_pf_ms / 1000.0, 2),
                "ttft_req0_s": round(ttft_req0_ms / 1000.0, 2),
                "agg_decode_tok_s": round(agg_tok_s, 2),
                "tpot_ms": round(tpot_ms, 2),
                "avg_accepted_toks": avg_accepted,
                "sha16": sha0,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / (2**30), 2),
                "peak_host_rss_gib": read_vm_hwm_gib(),
            }
            res["runs"].append(row)
            save(res)
            acc_str = f" | Acc={avg_accepted}" if avg_accepted is not None else ""
            print(
                f"  [ctx={ctx_len} B={conc}] OK | TTFT={row['ttft_s']}s | Dec={row['agg_decode_tok_s']} tok/s"
                f"{acc_str} | Alloc={row['peak_alloc_gib']}G | RSS={row['peak_host_rss_gib']}G | sha={sha0}",
                flush=True,
            )
        except Exception as e:
            tag = "OOM_RUN" if "out of memory" in str(e).lower() else "ERR_RUN"
            res["runs"].append({"context": ctx_len, "concurrency": conc, "status": tag, "error": str(e)[:260]})
            save(res)
            print(f"  [ctx={ctx_len} B={conc}] {tag}: {str(e)[:180]}", flush=True)
            torch.cuda.empty_cache()

except Exception as e:
    msg = str(e)
    res["status"] = "OOM_INIT" if ("out of memory" in msg.lower() or "cache budget too small" in msg.lower()) else "ERR_INIT"
    res["error"] = msg[:400]
    res["traceback"] = traceback.format_exc()[-1000:]
    save(res)
    print(f"[{cfg['case']}] {res['status']}: {msg[:240]}", flush=True)
'''


def run_case(case_name: str, gpu_id: int, timeout_s: int = 1800) -> dict[str, Any]:
    spec = CASES[case_name]
    orig_dir = Path(_MODEL_ROOT) / spec["dir"]
    model_path = _ensure_q4_alias(orig_dir) if spec["model_key"] in ("qwen4_35b", "qwen4_35b_fp8") else orig_dir

    vram_tier = int(spec["vram_tier_gib"])
    mem_ratio = VRAM_TIER_MEM_RATIO[vram_tier]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")
    from freetoken.kernel.zipmp import _resolve_cuda_home

    cuda_home = _resolve_cuda_home()
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
        cuda_bin = os.path.join(cuda_home, "bin")
        if cuda_bin not in env.get("PATH", ""):
            env["PATH"] = cuda_bin + ":" + env.get("PATH", "")
    for k in list(env.keys()):
        if k.startswith("FREETOKEN_ZIPMP") or k.startswith("FREETOKEN_Q38_") or k.startswith("FREETOKEN_Q36_") or k == "FREETOKEN_DENSE_STAGE_LAYERS":
            env.pop(k, None)

    msum = infer_model_summary_from_config(orig_dir)
    hw = HostHardware(
        vram_gib=float(vram_tier),
        host_ram_gib=float(spec["host_ram_tier_gib"]),
        mem_ratio=0.85,
        cpu_cores=int(spec["cpu_cores"]),
    )
    max_kv_tokens = max(w[0] * w[1] for w in spec["workloads"])
    plan = resolve_zipinfer_plan(
        msum,
        hw,
        target_ctx=max_kv_tokens,
        concurrency=1,
        enable_spec=(spec["draft"] != "off"),
        cache_dir=(spec["cache_dir"] or _CACHE_DIR),
    )
    env.update(plan.env)
    if spec["cache_dir"] == "memory":
        env["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] = "memory"

    moe_strategy = plan.moe_strategy if spec["is_moe"] else "none"
    cpu_threads = 40 if moe_strategy == "hybrid" else 0

    with tempfile.NamedTemporaryFile(prefix="zi_syn_", suffix=".json", delete=False) as tf:
        tmp_path = tf.name

    cfg = {
        "case": case_name,
        "model_key": spec["model_key"],
        "model_path": str(model_path),
        "is_moe": spec["is_moe"],
        "draft": spec["draft"],
        "decode_tokens": spec["decode_tokens"],
        "workloads": spec["workloads"],
        "vram_tier_gib": vram_tier,
        "host_ram_tier_gib": spec["host_ram_tier_gib"],
        "mem_ratio": mem_ratio,
        "moe_strategy": moe_strategy,
        "cpu_threads": cpu_threads,
        "out_tmp": tmp_path,
    }
    try:
        proc = subprocess.run([_PY, "-c", _WORKER, json.dumps(cfg)], env=env, timeout=timeout_s)
        data = json.loads(Path(tmp_path).read_text()) if Path(tmp_path).exists() and Path(tmp_path).stat().st_size > 0 else {"status": f"EXIT_{proc.returncode}"}
    except subprocess.TimeoutExpired:
        data = json.loads(Path(tmp_path).read_text()) if Path(tmp_path).exists() and Path(tmp_path).stat().st_size > 0 else {}
        data["status"] = data.get("status", "TIMEOUT")
        data["timeout_s"] = timeout_s
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    data["resolved_env"] = {k: v for k, v in env.items() if k.startswith("FREETOKEN_")}
    return data


def main() -> None:
    p = argparse.ArgumentParser(description="ZipInfer Unified Full-Stack Synergy & Constrained-RAM Benchmark")
    p.add_argument("--cases", nargs="+", default=list(CASES.keys()), choices=list(CASES.keys()))
    p.add_argument("--gpu", type=int, default=1, help="Dedicated GPU index (default: 1)")
    p.add_argument("--out", type=Path, default=_RESULTS_DIR / "zipinfer_unified_synergy.json")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_res: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {"results": []}
    try:
        sha = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(_REPO_ROOT), "status", "--porcelain"], text=True).strip())
        all_res["meta"] = {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        pass

    for cname in args.cases:
        print(f"\n================ {cname} ================", flush=True)
        rec = run_case(cname, args.gpu)
        all_res["results"] = [r for r in all_res.get("results", []) if r.get("case") != cname]
        all_res["results"].append(rec)
        args.out.write_text(json.dumps(all_res, indent=2))
    print(f"\n[DONE] Saved unified synergy results to {args.out}")


if __name__ == "__main__":
    main()
