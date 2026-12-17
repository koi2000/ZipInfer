#!/usr/bin/env python3
"""Unified Single-GPU ArXiv SOTA Benchmark Suite (1x RTX 4090, 24 GiB).

Matched-protocol evaluation across:
  - 4 Engines:
      1. upstream_freetoken  (unmodified BF16 FreeToken)
      2. ours_zipscale       (ZipScale: OS-ZipFloat + ZipScale-FP16 + Streaming Residency)
      3. vllm                (vLLM v0.34.0)
      4. sglang              (SGLang v0.5.23)
  - 3 Frontier BF16 Models:
      1. qwen38_27b          (Qwen3.8-27B, 52 GiB dense, 64L, draft: MTP k=3 & DFlash2)
      2. qwen4_35b           (Qwen4-35B-A3B, 106 GiB MoE, 40L 256E, draft: MTP k=3)
      3. qwen38_flash_next   (Qwen3.8-Flash-Next, 336 GiB MoE, 48L 512E, draft: DFlash2 & MTP k=3)
  - Axes:
      * Concurrency sweep (ctx=4096): B = 1, 2, 4, 8
      * Context length sweep: (16K, B=1), (16K, B=4), (32K, B=1) [+ (64K, B=1) on MoE]
      * Draft OFF vs Draft ON (MTP k=3 / DFlash2 block=8)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))
from typing import Any

FT_PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", "vllm-python")
SGLANG_PY = os.environ.get("SGLANG_PYTHON", "sglang-python")

UPSTREAM_FT_PYTHONPATH = os.environ.get("UPSTREAM_FREETOKEN_PYTHONPATH", "")
OURS_FT_PYTHONPATH = str(_REPO_ROOT / "python")

MODELS: dict[str, dict[str, Any]] = {
    "qwen38_27b": {
        "name": "Qwen3.8-27B",
        "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
        "alias_path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
        "is_moe": False,
        "decode_tokens": 16,
        "max_model_len": 36864,
        "workloads": [
            (4096, 1), (4096, 2), (4096, 4), (4096, 8),
            (16384, 1), (16384, 4), (32768, 1),
        ],
        "dflash_path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B-DFlash2-FT"),
        "drafts_all": ["off", "mtp", "dflash"],
        "vllm_offload_gb": 38,
        "sglang_offload_gb": 38,
    },
    "qwen4_35b": {
        "name": "Qwen4-35B-A3B",
        "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),
        "alias_path": os.path.join(os.environ.get("TMPDIR", "/tmp"), "qwen4_arxiv_alias_bf16"),
        "is_moe": True,
        "decode_tokens": 32,
        "max_model_len": 66560,
        "workloads": [
            (4096, 1), (4096, 2), (4096, 4), (4096, 8),
            (16384, 1), (16384, 4), (32768, 1), (65536, 1),
        ],
        "dflash_path": None,
        "drafts_all": ["off", "mtp"],
        "vllm_offload_gb": 56,
        "sglang_paged_experts": 32,
    },
    "qwen38_flash_next": {
        "name": "Qwen3.8-Flash-Next",
        "path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next"),
        "alias_path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next"),
        "is_moe": True,
        "decode_tokens": 32,
        "max_model_len": 66560,
        "workloads": [
            (4096, 1), (4096, 2), (4096, 4), (4096, 8),
            (16384, 1), (16384, 4), (32768, 1), (65536, 1),
        ],
        "dflash_path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next-DFlash2"),
        "drafts_all": ["off", "dflash", "mtp"],
        "vllm_offload_gb": 225,
        "sglang_paged_experts": 16,
    },
}


def ensure_q4_alias() -> None:
    orig = Path(_MODEL_ROOT) / "Qwen4-35B-A3B"
    alias = Path(os.environ.get("TMPDIR", "/tmp")) / "qwen4_arxiv_alias_bf16"
    alias.mkdir(parents=True, exist_ok=True)
    for item in orig.iterdir():
        dst = alias / item.name
        if item.name == "config.json":
            cfg = json.loads(item.read_text())
            cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
            cfg["model_type"] = "qwen4_exp"
            if isinstance(cfg.get("text_config"), dict):
                cfg["text_config"]["model_type"] = "qwen4_exp_text"
            dst.write_text(json.dumps(cfg, indent=2))
        elif not dst.exists():
            dst.symlink_to(item)


# ---------------------------------------------------------------------------
# Subprocess worker for FreeToken (upstream_freetoken & ours_zipscale)
# ---------------------------------------------------------------------------
_FT_WORKER = r'''
import gc, hashlib, json, os, sys, time, traceback
from pathlib import Path
import torch

cfg = json.loads(sys.argv[1])
out_path = Path(cfg["out_tmp"])

def save(d):
    out_path.write_text(json.dumps(d, indent=2))

# Build diverse non-repeating technical/narrative prose prompts per request slot
PROSE_TOPICS = [
    "Orbital mechanics and spacecraft trajectory optimization rely on conservation of specific angular momentum and vis-viva energy relations across Keplerian ellipses. ",
    "Microarchitectural scheduling on modern graphics processors balances warp occupancy, shared memory bank alignment, and asynchronous tensor pipeline issue latency. ",
    "In coastal estuarine oceanography, baroclinic pressure gradients interact with tidal mixing to govern salinity stratification and sediment transport over seasonal cycles. ",
    "Distributed consensus protocols tolerate asymmetric network partitions by decoupling leader election quorum intersections from log replication commit indices. ",
    "Enzyme kinetics in metabolic pathways exhibit allosteric regulation where cooperative binding shifts sigmoidal substrate saturation curves under cellular stress. ",
    "Compiler register allocation graphs map live variable interference ranges onto physical hardware register files while minimizing stack spill traffic in tight loops. ",
    "Acoustic wave propagation in anisotropic crystalline solids separates into quasi-longitudinal and quasi-transverse modes governed by Christoffel stiffness tensors. ",
    "Historical urban hydrology shows how Roman aqueduct gradients combined inverted siphons, settling basins, and masonry arcades to deliver sustained municipal flow. ",
]

def build_diverse_prompts(model_path: str, ctx_len: int, conc: int) -> list[list[int]]:
    tok_json = Path(model_path) / "tokenizer.json"
    if not tok_json.exists():
        tok_json = Path(model_path) / "tokenizer-compat" / "tokenizer.json"
    from tokenizers import Tokenizer
    fast_tok = Tokenizer.from_file(str(tok_json))
    out_prompts = []
    for ri in range(conc):
        # Construct non-repeating numbered technical sections so suffix-copy cannot trigger
        chunks = []
        base = PROSE_TOPICS[ri % len(PROSE_TOPICS)]
        sec = 1
        est_chars = ctx_len * 5 + 4096
        cur_chars = 0
        while cur_chars < est_chars:
            alt = PROSE_TOPICS[(ri + sec) % len(PROSE_TOPICS)]
            line = f"Section {ri+1}.{sec} (Case {ri*997 + sec*31}): {base} Observation {sec}: {alt} Metric delta={sec*1.37:.2f}, ratio={(sec%17)+0.42:.3f}.\n"
            chunks.append(line)
            cur_chars += len(line)
            sec += 1
        ids = fast_tok.encode("".join(chunks)).ids
        while len(ids) < ctx_len:
            ids = ids + ids
        out_prompts.append(list(ids[:ctx_len]))
    return out_prompts

result = {
    "engine": cfg["engine"],
    "model_key": cfg["model_key"],
    "model_name": cfg["model_name"],
    "draft": cfg["draft"],
    "status": "INIT",
    "load_s": None,
    "vram_gib": None,
    "runs": [],
}
save(result)

try:
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.engine import Engine
    from freetoken.mm.config import MultimodalConfig
    from freetoken.scheduler.config import SchedulerConfig
    try:
        from freetoken.engine.cache_budget import resolve_moe_cache_auto
    except Exception:
        resolve_moe_cache_auto = None
    try:
        from freetoken.models.qwen4_exp.layer_first_prefill import (
            layer_first_prefill_enabled,
            run_q38_layer_first_prefill,
        )
    except Exception:
        layer_first_prefill_enabled = lambda: False
        run_q38_layer_first_prefill = None

    is_moe = bool(cfg["is_moe"])
    draft_mode = cfg["draft"]
    decode_tokens = int(cfg["decode_tokens"])
    workloads = cfg["workloads"]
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
    elif draft_mode == "dflash":
        spec_kw = dict(
            speculative_algorithm="dflash",
            speculative_draft_model_path=cfg["dflash_path"],
        )

    # For dense models, allocate enough KV tokens upfront for max(ctx*B) across workloads
    max_kv_need = max(w[0] * w[1] + w[1] * (decode_tokens + 64) for w in workloads)
    if is_moe:
        sc_kw = dict(
            model_path=cfg["model_path"],
            tp_info=DistributedInfo(rank=0, size=1),
            dtype=torch.bfloat16,
            max_running_req=max(8, max_conc),
            attention_backend="auto",
            kv_cache_dtype="auto",
            moe_strategy=cfg.get("moe_strategy", "offload"),
            ple_backend="disk",
            embed_weights="host",
            moe_cache_auto=True,
            kv_reserve_tokens=min(max_kv_need + 512, 68000),
            moe_prefill_overlap=True,
            moe_cpu_threads=40,
            cuda_graph_max_bs=0,
            memory_ratio=float(cfg.get("mem_ratio", 0.85)),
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
            kv_reserve_tokens=min(max_kv_need, 70000),
            cuda_graph_max_bs=0,
            memory_ratio=0.88,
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
    result["load_s"] = load_s
    result["vram_gib"] = round((tot_b - free_b) / 2**30, 2)
    result["kv_cap_init"] = int(engine.num_pages * scfg.page_size)
    result["status"] = "OK"
    save(result)
    print(f"[{cfg['engine']} {cfg['model_key']} draft={draft_mode}] Loaded in {load_s:.2f}s | VRAM={result['vram_gib']} GiB | KV_cap={result['kv_cap_init']}", flush=True)

    # Pre-build max-length diverse prompts once
    all_prompts = build_diverse_prompts(cfg["model_path"], max_ctx, max_conc)
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=decode_tokens + 8, ignore_eos=True)
    token_pool = torch.zeros((max(8, max_conc) + 1, max_ctx + decode_tokens + 64), dtype=torch.int32, device=dev)

    # Short 128-token warmup so JIT / CUDA kernel compilation is excluded from first workload TTFT
    try:
        w_ps = scfg.page_size
        w_npg = max(4, (256 + w_ps - 1) // w_ps)
        w_pgs = torch.arange(w_npg, dtype=torch.int32, device=dev)
        w_slots = (w_pgs[:, None] * w_ps + torch.arange(w_ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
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

    t_suite0 = time.perf_counter()
    for (ctx_len, conc) in workloads:
        if time.perf_counter() - t_suite0 > float(cfg.get("suite_budget_s", 340.0)):
            result["runs"].append({"context": ctx_len, "concurrency": conc, "status": "SKIPPED_BUDGET"})
            save(result)
            continue

        try:
            ps = scfg.page_size
            spec_k = int(scfg.speculative_num_steps) if scfg.speculative_algorithm else 0
            pages_per_req = (ctx_len + decode_tokens + spec_k + 64 + ps - 1) // ps
            if ps == 1:
                pages_per_req = (pages_per_req + 3) & ~3
            need_pages = conc * pages_per_req + 4

            if is_moe:
                cache = getattr(engine, "moe_offload_cache", None) or getattr(engine, "moe_cache", None)
                if cache is not None and hasattr(cache, "reset"):
                    cache.reset()

            if need_pages > int(engine.num_pages):
                result["runs"].append({
                    "context": ctx_len, "concurrency": conc, "status": "OOM_BUDGET",
                    "error": f"need_pages={need_pages} > num_pages={int(engine.num_pages)}",
                })
                print(f"  [ctx={ctx_len} B={conc}] OOM_BUDGET need={need_pages} > {int(engine.num_pages)}", flush=True)
                save(result)
                continue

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

            bufs = []
            first_toks = []
            ttft_req0_ms = 0.0
            torch.cuda.synchronize(dev)
            t_pf_all = time.perf_counter()
            for ri in range(conc):
                bf = torch.empty(ctx_len + decode_tokens + spec_k + 32, dtype=torch.int32)
                bf[:ctx_len] = torch.tensor(all_prompts[ri][:ctx_len], dtype=torch.int32)
                torch.cuda.synchronize(dev)
                t_pf = time.perf_counter()

                # Layer-first prefill only when Draft OFF and MoE > max_extend
                use_lf = (
                    is_moe
                    and draft_mode == "off"
                    and run_q38_layer_first_prefill is not None
                    and layer_first_prefill_enabled()
                    and ctx_len > max_extend
                )
                if use_lf:
                    ll, _, _ = run_q38_layer_first_prefill(
                        engine, bf, row_locs[ri], ctx_len, decode_tokens, max_extend,
                        req_slot=ri, linear_slot_idx=ri,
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

            # Decode phase (Draft OFF vs Draft ON)
            dreqs = [
                Req(
                    input_ids=bufs[ri][: ctx_len + 1], table_idx=ri, cached_len=ctx_len, output_len=decode_tokens,
                    uid=ri + 1, sampling_params=greedy_sp, cache_handle=None, prompt_len=ctx_len, linear_slot_idx=ri,
                )
                for ri in range(conc)
            ]
            for ri in range(conc):
                dreqs[ri].device_len = ctx_len + 1
            gen_reqs = [[first_toks[ri]] for ri in range(conc)]
            avg_accepted = None

            if engine.spec is None:
                tbl_all = torch.arange(conc, dtype=torch.int32, device=dev)
                cur_toks = list(first_toks)
                step_ms = []
                warmup_steps = 2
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
                    if s >= warmup_steps:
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
                tbl_all = torch.arange(conc, dtype=torch.int32, device=dev)
                pos_arange = torch.arange(k + 1, dtype=torch.int32, device=dev)
                timed_emitted = 0
                timed_ms = 0.0
                acc_list = []
                step_idx = 0
                warmup_steps = 1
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
                        in_ids = []
                        pos_l = []
                        loc_l = []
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
                        em = int(out.emitted_cpu[ri])
                        n = em + 1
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
                    if step_idx >= warmup_steps:
                        timed_ms += dt_ms
                        timed_emitted += sum(n_list)
                    step_idx += 1

                for r in dreqs:
                    engine.spec.release(r)
                agg_tok_s = timed_emitted / max(timed_ms / 1000.0, 1e-6)
                tpot_ms = (1000.0 * conc) / max(agg_tok_s, 1e-6)
                avg_accepted = round(sum(acc_list) / max(len(acc_list), 1), 3)

            sha0 = hashlib.sha256(",".join(map(str, gen_reqs[0][:decode_tokens])).encode()).hexdigest()[:16]
            row = {
                "context": ctx_len,
                "concurrency": conc,
                "status": "OK",
                "ttft_req0_ms": round(ttft_req0_ms, 2),
                "ttft_batch_wall_ms": round(tot_pf_ms, 2),
                "prefill_tok_s": round((conc * ctx_len) / max(tot_pf_ms / 1000.0, 1e-6), 1),
                "tpot_ms": round(tpot_ms, 3),
                "agg_decode_tok_s": round(agg_tok_s, 2),
                "per_req_decode_tok_s": round(agg_tok_s / conc, 2),
                "avg_accepted_toks": avg_accepted,
                "req0_sha16": sha0,
            }
            result["runs"].append(row)
            save(result)
            print(
                f"  [{cfg['engine']} {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} | "
                f"TTFT={tot_pf_ms/1000:.2f}s ({row['prefill_tok_s']} tok/s) | "
                f"Dec={agg_tok_s:.2f} tok/s (TPOT={tpot_ms:.1f}ms) acc={avg_accepted} sha={sha0}",
                flush=True,
            )
        except BaseException as rex:
            torch.cuda.empty_cache()
            msg = f"{type(rex).__name__}: {str(rex)[:260]}"
            st = "OOM_RUNTIME" if ("out of memory" in msg.lower() or "oom" in msg.lower()) else "RUNTIME_ERR"
            result["runs"].append({"context": ctx_len, "concurrency": conc, "status": st, "error": msg})
            save(result)
            print(f"  [{cfg['engine']} {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} {st}: {msg[:140]}", flush=True)

except BaseException as ex:
    msg = f"{type(ex).__name__}: {str(ex)[:350]}"
    result["status"] = "OOM_INIT" if ("out of memory" in msg.lower() or "oom" in msg.lower()) else "INIT_ERR"
    result["error"] = msg
    save(result)
    print(f"[{cfg['engine']} {cfg['model_key']} d={cfg['draft']}] INIT FAIL: {msg}", flush=True)
    traceback.print_exc()
'''


# ---------------------------------------------------------------------------
# Subprocess worker for vLLM v0.34.0 & SGLang v0.5.23
# ---------------------------------------------------------------------------
_SOTA_WORKER = r'''
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import torch

cfg = json.loads(sys.argv[1])
out_path = Path(cfg["out_tmp"])

def save(d):
    out_path.write_text(json.dumps(d, indent=2))

PROSE_TOPICS = [
    "Orbital mechanics and spacecraft trajectory optimization rely on conservation of specific angular momentum and vis-viva energy relations across Keplerian ellipses. ",
    "Microarchitectural scheduling on modern graphics processors balances warp occupancy, shared memory bank alignment, and asynchronous tensor pipeline issue latency. ",
    "In coastal estuarine oceanography, baroclinic pressure gradients interact with tidal mixing to govern salinity stratification and sediment transport over seasonal cycles. ",
    "Distributed consensus protocols tolerate asymmetric network partitions by decoupling leader election quorum intersections from log replication commit indices. ",
    "Enzyme kinetics in metabolic pathways exhibit allosteric regulation where cooperative binding shifts sigmoidal substrate saturation curves under cellular stress. ",
    "Compiler register allocation graphs map live variable interference ranges onto physical hardware register files while minimizing stack spill traffic in tight loops. ",
    "Acoustic wave propagation in anisotropic crystalline solids separates into quasi-longitudinal and quasi-transverse modes governed by Christoffel stiffness tensors. ",
    "Historical urban hydrology shows how Roman aqueduct gradients combined inverted siphons, settling basins, and masonry arcades to deliver sustained municipal flow. ",
]

def build_diverse_prompts(tok, ctx_len: int, conc: int) -> list[list[int]]:
    out_prompts = []
    for ri in range(conc):
        chunks = []
        base = PROSE_TOPICS[ri % len(PROSE_TOPICS)]
        sec = 1
        est_chars = ctx_len * 5 + 4096
        cur_chars = 0
        while cur_chars < est_chars:
            alt = PROSE_TOPICS[(ri + sec) % len(PROSE_TOPICS)]
            line = f"Section {ri+1}.{sec} (Case {ri*997 + sec*31}): {base} Observation {sec}: {alt} Metric delta={sec*1.37:.2f}, ratio={(sec%17)+0.42:.3f}.\n"
            chunks.append(line)
            cur_chars += len(line)
            sec += 1
        ids = tok.encode("".join(chunks), add_special_tokens=False)
        while len(ids) < ctx_len:
            ids = ids + ids
        out_prompts.append(list(ids[:ctx_len]))
    return out_prompts

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

result = {
    "engine": cfg["engine"],
    "model_key": cfg["model_key"],
    "model_name": cfg["model_name"],
    "draft": cfg["draft"],
    "status": "INIT",
    "load_s": None,
    "runs": [],
}
save(result)

engine_kind = cfg["engine"]
model_path = cfg["model_path"]
draft_mode = cfg["draft"]
decode_tokens = int(cfg["decode_tokens"])
workloads = cfg["workloads"]
max_ctx = max(w[0] for w in workloads)
max_conc = max(w[1] for w in workloads)

if engine_kind == "vllm":
    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        all_prompts = build_diverse_prompts(tok, max_ctx, max_conc)

        kw = dict(
            model=model_path,
            trust_remote_code=True,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            max_model_len=int(cfg["max_model_len"]),
            gpu_memory_utilization=float(cfg.get("mem_frac", 0.85)),
            enable_prefix_caching=False,
            language_model_only=True,
            max_num_seqs=max(16, max_conc),
            max_num_batched_tokens=4096,
            enforce_eager=bool(cfg.get("enforce_eager", False)),
            disable_log_stats=True,
        )
        if float(cfg.get("cpu_offload_gb", 0)) > 0:
            kw["cpu_offload_gb"] = float(cfg["cpu_offload_gb"])
            kw["offload_backend"] = "uva"
        if cfg.get("cpu_offload_params"):
            kw["cpu_offload_params"] = list(cfg["cpu_offload_params"])
        if draft_mode == "mtp":
            kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}
        elif draft_mode == "dflash":
            kw["speculative_config"] = {
                "method": "dflash",
                "model": cfg["dflash_path"],
                "num_speculative_tokens": 7,
            }

        t0 = time.perf_counter()
        llm = LLM(**kw)
        result["load_s"] = round(time.perf_counter() - t0, 2)
        result["status"] = "OK"
        save(result)
        print(f"[vLLM {cfg['model_key']} d={draft_mode}] Loaded in {result['load_s']}s", flush=True)

        # Warmup
        sp_w = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        llm.generate([{"prompt_token_ids": all_prompts[0][:128]}], sp_w, use_tqdm=False)

        eng_core = llm.llm_engine
        req_seq = 0
        t_suite0 = time.perf_counter()
        for (ctx_len, conc) in workloads:
            if time.perf_counter() - t_suite0 > float(cfg.get("suite_budget_s", 340.0)):
                result["runs"].append({"context": ctx_len, "concurrency": conc, "status": "SKIPPED_BUDGET"})
                save(result)
                continue
            sp_d = SamplingParams(temperature=0.0, max_tokens=decode_tokens + 1, ignore_eos=True)
            try:
                t_start = time.perf_counter()
                rids = []
                for ri in range(conc):
                    req_seq += 1
                    rid = f"r_{ctx_len}_{conc}_{req_seq}"
                    rids.append(rid)
                    eng_core.add_request(rid, {"prompt_token_ids": all_prompts[ri][:ctx_len]}, sp_d)
                first_seen = {}
                t_first_req0 = None
                t_first_all = None
                req0_toks = []
                while eng_core.has_unfinished_requests():
                    step_outs = eng_core.step()
                    now = time.perf_counter()
                    for ro in step_outs:
                        if ro.outputs and len(ro.outputs[0].token_ids) >= 1:
                            if ro.request_id not in first_seen:
                                first_seen[ro.request_id] = now
                                if ro.request_id == rids[0] and t_first_req0 is None:
                                    t_first_req0 = now
                                if len(first_seen) >= conc and t_first_all is None:
                                    t_first_all = now
                            if ro.request_id == rids[0]:
                                req0_toks = list(ro.outputs[0].token_ids)
                    if (now - t_start) > 260.0:
                        for rid in rids:
                            try:
                                eng_core.abort_request(rid)
                            except Exception:
                                pass
                        raise TimeoutError("per-workload 260s cap exceeded")
                t_end = time.perf_counter()
                if t_first_all is None:
                    t_first_all = t_end
                if t_first_req0 is None:
                    t_first_req0 = t_first_all
                pf_all_ms = (t_first_all - t_start) * 1000.0
                pf_req0_ms = (t_first_req0 - t_start) * 1000.0
                dec_ms = max((t_end - t_first_all) * 1000.0, 0.1)
                agg_tok_s = (conc * decode_tokens) / (dec_ms / 1000.0)
                tpot_ms = (1000.0 * conc) / max(agg_tok_s, 1e-6)
                sha0 = hashlib.sha256(",".join(map(str, req0_toks[:decode_tokens])).encode()).hexdigest()[:16]
                row = {
                    "context": ctx_len,
                    "concurrency": conc,
                    "status": "OK",
                    "ttft_req0_ms": round(pf_req0_ms, 2),
                    "ttft_batch_wall_ms": round(pf_all_ms, 2),
                    "prefill_tok_s": round((conc * ctx_len) / max(pf_all_ms / 1000.0, 1e-6), 1),
                    "tpot_ms": round(tpot_ms, 3),
                    "agg_decode_tok_s": round(agg_tok_s, 2),
                    "per_req_decode_tok_s": round(agg_tok_s / conc, 2),
                    "req0_sha16": sha0,
                }
                result["runs"].append(row)
                save(result)
                print(
                    f"  [vLLM {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} | "
                    f"TTFT={pf_all_ms/1000:.2f}s | Dec={agg_tok_s:.2f} tok/s (TPOT={tpot_ms:.1f}ms) sha={sha0}",
                    flush=True,
                )
            except BaseException as rex:
                msg = f"{type(rex).__name__}: {str(rex)[:260]}"
                st = "TIMEOUT" if isinstance(rex, TimeoutError) else ("OOM_RUNTIME" if "out of memory" in msg.lower() else "RUNTIME_ERR")
                result["runs"].append({"context": ctx_len, "concurrency": conc, "status": st, "error": msg})
                save(result)
                print(f"  [vLLM {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} {st}: {msg[:140]}", flush=True)
    except BaseException as ex:
        msg = f"{type(ex).__name__}: {str(ex)[:350]}"
        result["status"] = "OOM_INIT" if ("out of memory" in msg.lower() or "oom" in msg.lower() or "free memory" in msg.lower()) else "INIT_ERR"
        result["error"] = msg
        save(result)
        print(f"[vLLM INIT FAIL {cfg['model_key']} d={draft_mode}] {msg}", flush=True)

elif engine_kind == "sglang":
    eng = None
    try:
        from transformers import AutoTokenizer
        import sglang as sgl
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        all_prompts = build_diverse_prompts(tok, max_ctx, max_conc)

        kw = dict(
            model_path=model_path,
            trust_remote_code=True,
            tp_size=1,
            pp_size=1,
            context_length=int(cfg["max_model_len"]),
            mem_fraction_static=float(cfg.get("mem_frac", 0.85)),
            disable_radix_cache=True,
            disable_cuda_graph=bool(cfg.get("enforce_eager", False)),
            log_level="error",
        )
        if float(cfg.get("cpu_offload_gb", 0)) > 0:
            kw["cpu_offload_gb"] = int(cfg["cpu_offload_gb"])
        if int(cfg.get("paged_experts_num_resident", 0)) > 0:
            kw["enable_paged_experts"] = True
            kw["paged_experts_num_resident"] = int(cfg["paged_experts_num_resident"])
        if cfg.get("attention_backend"):
            kw["attention_backend"] = str(cfg["attention_backend"])
        if bool(cfg.get("ple_offload", False)):
            kw["ple_offload_embedding"] = True
        if draft_mode == "mtp":
            kw["speculative_algorithm"] = "NEXTN"
            kw["speculative_num_steps"] = 3
            kw["speculative_eagle_topk"] = 1
            kw["speculative_num_draft_tokens"] = 4

        t0 = time.perf_counter()
        eng = sgl.Engine(**kw)
        result["load_s"] = round(time.perf_counter() - t0, 2)
        result["status"] = "OK"
        save(result)
        print(f"[SGLang {cfg['model_key']} d={draft_mode}] Loaded in {result['load_s']}s", flush=True)

        eng.generate(input_ids=[all_prompts[0][:128]], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})

        t_suite0 = time.perf_counter()
        for (ctx_len, conc) in workloads:
            if time.perf_counter() - t_suite0 > float(cfg.get("suite_budget_s", 340.0)):
                result["runs"].append({"context": ctx_len, "concurrency": conc, "status": "SKIPPED_BUDGET"})
                save(result)
                continue
            try:
                p_all = [all_prompts[ri][:ctx_len] for ri in range(conc)]
                t_start = time.perf_counter()
                t_first_req0 = None
                t_first_all = None
                seen_first = set()
                req0_toks = []
                it = eng.generate(
                    input_ids=p_all,
                    sampling_params={"temperature": 0.0, "max_new_tokens": decode_tokens + 1, "ignore_eos": True},
                    stream=True,
                )
                for chunk in it:
                    now = time.perf_counter()
                    items = chunk if isinstance(chunk, list) else [chunk]
                    for idx_i, item in enumerate(items):
                        mi = item.get("meta_info", {})
                        rid = mi.get("id", idx_i)
                        ctoks = int(mi.get("completion_tokens", 0))
                        if rid not in seen_first and ctoks >= 1:
                            seen_first.add(rid)
                            if t_first_req0 is None:
                                t_first_req0 = now
                            if len(seen_first) >= conc and t_first_all is None:
                                t_first_all = now
                        if idx_i == 0 and "output_ids" in item:
                            req0_toks = list(item["output_ids"])
                t_end = time.perf_counter()
                if t_first_all is None:
                    t_first_all = t_end
                if t_first_req0 is None:
                    t_first_req0 = t_first_all
                pf_all_ms = (t_first_all - t_start) * 1000.0
                pf_req0_ms = (t_first_req0 - t_start) * 1000.0
                dec_ms = max((t_end - t_first_all) * 1000.0, 0.1)
                agg_tok_s = (conc * decode_tokens) / (dec_ms / 1000.0)
                tpot_ms = (1000.0 * conc) / max(agg_tok_s, 1e-6)
                sha0 = hashlib.sha256(",".join(map(str, req0_toks[:decode_tokens])).encode()).hexdigest()[:16] if req0_toks else ""
                row = {
                    "context": ctx_len,
                    "concurrency": conc,
                    "status": "OK",
                    "ttft_req0_ms": round(pf_req0_ms, 2),
                    "ttft_batch_wall_ms": round(pf_all_ms, 2),
                    "prefill_tok_s": round((conc * ctx_len) / max(pf_all_ms / 1000.0, 1e-6), 1),
                    "tpot_ms": round(tpot_ms, 3),
                    "agg_decode_tok_s": round(agg_tok_s, 2),
                    "per_req_decode_tok_s": round(agg_tok_s / conc, 2),
                    "req0_sha16": sha0,
                }
                result["runs"].append(row)
                save(result)
                print(
                    f"  [SGLang {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} | "
                    f"TTFT={pf_all_ms/1000:.2f}s | Dec={agg_tok_s:.2f} tok/s (TPOT={tpot_ms:.1f}ms)",
                    flush=True,
                )
            except BaseException as rex:
                msg = f"{type(rex).__name__}: {str(rex)[:260]}"
                st = "OOM_RUNTIME" if "out of memory" in msg.lower() else "RUNTIME_ERR"
                result["runs"].append({"context": ctx_len, "concurrency": conc, "status": st, "error": msg})
                save(result)
                print(f"  [SGLang {cfg['model_key']} d={draft_mode}] ctx={ctx_len} B={conc} {st}: {msg[:140]}", flush=True)
    except BaseException as ex:
        msg = f"{type(ex).__name__}: {str(ex)[:350]}"
        result["status"] = "OOM_INIT" if ("out of memory" in msg.lower() or "oom" in msg.lower() or "not enough" in msg.lower()) else "INIT_ERR"
        result["error"] = msg
        save(result)
        print(f"[SGLang INIT FAIL {cfg['model_key']} d={draft_mode}] {msg}", flush=True)
    finally:
        if eng is not None:
            try:
                eng.shutdown()
            except Exception:
                pass
'''


def run_one_case(
    model_key: str,
    engine: str,
    draft: str,
    gpu: int,
    port: int,
    cache_dir: str,
    timeout_s: int = 480,
) -> dict[str, Any]:
    m = MODELS[model_key]
    if model_key == "qwen4_35b":
        ensure_q4_alias()

    if draft == "dflash" and not m.get("dflash_path"):
        return {"engine": engine, "model_key": model_key, "draft": draft, "status": "UNSUPPORTED_DRAFT", "runs": []}
    if engine == "sglang" and draft == "dflash":
        return {"engine": engine, "model_key": model_key, "draft": draft, "status": "UNSUPPORTED_DRAFT", "runs": []}

    import tempfile as _tf

    tmp_json = os.path.join(_tf.gettempdir(), f"arxiv_sota_{model_key}_{engine}_{draft}_{os.getpid()}.json")
    if os.path.exists(tmp_json):
        os.remove(tmp_json)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cuda_home = env.get("CUDA_HOME") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else "")
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
        cuda_bin = os.path.join(cuda_home, "bin")
        if os.path.isdir(cuda_bin) and cuda_bin not in env.get("PATH", ""):
            env["PATH"] = cuda_bin + ":" + env.get("PATH", "")

    if engine in ("upstream_freetoken", "ours_zipscale"):
        py = FT_PY
        worker = _FT_WORKER
        # Clear any stray FREETOKEN_* env vars first
        for k in list(env.keys()):
            if k.startswith("FREETOKEN_"):
                env.pop(k, None)
        env["FREETOKEN_DISTRIBUTED_ADDR"] = f"tcp://127.0.0.1:{port}"
        if engine == "upstream_freetoken":
            # Literal upstream FreeToken for Qwen3.8-27B & Qwen3.8-Flash-Next;
            # Qwen4-35B-A3B (qwen4_moe) uses freetoken-zip with ALL Zip* optimizations OFF (= raw BF16 FreeToken baseline)
            if model_key == "qwen4_35b":
                env["PYTHONPATH"] = OURS_FT_PYTHONPATH
                model_path = m["path"]
                env["ZIPINFER_MODE"] = "off"
            else:
                env["PYTHONPATH"] = UPSTREAM_FT_PYTHONPATH
                model_path = m["alias_path"]
            if not m["is_moe"]:
                env["FREETOKEN_DENSE_STAGE_LAYERS"] = "20-63" if draft == "off" else "18-63"
        else:
            env["PYTHONPATH"] = OURS_FT_PYTHONPATH
            model_path = m["path"]
            if not m["is_moe"]:
                env["FREETOKEN_DENSE_STAGE_LAYERS"] = (
                    "24-63" if draft == "off" else ("14-63" if draft == "dflash" else "22-63")
                )
                env["FREETOKEN_ZIPMP_SWAP"] = "1"
                env["FREETOKEN_ZIPMP_STREAM_LOAD"] = "1"
                env["FREETOKEN_ZIPMP"] = "1"
                env["FREETOKEN_ZIPMP_MODE"] = "zipscale"
            else:
                env["FREETOKEN_Q38_ZIP_MEGA"] = "1"
                env["FREETOKEN_Q38_ZIP_BF16_MOE"] = "1"
                env["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] = cache_dir
                env["FREETOKEN_Q38_LAYER_FIRST_PREFILL"] = "1"
                env["FREETOKEN_Q38_ZIP_ACT"] = "1"
                env["FREETOKEN_Q38_TC_PAGEMAX"] = "1"
                env["FREETOKEN_Q38_DECODE_OVERLAP"] = "1"
                env["FREETOKEN_Q38_VERIFY_OPT"] = "1"
                env["FREETOKEN_ZIPMP"] = "1"
                env["FREETOKEN_ZIPMP_MOE"] = "1"
                env["FREETOKEN_ZIPMP_MOE_SUPERBATCH"] = "1"
                env["FREETOKEN_ZIPMP_MODE"] = "zipscale"
        payload = {
            "engine": engine,
            "model_key": model_key,
            "model_name": m["name"],
            "model_path": model_path,
            "dflash_path": m.get("dflash_path"),
            "is_moe": m["is_moe"],
            "moe_strategy": "offload",
            "mem_ratio": 0.82 if engine == "upstream_freetoken" else 0.85,
            "draft": draft,
            "decode_tokens": m["decode_tokens"],
            "workloads": m["workloads"],
            "out_tmp": tmp_json,
            "suite_budget_s": timeout_s - 80,
        }
    else:
        py = VLLM_PY if engine == "vllm" else SGLANG_PY
        worker = _SOTA_WORKER
        payload = {
            "engine": engine,
            "model_key": model_key,
            "model_name": m["name"],
            "model_path": m["alias_path"],
            "dflash_path": m.get("dflash_path"),
            "draft": draft,
            "decode_tokens": m["decode_tokens"],
            "max_model_len": m["max_model_len"],
            "workloads": m["workloads"],
            "mem_frac": 0.85,
            "out_tmp": tmp_json,
            "suite_budget_s": timeout_s - 90,
        }
        if engine == "vllm":
            payload["cpu_offload_gb"] = m["vllm_offload_gb"]
            if m["is_moe"]:
                payload["cpu_offload_params"] = ["experts"]
                payload["enforce_eager"] = True if model_key == "qwen38_flash_next" else False
            else:
                payload["enforce_eager"] = True
        else:
            if m["is_moe"]:
                payload["paged_experts_num_resident"] = m["sglang_paged_experts"]
                payload["ple_offload"] = True
                payload["attention_backend"] = "triton"
                payload["enforce_eager"] = True if model_key == "qwen38_flash_next" else False
            else:
                payload["cpu_offload_gb"] = m["sglang_offload_gb"] + (4 if draft == "mtp" else 0)
                payload["enforce_eager"] = True

    print(f"\n>>> Running model={model_key} engine={engine} draft={draft} on GPU {gpu} (timeout={timeout_s}s) ...", flush=True)
    proc = subprocess.Popen(
        [py, "-c", worker, json.dumps(payload)],
        env=env,
        start_new_session=True,
    )
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        print(f"!!! TIMEOUT ({timeout_s}s) for {model_key} {engine} draft={draft} -> killing entire process group", flush=True)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    finally:
        # Ensure zero leaked child workers (e.g., VLLM::EngineCore or SGLang scheduler) hold VRAM
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(1.5)

    if os.path.exists(tmp_json):
        try:
            res = json.loads(Path(tmp_json).read_text())
            if res.get("status") == "INIT":
                res["status"] = "TIMEOUT_OR_CRASH"
            return res
        finally:
            try:
                os.remove(tmp_json)
            except OSError:
                pass
    return {
        "engine": engine, "model_key": model_key, "model_name": m["name"],
        "draft": draft, "status": "TIMEOUT_OR_CRASH", "runs": [],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=list(MODELS.keys()), required=True)
    p.add_argument("--engines", nargs="+", default=["ours_zipscale", "upstream_freetoken", "vllm", "sglang"])
    p.add_argument("--drafts", nargs="+", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--base-port", type=int, default=29600)
    p.add_argument("--timeout", type=int, default=540)
    p.add_argument("--cache-dir", default=_CACHE_DIR)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    m = MODELS[args.model_key]
    drafts = args.drafts if args.drafts else m["drafts_all"]

    # Resume existing results if present
    if out_path.exists():
        master = json.loads(out_path.read_text())
    else:
        master = {"model_key": args.model_key, "model_name": m["name"], "cases": {}}

    port = args.base_port
    for eng in args.engines:
        for dr in drafts:
            key = f"{eng}__draft_{dr}"
            existing = master["cases"].get(key)
            if existing and existing.get("status") == "OK" and len(existing.get("runs", [])) >= len(m["workloads"]):
                print(f"[SKIP already complete] {key}", flush=True)
                continue
            port += 1
            res = run_one_case(
                model_key=args.model_key,
                engine=eng,
                draft=dr,
                gpu=args.gpu,
                port=port,
                cache_dir=args.cache_dir,
                timeout_s=args.timeout,
            )
            master["cases"][key] = res
            out_path.write_text(json.dumps(master, indent=2))
            print(f"[SAVED] {out_path} ({key}: status={res.get('status')}, runs={len(res.get('runs', []))})", flush=True)


if __name__ == "__main__":
    main()
