#!/usr/bin/env python3
"""ZipInfer Low-VRAM (12/16 GiB vs 24 GiB) & Constrained Host-RAM Compatibility Benchmark Suite.

Evaluates ZipInfer's auto-compatibility profile (``freetoken.zipinfer_profile``) directly against
unmodified BF16 FreeToken on a single GPU across:
  - Simulated GPU VRAM caps via matched ``memory_ratio``:
      * 12 GiB tier (10.2 GiB usable = 0.425 of 24 GiB RTX 4090)
      * 16 GiB tier (13.6 GiB usable = 0.567 of 24 GiB RTX 4090)
      * 24 GiB tier (20.4 GiB usable = 0.850 of 24 GiB RTX 4090)
  - Models:
      * qwen38_27b  (Qwen3.8-27B, 52 GiB BF16 Dense)
      * qwen36_35b  (Qwen3.6-35B-A3B, 67 GiB BF16 MoE)
      * qwen4_35b   (Qwen4-35B-A3B, 106 GiB BF16 MoE)
  - Constrained Host-RAM telemetry (exact process peak RSS ``VmHWM`` from ``/proc/self/status``)
  - Diverse non-repeating prompts, greedy T=0, prefix caching OFF, exact SHA-256 parity.

Example:
  CUDA_VISIBLE_DEVICES=1 MODEL_ROOT=/path/to/models RESULTS_DIR=./results \\
    python benchmarks/zipinfer/bench_low_vram_and_ram_compat.py \\
      --models qwen38_27b qwen36_35b qwen4_35b --vram-tiers 12 16 24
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

# Usable VRAM budget ratio on a 24 GiB RTX 4090 corresponding to 85% of a 12/16/24 GiB GPU
VRAM_TIER_MEM_RATIO: dict[int, float] = {
    12: 0.425,  # 10.2 GiB usable (85% of 12 GiB RTX 4070)
    16: 0.567,  # 13.6 GiB usable (85% of 16 GiB RTX 4080 / 4070 TiS)
    24: 0.850,  # 20.4 GiB usable (85% of 24 GiB RTX 4090)
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen38_27b": {
        "name": "Qwen3.8-27B",
        "dir": "Qwen3.8-27B",
        "is_moe": False,
        "decode_tokens": 16,
        "workloads": [(4096, 1), (4096, 4), (16384, 1), (32768, 1)],
        # Unmodified FreeToken dense swap fallback stage layers for 12/16/24 GiB
        "raw_stage_by_vram": {12: "last:58", 16: "last:52", 24: "last:44"},
    },
    "qwen36_35b": {
        "name": "Qwen3.6-35B-A3B",
        "dir": "Qwen3.6-35B-A3B",
        "is_moe": True,
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (16384, 1), (65536, 1)],
    },
    "qwen4_35b": {
        "name": "Qwen4-35B-A3B",
        "dir": "Qwen4-35B-A3B",
        "is_moe": True,
        "decode_tokens": 32,
        "workloads": [(4096, 1), (4096, 4), (65536, 1), (262144, 1)],
    },
}


def _ensure_q4_alias(model_dir: Path) -> Path:
    alias = Path("/tmp/zipinfer_qwen4_alias_bf16")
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
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0

def save(d):
    d["peak_host_rss_gib"] = read_vm_hwm_gib()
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
    "engine": cfg["engine"],
    "model_key": cfg["model_key"],
    "vram_tier_gib": cfg["vram_tier_gib"],
    "host_ram_tier_gib": cfg["host_ram_tier_gib"],
    "mem_ratio": cfg["mem_ratio"],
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
    from freetoken.engine.engine import Engine
    from freetoken.mm.config import MultimodalConfig
    from freetoken.scheduler.config import SchedulerConfig
    try:
        from freetoken.models.qwen4_exp.layer_first_prefill import layer_first_prefill_enabled, run_q38_layer_first_prefill
    except Exception:
        layer_first_prefill_enabled = lambda: False
        run_q38_layer_first_prefill = None
    try:
        from freetoken.models.qwen3_5_moe.zip_mega_q36 import q36_layer_first_enabled, run_q36_layer_first_prefill
    except Exception:
        q36_layer_first_enabled = lambda: False
        run_q36_layer_first_prefill = None

    is_moe = bool(cfg["is_moe"])
    decode_tokens = int(cfg["decode_tokens"])
    workloads = cfg["workloads"]
    max_ctx = max(w[0] for w in workloads)
    max_conc = max(w[1] for w in workloads)
    max_extend = 4096

    spec_kw = {}
    if cfg.get("enable_mtp"):
        spec_kw = dict(speculative_algorithm="mtp", speculative_num_steps=3, speculative_draft_model_path=cfg["model_path"])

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
            kv_reserve_tokens=min(max_kv_need + 512, 266240 if max_ctx >= 262144 else 68000),
            moe_prefill_overlap=True,
            moe_cpu_threads=int(cfg.get("cpu_threads", 0)) or 40,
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
            kv_reserve_tokens=min(max_kv_need + 256, 36000),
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
    res["peak_vram_gib"] = round((tot_b - free_b) / 2**30, 2)
    res["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
    res["kv_cap_tokens"] = int(engine.num_pages * scfg.page_size)
    cache = getattr(engine, "moe_offload_cache", None) or getattr(engine, "moe_cache", None)
    if cache is not None:
        res["moe_gpu_slots"] = int(getattr(cache, "cache_size", getattr(cache, "num_slots", 0)) or 0)
    res["status"] = "OK"
    save(res)
    print(f"[{cfg['engine']} {cfg['model_key']} VRAM={cfg['vram_tier_gib']}G RAM={cfg['host_ram_tier_gib']}G] "
          f"Loaded in {load_s:.1f}s | VRAM={res['peak_vram_gib']}G | RSS={res['peak_host_rss_gib']}G | "
          f"KV={res['kv_cap_tokens']} | Slots={res['moe_gpu_slots']}", flush=True)

    all_prompts = build_prompts(cfg["model_path"], max_ctx, max_conc)
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=decode_tokens + 8, ignore_eos=True)

    # Short 128-tok warmup
    try:
        ps = scfg.page_size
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
        print(f"  [warmup note: {_wex}]", flush=True)

    for (ctx_len, conc) in workloads:
        try:
            ps = scfg.page_size
            spec_k = int(scfg.speculative_num_steps) if scfg.speculative_algorithm else 0
            pages_per_req = (ctx_len + decode_tokens + spec_k + 64 + ps - 1) // ps
            if ps == 1:
                pages_per_req = (pages_per_req + 3) & ~3
            need_pages = conc * pages_per_req + 4
            if cache is not None and hasattr(cache, "reset"):
                cache.reset()
            if need_pages > int(engine.num_pages):
                res["runs"].append({"context": ctx_len, "concurrency": conc, "status": "OOM_BUDGET",
                                    "error": f"need={need_pages} > cap={int(engine.num_pages)}"})
                print(f"  [ctx={ctx_len} B={conc}] OOM_BUDGET ({need_pages} > {int(engine.num_pages)})", flush=True)
                save(res)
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

            bufs, first_toks = [], []
            ttft_req0_ms = 0.0
            torch.cuda.synchronize(dev)
            t_pf_all = time.perf_counter()
            for ri in range(conc):
                bf = torch.empty(ctx_len + decode_tokens + spec_k + 32, dtype=torch.int32)
                bf[:ctx_len] = torch.tensor(all_prompts[ri][:ctx_len], dtype=torch.int32)
                torch.cuda.synchronize(dev)
                t_pf = time.perf_counter()

                use_q38_lf = (is_moe and engine.spec is None and run_q38_layer_first_prefill is not None
                              and layer_first_prefill_enabled() and ctx_len > max_extend and cfg["model_key"] == "qwen4_35b")
                use_q36_lf = (is_moe and engine.spec is None and run_q36_layer_first_prefill is not None
                              and q36_layer_first_enabled() and ctx_len > max_extend and cfg["model_key"] == "qwen36_35b")

                if use_q38_lf:
                    ll, _, _ = run_q38_layer_first_prefill(engine, bf, row_locs[ri], ctx_len, decode_tokens, max_extend,
                                                           req_slot=ri, linear_slot_idx=ri)
                    ft = int(torch.argmax(ll[-1]).item())
                elif use_q36_lf:
                    ll, _ = run_q36_layer_first_prefill(engine, bf[:ctx_len], ri, row_locs[ri], chunk_size=max_extend)
                    ft = int(torch.argmax(ll[-1]).item())
                else:
                    off = 0
                    ll = None
                    last_b = None
                    while off < ctx_len:
                        clen = min(max_extend, ctx_len - off)
                        rq = Req(input_ids=bf[: off + clen], table_idx=ri, cached_len=off, output_len=decode_tokens,
                                 uid=ri + 1, sampling_params=greedy_sp, cache_handle=None, prompt_len=ctx_len, linear_slot_idx=ri)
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

            avg_step_ms = sum(step_ms) / max(1, len(step_ms))
            agg_tok_s = round(conc * 1000.0 / avg_step_ms, 2)
            sha16 = hashlib.sha256(",".join(map(str, gen_reqs[0])).encode()).hexdigest()[:16]
            free_b, tot_b = torch.cuda.mem_get_info(dev)
            res["peak_vram_gib"] = max(res["peak_vram_gib"] or 0.0, round((tot_b - free_b) / 2**30, 2))
            res["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
            run_rec = {
                "context": ctx_len,
                "concurrency": conc,
                "status": "OK",
                "ttft_s": round(tot_pf_ms / 1000.0, 2),
                "ttft_req0_s": round(ttft_req0_ms / 1000.0, 2),
                "agg_decode_tok_s": agg_tok_s,
                "tpot_ms": round(avg_step_ms, 2),
                "sha16": sha16,
                "peak_alloc_gib": res["peak_alloc_gib"],
                "peak_host_rss_gib": read_vm_hwm_gib(),
            }
            res["runs"].append(run_rec)
            print(f"  [ctx={ctx_len} B={conc}] OK | TTFT={run_rec['ttft_s']}s | Dec={agg_tok_s} tok/s | "
                  f"Alloc={run_rec['peak_alloc_gib']}G | RSS={run_rec['peak_host_rss_gib']}G | sha={sha16}", flush=True)
            save(res)
        except torch.cuda.OutOfMemoryError as oom:
            res["runs"].append({"context": ctx_len, "concurrency": conc, "status": "OOM_RUN", "error": str(oom)[:180]})
            print(f"  [ctx={ctx_len} B={conc}] OOM_RUN", flush=True)
            torch.cuda.empty_cache()
            save(res)
        except Exception as ex:
            res["runs"].append({"context": ctx_len, "concurrency": conc, "status": "ERR", "error": str(ex)[:220]})
            print(f"  [ctx={ctx_len} B={conc}] ERR: {ex}", flush=True)
            save(res)
except Exception as ex:
    res["status"] = "OOM_INIT" if ("out of memory" in str(ex).lower() or "budget" in str(ex).lower() or "enough" in str(ex).lower()) else "ERR_INIT"
    res["error"] = str(ex)[:300]
    res["traceback"] = traceback.format_exc()[-600:]
    save(res)
    print(f"[{cfg['engine']} {cfg['model_key']} VRAM={cfg['vram_tier_gib']}G] {res['status']}: {ex}", flush=True)

os._exit(0)
'''


def run_one_cell(
    model_key: str,
    engine_name: str,
    vram_tier: int,
    host_ram_tier: int,
    gpu_id: int,
    timeout_s: int = 420,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    orig_dir = Path(_MODEL_ROOT) / spec["dir"]
    model_path = _ensure_q4_alias(orig_dir) if model_key == "qwen4_35b" else orig_dir

    mem_ratio = VRAM_TIER_MEM_RATIO[vram_tier]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")
    cuda_home = env.get("CUDA_HOME") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else "")
    if cuda_home and os.path.isdir(os.path.join(cuda_home, "bin")):
        env["CUDA_HOME"] = cuda_home
        env["PATH"] = os.path.join(cuda_home, "bin") + ":" + env.get("PATH", "")
    # Clean all ZipInfer env vars first
    for k in list(env.keys()):
        if k.startswith("FREETOKEN_ZIPMP") or k.startswith("FREETOKEN_Q38_") or k.startswith("FREETOKEN_Q36_") or k == "FREETOKEN_DENSE_STAGE_LAYERS":
            env.pop(k, None)

    moe_strategy = "offload"
    cpu_threads = 0
    if engine_name == "zipinfer":
        msum = infer_model_summary_from_config(orig_dir)
        hw = HostHardware(vram_gib=float(vram_tier), host_ram_gib=float(host_ram_tier), mem_ratio=0.85, cpu_cores=64 if host_ram_tier >= 128 else 16)
        max_kv_tokens = max(w[0] * w[1] for w in spec["workloads"])
        plan = resolve_zipinfer_plan(msum, hw, target_ctx=max_kv_tokens, concurrency=1, cache_dir=_CACHE_DIR)
        env.update(plan.env)
        moe_strategy = plan.moe_strategy
        cpu_threads = 40 if moe_strategy == "hybrid" else 0
    else:
        # Unmodified raw BF16 FreeToken baseline
        env["ZIPINFER_MODE"] = "off"
        if not spec["is_moe"]:
            env["FREETOKEN_DENSE_STAGE_LAYERS"] = spec["raw_stage_by_vram"][vram_tier]

    with tempfile.NamedTemporaryFile(prefix="zi_compat_", suffix=".json", delete=False) as tf:
        tmp_path = tf.name

    cfg = {
        "engine": engine_name,
        "model_key": model_key,
        "model_path": str(model_path),
        "is_moe": spec["is_moe"],
        "decode_tokens": spec["decode_tokens"],
        "workloads": spec["workloads"],
        "vram_tier_gib": vram_tier,
        "host_ram_tier_gib": host_ram_tier,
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
    p = argparse.ArgumentParser(description="ZipInfer Low-VRAM & Constrained-RAM Compatibility Benchmark")
    p.add_argument("--models", nargs="+", default=["qwen38_27b", "qwen36_35b", "qwen4_35b"], choices=list(MODEL_SPECS.keys()))
    p.add_argument("--vram-tiers", nargs="+", type=int, default=[12, 16, 24], choices=[12, 16, 24])
    p.add_argument("--host-ram-tier", type=int, default=64, help="Simulated host RAM tier (e.g. 64 or 256)")
    p.add_argument("--engines", nargs="+", default=["freetoken_raw", "zipinfer"], choices=["freetoken_raw", "zipinfer"])
    p.add_argument("--gpu", type=int, default=1, help="Dedicated GPU index (default: 1)")
    p.add_argument("--out", type=Path, default=_RESULTS_DIR / "zipinfer_low_vram_compat.json")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_res: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {"results": []}

    for mk in args.models:
        for vt in args.vram_tiers:
            for eng in args.engines:
                print(f"\n================ {mk} | VRAM={vt} GiB | RAM={args.host_ram_tier} GiB | {eng} ================", flush=True)
                rec = run_one_cell(mk, eng, vt, args.host_ram_tier, args.gpu)
                all_res["results"].append(rec)
                args.out.write_text(json.dumps(all_res, indent=2))
    print(f"\n[DONE] Saved full compatibility matrix to {args.out}")


if __name__ == "__main__":
    main()
