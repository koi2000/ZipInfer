#!/usr/bin/env python3
"""ZipInfer Agent-Workload End-to-End Benchmark Suite (SWE-bench / OpenHands / ReAct Patterns).

Evaluates realistic production LLM-Agent serving workloads with ZERO manual per-kernel flags
(controlled solely by ``ZIPINFER_MODE=auto|deterministic|off``):

  - W1 (Multi-Turn Coding Agent Session):
      Turn 0 cold repo/tool-schema ingestion (~4K tokens) followed by 7 consecutive tool-use turns
      appending realistic tool outputs (delta = 16, 64, 128, 256, 512, 128, 64 tokens) onto the
      accumulated RadixCache prefix (>92% prefix hit rate) + 64-token tool-call decode per turn.
  - W2 (Parallel Subagent Fan-Out, B=4):
      4 concurrent subagents sharing a 4K repo/tool prefix, each diverging on a distinct ~128-token
      subtask prompt and decoding 64 tokens concurrently via CUDA Graphs.
  - W3 (Long-Context Repository / Log Diagnosis, 16K):
      16K-token cold context ingestion + 64-token long-context B=1 decode.

Usage:
  CUDA_VISIBLE_DEVICES=1 python benchmarks/zipinfer/bench_agent_workloads.py \\
      --model /path/to/Qwen4-35B-A3B --mode auto --out /tmp/agent_qwen4_auto.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tok_text(tok, target_tokens: int, seed_block: str, header: str = "") -> str:
    unit = seed_block
    raw = header + (unit * max(4, (target_tokens // max(1, len(tok.encode(unit)))) + 4))
    ids = tok.encode(raw, add_special_tokens=False)[:target_tokens]
    return tok.decode(ids, skip_special_tokens=True)


def _measure_generate(llm, eng, prompts: list[str], max_tokens: int) -> dict[str, Any]:
    from freetoken.core import SamplingParams

    dev = eng.device
    pf_ev: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
    dec_ev: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
    orig_fwd = eng.forward_batch
    orig_lf = getattr(llm, "_forward_layer_first_single_req", None)

    def _wrapped(batch, sample_args):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = orig_fwd(batch, sample_args)
        e1.record()
        if batch.is_prefill:
            pf_ev.append((int(batch.input_ids.numel()), e0, e1))
        else:
            dec_ev.append((int(batch.size), e0, e1))
        return out

    def _wrapped_lf(batch, sample_args):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = orig_lf(batch, sample_args)
        e1.record()
        pf_ev.append((int(batch.reqs[0].device_len), e0, e1))
        return out

    eng.forward_batch = _wrapped
    if orig_lf is not None:
        llm._forward_layer_first_single_req = _wrapped_lf
    try:
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
        torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        eng.forward_batch = orig_fwd
        if orig_lf is not None:
            llm._forward_layer_first_single_req = orig_lf

    pf_tokens = sum(t for t, _, _ in pf_ev)
    pf_ms = sum(e0.elapsed_time(e1) for _, e0, e1 in pf_ev)
    dec_steps = [(bs, e0.elapsed_time(e1)) for bs, e0, e1 in dec_ev]
    target_bs = len(prompts)
    full_bs_steps = [ms for bs, ms in dec_steps if bs == target_bs]
    steady = full_bs_steps[2:] if len(full_bs_steps) > 4 else full_bs_steps
    tpot_ms = (sum(steady) / len(steady)) if steady else 0.0
    dec_tps = (1000.0 * target_bs / tpot_ms) if tpot_ms > 0 else 0.0
    return {
        "wall_ms": round(wall_ms, 2),
        "prefill_tokens": int(pf_tokens),
        "ttft_ms": round(pf_ms, 2),
        "tpot_ms": round(tpot_ms, 3),
        "decode_tps": round(dec_tps, 2),
        "num_decode_steps": len(dec_steps),
        "texts": [str(o.get("text", "")) for o in outs],
        "token_ids": [[int(x) for x in (o.get("token_ids") or [])] for o in outs],
    }


def run_agent_suite_on_llm(
    llm,
    *,
    model_name: str = "",
    base_ctx: int = 4096,
    long_ctx: int = 16384,
    subagent_bs: int = 4,
    turn_decode_tokens: int = 64,
    boot_s: float = 0.0,
    reset_cache: bool = False,
) -> dict[str, Any]:
    from freetoken.zip_config import compute_prefill_mode, zipinfer_mode

    eng = llm.engine
    tok = llm.tokenizer
    if reset_cache and hasattr(llm, "cache_manager"):
        cm = llm.cache_manager
        cm.rebuild(cm.num_pages, cm.page_table)
        kv = getattr(eng, "kv_cache", None)
        if kv is not None and hasattr(kv, "k_ov_cnt") and kv.k_ov_cnt is not None:
            kv.k_ov_cnt.zero_()
            kv.v_ov_cnt.zero_()
            kv.idx_ov_cnt.zero_()
            kv.tail_len.zero_()
            kv.open_page_raw.zero_()
            kv._pending_ring.zero_()
        moe_c = getattr(eng, "moe_offload_cache", None)
        if moe_c is not None:
            if hasattr(moe_c, "prefill_hit_rows"):
                moe_c.prefill_hit_rows = 0
                moe_c.prefill_total_rows = 0

    # Warmup 1 short call to settle Triton/cuBLAS JIT
    _ = _measure_generate(llm, eng, ["System check: reply OK."], max_tokens=8)

    # -----------------------------------------------------------------------
    # W1: Multi-Turn Coding Agent Session (8 turns, growing 4K -> ~6K prefix)
    # -----------------------------------------------------------------------
    repo_block = (
        "def dispatch_kernel(block_id: int, cache_slots: list[int], scale: float) -> float:\n"
        "    '''Inspect tile routing metadata, verify exponent bounds, and update prefix state.'''\n"
        "    acc = 0.0\n"
        "    for idx, slot in enumerate(cache_slots):\n"
        "        acc += (slot ^ block_id) * scale / (idx + 1.0)\n"
        "    return acc\n\n"
    )
    sys_prompt = _make_tok_text(
        tok,
        base_ctx,
        repo_block,
        header=(
            "You are an autonomous software engineering agent fixing a bug in a GPU inference runtime.\n"
            "Available tools: read_file(path, start, end), grep_search(query), run_pytest(target), apply_patch(diff).\n"
            "Repository context:\n"
        ),
    )

    delta_schedule = [
        (16, "Tool[run_pytest]: exit_code=1 (FAILED tests/test_radix_gdn.py::test_split)\nNext action: "),
        (64, "Tool[grep_search]: found 6 matches in attention/qsa_zip_tiered.py and layers/moe.py. "),
        (128, "Tool[read_file]: inspected lines 880-950 showing prefill overlap buffer staging and slot map snapshot. "),
        (256, "Tool[run_pytest -vv]: AssertionError on turn 3 prefix reuse; detailed traceback and tensor diff dump follows. "),
        (512, "Tool[read_file]: full diff of kvcache allocation, overflow headroom guard, and MoE active expert compaction. "),
        (128, "Tool[apply_patch]: patch applied cleanly to 2 files; verifying incremental test suite and latency counters. "),
        (64, "Tool[run_pytest]: 12 passed in 0.84s. Summarize root cause and verification concisely: "),
    ]

    w1_turns: list[dict[str, Any]] = []
    history = sys_prompt + "\nUser: Investigate why turn-2 prefix delta prefill slows down and propose the first tool call.\nAssistant:"
    t_w1 = time.perf_counter()

    # Turn 0: Cold base context ingestion
    m0 = _measure_generate(llm, eng, [history], max_tokens=turn_decode_tokens)
    hist_tokens_0 = len(tok.encode(history, add_special_tokens=False))
    w1_turns.append({
        "turn": 0,
        "target_delta": hist_tokens_0,
        "total_prompt_tokens": hist_tokens_0,
        "actual_prefill_tokens": m0["prefill_tokens"],
        "prefix_hit_pct": round(100.0 * max(0, hist_tokens_0 - m0["prefill_tokens"]) / max(1, hist_tokens_0), 1),
        "ttft_ms": m0["ttft_ms"],
        "tpot_ms": m0["tpot_ms"],
        "decode_tps": m0["decode_tps"],
        "wall_ms": m0["wall_ms"],
        "first8_ids": m0["token_ids"][0][:8],
    })
    history = history + m0["texts"][0]

    for ti, (dlen, dseed) in enumerate(delta_schedule, start=1):
        tool_msg = "\n" + _make_tok_text(tok, dlen, dseed + " [trace_line: ok=True, slot=42, page=17] ") + "\nAssistant:"
        history = history + tool_msg
        tot_toks = len(tok.encode(history, add_special_tokens=False))
        mt = _measure_generate(llm, eng, [history], max_tokens=turn_decode_tokens)
        hit_pct = round(100.0 * max(0, tot_toks - mt["prefill_tokens"]) / max(1, tot_toks), 1)
        w1_turns.append({
            "turn": ti,
            "target_delta": dlen,
            "total_prompt_tokens": tot_toks,
            "actual_prefill_tokens": mt["prefill_tokens"],
            "prefix_hit_pct": hit_pct,
            "ttft_ms": mt["ttft_ms"],
            "tpot_ms": mt["tpot_ms"],
            "decode_tps": mt["decode_tps"],
            "wall_ms": mt["wall_ms"],
            "first8_ids": mt["token_ids"][0][:8],
        })
        history = history + mt["texts"][0]

    w1_wall_s = time.perf_counter() - t_w1
    delta_turns = w1_turns[1:]
    w1_summary = {
        "cold_turn0_ttft_ms": w1_turns[0]["ttft_ms"],
        "mean_delta_ttft_ms": round(sum(t["ttft_ms"] for t in delta_turns) / len(delta_turns), 2),
        "mean_prefix_hit_pct": round(sum(t["prefix_hit_pct"] for t in delta_turns) / len(delta_turns), 1),
        "mean_decode_tpot_ms": round(sum(t["tpot_ms"] for t in w1_turns) / len(w1_turns), 3),
        "mean_decode_tps": round(sum(t["decode_tps"] for t in w1_turns) / len(w1_turns), 2),
        "total_session_wall_s": round(w1_wall_s, 3),
        "turns": w1_turns,
    }

    # -----------------------------------------------------------------------
    # W2: Parallel Subagent Fan-Out (B=4 sharing 4K repo/tool prefix)
    # -----------------------------------------------------------------------
    shared_prefix = _make_tok_text(
        tok,
        base_ctx,
        repo_block,
        header="Shared repository architecture and API specification for parallel code review subagents:\n",
    )
    seed_m = _measure_generate(llm, eng, [shared_prefix], max_tokens=1)
    sub_tasks = [
        f"Subagent {i} task: audit module #{i} memory safety, CUDA graph invariants, and radix cache eviction edge cases. "
        for i in range(subagent_bs)
    ]
    sub_prompts = [
        shared_prefix + "\n" + _make_tok_text(tok, 128, st) + "\nFindings:"
        for st in sub_tasks
    ]
    m_w2 = _measure_generate(llm, eng, sub_prompts, max_tokens=turn_decode_tokens)
    w2_summary = {
        "batch_size": subagent_bs,
        "shared_prefix_tokens": base_ctx,
        "seed_ttft_ms": seed_m["ttft_ms"],
        "fanout_prefill_tokens": m_w2["prefill_tokens"],
        "fanout_ttft_ms": m_w2["ttft_ms"],
        "b_decode_tpot_ms": m_w2["tpot_ms"],
        "b_decode_tps": m_w2["decode_tps"],
        "fanout_wall_ms": m_w2["wall_ms"],
        "first8_ids_req0": m_w2["token_ids"][0][:8],
    }

    # -----------------------------------------------------------------------
    # W3: Long-Context Repository / Log Diagnosis (16K cold + B=1 decode)
    # -----------------------------------------------------------------------
    w3_summary: dict[str, Any] = {}
    if long_ctx > 0:
        long_prompt = _make_tok_text(
            tok,
            long_ctx,
            "2026-12-15 INFO [worker-0] step=412 latency_ms=14.2 cache_hit=0.71 active_experts=8 kv_pages=256 status=OK\n",
            header="Analyze the following full CI log trace and identify the anomaly:\n",
        ) + "\nDiagnosis:"
        m_w3 = _measure_generate(llm, eng, [long_prompt], max_tokens=turn_decode_tokens)
        w3_summary = {
            "prompt_tokens": m_w3["prefill_tokens"],
            "ttft_ms": m_w3["ttft_ms"],
            "prefill_tps": round(m_w3["prefill_tokens"] * 1000.0 / max(m_w3["ttft_ms"], 1e-6), 1),
            "decode_tpot_ms": m_w3["tpot_ms"],
            "decode_tps": m_w3["decode_tps"],
            "wall_ms": m_w3["wall_ms"],
            "first8_ids": m_w3["token_ids"][0][:8],
        }

    moe_cache = getattr(eng, "moe_offload_cache", None)
    moe_stats = moe_cache.decode_miss_stats() if moe_cache is not None and hasattr(moe_cache, "decode_miss_stats") else {}

    def _git_meta() -> dict[str, Any]:
        import subprocess
        try:
            head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
            dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
            return {"git_head": head, "git_dirty": dirty}
        except Exception:
            return {"git_head": "unknown", "git_dirty": None}

    def _vmhwm_mib() -> float | None:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
        except Exception:
            pass
        return None

    return {
        "model": model_name or Path(str(getattr(eng.config, "model_path", ""))).name,
        "mode": zipinfer_mode(),
        "compute_prefill_mode": compute_prefill_mode(),
        "zip_l2_env": os.environ.get("FREETOKEN_ZIP_L2_PERSIST", "default"),
        "env_snapshot": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("ZIPINFER_", "FREETOKEN_"))},
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1) if torch.cuda.is_available() else 0.0,
        "host_vmhwm_mib": _vmhwm_mib(),
        **_git_meta(),
        "boot_s": round(boot_s, 2),
        "W1_multiturn_agent": w1_summary,
        "W2_subagent_fanout": w2_summary,
        "W3_long_ctx_agent": w3_summary,
        "moe_stats": moe_stats,
    }


def _scrub_legacy_env() -> None:
    """Scrub inherited legacy FREETOKEN_* and ZIPINFER_* flags so `--mode off` is never silently contaminated."""
    keep_keys = {"FREETOKEN_TRUST_REMOTE_CODE", "ZIPINFER_CACHE_DIR"}
    for k in list(os.environ):
        if k.startswith(("FREETOKEN_", "ZIPINFER_")) and k not in keep_keys:
            os.environ.pop(k, None)


def run_agent_suite(args: argparse.Namespace) -> dict[str, Any]:
    _scrub_legacy_env()
    os.environ["ZIPINFER_MODE"] = args.mode
    if args.zip_l2 is not None:
        os.environ["FREETOKEN_ZIP_L2_PERSIST"] = "1" if args.zip_l2 else "0"

    from freetoken.engine.config import MultimodalConfig
    from freetoken.llm import LLM

    mm_cfg = (
        MultimodalConfig(encoder_weights="host", embed_cache_device="cpu")
        if args.enable_vision
        else MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"}))
    )
    kv_res = args.kv_reserve_tokens if args.kv_reserve_tokens > 0 else max(24576, args.long_ctx + 2048)

    t_boot = time.perf_counter()
    llm = LLM(
        args.model,
        moe_strategy="hybrid",
        moe_cache_auto=True,
        embed_weights="host",
        max_running_req=max(4, args.subagent_bs),
        cuda_graph_max_bs=max(4, args.subagent_bs),
        kv_reserve_tokens=kv_res,
        memory_ratio=args.memory_ratio,
        ple_backend="disk",
        mm=mm_cfg,
    )
    boot_s = time.perf_counter() - t_boot
    try:
        return run_agent_suite_on_llm(
            llm,
            model_name=Path(args.model).name,
            base_ctx=args.base_ctx,
            long_ctx=args.long_ctx,
            subagent_bs=args.subagent_bs,
            turn_decode_tokens=args.turn_decode_tokens,
            boot_s=boot_s,
            reset_cache=args.reset_cache,
        )
    finally:
        llm.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="ZipInfer Agent-Workload Benchmark Suite")
    ap.add_argument("--model", required=True, help="Local model checkpoint directory")
    ap.add_argument("--mode", default="auto", choices=["auto", "deterministic", "off"])
    ap.add_argument("--base-ctx", type=int, default=4096)
    ap.add_argument("--long-ctx", type=int, default=16384)
    ap.add_argument("--subagent-bs", type=int, default=4)
    ap.add_argument("--turn-decode-tokens", type=int, default=64)
    ap.add_argument("--kv-reserve-tokens", type=int, default=0)
    ap.add_argument("--memory-ratio", type=float, default=0.90)
    ap.add_argument("--enable-vision", action="store_true")
    ap.add_argument("--reset-cache", action="store_true")
    ap.add_argument("--zip-l2", type=int, choices=[0, 1], default=None)
    ap.add_argument("--out", default="", help="Optional JSON output file path")
    args = ap.parse_args()

    res = run_agent_suite(args)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
