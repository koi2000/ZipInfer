#!/usr/bin/env python3
"""End-to-end benchmark & verification suite for ZipInfer Phase 1 (MTP Verify CUDA Graph +
OS-ZipFloat Draft) and Phase 2 (CUDA VMM Unified Dynamic KV+MoE Buffer Pool).

Examples:
  # Phase 1: non-MTP vs MTP(eager) vs MTP(Verify Graph + OS-ZipFloat Draft) across B=1,2,4 & k=1,2,3/adaptive
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=python python benchmarks/zipinfer/bench_phase1_phase2_e2e.py \
      --suite phase1 --model-path /path/to/Qwen4-35B-A3B --out phase1_qwen4.json

  # Phase 2: single persistent 1M-capable server (NO restart!) stepped 4K->32K->128K->256K->512K->4K
  #          + comparison vs static host_zip(1M) and static vram_zip(64K)
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=python python benchmarks/zipinfer/bench_phase1_phase2_e2e.py \
      --suite phase2 --model-path /path/to/Qwen4-35B-A3B --out phase2_qwen4_1m.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


_CODE_SNIPPET = (
    "def merge_intervals(intervals):\n"
    "    intervals.sort(key=lambda x: x[0])\n"
    "    merged = []\n"
    "    for s, e in intervals:\n"
    "        if not merged or merged[-1][1] < s:\n"
    "            merged.append([s, e])\n"
    "        else:\n"
    "            merged[-1][1] = max(merged[-1][1], e)\n"
    "    return merged\n\n"
)


def _http_json(url: str, *, payload: dict[str, Any] | None = None, method: str | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_ready(port: int, proc: subprocess.Popen, log_path: Path, timeout_s: float = 420.0) -> None:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        try:
            body = _http_json(url, timeout=5.0)
            if body.get("status") == "ok" or body.get("ready") is True:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server on port {port} did not become ready within {timeout_s}s")


def _wait_gpu_released(timeout_s: float = 60.0) -> None:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not vis.isdigit():
        time.sleep(3.0)
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", vis, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10.0,
            ).strip()
            if int(out.splitlines()[0].strip()) < 500:
                return
        except Exception:
            pass
        time.sleep(1.0)


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=15.0)
    _wait_gpu_released()


def _start_server(
    model_path: str,
    port: int,
    extra_args: list[str],
    env_overrides: dict[str, str],
    log_path: Path,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [
        sys.executable, "-m", "freetoken",
        "--model-path", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-running-req", "4",
        "--enable-timings-report",
        *extra_args,
    ]
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    try:
        _wait_ready(port, proc, log_path)
    except Exception:
        _stop_server(proc)
        fh.close()
        raise
    return proc


def _flush_cache(port: int) -> None:
    try:
        _http_json(f"http://127.0.0.1:{port}/v1/cache/flush", method="POST", timeout=30.0)
    except Exception:
        pass


def _get_stats(port: int) -> dict[str, Any]:
    return _http_json(f"http://127.0.0.1:{port}/v1/stats", timeout=15.0)


def _make_prompt_for_tokens(target_tokens: int, salt: int = 0) -> str:
    # ~96-99 tokens per repeat block; calibrated uniquely per salt to avoid unintended prefix hit.
    n_blocks = max(1, target_tokens // 96)
    header = f"Benchmark context id={salt}, target_tokens={target_tokens}.\n"
    body = "".join(f"# block {salt}_{i}\n{_CODE_SNIPPET}" for i in range(n_blocks))
    return (
        header
        + body
        + "\nSummarize the time and space complexity of merge_intervals above and write a clean Python unit test with 5 edge cases."
    )


def _stream_completion(
    port: int,
    prompt: str,
    max_tokens: int,
    *,
    temperature: float = 0.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=660.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    comp_toks = int(usage.get("completion_tokens", 0) or 0)
    prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else ((t_end - t_start) * 1000.0)
    dec_s = max(1e-6, (t_end - t_first) if t_first is not None else (t_end - t_start))
    tpot_ms = (dec_s * 1000.0 / max(1, comp_toks - 1)) if comp_toks > 1 else 0.0
    tok_s = (max(1, comp_toks - 1) / dec_s) if comp_toks > 1 else 0.0
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(tok_s, 2),
        "text": "".join(chunks),
        "timings": timings,
    }


def _run_concurrent(port: int, prompts: list[str], max_tokens: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(_stream_completion, port, p, max_tokens) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = max(1e-6, time.perf_counter() - t0)
    tot_comp = sum(r["completion_tokens"] for r in res)
    tot_draft = sum(int((r.get("timings") or {}).get("draft_n", 0) or 0) for r in res)
    tot_acc = sum(int((r.get("timings") or {}).get("draft_n_accepted", 0) or 0) for r in res)
    accept_rate = round(tot_acc / tot_draft, 4) if tot_draft > 0 else None
    return {
        "batch_size": len(prompts),
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "agg_tok_s": round(tot_comp / wall_s, 2),
        "avg_ttft_ms": round(sum(r["ttft_ms"] for r in res) / len(res), 2),
        "avg_tpot_ms": round(sum(r["tpot_ms"] for r in res) / len(res), 2),
        "draft_n": tot_draft,
        "draft_n_accepted": tot_acc,
        "accept_rate": accept_rate,
        "per_req": [{k: v for k, v in r.items() if k != "text"} for r in res],
        "texts": [r["text"] for r in res],
    }


def run_phase1(args) -> dict[str, Any]:
    """Compare non-MTP vs MTP (eager) vs MTP (Verify CUDA Graph + OS-ZipFloat Draft) across B=1,2,4 & k=1,2,3/adaptive."""
    prompts_b1 = [_make_prompt_for_tokens(1024, salt=101)]
    prompts_b2 = [_make_prompt_for_tokens(1024, salt=201 + i) for i in range(2)]
    prompts_b4 = [_make_prompt_for_tokens(1024, salt=401 + i) for i in range(4)]

    configs: list[tuple[str, list[str], dict[str, str]]] = [
        ("non_mtp_auto", ["--kv-reserve-tokens", "65536"], {"ZIPINFER_MODE": "auto"}),
        (
            "mtp_eager_k3",
            ["--kv-reserve-tokens", "65536", "--speculative-algorithm", "mtp", "--speculative-num-steps", "3", "--cuda-graph-max-bs", "0"],
            {"ZIPINFER_MODE": "auto"},
        ),
        (
            "mtp_graph_k1",
            ["--kv-reserve-tokens", "65536", "--speculative-algorithm", "mtp", "--speculative-num-steps", "1"],
            {"ZIPINFER_MODE": "auto"},
        ),
        (
            "mtp_graph_k2",
            ["--kv-reserve-tokens", "65536", "--speculative-algorithm", "mtp", "--speculative-num-steps", "2"],
            {"ZIPINFER_MODE": "auto"},
        ),
        (
            "mtp_graph_k3",
            ["--kv-reserve-tokens", "65536", "--speculative-algorithm", "mtp", "--speculative-num-steps", "3"],
            {"ZIPINFER_MODE": "auto"},
        ),
        (
            "mtp_graph_adaptive_k3",
            ["--kv-reserve-tokens", "65536", "--speculative-algorithm", "mtp", "--speculative-num-steps", "3", "--spec-adaptive-k"],
            {"ZIPINFER_MODE": "auto"},
        ),
    ]

    results: dict[str, Any] = {"model_path": args.model_path, "runs": {}}
    ref_text_b1: str | None = None

    with tempfile.TemporaryDirectory(prefix="zipinfer_p1_") as tmp:
        for name, extra_args, env_ov in configs:
            log_path = Path(tmp) / f"{name}.log"
            print(f"\n[Phase 1] Starting {name} ...", flush=True)
            proc = _start_server(args.model_path, args.port, extra_args, env_ov, log_path)
            try:
                log_txt = log_path.read_text(errors="replace")
                skipped_verify_graph = "Skipping CUDA graph capture for phase='verify'" in log_txt
                has_os_zip_draft = "OS-ZipFloat MTP Draft attached" in log_txt
                graph_lines = [
                    ln.strip()
                    for ln in log_txt.splitlines()
                    if any(k in ln for k in ("CUDA graphs", "UnifiedVMMPool", "OS-ZipFloat MTP Draft", "OffloadMoeCache VMM", "ChainGraphs", "extend_graphs", "MTP"))
                ][:16]
                # Warmup
                _stream_completion(args.port, "Hello, reply with OK.", 8)
                _flush_cache(args.port)

                b1 = _run_concurrent(args.port, prompts_b1, args.max_tokens)
                _flush_cache(args.port)
                b2 = _run_concurrent(args.port, prompts_b2, args.max_tokens)
                _flush_cache(args.port)
                b4 = _run_concurrent(args.port, prompts_b4, args.max_tokens)

                if ref_text_b1 is None:
                    ref_text_b1 = b1["texts"][0]
                    greedy_match = True
                else:
                    greedy_match = (b1["texts"][0] == ref_text_b1)

                stats = _get_stats(args.port)
                entry = {
                    "skipped_verify_graph": skipped_verify_graph,
                    "has_os_zip_draft": has_os_zip_draft,
                    "greedy_b1_exact_match": greedy_match,
                    "log_highlights": graph_lines,
                    "b1": {k: v for k, v in b1.items() if k != "texts"},
                    "b2": {k: v for k, v in b2.items() if k != "texts"},
                    "b4": {k: v for k, v in b4.items() if k != "texts"},
                    "stats_vmm": stats.get("vmm_pool"),
                }
                results["runs"][name] = entry
                if args.out:
                    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(
                    f"  [DONE] {name}: skip_verify_graph={skipped_verify_graph}, zip_draft={has_os_zip_draft}, "
                    f"greedy_match={greedy_match}, acc_b1={b1['accept_rate']} | "
                    f"B1={b1['avg_tpot_ms']}ms ({b1['agg_tok_s']} tok/s, TTFT={b1['avg_ttft_ms']}ms) | "
                    f"B2={b2['agg_tok_s']} tok/s (acc={b2['accept_rate']}) | "
                    f"B4={b4['agg_tok_s']} tok/s (acc={b4['accept_rate']})",
                    flush=True,
                )
            finally:
                _stop_server(proc)
                time.sleep(2.0)

    return results


def run_phase2(args) -> dict[str, Any]:
    """Live single-instance 1M stepped context stress test (NO restart!) + static baselines."""
    stages = [
        ("4K_initial", 4096, 1001),
        ("32K", 32768, 1002),
        ("128K", 131072, 1003),
        ("256K", 262144, 1004),
        ("512K", 524288, 1005),
        ("4K_rebound", 4096, 1006),
    ]

    results: dict[str, Any] = {"model_path": args.model_path, "unified_vmm_1m": [], "static_host_zip_1m": [], "static_vram_zip_64k": []}

    with tempfile.TemporaryDirectory(prefix="zipinfer_p2_") as tmp:
        # 1. Unified VMM 1M — ONE persistent server instance, ZERO restarts!
        log_vmm = Path(tmp) / "vmm_1m.log"
        print("\n[Phase 2] Starting SINGLE persistent 1M Unified VMM server (NO restart!) ...", flush=True)
        proc = _start_server(
            args.model_path,
            args.port,
            ["--kv-reserve-tokens", "1048576"],
            {"ZIPINFER_MODE": "auto"},
            log_vmm,
        )
        try:
            _stream_completion(args.port, "Warmup.", 8)
            _flush_cache(args.port)
            prev_active = 0
            prev_missing = 0
            for label, target_toks, salt in stages:
                if label == "4K_rebound":
                    _flush_cache(args.port)
                    time.sleep(0.5)
                prompt = _make_prompt_for_tokens(target_toks, salt=salt)
                r = _stream_completion(args.port, prompt, args.max_tokens)
                post_stats = _get_stats(args.port)
                vmm_stage = dict((r.get("timings") or {}).get("vmm_stage") or {})
                cur_a = int(vmm_stage.get("moe_stat_active", 0) or 0)
                cur_m = int(vmm_stage.get("moe_stat_missing", 0) or 0)
                if cur_a > prev_active:
                    stage_hit = round(max(0.0, 1.0 - (cur_m - prev_missing) / (cur_a - prev_active)), 4)
                    vmm_stage["stage_moe_hit_rate"] = stage_hit
                    prev_active, prev_missing = cur_a, cur_m
                vmm_post = post_stats.get("vmm_pool") or {}
                rec = {
                    "stage": label,
                    "target_tokens": target_toks,
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "ttft_ms": r["ttft_ms"],
                    "tpot_ms": r["tpot_ms"],
                    "decode_tok_s": r["decode_tok_s"],
                    "vmm_stage": vmm_stage,
                    "vmm_post": vmm_post,
                }
                results["unified_vmm_1m"].append(rec)
                if args.out:
                    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
                hit_disp = vmm_stage.get("stage_moe_hit_rate", vmm_stage.get("moe_hit_rate"))
                print(
                    f"  [VMM 1M] {label:12s} ({r['prompt_tokens']:6d} tok): TTFT={r['ttft_ms']:8.1f} ms | "
                    f"TPOT={r['tpot_ms']:6.2f} ms ({r['decode_tok_s']:5.1f} tok/s) | "
                    f"vram_kv={vmm_stage.get('vram_kv_pages')}p, host_kv={vmm_stage.get('host_kv_pages')}p, "
                    f"moe_slots={vmm_stage.get('active_moe_slots')}, hit={hit_disp}, "
                    f"sw_ms={vmm_stage.get('last_switch_ms')}, recaptures={vmm_stage.get('graph_recapture_count')}",
                    flush=True,
                )
        finally:
            _stop_server(proc)
            time.sleep(2.0)

        # 2. Static host_zip (1M) baseline
        log_host = Path(tmp) / "static_host_1m.log"
        print("\n[Phase 2] Starting static host_zip (1M) baseline ...", flush=True)
        proc = _start_server(
            args.model_path,
            args.port,
            ["--kv-reserve-tokens", "1048576"],
            {"ZIPINFER_MODE": "auto", "ZIPINFER_KV_TIER": "host_zip"},
            log_host,
        )
        try:
            _stream_completion(args.port, "Warmup.", 8)
            _flush_cache(args.port)
            for label, target_toks, salt in stages[:5]:
                _flush_cache(args.port)
                r = _stream_completion(args.port, _make_prompt_for_tokens(target_toks, salt=salt + 100), args.max_tokens)
                results["static_host_zip_1m"].append({
                    "stage": label,
                    "prompt_tokens": r["prompt_tokens"],
                    "ttft_ms": r["ttft_ms"],
                    "tpot_ms": r["tpot_ms"],
                    "decode_tok_s": r["decode_tok_s"],
                })
                print(
                    f"  [host_zip 1M] {label:12s}: TTFT={r['ttft_ms']:8.1f} ms | TPOT={r['tpot_ms']:6.2f} ms ({r['decode_tok_s']:5.1f} tok/s)",
                    flush=True,
                )
        finally:
            _stop_server(proc)
            time.sleep(2.0)

        # 3. Static vram_zip (64K) baseline
        log_vram = Path(tmp) / "static_vram_64k.log"
        print("\n[Phase 2] Starting static vram_zip (64K) baseline ...", flush=True)
        proc = _start_server(
            args.model_path,
            args.port,
            ["--kv-reserve-tokens", "65536"],
            {"ZIPINFER_MODE": "auto", "ZIPINFER_KV_TIER": "vram_zip"},
            log_vram,
        )
        try:
            _stream_completion(args.port, "Warmup.", 8)
            _flush_cache(args.port)
            for label, target_toks, salt in stages[:2]:  # 4K and 32K fit inside 64K
                _flush_cache(args.port)
                r = _stream_completion(args.port, _make_prompt_for_tokens(target_toks, salt=salt + 200), args.max_tokens)
                results["static_vram_zip_64k"].append({
                    "stage": label,
                    "prompt_tokens": r["prompt_tokens"],
                    "ttft_ms": r["ttft_ms"],
                    "tpot_ms": r["tpot_ms"],
                    "decode_tok_s": r["decode_tok_s"],
                })
                print(
                    f"  [vram_zip 64K] {label:12s}: TTFT={r['ttft_ms']:8.1f} ms | TPOT={r['tpot_ms']:6.2f} ms ({r['decode_tok_s']:5.1f} tok/s)",
                    flush=True,
                )
        finally:
            _stop_server(proc)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="ZipInfer Phase 1 & Phase 2 E2E Benchmark Suite")
    ap.add_argument("--suite", choices=("phase1", "phase2"), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--port", type=int, default=1921)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = run_phase1(args) if args.suite == "phase1" else run_phase2(args)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.out}")
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
