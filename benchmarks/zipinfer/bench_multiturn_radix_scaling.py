#!/usr/bin/env python3
"""Reproducible Multi-Turn Long-Context Agent Radix Prefix Cache Scaling Benchmark (4K / 16K / 32K).

Measures real Turn-1 (cold prefill) vs. Turn-2 (warm `hybrid_radix` prefix hit) `prompt_ms` (TTFT),
`cached_tokens`, `radix_hit_pct`, `ttft_speedup_x`, and exact Turn-2 factual recall across
`4K`, `16K`, and `32K` prompt contexts on flagship VLMs launched via `scripts/zipinfer_launch.py`
with `FREETOKEN_TRUST_REMOTE_CODE=0`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen4_35b": {"dir": "Qwen4-35B-A3B", "ctx": 65536, "conc": 4, "extra": ["--text-only"]},
    "qwen36_35b": {"dir": "Qwen3.6-35B-A3B", "ctx": 65536, "conc": 4, "extra": ["--text-only"]},
    "qwen38_27b": {"dir": "Qwen3.8-27B", "ctx": 40960, "conc": 2, "extra": ["--text-only"]},
    "qwen38_flash_next": {"dir": "Qwen3.8-Flash-Next", "ctx": 65536, "conc": 2, "extra": ["--text-only", "--cache-dir", "memory"]},
}


def _git_meta() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(_REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        return {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _post_json(url: str, payload: dict[str, Any], api_key: str, timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_repo_context(target_tokens: int, seed_tag: str) -> tuple[str, str]:
    # ~20 tokens per rule line -> target_tokens // 20 lines, distinct per context tier so no cross-tier cache leakage
    n_lines = max(120, int(target_tokens // 22))
    needle_idx = n_lines // 2
    needle_code = f"RADIX-{seed_tag}-{needle_idx:04d}-VERIFIED"
    lines = [
        f"You are an autonomous repository-scale coding agent (session={seed_tag}). Carefully read every module specification below:"
    ]
    for i in range(1, n_lines + 1):
        if i == needle_idx:
            lines.append(
                f"Spec {i} ({seed_tag}): Critical release checkpoint token for module_{i} is {needle_code}; always report it verbatim when asked."
            )
        else:
            lines.append(
                f"Spec {i} ({seed_tag}): Module_{i} verifies invariant checksum {(i * 37) % 997} and enforces zero-copy tensor alignment across rank {i % 8}."
            )
    return "\n".join(lines), needle_code


def _run_model(model_key: str, ctx_list: list[int], gpu: int, port: int, log_dir: Path) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    model_dir = Path(_MODEL_ROOT) / spec["dir"]
    log_path = log_dir / f"radix_scaling_{model_key}.log"
    api_key = "zipinfer-radix-bench"
    cmd = [
        _PY,
        str(_REPO_ROOT / "scripts" / "zipinfer_launch.py"),
        "--model", str(model_dir),
        "--gpu", str(gpu),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "--ctx", str(spec["ctx"]),
        "--concurrency", str(spec["conc"]),
        "--cache-type", "radix",
        *spec["extra"],
    ]
    env = os.environ.copy()
    env["FREETOKEN_TRUST_REMOTE_CODE"] = "0"
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")

    print(f"\n=== Radix Scaling :: {model_key} ({spec['dir']}) on GPU {gpu} port {port} ===", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    res: dict[str, Any] = {"model": spec["dir"], "model_key": model_key, "contexts": []}
    try:
        ready = False
        for _ in range(480):
            if proc.poll() is not None:
                raise RuntimeError(f"Server {model_key} exited early with code {proc.returncode}")
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            if "API server is ready" in txt:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
            time.sleep(1)
        if not ready:
            raise TimeoutError(f"Server {model_key} timed out waiting for readiness")

        # 1 short warmup turn to settle CUDA graphs / caches
        _post_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": spec["dir"],
                "temperature": 0.0,
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Reply OK."}],
            },
            api_key,
        )

        for ctx_toks in ctx_list:
            tag = f"{model_key}_{ctx_toks}"
            sys_prompt, needle_code = _build_repo_context(ctx_toks, tag)
            msgs_t1 = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Acknowledge you read all module specs and reply READY."},
            ]
            t1_0 = time.perf_counter()
            r1 = _post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": spec["dir"],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": msgs_t1,
                },
                api_key,
            )
            dt1 = time.perf_counter() - t1_0
            rep1 = (r1["choices"][0]["message"].get("content") or "READY").strip()

            msgs_t2 = msgs_t1 + [
                {"role": "assistant", "content": rep1},
                {"role": "user", "content": "What is the exact critical release checkpoint token listed in the specifications above? Reply with only the token."},
            ]
            t2_0 = time.perf_counter()
            r2 = _post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": spec["dir"],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": msgs_t2,
                },
                api_key,
            )
            dt2 = time.perf_counter() - t2_0
            rep2 = (r2["choices"][0]["message"].get("content") or "").strip()

            u1 = r1.get("usage") or {}
            u2 = r2.get("usage") or {}
            tm1 = r1.get("timings") or {}
            tm2 = r2.get("timings") or {}
            p1_tok = int(u1.get("prompt_tokens") or 0)
            p2_tok = int(u2.get("prompt_tokens") or 0)
            cached_t2 = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or u2.get("cached_tokens", 0) or 0)
            p1_ms = round(float(tm1.get("prompt_ms") or dt1 * 1000.0), 1)
            p2_ms = round(float(tm2.get("prompt_ms") or dt2 * 1000.0), 1)
            hit_pct = round(100.0 * cached_t2 / max(p2_tok, 1), 2)
            speedup = round(p1_ms / max(p2_ms, 0.1), 2)
            drop_pct = round(100.0 * (1.0 - p2_ms / max(p1_ms, 0.1)), 1)
            exact_recall = needle_code in rep2
            row = {
                "target_ctx": ctx_toks,
                "turn1_prompt_tokens": p1_tok,
                "turn2_prompt_tokens": p2_tok,
                "turn2_cached_tokens": cached_t2,
                "radix_hit_pct": hit_pct,
                "turn1_prompt_ms": p1_ms,
                "turn2_prompt_ms": p2_ms,
                "ttft_speedup_x": speedup,
                "ttft_reduction_pct": drop_pct,
                "turn1_wall_s": round(dt1, 2),
                "turn2_wall_s": round(dt2, 2),
                "exact_recall": exact_recall,
                "reply2_preview": rep2[:80],
            }
            res["contexts"].append(row)
            print(
                f"  [{model_key} @ {p2_tok} tok] cached={cached_t2} ({hit_pct}%) | "
                f"TTFT {p1_ms} -> {p2_ms} ms ({speedup}x, -{drop_pct}%) | recall={exact_recall}",
                flush=True,
            )
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
        log_f.close()
        time.sleep(5)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-Turn Long-Context Agent Radix Prefix Cache Scaling Benchmark")
    p.add_argument("--models", nargs="+", default=list(MODEL_SPECS.keys()), choices=list(MODEL_SPECS.keys()))
    p.add_argument("--contexts", nargs="+", type=int, default=[4096, 16384, 32768])
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--base-port", type=int, default=1940)
    p.add_argument("--out", type=Path, default=_RESULTS_DIR / "zipinfer_multiturn_radix_scaling.json")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_doc: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {"models": {}}
    out_doc["meta"] = _git_meta()

    for idx, mk in enumerate(args.models):
        rec = _run_model(mk, args.contexts, args.gpu, args.base_port + idx, args.out.parent)
        out_doc["models"][mk] = rec
        out_doc["meta"] = _git_meta()
        args.out.write_text(json.dumps(out_doc, indent=2))
    print(f"\n[DONE] Saved multi-turn long-context Radix scaling report to {args.out}")


if __name__ == "__main__":
    main()
