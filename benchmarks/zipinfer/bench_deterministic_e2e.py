#!/usr/bin/env python3
"""Reproducible Multi-Architecture `--deterministic` End-to-End Repeatability Benchmark.

Launches each model via `scripts/zipinfer_launch.py --deterministic --cache-type naive --text-only`
with `FREETOKEN_TRUST_REMOTE_CODE=0`, verifies live `ZipDet` kernel dispatch in server logs,
and tests greedy (`temperature=0.0, top_k=1`, prompt > 64 tokens) repeatability across:
  - 3x sequential `B=1` runs (`b1_self_consistent`)
  - Concurrent `B=4` batch (`b1_vs_b4_exact_match` and exact common prefix length `lcp_chars`)

Covers all three ZipInfer model architectures:
  - Dense Layer-Swap: `Qwen3.8-27B` (52 GiB)
  - GQA-MoE (`ZipMHAKVCache`): `Qwen3.6-35B-A3B` (67 GiB)
  - QSA-MoE (`ZipQSAKVCache`): `Qwen4-35B-A3B` (106 GiB)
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
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)

MODELS: dict[str, dict[str, Any]] = {
    "qwen38_27b": {"dir": "Qwen3.8-27B", "ctx": 16384, "conc": 4},
    "qwen36_35b": {"dir": "Qwen3.6-35B-A3B", "ctx": 16384, "conc": 4},
    "qwen4_35b": {"dir": "Qwen4-35B-A3B", "ctx": 16384, "conc": 4},
}


def _git_meta() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(_REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        return {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run_one(model_key: str, gpu: int, port: int, log_dir: Path) -> dict[str, Any]:
    spec = MODELS[model_key]
    model_dir = Path(_MODEL_ROOT) / spec["dir"]
    log_path = log_dir / f"deterministic_e2e_{model_key}.log"
    api_key = "zipinfer-det-bench"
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
        "--cache-type", "naive",
        "--deterministic",
        "--text-only",
    ]
    env = os.environ.copy()
    env["FREETOKEN_TRUST_REMOTE_CODE"] = "0"
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")

    print(f"\n=== Deterministic E2E :: {model_key} ({spec['dir']}) on GPU {gpu} port {port} ===", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        ready = False
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"Server {model_key} exited early (rc={proc.returncode})")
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

        hdrs = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

        def call_one(prompt: str) -> str:
            payload = {
                "model": spec["dir"],
                "temperature": 0.0,
                "top_k": 1,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}],
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            return (d["choices"][0]["message"].get("content") or "").strip()

        p0 = (
            "Context: We are auditing deterministic single-GPU LLM inference repeatability across batch sizes B=1 and B=4. "
            "All dense prefill linear projections above 64 tokens are routed through ZipDet 0-ULP INT8 Tensor-Core GEMMs, "
            "MoE routing uses --router-batch-invariant, and MoE execution uses pure-GPU offload without grouped atomicAdd. "
            "Task: List the first 15 prime numbers in ascending order and briefly explain in one sentence why 2 is the only even prime."
        )
        # 1x warmup to load active experts / layers
        _ = call_one(p0)
        b1_runs = [call_one(p0) for _ in range(3)]
        b1_shas = [hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in b1_runs]

        prompts_b4 = [
            p0,
            "Context: Sorting algorithms analysis. " * 10 + "Explain quicksort in 2 short bullet points.",
            "Context: Arithmetic verification task. " * 10 + "Compute 123 * 456 step by step.",
            "Context: Solar system astronomy notes. " * 10 + "Name the 5 planets closest to the Sun.",
        ]
        with ThreadPoolExecutor(max_workers=4) as ex:
            b4_runs = list(ex.map(call_one, prompts_b4))
        b4_p0 = b4_runs[0]
        b4_sha = hashlib.sha256(b4_p0.encode("utf-8")).hexdigest()[:16]

        lcp = 0
        for a, b in zip(b1_runs[0], b4_p0):
            if a == b:
                lcp += 1
            else:
                break

        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        rec = {
            "model": spec["dir"],
            "flags": "--deterministic --cache-type naive --text-only (temperature=0.0, top_k=1, prompt>64 tok)",
            "zipdet_log_activated": ("ZipDet 0-ULP deterministic INT8 TC linear active" in log_txt)
            and ("dispatch mode active: zipdet" in log_txt),
            "b1_sha16": b1_shas,
            "b1_self_consistent": len(set(b1_shas)) == 1,
            "b4_row0_sha16": b4_sha,
            "b1_vs_b4_exact_match": b1_shas[0] == b4_sha,
            "b1_vs_b4_lcp_chars": lcp,
            "b1_len_chars": len(b1_runs[0]),
            "b4_len_chars": len(b4_p0),
            "b1_preview": b1_runs[0][:120],
            "b4_preview": b4_p0[:120],
        }
        print(
            f"  [{model_key}] zipdet_active={rec['zipdet_log_activated']} | "
            f"b1_self_consistent={rec['b1_self_consistent']} ({b1_shas}) | "
            f"b1_vs_b4_exact={rec['b1_vs_b4_exact_match']} (lcp={lcp}/{len(b1_runs[0])})",
            flush=True,
        )
        return rec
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


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-Architecture --deterministic End-to-End Repeatability Benchmark")
    p.add_argument("--models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--base-port", type=int, default=1950)
    p.add_argument("--out", type=Path, default=_RESULTS_DIR / "zipinfer_deterministic_e2e_multi.json")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_doc: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {"models": {}}
    out_doc["meta"] = _git_meta()

    for idx, mk in enumerate(args.models):
        out_doc["models"][mk] = run_one(mk, args.gpu, args.base_port + idx, args.out.parent)
        out_doc["meta"] = _git_meta()
        args.out.write_text(json.dumps(out_doc, indent=2))
    print(f"\n[DONE] Saved multi-architecture deterministic E2E report to {args.out}")


if __name__ == "__main__":
    main()
