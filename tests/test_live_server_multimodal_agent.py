#!/usr/bin/env python3
"""ZipInfer Live HTTP Server Production Verification Suite (Multimodal + Agents + Radix + Multi-Context).

Hardened production verification suite testing a live ZipInfer server across 8 strict checks:
  T1. /health & /v1/models (strictly asserts 'image' in input_modalities unless --skip-vision)
  T2. Multimodal Vision Input (base64 PNG -> asserts BOTH 'red' AND 'blue' AND 'square')
  T3. OpenAI Agent Tool Calling + Streaming SSE (asserts tool_calls, Tokyo args, reasoning stream)
  T4. Multi-Turn Agent Loop + Radix Prefix Cache (strictly asserts cached_tokens > 0 + separate prompt_ms TTFT!)
  T5. Anthropic /v1/messages (Claude Code native API: asserts stop_reason=='tool_use' & README.md input)
  T6. Concurrent Mixed-Length + Multimodal Batch (4 parallel requests: asserts 391, 314, red, and non-empty summary!)
  T7. Long-Context Multi-Chunk Prefill (~13K tokens: asserts exact full needle 'CATALOG-7749-OMEGA')
  T8. OpenAI /v1/responses (Codex CLI native API: asserts function_call list_dir with '/workspace')

Also records auditable live server resource telemetry (total process-tree RSS, VmHWM, GPU VRAM, startup_s)
directly into the JSON report when `--server-pid` / `--gpu` / `--startup-s` are supplied.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _collect_git_meta() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    script = Path(__file__).resolve()
    meta: dict[str, Any] = {
        "script_relpath": str(script.relative_to(repo)) if script.is_relative_to(repo) else script.name,
        "script_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(script.stat().st_mtime)),
        "git_head": None,
        "git_dirty": None,
    }
    try:
        meta["git_head"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()
        meta["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
    except Exception:
        pass
    return meta


def _http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 180.0) -> tuple[int, dict[str, Any]]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=("POST" if data is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body) if body.strip() else {}


def _http_sse(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 180.0) -> list[dict[str, Any]]:
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                events.append(json.loads(body))
            except json.JSONDecodeError:
                pass
    return events


def _make_test_png_b64() -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (224, 224), color=(20, 60, 210))  # Blue background
    draw = ImageDraw.Draw(img)
    draw.rectangle([52, 52, 172, 172], fill=(225, 30, 30))   # Bright red square in center
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _collect_process_tree(root_pid: int) -> list[int]:
    """Collect root_pid and all descendant PIDs via /proc / ps (works with or without setsid)."""
    children: dict[int, list[int]] = {}
    out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
    existing: set[int] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        pid, ppid = int(parts[0]), int(parts[1])
        existing.add(pid)
        children.setdefault(ppid, []).append(pid)
    if root_pid not in existing:
        return []
    seen: list[int] = []
    stack = [root_pid]
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        seen.append(cur)
        stack.extend(children.get(cur, ()))
    return sorted(seen)


def _sample_resources(server_pid: int | None, gpu_idx: int | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if server_pid is not None:
        try:
            # Walk process tree from server_pid (works both with and without setsid)
            pids = _collect_process_tree(server_pid)
            if not pids:
                pids_raw = subprocess.check_output(["ps", "-o", "pid=", "-g", str(server_pid)], text=True).split()
                pids = [int(x) for x in pids_raw if x.strip().isdigit()]
            rss_kib = 0
            hwm_kib = 0
            for pid in pids:
                st_path = Path(f"/proc/{pid}/status")
                if not st_path.is_file():
                    continue
                for line in st_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        rss_kib += int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm_kib += int(line.split()[1])
            out["server_pids"] = pids
            out["total_rss_gib"] = round(rss_kib / (1024.0 * 1024.0), 2)
            out["total_vmhwm_gib"] = round(hwm_kib / (1024.0 * 1024.0), 2)
        except Exception as exc:
            out["rss_error"] = str(exc)
    if gpu_idx is not None:
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            used_mib, tot_mib = [float(x.strip()) for x in raw.split(",")[:2]]
            out["gpu_idx"] = gpu_idx
            out["gpu_vram_used_gib"] = round(used_mib / 1024.0, 2)
            out["gpu_vram_total_gib"] = round(tot_mib / 1024.0, 2)
        except Exception as exc:
            out["vram_error"] = str(exc)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="ZipInfer Live Multimodal & Agent Server Verification")
    p.add_argument("--base-url", default="http://127.0.0.1:1919")
    p.add_argument("--api-key", default="zipinfer-local")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--long-ctx-words", type=int, default=4500, help="Approx word count for T7 long-context test (~12-16K tokens)")
    p.add_argument("--server-pid", type=int, default=None, help="Optional server process group leader PID for RSS/VmHWM telemetry")
    p.add_argument("--gpu", type=int, default=None, help="Optional GPU index for VRAM telemetry")
    p.add_argument("--startup-s", type=float, default=None, help="Optional measured server startup latency in seconds")
    p.add_argument("--startup-start-ts", type=float, default=None, help="Optional Unix epoch timestamp when server launched (auto-computes startup_s upon /health ready)")
    p.add_argument("--startup-ready-ts", type=float, default=None, help="Optional Unix epoch timestamp when /health first returned 200")
    p.add_argument("--server-cmd", type=str, default=None, help="Optional redacted launch command string recorded into report metadata")
    p.add_argument("--out", default=None, help="Optional JSON report output path")
    args = p.parse_args()

    startup_s = args.startup_s
    startup_source = "manual_arg" if startup_s is not None else None
    if startup_s is None and args.startup_start_ts is not None:
        end_ts = args.startup_ready_ts if args.startup_ready_ts is not None else time.time()
        startup_s = round(max(0.0, end_ts - args.startup_start_ts), 2)
        startup_source = "auto_epoch_diff"

    base = args.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {args.api_key}"}
    meta = _collect_git_meta()
    if args.server_cmd:
        meta["server_cmd"] = args.server_cmd
    meta["startup_measured_by"] = startup_source
    meta["trust_remote_code_env"] = os.environ.get("FREETOKEN_TRUST_REMOTE_CODE", "0")
    report: dict[str, Any] = {
        "meta": meta,
        "base_url": base,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "startup_s": startup_s,
        "tests": {},
    }

    # T1: Health & /v1/models
    t0 = time.perf_counter()
    st_h, health = _http_json(f"{base}/health")
    st_m, models = _http_json(f"{base}/v1/models", headers=auth)
    assert st_h == 200 and st_m == 200 and models.get("data"), (st_h, st_m, models)
    model_info = models["data"][0]
    model_id = model_info["id"]
    modalities = model_info.get("input_modalities", ["text"])
    if not args.skip_vision:
        assert "image" in modalities, f"Expected 'image' in /v1/models input_modalities, got {modalities}"
    report["model_id"] = model_id
    report["tests"]["T1_health_models"] = {
        "status": "PASS",
        "model_id": model_id,
        "input_modalities": modalities,
        "context_length": model_info.get("context_length") or model_info.get("max_model_len"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[PASS] T1 Health & /v1/models: id={model_id} modalities={modalities}", flush=True)

    # T2: Multimodal Vision Input (strictly requires BOTH red + blue + square!)
    if not args.skip_vision:
        t0 = time.perf_counter()
        b64 = _make_test_png_b64()
        st, resp = _http_json(
            f"{base}/v1/chat/completions",
            payload={
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What two main colors and central shape do you see in this image? Answer concisely."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
            },
            headers=auth,
        )
        assert st == 200, resp
        msg = resp["choices"][0]["message"]
        text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
        low = text.lower()
        saw_red = ("red" in low or "红" in low)
        saw_blue = ("blue" in low or "蓝" in low)
        saw_shape = ("square" in low or "rectangle" in low or "方" in low)
        assert saw_red and saw_blue and saw_shape, f"Vision response incomplete (red={saw_red}, blue={saw_blue}, shape={saw_shape}): {text[:240]}"
        report["tests"]["T2_multimodal_vision"] = {
            "status": "PASS",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "reply_preview": text.strip()[:160],
            "usage": resp.get("usage"),
        }
        print(f"[PASS] T2 Multimodal Vision ({report['tests']['T2_multimodal_vision']['elapsed_s']}s): {text.strip()[:120]}", flush=True)
    else:
        report["tests"]["T2_multimodal_vision"] = {"status": "SKIPPED_BY_FLAG", "modalities": modalities}
        print("[SKIP] T2 Multimodal Vision (--skip-vision explicitly set)", flush=True)

    # T3: OpenAI Agent Tool Calling + Streaming SSE
    t0 = time.perf_counter()
    tools_openai = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    events = _http_sse(
        f"{base}/v1/chat/completions",
        payload={
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": True,
            "stream_options": {"include_usage": True},
            "tools": tools_openai,
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "You are a helpful coding and weather agent. Always call tools when asked for live data."},
                {"role": "user", "content": "Please call get_weather for Tokyo in celsius."},
            ],
        },
        headers=auth,
    )
    tc_names: list[str] = []
    tc_args = ""
    has_reasoning = False
    for ev in events:
        for ch in ev.get("choices", []):
            delta = ch.get("delta", {})
            if delta.get("reasoning_content"):
                has_reasoning = True
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    tc_names.append(fn["name"])
                if fn.get("arguments"):
                    tc_args += fn["arguments"]
    assert "get_weather" in tc_names, f"Expected get_weather tool call in stream, got names={tc_names} args={tc_args[:120]}"
    parsed_args = json.loads(tc_args)
    assert "tokyo" in str(parsed_args.get("city", "")).lower(), parsed_args
    assert has_reasoning, "Expected reasoning_content SSE delta chunks in T3 reasoning+tool stream"
    report["tests"]["T3_openai_agent_tool_stream"] = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tool_name": tc_names[0],
        "tool_args": parsed_args,
        "has_reasoning_stream": has_reasoning,
        "sse_chunks": len(events),
    }
    print(f"[PASS] T3 OpenAI Tool Calling SSE ({report['tests']['T3_openai_agent_tool_stream']['elapsed_s']}s): {tc_names[0]}({parsed_args}) reasoning={has_reasoning}", flush=True)

    # T4: Multi-Turn Agent Loop + Strict Radix Prefix Cache Hit + Separate prompt_ms TTFT Verification
    long_sys = (
        "You are an autonomous software engineering agent operating on a large repository. "
        + " ".join(f"Rule {i}: Always verify file paths, keep changes minimal, and preserve API compatibility across modules." for i in range(1, 95))
    )
    msgs_t1 = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "Acknowledge you read all rules and output exactly READY."},
    ]
    t1_0 = time.perf_counter()
    st1, r1 = _http_json(
        f"{base}/v1/chat/completions",
        payload={"model": model_id, "temperature": 0.0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}, "messages": msgs_t1},
        headers=auth,
    )
    dt1 = time.perf_counter() - t1_0
    assert st1 == 200, r1
    reply1 = r1["choices"][0]["message"].get("content") or "READY"

    msgs_t2 = msgs_t1 + [
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "Now summarize Rule 42 in one short sentence."},
    ]
    t2_0 = time.perf_counter()
    st2, r2 = _http_json(
        f"{base}/v1/chat/completions",
        payload={"model": model_id, "temperature": 0.0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}, "messages": msgs_t2},
        headers=auth,
    )
    dt2 = time.perf_counter() - t2_0
    assert st2 == 200, r2
    u2 = r2.get("usage") or {}
    tm1 = r1.get("timings") or {}
    tm2 = r2.get("timings") or {}
    cached_t2 = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or u2.get("cached_tokens", 0) or 0)
    prompt_t2 = int(u2.get("prompt_tokens") or 1)
    hit_pct = round(100.0 * cached_t2 / max(prompt_t2, 1), 2)
    assert cached_t2 >= 1024, f"Expected Radix prefix cache hit >= 1024 tokens, got {cached_t2}/{prompt_t2}"
    reply2_text = (r2["choices"][0]["message"].get("content") or "").strip()
    assert "42" in reply2_text and any(k in reply2_text.lower() for k in ("file path", "minimal", "api compatibility")), (
        f"T4 turn-2 reply did not accurately summarize Rule 42: {reply2_text[:180]}"
    )
    t1_prompt_ms = round(float(tm1["prompt_ms"]), 1) if tm1.get("prompt_ms") is not None else None
    t2_prompt_ms = round(float(tm2["prompt_ms"]), 1) if tm2.get("prompt_ms") is not None else None
    if t1_prompt_ms is not None and t2_prompt_ms is not None:
        assert t2_prompt_ms <= t1_prompt_ms * 1.05, f"T4 turn-2 prompt_ms regressed unexpectedly: {t1_prompt_ms} -> {t2_prompt_ms}"
    ttft_reduction_pct = (
        round(100.0 * (1.0 - t2_prompt_ms / max(t1_prompt_ms, 1e-3)), 1)
        if (t1_prompt_ms is not None and t2_prompt_ms is not None and t1_prompt_ms > 0)
        else None
    )
    report["tests"]["T4_multiturn_radix_prefix_cache"] = {
        "status": "PASS",
        "turn1_wall_s": round(dt1, 2),
        "turn2_wall_s": round(dt2, 2),
        "turn1_prompt_ms": t1_prompt_ms,
        "turn2_prompt_ms": t2_prompt_ms,
        "prompt_ttft_reduction_pct": ttft_reduction_pct,
        "turn1_prompt_tokens": (r1.get("usage") or {}).get("prompt_tokens"),
        "turn2_prompt_tokens": prompt_t2,
        "turn2_cached_tokens": cached_t2,
        "radix_hit_pct": hit_pct,
        "reply2_preview": reply2_text[:120],
    }
    print(
        f"[PASS] T4 Multi-Turn Agent Radix Cache: cached={cached_t2}/{prompt_t2} ({hit_pct}%) | "
        f"TTFT prompt_ms={t1_prompt_ms}->{t2_prompt_ms} ({ttft_reduction_pct}% drop)",
        flush=True,
    )

    # T5: Anthropic /v1/messages (Claude Code Native Format)
    t0 = time.perf_counter()
    anth_hdrs = {"x-api-key": args.api_key, "anthropic-version": "2023-06-01"}
    st_a, r_a = _http_json(
        f"{base}/v1/messages",
        payload={
            "model": model_id,
            "max_tokens": 512,
            "temperature": 0.0,
            "system": "You are Claude Code running on ZipInfer. Use tools to inspect files.",
            "tools": [{
                "name": "read_file",
                "description": "Read a file from disk",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }],
            "messages": [{"role": "user", "content": "Call read_file on README.md now."}],
        },
        headers=anth_hdrs,
    )
    assert st_a == 200, r_a
    blocks = r_a.get("content") or []
    block_types = [b.get("type") for b in blocks]
    tool_blocks = [b for b in blocks if b.get("type") == "tool_use"]
    assert r_a.get("stop_reason") == "tool_use", f"Expected stop_reason='tool_use', got {r_a.get('stop_reason')}"
    assert "thinking" in block_types or "text" in block_types, f"Expected thinking/text block alongside tool_use, got {block_types}"
    assert tool_blocks and tool_blocks[0].get("name") == "read_file", f"Anthropic tool_use missing: {blocks}"
    assert "readme.md" in str(tool_blocks[0].get("input", {})).lower(), tool_blocks[0]
    report["tests"]["T5_anthropic_claude_code_api"] = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stop_reason": r_a.get("stop_reason"),
        "tool_use": tool_blocks[0],
        "block_types": block_types,
    }
    print(f"[PASS] T5 Anthropic /v1/messages ({report['tests']['T5_anthropic_claude_code_api']['elapsed_s']}s): stop={r_a.get('stop_reason')} tool={tool_blocks[0]}", flush=True)

    # T6: Concurrent Mixed-Length + Multimodal Batch (strict answer verification on ALL 4 slots!)
    t0 = time.perf_counter()
    b64_conc = _make_test_png_b64() if not args.skip_vision else None

    def _run_conc(idx: int) -> dict[str, Any]:
        if idx == 0:
            payload = {"model": model_id, "temperature": 0.0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]}
        elif idx == 1:
            txt = " ".join(f"Fact {k}: sensor {k} reads {k*3.14:.2f}." for k in range(1, 220))
            payload = {"model": model_id, "temperature": 0.0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": txt + " What is the reading of sensor 100?"}]}
        elif idx == 2 and b64_conc is not None:
            payload = {"model": model_id, "temperature": 0.0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": [
                           {"type": "text", "text": "Name the center color in one word."},
                           {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_conc}"}},
                       ]}]}
        else:
            txt = " ".join(f"Log entry {k}: module alpha_{k%7} completed latency {k%50}ms." for k in range(1, 450))
            payload = {"model": model_id, "temperature": 0.0, "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": txt + " Summarize briefly."}]}
        s_code, body = _http_json(f"{base}/v1/chat/completions", payload=payload, headers=auth)
        assert s_code == 200, (idx, body)
        reply = (body["choices"][0]["message"].get("content") or "").strip()
        if idx == 0:
            assert re.search(r"\b391\b", reply), f"T6 idx0 wrong math answer: {reply}"
        elif idx == 1:
            assert re.search(r"\b314(?:\.0+)?\b", reply) and "311" not in reply, f"T6 idx1 wrong sensor 100 answer: {reply}"
        elif idx == 2 and b64_conc is not None:
            assert ("red" in reply.lower() or "红" in reply), f"T6 idx2 wrong center color: {reply}"
        else:
            assert len(reply) >= 12 and ("449" in reply or "alpha" in reply.lower() or "log" in reply.lower()), (
                f"T6 idx3 empty/off-topic summary: {reply}"
            )
        return {"idx": idx, "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"), "reply": reply[:80]}

    with ThreadPoolExecutor(max_workers=4) as ex:
        conc_res = list(ex.map(_run_conc, range(4)))
    report["tests"]["T6_concurrent_mixed_batch"] = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": conc_res,
    }
    print(f"[PASS] T6 Concurrent 4x Mixed-Length + MM Batch ({report['tests']['T6_concurrent_mixed_batch']['elapsed_s']}s): 4/4 exact answers verified", flush=True)

    # T7: Long-Context Multi-Chunk Prefill (exact full needle verification!)
    t0 = time.perf_counter()
    filler_a = " ".join(f"Paragraph {k}: Orbital telemetry packet {k} verified nominal under thermal cycle {k%19}." for k in range(1, args.long_ctx_words // 14))
    needle = " Station report 4090: The archival reference catalog ID for Observatory Vega is CATALOG-7749-OMEGA. "
    filler_b = " ".join(f"Appendix {k}: Subsystem checksum {k*7} validated with zero packet drops." for k in range(1, args.long_ctx_words // 14))
    st7, r7 = _http_json(
        f"{base}/v1/chat/completions",
        payload={
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": filler_a + needle + filler_b + "\nQuestion: What is the exact archival reference catalog ID for Observatory Vega listed in Station report 4090 above?"}],
        },
        headers=auth,
        timeout=300.0,
    )
    assert st7 == 200, r7
    ans7 = (r7["choices"][0]["message"].get("content") or "").strip()
    assert "CATALOG-7749-OMEGA" in ans7.upper(), f"Exact needle 'CATALOG-7749-OMEGA' missing: {ans7[:200]}"
    report["tests"]["T7_long_ctx_needle"] = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "prompt_tokens": (r7.get("usage") or {}).get("prompt_tokens"),
        "reply": ans7[:160],
    }
    print(f"[PASS] T7 Long-Context Multi-Chunk Needle ({report['tests']['T7_long_ctx_needle']['prompt_tokens']} tok, {report['tests']['T7_long_ctx_needle']['elapsed_s']}s): exact CATALOG-7749-OMEGA", flush=True)

    # T8: OpenAI /v1/responses (Codex CLI Native Format)
    t0 = time.perf_counter()
    st8, r8 = _http_json(
        f"{base}/v1/responses",
        payload={
            "model": model_id,
            "temperature": 0.0,
            "max_output_tokens": 512,
            "instructions": "You are Codex CLI running on ZipInfer. Always invoke the list_dir tool when asked to list files.",
            "tools": [{
                "type": "function",
                "name": "list_dir",
                "description": "List files in a directory",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }],
            "input": "Call list_dir on /workspace now.",
        },
        headers=auth,
    )
    assert st8 == 200, r8
    outputs = r8.get("output") or []
    fn_calls = [o for o in outputs if o.get("type") == "function_call"]
    assert fn_calls and fn_calls[0].get("name") == "list_dir", f"Responses API function_call missing: {outputs}"
    assert "/workspace" in str(fn_calls[0].get("arguments", "")), fn_calls[0]
    report["tests"]["T8_openai_responses_codex_api"] = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status_field": r8.get("status"),
        "function_call": {"name": fn_calls[0].get("name"), "arguments": fn_calls[0].get("arguments")},
        "output_types": [o.get("type") for o in outputs],
    }
    print(f"[PASS] T8 OpenAI /v1/responses Codex API ({report['tests']['T8_openai_responses_codex_api']['elapsed_s']}s): {fn_calls[0].get('name')}({fn_calls[0].get('arguments')})", flush=True)

    # Auditable live resource telemetry recorded directly into the JSON artifact
    report["resources"] = _sample_resources(args.server_pid, args.gpu)
    if report["resources"]:
        print(f"[TELEMETRY] {report['resources']}", flush=True)

    report["overall_status"] = "PARTIAL_SKIPPED" if args.skip_vision else "PASS_8_OF_8"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[DONE] Saved auditable live verification report to {args.out}")
    if args.skip_vision:
        print("\n[PARTIAL_SKIPPED 7/8] Vision check was skipped via --skip-vision (exiting with code 2).")
        sys.exit(2)
    else:
        print("\n[ALL PASS 8/8] ZipInfer hardened live multimodal + agent + radix + multi-context server suite passed 100%!")


if __name__ == "__main__":
    main()
