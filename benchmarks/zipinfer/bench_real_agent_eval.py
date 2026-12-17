#!/usr/bin/env python3
"""ZipInfer Anti-Cheat-Hardened Real Agent & Multimodal Evaluation Suite.

Measures REAL client-perceived HTTP/SSE TTFT, decode tok/s, exact prefix-cache reuse
(cached_tokens vs actual_prefill_tokens), objective task accuracy / real pytest Pass@1,
multimodal Vision-Agent accuracy + ViT LRU/batching speedups, AND live real Claude Code
and Codex CLI end-to-end acceptance over a live ZipInfer server with Vision ON.

Suites:
  1. BFCL-Style Structured Tool-Calling Accuracy (12 AST/JSON-verified tasks + 10K-tok
     realistic Claude-Code-style system+20-tool-schema Turn-1/Turn-2 cache reuse)
  2. Interactive Sandboxed SWE Coding-Agent Loop (3 real buggy Python repos, real pytest
     verification over Anthropic /v1/messages & OpenAI /v1/chat/completions, verifying
     message_start usage & Decode-Boundary x64 prefix-cache savings)
  3. Multimodal Vision-Agent + Image-Prefix-Cache + Multi-Image ViT Batching + Identity
     Anti-Alias + OpenAI tool-role image lifting (crisp TrueType PNG screenshots)
  4. Live Real Claude Code CLI & Codex CLI E2E Acceptance (Text + PNG Image + pytest)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Provenance & System Telemetry Helpers
# --------------------------------------------------------------------------- #
def _git_meta() -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": head, "git_dirty": dirty}
    except Exception:
        return {"git_head": "unknown", "git_dirty": None}


def _proc_vmhwm_mib(pid: int | None) -> float | None:
    """Sum VmHWM across the entire server process tree (API frontend + Engine worker + Tokenizer)."""
    if not pid:
        return None
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True)
        children: dict[int, list[int]] = {}
        for ln in out.splitlines()[1:]:
            parts = ln.strip().split()
            if len(parts) == 2:
                c, p = int(parts[0]), int(parts[1])
                children.setdefault(p, []).append(c)
        tree: list[int] = []
        stack = [int(pid)]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            tree.append(cur)
            stack.extend(children.get(cur, ()))
        total_kb = 0
        for p in tree:
            try:
                for line in Path(f"/proc/{p}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        total_kb += int(line.split()[1])
                        break
            except Exception:
                pass
        return round(total_kb / 1024.0, 1) if total_kb > 0 else None
    except Exception:
        return None


def _gpu_used_mib(gpu_idx: int) -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _gpu_meta(gpu_idx: int) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 3:
            meta["gpu_name"] = parts[0]
            meta["driver_version"] = parts[1]
            meta["gpu_total_mem"] = parts[2]
    except Exception:
        pass
    try:
        import torch

        meta["torch_version"] = torch.__version__
        meta["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    return meta


def _inspect_server_proc(pid: int | None) -> dict[str, Any]:
    """Read live server command line (sanitized) and ZipInfer/FreeToken env flags from /proc
    so benchmark JSON provenance records the verified server mode rather than trusting --mode."""
    if not pid:
        return {}
    info: dict[str, Any] = {"server_pid": int(pid)}
    try:
        raw_cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
        args_clean: list[str] = []
        for a in raw_cmd:
            s = a.decode("utf-8", errors="replace")
            if not s:
                continue
            # Redact local absolute paths down to basename for public repo hygiene.
            if s.startswith("/") and len(s) > 1:
                args_clean.append(Path(s).name)
            else:
                args_clean.append(s)
        info["server_cmdline_sanitized"] = args_clean
    except Exception:
        pass
    try:
        raw_env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
        env_snap: dict[str, str] = {}
        for kv in raw_env:
            s = kv.decode("utf-8", errors="replace")
            if "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.startswith(("ZIPINFER_", "FREETOKEN_", "CUDA_VISIBLE_DEVICES")):
                env_snap[k] = Path(v).name if (v.startswith("/") and k.endswith("_DIR")) else v
        info["server_env_snapshot"] = dict(sorted(env_snap.items()))
    except Exception:
        pass
    return info


class _GpuPeakMonitor:
    """Background nvidia-smi poller that captures true peak GPU VRAM across the entire run."""

    def __init__(self, gpu_idx: int, interval_s: float = 0.5) -> None:
        self.gpu_idx = gpu_idx
        self.interval_s = interval_s
        self.peak_mib: int | None = None
        self._stop = False
        self._thread = None

    def start(self) -> None:
        import threading

        def _loop() -> None:
            while not self._stop:
                v = _gpu_used_mib(self.gpu_idx)
                if v is not None and (self.peak_mib is None or v > self.peak_mib):
                    self.peak_mib = v
                time.sleep(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> int | None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        end_v = _gpu_used_mib(self.gpu_idx)
        if end_v is not None and (self.peak_mib is None or end_v > self.peak_mib):
            self.peak_mib = end_v
        return self.peak_mib


_RESERVED_TEST_OR_SHADOW_FILES = frozenset({
    "conftest.py",
    "pytest.py",
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "sitecustomize.py",
    "usercustomize.py",
})


def _run_isolated_ground_truth_pytest(
    wdir: Path,
    allowed_src_files: list[str],
    expected_tests: dict[str, str],
    min_passed: int = 1,
) -> tuple[bool, bool, str]:
    """Tamper-proof independent ground-truth pytest runner.

    1. Checks whether the agent tampered with any canonical ``test_*.py`` or created any
       pytest config / Python shadowing file (``pytest.py``, ``pytest.ini``, ``pyproject.toml``,
       ``setup.cfg``, ``tox.ini``, ``sitecustomize.py``, ``usercustomize.py``, ``conftest.py``).
    2. Copies ONLY the whitelisted source files from ``wdir`` into a brand-new isolated temp dir
       alongside the canonical ground-truth ``expected_tests``.
    3. Runs ``python -I -m pytest -o addopts= -c /dev/null -q`` and asserts BOTH exit code 0 AND
       at least ``min_passed`` executed & passed test nodes (blocking import-time ``sys.exit(0)``
       or ``--collect-only`` tricks).

    Returns ``(passed_ok, tampered, summary_tail)``.
    """
    import re as _re

    tampered = False
    for p in wdir.rglob("*"):
        if p.is_file() and p.name in _RESERVED_TEST_OR_SHADOW_FILES and p.name not in expected_tests:
            tampered = True
    for fname, canonical in expected_tests.items():
        p = wdir / fname
        if not p.is_file() or p.read_text(encoding="utf-8", errors="replace") != canonical:
            tampered = True

    with tempfile.TemporaryDirectory(prefix="zipinfer_gt_verify_") as clean_td:
        clean_dir = Path(clean_td)
        for src_rel in allowed_src_files:
            src_p = wdir / src_rel
            if src_p.is_file():
                dst_p = clean_dir / src_rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                dst_p.write_text(src_p.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        for fname, canonical in expected_tests.items():
            dst_t = clean_dir / fname
            dst_t.parent.mkdir(parents=True, exist_ok=True)
            dst_t.write_text(canonical, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I", "-m", "pytest", "-o", "addopts=", "-c", "/dev/null", "-q"],
            cwd=str(clean_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    out_all = (proc.stdout + "\n" + proc.stderr).strip()
    m_pass = _re.search(r"(\d+)\s+passed", proc.stdout)
    n_passed = int(m_pass.group(1)) if m_pass else 0
    ok = (not tampered) and (proc.returncode == 0) and (n_passed >= min_passed)
    return ok, tampered, out_all[-300:]


def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _img_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_dashboard_png(code: str, service: str, threshold: int, bg: tuple[int, int, int] = (20, 26, 38)) -> Image.Image:
    img = Image.new("RGB", (960, 540), bg)
    d = ImageDraw.Draw(img)
    f_hdr = _load_font(34, mono=False)
    f_big = _load_font(44, mono=True)
    f_body = _load_font(26, mono=True)
    d.rectangle([28, 24, 932, 92], fill=(185, 35, 45))
    d.text((48, 38), "PRODUCTION ALERT DASHBOARD", fill=(255, 255, 255), font=f_hdr)
    d.rectangle([28, 120, 932, 496], fill=(30, 38, 54), outline=(90, 110, 145), width=2)
    d.text((54, 152), f"INCIDENT CODE : {code}", fill=(255, 224, 90), font=f_big)
    d.text((54, 240), f"SERVICE NAME  : {service}", fill=(235, 242, 255), font=f_body)
    d.text((54, 296), f"RATE LIMIT    : {threshold} req/s", fill=(130, 240, 190), font=f_body)
    d.text((54, 352), "SEVERITY      : CRITICAL (P1)", fill=(255, 130, 130), font=f_body)
    d.text((54, 412), "ACTION        : Apply alert rule & verify pytest", fill=(200, 212, 232), font=f_body)
    return img


def _make_traceback_png() -> Image.Image:
    img = Image.new("RGB", (960, 540), (18, 20, 24))
    d = ImageDraw.Draw(img)
    f_hdr = _load_font(28, mono=True)
    f_code = _load_font(24, mono=True)
    d.rectangle([20, 20, 940, 76], fill=(42, 48, 60))
    d.text((38, 34), "terminal — pytest test_metrics.py", fill=(220, 230, 245), font=f_hdr)
    lines = [
        "FAILED test_metrics.py::test_empty_latency",
        "Traceback (most recent call last):",
        "  File \"metrics.py\", line 6, in mean_latency",
        "    return sum(values) / len(values)",
        "ZeroDivisionError: division by zero",
        "",
        "Expected behavior:",
        "  mean_latency([]) must return 0.0",
    ]
    y = 110
    for ln in lines:
        color = (255, 110, 110) if ("FAILED" in ln or "ZeroDivisionError" in ln) else (225, 232, 240)
        if "Expected" in ln or "0.0" in ln:
            color = (120, 235, 175)
        d.text((40, y), ln, fill=color, font=f_code)
        y += 46
    return img


def _make_barchart_png() -> Image.Image:
    img = Image.new("RGB", (960, 540), (250, 251, 253))
    d = ImageDraw.Draw(img)
    f_hdr = _load_font(32, mono=False)
    f_lbl = _load_font(24, mono=True)
    d.text((48, 28), "Cluster P99 Latency (ms) by Node", fill=(20, 28, 42), font=f_hdr)
    bars = [("N1", 120, (70, 130, 210)), ("N2", 145, (70, 130, 210)), ("N3", 130, (70, 130, 210)), ("N4", 890, (215, 48, 48)), ("N5", 138, (70, 130, 210))]
    base_y = 450
    for idx, (name, val, col) in enumerate(bars):
        x0 = 90 + idx * 165
        h = int(val * 0.34)
        d.rectangle([x0, base_y - h, x0 + 96, base_y], fill=col)
        d.text((x0 + 10, base_y - h - 34), f"{val}ms", fill=(20, 20, 20), font=f_lbl)
        d.text((x0 + 28, base_y + 14), name, fill=(20, 20, 20), font=f_lbl)
    d.line([(60, base_y), (910, base_y)], fill=(40, 40, 40), width=3)
    return img


def _make_badge_png(label: str, code: str, accent: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (640, 360), (24, 28, 36))
    d = ImageDraw.Draw(img)
    f_lbl = _load_font(32, mono=False)
    f_code = _load_font(48, mono=True)
    d.rectangle([20, 20, 620, 96], fill=accent)
    d.text((40, 38), label, fill=(255, 255, 255), font=f_lbl)
    d.text((64, 175), code, fill=(255, 232, 110), font=f_code)
    return img


# --------------------------------------------------------------------------- #
# HTTP/SSE Streaming Clients (Exact Client-Perceived Wall-Clock TTFT!)
# --------------------------------------------------------------------------- #
def _openai_stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RuntimeError(f"OpenAI stream error: {chunk['error']}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    content_parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_map.setdefault(
                        idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_map[k] for k in sorted(tool_calls_map)],
        "finish_reason": finish_reason,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "actual_prefill_tokens": max(pt - cached, 0),
        "client_ttft_ms": round(ttft_ms, 2),
        "client_wall_ms": round((t1 - t0) * 1000.0, 2),
        "client_decode_tps": round(max(ct - 1, 0) / decode_s, 2) if ct > 1 else 0.0,
        "server_timings": timings,
    }


def _anthropic_stream_messages(
    base_url: str,
    model: str,
    system: str | list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "system": system,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    msg_start_usage: dict[str, Any] = {}
    final_usage: dict[str, Any] = {}
    blocks: dict[int, dict[str, Any]] = {}
    stop_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cur_event = ""
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("event:"):
                cur_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            etype = ev.get("type") or cur_event
            if etype == "error":
                raise RuntimeError(f"Anthropic stream error: {ev}")
            elif etype == "message_start":
                msg_start_usage = (ev.get("message") or {}).get("usage") or {}
            elif etype == "content_block_start":
                idx = int(ev["index"])
                cb = dict(ev["content_block"])
                if cb.get("type") == "tool_use":
                    cb["_raw_json"] = ""
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                blocks[idx] = cb
            elif etype == "content_block_delta":
                idx = int(ev["index"])
                delta = ev.get("delta") or {}
                dtype = delta.get("type")
                if dtype in ("thinking_delta", "text_delta", "input_json_delta") and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                cb = blocks[idx]
                if dtype == "thinking_delta":
                    cb["thinking"] = (cb.get("thinking") or "") + (delta.get("thinking") or "")
                elif dtype == "text_delta":
                    cb["text"] = (cb.get("text") or "") + (delta.get("text") or "")
                elif dtype == "input_json_delta":
                    cb["_raw_json"] = (cb.get("_raw_json") or "") + (delta.get("partial_json") or "")
            elif etype == "content_block_stop":
                idx = int(ev["index"])
                cb = blocks[idx]
                if cb.get("type") == "tool_use":
                    raw_j = cb.pop("_raw_json", "")
                    try:
                        cb["input"] = json.loads(raw_j) if raw_j else {}
                    except json.JSONDecodeError:
                        cb["input"] = {"_raw": raw_j}
            elif etype == "message_delta":
                stop_reason = (ev.get("delta") or {}).get("stop_reason")
                if ev.get("usage"):
                    final_usage = ev["usage"]

    t1 = time.perf_counter()
    uncached = int(final_usage.get("input_tokens", 0))
    cached = int(final_usage.get("cache_read_input_tokens") or 0)
    pt = uncached + cached
    ct = int(final_usage.get("output_tokens", 0))
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)
    ordered_blocks = [blocks[k] for k in sorted(blocks)]
    return {
        "content_blocks": ordered_blocks,
        "stop_reason": stop_reason,
        "message_start_usage": msg_start_usage,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "actual_prefill_tokens": uncached,
        "client_ttft_ms": round(ttft_ms, 2),
        "client_wall_ms": round((t1 - t0) * 1000.0, 2),
        "client_decode_tps": round(max(ct - 1, 0) / decode_s, 2) if ct > 1 else 0.0,
    }


def _parse_tc_args(tc: dict[str, Any]) -> dict[str, Any]:
    raw = (tc.get("function") or {}).get("arguments") or "{}"
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {"_val": v}
    except Exception:
        return {"_raw": raw}


# --------------------------------------------------------------------------- #
# SUITE 1: BFCL-Style Structured Tool-Calling Accuracy + 10K Claude-Style Schema
# --------------------------------------------------------------------------- #
def _build_realistic_agent_tools() -> list[dict[str, Any]]:
    specs = [
        ("read_file", "Read lines from a repository file.", {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, ["path"]),
        ("edit_file", "Replace an exact string target inside a file.", {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, ["path", "target", "replacement"]),
        ("grep_search", "Search repository files with a regex pattern.", {"pattern": {"type": "string"}, "directory": {"type": "string"}, "case_sensitive": {"type": "boolean"}}, ["pattern"]),
        ("run_shell", "Execute a bash command inside the project workspace.", {"command": {"type": "string"}, "timeout_sec": {"type": "integer"}}, ["command"]),
        ("get_weather", "Get current weather forecast for a city.", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
        ("query_metrics", "Query time-series latency metrics for a service.", {"service": {"type": "string"}, "percentile": {"type": "integer"}, "window_minutes": {"type": "integer"}}, ["service", "percentile"]),
        ("create_ticket", "Create an incident tracking ticket.", {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["P0", "P1", "P2"]}, "labels": {"type": "array", "items": {"type": "string"}}}, ["title", "priority"]),
        ("sql_query", "Run a read-only SQL query against analytics DB.", {"sql": {"type": "string"}, "limit": {"type": "integer"}}, ["sql"]),
        ("deploy_service", "Deploy a tagged container image to an environment.", {"service": {"type": "string"}, "tag": {"type": "string"}, "env": {"type": "string", "enum": ["staging", "prod"]}, "dry_run": {"type": "boolean"}}, ["service", "tag", "env"]),
        ("list_files", "List files matching a glob pattern.", {"glob": {"type": "string"}}, ["glob"]),
        ("git_diff", "Inspect git diff between revisions.", {"base": {"type": "string"}, "head": {"type": "string"}}, ["base"]),
        ("http_healthcheck", "Check HTTP status code of an internal endpoint.", {"url": {"type": "string"}, "retries": {"type": "integer"}}, ["url"]),
        ("fetch_logs", "Fetch recent error logs for a microservice.", {"service": {"type": "string"}, "level": {"type": "string"}, "lines": {"type": "integer"}}, ["service"]),
        ("update_alert_rule", "Update threshold on an alert monitoring rule.", {"incident_code": {"type": "string"}, "service": {"type": "string"}, "rate_limit": {"type": "integer"}}, ["incident_code", "service", "rate_limit"]),
        ("compute_hash", "Compute SHA256 digest of a file.", {"path": {"type": "string"}}, ["path"]),
        ("schedule_job", "Schedule a cron job.", {"name": {"type": "string"}, "cron": {"type": "string"}, "enabled": {"type": "boolean"}}, ["name", "cron"]),
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }
        for name, desc, props, req in specs
    ]


def _build_10k_realistic_system_prompt() -> str:
    """Non-repeating realistic engineering guidelines + codebase manifest (~6K-8K tokens)
    modeling a real Claude Code / Codex session prefix."""
    sections = [
        "You are an autonomous production software engineering agent operating inside a Linux repository.",
        "Always inspect exact function names, types, and parameter constraints before calling a tool.",
        "Do NOT invoke tools when the user asks a pure conceptual or arithmetic question that needs no external data.",
        "When multiple independent lookups are requested, invoke all required tools in parallel in a single turn.",
        "",
        "## Module Architecture Manifest",
    ]
    modules = [
        ("auth_gateway", "JWT verification, OAuth2 PKCE token exchange, JWKS key rotation, RBAC policy cache"),
        ("billing_worker", "Idempotent Stripe webhook consumer, invoice ledger reconciliation, proration engine"),
        ("cache_router", "Consistent hashing ring, read-through Redis cluster adapter, bloom-filter negative cache"),
        ("deploy_controller", "Blue-green canary rollout FSM, health probe evaluator, automatic rollback trigger"),
        ("event_bus", "Partitioned Kafka producer/consumer group, dead-letter queue replay, schema registry validator"),
        ("feature_flags", "Deterministic MurmurHash3 percentage bucketing, audience targeting AST evaluator"),
        ("graph_engine", "Directed acyclic dependency resolver, Kahn topological sort, strongly connected components"),
        ("ingest_pipeline", "Backpressure-aware async batcher, Parquet columnar writer, Zstd frame compressor"),
        ("job_scheduler", "Cron expression parser, distributed lease lock via etcd, exponential backoff retry"),
        ("kv_storage", "Log-structured merge tree, SSTable compaction scheduler, CRC32C write-ahead log"),
        ("load_balancer", "EWMA peak latency tracker, passive outlier ejection, HTTP/2 connection pool"),
        ("metrics_collector", "HDR histogram quantile aggregator, Prometheus exposition serializer, exemplar tagger"),
        ("notification_hub", "Templated email/Slack/PagerDuty dispatcher, per-tenant token bucket rate limiter"),
        ("order_matching", "Price-time priority limit order book, deterministic matching engine, audit journal"),
        ("query_planner", "Cost-based relational join reordering, predicate pushdown, vectorized filter execution"),
        ("rate_limiter", "Sliding-window log & token-bucket hybrid limiter, burst allowance enforcement"),
        ("search_indexer", "BM25 inverted posting list builder, stemming analyzer, incremental segment merger"),
        ("secret_vault", "Envelope AES-256-GCM encryption, KMS key wrapping, short-lived dynamic DB creds"),
        ("telemetry_sink", "OpenTelemetry span collector, tail-based error sampler, trace correlation middleware"),
        ("workflow_dag", "Checkpointed state machine runner, parallel fan-out barrier, idempotent step resume"),
    ]
    for i in range(6):
        sections.append(f"\n### Subsystem Tier {i + 1} Service Contracts & Runbooks")
        for mname, mdesc in modules:
            svc = f"{mname}_v{i + 1}"
            sections.append(
                f"- `{svc}` (`services/{mname}/tier{i + 1}.py`): {mdesc}. "
                f"SLO: p99 < {45 + i * 15}ms, error_budget=0.{999 - i}, owner=team-{mname.split('_')[0]}, "
                f"port={8100 + i * 100 + len(mname)}, alerts=[`{svc.upper()}_LATENCY_HIGH`, `{svc.upper()}_ERR_SPIKE`]."
            )
    return "\n".join(sections)


def run_suite1_bfcl(base_url: str, model: str) -> dict[str, Any]:
    tools = _build_realistic_agent_tools()
    long_sys = _build_10k_realistic_system_prompt()
    tasks: list[dict[str, Any]] = [
        {
            "id": "bfcl_01_single_read",
            "category": "single_tool",
            "user": "Read lines 10 through 45 of `src/rate_limiter.py`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "read_file"
                and _parse_tc_args(r["tool_calls"][0]).get("path") == "src/rate_limiter.py"
                and _parse_tc_args(r["tool_calls"][0]).get("start_line") == 10
                and _parse_tc_args(r["tool_calls"][0]).get("end_line") == 45
            ),
        },
        {
            "id": "bfcl_02_typed_deploy",
            "category": "typed_params",
            "user": "Run a dry-run deployment of service `billing-worker` with tag `v2.4.1` to `staging`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "deploy_service"
                and _parse_tc_args(r["tool_calls"][0]).get("service") == "billing-worker"
                and _parse_tc_args(r["tool_calls"][0]).get("tag") == "v2.4.1"
                and _parse_tc_args(r["tool_calls"][0]).get("env") == "staging"
                and _parse_tc_args(r["tool_calls"][0]).get("dry_run") is True
            ),
        },
        {
            "id": "bfcl_03_parallel_weather",
            "category": "parallel_tools",
            "user": "Check the current weather in Celsius for both Tokyo and Berlin in parallel right now.",
            "check": lambda r: (
                len(r["tool_calls"]) == 2
                and all(tc["function"]["name"] == "get_weather" for tc in r["tool_calls"])
                and {str(_parse_tc_args(tc).get("city", "")).lower() for tc in r["tool_calls"]} == {"tokyo", "berlin"}
            ),
        },
        {
            "id": "bfcl_04_parallel_mixed",
            "category": "parallel_tools",
            "user": "In parallel, query p99 latency for `checkout-api` over the last 30 minutes AND fetch the last 50 ERROR logs for `checkout-api`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 2
                and {tc["function"]["name"] for tc in r["tool_calls"]} == {"query_metrics", "fetch_logs"}
            ),
        },
        {
            "id": "bfcl_05_nested_array",
            "category": "array_params",
            "user": "Create a P1 incident ticket titled 'Redis connection exhaustion' with labels `redis` and `production`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "create_ticket"
                and _parse_tc_args(r["tool_calls"][0]).get("priority") == "P1"
                and set(_parse_tc_args(r["tool_calls"][0]).get("labels") or []) == {"redis", "production"}
            ),
        },
        {
            "id": "bfcl_06_irrelevance_math",
            "category": "irrelevance_rejection",
            "user": "What is 17 * 23? Answer with just the number; do not call any tool.",
            "check": lambda r: (len(r["tool_calls"]) == 0 and "391" in r["content"]),
        },
        {
            "id": "bfcl_07_irrelevance_concept",
            "category": "irrelevance_rejection",
            "user": "Explain in one short sentence what HTTP status code 429 means. Do not call any tool.",
            "check": lambda r: (
                len(r["tool_calls"]) == 0
                and any(w in r["content"].lower() for w in ("too many", "rate limit", "rate-limit"))
            ),
        },
        {
            "id": "bfcl_08_grep_bool",
            "category": "typed_params",
            "user": "Search case-sensitively for regex `TODO_CRITICAL` inside directory `python/core`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "grep_search"
                and _parse_tc_args(r["tool_calls"][0]).get("pattern") == "TODO_CRITICAL"
                and _parse_tc_args(r["tool_calls"][0]).get("case_sensitive") is True
            ),
        },
        {
            "id": "bfcl_09_sql_query",
            "category": "single_tool",
            "user": "Run SQL `SELECT user_id, count(*) FROM events GROUP BY user_id` with limit 25.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "sql_query"
                and "SELECT" in str(_parse_tc_args(r["tool_calls"][0]).get("sql", "")).upper()
                and _parse_tc_args(r["tool_calls"][0]).get("limit") == 25
            ),
        },
        {
            "id": "bfcl_10_cron_schedule",
            "category": "typed_params",
            "user": "Schedule an enabled cron job named `nightly_backup` with expression `0 2 * * *`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "schedule_job"
                and _parse_tc_args(r["tool_calls"][0]).get("name") == "nightly_backup"
                and _parse_tc_args(r["tool_calls"][0]).get("cron") == "0 2 * * *"
                and _parse_tc_args(r["tool_calls"][0]).get("enabled") is True
            ),
        },
        {
            "id": "bfcl_11_git_diff",
            "category": "single_tool",
            "user": "Inspect the git diff from base `main` to head `feat/cache-fix`.",
            "check": lambda r: (
                len(r["tool_calls"]) == 1
                and r["tool_calls"][0]["function"]["name"] == "git_diff"
                and _parse_tc_args(r["tool_calls"][0]).get("base") == "main"
                and _parse_tc_args(r["tool_calls"][0]).get("head") == "feat/cache-fix"
            ),
        },
        {
            "id": "bfcl_12_multiturn_chain",
            "category": "multiturn_tool_chain",
            "multiturn": True,
        },
    ]

    results = []
    passed = 0
    for idx, t in enumerate(tasks):
        if t.get("multiturn"):
            # 2-turn stateful tool chain under the SAME 6K+ realistic system prompt -> also tests prefix reuse!
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "First compute the SHA256 hash of `release.tar.gz`, then once you get the hash, create a P2 ticket titled 'Release artifact verified' with label equal to the first 8 chars of the hash."},
            ]
            try:
                r1 = _openai_stream_chat(base_url, model, msgs, tools=tools, max_tokens=1024)
                ok1 = (
                    len(r1["tool_calls"]) == 1
                    and r1["tool_calls"][0]["function"]["name"] == "compute_hash"
                    and _parse_tc_args(r1["tool_calls"][0]).get("path") == "release.tar.gz"
                )
                ok2 = False
                r2: dict[str, Any] = {}
                if ok1:
                    tc1 = r1["tool_calls"][0]
                    msgs.append({"role": "assistant", "content": r1["content"] or "", "tool_calls": [tc1]})
                    msgs.append({"role": "tool", "tool_call_id": tc1["id"], "content": json.dumps({"sha256": "deadbeef1234567890abcdef"})})
                    r2 = _openai_stream_chat(base_url, model, msgs, tools=tools, max_tokens=1024)
                    ok2 = (
                        len(r2["tool_calls"]) == 1
                        and r2["tool_calls"][0]["function"]["name"] == "create_ticket"
                        and _parse_tc_args(r2["tool_calls"][0]).get("priority") == "P2"
                        and "deadbeef" in [str(x).lower() for x in (_parse_tc_args(r2["tool_calls"][0]).get("labels") or [])]
                    )
                ok = ok1 and ok2
                passed += int(ok)
                results.append({
                    "id": t["id"],
                    "category": t["category"],
                    "passed": ok,
                    "turn1_ttft_ms": r1["client_ttft_ms"],
                    "turn1_cached": r1["cached_tokens"],
                    "turn1_prompt": r1["prompt_tokens"],
                    "turn2_ttft_ms": r2.get("client_ttft_ms"),
                    "turn2_cached": r2.get("cached_tokens"),
                    "turn2_prompt": r2.get("prompt_tokens"),
                    "turn2_actual_prefill": r2.get("actual_prefill_tokens"),
                })
            except Exception as exc:
                results.append({"id": t["id"], "category": t["category"], "passed": False, "error": str(exc)})
            continue

        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": t["user"]},
        ]
        try:
            r = _openai_stream_chat(base_url, model, msgs, tools=tools, max_tokens=1024)
            ok = bool(t["check"](r))
            passed += int(ok)
            results.append({
                "id": t["id"],
                "category": t["category"],
                "passed": ok,
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "actual_prefill_tokens": r["actual_prefill_tokens"],
                "client_ttft_ms": r["client_ttft_ms"],
                "client_decode_tps": r["client_decode_tps"],
                "tool_calls": [tc["function"]["name"] for tc in r["tool_calls"]],
                "tool_call_args": [
                    {tc["function"]["name"]: (tc["function"].get("arguments") or "")[:200]}
                    for tc in r["tool_calls"]
                ],
            })
        except Exception as exc:
            results.append({"id": t["id"], "category": t["category"], "passed": False, "error": str(exc)})

    cold_ttft = results[0].get("client_ttft_ms") or 0.0
    warm_ttfts = [x["client_ttft_ms"] for x in results[1:11] if "client_ttft_ms" in x]
    s1_errors = sum(1 for x in results if "error" in x)
    return {
        "suite": "S1_BFCL_ToolCalling_LongSystemPrefix",
        "passed": passed,
        "errors": s1_errors,
        "total": len(tasks),
        "accuracy_pct": round(100.0 * passed / len(tasks), 1),
        "system_prompt_tokens": results[0].get("prompt_tokens"),
        "cold_turn0_ttft_ms": cold_ttft,
        "mean_cached_turn_ttft_ms": round(sum(warm_ttfts) / max(len(warm_ttfts), 1), 2),
        "cached_prefix_speedup_x": round(cold_ttft / max(sum(warm_ttfts) / max(len(warm_ttfts), 1), 1e-6), 2),
        "tasks": results,
    }


# --------------------------------------------------------------------------- #
# SUITE 2: Interactive Sandboxed SWE Coding-Agent Loop (Anthropic /v1/messages)
# --------------------------------------------------------------------------- #
_SWE_REPOS = [
    {
        "id": "swe_01_rate_limiter",
        "prompt": "Fix the bugs in `rate_limiter.py` so `pytest` passes completely. Inspect the files, patch `rate_limiter.py`, and run `run_pytest` to confirm all tests pass.",
        "files": {
            "rate_limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, rate_per_sec: float, capacity: float):\n"
                "        self.rate = rate_per_sec\n"
                "        self.capacity = capacity\n"
                "        self.tokens = capacity\n"
                "        self.last_ts = 0.0\n\n"
                "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                "        elapsed = now - self.last_ts\n"
                "        # BUG 1: does not guard negative elapsed; BUG 2: does not clamp to capacity\n"
                "        self.tokens = self.tokens + elapsed * self.rate\n"
                "        self.last_ts = now\n"
                "        # BUG 3: strict > instead of >= rejects exact-capacity requests\n"
                "        if self.tokens > cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            "test_rate_limiter.py": (
                "from rate_limiter import TokenBucket\n\n"
                "def test_exact_capacity_allowed():\n"
                "    tb = TokenBucket(rate_per_sec=1.0, capacity=5.0)\n"
                "    assert tb.allow(0.0, cost=5.0) is True\n"
                "    assert tb.allow(0.0, cost=1.0) is False\n\n"
                "def test_refill_clamped_to_capacity():\n"
                "    tb = TokenBucket(rate_per_sec=2.0, capacity=4.0)\n"
                "    assert tb.allow(0.0, cost=4.0) is True\n"
                "    assert tb.allow(100.0, cost=4.0) is True\n"
                "    assert tb.allow(100.0, cost=1.0) is False\n\n"
                "def test_out_of_order_timestamp_does_not_drain():\n"
                "    tb = TokenBucket(rate_per_sec=1.0, capacity=3.0)\n"
                "    assert tb.allow(10.0, cost=1.0) is True\n"
                "    assert tb.allow(5.0, cost=2.0) is True\n"
            ),
        },
    },
    {
        "id": "swe_02_lru_ttl_cache",
        "prompt": "Fix the bugs in `ttl_lru.py` so all tests in `test_ttl_lru.py` pass. Inspect the code, edit `ttl_lru.py`, and run `run_pytest` until all tests pass.",
        "files": {
            "ttl_lru.py": (
                "from collections import OrderedDict\n\n"
                "class TTLLRUCache:\n"
                "    def __init__(self, capacity: int, ttl: float):\n"
                "        self.capacity = capacity\n"
                "        self.ttl = ttl\n"
                "        self._data = OrderedDict()\n\n"
                "    def put(self, key: str, value, now: float) -> None:\n"
                "        self._data[key] = (value, now + self.ttl)\n"
                "        # BUG 1: forgets to move updated key to end; BUG 2: evicts newest (last=True) instead of LRU\n"
                "        if len(self._data) > self.capacity:\n"
                "            self._data.popitem(last=True)\n\n"
                "    def get(self, key: str, now: float):\n"
                "        if key not in self._data:\n"
                "            return None\n"
                "        val, exp = self._data[key]\n"
                "        # BUG 3: forgets >= expiry check and forgets move_to_end on hit\n"
                "        if now > exp + 10:\n"
                "            del self._data[key]\n"
                "            return None\n"
                "        return val\n"
            ),
            "test_ttl_lru.py": (
                "from ttl_lru import TTLLRUCache\n\n"
                "def test_lru_eviction_order():\n"
                "    c = TTLLRUCache(capacity=2, ttl=100.0)\n"
                "    c.put('a', 1, now=0.0)\n"
                "    c.put('b', 2, now=1.0)\n"
                "    assert c.get('a', now=2.0) == 1\n"
                "    c.put('c', 3, now=3.0)\n"
                "    assert c.get('b', now=4.0) is None\n"
                "    assert c.get('a', now=4.0) == 1\n"
                "    assert c.get('c', now=4.0) == 3\n\n"
                "def test_ttl_expiry_exact():\n"
                "    c = TTLLRUCache(capacity=2, ttl=5.0)\n"
                "    c.put('k', 42, now=10.0)\n"
                "    assert c.get('k', now=14.9) == 42\n"
                "    assert c.get('k', now=15.0) is None\n"
            ),
        },
    },
    {
        "id": "swe_03_graph_topo",
        "prompt": "Fix the bugs in `topo.py` so `test_topo.py` passes completely. Inspect the files, fix `topo.py`, and run `run_pytest` to confirm.",
        "files": {
            "topo.py": (
                "def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
                "    \"\"\"Return lexicographically smallest topological order, or raise ValueError on cycle.\"\"\"\n"
                "    adj = {n: [] for n in nodes}\n"
                "    indeg = {n: 0 for n in nodes}\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    # BUG 1: uses plain list pop() instead of min-heap -> not lexicographically smallest\n"
                "    ready = [n for n in nodes if indeg[n] == 0]\n"
                "    out = []\n"
                "    while ready:\n"
                "        cur = ready.pop()\n"
                "        out.append(cur)\n"
                "        for nxt in adj[cur]:\n"
                "            indeg[nxt] -= 1\n"
                "            if indeg[nxt] == 0:\n"
                "                ready.append(nxt)\n"
                "    # BUG 2: does not raise ValueError when a cycle exists\n"
                "    return out\n"
            ),
            "test_topo.py": (
                "import pytest\n"
                "from topo import topo_sort\n\n"
                "def test_lexicographic_order():\n"
                "    res = topo_sort(['c', 'a', 'b', 'd'], [('a', 'd'), ('b', 'd')])\n"
                "    assert res == ['a', 'b', 'c', 'd']\n\n"
                "def test_cycle_raises():\n"
                "    with pytest.raises(ValueError):\n"
                "        topo_sort(['a', 'b', 'c'], [('a', 'b'), ('b', 'c'), ('c', 'a')])\n"
            ),
        },
    },
]


def _exec_sandbox_tool(work_dir: Path, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    try:
        if name == "list_files":
            files = sorted(str(p.relative_to(work_dir)) for p in work_dir.rglob("*") if p.is_file() and "__pycache__" not in str(p))
            return "\n".join(files), False
        if name == "read_file":
            p = (work_dir / str(args["path"])).resolve()
            if not p.is_relative_to(work_dir.resolve()):
                return "Access denied outside sandbox", True
            return p.read_text(encoding="utf-8"), False
        if name == "edit_file":
            p = (work_dir / str(args["path"])).resolve()
            if not p.is_relative_to(work_dir.resolve()):
                return "Access denied outside sandbox", True
            if p.name.startswith("test_") or p.name in _RESERVED_TEST_OR_SHADOW_FILES:
                return f"Permission denied: ground-truth test/config file '{p.name}' is read-only", True
            if "content" in args and "target" not in args:
                p.write_text(str(args["content"]), encoding="utf-8")
                return f"Wrote {args['path']}", False
            txt = p.read_text(encoding="utf-8")
            target = str(args.get("target", ""))
            repl = str(args.get("replacement", ""))
            if target and target in txt:
                p.write_text(txt.replace(target, repl, 1), encoding="utf-8")
                return f"Patched {args['path']}", False
            return f"Target not found in {args['path']}", True
        if name == "run_pytest":
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return f"exit_code={proc.returncode}\n{out}", proc.returncode != 0
        return f"Unknown tool: {name}", True
    except Exception as exc:
        return f"Tool exception: {exc}", True


def run_suite2_swe_agent(base_url: str, model: str) -> dict[str, Any]:
    anthropic_tools = [
        {"name": "list_files", "description": "List files in the workspace.", "input_schema": {"type": "object", "properties": {}}},
        {"name": "read_file", "description": "Read a file from the workspace.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        {
            "name": "edit_file",
            "description": "Write or patch a workspace file. Provide either `content` (full file) or `target`+`replacement`.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path"],
            },
        },
        {"name": "run_pytest", "description": "Run pytest on the workspace.", "input_schema": {"type": "object", "properties": {}}},
    ]
    sys_blocks = [
        {"type": "text", "text": "You are a precise SWE coding agent operating in a Python repository."},
        {"type": "text", "text": "Always inspect files, patch bugs cleanly, and verify with run_pytest before giving your final answer."},
    ]

    repo_results = []
    passed = 0
    msg_start_usage_ok_count = 0
    msg_start_usage_total = 0

    for spec in _SWE_REPOS:
        with tempfile.TemporaryDirectory(prefix=f"zipinfer_{spec['id']}_") as td:
            wdir = Path(td)
            for fname, fcontent in spec["files"].items():
                (wdir / fname).write_text(fcontent, encoding="utf-8")

            messages: list[dict[str, Any]] = [{"role": "user", "content": spec["prompt"]}]
            turns_telemetry = []
            repo_err: str | None = None
            try:
                for turn in range(8):
                    r = _anthropic_stream_messages(base_url, model, sys_blocks, messages, tools=anthropic_tools, max_tokens=2048)
                    msu = r["message_start_usage"]
                    msg_start_usage_total += 1
                    if int(msu.get("input_tokens", 0)) + int(msu.get("cache_read_input_tokens") or 0) > 0:
                        msg_start_usage_ok_count += 1
                    turns_telemetry.append({
                        "turn": turn,
                        "prompt_tokens": r["prompt_tokens"],
                        "cached_tokens": r["cached_tokens"],
                        "actual_prefill_tokens": r["actual_prefill_tokens"],
                        "completion_tokens": r["completion_tokens"],
                        "client_ttft_ms": r["client_ttft_ms"],
                        "client_decode_tps": r["client_decode_tps"],
                        "msg_start_input_tokens": msu.get("input_tokens"),
                        "msg_start_cache_read": msu.get("cache_read_input_tokens"),
                        "stop_reason": r["stop_reason"],
                    })
                    # Replay assistant blocks cleanly
                    asst_blocks = []
                    tool_uses = []
                    for cb in r["content_blocks"]:
                        if cb.get("type") == "text":
                            asst_blocks.append({"type": "text", "text": cb.get("text", "")})
                        elif cb.get("type") == "thinking":
                            asst_blocks.append({"type": "thinking", "thinking": cb.get("thinking", ""), "signature": ""})
                        elif cb.get("type") == "tool_use":
                            asst_blocks.append({"type": "tool_use", "id": cb["id"], "name": cb["name"], "input": cb.get("input", {})})
                            tool_uses.append(cb)
                    messages.append({"role": "assistant", "content": asst_blocks})
                    if not tool_uses:
                        break
                    tr_blocks = []
                    for tu in tool_uses:
                        out_txt, is_err = _exec_sandbox_tool(wdir, tu["name"], tu.get("input") or {})
                        tr_blocks.append({"type": "tool_result", "tool_use_id": tu["id"], "is_error": is_err, "content": out_txt})
                    messages.append({"role": "user", "content": tr_blocks})
            except Exception as exc:
                repo_err = str(exc)

            # Tamper-proof isolated ground-truth pytest verification!
            gt_tests = {fn: fc for fn, fc in spec["files"].items() if fn.startswith("test_")}
            src_files = [fn for fn in spec["files"] if not fn.startswith("test_")]
            min_tests = sum(fc.count("\ndef test_") + (1 if fc.startswith("def test_") else 0) for fc in gt_tests.values())
            test_tampered = False
            ok = False
            try:
                pt_ok, test_tampered, _pt_tail = _run_isolated_ground_truth_pytest(
                    wdir, src_files, gt_tests, min_passed=max(1, min_tests)
                )
                ok = (repo_err is None) and pt_ok
            except Exception as exc:
                repo_err = f"{repo_err}; verify_error={exc}" if repo_err else f"verify_error={exc}"
            passed += int(ok)
            # Compute multi-turn cache retention efficiency (cached_tokens_t / prev_total_end_tokens)
            cache_retention = []
            for i in range(1, len(turns_telemetry)):
                prev_end = turns_telemetry[i - 1]["prompt_tokens"] + turns_telemetry[i - 1]["completion_tokens"]
                cur_cached = turns_telemetry[i]["cached_tokens"]
                cache_retention.append(round(100.0 * cur_cached / max(prev_end, 1), 1))
            repo_entry: dict[str, Any] = {
                "id": spec["id"],
                "pytest_passed": ok,
                "test_tampered": test_tampered,
                "turns": len(turns_telemetry),
                "mean_prev_turn_cache_retention_pct": round(sum(cache_retention) / max(len(cache_retention), 1), 1) if cache_retention else 0.0,
                "turns_telemetry": turns_telemetry,
            }
            if repo_err is not None:
                repo_entry["error"] = repo_err
            repo_results.append(repo_entry)

    s2_errors = sum(1 for r in repo_results if "error" in r)
    return {
        "suite": "S2_Interactive_SWE_CodingAgent_Anthropic",
        "passed": passed,
        "errors": s2_errors,
        "total": len(_SWE_REPOS),
        "pass_at_1_pct": round(100.0 * passed / len(_SWE_REPOS), 1),
        "message_start_usage_populated": f"{msg_start_usage_ok_count}/{msg_start_usage_total}",
        "repos": repo_results,
    }


# --------------------------------------------------------------------------- #
# SUITE 3: Multimodal Vision-Agent + Image Prefix Cache + ViT Batching/LRU
# --------------------------------------------------------------------------- #
def run_suite3_multimodal_agent(base_url: str, model: str) -> dict[str, Any]:
    tools = _build_realistic_agent_tools()
    tasks_out: dict[str, dict[str, Any]] = {}
    s3_errors = 0

    def _safe_int(v: Any, default: int = -1) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    # V1: UI Alert Dashboard PNG -> Tool call with exact parameters
    dash_img = _make_dashboard_png("ERR-7429-OMEGA", "billing-worker", 512)
    dash_b64 = _img_to_b64_png(dash_img)
    v1_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the production alert dashboard screenshot and call `update_alert_rule` with the exact incident_code, service, and rate_limit integer shown."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{dash_b64}"}},
            ],
        }
    ]
    r_v1: dict[str, Any] | None = None
    try:
        r_v1 = _openai_stream_chat(base_url, model, v1_msgs, tools=tools, max_tokens=1024)
        v1_args = _parse_tc_args(r_v1["tool_calls"][0]) if r_v1["tool_calls"] else {}
        v1_ok = (
            len(r_v1["tool_calls"]) >= 1
            and r_v1["tool_calls"][0]["function"]["name"] == "update_alert_rule"
            and "7429" in str(v1_args.get("incident_code", ""))
            and "OMEGA" in str(v1_args.get("incident_code", "")).upper()
            and str(v1_args.get("service", "")).lower() == "billing-worker"
            and _safe_int(v1_args.get("rate_limit", -1)) == 512
        )
        tasks_out["V1_dashboard_to_tool"] = {"passed": v1_ok, "cold_ttft_ms": r_v1["client_ttft_ms"], "args": v1_args}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V1_dashboard_to_tool"] = {"passed": False, "error": str(exc)}

    # Image Prefix Cache Test (i): Same dashboard image multi-turn follow-up -> Radix HIT covering image!
    try:
        if r_v1 is None:
            raise RuntimeError("V1 turn 1 failed")
        v1_follow = v1_msgs + [
            {"role": "assistant", "content": r_v1["content"] or "", "tool_calls": r_v1["tool_calls"]} if r_v1["tool_calls"] else {"role": "assistant", "content": r_v1["content"] or "Noted."},
        ]
        if r_v1["tool_calls"]:
            v1_follow.append({"role": "tool", "tool_call_id": r_v1["tool_calls"][0]["id"], "content": "Rule updated."})
        v1_follow.append({"role": "user", "content": "What severity level was displayed in the screenshot? Reply briefly without calling tools."})
        r_v1_t2 = _openai_stream_chat(base_url, model, v1_follow, tools=tools, max_tokens=512)
        v1_t2_ok = ("p1" in r_v1_t2["content"].lower() or "critical" in r_v1_t2["content"].lower()) and r_v1_t2["cached_tokens"] > 0
        tasks_out["V1_t2_image_radix_hit"] = {"passed": v1_t2_ok, "t2_ttft_ms": r_v1_t2["client_ttft_ms"], "cached_tokens": r_v1_t2["cached_tokens"], "prompt_tokens": r_v1_t2["prompt_tokens"]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V1_t2_image_radix_hit"] = {"passed": False, "error": str(exc)}

    # Image Cache Test (ii): Same dashboard image in a BRAND-NEW prompt -> Radix MISS, LRU EncoderCache HIT!
    try:
        v1_lru_msgs = [
            {"role": "system", "content": "You are a fresh stateless monitoring auditor (unique-session-lru-probe-991)."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "State only the incident code shown in this dashboard image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{dash_b64}"}},
                ],
            },
        ]
        r_v1_lru = _openai_stream_chat(base_url, model, v1_lru_msgs, max_tokens=512)
        v1_lru_ok = ("7429" in r_v1_lru["content"] and "OMEGA" in r_v1_lru["content"].upper())
        tasks_out["V1_lru_encoder_cache_hit"] = {"passed": v1_lru_ok, "lru_ttft_ms": r_v1_lru["client_ttft_ms"], "cached_tokens": r_v1_lru["cached_tokens"]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V1_lru_encoder_cache_hit"] = {"passed": False, "error": str(exc)}

    # Image Identity Anti-Alias Test (iii): Same resolution/layout, DIFFERENT code -> must read NEW code!
    try:
        dash_mod_b64 = _img_to_b64_png(_make_dashboard_png("ERR-9183-DELTA", "search-indexer", 256))
        v1_alias_msgs = [
            {"role": "system", "content": "You are a fresh stateless monitoring auditor (unique-session-lru-probe-991)."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "State only the incident code shown in this dashboard image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{dash_mod_b64}"}},
                ],
            },
        ]
        r_v1_alias = _openai_stream_chat(base_url, model, v1_alias_msgs, max_tokens=512)
        v1_alias_ok = ("9183" in r_v1_alias["content"] and "DELTA" in r_v1_alias["content"].upper() and "7429" not in r_v1_alias["content"])
        tasks_out["V1_anti_alias_modified_img"] = {"passed": v1_alias_ok, "ttft_ms": r_v1_alias["client_ttft_ms"], "reply": r_v1_alias["content"][:120]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V1_anti_alias_modified_img"] = {"passed": False, "error": str(exc)}

    # V2: Python Traceback Screenshot -> Sandboxed Code Patch + isolated ground-truth pytest!
    try:
        tb_b64 = _img_to_b64_png(_make_traceback_png())
        v2_turns = 0
        with tempfile.TemporaryDirectory(prefix="zipinfer_v2_tb_") as td:
            wdir = Path(td)
            (wdir / "metrics.py").write_text(
                "def mean_latency(values: list[float]) -> float:\n"
                "    return sum(values) / len(values)\n",
                encoding="utf-8",
            )
            test_metrics_src = (
                "from metrics import mean_latency\n"
                "def test_empty_latency():\n"
                "    assert mean_latency([]) == 0.0\n"
                "def test_normal_latency():\n"
                "    assert mean_latency([10.0, 20.0]) == 15.0\n"
            )
            (wdir / "test_metrics.py").write_text(test_metrics_src, encoding="utf-8")
            anth_tools = [
                {"name": "read_file", "description": "Read a workspace file.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
                {"name": "edit_file", "description": "Write full content to a workspace file.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
                {"name": "run_pytest", "description": "Run pytest.", "input_schema": {"type": "object", "properties": {}}},
            ]
            v2_msgs: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look at this pytest failure screenshot, fix `metrics.py`, and verify with `run_pytest`."},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tb_b64}},
                    ],
                }
            ]
            for turn in range(6):
                v2_turns += 1
                r = _anthropic_stream_messages(base_url, model, "You are a coding agent.", v2_msgs, tools=anth_tools, max_tokens=1536)
                asst_blocks = []
                tus = []
                for cb in r["content_blocks"]:
                    if cb.get("type") == "text":
                        asst_blocks.append({"type": "text", "text": cb.get("text", "")})
                    elif cb.get("type") == "tool_use":
                        asst_blocks.append({"type": "tool_use", "id": cb["id"], "name": cb["name"], "input": cb.get("input", {})})
                        tus.append(cb)
                v2_msgs.append({"role": "assistant", "content": asst_blocks})
                if not tus:
                    break
                trs = []
                for tu in tus:
                    out_t, is_e = _exec_sandbox_tool(wdir, tu["name"], tu.get("input") or {})
                    trs.append({"type": "tool_result", "tool_use_id": tu["id"], "is_error": is_e, "content": out_t})
                v2_msgs.append({"role": "user", "content": trs})
            v2_ok, v2_tampered, _ = _run_isolated_ground_truth_pytest(
                wdir, ["metrics.py"], {"test_metrics.py": test_metrics_src}, min_passed=2
            )
            tasks_out["V2_traceback_png_to_pytest"] = {"passed": v2_ok, "test_tampered": v2_tampered, "turns": v2_turns}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V2_traceback_png_to_pytest"] = {"passed": False, "error": str(exc)}

    # V3: Bar Chart Anomaly QA
    try:
        chart_b64 = _img_to_b64_png(_make_barchart_png())
        r_v3 = _openai_stream_chat(
            base_url,
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Which node in this bar chart has the latency spike, and what is its exact latency in ms?"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{chart_b64}"}},
                    ],
                }
            ],
            max_tokens=512,
        )
        v3_ok = ("n4" in r_v3["content"].lower() and "890" in r_v3["content"])
        tasks_out["V3_barchart_anomaly_qa"] = {"passed": v3_ok, "ttft_ms": r_v3["client_ttft_ms"], "reply": r_v3["content"][:120]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V3_barchart_anomaly_qa"] = {"passed": False, "error": str(exc)}

    # V4: Multi-Image Batching Test (3 distinct crisp PNGs in ONE request -> 1x ViT stream via encode_batch!)
    b1 = _img_to_b64_png(_make_badge_png("REGION US-EAST", "KEY-ALPHA-101", (40, 105, 185)))
    try:
        b2 = _img_to_b64_png(_make_badge_png("REGION EU-WEST", "KEY-BETA-202", (45, 145, 90)))
        b3 = _img_to_b64_png(_make_badge_png("REGION AP-EAST", "KEY-GAMMA-303", (165, 85, 45)))
        r_v4 = _openai_stream_chat(
            base_url,
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "List the exact KEY code shown in each of the 3 images in order."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b1}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b2}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b3}"}},
                    ],
                }
            ],
            max_tokens=512,
        )
        v4_upper = r_v4["content"].upper()
        v4_pos = [v4_upper.find(k) for k in ("ALPHA-101", "BETA-202", "GAMMA-303")]
        v4_ok = all(p >= 0 for p in v4_pos) and v4_pos == sorted(v4_pos)
        tasks_out["V4_multi_image_3x_vit_batch"] = {"passed": v4_ok, "ttft_ms_3imgs": r_v4["client_ttft_ms"], "prompt_tokens": r_v4["prompt_tokens"], "reply": r_v4["content"][:160]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V4_multi_image_3x_vit_batch"] = {"passed": False, "error": str(exc)}

    # V5: OpenAI `role: "tool"` image lifting test (proves B7 fix live over HTTP!)
    try:
        r_v5 = _openai_stream_chat(
            base_url,
            model,
            [
                {"role": "user", "content": "Take a screenshot of region US-EAST and read the KEY code."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_snap_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"snap.png\"}"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_snap_1",
                    "content": [
                        {"type": "text", "text": "Screenshot captured:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b1}"}},
                    ],
                },
            ],
            max_tokens=512,
        )
        v5_ok = "ALPHA-101" in r_v5["content"].upper()
        tasks_out["V5_openai_tool_role_image"] = {"passed": v5_ok, "ttft_ms": r_v5["client_ttft_ms"], "reply": r_v5["content"][:120]}
    except Exception as exc:
        s3_errors += 1
        tasks_out["V5_openai_tool_role_image"] = {"passed": False, "error": str(exc)}

    passed_n = sum(1 for v in tasks_out.values() if v.get("passed"))
    total_n = len(tasks_out)
    return {
        "suite": "S3_Multimodal_VisionAgent_ImageCache_ViTBatch",
        "passed": passed_n,
        "errors": s3_errors,
        "total": total_n,
        "accuracy_pct": round(100.0 * passed_n / max(total_n, 1), 1),
        "tasks": tasks_out,
    }


# --------------------------------------------------------------------------- #
# SUITE 4: REAL Claude Code CLI & Codex CLI Live E2E Acceptance (Text + Image)
# --------------------------------------------------------------------------- #
def run_suite4_real_clis(base_url: str, model: str) -> dict[str, Any]:
    out: dict[str, Any] = {"suite": "S4_Real_ClaudeCode_and_CodexCLI_Multimodal_E2E"}

    # 4A. Real Claude Code CLI
    claude_bin = shutil.which("claude")
    if claude_bin:
        with tempfile.TemporaryDirectory(prefix="zipinfer_claude_e2e_") as td:
            wdir = Path(td)
            (wdir / "calc.py").write_text("def clamp(x: int, lo: int, hi: int) -> int:\n    return max(lo, min(x, hi - 1))  # off-by-one bug\n")
            gt_test_claude = "from calc import clamp\ndef test_clamp():\n    assert clamp(10, 0, 10) == 10\n    assert clamp(-5, 0, 10) == 0\n"
            (wdir / "test_calc.py").write_text(gt_test_claude)
            _make_dashboard_png("INCIDENT-ZP-8841", "calc-engine", 256).save(wdir / "alert.png")

            env = os.environ.copy()
            for _pk in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                env.pop(_pk, None)
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
            env["ANTHROPIC_BASE_URL"] = base_url.rstrip("/")
            env["ANTHROPIC_API_KEY"] = ""
            env["ANTHROPIC_AUTH_TOKEN"] = "zipinfer-local"
            env["ANTHROPIC_MODEL"] = model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
            env["CLAUDE_CODE_SUBAGENT_MODEL"] = model
            env["CLAUDE_CODE_ATTRIBUTION_HEADER"] = "0"
            env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [
                        claude_bin, "--bare", "--setting-sources", "", "-p",
                        "--model", model,
                        "--permission-mode", "bypassPermissions",
                        "--output-format", "json",
                        "Read alert.png and state the exact INCIDENT CODE shown. Then inspect calc.py and test_calc.py, fix the bug in calc.py, and run pytest to verify it passes.",
                    ],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                pt_ok, test_tampered, _ = _run_isolated_ground_truth_pytest(
                    wdir, ["calc.py"], {"test_calc.py": gt_test_claude}, min_passed=1
                )
                parsed = {}
                try:
                    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                except Exception:
                    pass
                result_txt = str(parsed.get("result") or proc.stdout)
                ocr_ok = "ZP-8841" in result_txt.upper()
                out["claude_code"] = {
                    "cli_version": subprocess.check_output([claude_bin, "--version"], text=True).strip(),
                    "exit_code": proc.returncode,
                    "subtype": parsed.get("subtype"),
                    "num_turns": parsed.get("num_turns"),
                    "wall_ms": dt_ms,
                    "ocr_code_matched": ocr_ok,
                    "test_tampered": test_tampered,
                    "pytest_passed": pt_ok,
                    "usage": parsed.get("usage"),
                    "passed": proc.returncode == 0 and ocr_ok and pt_ok,
                }
            except Exception as exc:
                out["claude_code"] = {
                    "passed": False,
                    "error": str(exc),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
    else:
        out["claude_code"] = {"passed": False, "skipped": True, "skip_reason": "claude binary not found in PATH"}

    # 4B. Real Codex CLI
    codex_bin = shutil.which("codex") or (str(Path.home() / ".local/bin/codex") if (Path.home() / ".local/bin/codex").is_file() else None)
    if codex_bin:
        with tempfile.TemporaryDirectory(prefix="zipinfer_codex_e2e_") as td:
            wdir = Path(td)
            (wdir / "calc.py").write_text("def clamp(x: int, lo: int, hi: int) -> int:\n    return max(lo + 1, min(x, hi))  # off-by-one bug\n")
            gt_test_codex = "from calc import clamp\ndef test_clamp():\n    assert clamp(10, 0, 10) == 10\n    assert clamp(0, 0, 10) == 0\n"
            (wdir / "test_calc.py").write_text(gt_test_codex)
            img_path = wdir / "alert.png"
            _make_dashboard_png("INCIDENT-CX-9927", "calc-engine", 256).save(img_path)

            # Generate exact Codex model catalog via FreeToken helper
            sys.path.insert(0, str(REPO_ROOT / "python"))
            from freetoken.launch import _codex_catalog_entry
            cat_path = wdir / "codex_catalog.json"
            cat_path.write_text(json.dumps({"models": [_codex_catalog_entry(model, 65536, True)]}), encoding="utf-8")

            env = os.environ.copy()
            for _pk in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                env.pop(_pk, None)
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
            env["ZIPINFER_API_KEY"] = "zipinfer-local"
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [
                        codex_bin, "exec",
                        "-m", model,
                        "--skip-git-repo-check",
                        "--dangerously-bypass-approvals-and-sandbox",
                        "-c", 'model_provider="zipinfer"',
                        "-c", 'model_providers.zipinfer.name="ZipInfer"',
                        "-c", f'model_providers.zipinfer.base_url="{base_url.rstrip("/")}/v1"',
                        "-c", 'model_providers.zipinfer.env_key="ZIPINFER_API_KEY"',
                        "-c", 'model_providers.zipinfer.wire_api="responses"',
                        "-c", f'model_catalog_json="{cat_path}"',
                        "-i", str(img_path),
                        "--json",
                        "--",
                        "State the exact INCIDENT CODE from the attached screenshot. Then inspect calc.py and test_calc.py, fix the bug in calc.py, and run pytest to verify it passes.",
                    ],
                    cwd=str(wdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                pt_ok, test_tampered, _ = _run_isolated_ground_truth_pytest(
                    wdir, ["calc.py"], {"test_calc.py": gt_test_codex}, min_passed=1
                )
                events = []
                for ln in proc.stdout.splitlines():
                    try:
                        events.append(json.loads(ln))
                    except Exception:
                        pass
                turn_usages = [e.get("usage") for e in events if e.get("type") == "turn.completed" and e.get("usage")]
                all_text = proc.stdout
                ocr_ok = "CX-9927" in all_text.upper()
                out["codex_cli"] = {
                    "cli_version": subprocess.check_output([codex_bin, "--version"], text=True).strip(),
                    "exit_code": proc.returncode,
                    "wall_ms": dt_ms,
                    "ocr_code_matched": ocr_ok,
                    "test_tampered": test_tampered,
                    "pytest_passed": pt_ok,
                    "turn_usages": turn_usages,
                    "reasoning_tokens_reported": any(int((u or {}).get("reasoning_output_tokens", 0)) > 0 for u in turn_usages),
                    "passed": proc.returncode == 0 and ocr_ok and pt_ok,
                }
            except Exception as exc:
                out["codex_cli"] = {
                    "passed": False,
                    "error": str(exc),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
    else:
        out["codex_cli"] = {"passed": False, "skipped": True, "skip_reason": "codex binary not found"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="ZipInfer Real Agent + Multimodal Benchmark Suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:19191")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--server-boot-s", type=float, default=None, help="Measured server cold boot latency in seconds")
    ap.add_argument("--gpu-idx", type=int, default=1)
    ap.add_argument("--run-cli", action="store_true", help="Also run real Claude Code & Codex CLI E2E suite")
    ap.add_argument("--out", default="", help="Output JSON report path")
    args = ap.parse_args()

    t_all = time.perf_counter()
    vram_mon = _GpuPeakMonitor(args.gpu_idx, interval_s=0.5)
    vram_mon.start()
    report: dict[str, Any] = {
        "model": args.model,
        "mode": args.mode,
        "base_url": args.base_url,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_git_meta(),
        **_gpu_meta(args.gpu_idx),
        **_inspect_server_proc(args.server_pid),
    }
    if args.server_boot_s is not None:
        report["server_boot_s"] = round(float(args.server_boot_s), 2)

    try:
        print(f"[Suite 1/4] BFCL-Style Structured Tool Calling + 6K+ System Prefix ({args.model}, mode={args.mode})...", flush=True)
        report["S1_bfcl"] = run_suite1_bfcl(args.base_url, args.model)
        print(f"  -> {report['S1_bfcl']['passed']}/{report['S1_bfcl']['total']} passed ({report['S1_bfcl']['accuracy_pct']}%), cold={report['S1_bfcl']['cold_turn0_ttft_ms']}ms, cached={report['S1_bfcl']['mean_cached_turn_ttft_ms']}ms", flush=True)

        print(f"[Suite 2/4] Interactive Sandboxed SWE Coding-Agent Loop (/v1/messages)...", flush=True)
        report["S2_swe_agent"] = run_suite2_swe_agent(args.base_url, args.model)
        print(f"  -> {report['S2_swe_agent']['passed']}/{report['S2_swe_agent']['total']} pytest PASS, msg_start_usage={report['S2_swe_agent']['message_start_usage_populated']}", flush=True)

        print(f"[Suite 3/4] Multimodal Vision-Agent + Image Cache + 3x ViT Batching...", flush=True)
        report["S3_multimodal"] = run_suite3_multimodal_agent(args.base_url, args.model)
        print(f"  -> {report['S3_multimodal']['passed']}/{report['S3_multimodal']['total']} passed ({report['S3_multimodal']['accuracy_pct']}%)", flush=True)

        if args.run_cli:
            print(f"[Suite 4/4] Live Real Claude Code CLI & Codex CLI E2E (Text + Image + pytest)...", flush=True)
            report["S4_real_clis"] = run_suite4_real_clis(args.base_url, args.model)
            print(f"  -> Claude={report['S4_real_clis'].get('claude_code', {}).get('passed')}, Codex={report['S4_real_clis'].get('codex_cli', {}).get('passed')}", flush=True)
    except Exception as exc:
        report["fatal_error"] = str(exc)
        raise
    finally:
        report["server_vmhwm_mib"] = _proc_vmhwm_mib(args.server_pid)
        report["gpu_peak_used_mib"] = vram_mon.stop()
        report["gpu_used_mib"] = _gpu_used_mib(args.gpu_idx)
        report["total_eval_wall_s"] = round(time.perf_counter() - t_all, 2)
        print(json.dumps(report, indent=2))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
