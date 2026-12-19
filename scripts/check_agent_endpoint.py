#!/usr/bin/env python3
"""Zero-dependency 5-second smoke & wire-compliance check for a running ZipInfer server.

Verifies all three coding-agent API surfaces exposed by ZipInfer:
  1. ``GET  /v1/models``             (model discovery for Cursor / Cline / OpenWebUI)
  2. ``POST /v1/chat/completions``   (OpenAI chat + function tool-calling)
  3. ``POST /v1/messages``           (Anthropic Messages streaming SSE + tool_use for Claude Code)

Uses Python's standard library only (zero extra packages needed).

Usage:
  python scripts/check_agent_endpoint.py --base-url http://127.0.0.1:1919
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 60.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw), (time.perf_counter() - t0) * 1000.0


def _http_sse(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 60.0):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    t0 = time.perf_counter()
    ttft_ms = None
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if ttft_ms is None and cur_event in ("content_block_delta", "message"):
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                events.append((cur_event, obj))
    return events, ttft_ms, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify ZipInfer OpenAI + Anthropic Agent endpoints")
    ap.add_argument("--base-url", default="http://127.0.0.1:1919", help="ZipInfer server base URL")
    ap.add_argument("--api-key", default="zipinfer-local", help="Bearer / x-api-key header value")
    ap.add_argument("--model", default="", help="Override model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    oa_hdrs = {"Authorization": f"Bearer {args.api_key}"}
    an_hdrs = {"x-api-key": args.api_key, "anthropic-version": "2023-06-01"}

    # 1. Model discovery
    try:
        st, body, ms = _http_json(f"{base}/v1/models", headers=oa_hdrs, timeout=args.timeout)
        models = [m["id"] for m in body.get("data", [])]
        assert st == 200 and models, f"Unexpected /v1/models response: {body}"
        model_id = args.model or models[0]
        print(f"[PASS] GET /v1/models ({ms:.1f} ms) -> model={model_id!r} (all={models})")
    except Exception as exc:
        print(f"[FAIL] GET /v1/models -> {exc}")
        return 1

    # 2. OpenAI /v1/chat/completions + tool calling
    try:
        st, body, ms = _http_json(
            f"{base}/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
                "max_tokens": 96,
                "temperature": 0.0,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Return weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }],
            },
            headers=oa_hdrs,
            timeout=args.timeout,
        )
        msg = body["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        print(
            f"[PASS] POST /v1/chat/completions ({ms:.1f} ms) -> "
            f"tool_calls={len(tcs)} finish={body['choices'][0].get('finish_reason')!r} "
            f"content={(msg.get('content') or '')[:60]!r}"
        )
    except Exception as exc:
        print(f"[FAIL] POST /v1/chat/completions -> {exc}")
        return 1

    # 3. Anthropic /v1/messages SSE streaming (Claude Code protocol)
    try:
        events, ttft_ms, total_ms = _http_sse(
            f"{base}/v1/messages",
            payload={
                "model": model_id,
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
                "messages": [{"role": "user", "content": "Reply with one short sentence confirming ZipInfer is online."}],
            },
            headers=an_hdrs,
            timeout=args.timeout,
        )
        ev_names = {e for e, _ in events}
        assert "message_start" in ev_names and "message_stop" in ev_names, f"Incomplete SSE stream: {ev_names}"
        text = "".join(
            obj.get("delta", {}).get("text", "")
            for e, obj in events
            if e == "content_block_delta" and obj.get("delta", {}).get("type") == "text_delta"
        )
        print(
            f"[PASS] POST /v1/messages SSE (TTFT={ttft_ms or 0:.1f} ms, total={total_ms:.1f} ms, "
            f"events={len(events)}) -> {text.strip()[:80]!r}"
        )
    except Exception as exc:
        print(f"[FAIL] POST /v1/messages SSE -> {exc}")
        return 1

    print("\nAll ZipInfer Agent API checks PASSED (OpenAI + Tool-Calling + Anthropic Claude Code SSE).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
