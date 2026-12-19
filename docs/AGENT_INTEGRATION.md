# ZipInfer Agent &amp; Multimodal Integration Guide

**ZipInfer** exposes full **OpenAI-compatible** (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`) and **Anthropic Messages-compatible** (`/v1/messages`, `/v1/messages/count_tokens`) HTTP APIs with:

- **Multi-turn `HybridRadixCache` + Layer-First + 3-Way Heavy-Tail Sparse Prefill (`T <= 4096`)**: Retains `95.5%–98.5%` of decoded assistant tokens across multi-turn Claude Code / Codex sessions, cutting cached-turn client SSE TTFT by **`10.02×`–`10.34×`** on `Qwen4-35B-A3B` (`250.4 ms` vs `2,508.4 ms` cold / `2,588.8 ms` vanilla `off`) and **`9.25×`–`12.78×`** on `Qwen3.8-Flash-Next-FP8` (`568.8 ms` BFCL cached; `344.1 ms` 12K delta).
- **100% Live CLI Acceptance**: Both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next-FP8` pass **100%** across all 4 suites of [`bench_real_agent_eval.py --run-cli`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/bench_real_agent_eval.py) — including `12/12` BFCL, `3/3` tamper-proof SWE `pytest`, `8/8` multimodal PNG OCR/cache/batching, and real **Claude Code `2.1.197`** + **Codex CLI `0.171.0`** tasks with screenshot OCR and live `pytest` fixes.
- **Full Wire Compliance**: Accurate streaming Anthropic `message_start` `input_tokens` &amp; `cache_read_input_tokens`, `is_error` &amp; `\n\n` system-block separation, Codex `/v1/responses` `custom` (`apply_patch`) + `local_shell` tools, `reasoning.summary` replay, real `reasoning_output_tokens`, and `<think>` non-re-entry guards.
- **Accelerated Multimodal Vision (`--mm-encoder-weights host`)**: `OS-ZipFloat` async double-buffered ViT PCIe streaming (`1.33×` lossless), Varlen FlashAttention multi-image batching (`encode_batch`), bounded `256 MiB` pinned-host LRU `EncoderCache` (`0 B` VRAM), 62-bit SHA-256 `mm_pad_span` image identity, EXIF orientation handling, and OpenAI `role:"tool"` image lifting.

---

## 1. Start the ZipInfer Production Server

=== "Qwen4-35B-A3B (106 GiB BF16 MoE)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model "$MODEL_ROOT/Qwen4-35B-A3B" \
      --host 127.0.0.1 --port 1919 \
      --ctx 131072 --concurrency 4
    ```

=== "Qwen3.8-Flash-Next-FP8 (129 GiB FP8 MoE)"

    ```bash
    python -m freetoken \
      --model-path "$MODEL_ROOT/Qwen3.8-Flash-Next-FP8" \
      --host 127.0.0.1 --port 1919 \
      --moe-strategy hybrid --moe-cache-auto \
      --max-running-req 4 --num-tokens 131072 \
      --mm-encoder-weights host \
      --tool-call-parser auto --reasoning-parser auto \
      --enable-timings-report --enable-cache-report
    ```

=== "Qwen3.8-Flash-Next BF16 (335.3 GiB, 0 B Disk)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model "$MODEL_ROOT/Qwen3.8-Flash-Next" \
      --host 127.0.0.1 --port 1919 \
      --ctx 65536 --concurrency 2 --cache-dir memory
    ```

=== "Qwen3.8-27B Dense (12–24 GiB VRAM, <64 GiB RAM)"

    ```bash
    python scripts/zipinfer_launch.py \
      --model "$MODEL_ROOT/Qwen3.8-27B" \
      --host 127.0.0.1 --port 1919 \
      --ctx 32768 --concurrency 4
    ```

!!! tip "Optional Launch Flags"
    - `--deterministic`: Enables `ZIPINFER_MODE=deterministic` (`ZipDet` 0-ULP batch-invariant dense TC GEMMs + `--router-batch-invariant` + pure-GPU MoE offload + per-image ViT encode).
    - `--green-pd`: Enables SM-rebalanced single-GPU Green Context P/D (`80:48` / `64:64`).
    - `--text-only`: Disables multimodal encoders when vision input is not needed.

---

## 2. One-Click Agent Launchers (`zipinfer launch` / `ft launch`)

ZipInfer auto-detects `/v1/models`, context window, and multimodal capabilities:

```bash
# Claude Code (native Anthropic /v1/messages + tools + thinking + images)
zipinfer launch claude --server http://127.0.0.1:1919

# OpenAI Codex CLI (native /v1/responses + tools + images)
zipinfer launch codex --server http://127.0.0.1:1919

# OpenCode / OpenClaw / Hermes
zipinfer launch opencode --server http://127.0.0.1:1919
zipinfer launch openclaw --server http://127.0.0.1:1919
zipinfer launch hermes   --server http://127.0.0.1:1919
```

---

## 3. Direct Configuration for Popular Agent Frameworks

### (a) Claude Code (Manual Env Vars &amp; Headless CI Tip)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:1919"
export ANTHROPIC_API_KEY=""
export ANTHROPIC_AUTH_TOKEN="zipinfer-local"
export ANTHROPIC_MODEL="Qwen4-35B-A3B"
export CLAUDE_CODE_ATTRIBUTION_HEADER="0"
claude
```

!!! warning "Headless Automation with Custom Ports"
    If your host has `~/.claude/settings.json` with a saved `env.ANTHROPIC_BASE_URL`, Claude Code `2.1+` still reads it under `--bare`. For CI / benchmark scripts targeting a non-default port, pass `--bare --setting-sources ""` so the process strictly honors your exported `ANTHROPIC_BASE_URL`.

### (b) Cline / Roo Code / Cursor / Continue (VS Code)
- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:1919/v1`
- **API Key**: `zipinfer-local`
- **Model ID**: `Qwen4-35B-A3B` (or `Qwen3.8-Flash-Next-FP8` — query `GET /v1/models`)
- **Supports Images / Tool Use**: **Enabled**

### (c) Aider &amp; OpenHands

```bash
# Aider
export OPENAI_API_BASE="http://127.0.0.1:1919/v1"
export OPENAI_API_KEY="zipinfer-local"
aider --model openai/Qwen4-35B-A3B

# OpenHands
export LLM_BASE_URL="http://127.0.0.1:1919/v1"
export LLM_API_KEY="zipinfer-local"
export LLM_MODEL="openai/Qwen4-35B-A3B"
```

### (d) Python OpenAI SDK (Tool Calling + Multimodal Vision)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1919/v1", api_key="zipinfer-local")

# 1. Agent Tool Calling
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Check the weather in Tokyo and summarize it."}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
)
print(resp.choices[0].message.tool_calls)

# 2. Multimodal Vision Input (Base64 PNG/JPEG)
with open("screenshot.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

mm_resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Extract the error code shown in this screenshot."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
)
print(mm_resp.choices[0].message.content)
```

---

## 4. Verifying Your Live Deployment

### Quick 5-Second Wire Compliance Check (Zero Dependencies)

Verify `/v1/models`, OpenAI `/v1/chat/completions` (with tool calling), and Anthropic `/v1/messages` SSE streaming using Python's standard library only:

```bash
python scripts/check_agent_endpoint.py --base-url http://127.0.0.1:1919
```

### Full Anti-Cheat Agent + Multimodal + CLI Acceptance Suite

Run the full real Agent + Multimodal + CLI acceptance suite against your live server:

```bash
python benchmarks/zipinfer/bench_real_agent_eval.py \
  --base-url http://127.0.0.1:1919 \
  --model Qwen4-35B-A3B \
  --run-cli
```

Expected output on RTX 4090 (`ZIPINFER_MODE=auto`):
- **Suite 1 (BFCL + 12.7K System Prefix)**: `12/12 (100.0%)`
- **Suite 2 (Sandboxed SWE `pytest`)**: `3/3 (100.0%)`, `test_tampered: false`
- **Suite 3 (Multimodal Vision + Radix/LRU Cache + 3× ViT Batch)**: `8/8 (100.0%)`
- **Suite 4 (Live Claude Code &amp; Codex CLI)**: `Claude=True, Codex=True`
