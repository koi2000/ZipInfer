# ZipInfer Agent & Multimodal Integration Guide

**ZipInfer** exposes full **OpenAI-compatible** (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`) and **Anthropic Messages-compatible** (`/v1/messages`) HTTP APIs with:
- **Multi-turn Radix Prefix Caching (`--cache-type radix`)** over lossless `ZipKV4`/`ZipIdx` and hybrid GDN snapshots (`97.2%–98.8%` cached-token hit rate verified on multi-turn agent loops; on short 2K prompts on offloaded MoEs, measured `prompt_ms` drops `0.3%–8.7%` because per-layer active-expert sweeps impose a fixed floor, while cached-token reuse avoids recomputing KV prefixes).
- **Automatic Tool-Calling & Reasoning Parsers** (`qwen3_coder`, `qwen3`, `deepseekv32`, `deepseekv41`, `minimax_m3`, `gemma4`, `glm47`) out of the box for `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3.8-27B`, and `Qwen3.6-35B-A3B`.
- **Native Multimodal Vision Input** (`image_url` / base64 PNG/JPEG) with host-streamed ViT encoders (`--mm-encoder-weights host`, ~0 GiB persistent VRAM on 12–24 GiB GPUs).

---

## 1. Start the ZipInfer Production Server

```bash
# Flagship Qwen4-35B-A3B (106 GiB BF16 MoE, Multimodal + Agent Radix Cache)
python scripts/zipinfer_launch.py \
  --model "$MODEL_ROOT/Qwen4-35B-A3B" \
  --host 0.0.0.0 --port 1919 \
  --ctx 65536 --concurrency 4

# Frontier 335.3 GiB Qwen3.8-Flash-Next (Zero-Disk In-Memory Stream + Multimodal + Agent Radix)
python scripts/zipinfer_launch.py \
  --model "$MODEL_ROOT/Qwen3.8-Flash-Next" \
  --host 0.0.0.0 --port 1919 \
  --ctx 65536 --concurrency 2 --cache-dir memory

# 52 GiB Dense Qwen3.8-27B (works on 12 / 16 / 24 GiB VRAM & 48-64 GiB RAM with Vision ON!)
python scripts/zipinfer_launch.py \
  --model "$MODEL_ROOT/Qwen3.8-27B" \
  --host 0.0.0.0 --port 1919 \
  --ctx 32768 --concurrency 4
```

> Add `--deterministic` to enable kernel-level 0-ULP batch-invariant dense TC GEMMs (`ZipDet`) + `--router-batch-invariant` + pure-GPU MoE offload (disabling `atomicAdd` grouped MoE prefill; note that LRU-cached offloaded MoEs can still show 1-ULP BF16 accumulation drift across runs while active experts warm into GPU cache), `--green-pd` for SM-rebalanced Green Context P/D, or `--text-only` to disable multimodal encoders.

---

## 2. One-Click Agent Launchers (`zipinfer launch` / `ft launch`)

ZipInfer inherits and extends FreeToken's built-in agent launcher (auto-detecting `/v1/models`, context length, and multimodal capabilities):

```bash
# Claude Code (native Anthropic /v1/messages + tools + thinking + images)
zipinfer launch claude --server http://127.0.0.1:1919

# OpenAI Codex CLI (native /v1/responses + tools)
zipinfer launch codex --server http://127.0.0.1:1919

# OpenCode / OpenClaw / Hermes
zipinfer launch opencode --server http://127.0.0.1:1919
zipinfer launch openclaw --server http://127.0.0.1:1919
zipinfer launch hermes   --server http://127.0.0.1:1919
```

---

## 3. Direct Configuration for Popular Agent Frameworks

### (a) Claude Code (Manual Env Vars)
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:1919"
export ANTHROPIC_AUTH_TOKEN="zipinfer-local"
export ANTHROPIC_MODEL="Qwen4-35B-A3B"
claude
```

### (b) Cline / Roo Code / Cursor / Continue (VS Code)
- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:1919/v1`
- **API Key**: `zipinfer-local`
- **Model ID**: `Qwen4-35B-A3B` (or query `GET /v1/models`)
- **Supports Images / Tool Use**: **Enabled**

### (c) Aider
```bash
export OPENAI_API_BASE="http://127.0.0.1:1919/v1"
export OPENAI_API_KEY="zipinfer-local"
aider --model openai/Qwen4-35B-A3B
```

### (d) OpenHands
```bash
export LLM_BASE_URL="http://127.0.0.1:1919/v1"
export LLM_API_KEY="zipinfer-local"
export LLM_MODEL="openai/Qwen4-35B-A3B"
```

### (e) OpenAI Agents SDK / Python OpenAI Client (Tool Calling + Multimodal Vision)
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
            {"type": "text", "text": "Describe what you see in this image."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
)
print(mm_resp.choices[0].message.content)
```

### (f) LangChain / AutoGen
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:1919/v1",
    api_key="zipinfer-local",
    model="Qwen4-35B-A3B",
    temperature=0.0,
)
```

---

## 4. Verifying Your Deployment End-to-End

Run the hardened live-server verification suite against any running ZipInfer endpoint (tests `/v1/models` `"image"` modality, Multimodal Vision, OpenAI Tool Calling + Reasoning SSE, Multi-Turn Radix Prefix Cache Hits + `prompt_ms`, Anthropic `/v1/messages`, 4× Concurrent Mixed-Length + MM Batch, ~13K Needle, and `/v1/responses`, plus auditable process-tree RSS/`VmHWM`/VRAM telemetry):

```bash
python tests/test_live_server_multimodal_agent.py \
  --base-url http://127.0.0.1:1919 \
  --server-pid <SERVER_PID> --gpu 0 --startup-start-ts <LAUNCH_EPOCH> \
  --out results/live_report.json
```
