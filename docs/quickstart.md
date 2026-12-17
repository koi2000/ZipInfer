# Quickstart

Assumes ZipInfer is installed — see [Installation](install.md).

ZipInfer provides a **zero-configuration default experience** (`ZIPINFER_MODE=auto`): all lossless `OS-ZipFloat` / `ZipKV` codecs, `UnifiedVMMPool`, Layer-First + `HybridRadixCache`, 3-Way heavy-tail sparse prefill, SM89 Tensor-Core prefill (`ZipScale-FP16`/`ZipScale-FP8`/`ZipMP-4Pipe`), ViT streaming compression, and Agent protocol fixes activate automatically with no manual per-kernel flags.

---

## 1. Launch a Server

=== "Auto-Planner Launcher (Recommended)"

    ```bash
    # Automatically configures VRAM (12/16/24 GiB), Host RAM (32-512 GiB), and 4K-1M context
    python scripts/zipinfer_launch.py \
      --model /path/to/Qwen4-35B-A3B \
      --host 127.0.0.1 --port 1919 \
      --ctx 131072 --concurrency 4
    ```

=== "Direct CLI (`Qwen3.8-Flash-Next-FP8`)"

    ```bash
    python -m freetoken \
      --model-path /path/to/Qwen3.8-Flash-Next-FP8 \
      --host 127.0.0.1 --port 1919 \
      --moe-strategy hybrid --moe-cache-auto \
      --num-tokens 131072 --max-running-req 4 \
      --mm-encoder-weights host \
      --tool-call-parser auto --reasoning-parser auto
    ```

=== "With Speculative Decode (`MTP k=1`)"

    ```bash
    # Full-chain Verify CUDA Graph (0 graph skips, up to 109.9 tok/s B=1 on Qwen4-35B)
    python -m freetoken \
      --model-path /path/to/Qwen4-35B-A3B \
      --host 127.0.0.1 --port 1919 \
      --moe-strategy hybrid --moe-cache-auto \
      --num-tokens 131072 --max-running-req 4 \
      --speculative-algorithm mtp --speculative-num-steps 1
    ```

The server is ready when the log prints `API server is ready to serve on 127.0.0.1:1919`.

---

## 2. Send a Request (OpenAI or Anthropic API)

Check the served model ID:

```bash
curl http://127.0.0.1:1919/v1/models
```

=== "OpenAI `/v1/chat/completions`"

    ```bash
    curl http://127.0.0.1:1919/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Explain CUDA Virtual Memory Management in 3 bullets."}],
        "max_tokens": 256,
        "stream": true
      }'
    ```

=== "Anthropic `/v1/messages`"

    ```bash
    curl http://127.0.0.1:1919/v1/messages \
      -H 'Content-Type: application/json' \
      -H 'x-api-key: zipinfer-local' \
      -H 'anthropic-version: 2023-06-01' \
      -d '{
        "model": "Qwen4-35B-A3B",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "Write an iterative binary search in Python."}]
      }'
    ```

---

## 3. Chat in the Terminal or Connect Coding Agents

```bash
# Built-in terminal chat TUI
zipinfer shell --server http://127.0.0.1:1919

# One-click coding agent launchers (native OpenAI / Responses / Anthropic + Vision)
zipinfer launch claude   --server http://127.0.0.1:1919
zipinfer launch codex    --server http://127.0.0.1:1919
zipinfer launch opencode --server http://127.0.0.1:1919
```

---

## 4. Runtime Modes (`ZIPINFER_MODE`)

| Mode | Behavior |
| :--- | :--- |
| **`ZIPINFER_MODE=auto`** *(default)* | Full verified ZipInfer stack: 0-bit lossless weight/KV storage + `UnifiedVMMPool` + Layer-First Radix + 3-Way sparse prefill + SM89 Tensor-Core prefill + ViT streaming + Verify CUDA Graphs |
| **`ZIPINFER_MODE=deterministic`** | 0-ULP batch-invariant `ZipDet` dense TC prefill, disables non-deterministic MoE prefill and multi-image ViT batching (pair with `--deterministic` in `zipinfer_launch.py`) |
| **`ZIPINFER_MODE=off`** | Restores unmodified baseline FreeToken behavior for clean A/B comparisons |

Explore [Agent &amp; Multimodal Integration](AGENT_INTEGRATION.md), [Hardware Compatibility](hardware_compatibility.md), or [System Architecture](ARCHITECTURE.md) next.
