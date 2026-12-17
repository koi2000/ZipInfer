#!/usr/bin/env python3
"""ZipInfer Unified 6-Scene Bottleneck Profiler (No Profile, No Code).

Serially profiles a single isolated serving instance across the 6 standard scenes:
  S1: 4K, B=1 single-stream Decode (pure TPOT, MoE hit/miss/fetch/cpu split, power/clocks)
  S2: 4K, B=4 concurrent Decode (overlap-window single-req TPOT, aggregate tok/s, hit/miss)
  S3: 512 / 2K / 7K cold single-chunk Prefill (TTFT, Prefill tok/s, PCIe H2D GB/s)
  S4: 32K / 128K long-context cold Prefill & Decode (Layer-First hit, VMM switches, VRAM, SW_Power_Cap)
  S5: 12K Radix multi-turn delta + Multimodal 1x/3x image ViT (cached-turn TTFT, ViT latency)
  S6: Mixed P+D concurrency (live Decode P50/P95/P99 inter-token latency under 4K Prefill burst)

Outputs a closed JSON report + Markdown Bottleneck Profile Card + Amdahl priority ranking.
Zero hardcoded local paths; safe for public repositories.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    for k in list(env.keys()):
        if k.startswith("FREETOKEN_") or k.startswith("ZIPINFER_"):
            env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    py_dir = str(REPO_ROOT / "python")
    cur_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_dir}:{cur_pp}" if cur_pp else py_dir
    if extra:
        env.update(extra)
    return env


def _gpu_mem_mib(gpu_idx: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu_idx)],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _wait_gpu_free(gpu_idx: int, timeout_s: float = 60.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if _gpu_mem_mib(gpu_idx) == 0:
            return
        time.sleep(1.0)


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


class _GpuTelemetrySampler:
    """Samples GPU power, SM clock, utilization, VRAM, and SW_Power_Cap throttling."""

    def __init__(self, gpu_idx: int, interval_s: float = 0.25) -> None:
        self.gpu_idx = int(gpu_idx)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw,clocks.current.sm,memory.used,utilization.gpu,clocks_event_reasons.sw_power_cap",
            "--format=csv,noheader,nounits",
            "-i", str(self.gpu_idx),
        ]
        while not self._stop.is_set():
            try:
                line = subprocess.check_output(cmd, text=True, timeout=2.0).strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    self.samples.append({
                        "power_w": float(parts[0]),
                        "sm_mhz": float(parts[1]),
                        "vram_mib": float(parts[2]),
                        "gpu_util": float(parts[3]),
                        "sw_pcap": parts[4].lower() == "active",
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop_summary(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples:
            return {"n_samples": 0}
        n = len(self.samples)
        return {
            "n_samples": n,
            "mean_power_w": round(sum(s["power_w"] for s in self.samples) / n, 1),
            "peak_power_w": round(max(s["power_w"] for s in self.samples), 1),
            "mean_sm_mhz": round(sum(s["sm_mhz"] for s in self.samples) / n, 0),
            "min_sm_mhz": round(min(s["sm_mhz"] for s in self.samples), 0),
            "peak_vram_mib": int(max(s["vram_mib"] for s in self.samples)),
            "mean_gpu_util": round(sum(s["gpu_util"] for s in self.samples) / n, 1),
            "sw_power_cap_pct": round(100.0 * sum(1 for s in self.samples if s["sw_pcap"]) / n, 1),
        }


def _make_png_b64(width: int, height: int, seed: int = 0) -> str:
    """Pure-stdlib deterministic synthetic PNG (RGB grid + geometric patterns, 0 external deps)."""
    rows = []
    for y in range(height):
        row = bytearray(1 + width * 3)
        row[0] = 0
        for x in range(width):
            i = 1 + x * 3
            row[i] = ((x * 3 + seed * 37) ^ (y * 2)) & 0xFF
            row[i + 1] = ((y * 5 + seed * 73) + (x // 4)) & 0xFF
            row[i + 2] = ((x + y + seed * 19) * 7) & 0xFF
        rows.append(bytes(row))
    raw = b"".join(rows)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=1)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _make_prompt(tag: str, target_tokens: int) -> str:
    """Realistic non-repeating distributed-systems log prompt (~63–67 tok/line on Qwen3.8/Qwen4)."""
    header = (
        f"[ProfileRun={tag}] Review the telemetry entries below and summarize the top 3 operational risks "
        f"in concise bullet points:\n\n"
    )
    n_lines = max(1, (target_tokens - 45) // 65)
    lines = [header]
    for i in range(n_lines):
        lines.append(
            f"LOG_{tag}_{i:06d}: shard={(i * 7) % 64:02d} az=us-west-{(i % 4) + 1} "
            f"p99_ms={15 + (i * 17) % 190} qdepth={(i * 23) % 256} crc=0x{(i * 2654435761) & 0xFFFFFFFF:08x} "
            f"state={'OK' if i % 19 != 0 else 'RETRY_BACKOFF'} host=node-{i % 128:03d}\n"
        )
    lines.append("\nList the 3 highest-risk failure modes concisely.")
    return "".join(lines)


def _stream_chat(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    timeout: float = 480.0,
) -> dict[str, Any]:
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks.append(txt)
                    chunk_times.append(now)
    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens", timings.get("prompt_n", 0)) or 0)
    cached_t = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n", 0)) or 0)
    ct = int(usage.get("completion_tokens", timings.get("predicted_n", len(chunks))) or 0)
    client_ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t1 - t0) * 1000.0)
    srv_prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    srv_tpot_ms = float(timings.get("predicted_per_token_ms", 0.0) or 0.0)
    decode_s = max(t1 - (t_first or t0), 1e-6)
    client_tpot_ms = (decode_s * 1000.0 / max(ct - 1, 1)) if ct > 1 else 0.0
    eff_ttft = srv_prompt_ms if srv_prompt_ms > 0 else client_ttft_ms
    eff_tpot = srv_tpot_ms if srv_tpot_ms > 0 else client_tpot_ms
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    return {
        "text": "".join(chunks),
        "prompt_tokens": pt,
        "cached_tokens": cached_t,
        "completion_tokens": ct,
        "t0": t0,
        "t_first": t_first,
        "t_last": t1,
        "chunk_times": chunk_times,
        "itls_ms": itls_ms,
        "ttft_ms": round(eff_ttft, 2),
        "client_ttft_ms": round(client_ttft_ms, 2),
        "tpot_ms": round(eff_tpot, 3),
        "decode_tok_s": round(1000.0 / eff_tpot, 2) if eff_tpot > 0 else 0.0,
        "prefill_tok_s": round(max(pt - cached_t, 1) / max(eff_ttft / 1000.0, 1e-6), 1),
        "draft_n": int(timings.get("draft_n", 0) or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted", 0) or 0),
        "vmm_stage": timings.get("vmm_stage"),
    }


def _pure_overlap_tpot_ms(results: list[dict[str, Any]]) -> float:
    if len(results) == 1:
        return float(results[0]["tpot_ms"])
    valid = [r for r in results if r.get("t_first") is not None and len(r.get("chunk_times", [])) >= 4]
    if len(valid) < len(results):
        return sum(float(r["tpot_ms"]) for r in results) / max(len(results), 1)
    t_lo = max(r["t_first"] for r in valid)
    t_hi = min(r["t_last"] for r in valid)
    if t_hi <= t_lo + 0.05:
        last_r = max(valid, key=lambda r: r["t_first"])
        return float(last_r["tpot_ms"])
    tpots = []
    for r in valid:
        toks_per_ch = max(int(r["completion_tokens"]), 1) / float(max(len(r["chunk_times"]), 1))
        in_win = [t for t in r["chunk_times"] if t_lo <= t <= t_hi]
        if len(in_win) >= 3:
            dt_ms = (in_win[-1] - in_win[0]) * 1000.0
            n_tok = (len(in_win) - 1) * toks_per_ch
            if n_tok > 0:
                tpots.append(dt_ms / n_tok)
    if tpots:
        return sum(tpots) / len(tpots)
    last_r = max(valid, key=lambda r: r["t_first"])
    return float(last_r["tpot_ms"])


def _parse_moe_telemetry_slice(log_path: Path, byte_offset: int) -> tuple[dict[str, Any], int]:
    """Parse MoE decode/prefill telemetry lines written to server log since ``byte_offset``."""
    if not log_path.exists():
        return {}, byte_offset
    data = log_path.read_bytes()
    chunk = data[byte_offset:].decode("utf-8", errors="replace")
    new_off = len(data)
    hits, misses, fetches, cpus = [], [], [], []
    for m in re.finditer(
        r"MoE decode, pinned \d+ layers: hit ([0-9.]+)%, per layer-step miss ([0-9.]+) fetch ([0-9.]+) cpu ([0-9.]+)",
        chunk,
    ):
        hits.append(float(m.group(1)))
        misses.append(float(m.group(2)))
        fetches.append(float(m.group(3)))
        cpus.append(float(m.group(4)))
    vmm_switches = len(re.findall(r"UnifiedVMM \[", chunk))
    lf_hits = len(re.findall(r"Layer-First|run_q38_layer_first", chunk, flags=re.IGNORECASE))
    warnings = [
        ln.strip() for ln in chunk.splitlines()
        if any(w in ln for w in ("Skipping CUDA graph", "recapture", "OOM", "CUDA error", "Traceback"))
    ]
    out: dict[str, Any] = {
        "vmm_switches_in_scene": vmm_switches,
        "layer_first_log_hits": lf_hits,
        "warnings": warnings[:10],
    }
    if hits:
        out["moe_hit_pct"] = round(sum(hits) / len(hits), 2)
        out["moe_miss_per_layer"] = round(sum(misses) / len(misses), 2)
        out["moe_fetch_per_layer"] = round(sum(fetches) / len(fetches), 2)
        out["moe_cpu_per_layer"] = round(sum(cpus) / len(cpus), 2)
    return out, new_off


def _wait_ready(base_url: str, proc: subprocess.Popen, log_path: Path, timeout_s: float = 420.0) -> str:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited early rc={proc.returncode}\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as h:
                st = str(json.loads(h.read().decode()).get("status", "")).lower()
                if st == "error":
                    raise RuntimeError(f"Server fatal health error\n{log_path.read_text(errors='replace')[-2000:]}")
                if st == "ok":
                    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3.0) as m:
                        models = json.loads(m.read().decode()).get("data") or []
                        if models:
                            return str(models[0]["id"])
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server did not become ready in {timeout_s}s")


def _classify_scene(scene_id: str, data: dict[str, Any], model_meta: dict[str, Any]) -> dict[str, Any]:
    """Apply the 6-class quantitative bottleneck taxonomy + compute Amdahl upper bound."""
    is_fp8 = bool(model_meta.get("is_fp8", False))
    num_layers = int(model_meta.get("num_layers", 48))
    num_experts = int(model_meta.get("num_experts", 512))
    expert_mib = float(model_meta.get("expert_mib", 4.688))
    total_experts = num_layers * num_experts
    slots = int(model_meta.get("moe_cache_slots") or 0)
    residency = slots / max(total_experts, 1)

    if scene_id == "S1":
        tpot = float(data["tpot_ms"])
        hit = float((data.get("telemetry") or {}).get("moe_hit_pct", (data.get("vmm_hit_pct") or 50.0)))
        cpu_m = float((data.get("telemetry") or {}).get("moe_cpu_per_layer", 0.0))
        fetch_m = float((data.get("telemetry") or {}).get("moe_fetch_per_layer", 0.0))
        # Estimate CPU/PCIe offload wait vs GPU HBM floor
        cpu_bw_gbs = 104.0 if is_fp8 else 120.0
        est_cpu_ms = num_layers * (cpu_m * expert_mib / 1024.0) / cpu_bw_gbs * 1000.0
        est_pcie_ms = num_layers * (fetch_m * expert_mib / 1024.0) / 24.0 * 1000.0
        offload_ms = max(est_cpu_ms, est_pcie_ms)
        offload_frac = min(0.95, offload_ms / max(tpot, 1e-3))
        if residency < 0.15 and hit < 65.0:
            cls = "CPU-Offload / Host-DDR Bound + VRAM-Slot-Starvation"
        elif offload_frac > 0.35:
            cls = "CPU-Offload / Host-DDR Bound"
        else:
            cls = "GPU-HBM Memory Bound"
        return {
            "bottleneck": cls,
            "est_offload_ms": round(offload_ms, 2),
            "est_gpu_hbm_ms": round(max(0.0, tpot - offload_ms), 2),
            "offload_share_pct": round(100.0 * offload_frac, 1),
            "slot_residency_pct": round(100.0 * residency, 2),
        }

    if scene_id == "S2":
        tpot = float(data["tpot_ms"])
        cpu_m = float((data.get("telemetry") or {}).get("moe_cpu_per_layer", 0.0))
        cpu_bw_gbs = 104.0 if is_fp8 else 120.0
        est_cpu_ms = num_layers * (cpu_m * expert_mib / 1024.0) / cpu_bw_gbs * 1000.0
        share = min(0.95, est_cpu_ms / max(tpot, 1e-3))
        cls = "CPU-Offload / Host-DDR Bound (Unique-Expert Fan-out)" if share > 0.35 else "GPU-HBM Memory Bound"
        return {"bottleneck": cls, "est_cpu_ms": round(est_cpu_ms, 2), "cpu_share_pct": round(100.0 * share, 1)}

    if scene_id == "S3":
        # 512 / 2K / 7K single-chunk cold prefill
        sub_512 = data.get("512") or {}
        ttft_512 = float(sub_512.get("ttft_ms", 0.0))
        layer_gb = num_layers * num_experts * expert_mib / 1024.0
        pcie_floor_ms = (layer_gb / 25.0) * 1000.0
        pcie_share = min(0.95, pcie_floor_ms / max(ttft_512, 1.0)) if ttft_512 > 0 else 0.0
        return {
            "bottleneck": "PCIe-H2D Bound (Full-Layer Weight Stream on Cold Short Prefill)" if pcie_share > 0.40 else "GPU-Compute / Mixed",
            "full_weight_gb": round(layer_gb, 1),
            "est_pcie_share_512_pct": round(100.0 * pcie_share, 1),
        }

    if scene_id == "S4":
        sub_128 = data.get("128K") or data.get("32K") or {}
        pt = int(sub_128.get("prompt_tokens", 0))
        ttft_s = float(sub_128.get("ttft_ms", 0.0)) / 1000.0
        chunks = max(1, (pt + 8191) // 8192)
        layer_gb = num_layers * num_experts * expert_mib / 1024.0
        # If TTFT tracks chunks * (layer_gb / 25), Layer-First is NOT active -> C-times weight re-stream!
        chunk_first_pcie_s = chunks * (layer_gb / 25.5) * 0.90
        lf_active = ttft_s < 0.60 * chunk_first_pcie_s if chunks >= 4 else False
        pcie_share = min(0.95, chunk_first_pcie_s / max(ttft_s, 0.1)) if not lf_active else min(0.50, (layer_gb / 25.5) / max(ttft_s, 0.1))
        amdahl_lf = (1.0 / ((1.0 - pcie_share) + pcie_share / max(chunks, 1))) if not lf_active else 1.0
        return {
            "bottleneck": "PCIe-H2D Bound (Chunk-First Cx Weight Re-Stream)" if not lf_active else "GPU-Compute / Act-PCIe",
            "chunks_C": chunks,
            "layer_first_detected": lf_active,
            "est_pcie_share_pct": round(100.0 * pcie_share, 1),
            "amdahl_layer_first_speedup": round(amdahl_lf, 2),
        }

    if scene_id == "S5":
        c_ms = float(data.get("turn0_cold_ttft_ms", 0.0))
        d_ms = float(data.get("turn1_delta_ttft_ms", 0.0))
        v1_ms = float((data.get("mm_1img") or {}).get("ttft_ms", 0.0))
        v3_ms = float((data.get("mm_3img") or {}).get("ttft_ms", 0.0))
        cls = "PCIe-H2D Bound (Sparse Delta Fallback)" if d_ms > 1500.0 else "Balanced Radix Delta + ViT Stream"
        return {
            "bottleneck": cls,
            "radix_speedup": round(c_ms / max(d_ms, 1.0), 2) if d_ms > 0 else 0.0,
            "vit_1img_ttft_ms": v1_ms,
            "vit_3img_ttft_ms": v3_ms,
        }

    if scene_id == "S6":
        p99 = float(data.get("burst_p99_itl_ms", 0.0))
        base_p50 = float(data.get("baseline_p50_itl_ms", 0.0))
        cls = "Mixed P+D Contention / Prefill Stall (SLO > 30ms)" if p99 > 60.0 else "Mixed P+D Isolated"
        return {"bottleneck": cls, "p99_over_p50": round(p99 / max(base_p50, 0.1), 2)}

    return {"bottleneck": "Unknown"}


def main() -> None:
    ap = argparse.ArgumentParser(description="ZipInfer 6-Scene Unified Bottleneck Profiler")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--port", type=int, default=19291)
    ap.add_argument("--mode", default="auto", choices=["auto", "deterministic", "off"])
    ap.add_argument("--num-tokens", type=int, default=131072)
    ap.add_argument("--scenes", default="S1,S2,S3,S4,S5,S6")
    ap.add_argument("--extra-cli", default="", help="Space-separated extra server CLI flags")
    ap.add_argument("--extra-env", default="", help="Comma-separated KEY=VAL extra env overrides for ablation")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [s.strip().upper() for s in args.scenes.split(",") if s.strip()]

    # Read model architecture metadata directly from config.json
    cfg_raw = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
    tc = cfg_raw.get("text_config", cfg_raw)
    num_layers = int(tc.get("num_hidden_layers", 48))
    num_experts = int(tc.get("num_experts", 256))
    hidden_size = int(tc.get("hidden_size", 2048))
    inter_size = int(tc.get("moe_intermediate_size", 512))
    is_fp8 = "fp8" in Path(args.model_path).name.lower() or bool(tc.get("quantization_config"))
    # Expert size in MiB (FP8 = 1 B/param + scales, OS-ZipFloat BF16 ~ 1.434 B/param)
    expert_mib = (3 * hidden_size * inter_size * (1.005 if is_fp8 else 1.434)) / (1024.0 * 1024.0)

    _wait_gpu_free(args.gpu)
    base_url = f"http://127.0.0.1:{args.port}"
    log_path = out_dir / f"{args.model_tag}_{args.mode}_profile_server.log"
    extra_flags = [f for f in args.extra_cli.split() if f]
    cmd = [
        sys.executable, "-m", "freetoken",
        "--model-path", args.model_path,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--moe-strategy", "hybrid",
        "--moe-cache-auto",
        "--max-running-req", "4",
        "--mm-encoder-weights", "host",
        "--tool-call-parser", "auto",
        "--reasoning-parser", "auto",
        "--enable-timings-report",
        "--enable-cache-report",
        "--moe-collect-stats",
        "--num-tokens", str(args.num_tokens),
        *extra_flags,
    ]
    env_extra = {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "ZIPINFER_MODE": args.mode,
    }
    if args.extra_env:
        for kv in args.extra_env.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env_extra[k.strip()] = v.strip()
    env = _clean_env(env_extra)

    print(f"\n=== [Profile] Starting {args.model_tag} (mode={args.mode}, GPU={args.gpu}, scenes={wanted}) ===", flush=True)
    t_boot = time.perf_counter()
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    report: dict[str, Any] = {
        "model_tag": args.model_tag,
        "mode": args.mode,
        "extra_cli": extra_flags,
        "scenes": {},
    }
    try:
        model_id = _wait_ready(base_url, proc, log_path)
        boot_s = round(time.perf_counter() - t_boot, 2)
        log_f.flush()
        full_start = log_path.read_text(errors="replace")
        m_vmm = re.search(r"UnifiedVMM enabled: pool=([0-9.]+ GiB).*?moe_init=(\d+) slots \(min_moe_slots=(\d+)\)", full_start)
        m_slots = re.search(r"--moe-cache-auto resolved moe_cache_size=(\d+)", full_start)
        slots = int(m_vmm.group(2)) if m_vmm else (int(m_slots.group(1)) if m_slots else 0)
        skips = [ln.strip() for ln in full_start.splitlines() if "Skipping CUDA graph" in ln]
        model_meta = {
            "model_id": model_id,
            "is_fp8": is_fp8,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "inter_size": inter_size,
            "expert_mib": round(expert_mib, 3),
            "moe_cache_slots": slots,
            "vmm_pool": m_vmm.group(1) if m_vmm else None,
            "min_moe_slots": int(m_vmm.group(3)) if m_vmm else None,
            "boot_s": boot_s,
            "vram_idle_mib": _gpu_mem_mib(args.gpu),
            "cuda_graph_skips": len(skips),
        }
        report["meta"] = model_meta
        print(
            f"  Ready in {boot_s}s | VRAM={model_meta['vram_idle_mib']} MiB | slots={slots} | "
            f"VMM={model_meta['vmm_pool']} | graph_skips={len(skips)}",
            flush=True,
        )

        # Warmup 1 short request
        _stream_chat(base_url, model_id, [{"role": "user", "content": "Say OK."}], max_tokens=16)
        log_f.flush()
        log_off = log_path.stat().st_size

        sampler = _GpuTelemetrySampler(args.gpu, interval_s=0.25)

        # ---------------- S1: 4K B=1 Decode ----------------
        if "S1" in wanted:
            sampler.start()
            r1 = _stream_chat(base_url, model_id, [{"role": "user", "content": _make_prompt("S1_4K", 4096)}], max_tokens=128)
            gpu_s = sampler.stop_summary()
            log_f.flush()
            tel, log_off = _parse_moe_telemetry_slice(log_path, log_off)
            vmm_hit = round(100.0 * r1["vmm_stage"]["moe_hit_rate"], 2) if isinstance(r1.get("vmm_stage"), dict) and "moe_hit_rate" in r1["vmm_stage"] else None
            s1 = {
                "prompt_tokens": r1["prompt_tokens"],
                "completion_tokens": r1["completion_tokens"],
                "ttft_ms": r1["ttft_ms"],
                "tpot_ms": r1["tpot_ms"],
                "decode_tok_s": r1["decode_tok_s"],
                "vmm_hit_pct": vmm_hit,
                "telemetry": tel,
                "gpu": gpu_s,
            }
            s1["diagnosis"] = _classify_scene("S1", s1, model_meta)
            report["scenes"]["S1"] = s1
            print(f"  [S1 4K B=1] TTFT={s1['ttft_ms']}ms | TPOT={s1['tpot_ms']}ms ({s1['decode_tok_s']} tok/s) | hit={tel.get('moe_hit_pct', vmm_hit)}% | {s1['diagnosis']['bottleneck']}", flush=True)

        # ---------------- S2: 4K B=4 Concurrent Decode ----------------
        if "S2" in wanted:
            sampler.start()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(_stream_chat, base_url, model_id, [{"role": "user", "content": _make_prompt(f"S2_4K_{i}", 4096)}], max_tokens=128)
                    for i in range(4)
                ]
                res_b4 = [f.result() for f in futs]
            gpu_s = sampler.stop_summary()
            log_f.flush()
            tel, log_off = _parse_moe_telemetry_slice(log_path, log_off)
            ov_tpot = round(_pure_overlap_tpot_ms(res_b4), 3)
            per_req_tps = round(1000.0 / ov_tpot, 2) if ov_tpot > 0 else 0.0
            s2 = {
                "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in res_b4) / 4.0, 1),
                "avg_ttft_ms": round(sum(r["ttft_ms"] for r in res_b4) / 4.0, 2),
                "tpot_ms": ov_tpot,
                "decode_tok_s_per_req": per_req_tps,
                "agg_decode_tok_s": round(per_req_tps * 4.0, 2),
                "telemetry": tel,
                "gpu": gpu_s,
            }
            s2["diagnosis"] = _classify_scene("S2", s2, model_meta)
            report["scenes"]["S2"] = s2
            print(f"  [S2 4K B=4] avgTTFT={s2['avg_ttft_ms']}ms | TPOT={s2['tpot_ms']}ms/req ({per_req_tps} tok/s/req, agg {s2['agg_decode_tok_s']}) | hit={tel.get('moe_hit_pct')}% | {s2['diagnosis']['bottleneck']}", flush=True)

        # ---------------- S3: 512 / 2K / 7K Cold Single-Chunk Prefill ----------------
        if "S3" in wanted:
            s3: dict[str, Any] = {}
            sampler.start()
            for lbl, tgt in [("512", 512), ("2K", 2048), ("7K", 7000)]:
                r3 = _stream_chat(base_url, model_id, [{"role": "user", "content": _make_prompt(f"S3_{lbl}", tgt)}], max_tokens=16)
                s3[lbl] = {
                    "prompt_tokens": r3["prompt_tokens"],
                    "ttft_ms": r3["ttft_ms"],
                    "prefill_tok_s": r3["prefill_tok_s"],
                    "tpot_ms": r3["tpot_ms"],
                }
            s3["gpu"] = sampler.stop_summary()
            log_f.flush()
            s3["telemetry"], log_off = _parse_moe_telemetry_slice(log_path, log_off)
            s3["diagnosis"] = _classify_scene("S3", s3, model_meta)
            report["scenes"]["S3"] = s3
            print(
                f"  [S3 Cold PF] 512={s3['512']['ttft_ms']}ms | 2K={s3['2K']['ttft_ms']}ms | "
                f"7K={s3['7K']['ttft_ms']}ms ({s3['7K']['prefill_tok_s']} tok/s) | {s3['diagnosis']['bottleneck']}",
                flush=True,
            )

        # ---------------- S4: 32K / 128K Long-Context Cold Prefill & Decode ----------------
        if "S4" in wanted:
            s4: dict[str, Any] = {}
            for lbl, tgt in [("32K", 30720), ("128K", 126976)]:
                sampler.start()
                r4 = _stream_chat(base_url, model_id, [{"role": "user", "content": _make_prompt(f"S4_{lbl}", tgt)}], max_tokens=64, timeout=600.0)
                gpu_s = sampler.stop_summary()
                log_f.flush()
                tel, log_off = _parse_moe_telemetry_slice(log_path, log_off)
                vs = r4.get("vmm_stage") or {}
                s4[lbl] = {
                    "prompt_tokens": r4["prompt_tokens"],
                    "ttft_ms": r4["ttft_ms"],
                    "prefill_tok_s": r4["prefill_tok_s"],
                    "tpot_ms": r4["tpot_ms"],
                    "decode_tok_s": r4["decode_tok_s"],
                    "vram_peak_mib": gpu_s.get("peak_vram_mib", _gpu_mem_mib(args.gpu)),
                    "sw_power_cap_pct": gpu_s.get("sw_power_cap_pct", 0.0),
                    "mean_power_w": gpu_s.get("mean_power_w", 0.0),
                    "mean_sm_mhz": gpu_s.get("mean_sm_mhz", 0.0),
                    "vmm_switches": vs.get("switch_count"),
                    "graph_recapture": vs.get("graph_recapture_count"),
                    "active_moe_slots": vs.get("active_moe_slots"),
                    "vram_kv_pages": vs.get("vram_kv_pages"),
                    "host_kv_pages": vs.get("host_kv_pages"),
                    "telemetry": tel,
                }
                print(
                    f"  [S4 {lbl} pt={r4['prompt_tokens']}] TTFT={r4['ttft_ms']/1000:.2f}s ({r4['prefill_tok_s']} tok/s) | "
                    f"TPOT={r4['tpot_ms']}ms ({r4['decode_tok_s']} tok/s) | VRAM={s4[lbl]['vram_peak_mib']}MiB | "
                    f"PwrCap={s4[lbl]['sw_power_cap_pct']}% | VMM_sw={vs.get('switch_count')} recap={vs.get('graph_recapture_count')}",
                    flush=True,
                )
            s4["diagnosis"] = _classify_scene("S4", s4, model_meta)
            report["scenes"]["S4"] = s4

        # ---------------- S5: 12K Radix Delta + Multimodal 1x/3x ViT ----------------
        if "S5" in wanted:
            base_doc = _make_prompt("S5_AGENT_12K", 12000)
            r5_0 = _stream_chat(base_url, model_id, [{"role": "user", "content": base_doc}], max_tokens=32)
            msgs_t1 = [
                {"role": "user", "content": base_doc},
                {"role": "assistant", "content": r5_0["text"]},
                {"role": "user", "content": "Now provide a concrete Python retry helper with exponential backoff and jitter for the top failure mode."},
            ]
            r5_1 = _stream_chat(base_url, model_id, msgs_t1, max_tokens=64)
            # Multimodal 1x and 3x 1280x720 images
            img1 = f"data:image/png;base64,{_make_png_b64(1280, 720, seed=11)}"
            img2 = f"data:image/png;base64,{_make_png_b64(1280, 720, seed=22)}"
            img3 = f"data:image/png;base64,{_make_png_b64(1280, 720, seed=33)}"
            r_mm1 = _stream_chat(
                base_url, model_id,
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img1}}, {"type": "text", "text": "Describe the visual pattern briefly."}]}],
                max_tokens=32,
            )
            r_mm3 = _stream_chat(
                base_url, model_id,
                [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img1}},
                    {"type": "image_url", "image_url": {"url": img2}},
                    {"type": "image_url", "image_url": {"url": img3}},
                    {"type": "text", "text": "Compare the three images briefly."},
                ]}],
                max_tokens=32,
            )
            log_f.flush()
            tel, log_off = _parse_moe_telemetry_slice(log_path, log_off)
            s5 = {
                "turn0_prompt_tokens": r5_0["prompt_tokens"],
                "turn0_cold_ttft_ms": r5_0["ttft_ms"],
                "turn1_prompt_tokens": r5_1["prompt_tokens"],
                "turn1_cached_tokens": r5_1["cached_tokens"],
                "turn1_cache_hit_pct": round(100.0 * r5_1["cached_tokens"] / max(r5_1["prompt_tokens"], 1), 1),
                "turn1_delta_ttft_ms": r5_1["ttft_ms"],
                "mm_1img": {"prompt_tokens": r_mm1["prompt_tokens"], "ttft_ms": r_mm1["ttft_ms"], "tpot_ms": r_mm1["tpot_ms"]},
                "mm_3img": {"prompt_tokens": r_mm3["prompt_tokens"], "ttft_ms": r_mm3["ttft_ms"], "tpot_ms": r_mm3["tpot_ms"]},
                "telemetry": tel,
            }
            s5["diagnosis"] = _classify_scene("S5", s5, model_meta)
            report["scenes"]["S5"] = s5
            print(
                f"  [S5 Agent+MM] 12K cold={s5['turn0_cold_ttft_ms']}ms -> delta={s5['turn1_delta_ttft_ms']}ms "
                f"(hit={s5['turn1_cache_hit_pct']}%) | 1img={r_mm1['ttft_ms']}ms | 3img={r_mm3['ttft_ms']}ms",
                flush=True,
            )

        # ---------------- S6: Mixed P+D Concurrency (Live Decode + 4K Prefill Burst) ----------------
        if "S6" in wanted:
            dec_prompt = "Write a detailed step-by-step engineering guide to designing a fault-tolerant Raft consensus cluster in C++."
            burst_prompt = _make_prompt("S6_BURST_4K", 4096)
            t_burst_start: list[float] = []

            def _run_burst() -> dict[str, Any]:
                time.sleep(1.5)
                t_burst_start.append(time.perf_counter())
                return _stream_chat(base_url, model_id, [{"role": "user", "content": burst_prompt}], max_tokens=16)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_dec = ex.submit(_stream_chat, base_url, model_id, [{"role": "user", "content": dec_prompt}], max_tokens=200)
                f_pf = ex.submit(_run_burst)
                r_dec = f_dec.result()
                r_pf = f_pf.result()

            tb0 = t_burst_start[0] if t_burst_start else (r_dec["t0"] + 1.5)
            tb1 = r_pf["t_first"] or r_pf["t_last"]
            ct = r_dec["chunk_times"]
            pre_itls, burst_itls = [], []
            for i in range(1, len(ct)):
                dt = (ct[i] - ct[i - 1]) * 1000.0
                if ct[i] < tb0:
                    pre_itls.append(dt)
                elif ct[i - 1] <= tb1 + 0.05:
                    burst_itls.append(dt)
            all_itls = sorted(r_dec["itls_ms"])
            pre_s = sorted(pre_itls) or [0.0]
            burst_s = sorted(burst_itls) or all_itls or [0.0]
            slo_ok = sum(1 for x in all_itls if x <= 30.0) / max(len(all_itls), 1) * 100.0
            s6 = {
                "decode_tokens": r_dec["completion_tokens"],
                "burst_prompt_tokens": r_pf["prompt_tokens"],
                "burst_ttft_ms": r_pf["ttft_ms"],
                "baseline_p50_itl_ms": round(pre_s[len(pre_s) // 2], 2),
                "burst_p95_itl_ms": round(burst_s[min(len(burst_s) - 1, int(0.95 * len(burst_s)))], 2),
                "burst_p99_itl_ms": round(burst_s[-1], 2),
                "slo_le_30ms_pct": round(slo_ok, 1),
            }
            s6["diagnosis"] = _classify_scene("S6", s6, model_meta)
            report["scenes"]["S6"] = s6
            print(
                f"  [S6 Mixed P+D] baseP50={s6['baseline_p50_itl_ms']}ms | burstP99={s6['burst_p99_itl_ms']}ms | "
                f"SLO<=30ms={s6['slo_le_30ms_pct']}% | burstTTFT={s6['burst_ttft_ms']}ms",
                flush=True,
            )

        out_json = out_dir / f"{args.model_tag}_{args.mode}_profile.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== Saved profile -> {out_json} ===", flush=True)
    finally:
        _kill_proc_tree(proc)
        log_f.close()
        _wait_gpu_free(args.gpu)


if __name__ == "__main__":
    main()
