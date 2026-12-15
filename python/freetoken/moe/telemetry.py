"""Window-level MoE telemetry for the heterogeneous inference experiments.

The counters are read once per decode-log window (every ``decode_log_interval`` steps),
never per token.  Cache hit/miss/fetch counters are the device-side counters that the
existing ``--moe-collect-stats`` path already maintains, so enabling this module does not
add any per-token synchronization.  Route histograms are opt-in because the existing
``collect_decode_freq`` path updates a host tensor from Python and therefore requires
CUDA graphs to be disabled.

Outputs:
  * one JSON object per line at ``$FREETOKEN_MOE_TELEMETRY_PATH``;
  * the cumulative per-layer route histogram as a small ``torch.save`` next to it
    (``<path>.routes.pt``) when route collection is enabled.

Fields that are not implemented yet are written as ``null`` with an explicit reason, so a
missing measurement is never mistaken for a zero.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _layer_slot_bytes(cache) -> list[int]:
    """Bytes of one expert slot per MoE layer, summed over the layer's banks."""
    out = []
    for layer in range(cache.num_layers):
        total = 0
        for source in cache.bank_sources.values():
            if layer < len(source):
                t = source[layer]
                total += t[0].numel() * t.element_size()
        out.append(total)
    return out


class MoETelemetry:
    def __init__(self, cache, path: str | None = None) -> None:
        self.cache = cache
        self.path = Path(path or os.environ.get(
            "FREETOKEN_MOE_TELEMETRY_PATH", "moe_telemetry.jsonl"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.window = 0
        self.last_time = time.perf_counter()
        self.slot_bytes = _layer_slot_bytes(cache)
        self.routes_path = self.path.with_suffix(self.path.suffix + ".routes.pt")

    def snapshot(self) -> None:
        now = time.perf_counter()
        wall_s = max(now - self.last_time, 1e-9)
        self.last_time = now
        cache = self.cache
        per_layer = cache.decode_miss_stats_per_layer()["per_layer"]
        target = getattr(cache, "decode_target", None)
        rows = []
        fetched_total = missing_total = active_total = steps = 0
        for row in per_layer:
            miss = row["missing_per_step"] * row["steps"]
            if target == "hybrid":
                fetches = row["fetched_per_step"] * row["steps"]
            elif target == "cpu":
                fetches = 0.0
            else:
                fetches = miss
            active = row["active_per_step"] * row["steps"]
            fetched_total += fetches
            missing_total += miss
            active_total += active
            steps = max(steps, row["steps"])
            layer = row["layer"]
            b = self.slot_bytes[layer] if layer < len(self.slot_bytes) else 0
            rows.append({
                "layer": layer,
                "steps": row["steps"],
                "active": active,
                "missing": miss,
                "fetched": fetches,
                "cpu": miss - fetches,
                "h2d_bytes": int(fetches * b),
                "cpu_bytes": int((miss - fetches) * b),
                "miss_rate": row["miss_rate"],
            })
        routing = cache.decode_routing_stats() if getattr(cache, "collect_decode_freq", False) else None
        if routing:
            try:
                import torch
                torch.save(cache.decode_freq.cpu(), self.routes_path)
                seq = getattr(cache, "route_sequence", None)
                if seq:
                    torch.save(seq, self.path.with_suffix(self.path.suffix + ".trace.pt"))
                toks = getattr(cache, "route_tokens", None)
                if toks:
                    torch.save(toks, self.path.with_suffix(self.path.suffix + ".trace_tokens.pt"))
            except Exception:
                pass
        record = {
            "schema_version": 1,
            "window": self.window,
            "t_wall_s": round(wall_s, 6),
            "decode_steps": steps,
            "window_step_ms": round(wall_s / steps * 1e3, 4) if steps else None,
            "cache_size": cache.cache_size,
            "num_layers": cache.num_layers,
            "num_experts": cache.num_experts,
            "decode_target": getattr(cache, "decode_target", None),
            "collect_routes": bool(getattr(cache, "collect_decode_freq", False)),
            "totals": {
                "active": active_total,
                "missing": missing_total,
                "fetched": fetched_total,
                "cpu": missing_total - fetched_total,
                "h2d_bytes": int(fetched_total * (sum(self.slot_bytes) / max(len(self.slot_bytes), 1))),
                "cpu_bytes": int((missing_total - fetched_total) * (sum(self.slot_bytes) / max(len(self.slot_bytes), 1))),
            },
            "per_layer": rows,
            "routing": routing,
            # research: per-top-k-column miss counts and the split-kernel group sizes
            # (FREETOKEN_FUSED_GROUP_STATS=1); None when no split kernel ran
            "fused_group": cache.fused_group_statistics() if hasattr(cache, "fused_group_statistics") else None,
            # not implemented in the first telemetry cut; null, not 0
            "cpu_worker_queue_depth": None,
            "cpu_worker_busy_fraction": None,
            "h2d_queue_depth": (
                round(fetched_total / max(steps * len(rows), 1), 3) if steps else None
            ),
            "nvme_reads": None,
            "nvme_queue_depth": None,
            "prefetch": {"predicted": None, "useful": None, "late": None, "wasted": None},
            "null_reason": "CPU queue depth, NVMe and prefetch counters are Phase 3/4 work; h2d_queue_depth is the mean fetched experts per layer-step (a proxy, not a hardware queue gauge)",
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        self.window += 1
