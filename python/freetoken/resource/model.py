"""Resource model for heterogeneous MoE serving.

The model is deliberately small and fitted to measurements taken on the target
machine: a context-dependent dense GPU step time plus the exposed expert H2D
time. It is the shared input for the discrete-event simulator, the oracle
scheduler and the online autotuner. It does not assume specification peaks.

Fit inputs:
  * full-cache decode step times at several contexts (dense cost, no expert H2D);
  * telemetry windows with (H2D bytes per step, measured step ms), from
    ``freetoken.moe.telemetry``.

The GPU-fetch path is the default exact action; the CPU action is represented so
the model can price it, while schedulers can guard against cross-device numerical
differences when GPU and CPU expert kernels use distinct reduction orders.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence


Action = Literal["gpu_fetch", "cpu", "prefetch", "discard"]


@dataclass(frozen=True)
class HardwareProfile:
    h2d_gbs: float
    d2h_gbs: float
    pcie_gather_gbs: float
    dram_gbs: float
    cpu_moe_gbs_by_threads: dict[int, float]
    nvme_seq_gbs: float
    nvme_rand4k_iops: float

    @classmethod
    def from_json(cls, path: str | Path) -> "HardwareProfile":
        d = json.loads(Path(path).read_text())
        m = d["measurements"]
        cpu = {int(k): float(v) for k, v in m["cpu_moe_qwen36_nvfp4_gbps_by_threads"].items()}
        return cls(
            h2d_gbs=float(m["h2d_linear_gbps"]["median"]),
            d2h_gbs=float(m["d2h_linear_gbps"]["median"]),
            pcie_gather_gbs=float(m["pcie_gather_gbps"]["qwen36_nvfp4"]),
            dram_gbs=float(m["dram_stream_read_gbps"]["median"]),
            cpu_moe_gbs_by_threads=cpu,
            nvme_seq_gbs=5.28,
            nvme_rand4k_iops=17024.0,
        )


@dataclass(frozen=True)
class ModelProfile:
    num_layers: int = 40
    num_experts: int = 256
    top_k: int = 8
    hidden: int = 2048
    expert_slot_bytes: int = 1_700_000
    full_attention_layers: int = 10
    gdn_layers: int = 30

    @property
    def max_layer_miss_bytes(self) -> int:
        return self.top_k * self.expert_slot_bytes

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.num_experts


@dataclass
class RuntimeState:
    step: int = 0
    context_tokens: int = 4096
    cache_size: int = 2048
    h2d_bytes: int = 0
    h2d_queue_bytes: int = 0
    cpu_queue_depth: int = 0
    misses: int = 0
    hits: int = 0


@dataclass(frozen=True)
class ResourceJob:
    layer: int
    experts: tuple[int, ...]
    bytes: int
    deadline_ms: float | None = None
    confidence: float = 1.0
    speculative: bool = False


@dataclass(frozen=True)
class ResourceDecision:
    action: Action
    jobs: tuple[ResourceJob, ...] = ()
    expected_saved_ms: float = 0.0
    reason: str = ""


@dataclass
class ResourceModel:
    t_fixed_ms: float
    ctx_ms_per_k: float
    h2d_eff_gbs: float
    residuals_pct: tuple[float, ...] = field(default_factory=tuple)

    def dense_ms(self, context_tokens: int) -> float:
        return self.t_fixed_ms + self.ctx_ms_per_k * (context_tokens / 1000.0)

    def h2d_ms(self, bytes_: int) -> float:
        # MB / (GB/s) == ms
        return (bytes_ / 1e6) / self.h2d_eff_gbs

    def step_ms(self, state: RuntimeState) -> float:
        return self.dense_ms(state.context_tokens) + self.h2d_ms(state.h2d_bytes)

    def layer_budget_ms(self, state: RuntimeState) -> float:
        """GPU time available to hide a prefetch for the next layer."""
        return max(self.dense_ms(state.context_tokens) / 40.0, 0.01)

    def can_hide(self, bytes_: int, budget_ms: float) -> bool:
        return self.h2d_ms(bytes_) <= budget_ms

    def snapshot(self) -> dict:
        residuals = sorted(self.residuals_pct)
        p95 = residuals[int(0.95 * (len(residuals) - 1))] if residuals else None
        return {
            "t_fixed_ms": self.t_fixed_ms,
            "ctx_ms_per_k": self.ctx_ms_per_k,
            "h2d_eff_gbs": self.h2d_eff_gbs,
            "n_windows": len(residuals),
            "mape_pct": self.mape(),
            "residual_p95_pct": p95,
            "residual_max_pct": residuals[-1] if residuals else None,
        }

    @classmethod
    def fit(
        cls,
        full_cache_points: Sequence[tuple[int, float]],
        windows: Sequence[tuple[int, float, float]],
        outlier_factor: float = 3.0,
    ) -> "ResourceModel":
        """Fit from (context, full-cache step ms) and (context, h2d MB/step, step ms).

        Dense time is a straight line through the measured full-cache points. The
        H2D effective bandwidth is the median of per-window slopes, after dropping
        windows whose step is more than ``outlier_factor`` times the median (a
        scheduler stall is not a bandwidth observation).
        """
        n = len(full_cache_points)
        sx = sum(c / 1000.0 for c, _ in full_cache_points)
        sy = sum(t for _, t in full_cache_points)
        sxx = sum((c / 1000.0) ** 2 for c, _ in full_cache_points)
        sxy = sum((c / 1000.0) * t for c, t in full_cache_points)
        det = n * sxx - sx * sx
        if abs(det) < 1e-12:
            ctx_slope = 0.0
            t0 = sy / n
        else:
            ctx_slope = (n * sxy - sx * sy) / det
            t0 = (sy - ctx_slope * sx) / n
        slopes = []
        med_step = statistics.median(t for _, _, t in windows) if windows else 0.0
        for ctx, h2d_mb, step_ms in windows:
            if med_step and step_ms > outlier_factor * med_step:
                continue
            dense = t0 + ctx_slope * (ctx / 1000.0)
            exposed = step_ms - dense
            if h2d_mb > 1e-6 and exposed > 0:
                slopes.append(h2d_mb / exposed)  # MB / ms == GB/s
        bw = statistics.median(slopes) if slopes else 24.7

        model = cls(t0, ctx_slope, bw)
        residuals = []
        for ctx, h2d_mb, step_ms in windows:
            if med_step and step_ms > outlier_factor * med_step:
                continue
            pred = model.dense_ms(ctx) + (h2d_mb / bw)
            if step_ms > 0:
                residuals.append(abs(pred - step_ms) / step_ms * 100.0)
        model.residuals_pct = tuple(residuals)
        return model

    def mape(self) -> float:
        return statistics.mean(self.residuals_pct) if self.residuals_pct else float("nan")


class OracleScheduler:
    """Offline oracle over known future expert misses.

    The oracle is an upper bound for evaluation, not a runtime policy: it sees the
    real router's expert ids for the next layer and packs prefetch jobs into the
    H2D budget by value/byte. Demand work is never dropped.
    """

    def __init__(self, model: ResourceModel):
        self.model = model

    def plan(self, jobs: Iterable[ResourceJob], available_ms: float) -> list[ResourceJob]:
        budget = available_ms
        chosen: list[ResourceJob] = []
        ranked = sorted(jobs, key=lambda j: (j.confidence * j.bytes) / max(j.bytes, 1), reverse=True)
        for job in ranked:
            cost = self.model.h2d_ms(job.bytes)
            if cost <= budget:
                chosen.append(job)
                budget -= cost
        return chosen


class OnlineAutotuner:
    """Refit the resource model from completed windows without per-token work."""

    def __init__(self, model: ResourceModel):
        self.model = model
        self.windows: list[tuple[int, float, float]] = []

    def observe(self, context_tokens: int, h2d_bytes: int, step_ms: float) -> None:
        self.windows.append((context_tokens, h2d_bytes / 1e6, step_ms))
        if len(self.windows) >= 8 and len(self.windows) % 8 == 0:
            self.refit()

    def refit(self) -> None:
        # Keep the dense anchors; only the exposed-H2D slope is re-estimated online.
        slopes = []
        for ctx, h2d_mb, step_ms in self.windows[-64:]:
            exposed = step_ms - self.model.dense_ms(ctx)
            if h2d_mb > 1e-6 and exposed > 0:
                slopes.append(h2d_mb / exposed)
        if slopes:
            self.model.h2d_eff_gbs = statistics.median(slopes)
