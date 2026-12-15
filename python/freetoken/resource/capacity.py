"""Exact capacity selection for the BF16 constrained-cache regime.

The autotuner only chooses existing serving knobs:

* ``memory_ratio``: how much of pre-model free VRAM the engine may use;
* ``embed_weights``: keep the input embedding table on GPU or in pinned host RAM.

It does not change expert arithmetic or routing, so outputs are identical. The safe
ratio bounds below are measured OOM boundaries on the target 24 GiB BF16 model, not
hardware-independent constants; the function exposes them as a table so a caller can
replace the table after measuring another model/GPU.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapacityChoice:
    memory_ratio: float
    embed_weights: str
    reason: str


# Measured safe/last-failing points for Qwen3.6-35B-A3B BF16 on 24 GiB (see
# results/reports/capacity-autotuner.md). The chosen ratio keeps one step of margin.
# Keys are the engine's max_seq_len (prompt + output + the benchmark's 8K KV floor),
# not just the prompt length. 8704 is the 4K decode cell; 9728 (8K) already OOMs at
# 0.96 and must take 0.94. 17664 is the 16K decode cell (0.95 OOMs there).
_SAFE_RATIO_BY_CONTEXT = (
    (8704, 0.96, 0.97),
    (17664, 0.94, 0.95),
)

# Concurrency-aware caps measured on the same 24 GiB card (2026-11-12):
# 4K B=1/B=2 run at 0.96; B=4 at 0.96 OOMs and 0.94 is safe (+8.4% aggregate).
# 16K B>=3 is unmeasured, so fall back to the default 0.90 rather than risk OOM.
_CONCURRENCY_CAP = (
    (2, 0.96),
    (4, 0.94),
)
_DEFAULT_RATIO = 0.90


def choose_capacity(
    context_tokens: int,
    *,
    concurrency: int = 1,
    embed_host_ok: bool = True,
    text_only: bool = True,
) -> CapacityChoice:
    """Pick the largest measured-safe ratio for this context.

    ``embed_host_ok`` is False when the caller needs the embedding table on the GPU
    (for example a workload that reads many embedding rows); the current decode
    workload reads one row per token and benefits from the freed VRAM.
    """
    for max_ctx, ratio, failing in _SAFE_RATIO_BY_CONTEXT:
        if context_tokens <= max_ctx:
            if not (embed_host_ok and text_only):
                return CapacityChoice(0.90, "gpu", "embedding table kept on GPU")
            if context_tokens > 8704:
                # Only B=1 16K measurement; do not extrapolate a larger batch.
                ratio = 0.90 if concurrency > 2 else 0.94
            elif concurrency <= 2:
                ratio = min(ratio, 0.96)
            elif concurrency <= 4:
                ratio = min(ratio, 0.94)
            else:
                ratio = 0.90
            return CapacityChoice(
                ratio,
                "host",
                f"context<={max_ctx}, concurrency={concurrency}: ratio {ratio} is one "
                f"step below the measured OOM boundary {failing}; embedding table in "
                "pinned host RAM",
            )
    return CapacityChoice(
        _DEFAULT_RATIO,
        "host" if embed_host_ok and text_only else "gpu",
        "context above the measured safe-ratio table; default 0.90",
    )


def exact_concurrency_recipe(*, model_config, max_seq_len: int, concurrency: int) -> dict:
    """Measured exact-concurrency recipe for the 24 GiB Qwen3.6 models.

    Returns config overrides only. See results/reports/exact-concurrency-matrix.md.
    """
    quant = str(getattr(model_config, "expert_quant", "none"))
    nvfp4 = quant in ("nvfp4", "mxfp4")
    if max_seq_len <= 8704:
        if nvfp4:
            return {
                "router_batch_invariant": True,
                "attention_backend": "triton",
            }
        return {"capacity_autotune": True}
    # 16K: BF16 has a B<=2 exact recipe; NVFP4 does not have an exact 16K recipe.
    if nvfp4:
        return {
            "router_batch_invariant": True,
            "attention_backend": "triton",
        }
    return {
        "capacity_autotune": True,
        "router_batch_invariant": True,
        "cache_type": "naive",
        # The measured exact 16K recipe is B<=2; cap the batch and let extra
        # requests queue rather than emit a non-deterministic B=4 output.
        "max_running_req": 2,
    }
