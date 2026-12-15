from __future__ import annotations

import atexit
import os
from typing import TYPE_CHECKING

import torch
from freetoken.core import get_global_ctx
from freetoken.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearReplicated,
    LinearRowParallel,
    make_moe_layer,
    silu_and_mul,
)

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

# Opt-in: read the next layer's first attention projection into L2 during the
# copy-idle window of the current layer's ZipFloat decode (research path).
_L2_PREFETCH = os.getenv("FREETOKEN_L2_PREFETCH", "").strip().lower() in {"1", "true", "yes", "on"}


class _SharedExpert(BaseOP):
    """Always-present shared SwiGLU expert of width ``shared_expert_intermediate_size``."""

    def __init__(
        self, config: ModelConfig, hidden_size: int, intermediate_size: int, *, prefix: str = ""
    ):
        self.gate_up_proj = LinearColParallelMerged(
            hidden_size, [intermediate_size, intermediate_size], has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = LinearRowParallel(
            intermediate_size, hidden_size, has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class Qwen3_5DenseMLP(_SharedExpert):
    """Dense (non-MoE) SwiGLU MLP for dense Qwen3.x checkpoints (e.g. 27B): ``gate_up_proj``
    (fused gate|up) + ``down_proj`` at full ``intermediate_size``. Same structure as the shared
    expert, so it reuses ``_SharedExpert`` directly and keeps the state-dict keys flat
    (``...layers.N.mlp.{gate_up_proj,down_proj}``)."""

    def __init__(self, config: ModelConfig, *, prefix: str = ""):
        super().__init__(config, config.hidden_size, config.intermediate_size, prefix=prefix)


_HIDDEN_TRACE: list[tuple[int, int, torch.Tensor]] = []
_HIDDEN_PATH = os.environ.get("FREETOKEN_HIDDEN_TRACE")
_HIDDEN_STEPS = int(os.environ.get("FREETOKEN_HIDDEN_TRACE_STEPS", "64"))
_HIDDEN_DONE = False
_HIDDEN_STEP = -1


def _flush_hidden_trace() -> None:
    global _HIDDEN_DONE
    if _HIDDEN_PATH and _HIDDEN_TRACE and not _HIDDEN_DONE:
        _HIDDEN_DONE = True
        torch.save(_HIDDEN_TRACE, _HIDDEN_PATH)


if _HIDDEN_PATH:
    atexit.register(_flush_hidden_trace)


class Qwen3_5MoE(BaseOP):
    """Routed MoE (256 experts, top-8) plus a gated shared expert:

        out = routed(x) + sigmoid(shared_expert_gate(x)) * shared_expert(x)

    Router softmaxes over all experts, takes top-k, and renormalizes (HF semantics).
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""):
        self.layer_id = layer_id
        self.full_prefill_router = getattr(config, "expert_quant", "none") in ("nvfp4", "mxfp4")
        self.experts = make_moe_layer(
            config,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
        )
        # routers stay bf16 whatever the checkpoint quantizes
        self.gate = LinearReplicated(config.hidden_size, config.num_experts, has_bias=False)
        self.shared_expert = _SharedExpert(
            config, config.hidden_size, config.shared_expert_intermediate_size,
            prefix=f"{prefix}.shared_expert",
        )
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if _HIDDEN_PATH and getattr(get_global_ctx().batch, "phase", None) == "decode":
            global _HIDDEN_STEP
            if self.layer_id == 0:
                _HIDDEN_STEP += 1
                if _HIDDEN_STEP >= _HIDDEN_STEPS:
                    _flush_hidden_trace()
            if 0 <= _HIDDEN_STEP < _HIDDEN_STEPS:
                _HIDDEN_TRACE.append((_HIDDEN_STEP, int(self.layer_id or 0), hidden_states.detach().to("cpu", copy=True)))
        # Compute the router + shared expert BEFORE the routed experts: the fused MoE
        # kernel may write into ``hidden_states`` in place, which would corrupt the
        # shared expert's input (HF also evaluates the shared expert first).
        router_logits = self.gate.forward(hidden_states)
        batch = get_global_ctx().batch
        use_row_router = (
            os.environ.get("FREETOKEN_ROUTER_BATCH_INVARIANT") == "1"
            and hidden_states.shape[0] > 1
            and (getattr(batch, "phase", None) != "prefill" or self.full_prefill_router)
        )
        if use_row_router:
            # Research probe: per-row router GEMM so batch shape cannot reorder a
            # near-tied top-k. Default off; see results/reports/batch-routing-divergence.md.
            router_logits = torch.cat(
                [self.gate.forward(hidden_states[i : i + 1]) for i in range(hidden_states.shape[0])],
                dim=0,
            )
        cache = getattr(self.experts, "offload_cache", None)
        fused_group = (
            cache is not None
            and getattr(batch, "phase", None) == "decode"
            and hidden_states.dtype == torch.bfloat16
            and hasattr(self.experts, "supports_fused_group_decode")
            and self.experts.supports_fused_group_decode()
        )
        overlap = (
            cache is not None
            and getattr(batch, "phase", None) == "decode"
            and cache.decode_target == "gpu"
            and not cache.is_cpu_layer(self.layer_id)
            and getattr(cache, "shared_overlap", False)
            and hasattr(self.experts, "begin_decode")
        )
        from freetoken.models.qwen4_exp.zip_mega_q38 import decode_overlap_enabled, tc16_moe_enabled, verify_opt_enabled
        use_ov = decode_overlap_enabled() or getattr(cache, "_zip_bf16_blob_mode", False)
        max_ov_m = 16 if (verify_opt_enabled() or tc16_moe_enabled() or getattr(cache, "_zip_bf16_blob_mode", False)) else 1
        if (
            use_ov
            and cache is not None
            and not getattr(batch, "is_prefill", False)
            and 1 <= hidden_states.shape[0] <= max_ov_m
            and hasattr(self.experts, "forward_decode_overlapped")
        ):
            shared_holder: list[torch.Tensor] = []

            def _run_shared():
                s = self.shared_expert.forward(hidden_states)
                s = s * torch.sigmoid(self.shared_expert_gate.forward(hidden_states))
                shared_holder.append(s)

            routed = self.experts.forward_decode_overlapped(hidden_states, router_logits, _run_shared)
            return (routed + shared_holder[0]).view(num_tokens, hidden_dim)
        if fused_group:
            cache.fused_group_trailer_active = bool(
                getattr(cache, "fused_group_trailer", False) and getattr(batch, "size", 1) == 1
            )
            # The next layer's projections are static weights; warm them in L2 while
            # this layer's copy-1 is still on the copy stream (decode_groups launches
            # them after group 0, when the main stream would otherwise wait on copy 1).
            # Resolve the modules' weights here, not at construction: projections are
            # meta tensors until the loader materializes them.
            prefetch = None
            if _L2_PREFETCH and cache.zipfloat is not None and getattr(batch, "size", 1) == 1:
                srcs = getattr(self, "_decode_prefetch_srcs", ())
                ws = []
                for src in srcs:
                    w = getattr(src, "weight", None)
                    if w is not None and w.dtype == torch.bfloat16 and w.is_contiguous():
                        ws.append(w)
                prefetch = ws or None
            cache.decode_prefetch = prefetch
            topk_w, topk_ids, events = self.experts.begin_decode_fused(hidden_states, router_logits)
            shared = self.shared_expert.forward(hidden_states)
            shared = shared * torch.sigmoid(self.shared_expert_gate.forward(hidden_states))
            routed = self.experts.finish_decode_fused(hidden_states, topk_w, topk_ids, events)
        elif overlap:
            topk_w, topk_ids, done = self.experts.begin_decode(hidden_states, router_logits)
            shared = self.shared_expert.forward(hidden_states)
            shared = shared * torch.sigmoid(self.shared_expert_gate.forward(hidden_states))
            routed = self.experts.finish_decode(hidden_states, topk_w, topk_ids, done)
        else:
            shared = self.shared_expert.forward(hidden_states)
            shared = shared * torch.sigmoid(self.shared_expert_gate.forward(hidden_states))
            routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        return (routed + shared).view(num_tokens, hidden_dim)


__all__ = ["Qwen3_5MoE", "Qwen3_5DenseMLP"]
