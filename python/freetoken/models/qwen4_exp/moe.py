from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from freetoken.core import get_global_ctx
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate.forward(hidden_states)
        batch = get_global_ctx().batch
        if (
            1 <= num_tokens <= 16
            and not batch.is_prefill
            and hasattr(self.experts, "forward_decode_overlapped")
        ):
            from freetoken.models.qwen4_exp.zip_mega_q38 import decode_overlap_enabled, verify_opt_enabled
            if (num_tokens > 1 and verify_opt_enabled()) or (num_tokens == 1 and decode_overlap_enabled()):
                shared_pair = []

                def _run_shared_multi():
                    sh = self.shared_expert.forward(hidden_states)
                    gt = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
                    shared_pair.append((sh, gt))

                routed = self.experts.forward_decode_overlapped(hidden_states, router_logits, _run_shared_multi)
                shared, gate = shared_pair[0]
                return shared_gate_mul_add(routed, shared, gate).view(num_tokens, hidden_dim)

        use_groups = (
            os.environ.get("FREETOKEN_GGUF_GROUP", "").strip().lower() in {"1", "true", "yes", "on"}
            # DFlash's target pass is phase "verify" (k+1 rows per request); the group
            # schedule has to run there, which is the speculative best config.
            and getattr(get_global_ctx().batch, "phase", None) in ("decode", "verify")
        )
        if use_groups:
            cache = self.experts.offload_cache
            dynamic_trailer = bool(cache is not None and cache.fused_group_trailer)
            topk_w, topk_ids, events = self.experts.begin_decode_groups(
                hidden_states, router_logits, dynamic_trailer=dynamic_trailer
            )
            shared = self.shared_expert.forward(hidden_states)
            gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
            routed = self.experts.finish_decode_groups(hidden_states, topk_w, topk_ids, events)
        else:
            shared = self.shared_expert.forward(hidden_states)
            gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
            routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        return shared_gate_mul_add(routed, shared, gate).view(num_tokens, hidden_dim)


__all__ = ["Qwen4ExpMoE"]
