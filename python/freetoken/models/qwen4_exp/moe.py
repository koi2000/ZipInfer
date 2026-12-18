from __future__ import annotations

import os

import torch
from freetoken.core import get_global_ctx
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        prefetch_ev=None,
        post_h2d_hook=None,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate.forward(hidden_states)
        batch = get_global_ctx().batch
        if (
            1 <= num_tokens <= 64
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

                if num_tokens <= 32:
                    routed = self.experts.forward_decode_overlapped(
                        hidden_states,
                        router_logits,
                        _run_shared_multi,
                        prefetch_ev=prefetch_ev,
                        post_h2d_hook=post_h2d_hook,
                    )
                else:
                    # Chunk T in (32, 64] (e.g., B=4 DFlash2 k=15 verify) into <=32-token TC32 overlapped slices
                    # instead of falling off into zip_bf16_moe_q38's serial per-token GEMV loop.
                    routed = torch.empty_like(hidden_states)
                    _noop = lambda: None
                    for c0 in range(0, num_tokens, 32):
                        c1 = min(c0 + 32, num_tokens)
                        routed[c0:c1].copy_(
                            self.experts.forward_decode_overlapped(
                                hidden_states[c0:c1],
                                router_logits[c0:c1],
                                _run_shared_multi if c0 == 0 else _noop,
                                prefetch_ev=prefetch_ev if c0 == 0 else None,
                                post_h2d_hook=post_h2d_hook if c1 >= num_tokens else None,
                            )
                        )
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
