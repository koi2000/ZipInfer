import os
from typing import TYPE_CHECKING, Iterator, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.fused import fused_topk
from freetoken.moe.offload_cache import OffloadMoeCache


from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"

# Exact fold for the GGUF route-group decode schedule (with FREETOKEN_GGUF_GROUP): the
# groups' down rows land in one reference-order buffer and are summed once, instead of
# summing each group separately and adding the two bf16 partials. Default off.
_EXACT_FOLD = os.getenv("FREETOKEN_GGUF_EXACT_FOLD", "").strip().lower() in {"1", "true", "yes", "on"}


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._comm = DistributedCommunicator()

        tp_info = get_tp_info()
        self.tp_rank = tp_info.rank
        self.tp_size = tp_size = tp_info.size
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            return self._comm.all_reduce(hidden_states)
        return hidden_states

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, self.quant_method.resident_view(self),
            layer=self, is_prefill=get_global_ctx().batch.is_prefill,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.offload_cache: OffloadMoeCache | None = None

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            final_hidden_states = self.prefill_forward(hidden_states, router_logits)
        else:
            final_hidden_states = self.decode_forward(hidden_states, router_logits)
        return self._maybe_all_reduce(final_hidden_states)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out)

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._decode_routed(hidden_states, topk_weights, topk_ids)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def begin_decode(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
        """Plan experts + start the H2D copy on a side stream; returns (w, ids, event).

        With FREETOKEN_HYBRID_BANK_SPLIT the event is ``(gate_up, down)``: the gate_up
        banks land first so the gate_up GEMM can run under the down-bank copy.
        """
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        cache = self.offload_cache
        assert cache is not None
        cache.ensure_experts(self.layer_id, topk_ids)
        split = getattr(cache, "bank_split_decode", False) and getattr(self.quant_method, "supports_decode_bank_split", False)
        done = cache.copy_missing_async(bank_split=split)
        return topk_weights, topk_ids, done

    def finish_decode(self, hidden_states, topk_weights, topk_ids, done):
        cache = self.offload_cache
        assert cache is not None
        views = cache.pool_bank_views(self.layer_id)
        if isinstance(done, tuple):
            from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

            cache.wait_copy_done(done[0])
            view = ExpertView(
                {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
                slots=topk_ids, alphas=cache.alphas_for_slots(self.layer_id),
            )
            return self.quant_method.apply_decode_bank_split(
                hidden_states, topk_weights, topk_ids, view,
                layer=self, wait_down=done[1],
            )
        cache.wait_copy_done(done)
        return self._expert_gemm(
            cache, hidden_states, topk_weights, topk_ids,
            views=views, n=None,
            alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
        )

    def begin_decode_groups(self, hidden_states: torch.Tensor, router_logits: torch.Tensor,
                            dynamic_trailer: bool = False):
        """Router + one ensure, then split the copy plan into two route groups.

        Unlike the bf16 fused-group path, this only pipelines the *copies*: both
        groups run the layer's own quant method (GGUF/NVFP4), so it works for the
        GGUF IQ2 experts where the bf16 fused Triton kernels do not.

        With ``dynamic_trailer`` the busiest top-k column copies last and the ids are
        permuted so it is the one-route group 1: group 0 (every other column) computes
        under group 1's copy. See :meth:`OffloadMoeCache._split_group_plan`.
        """
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        cache = self.offload_cache
        assert cache is not None
        cache.ensure_experts(self.layer_id, topk_ids)
        events = cache.begin_group_copies(
            self.layer_id, topk_ids, topk_weights=topk_weights if dynamic_trailer else None
        )
        return topk_weights, topk_ids, events

    def finish_decode_groups(self, hidden_states, topk_weights, topk_ids, events):
        """Run group 0 after its copy, group 1 after its copy, and combine the two."""
        cache = self.offload_cache
        assert cache is not None
        views = cache.pool_bank_views(self.layer_id)
        alphas = cache.alphas_for_slots(self.layer_id)
        topk = topk_ids.shape[1]
        if getattr(cache, "_group_perm_active", False):
            # group 0 = every column but the dynamic trailer, group 1 = the trailer
            group0 = topk - 1
            ids = cache._group_perm_ids[: topk_ids.shape[0]]
            weights = cache._group_perm_w[: topk_ids.shape[0]]
        else:
            group0 = min(4, topk - 1)
            ids = topk_ids
            weights = topk_weights
        if _EXACT_FOLD and getattr(self.quant_method, "supports_decode_rows", None) is not None \
                and self.quant_method.supports_decode_rows():
            return self._finish_decode_groups_fold(
                cache, hidden_states, topk_weights, ids, group0, events, views, alphas
            )
        out = None
        cache.wait_copy_done(events[0])
        part = self._expert_gemm(
            cache, hidden_states, weights[:, :group0].contiguous(),
            ids[:, :group0].contiguous(), views=views, n=None, alphas=alphas, is_prefill=False,
        )
        out = part
        cache.wait_copy_done(events[1])
        if group0 < topk:
            part = self._expert_gemm(
                cache, hidden_states, weights[:, group0:].contiguous(),
                ids[:, group0:].contiguous(), views=views, n=None, alphas=alphas, is_prefill=False,
            )
            out = out + part
        return out

    def _expert_rows(self, cache: OffloadMoeCache, hidden_states: torch.Tensor,
                     topk_ids: torch.Tensor, views, alphas) -> torch.Tensor:
        """The layer's quant kernel without its weighted sum: per-route rows [M, k, H]."""
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=topk_ids, n=None, alphas=alphas,
        )
        return self.quant_method.apply_decode_rows(hidden_states, topk_ids, view, layer=self)

    def _finish_decode_groups_fold(self, cache, hidden_states, topk_weights, ids, group0,
                                   events, views, alphas) -> torch.Tensor:
        """Exact fold: both groups' route rows in reference order, one weighted sum.

        Each group's quant GEMM still writes its own bf16 route rows (the same values
        the reference GEMM produces per route), but the sum is not done twice: the
        rows are scattered into reference top-k column order and ``moe_weighted_sum``
        folds all of them in the reference 0..topk-1 fp32 order. That is what makes
        the group schedule, including the dynamic trailer, bit-identical to the
        ungrouped path instead of a function of the copy/miss order.
        """
        from freetoken.kernel import ggml
        from freetoken.kernel.triton.fused_group_moe import scatter_group_rows

        m, topk = ids.shape
        hidden = hidden_states.shape[1]
        trailer_mode = bool(getattr(cache, "_group_perm_active", False))
        cache.wait_copy_done(events[0])
        y0 = self._expert_rows(cache, hidden_states, ids[:, :group0].contiguous(), views, alphas)
        cache.wait_copy_done(events[1])
        y1 = self._expert_rows(cache, hidden_states, ids[:, group0:].contiguous(), views, alphas)
        rows = torch.empty((m, topk, hidden), dtype=hidden_states.dtype, device=hidden_states.device)
        scatter_group_rows(
            y0, y1, rows, topk=topk, group0=group0,
            route_map=1 if trailer_mode else 0,
            trailer=cache.fused_group_trailer_slot if trailer_mode else None,
        )
        # reference order, so the unpermuted router weights pair with the scattered rows
        return ggml.moe_weighted_sum(rows, topk_weights[:m])

    def supports_fused_group_decode(self) -> bool:
        """Whether the bf16 per-4-route fused decode path can serve this layer.

        Requires the offload GPU decode path, the bf16 gate_up/down banks, top-8 and
        the plain silu expert (no bias, clamp or router weight on the input), which
        is what the fused Triton kernels reproduce numerically.
        """
        cache = self.offload_cache
        if cache is None or not getattr(cache, "fused_group_moe", False):
            return False
        if cache.decode_target != "gpu" or self.layer_id in cache.cpu_layer_ids:
            return False
        if getattr(self.quant_method.kernel, "name", "") != "fused":
            return False
        if self.top_k != 8 or self.activation != "silu":
            return False
        if self.apply_router_weight_on_input or self.has_bias or self.interleaved:
            return False
        if self.alpha != 1.0 or self.beta != 0.0:
            return False
        if self.limit is not None and self.limit != float("inf"):
            return False
        if tuple(cache.bank_schema) != ("gate_up", "down"):
            return False
        if cache.pool_bank_views(self.layer_id)[0].dtype != torch.bfloat16:
            return False
        return self.layer_id not in cache.locked_hybrid

    def begin_decode_fused(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
        """Router + one ensure for all 8 routes, then split the copy plan in two.

        The copies run on a side stream; group 1's rows are ordered after group 0's
        event so the main stream can start group 0 without waiting for all 8.
        """
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        cache = self.offload_cache
        assert cache is not None
        cache.ensure_experts(self.layer_id, topk_ids)
        events = cache.begin_group_copies(self.layer_id, topk_ids)
        return topk_weights, topk_ids, events

    def finish_decode_fused(self, hidden_states, topk_weights, topk_ids, events):
        from freetoken.moe.fused_group import decode_groups

        cache = self.offload_cache
        assert cache is not None
        views = cache.pool_bank_views(self.layer_id)
        schema = cache.bank_schema
        return decode_groups(
            hidden_states,
            views[schema.index("gate_up")],
            views[schema.index("down")],
            topk_weights,
            topk_ids,
            events,
            cache,
            copy_gemv=cache.copy_gemv_plan(self.layer_id)
            if getattr(cache, "copy_gemv_active", False) else None,
        )

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        if cache.decode_target == "hybrid":
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
        cache.ensure_experts(self.layer_id, topk_ids)
        cache.copy_missing()
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None, "CPU MoE executor was not initialized"
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not (self.skips_inactive_slots or getattr(cache, "_zip_bf16_blob_mode", False))
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
        pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        cache.copy_missing()
        gpu_routed = self._expert_gemm(
            cache,
            hidden_states,
            gpu_w,
            gpu_slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    def forward_decode_overlapped(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_fn,
        prefetch_ev=None,
        post_h2d_hook=None,
        prefetch_shared_plan: bool = False,
    ) -> torch.Tensor:
        """P0 Full-Overlap Decode MoE (100% CUDA-Graph capturable, 100% lossless bit-exact!):

        Timeline (Main Stream || Side Copy Stream || CPU 40T):
          1. fused_topk + ensure_experts[_hybrid]
          2. Kick off Side Copy Stream (bank_split: gate_up -> E_gu -> down -> E_dn) IMMEDIATELY!
          3. Device-side split_hit_miss_routes(gpu_slots -> hit_slots, miss_slots) (~1.5 us)
          4. (Hybrid) Submit CPU 40T overflow misses in parallel!
             (Offload Full-Layer Lookahead) Optional ``post_h2d_hook()`` queues L+1 prefetch H2D right behind L!
          5. Main Stream (ZERO PCIe wait!): Shared Expert (GU+Gate+Down), then wait(prefetch_ev) if any,
             then ALL GPU Cache Hit Experts!
          6. Wait E_gu -> Miss gate_up + SiLU (overlapped with Copy down!)
          7. Wait E_dn -> Miss down + fold/accumulate into routed output!
          8. (Hybrid) Sync + add CPU overflow output!
        """
        cache = self.offload_cache
        if cache is None or cache.is_cpu_layer(self.layer_id):
            shared_fn()
            return self.forward(hidden_states=hidden_states, router_logits=router_logits)

        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        is_zip_bf16 = getattr(cache, "_zip_bf16_blob_mode", False)
        is_fp8 = (cache.quant_format == "fp8_block")
        force_0t = bool(getattr(get_global_ctx(), "_graph_force_offload_0t", False))
        is_hybrid = (cache.decode_target == "hybrid") and (not force_0t)

        # Fallback for raw BF16 hybrid/offload where kernel doesn't skip slot<0:
        # still overlap shared_fn() with side-stream H2D (+ CPU 40T in hybrid)!
        if not (is_zip_bf16 or is_fp8):
            if is_hybrid:
                if prefetch_shared_plan and prefetch_ev is not None:
                    cache.wait_copy_done(prefetch_ev)
                    prefetch_ev = None
                executor = cache.cpu_executor
                assert executor is not None
                clamp = not self.skips_inactive_slots
                gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(
                    self.layer_id, topk_ids, topk_weights, clamp=clamp
                )
                done = cache.copy_missing_async_q38(bank_split=False)
                pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)
                shared_fn()
                if prefetch_ev is not None:
                    cache.wait_copy_done(prefetch_ev)
                cache.wait_copy_done(done)
                gpu_routed = self._expert_gemm(
                    cache, hidden_states, gpu_w, gpu_slots,
                    views=cache.pool_bank_views(self.layer_id),
                    n=None, alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
                )
                if post_h2d_hook is not None:
                    post_h2d_hook()
                return executor.decode_sync(pending, add_to=gpu_routed)
            if prefetch_shared_plan and prefetch_ev is not None:
                cache.wait_copy_done(prefetch_ev)
                prefetch_ev = None
            cache.ensure_experts(self.layer_id, topk_ids)
            done = cache.copy_missing_async_q38(bank_split=False)
            if post_h2d_hook is not None:
                post_h2d_hook()
            shared_fn()
            if prefetch_ev is not None:
                cache.wait_copy_done(prefetch_ev)
            cache.wait_copy_done(done)
            return self._expert_gemm(
                cache, hidden_states, topk_weights, topk_ids,
                views=cache.pool_bank_views(self.layer_id),
                n=None, alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )

        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext, tc16_moe_enabled

        ext = load_zip_mega_ext()
        dev = hidden_states.device
        M_tok = int(hidden_states.shape[0])
        topk = int(topk_ids.shape[1])

        # Preallocated static hit/miss buffers keyed by (M_tok, topk) (100% CUDA-graph safe!)
        hm_map = getattr(cache, "_q38_hit_miss_map", None)
        if hm_map is None:
            hm_map = {}
            cache._q38_hit_miss_map = hm_map
        hm = hm_map.get((M_tok, topk))
        if hm is None:
            hm = (
                torch.empty((M_tok, topk), dtype=torch.int32, device=dev),
                torch.empty((M_tok, topk), dtype=torch.int32, device=dev),
            )
            hm_map[(M_tok, topk)] = hm
        hit_slots, miss_slots = hm

        pending = None
        if is_hybrid:
            if prefetch_shared_plan and prefetch_ev is not None:
                cache.wait_copy_done(prefetch_ev)
                prefetch_ev = None
            executor = cache.cpu_executor
            assert executor is not None
            gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(
                self.layer_id, topk_ids, topk_weights, clamp=False
            )
            # Fire PCIe H2D FIRST, then wake CPU IMMEDIATELY (before split_hit_miss) so CPU critical path starts 2 us earlier!
            done = cache.copy_missing_async_q38(bank_split=True)
            pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)
            ext.split_hit_miss_routes(gpu_slots, cache.evict_slots, cache.num_indices, hit_slots, miss_slots)
            if post_h2d_hook is not None:
                # Launch Layer L+1 prefetch immediately after L's ensure+H2D_true+CPU submit:
                # L's slots hold max LRU timestamp so prefetch(L+1) cannot evict them, predictor
                # (~24us) hides inside CPU_GEMV(L), and H2D_pref(L+1) gets the full Shared+Hit+Miss+CPU+Attn window!
                post_h2d_hook()
            shared_fn()
            if prefetch_ev is not None:
                # Guarantee prefetched slots (disjoint _pref_* buffers) landed before Hit_MoE reads them.
                cache.wait_copy_done(prefetch_ev)
        else:
            if prefetch_shared_plan and prefetch_ev is not None:
                # Legacy shared-plan path must fence before ensure_experts overwrites cache.evict_slots.
                cache.wait_copy_done(prefetch_ev)
                prefetch_ev = None
            # Prefetch uses dedicated _pref_* plan buffers disjoint from evict_slots/src_indices/num_indices,
            # so ensure_experts + back-to-back H2D_true + shared_fn() execute BEFORE waiting on prefetch_ev!
            cache.ensure_experts(self.layer_id, topk_ids)
            done = cache.copy_missing_async_q38(bank_split=True)
            ext.split_hit_miss_routes(topk_ids, cache.evict_slots, cache.num_indices, hit_slots, miss_slots)
            gpu_w = topk_weights
            if post_h2d_hook is not None:
                post_h2d_hook()
            # 1. Main Compute Stream: Shared Expert runs completely under H2D_pref tail / H2D_true!
            shared_fn()
            if prefetch_ev is not None:
                # Guarantee all prefetched expert slots have landed before Hit_MoE reads them.
                cache.wait_copy_done(prefetch_ev)

        views = cache.pool_bank_views(self.layer_id)
        if is_zip_bf16:
            gu_blobs, dn_blobs = views[0], views[1]
            H_dim = int(hidden_states.shape[1])
            is_q36 = (H_dim == 2048)
            I_dim = 512 if is_q36 else 640
            n_splits = 4 if is_q36 else 5
            if M_tok == 1:
                sc = getattr(cache, "_zip_bf16_dec_scratch", None)
                if sc is None or len(sc) < 3:
                    mid_buf = torch.empty((topk, I_dim), dtype=torch.bfloat16, device=dev)
                    out_buf = torch.empty((1, H_dim), dtype=torch.bfloat16, device=dev)
                    f32_tmp = torch.empty((n_splits, H_dim), dtype=torch.float32, device=dev)
                    sc = (mid_buf, out_buf, f32_tmp)
                    cache._zip_bf16_dec_scratch = sc
                mid_buf, out_buf, f32_tmp = sc
                x_1d = hidden_states.view(-1)
                w_1d = gpu_w.view(-1)
                hit_1d = hit_slots.view(-1)
                miss_1d = miss_slots.view(-1)
                gu_fn = ext.zip_bf16_blob_q36_moe_gu_silu if is_q36 else ext.zip_bf16_blob_moe_gu_silu
                dn_fn = ext.zip_bf16_blob_q36_moe_down_splitr4 if is_q36 else ext.zip_bf16_blob_moe_down_splitr5

                # 2. Main Stream: ALL GPU Cache Hit Experts under PCIe H2D!
                gu_fn(x_1d, hit_1d, gu_blobs, mid_buf)
                dn_fn(mid_buf, hit_1d, w_1d, dn_blobs, f32_tmp, out_buf.view(-1), False)

                # 3. Bank-Split Miss Experts: GU runs under Down H2D, then Down accumulates into out_buf!
                if isinstance(done, tuple):
                    cache.wait_copy_done(done[0])
                    gu_fn(x_1d, miss_1d, gu_blobs, mid_buf)
                    cache.wait_copy_done(done[1])
                    dn_fn(mid_buf, miss_1d, w_1d, dn_blobs, f32_tmp, out_buf.view(-1), True)
                else:
                    cache.wait_copy_done(done)
                    gu_fn(x_1d, miss_1d, gu_blobs, mid_buf)
                    dn_fn(mid_buf, miss_1d, w_1d, dn_blobs, f32_tmp, out_buf.view(-1), True)
                gpu_routed = out_buf
            elif tc16_moe_enabled() and M_tok <= 32 and (M_tok * topk) <= 512:
                from freetoken.kernel import moe_sum_reduce_triton

                map_cols = 16 if M_tok <= 16 else 32
                pack_fn = ext.pack_unique_slots_tc16 if map_cols == 16 else ext.pack_unique_slots_tc32
                tsc_map = getattr(cache, "_zip_bf16_ov_tc16_scratch", None)
                if tsc_map is None:
                    tsc_map = {}
                    cache._zip_bf16_ov_tc16_scratch = tsc_map
                tkey = (M_tok, topk, H_dim, I_dim)
                sc_tc = tsc_map.get(tkey)
                if sc_tc is None:
                    sc_tc = (
                        torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                        torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                        torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                        torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                        torch.empty((M_tok * topk, I_dim), dtype=torch.bfloat16, device=dev),
                        torch.empty((M_tok, topk, H_dim), dtype=torch.bfloat16, device=dev),
                        torch.empty((M_tok, H_dim), dtype=torch.bfloat16, device=dev),
                    )
                    tsc_map[tkey] = sc_tc
                u_hit, map_hit, u_miss, map_miss, ic2, ic3, out_buf = sc_tc
                ic3.zero_()
                x_c = hidden_states.contiguous()
                w_c = gpu_w.contiguous()

                # 2. Main Stream: deduplicate & run ALL GPU Cache Hit Experts on SM89 Tensor Cores under PCIe H2D!
                pack_fn(hit_slots, u_hit, map_hit)
                pack_fn(miss_slots, u_miss, map_miss)
                ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_hit, map_hit, ic2)
                ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_hit, map_hit, ic3)

                # 3. Bank-Split Miss Experts on SM89 Tensor Cores!
                if isinstance(done, tuple):
                    cache.wait_copy_done(done[0])
                    ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_miss, map_miss, ic2)
                    cache.wait_copy_done(done[1])
                    ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_miss, map_miss, ic3)
                else:
                    cache.wait_copy_done(done)
                    ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_miss, map_miss, ic2)
                    ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_miss, map_miss, ic3)
                moe_sum_reduce_triton(ic3, out_buf)
                gpu_routed = out_buf
            else:
                mid_m = torch.empty((M_tok, topk, I_dim), dtype=torch.bfloat16, device=dev)
                out_buf = torch.empty((M_tok, H_dim), dtype=torch.bfloat16, device=dev)
                f32_tmp = torch.empty((n_splits, H_dim), dtype=torch.float32, device=dev)
                gu_fn = ext.zip_bf16_blob_q36_moe_gu_silu if is_q36 else ext.zip_bf16_blob_moe_gu_silu
                dn_fn = ext.zip_bf16_blob_q36_moe_down_splitr4 if is_q36 else ext.zip_bf16_blob_moe_down_splitr5
                for t_idx in range(M_tok):
                    gu_fn(hidden_states[t_idx].contiguous(), hit_slots[t_idx], gu_blobs, mid_m[t_idx])
                    dn_fn(mid_m[t_idx], hit_slots[t_idx], gpu_w[t_idx], dn_blobs, f32_tmp, out_buf[t_idx], False)
                if isinstance(done, tuple):
                    cache.wait_copy_done(done[0])
                    for t_idx in range(M_tok):
                        gu_fn(hidden_states[t_idx].contiguous(), miss_slots[t_idx], gu_blobs, mid_m[t_idx])
                    cache.wait_copy_done(done[1])
                    for t_idx in range(M_tok):
                        dn_fn(mid_m[t_idx], miss_slots[t_idx], gpu_w[t_idx], dn_blobs, f32_tmp, out_buf[t_idx], True)
                else:
                    cache.wait_copy_done(done)
                    for t_idx in range(M_tok):
                        gu_fn(hidden_states[t_idx].contiguous(), miss_slots[t_idx], gu_blobs, mid_m[t_idx])
                        dn_fn(mid_m[t_idx], miss_slots[t_idx], gpu_w[t_idx], dn_blobs, f32_tmp, out_buf[t_idx], True)
                gpu_routed = out_buf
        else:
            # FP8 Block-Scale MoE: Hit-First + Bank-Split with exact reference-order reduction!
            from freetoken.kernel import moe_sum_reduce_triton
            from freetoken.kernel.triton.fp8_blockscale_moe import fp8_decode_down_into, fp8_decode_gu_act_into
            from freetoken.layers.quantization.moe.base import limit_or_inf
            from freetoken.moe.legacy_format import canonical_role

            t = {canonical_role(name): v for name, v in zip(cache.bank_schema, views)}
            gu, gu_s, dn, dn_s = t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"]
            two_i = gu.shape[1]
            inter = two_i // 2
            H = hidden_states.shape[1]
            dt = hidden_states.dtype
            alpha, limit = float(self.alpha), limit_or_inf(self)

            if (
                1 <= M_tok <= 32
                and (M_tok * topk) <= 512
                and (H % 128 == 0)
                and (inter % 128 == 0)
                and dt == torch.bfloat16
                and tc16_moe_enabled()
                and self.activation == "silu"
                and alpha == 1.0
                and limit == float("inf")
            ):
                map_cols = 16 if M_tok <= 16 else 32
                pack_fn = ext.pack_unique_slots_tc16 if map_cols == 16 else ext.pack_unique_slots_tc32
                ftc_map = getattr(cache, "_q38_fp8_tc16_scratch", None)
                if ftc_map is None:
                    ftc_map = {}
                    cache._q38_fp8_tc16_scratch = ftc_map
                fkey = (M_tok, topk, inter, H)
                fsc_tc = ftc_map.get(fkey)
                if fsc_tc is None:
                    fsc_tc = (
                        torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                        torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                        torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                        torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                        torch.empty((M_tok * topk, inter), device=dev, dtype=dt),
                        torch.empty((M_tok, topk, H), device=dev, dtype=dt),
                        torch.empty((M_tok, H), device=dev, dtype=dt),
                    )
                    ftc_map[fkey] = fsc_tc
                u_hit, map_hit, u_miss, map_miss, ic2, ic3, out_buf = fsc_tc
                ic3.zero_()
                x_c = hidden_states.contiguous()
                w_c = gpu_w.contiguous()

                # 2. Main Stream: deduplicate & run ALL GPU Cache Hit Experts on SM89 Tensor Cores under PCIe H2D!
                pack_fn(hit_slots, u_hit, map_hit)
                pack_fn(miss_slots, u_miss, map_miss)
                ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_hit, map_hit, ic2)
                ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_hit, map_hit, ic3)

                # 3. Bank-Split Miss Experts on SM89 Tensor Cores!
                if isinstance(done, tuple):
                    cache.wait_copy_done(done[0])
                    ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_miss, map_miss, ic2)
                    cache.wait_copy_done(done[1])
                    ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_miss, map_miss, ic3)
                else:
                    cache.wait_copy_done(done)
                    ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_miss, map_miss, ic2)
                    ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_miss, map_miss, ic3)
                moe_sum_reduce_triton(ic3, out_buf)
                gpu_routed = out_buf
            else:
                fsc_map = getattr(cache, "_q38_fp8_dec_scratch_map", None)
                if fsc_map is None:
                    fsc_map = {}
                    cache._q38_fp8_dec_scratch_map = fsc_map
                fkey = (M_tok, topk, two_i, H)
                fsc = fsc_map.get(fkey)
                if fsc is None:
                    fsc = (
                        torch.empty((M_tok, topk, two_i), device=dev, dtype=dt),
                        torch.empty((M_tok * topk, inter), device=dev, dtype=dt),
                        torch.empty((M_tok, topk, H), device=dev, dtype=dt),
                        torch.empty((M_tok, H), device=dev, dtype=dt),
                    )
                    fsc_map[fkey] = fsc
                ic1, ic2, ic3, out_buf = fsc

                # 2. Main Stream: ALL GPU Cache Hit Experts under PCIe H2D!
                fp8_decode_gu_act_into(
                    hidden_states, gu, gu_s, ic1, ic2, gpu_w, hit_slots,
                    zero_inactive=True, activation=self.activation, act_alpha=alpha, act_limit=limit,
                )
                fp8_decode_down_into(ic2, dn, dn_s, ic3, gpu_w, hit_slots, zero_inactive=True)

                # 3. Bank-Split Miss Experts: fill miss routes into ic1/ic3 without touching hits!
                if isinstance(done, tuple):
                    cache.wait_copy_done(done[0])
                    fp8_decode_gu_act_into(
                        hidden_states, gu, gu_s, ic1, ic2, gpu_w, miss_slots,
                        zero_inactive=False, activation=self.activation, act_alpha=alpha, act_limit=limit,
                    )
                    cache.wait_copy_done(done[1])
                    fp8_decode_down_into(ic2, dn, dn_s, ic3, gpu_w, miss_slots, zero_inactive=False)
                else:
                    cache.wait_copy_done(done)
                    fp8_decode_gu_act_into(
                        hidden_states, gu, gu_s, ic1, ic2, gpu_w, miss_slots,
                        zero_inactive=False, activation=self.activation, act_alpha=alpha, act_limit=limit,
                    )
                    fp8_decode_down_into(ic2, dn, dn_s, ic3, gpu_w, miss_slots, zero_inactive=False)

                moe_sum_reduce_triton(ic3, out_buf)
                gpu_routed = out_buf

        if is_hybrid:
            return cache.cpu_executor.decode_sync(pending, add_to=gpu_routed)
        return gpu_routed

    def can_pingpong_routed(self, m_sub: int) -> bool:
        """True when this layer supports pure-GPU 0T dual-microbatch Ping-Pong (ZipBF16 / FP8 TC16/32)."""
        cache = self.offload_cache
        if cache is None or cache.decode_target == "hybrid" or cache.is_cpu_layer(self.layer_id):
            return False
        if not (getattr(cache, "_zip_bf16_blob_mode", False) or cache.quant_format == "fp8_block"):
            return False
        if m_sub < 2 or m_sub > 32 or (m_sub * self.top_k) > 512:
            return False
        from freetoken.models.qwen4_exp.zip_mega_q38 import tc16_moe_enabled

        return bool(tc16_moe_enabled() and self.activation == "silu" and float(self.alpha) == 1.0)

    def begin_pingpong_routed(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        mb_slot: int,
    ):
        """Phase 1 of M3-c Ping-Pong: true router top-k + LRU ensure + async bank-split H2D into ``mb_slot``."""
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

        cache = self.offload_cache
        assert cache is not None
        ext = load_zip_mega_ext()
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        dev = hidden_states.device
        M_tok = int(hidden_states.shape[0])
        topk = int(topk_ids.shape[1])
        slot = int(mb_slot) & 1

        hm_map = getattr(cache, "_pp_hit_miss_map", None)
        if hm_map is None:
            hm_map = {}
            cache._pp_hit_miss_map = hm_map
        hm = hm_map.get((M_tok, topk, slot))
        if hm is None:
            hm = (
                torch.empty((M_tok, topk), dtype=torch.int32, device=dev),
                torch.empty((M_tok, topk), dtype=torch.int32, device=dev),
            )
            hm_map[(M_tok, topk, slot)] = hm
        hit_slots, miss_slots = hm

        cache.ensure_experts(self.layer_id, topk_ids, plan_slot=slot)
        done = cache.copy_missing_async_q38(bank_split=True, plan_slot=slot)
        ev_slots = cache.evict_slots if slot == 0 else cache._pp_evict_slots
        num_idx = cache.num_indices if slot == 0 else cache._pp_num_indices
        ext.split_hit_miss_routes(topk_ids, ev_slots, num_idx, hit_slots, miss_slots)
        return (hidden_states, topk_weights, hit_slots, miss_slots, done, slot)

    def run_pingpong_hits(self, state):
        """Phase 2 of M3-c Ping-Pong: compute all resident Hit experts for ``mb_slot`` under in-flight H2D."""
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

        hidden_states, gpu_w, hit_slots, miss_slots, done, slot = state
        cache = self.offload_cache
        assert cache is not None
        ext = load_zip_mega_ext()
        dev = hidden_states.device
        M_tok = int(hidden_states.shape[0])
        topk = int(hit_slots.shape[1])
        map_cols = 16 if M_tok <= 16 else 32
        pack_fn = ext.pack_unique_slots_tc16 if map_cols == 16 else ext.pack_unique_slots_tc32
        views = cache.pool_bank_views(self.layer_id)
        x_c = hidden_states.contiguous()
        w_c = gpu_w.contiguous()

        if getattr(cache, "_zip_bf16_blob_mode", False):
            gu_blobs, dn_blobs = views[0], views[1]
            H_dim = int(hidden_states.shape[1])
            I_dim = 512 if H_dim == 2048 else 640
            tsc_map = getattr(cache, "_pp_zip_bf16_tc16_scratch", None)
            if tsc_map is None:
                tsc_map = {}
                cache._pp_zip_bf16_tc16_scratch = tsc_map
            tkey = (M_tok, topk, H_dim, I_dim, slot)
            sc_tc = tsc_map.get(tkey)
            if sc_tc is None:
                sc_tc = (
                    torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                    torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                    torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                    torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                    torch.empty((M_tok * topk, I_dim), dtype=torch.bfloat16, device=dev),
                    torch.empty((M_tok, topk, H_dim), dtype=torch.bfloat16, device=dev),
                    torch.empty((M_tok, H_dim), dtype=torch.bfloat16, device=dev),
                )
                tsc_map[tkey] = sc_tc
            u_hit, map_hit, u_miss, map_miss, ic2, ic3, out_buf = sc_tc
            ic3.zero_()
            pack_fn(hit_slots, u_hit, map_hit)
            pack_fn(miss_slots, u_miss, map_miss)
            ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_hit, map_hit, ic2)
            ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_hit, map_hit, ic3)
            return ("zip_bf16", x_c, w_c, gu_blobs, dn_blobs, u_miss, map_miss, ic2, ic3, out_buf, done)

        from freetoken.moe.legacy_format import canonical_role

        t = {canonical_role(name): v for name, v in zip(cache.bank_schema, views)}
        gu, gu_s, dn, dn_s = t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"]
        inter = gu.shape[1] // 2
        H = hidden_states.shape[1]
        dt = hidden_states.dtype
        ftc_map = getattr(cache, "_pp_fp8_tc16_scratch", None)
        if ftc_map is None:
            ftc_map = {}
            cache._pp_fp8_tc16_scratch = ftc_map
        fkey = (M_tok, topk, inter, H, slot)
        fsc_tc = ftc_map.get(fkey)
        if fsc_tc is None:
            fsc_tc = (
                torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                torch.empty((M_tok * topk,), dtype=torch.int32, device=dev),
                torch.empty((M_tok * topk, map_cols), dtype=torch.int16, device=dev),
                torch.empty((M_tok * topk, inter), device=dev, dtype=dt),
                torch.empty((M_tok, topk, H), device=dev, dtype=dt),
                torch.empty((M_tok, H), device=dev, dtype=dt),
            )
            ftc_map[fkey] = fsc_tc
        u_hit, map_hit, u_miss, map_miss, ic2, ic3, out_buf = fsc_tc
        ic3.zero_()
        pack_fn(hit_slots, u_hit, map_hit)
        pack_fn(miss_slots, u_miss, map_miss)
        ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_hit, map_hit, ic2)
        ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_hit, map_hit, ic3)
        return ("fp8", x_c, w_c, gu, gu_s, dn, dn_s, u_miss, map_miss, ic2, ic3, out_buf, done)

    def finish_pingpong_misses(self, hit_ctx) -> torch.Tensor:
        """Phase 3 of M3-c Ping-Pong: wait bank-split events, run Miss GU + Miss Down, reduce."""
        from freetoken.kernel import moe_sum_reduce_triton
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

        cache = self.offload_cache
        assert cache is not None
        ext = load_zip_mega_ext()
        if hit_ctx[0] == "zip_bf16":
            _, x_c, w_c, gu_blobs, dn_blobs, u_miss, map_miss, ic2, ic3, out_buf, done = hit_ctx
            if isinstance(done, tuple):
                cache.wait_copy_done(done[0])
                ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_miss, map_miss, ic2)
                cache.wait_copy_done(done[1])
                ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_miss, map_miss, ic3)
            else:
                cache.wait_copy_done(done)
                ext.zip_bf16_tc16_moe_gu_silu(x_c, gu_blobs, u_miss, map_miss, ic2)
                ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, w_c, u_miss, map_miss, ic3)
            moe_sum_reduce_triton(ic3, out_buf)
            return out_buf

        _, x_c, w_c, gu, gu_s, dn, dn_s, u_miss, map_miss, ic2, ic3, out_buf, done = hit_ctx
        if isinstance(done, tuple):
            cache.wait_copy_done(done[0])
            ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_miss, map_miss, ic2)
            cache.wait_copy_done(done[1])
            ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_miss, map_miss, ic3)
        else:
            cache.wait_copy_done(done)
            ext.fp8_tc16_moe_gu_silu(x_c, gu, gu_s, u_miss, map_miss, ic2)
            ext.fp8_tc16_moe_down(ic2, dn, dn_s, w_c, u_miss, map_miss, ic3)
        moe_sum_reduce_triton(ic3, out_buf)
        return out_buf

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: stream whole layers -- double-buffered behind the
        previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In both, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        pinned = getattr(cache, "_pinned_layer_first_views", None)
        if pinned is not None and pinned[0] == self.layer_id:
            return self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=pinned[1],
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )

        # Agent-Aware 2-Tier Sparse Delta Prefill (zero env vars under ZIPINFER_MODE=auto):
        #   - Tier 4B (T <= 16): Cache-preserving on-demand fetch + TC16 MoE (zero LRU wipe, 4-15x faster!)
        #   - Tier 4C (17 <= T <= num_experts): Active-only + Hit-D2D sparse buffer-0 fetch (0 dead experts!)
        T_pf = int(hidden_states.shape[0])
        from freetoken.zip_config import moe_agent_sparse_prefill_enabled

        if (
            moe_agent_sparse_prefill_enabled()
            and not cache.is_cpu_layer(self.layer_id)
            and self.layer_id not in cache._unpinned_layers
            and cache.device.type == "cuda"
        ):
            if (
                1 <= T_pf <= 16
                and (T_pf * self.top_k) <= min(cache.pool_sizes)
                and (T_pf * self.top_k) <= int(cache.evict_slots.shape[0])
            ):
                if (
                    cache.decode_target == "hybrid"
                    and cache.cpu_executor is not None
                    and T_pf <= int(cache.cpu_executor.max_tokens)
                ):
                    return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
                cache.ensure_experts(self.layer_id, topk_ids)
                cache.copy_missing()
                return self._expert_gemm(
                    cache,
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    views=cache.pool_bank_views(self.layer_id),
                    n=None,
                    alphas=cache.alphas_for_slots(self.layer_id),
                    is_prefill=False,
                )
            is_3way_fmt = bool(
                getattr(cache, "_zip_bf16_blob_mode", False) or cache.quant_format == "fp8_block"
            )
            if (
                17 <= T_pf <= 4096
                and cache.decode_target == "hybrid"
                and cache.cpu_executor is not None
                and T_pf <= int(cache.cpu_executor.max_tokens)
                and is_3way_fmt
            ):
                plan = cache.plan_and_materialize_hybrid_active_prefill_layer(
                    self.layer_id, hidden_states, topk_weights, topk_ids
                )
                if plan is not None:
                    views, gpu_ids, pending = plan
                    cache._active_prefill_has_masked_routes = (pending is not None)
                    try:
                        gpu_out = self._expert_gemm(
                            cache,
                            hidden_states,
                            topk_weights,
                            gpu_ids,
                            views=views,
                            n=self.num_experts,
                            alphas=cache.alphas_for_layer(self.layer_id),
                            is_prefill=True,
                        )
                    finally:
                        cache._active_prefill_has_masked_routes = False
                        cache.release_prefill_layer(self.layer_id)
                    if pending is not None:
                        return cache.cpu_executor.decode_sync(pending, add_to=gpu_out)
                    return gpu_out
            if 17 <= T_pf <= int(self.num_experts * 1.5) and is_3way_fmt:
                views = cache.materialize_active_prefill_layer(self.layer_id, topk_ids)
                if views is not None:
                    try:
                        out = self._expert_gemm(
                            cache,
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            views=views,
                            n=self.num_experts,
                            alphas=cache.alphas_for_layer(self.layer_id),
                            is_prefill=True,
                        )
                    finally:
                        cache.release_prefill_layer(self.layer_id)
                    return out

        if cache.prefill_overlap:
            views = self._wait_prefill_overlap(cache)
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=views,
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
            cache.release_prefill_layer(self.layer_id)
            return out
        cache.materialize_layer(self.layer_id)
        cache.copy_missing()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.stage_views(self.layer_id, 0),
            n=self.num_experts,
            alphas=cache.alphas_for_layer(self.layer_id),
            is_prefill=True,
        )
        cache.release_prefill_layer(self.layer_id)
        return out

    def _wait_prefill_overlap(self, cache: OffloadMoeCache) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        if self.layer_id == 0:
            cache.begin_prefill()
        cache.prefetch_prefill_layer(self.layer_id)
        cache.prefetch_prefill_layer(self.layer_id + 1)
        return cache.wait_prefill_layer(self.layer_id)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        if getattr(cache, "_zip_bf16_blob_mode", False):
            from freetoken.moe.zip_bf16_moe_q38 import run_zip_bf16_blob_decode, run_zip_bf16_blob_prefill
            if is_prefill:
                return run_zip_bf16_blob_prefill(
                    cache, hidden_states, topk_weights, topk_ids, views[0], views[1],
                    num_experts=n or self.num_experts,
                )
            return run_zip_bf16_blob_decode(
                cache, hidden_states, topk_weights, topk_ids, views[0], views[1],
            )
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids, n=n, alphas=alphas,
        )
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, view, layer=self, is_prefill=is_prefill
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy.

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    return layer_cls(**kwargs)
