"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract (frozen): ``forward(R [T, hc*hidden], batch) -> R' [T, hc*hidden]`` with an
immediate combine::

    R  = R + ple(R, batch)                 # zero-based layer 1 only
    x, s = attn_hc.mix(R); y = (GDN | QSA)(x); R = attn_hc.combine(R, y, s)
    x, s = mlp_hc.mix(R);  y = MoE(x);        R = mlp_hc.combine(R, y, s)
"""

from __future__ import annotations

import copy
import os
from typing import TYPE_CHECKING, List

import torch
from freetoken.core import get_global_ctx
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.models.blocks import BaseLLMModel
from freetoken.utils import nvtx_annotate
from freetoken.zip_config import zipinfer_active

from .attention import Qwen4ExpAttention
from .config import PLE_NGRAM_STATE
from .hc import GatedResidual, GroupedPlusOneRMSNorm
from .moe import Qwen4ExpMoE
from .ple import PLELayer
from freetoken.models.blocks import embed_input_ids
from freetoken.models.qwen3_vl.vision import Qwen3VLVisionModel, QwenVLVisionMixin

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from freetoken.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
    )


class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self._layer_id = layer_id
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(config, layer_id, f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4ExpMoE(config, layer_id, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple") if layer_id in config.qwen4_args.ple_layer_ids else None
        )

    def _predict_router_logits(self, hidden: torch.Tensor, *, fast_pred: bool = False) -> torch.Tensor:
        """Predict this layer's MoE router logits from residual state ``hidden`` (for M3-b lookahead)."""
        mhc = self.mlp_hyper_connection
        if fast_pred:
            rn = mhc.hc_norm.forward(hidden)
            x_pred = rn.view(hidden.shape[0], mhc.hc_count, mhc.hidden_size).mean(dim=1)
        else:
            x_pred, _ = mhc.mix(hidden)
        return self.mlp.gate.forward(x_pred)

    def _forward_impl(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        *,
        attn_rn: torch.Tensor | None = None,
        next_norm: GroupedPlusOneRMSNorm | None = None,
        use_fusion: bool = True,
        prefetch_ev=None,
        lookahead_plan=None,
        next_layer: Qwen4ExpDecoderLayer | None = None,
        next_lookahead_plan=None,
        out_next_pref: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.ple is not None:
            hidden = hidden + self.ple.forward(hidden, batch)
            attn_rn = None

        cache = getattr(self.mlp.experts, "offload_cache", None)
        if (
            lookahead_plan is not None
            and cache is not None
            and not cache.is_cpu_layer(self._layer_id)
            and (lookahead_plan.mode == "half" or (lookahead_plan.mode == "full" and prefetch_ev is None))
            and lookahead_plan.max_fetch > 0
        ):
            pred_logits = self._predict_router_logits(hidden, fast_pred=lookahead_plan.fast_pred)
            pred_ids = torch.topk(pred_logits, k=lookahead_plan.k_pref, dim=-1).indices.to(torch.int32)
            cache.prefetch_experts_capped(
                self._layer_id, pred_ids, lookahead_plan.max_fetch, plan_slot=self._layer_id & 1
            )
            prefetch_ev = cache.copy_prefetch_async(self._layer_id, plan_slot=self._layer_id & 1)

        if attn_rn is not None:
            block_input, inject = self.attn_hyper_connection.mix_from_normed(attn_rn)
        else:
            block_input, inject = self.attn_hyper_connection.mix(hidden)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        if use_fusion:
            hidden, mlp_rn = self.attn_hyper_connection.combine_and_rmsnorm(
                hidden, block_output, inject, self.mlp_hyper_connection.hc_norm
            )
            block_input, inject = self.mlp_hyper_connection.mix_from_normed(mlp_rn)
        else:
            hidden = self.attn_hyper_connection.combine(hidden, block_output, inject)
            block_input, inject = self.mlp_hyper_connection.mix(hidden)

        post_h2d_hook = None
        if (
            next_layer is not None
            and next_lookahead_plan is not None
            and next_lookahead_plan.mode == "full"
            and next_lookahead_plan.max_fetch > 0
            and cache is not None
            and not cache.is_cpu_layer(next_layer._layer_id)
            and out_next_pref is not None
        ):
            r_post_attn = hidden
            nxt_lid = next_layer._layer_id

            def _post_h2d_full():
                p_logits = next_layer._predict_router_logits(r_post_attn, fast_pred=next_lookahead_plan.fast_pred)
                p_ids = torch.topk(p_logits, k=next_lookahead_plan.k_pref, dim=-1).indices.to(torch.int32)
                cache.prefetch_experts_capped(
                    nxt_lid, p_ids, next_lookahead_plan.max_fetch, plan_slot=nxt_lid & 1
                )
                out_next_pref[0] = cache.copy_prefetch_async(nxt_lid, plan_slot=nxt_lid & 1)

            post_h2d_hook = _post_h2d_full

        if prefetch_ev is not None or post_h2d_hook is not None:
            mlp_output = self.mlp.forward(block_input, prefetch_ev=prefetch_ev, post_h2d_hook=post_h2d_hook)
        else:
            mlp_output = self.mlp.forward(block_input)
        if use_fusion and next_norm is not None:
            return self.mlp_hyper_connection.combine_and_rmsnorm(hidden, mlp_output, inject, next_norm)
        return self.mlp_hyper_connection.combine(hidden, mlp_output, inject), None

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, hidden: torch.Tensor, batch: Batch) -> torch.Tensor:
        return self._forward_impl(
            hidden, batch, use_fusion=hidden.is_cuda and zipinfer_active()
        )[0]

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward_fused(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        *,
        attn_rn: torch.Tensor | None = None,
        next_norm: GroupedPlusOneRMSNorm | None = None,
        prefetch_ev=None,
        lookahead_plan=None,
        next_layer: Qwen4ExpDecoderLayer | None = None,
        next_lookahead_plan=None,
        out_next_pref: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one decoder layer with fused combine+RMSNorm, optionally reusing ``attn_rn``
        from the previous layer and pre-normalizing for ``next_norm``."""
        return self._forward_impl(
            hidden,
            batch,
            attn_rn=attn_rn,
            next_norm=next_norm,
            use_fusion=True,
            prefetch_ev=prefetch_ev,
            lookahead_plan=lookahead_plan,
            next_layer=next_layer,
            next_lookahead_plan=next_lookahead_plan,
            out_next_pref=out_next_pref,
        )


def _can_use_fused_layer(layer: Qwen4ExpDecoderLayer, hidden: torch.Tensor, batch: Batch) -> bool:
    """True unless ``layer.forward`` was patched for an active decode megakernel or custom hook."""
    fn = getattr(layer.forward, "__func__", None)
    if fn is Qwen4ExpDecoderLayer.forward:
        return True
    # zip_mega_q38 hooks layer.forward strictly for T==1 decode and delegates all other calls to orig_forward.
    if fn is not None and fn.__name__ in ("_gdn_layer_forward", "_qsa_layer_forward"):
        return hidden.shape[0] != 1 or getattr(batch, "phase", None) != "decode"
    return False


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in range(config.num_layers)
            ]
        )
        self._hidden_size = int(config.hidden_size)
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer")
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(layer.ple for layer in self.layers.op_list if layer.ple is not None)

    @property
    def ple_layers(self) -> List[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def _should_use_pingpong_0t(self, hidden: torch.Tensor, batch: Batch, ctx) -> bool:
        """Gate for M3-c pure-GPU 0T dual-microbatch Ping-Pong (B >= 4, even B, decode)."""
        if not hidden.is_cuda or getattr(batch, "phase", None) != "decode":
            return False
        if int(getattr(batch, "rows_per_req", 1) or 1) != 1:
            return False
        B = int(hidden.shape[0])
        if B < 4 or (B & 1) != 0 or B > 64:
            return False
        pp_env = os.getenv("FREETOKEN_OFFLOAD_PINGPONG", "auto").strip().lower()
        if pp_env in ("0", "off", "false", "none", "disabled"):
            return False
        if not zipinfer_active() and pp_env not in ("1", "on", "true", "force"):
            return False
        layers = self.layers.op_list
        if not layers:
            return False
        cache = getattr(layers[0].mlp.experts, "offload_cache", None)
        if cache is None or cache.decode_target == "hybrid":
            return False
        m_sub = B // 2
        if not all(
            hasattr(l.mlp.experts, "can_pingpong_routed") and l.mlp.experts.can_pingpong_routed(m_sub)
            for l in layers
        ):
            return False
        if getattr(batch, "attn_metadata", None) is None:
            return False
        # GraphRunner sets explicit _graph_pingpong_override during capture of normal vs PP graphs.
        pp_ov = getattr(ctx, "_graph_pingpong_override", None)
        if pp_ov is not None:
            return bool(pp_ov)
        if pp_env in ("1", "on", "true", "force"):
            return True
        total_e = max(1, int(cache.num_layers) * int(cache.num_experts))
        f_live = float(cache.active_slots) / float(total_e)
        return f_live < 0.20

    @staticmethod
    def _slice_decode_batch(batch: Batch, b0: int, b1: int, fla_full, qsa_md_full):
        """Build a 100% static-slice decode sub-batch for microbatch [b0:b1] (CUDA-Graph safe)."""
        from freetoken.attention.linear import FLAMetadata
        from freetoken.attention.qsa_sparse import QSASparseMetadata

        T_sub = b1 - b0
        sub = copy.copy(batch)
        reqs_src = getattr(batch, "padded_reqs", None) or batch.reqs
        sub.reqs = reqs_src[b0:b1]
        sub.padded_reqs = reqs_src[b0:b1]
        sub.input_ids = batch.input_ids[b0:b1]
        sub.positions = batch.positions[b0:b1]
        sub.mrope_positions = batch.mrope_positions[:, b0:b1] if batch.mrope_positions is not None else None
        sub.out_loc = batch.out_loc[b0:b1] if batch.out_loc is not None else None
        if fla_full is not None:
            sub.fla_metadata = FLAMetadata(
                cu_seqlens=fla_full.cu_seqlens[: T_sub + 1],
                cache_indices=fla_full.cache_indices[b0:b1],
            )
        if qsa_md_full is not None and isinstance(qsa_md_full, QSASparseMetadata):
            sub.attn_metadata = QSASparseMetadata(
                is_decode=True,
                last_indices=qsa_md_full.last_indices[b0:b1],
                qo_indptr_cpu=qsa_md_full.qo_indptr_cpu[: T_sub + 1],
                kv_len_cpu=qsa_md_full.kv_len_cpu[b0:b1],
                block_table=qsa_md_full.block_table[b0:b1],
                seq_lens=qsa_md_full.seq_lens[b0:b1],
                ring_slots=qsa_md_full.ring_slots[b0:b1],
                token_to_req=qsa_md_full.token_to_req[:T_sub],
                cu_seqlens=qsa_md_full.cu_seqlens[: T_sub + 1],
            )
        return sub

    def _forward_pingpong_0t(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        ctx,
        *,
        wanted,
        features,
        fuse_final_mixer: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """M3-c Dual-Microbatch Ping-Pong (MB0/MB1) for pure-GPU 0T decode (B >= 4, even B).

        Overlaps H2D(L, MB0) with Attn/GDN(L, MB1) + Shared(L, MB0) + Hit(L, MB0) + Miss(L-1, MB1),
        and H2D(L, MB1) with Miss(L, MB0) + Shared(L, MB1) + Hit(L, MB1) + Attn/GDN(L+1, MB0),
        using 100% true router decisions (zero speculation, zero accuracy drift, CUDA-graph safe).
        """
        from freetoken.attention.linear import build_fla_metadata
        from freetoken.attention.qsa_sparse import QSASparseMetadata

        layers = self.layers.op_list
        num_layers = len(layers)
        fhc = self.hyper_connection_mixer
        B = int(hidden.shape[0])
        B0 = B // 2

        # Signal GraphRunner that Ping-Pong actually executed during capture warmup.
        ctx._graph_pingpong_used = True

        # Ensure full-batch GDN & QSA decode metadata are materialized before slicing.
        fla_full = batch.fla_metadata
        if fla_full is None and getattr(ctx, "linear_state_pool", None) is not None:
            fla_full = build_fla_metadata(batch, hidden.device, ctx.linear_state_pool)
            batch.fla_metadata = fla_full
        qsa_md_full = getattr(batch, "attn_metadata", None)
        if isinstance(qsa_md_full, QSASparseMetadata) and qsa_md_full.block_table is None:
            ctx.attn_backend._snapshot_decode(qsa_md_full, batch)

        sub0 = self._slice_decode_batch(batch, 0, B0, fla_full, qsa_md_full)
        sub1 = self._slice_decode_batch(batch, B0, B, fla_full, qsa_md_full)

        # Handle any leading PLE layer (layer 1 on Qwen3.8; none on Qwen4) on full hidden before splitting.
        start_l = 0
        for idx, lyr in enumerate(layers):
            if lyr.ple is not None:
                start_l = idx
        next_rn: torch.Tensor | None = None
        if start_l > 0:
            for i in range(start_l):
                lyr = layers[i]
                nxt_n = layers[i + 1].attn_hyper_connection.hc_norm if layers[i + 1].ple is None else None
                hidden, next_rn = lyr.forward_fused(hidden, batch, attn_rn=next_rn, next_norm=nxt_n)
                if i in wanted:
                    features.layer_output(i, hidden, num_streams=self.hc_count)
            if layers[start_l].ple is not None:
                hidden = hidden + layers[start_l].ple.forward(hidden, batch)
                next_rn = None

        R0 = hidden[:B0].contiguous()
        R1 = hidden[B0:].contiguous()
        rn0 = next_rn[:B0].contiguous() if next_rn is not None else None
        rn1 = next_rn[B0:].contiguous() if next_rn is not None else None

        def _run_attn_and_mlp_pre(layer: Qwen4ExpDecoderLayer, R: torch.Tensor, rn_in: torch.Tensor | None, sub_b):
            prev_b = ctx._batch
            ctx._batch = sub_b
            try:
                if rn_in is not None:
                    x_attn, s_attn = layer.attn_hyper_connection.mix_from_normed(rn_in)
                else:
                    x_attn, s_attn = layer.attn_hyper_connection.mix(R)
                if layer._is_linear:
                    y_attn = layer.linear_attn.forward(x_attn)
                else:
                    y_attn = layer.self_attn.forward(x_attn, sub_b)
                R_mid, mlp_rn = layer.attn_hyper_connection.combine_and_rmsnorm(
                    R, y_attn, s_attn, layer.mlp_hyper_connection.hc_norm
                )
                x_mlp, s_mlp = layer.mlp_hyper_connection.mix_from_normed(mlp_rn)
                rtr = layer.mlp.gate.forward(x_mlp)
                return R_mid, x_mlp, s_mlp, rtr
            finally:
                ctx._batch = prev_b

        def _run_shared(layer: Qwen4ExpDecoderLayer, x_mlp: torch.Tensor):
            sh = layer.mlp.shared_expert.forward(x_mlp)
            gt = shared_gate_sigmoid(x_mlp, layer.mlp.shared_expert_gate.weight.view(-1))
            return sh, gt

        def _finish_combine(layer: Qwen4ExpDecoderLayer, R_mid, s_mlp, routed, sh, gt, nxt_norm):
            mlp_out = shared_gate_mul_add(routed, sh, gt).view(R_mid.shape[0], -1)
            if nxt_norm is not None:
                return layer.mlp_hyper_connection.combine_and_rmsnorm(R_mid, mlp_out, s_mlp, nxt_norm)
            return layer.mlp_hyper_connection.combine(R_mid, mlp_out, s_mlp), None

        # Prologue: launch Layer start_l MB0 Attn + H2D(start_l, MB0) + Shared/Hit(start_l, MB0).
        first_layer = layers[start_l]
        R0_mid, x0, s0, rtr0 = _run_attn_and_mlp_pre(first_layer, R0, rn0, sub0)
        st0 = first_layer.mlp.experts.begin_pingpong_routed(x0, rtr0, mb_slot=0)
        sh0, gt0 = _run_shared(first_layer, x0)
        hctx0 = first_layer.mlp.experts.run_pingpong_hits(st0)

        for i in range(start_l, num_layers):
            layer = layers[i]
            if i + 1 < num_layers:
                next_norm = layers[i + 1].attn_hyper_connection.hc_norm
            elif fuse_final_mixer:
                next_norm = fhc.hc_norm
            else:
                next_norm = None

            # 1. Attn/GDN(i, MB1) runs overlapped with H2D(i, MB0).
            R1_mid, x1, s1, rtr1 = _run_attn_and_mlp_pre(layer, R1, rn1, sub1)
            # 2. Enqueue H2D(i, MB1) back-to-back after H2D(i, MB0) on _decode_copy_stream.
            st1 = layer.mlp.experts.begin_pingpong_routed(x1, rtr1, mb_slot=1)
            # 3. Finish Miss(i, MB0) & Combine(i, MB0) under H2D(i, MB1); also fences E_dn(i, MB0)
            #    so any Layer-i expert shared by MB0 & MB1 is 100% resident before Hit(i, MB1).
            routed0 = layer.mlp.experts.finish_pingpong_misses(hctx0)
            R0, rn0 = _finish_combine(layer, R0_mid, s0, routed0, sh0, gt0, next_norm)
            # 4. Shared(i, MB1) + Hit(i, MB1) under H2D(i, MB1).
            sh1, gt1 = _run_shared(layer, x1)
            hctx1 = layer.mlp.experts.run_pingpong_hits(st1)

            if i + 1 < num_layers:
                nxt = layers[i + 1]
                # 5. Attn/GDN(i+1, MB0) runs overlapped with H2D(i, MB1).
                R0_mid, x0, s0, rtr0 = _run_attn_and_mlp_pre(nxt, R0, rn0, sub0)
                # 6. Enqueue H2D(i+1, MB0) back-to-back after H2D(i, MB1).
                st0 = nxt.mlp.experts.begin_pingpong_routed(x0, rtr0, mb_slot=0)

            # 7. Finish Miss(i, MB1) & Combine(i, MB1) under H2D(i+1, MB0).
            routed1 = layer.mlp.experts.finish_pingpong_misses(hctx1)
            R1, rn1 = _finish_combine(layer, R1_mid, s1, routed1, sh1, gt1, next_norm)

            if i in wanted:
                features.layer_output(i, torch.cat([R0, R1], dim=0), num_streams=self.hc_count)

            if i + 1 < num_layers:
                # 8. Shared(i+1, MB0) + Hit(i+1, MB0) under H2D(i+1, MB0).
                sh0, gt0 = _run_shared(nxt, x0)
                hctx0 = nxt.mlp.experts.run_pingpong_hits(st0)

        out_hidden = torch.cat([R0, R1], dim=0)
        out_rn = torch.cat([rn0, rn1], dim=0) if (rn0 is not None and rn1 is not None) else None
        return out_hidden, out_rn

    def forward(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        hidden = hidden.repeat(1, self.hc_count)
        meta = None
        if self._ple:
            from .ple import build_ple_metadata, commit_ngram_context

            meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
            for ple in self._ple:  # gather the pinned-host PLE rows while the early layers run
                ple.start_prefetch(batch, meta)
        features = batch.features
        wanted = features.wanted_layers if features is not None else ()
        use_gr_fusion = hidden.is_cuda and zipinfer_active()
        layers = self.layers.op_list
        num_layers = len(layers)
        fhc = self.hyper_connection_mixer
        fhc_patched = getattr(fhc.mix, "__func__", None) is not GatedResidual.mix
        fuse_final_mixer = use_gr_fusion and not (fhc_patched and hidden.shape[0] == 1)
        ctx = get_global_ctx()

        next_rn: torch.Tensor | None = None
        if self._should_use_pingpong_0t(hidden, batch, ctx):
            hidden, next_rn = self._forward_pingpong_0t(
                hidden, batch, ctx, wanted=wanted, features=features, fuse_final_mixer=fuse_final_mixer
            )
        else:
            # Resolve M3-b lookahead plans for offload (0T) and hybrid (GPU+CPU) non-prefill (decode B>=1 & Verify).
            m_tok = int(hidden.shape[0])
            is_non_prefill = not getattr(batch, "is_prefill", False)
            is_verify = getattr(batch, "phase", None) == "verify"
            la_plans = None
            if hidden.is_cuda and is_non_prefill and 1 <= m_tok <= 64 and layers:
                cache0 = getattr(layers[0].mlp.experts, "offload_cache", None)
                force_0t = bool(getattr(ctx, "_graph_force_offload_0t", False))
                if cache0 is not None and cache0.decode_target in ("offload", "hybrid") and (not force_0t):
                    from .zip_mega_q38 import resolve_runtime_offload_lookahead

                    res_ov = getattr(ctx, "_graph_residency_override", None)
                    p_lin = resolve_runtime_offload_lookahead(
                        cache0, m_tok, hidden_size=self._hidden_size, is_linear=True,
                        is_verify=is_verify, gctx=ctx, residency_override=res_ov,
                    )
                    p_qsa = resolve_runtime_offload_lookahead(
                        cache0, m_tok, hidden_size=self._hidden_size, is_linear=False,
                        is_verify=is_verify, gctx=ctx, residency_override=res_ov,
                    )
                    if p_lin.mode != "off" or p_qsa.mode != "off":
                        la_plans = (p_lin, p_qsa)

            if hasattr(batch, "_xlayer_pref_ev"):
                batch._xlayer_pref_ev = None
            carry_pref_ev = None
            for i, layer in enumerate(layers):
                if use_gr_fusion and _can_use_fused_layer(layer, hidden, batch):
                    next_norm: GroupedPlusOneRMSNorm | None = None
                    if i + 1 < num_layers:
                        nxt = layers[i + 1]
                        if nxt.ple is None and _can_use_fused_layer(nxt, hidden, batch):
                            next_norm = nxt.attn_hyper_connection.hc_norm
                    elif fuse_final_mixer:
                        next_norm = fhc.hc_norm

                    l_plan = None
                    nxt_layer = None
                    nxt_plan = None
                    out_next_pref = None
                    if la_plans is not None:
                        l_plan = la_plans[0] if layer._is_linear else la_plans[1]
                        if l_plan.mode == "full" and i + 1 < num_layers:
                            nxt_layer = layers[i + 1]
                            nxt_plan = la_plans[0] if nxt_layer._is_linear else la_plans[1]
                            out_next_pref = [None]
                    hidden, next_rn = layer.forward_fused(
                        hidden,
                        batch,
                        attn_rn=next_rn,
                        next_norm=next_norm,
                        prefetch_ev=carry_pref_ev,
                        lookahead_plan=l_plan,
                        next_layer=nxt_layer,
                        next_lookahead_plan=nxt_plan,
                        out_next_pref=out_next_pref,
                    )
                    carry_pref_ev = out_next_pref[0] if out_next_pref is not None else None
                else:
                    hidden = layer.forward(hidden, batch)
                    next_rn = None
                    carry_pref_ev = None
                if i in wanted:
                    features.layer_output(i, hidden, num_streams=self.hc_count)
            if hasattr(batch, "_xlayer_pref_ev"):
                batch._xlayer_pref_ev = None
        if meta is not None and meta.is_verify:
            # the commit rolls the context by the accepted rows only
            get_global_ctx().linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        if features is not None:
            # a draft reads the residual streams before the final mix
            features.final_hidden(hidden)
        if next_rn is not None:
            return fhc.mix_from_normed(next_rn)[0]
        return fhc.mix(hidden)[0]


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
        )
        super().__init__()

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights); returns the pinned host bytes the engine reserves from its pin budget."""
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim))
            return 0

        if engine_config.ple_backend == "disk":
            from .ple_disk import DiskRowTable, resolve_row_source

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, "disk PLE backend expects exactly one PLE layer"
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows if rows > 1 else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill chunk
                max_eager_tokens=max(engine_config.max_extend_tokens, engine_config.max_running_req * rows),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(table.bank.tensor, float(table.weight_scale))
            )
        return table.bank.nbytes

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        # the model hands its pre-mix streams to batch.features itself
        return self.lm_head.forward(self.model.forward(batch.input_ids, batch), export_hidden=False)


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if config.is_multimodal:
            assert not config.vision_config.deepstack_visual_indexes, "Qwen3.8 consumes no DeepStack features"
            self.visual = Qwen3VLVisionModel(config.vision_config, quant_config=config.quant, prefix="visual")


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
]
