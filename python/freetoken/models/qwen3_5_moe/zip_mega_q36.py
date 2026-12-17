"""Cross-Model Generalization: Lossless ZipFloat Dense Compression + Layer-First Prefill
for Qwen3.5 / Qwen3.6 MoE architectures (e.g., Qwen3.6-35B-A3B BF16: 40L, 30 GDN + 10 Dense GQA,
256 experts H=2048, I=512, top-8, standard residual stream).

Opt-in via ``FREETOKEN_Q36_ZIP_DENSE=1`` (default OFF; zero overhead on baseline).
"""
from __future__ import annotations

import gc
import os
import types
from typing import Any

import torch
import torch.nn.functional as F
from freetoken.kernel.zipmp import zipmp_enabled, zipmp_linear_from_zf, zipmp_min_m
from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext, zip_tc_gemm_enabled
from freetoken.utils import init_logger

logger = init_logger(__name__)
_TRUE = {"1", "true", "yes", "on"}


def zip_dense_q36_enabled() -> bool:
    from freetoken.zip_config import dense_zip_enabled

    return dense_zip_enabled("qwen36")


def q36_layer_first_enabled() -> bool:
    from freetoken.zip_config import layer_first_enabled_cfg

    return layer_first_enabled_cfg("qwen36")


def moe_superbatch_enabled() -> bool:
    from freetoken.zip_config import moe_superbatch_enabled_cfg

    return moe_superbatch_enabled_cfg()


def _zf_nbytes(zf: list[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in zf)


def _q36_blk_for_k(K: int) -> int | None:
    if K % 2048 == 0:
        return 2048
    if K == 512:
        return 512
    return None


class _Q36Scratch:
    """Single reusable GPU BF16 decompression scratch (~64 MiB max for Q36 dense projections)."""

    def __init__(self, device: torch.device, max_elems: int = 16384 * 2048) -> None:
        self.w_scratch = torch.empty(max_elems, dtype=torch.bfloat16, device=device)

    def decode(self, ext, zf: list[torch.Tensor], N: int, K: int, blk: int) -> torch.Tensor:
        view = self.w_scratch[: N * K].view(N, K)
        ext.zf_decode_to_bf16(zf, view, blk)
        return view


def _patch_q36_linear(ext, op, scratch: _Q36Scratch, *, is_lmhead: bool = False) -> tuple[int, int]:
    w = getattr(op, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or w.ndim != 2:
        return 0, 0
    N, K = int(w.shape[0]), int(w.shape[1])
    blk = _q36_blk_for_k(K)
    if blk is None or N < 256:
        return 0, 0
    raw_bytes = w.numel() * 2
    zf = ext.zf_encode(w.contiguous(), blk)
    comp_bytes = _zf_nbytes(zf)
    if is_lmhead:
        from freetoken.zip_config import certlod_lmhead_enabled

        if (
            certlod_lmhead_enabled()
            and N >= 65536
            and (K % 256 == 0)
            and getattr(op, "bias", None) is None
            and getattr(op, "tp_size", 1) == 1
        ):
            from freetoken.kernel.certlod import CertLODZipFloatLMHead

            cert = CertLODZipFloatLMHead(w.contiguous(), zf, blk)
            op._certlod_zf = cert
            comp_bytes += cert.index_bytes
    op._zf = zf
    op._zf_shape = (N, K)
    op._zf_blk = blk
    op.weight = None
    use_tc = zip_tc_gemm_enabled()

    if is_lmhead:
        # Patch ParallelLMHead.logits so prefill automatically slices last-token before calling logits()!
        def _lm_logits(self, x: torch.Tensor) -> torch.Tensor:
            n, k = self._zf_shape
            T = int(x.shape[0])
            if T == 1:
                y = torch.empty((1, n), dtype=x.dtype, device=x.device)
                ext.zf_gemv_out(x.view(-1), self._zf, y.view(-1), n, k)
                return y
            if 2 <= T <= 16 and use_tc:
                y = torch.empty((T, n), dtype=x.dtype, device=x.device)
                ext.zf_tc_gemm_small_m(x.contiguous(), self._zf, y, n, k)
                return y
            out = torch.empty((T, n), dtype=x.dtype, device=x.device)
            p8, ec, lut, eo, esc = self._zf
            step = 16384
            for r0 in range(0, n, step):
                r1 = min(r0 + step, n)
                cnt = r1 - r0
                e0 = int(eo[r0].item())
                e1 = int(eo[r1].item())
                sub_eo = eo[r0 : r1 + 1] - e0
                sub_zf = [p8[r0:r1], ec[r0:r1], lut[r0:r1], sub_eo, esc[e0 : max(e1, e0 + 16)]]
                w_sub = scratch.decode(ext, sub_zf, cnt, k, k)
                out[:, r0:r1] = F.linear(x, w_sub)
            return out

        op.logits = types.MethodType(_lm_logits, op)
        return raw_bytes, comp_bytes

    def _lin_fwd(self, x: torch.Tensor) -> torch.Tensor:
        n, k = self._zf_shape
        T = int(x.shape[0])
        if T == 1 and k in (2048, 4096, 512):
            y = torch.empty((1, n), dtype=x.dtype, device=x.device)
            ext.zf_gemv_out(x.view(-1), self._zf, y.view(-1), n, k)
            return y
        if 2 <= T <= 16 and use_tc and n >= 512 and k in (2048, 4096, 512):
            y = torch.empty((T, n), dtype=x.dtype, device=x.device)
            ext.zf_tc_gemm_small_m(x.contiguous(), self._zf, y, n, k)
            return y
        if zipmp_enabled() and T >= zipmp_min_m() and k >= 512 and (k % 128 == 0) and n >= 512 and not getattr(self, "prefix", "").endswith(".gate"):
            return zipmp_linear_from_zf(x, self._zf, n, k, self._zf_blk, getattr(self, "bias", None))
        w_raw = scratch.decode(ext, self._zf, n, k, self._zf_blk)
        return F.linear(x, w_raw)

    op.forward = types.MethodType(_lin_fwd, op)
    return raw_bytes, comp_bytes


def attach_q36_zip_dense(model: Any, config: Any, device: torch.device) -> None:
    """Compress all eligible BF16 dense linear projections of Qwen3.5/3.6 MoE into ZipFloat-3b."""
    ext = load_zip_mega_ext()
    scratch = _Q36Scratch(device)
    model._q36_zip_scratch = scratch
    tot_raw = 0
    tot_comp = 0
    n_ops = 0

    # 1. LM Head
    if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
        r, c = _patch_q36_linear(ext, model.lm_head, scratch, is_lmhead=True)
        tot_raw += r
        tot_comp += c
        if r > 0:
            n_ops += 1

    # 2. All decoder layers (30 GDN + 10 GQA + 40 Shared Experts)
    for layer in model.model.layers.op_list:
        if layer._is_linear:
            la = layer.linear_attn
            for attr in ("in_proj", "in_proj_qkvz", "out_proj"):
                op = getattr(la, attr, None)
                if op is not None:
                    r, c = _patch_q36_linear(ext, op, scratch)
                    tot_raw += r
                    tot_comp += c
                    if r > 0:
                        n_ops += 1
        else:
            sa = layer.self_attn
            for attr in ("qkv_proj", "o_proj"):
                op = getattr(sa, attr, None)
                if op is not None:
                    r, c = _patch_q36_linear(ext, op, scratch)
                    tot_raw += r
                    tot_comp += c
                    if r > 0:
                        n_ops += 1
        mlp = layer.mlp
        se = getattr(mlp, "shared_expert", None)
        if se is not None:
            for attr in ("gate_up_proj", "down_proj"):
                op = getattr(se, attr, None)
                if op is not None:
                    r, c = _patch_q36_linear(ext, op, scratch)
                    tot_raw += r
                    tot_comp += c
                    if r > 0:
                        n_ops += 1

    gc.collect()
    torch.cuda.empty_cache()
    freed = (tot_raw - tot_comp) - scratch.w_scratch.numel() * 2
    logger.info_rank0(
        f"ZipDense-Q36 attached ({n_ops} BF16 linears): {tot_raw/2**30:.3f} -> {tot_comp/2**30:.3f} GiB "
        f"({tot_raw/max(1,tot_comp):.3f}x lossless, net VRAM freed = {freed/2**30:.3f} GiB!)"
    )


@torch.inference_mode()
def run_q36_batched_layer_first_prefill(
    engine: Any,
    prompt_bufs: list[torch.Tensor],
    row_locs: list[torch.Tensor],
    ctx_len: int,
    chunk_size: int = 4096,
    *,
    req_slots: list[int] | None = None,
    linear_slots: list[int] | None = None,
) -> tuple[list[torch.Tensor], int]:
    """Multi-Request Batched Layer-First Prefill for Qwen3.5/3.6 MoE:
    Streams each layer's 256 experts over PCIe ONCE across ALL requests and ALL chunks!
    """
    from freetoken.core import Batch, Req
    from freetoken.models.blocks import embed_input_ids

    dev = engine.device
    config = engine.config
    model = getattr(engine.model, "language_model", engine.model)
    cache = engine.moe_offload_cache
    conc = len(prompt_bufs)
    tot_tok = conc * ctx_len
    H = int(config.model_config.hidden_size)
    num_layers = len(model.model.layers.op_list)

    chunks: list[tuple[int, int, int, int, int, Batch]] = []
    pos_all = torch.arange(ctx_len, dtype=torch.int32, device=dev)
    for ri in range(conc):
        r_slot = int(req_slots[ri]) if req_slots is not None else ri
        l_slot = int(linear_slots[ri]) if linear_slots is not None else r_slot
        active_tbl = torch.tensor([r_slot], dtype=torch.int32, device=dev)
        p_ids = prompt_bufs[ri][:ctx_len]
        for c0 in range(0, ctx_len, chunk_size):
            c1 = min(c0 + chunk_size, ctx_len)
            goff0 = ri * ctx_len + c0
            goff1 = ri * ctx_len + c1
            req = Req(
                input_ids=p_ids[:c1],
                table_idx=r_slot,
                cached_len=c0,
                output_len=1,
                uid=r_slot + 1,
                sampling_params=None,  # type: ignore[arg-type]
                cache_handle=None,     # type: ignore[arg-type]
                prompt_len=ctx_len,
                linear_slot_idx=l_slot,
            )
            req.device_len = c1
            b = Batch(reqs=[req], phase="prefill")
            b.padded_reqs = b.reqs
            b.active_table_idx = active_tbl
            b.input_ids = p_ids[c0:c1].to(dev, non_blocking=True)
            b.positions = pos_all[c0:c1]
            if config.model_config.model_is_mrope:
                b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
            b.out_loc = row_locs[ri][c0:c1]
            if engine.linear_backend is not None:
                engine.linear_backend.prepare_metadata(b)
            engine.attn_backend.prepare_metadata(b)
            chunks.append((ri, c0, c1, goff0, goff1, b))

    h_x = torch.empty((tot_tok, H), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    h_r = torch.empty((tot_tok, H), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    C = len(chunks)
    compute_stream = engine.stream
    act_h2d_stream = getattr(engine, "_lf_h2d_stream", None)
    act_d2h_stream = getattr(engine, "_lf_d2h_stream", None)
    if act_h2d_stream is None:
        act_h2d_stream = torch.cuda.Stream(device=dev)
        act_d2h_stream = torch.cuda.Stream(device=dev)
        engine._lf_h2d_stream = act_h2d_stream
        engine._lf_d2h_stream = act_d2h_stream
    gx_buf = [torch.empty((chunk_size, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    gr_buf = [torch.empty((chunk_size, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    h2d_ready = [torch.cuda.Event(), torch.cuda.Event()]
    comp_done = [torch.cuda.Event(), torch.cuda.Event()]
    d2h_done = [torch.cuda.Event(), torch.cuda.Event()]

    with torch.cuda.stream(compute_stream):
        for _, _, _, goff0, goff1, b in chunks:
            with engine.ctx.forward_batch(b):
                emb = embed_input_ids(model.model.embed_tokens, b.input_ids, b)
                h_x[goff0:goff1].copy_(emb, non_blocking=True)
    torch.cuda.synchronize(dev)

    last_x_per_req: list[torch.Tensor | None] = [None] * conc
    last_r_per_req: list[torch.Tensor | None] = [None] * conc
    has_zip_gqa_lf = hasattr(engine.attn_backend, "begin_layer_first_gqa")

    try:
        with torch.cuda.stream(compute_stream):
            if cache is not None and cache.prefill_overlap:
                cache.begin_prefill()

            for lid, layer in enumerate(model.model.layers.op_list):
                is_last_layer = (lid == num_layers - 1)
                if not layer._is_linear and has_zip_gqa_lf:
                    engine.attn_backend.begin_layer_first_gqa(lid, ctx_len)

                use_sb = moe_superbatch_enabled() and C >= 2
                if not use_sb:
                    _, _, _, go0_0, go1_0, _ = chunks[0]
                    clen0 = go1_0 - go0_0
                    with torch.cuda.stream(act_h2d_stream):
                        gx_buf[0][:clen0].copy_(h_x[go0_0:go1_0], non_blocking=True)
                        if lid > 0:
                            gr_buf[0][:clen0].copy_(h_r[go0_0:go1_0], non_blocking=True)
                        h2d_ready[0].record(act_h2d_stream)

                if cache is not None:
                    if cache.prefill_overlap:
                        cache.prefetch_prefill_layer(lid)
                        if lid + 1 < num_layers:
                            cache.prefetch_prefill_layer(lid + 1)
                        views = cache.wait_prefill_layer(lid)
                    else:
                        cache.materialize_layer(lid)
                        cache.copy_missing()
                        views = cache.stage_views(lid, 0)
                    cache._pinned_layer_first_views = (lid, views)

                if use_sb:
                    sb_target = max(8192, int(os.getenv("FREETOKEN_ZIPMP_MOE_SB_TOKENS", "16384")))
                    sb_chunks = min(C, max(2, sb_target // chunk_size))
                    h_mid_gpu = getattr(engine, "_q36_sb_mid_gpu", None)
                    need_t = min(tot_tok, sb_chunks * chunk_size)
                    if h_mid_gpu is None or h_mid_gpu.shape[0] < need_t or h_mid_gpu.shape[1] != H:
                        h_mid_gpu = torch.empty((need_t, H), dtype=torch.bfloat16, device=dev)
                        engine._q36_sb_mid_gpu = h_mid_gpu
                    sb_d2h_ev = torch.cuda.Event()
                    sb_has_d2h = False

                    for cs in range(0, C, sb_chunks):
                        ce = min(cs + sb_chunks, C)
                        g_start = chunks[cs][3]
                        g_end = chunks[ce - 1][4]
                        t_super = g_end - g_start
                        # Kick off first chunk H2D of this macro-group on act_h2d_stream
                        _, _, _, go0_cs, go1_cs, _ = chunks[cs]
                        clen_cs = go1_cs - go0_cs
                        with torch.cuda.stream(act_h2d_stream):
                            if cs > 0:
                                act_h2d_stream.wait_event(d2h_done[0])
                            gx_buf[0][:clen_cs].copy_(h_x[go0_cs:go1_cs], non_blocking=True)
                            if lid > 0:
                                gr_buf[0][:clen_cs].copy_(h_r[go0_cs:go1_cs], non_blocking=True)
                            h2d_ready[0].record(act_h2d_stream)

                        # Stage 1: Attention / GDN chunk-by-chunk (exact causal order, async H2D/D2H!)
                        for loc_i, c in enumerate(range(cs, ce)):
                            b_idx = loc_i & 1
                            nxt = b_idx ^ 1
                            ri, c0, c1, goff0, goff1, b = chunks[c]
                            clen = goff1 - goff0
                            if c + 1 < ce:
                                _, _, _, ngo0, ngo1, _ = chunks[c + 1]
                                nclen = ngo1 - ngo0
                                with torch.cuda.stream(act_h2d_stream):
                                    if loc_i >= 1:
                                        act_h2d_stream.wait_event(d2h_done[nxt])
                                    gx_buf[nxt][:nclen].copy_(h_x[ngo0:ngo1], non_blocking=True)
                                    if lid > 0:
                                        gr_buf[nxt][:nclen].copy_(h_r[ngo0:ngo1], non_blocking=True)
                                    h2d_ready[nxt].record(act_h2d_stream)

                            compute_stream.wait_event(h2d_ready[b_idx])
                            gx_in = gx_buf[b_idx][:clen]
                            gr_in = None if lid == 0 else gr_buf[b_idx][:clen]
                            if not layer._is_linear:
                                engine.attn_backend.prepare_metadata(b)
                            with engine.ctx.forward_batch(b):
                                h_n, r_n = layer.input_layernorm.forward(gx_in, gr_in)
                                h_a = layer.linear_attn.forward(h_n) if layer._is_linear else layer.self_attn.forward(h_n)
                                h_m, r_m = layer.post_attention_layernorm.forward(h_a, r_n)
                            h_mid_gpu[goff0 - g_start : goff1 - g_start].copy_(h_m)
                            if not is_last_layer:
                                if r_m.data_ptr() != gr_buf[b_idx][:clen].data_ptr():
                                    gr_buf[b_idx][:clen].copy_(r_m)
                                comp_done[b_idx].record(compute_stream)
                                with torch.cuda.stream(act_d2h_stream):
                                    act_d2h_stream.wait_event(comp_done[b_idx])
                                    h_r[goff0:goff1].copy_(gr_buf[b_idx][:clen], non_blocking=True)
                                    d2h_done[b_idx].record(act_d2h_stream)
                            else:
                                if c1 == ctx_len:
                                    last_r_per_req[ri] = r_m[-1:].contiguous()
                                comp_done[b_idx].record(compute_stream)
                                d2h_done[b_idx].record(compute_stream)

                        # Stage 2: ONE single super-batched MoE pass across all t_super tokens!
                        with engine.ctx.forward_batch(chunks[cs][-1]):
                            mlp_out = layer.mlp.forward(h_mid_gpu[:t_super])
                        if not is_last_layer:
                            comp_done[0].record(compute_stream)
                            mlp_out.record_stream(act_d2h_stream)
                            with torch.cuda.stream(act_d2h_stream):
                                act_d2h_stream.wait_event(comp_done[0])
                                h_x[g_start:g_end].copy_(mlp_out, non_blocking=True)
                                sb_d2h_ev.record(act_d2h_stream)
                                sb_has_d2h = True
                        else:
                            for c in range(cs, ce):
                                ri, c0, c1, goff0, goff1, _ = chunks[c]
                                if c1 == ctx_len:
                                    last_x_per_req[ri] = mlp_out[goff1 - g_start - 1 : goff1 - g_start].contiguous()
                    if not is_last_layer and sb_has_d2h:
                        act_h2d_stream.wait_event(sb_d2h_ev)
                        act_h2d_stream.wait_event(d2h_done[0])
                        act_h2d_stream.wait_event(d2h_done[1])
                else:
                    for c, (ri, c0, c1, goff0, goff1, b) in enumerate(chunks):
                        b_idx = c & 1
                        nxt = b_idx ^ 1
                        clen = goff1 - goff0
                        if c + 1 < C:
                            _, _, _, ngo0, ngo1, _ = chunks[c + 1]
                            nclen = ngo1 - ngo0
                            with torch.cuda.stream(act_h2d_stream):
                                if c >= 1:
                                    act_h2d_stream.wait_event(d2h_done[nxt])
                                gx_buf[nxt][:nclen].copy_(h_x[ngo0:ngo1], non_blocking=True)
                                if lid > 0:
                                    gr_buf[nxt][:nclen].copy_(h_r[ngo0:ngo1], non_blocking=True)
                                h2d_ready[nxt].record(act_h2d_stream)

                        compute_stream.wait_event(h2d_ready[b_idx])
                        gx_in = gx_buf[b_idx][:clen]
                        gr_in = None if lid == 0 else gr_buf[b_idx][:clen]
                        if not layer._is_linear:
                            engine.attn_backend.prepare_metadata(b)
                        with engine.ctx.forward_batch(b):
                            gx_out, gr_out = layer.forward(gx_in, gr_in)
                        if not is_last_layer:
                            if gr_out.data_ptr() != gr_buf[b_idx][:clen].data_ptr():
                                gr_buf[b_idx][:clen].copy_(gr_out)
                            if gx_out.data_ptr() != gx_in.data_ptr():
                                gx_in.copy_(gx_out)
                            comp_done[b_idx].record(compute_stream)
                            with torch.cuda.stream(act_d2h_stream):
                                act_d2h_stream.wait_event(comp_done[b_idx])
                                h_x[goff0:goff1].copy_(gx_buf[b_idx][:clen], non_blocking=True)
                                h_r[goff0:goff1].copy_(gr_buf[b_idx][:clen], non_blocking=True)
                                d2h_done[b_idx].record(act_d2h_stream)
                        else:
                            if c1 == ctx_len:
                                last_x_per_req[ri] = gx_out[-1:].contiguous()
                                last_r_per_req[ri] = gr_out[-1:].contiguous()
                            comp_done[b_idx].record(compute_stream)
                            d2h_done[b_idx].record(compute_stream)

                    if not is_last_layer:
                        act_h2d_stream.wait_event(d2h_done[(C - 1) & 1])
                        if C >= 2:
                            act_h2d_stream.wait_event(d2h_done[(C - 2) & 1])

                if not layer._is_linear and has_zip_gqa_lf:
                    engine.attn_backend.end_layer_first_gqa(lid)

                if cache is not None:
                    cache._pinned_layer_first_views = None
                    cache.release_prefill_layer(lid)

            logits_list: list[torch.Tensor] = []
            _, _, _, _, _, last_b = chunks[-1]
            with engine.ctx.forward_batch(last_b):
                for ri in range(conc):
                    lx = last_x_per_req[ri]
                    lr = last_r_per_req[ri]
                    assert lx is not None and lr is not None
                    last_h, _ = model.model.norm.forward(lx, lr)
                    logits_list.append(model.lm_head.logits(last_h))
    finally:
        if has_zip_gqa_lf:
            engine.attn_backend.free_layer_first_gqa()
        if cache is not None:
            cache._pinned_layer_first_views = None
            if hasattr(cache, "_zip_bf16_pf_scratch"):
                cache._zip_bf16_pf_scratch = None
            if hasattr(cache, "_zipmp_moe_pf_scratch"):
                cache._zipmp_moe_pf_scratch = None
        if hasattr(engine, "_q36_sb_mid_gpu"):
            engine._q36_sb_mid_gpu = None

    torch.cuda.synchronize(dev)
    del h_x, h_r, gx_buf, gr_buf
    return logits_list, C


@torch.inference_mode()
def run_q36_layer_first_prefill(
    engine: Any,
    prompt_ids: torch.Tensor,
    req_slot: int,
    row0: torch.Tensor,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, int]:
    """Single-request wrapper over batched Layer-First prefill (when req_slot == 0)."""
    if req_slot == 0:
        ll_list, C = run_q36_batched_layer_first_prefill(
            engine, [prompt_ids], [row0], int(prompt_ids.numel()), chunk_size=chunk_size
        )
        return ll_list[0], C
    from freetoken.core import Batch, Req
    from freetoken.models.blocks import embed_input_ids

    dev = engine.device
    config = engine.config
    model = engine.model
    cache = engine.moe_offload_cache
    ctx_len = int(prompt_ids.numel())
    H = int(config.model_config.hidden_size)
    num_layers = len(model.model.layers.op_list)

    # Pre-split chunk specs & prepare per-chunk metadata once
    chunks: list[tuple[int, int, Batch]] = []
    pos_all = torch.arange(ctx_len, dtype=torch.int32, device=dev)
    active_tbl = torch.tensor([req_slot], dtype=torch.int32, device=dev)
    for c0 in range(0, ctx_len, chunk_size):
        c1 = min(c0 + chunk_size, ctx_len)
        clen = c1 - c0
        req = Req(
            input_ids=prompt_ids[:c1],
            table_idx=req_slot,
            cached_len=c0,
            output_len=1,
            uid=req_slot + 1,
            sampling_params=None,  # type: ignore[arg-type]
            cache_handle=None,     # type: ignore[arg-type]
            prompt_len=ctx_len,
            linear_slot_idx=req_slot,
        )
        req.device_len = c1
        b = Batch(reqs=[req], phase="prefill")
        b.padded_reqs = b.reqs
        b.active_table_idx = active_tbl
        b.input_ids = prompt_ids[c0:c1].to(dev, non_blocking=True)
        b.positions = pos_all[c0:c1]
        if config.model_config.model_is_mrope:
            b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
        b.out_loc = row0[c0:c1]
        if engine.linear_backend is not None:
            engine.linear_backend.prepare_metadata(b)
        engine.attn_backend.prepare_metadata(b)
        chunks.append((c0, c1, b))

    # Pinned host activation buffers [ctx_len, H] for hidden & residual (only 8 KiB/tok = 2 GiB at 256K!)
    h_x = torch.empty((ctx_len, H), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    h_r = torch.empty((ctx_len, H), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    C = len(chunks)
    compute_stream = engine.stream
    act_h2d_stream = getattr(engine, "_lf_h2d_stream", None)
    act_d2h_stream = getattr(engine, "_lf_d2h_stream", None)
    if act_h2d_stream is None:
        act_h2d_stream = torch.cuda.Stream(device=dev)
        act_d2h_stream = torch.cuda.Stream(device=dev)
        engine._lf_h2d_stream = act_h2d_stream
        engine._lf_d2h_stream = act_d2h_stream
    gx_buf = [torch.empty((chunk_size, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    gr_buf = [torch.empty((chunk_size, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    h2d_ready = [torch.cuda.Event(), torch.cuda.Event()]
    comp_done = [torch.cuda.Event(), torch.cuda.Event()]
    d2h_done = [torch.cuda.Event(), torch.cuda.Event()]

    # Embed all chunks into h_x
    with torch.cuda.stream(compute_stream):
        for c, (c0, c1, b) in enumerate(chunks):
            with engine.ctx.forward_batch(b):
                emb = embed_input_ids(model.model.embed_tokens, b.input_ids, b)
                h_x[c0:c1].copy_(emb, non_blocking=True)
    torch.cuda.synchronize(dev)

    last_x_gpu: torch.Tensor | None = None
    last_r_gpu: torch.Tensor | None = None

    # Double-buffered layer staging via OffloadMoeCache's prefill pipeline (matches Q38 layer_first_prefill)
    try:
        with torch.cuda.stream(compute_stream):
            if cache is not None and cache.prefill_overlap:
                cache.begin_prefill()

            for lid, layer in enumerate(model.model.layers.op_list):
                is_last_layer = (lid == num_layers - 1)
                c0_0, c1_0, _ = chunks[0]
                clen0 = c1_0 - c0_0
                with torch.cuda.stream(act_h2d_stream):
                    gx_buf[0][:clen0].copy_(h_x[c0_0:c1_0], non_blocking=True)
                    if lid > 0:
                        gr_buf[0][:clen0].copy_(h_r[c0_0:c1_0], non_blocking=True)
                    h2d_ready[0].record(act_h2d_stream)

                if cache is not None:
                    if cache.prefill_overlap:
                        cache.prefetch_prefill_layer(lid)
                        if lid + 1 < num_layers:
                            cache.prefetch_prefill_layer(lid + 1)
                        views = cache.wait_prefill_layer(lid)
                    else:
                        cache.materialize_layer(lid)
                        cache.copy_missing()
                        views = cache.stage_views(lid, 0)
                    cache._pinned_layer_first_views = (lid, views)

                for c, (c0, c1, b) in enumerate(chunks):
                    b_idx = c & 1
                    nxt = b_idx ^ 1
                    clen = c1 - c0
                    if c + 1 < C:
                        nc0, nc1, _ = chunks[c + 1]
                        nclen = nc1 - nc0
                        with torch.cuda.stream(act_h2d_stream):
                            if c >= 1:
                                act_h2d_stream.wait_event(d2h_done[nxt])
                            gx_buf[nxt][:nclen].copy_(h_x[nc0:nc1], non_blocking=True)
                            if lid > 0:
                                gr_buf[nxt][:nclen].copy_(h_r[nc0:nc1], non_blocking=True)
                            h2d_ready[nxt].record(act_h2d_stream)

                    compute_stream.wait_event(h2d_ready[b_idx])
                    gx_in = gx_buf[b_idx][:clen]
                    gr_in = None if lid == 0 else gr_buf[b_idx][:clen]
                    if not layer._is_linear:
                        # FlashInfer shares a single self.prefill_wrapper across calls; re-plan per chunk!
                        engine.attn_backend.prepare_metadata(b)
                    with engine.ctx.forward_batch(b):
                        gx_out, gr_out = layer.forward(gx_in, gr_in)
                    if not is_last_layer:
                        # Copy gr_out FIRST: on lid==0, gr_out aliases gx_in before gx_in is overwritten!
                        if gr_out.data_ptr() != gr_buf[b_idx][:clen].data_ptr():
                            gr_buf[b_idx][:clen].copy_(gr_out)
                        if gx_out.data_ptr() != gx_in.data_ptr():
                            gx_in.copy_(gx_out)
                        comp_done[b_idx].record(compute_stream)
                        with torch.cuda.stream(act_d2h_stream):
                            act_d2h_stream.wait_event(comp_done[b_idx])
                            h_x[c0:c1].copy_(gx_buf[b_idx][:clen], non_blocking=True)
                            h_r[c0:c1].copy_(gr_buf[b_idx][:clen], non_blocking=True)
                            d2h_done[b_idx].record(act_d2h_stream)
                    else:
                        if c == C - 1:
                            last_x_gpu = gx_out[-1:].contiguous()
                            last_r_gpu = gr_out[-1:].contiguous()
                        comp_done[b_idx].record(compute_stream)
                        d2h_done[b_idx].record(compute_stream)

                if not is_last_layer:
                    act_h2d_stream.wait_event(d2h_done[(C - 1) & 1])
                    if C >= 2:
                        act_h2d_stream.wait_event(d2h_done[(C - 2) & 1])

                if cache is not None:
                    cache._pinned_layer_first_views = None
                    cache.release_prefill_layer(lid)

            assert last_x_gpu is not None and last_r_gpu is not None
            _, _, last_b = chunks[-1]
            with engine.ctx.forward_batch(last_b):
                last_h, _ = model.model.norm.forward(last_x_gpu, last_r_gpu)
                logits = model.lm_head.logits(last_h)
    finally:
        if cache is not None:
            cache._pinned_layer_first_views = None
            if hasattr(cache, "_zip_bf16_pf_scratch"):
                cache._zip_bf16_pf_scratch = None
            if hasattr(cache, "_zipmp_moe_pf_scratch"):
                cache._zipmp_moe_pf_scratch = None
        if hasattr(engine, "_q36_sb_mid_gpu"):
            engine._q36_sb_mid_gpu = None

    torch.cuda.synchronize(dev)
    del h_x, h_r, gx_buf, gr_buf
    return logits, C
