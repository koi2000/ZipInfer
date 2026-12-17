"""Layer-First Double-Buffered Zip-Prefill for Qwen3.8-Flash-Next (8K..1M contexts).

Motivation (Long-Context PCIe Asymmetry):
  Chunk-first prefill re-streams all 48 layers of MoE experts (121 GB FP8 / 242 GB BF16) over
  PCIe on EVERY 4096-token chunk (C = ctx / 4096 times -> 1.9 TB @64K, 7.7 TB @256K, 31 TB @1M!).
  Layer-first prefill inverts the loop order:
    Outer loop: layer l = 0..47  -> loads each layer's 512 experts ONCE (double-buffered behind
                                    layer l's chunks so expert PCIe is 100% hidden for C >= 8!).
    Inner loop: chunk c = 0..C-1 -> double-buffers R_host[ctx, 10240] <-> R_gpu[2, chunk, 10240]
                                    using full-duplex async H2D & D2H streams overlapped with compute!

Exactness:
  Computes the EXACT same operations in the EXACT same chronological chunk order (c = 0..C-1)
  for every GDN recurrent/conv state, every QSA KV & ZipIdx page, and PLE n-gram context ->
  100% mathematically equivalent to chunk-first prefill!
"""
from __future__ import annotations

import gc
import os
import time
from typing import Any

import torch
from freetoken.core import Batch, Req
from freetoken.models.blocks import embed_input_ids
from freetoken.utils import init_logger
from freetoken.zip_config import zipinfer_active

logger = init_logger(__name__)


def layer_first_prefill_enabled() -> bool:
    from freetoken.zip_config import layer_first_enabled_cfg

    return layer_first_enabled_cfg("qwen4")


def zip_act_enabled() -> bool:
    from freetoken.zip_config import zip_act_enabled_cfg

    return zip_act_enabled_cfg()


def moe_superbatch_enabled() -> bool:
    from freetoken.zip_config import moe_superbatch_enabled_cfg

    return moe_superbatch_enabled_cfg()


def moe_superbatch_target_tokens() -> int:
    try:
        return max(8192, int(os.getenv("FREETOKEN_ZIPMP_MOE_SB_TOKENS", "16384")))
    except ValueError:
        return 16384


@torch.inference_mode()
def run_q38_layer_first_prefill(
    engine,
    req_ids_buf: torch.Tensor,
    row0: torch.Tensor,
    ctx_len: int,
    decode_len: int,
    max_extend: int,
    req_slot: int = 0,
    max_chunks: int = 0,
    spec_runner=None,
    zip_act_ov_cap: int | None = None,
    linear_slot_idx: int | None = None,
    start_offset: int = 0,
    outer_req: Req | None = None,
) -> tuple[torch.Tensor, int, list[float]]:
    """Execute layer-first double-buffered prefill for Qwen4ExpForCausalLM.

    Supports both fresh prompts (``start_offset == 0``) and partial HybridRadixCache hits
    (``start_offset > 0``), donating the exact ×64 GDN+PLE snapshot back to ``outer_req``.
    When ``engine.vmm_controller`` has sufficient shrinkable MoE slabs, borrows transient VRAM
    ``R_vram`` for 0-byte activation PCIe and 0 host syncs (restored to MoE in ``finally``).

    Returns ``(last_logits, processed_tokens, layer_times_ms)``.
    """
    t_lf_start = time.perf_counter()
    dev = engine.device
    config = engine.config
    lm = getattr(engine.model, "language_model", engine.model)
    model = lm.model
    layers = model.layers.op_list
    num_layers = len(layers)
    hc_count = model.hc_count
    r_dim = hc_count * config.model_config.hidden_size
    cache = engine.moe_offload_cache
    lin_slot = int(req_slot) if linear_slot_idx is None else int(linear_slot_idx)
    active_tbl = torch.tensor([int(req_slot)], dtype=torch.int32, device=dev)
    start_offset = max(0, int(start_offset))

    # Plan chunk spans [start_offset, ctx_len) in exact chronological order c = 0..C-1
    spans: list[tuple[int, int]] = []
    offset = start_offset
    while offset < ctx_len:
        if max_chunks > 0 and len(spans) >= max_chunks:
            break
        clen = min(max_extend, ctx_len - offset)
        spans.append((offset, clen))
        offset += clen

    # HybridRadixCache ×64 checkpoint tracking: attach mamba_ping_pong ONLY to the deepest chunk
    # crossing a ×64 boundary so every GDN layer + PLE layer snapshots the exact same boundary once.
    c_track = -1
    if outer_req is not None and getattr(outer_req, "mamba_ping_pong", None) is not None:
        from freetoken.kernel.fla.chunk import CHUNK_SIZE

        for ci, (_, cl) in enumerate(spans):
            if cl >= CHUNK_SIZE + 1:
                c_track = ci

    # Build per-chunk batches & metadata in exact chronological order c = 0..C-1
    chunks: list[tuple[int, int, Batch]] = []
    for ci, (off_abs, clen) in enumerate(spans):
        chunk_ids_cpu = req_ids_buf[off_abs : off_abs + clen]
        req = Req(
            input_ids=req_ids_buf[: off_abs + clen],
            table_idx=req_slot,
            cached_len=off_abs,
            output_len=decode_len,
            uid=int(req_slot) + 1,
            sampling_params=None,  # type: ignore[arg-type]
            cache_handle=None,     # type: ignore[arg-type]
            prompt_len=ctx_len,
            linear_slot_idx=lin_slot,
            mamba_ping_pong=outer_req.mamba_ping_pong if ci == c_track else None,
            mamba_next_track_idx=outer_req.mamba_next_track_idx if ci == c_track else 0,
        )
        req.device_len = off_abs + clen
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.active_table_idx = active_tbl
        batch.input_ids = chunk_ids_cpu.to(dev, non_blocking=True)
        batch.positions = torch.arange(off_abs, off_abs + clen, dtype=torch.int32, device=dev)
        if config.model_config.model_is_mrope:
            batch.mrope_positions = batch.positions.unsqueeze(0).expand(3, -1).contiguous()
        batch.out_loc = row0[off_abs : off_abs + clen]
        if engine.linear_backend is not None:
            engine.linear_backend.prepare_metadata(batch)
        engine.attn_backend.prepare_metadata(batch)
        if ci == c_track and outer_req is not None:
            outer_req.mamba_last_track_seqlen = req.mamba_last_track_seqlen
            outer_req.mamba_next_track_idx = req.mamba_next_track_idx
        chunks.append((off_abs - start_offset, clen, batch))

    total_tokens = offset - start_offset
    C = len(chunks)
    assert C >= 1

    # Single-Layer Transient Raw/ZipKV4 VRAM QSA requires start_offset == 0 and contiguous page-aligned out_loc
    # across the whole prompt; fragmented RadixCache pages or partial hits stay on persistent VRAM/hybrid KV.
    qsa_lf_transient_ok = False
    if start_offset == 0 and ctx_len > 0:
        row_slice = row0[:offset]
        qsa_lf_transient_ok = (
            (int(row_slice[0].item()) % 64 == 0)
            and (offset <= 1 or bool(((row_slice[1:] - row_slice[:-1]) == 1).all().item()))
        )

    # Single-chunk fallback: stay 100% on GPU (no R_host needed!)
    if C == 1:
        _, _, b0 = chunks[0]
        if spec_runner is not None:
            b0.features = spec_runner.feature_sink(b0)
        with torch.cuda.stream(engine.stream):
            logits = engine.forward_logits(b0)
            if spec_runner is not None:
                nt = torch.argmax(logits[-1:], dim=-1).to(torch.int32)
                spec_runner.on_prefill(b0, nt)
        torch.cuda.synchronize(dev)
        return logits, total_tokens, []

    # Build multi-chunk trailing-window feature sink for speculative drafters (e.g., DFlash 2)
    # so contexts like L=4097 (C=2, chunk0=4096, chunk1=1) populate the full trailing draft window
    # [total_tokens - m, total_tokens) across chunk boundaries instead of only the 1-token final chunk.
    full_spec_batch = None
    full_spec_sink = None
    spec_win_start = total_tokens
    if spec_runner is not None:
        full_req = Req(
            input_ids=req_ids_buf[:offset],
            table_idx=req_slot,
            cached_len=start_offset,
            output_len=decode_len,
            uid=int(req_slot) + 1,
            sampling_params=None,  # type: ignore[arg-type]
            cache_handle=None,     # type: ignore[arg-type]
            prompt_len=ctx_len,
            linear_slot_idx=lin_slot,
        )
        full_req.device_len = offset
        cand_batch = Batch(reqs=[full_req], phase="prefill")
        cand_batch.padded_reqs = cand_batch.reqs
        cand_batch.active_table_idx = active_tbl
        cand_batch.fla_metadata = getattr(chunks[-1][2], "fla_metadata", None)
        cand_sink = spec_runner.feature_sink(cand_batch)
        if (
            cand_sink is not None
            and hasattr(cand_sink, "aux")
            and hasattr(cand_sink, "cols")
            and hasattr(cand_sink, "hidden")
            and hasattr(cand_sink, "spans")
            and len(cand_sink.spans) == 1
        ):
            full_spec_batch = cand_batch
            full_spec_sink = cand_sink
            spec_win_m = int(cand_sink.spans[0][2])
            spec_win_start = total_tokens - spec_win_m
        else:
            chunks[-1][2].features = spec_runner.feature_sink(chunks[-1][2])

    # Try borrowing UnifiedVMMPool transient VRAM for R_vram[total_tokens, r_dim] (0 B activation PCIe, 0 syncs!).
    # Falls back transparently to ZipAct / R_host pinned RAM for ultra-long contexts (>128K) or non-VMM runs.
    free_pf_b, _ = torch.cuda.mem_get_info(dev)
    raw_elem_bytes = int(torch.empty((), dtype=engine.dtype).element_size())
    vmm_ctrl = getattr(engine, "vmm_controller", None)
    r_vram: torch.Tensor | None = None
    vmm_borrowed_slabs = 0
    vmm_restore_moe_slots = 0
    if vmm_ctrl is not None and total_tokens > 0:
        borrowed = vmm_ctrl.borrow_transient_vram("lf.residual", total_tokens * r_dim * raw_elem_bytes)
        if borrowed is not None:
            u8_view, vmm_borrowed_slabs, vmm_restore_moe_slots = borrowed
            r_vram = u8_view.view(engine.dtype).view(total_tokens, r_dim)
    use_r_vram = r_vram is not None

    # At >=1M tokens on 24 GiB GPUs, preserve the extra 125 MiB of VRAM when free VRAM is below 2.75 GiB
    # so Single-Layer Transient Raw KV (2.00 GiB, zero decode overhead = 4,976 tok/s!) always fits without OOM!
    zip_act_requested = bool(zip_act_enabled())
    use_zip_act = (
        (not use_r_vram)
        and zip_act_requested
        and (r_dim % 2048 == 0)
        and (total_tokens < 1048576 or free_pf_b >= (2816 << 20))
    )
    blks_per_tok = r_dim // 2048
    kv_ext = None
    z_host = None
    z_gpu = None
    ov_host = None
    ov_cnt = None
    ov_cnt_host = None
    ov_sync_ev = None
    r_host = None
    init_ov_cap = 0
    zipact_overflow_expansions = 0
    zipact_embed_expansions = 0
    zipact_layer_expansions = 0
    zipact_peak_ov_used = 0
    act_h2d_bytes = 0
    act_d2h_bytes = 0
    z_stride = 0

    if use_r_vram:
        pass
    elif use_zip_act:
        from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext
        from freetoken.kernel.pinned import alloc_pinned_tensor
        kv_ext = load_zip_kv_ext()
        z_stride = int(kv_ext.ZIPACT_STRIDE)
        total_blks = total_tokens * blks_per_tok
        z_host_buf: torch.Tensor | None = getattr(engine, "_lf_z_host", None)
        if z_host_buf is None or z_host_buf.shape[0] < total_blks or z_host_buf.shape[1] != z_stride:
            if z_host_buf is not None:
                engine._lf_z_host = None
                del z_host_buf
            if getattr(engine, "_lf_r_host", None) is not None:
                engine._lf_r_host = None
            gc.collect()
            z_host_buf = alloc_pinned_tensor(total_blks, z_stride, dtype=torch.uint8)
            engine._lf_z_host = z_host_buf
        z_host = z_host_buf[:total_blks]
        env_cap = os.getenv("FREETOKEN_Q38_ZIP_ACT_OV_CAP", "").strip()
        req_ov_cap = int(zip_act_ov_cap) if zip_act_ov_cap is not None else (int(env_cap) if env_cap else 131072)
        req_ov_cap = max(1, req_ov_cap)
        init_ov_cap = req_ov_cap
        ov_host_pair = getattr(engine, "_lf_z_ov_host", None)
        if (
            ov_host_pair is None
            or zip_act_ov_cap is not None
            or env_cap
            or int(ov_host_pair[0].shape[0]) < req_ov_cap
            or int(ov_host_pair[1].shape[0]) < req_ov_cap
        ):
            ov_host_pair = [
                alloc_pinned_tensor(req_ov_cap, 2048, dtype=torch.uint16),
                alloc_pinned_tensor(req_ov_cap, 2048, dtype=torch.uint16),
            ]
            engine._lf_z_ov_host = ov_host_pair
        ov_host = ov_host_pair
        ov_cnt = [
            torch.zeros((1,), dtype=torch.int32, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
        ]
        ov_cnt_host = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        ov_sync_ev = torch.cuda.Event()
        z_gpu = [
            torch.empty((max_extend * blks_per_tok, z_stride), dtype=torch.uint8, device=dev),
            torch.empty((max_extend * blks_per_tok, z_stride), dtype=torch.uint8, device=dev),
        ]
    else:
        # Reusable pinned host activation slab R_host [total_tokens, r_dim] (20 KiB/tok)
        r_host_buf: torch.Tensor | None = getattr(engine, "_lf_r_host", None)
        if r_host_buf is None or r_host_buf.shape[0] < total_tokens or r_host_buf.shape[1] != r_dim:
            if r_host_buf is not None:
                engine._lf_r_host = None
                del r_host_buf
                gc.collect()
            r_host_buf = torch.empty((total_tokens, r_dim), dtype=engine.dtype, device="cpu", pin_memory=True)
            engine._lf_r_host = r_host_buf
        r_host = r_host_buf[:total_tokens]

    def _encode_zipact_chunk_checked(
        r_src: torch.Tensor,
        z_dst: torch.Tensor,
        ov_idx: int,
        prev_used: int,
        rem_chunks: int,
        is_embed: bool,
    ) -> int:
        nonlocal zipact_overflow_expansions, zipact_embed_expansions, zipact_layer_expansions, zipact_peak_ov_used
        assert kv_ext is not None and ov_host is not None and ov_cnt is not None
        assert ov_cnt_host is not None and ov_sync_ev is not None
        r_contig = r_src.contiguous()
        kv_ext.zipact_encode(r_contig, z_dst, ov_host[ov_idx], ov_cnt[ov_idx])
        ov_cnt_host.copy_(ov_cnt[ov_idx], non_blocking=True)
        ov_sync_ev.record(compute_stream)
        ov_sync_ev.synchronize()
        used = int(ov_cnt_host.item())
        cur_cap = int(ov_host[ov_idx].shape[0])
        if used > cur_cap:
            from freetoken.kernel.pinned import alloc_pinned_tensor
            chunk_delta = max(used - prev_used, 1)
            new_cap = max(cur_cap * 2, used + chunk_delta * max(1, rem_chunks) + 1024)
            new_ov = alloc_pinned_tensor(new_cap, 2048, dtype=torch.uint16)
            if prev_used > 0:
                new_ov[:prev_used].copy_(ov_host[ov_idx][:prev_used])
            ov_host[ov_idx] = new_ov
            ov_cnt[ov_idx].fill_(prev_used)
            kv_ext.zipact_encode(r_contig, z_dst, ov_host[ov_idx], ov_cnt[ov_idx])
            ov_cnt_host.copy_(ov_cnt[ov_idx], non_blocking=True)
            ov_sync_ev.record(compute_stream)
            ov_sync_ev.synchronize()
            used = int(ov_cnt_host.item())
            if used > int(ov_host[ov_idx].shape[0]):
                raise RuntimeError(
                    f"ZipAct overflow slab still saturated after expansion ({used} > {ov_host[ov_idx].shape[0]})"
                )
            zipact_overflow_expansions += 1
            if is_embed:
                zipact_embed_expansions += 1
            else:
                zipact_layer_expansions += 1
            logger.warning_rank0(
                f"ZipAct {'embed' if is_embed else 'layer'} overflow slab expanded {cur_cap} -> {new_cap} "
                f"(prev_used={prev_used}, new_used={used})"
            )
        if used > zipact_peak_ov_used:
            zipact_peak_ov_used = used
        return used

    # Ping-pong GPU activation buffers + dedicated full-duplex H2D / D2H streams (skipped when R_vram is resident!)
    compute_stream = engine.stream
    r_gpu: list[torch.Tensor] = []
    act_h2d_stream = None
    act_d2h_stream = None
    h2d_ready: list[torch.cuda.Event] = []
    comp_done: list[torch.cuda.Event] = []
    d2h_done: list[torch.cuda.Event] = []
    if not use_r_vram:
        if use_zip_act:
            _r0 = torch.empty((max_extend, r_dim), dtype=engine.dtype, device=dev)
            r_gpu = [_r0, _r0]
        else:
            r_gpu = [
                torch.empty((max_extend, r_dim), dtype=engine.dtype, device=dev),
                torch.empty((max_extend, r_dim), dtype=engine.dtype, device=dev),
            ]
        act_h2d_stream = getattr(engine, "_lf_h2d_stream", None)
        act_d2h_stream = getattr(engine, "_lf_d2h_stream", None)
        if act_h2d_stream is None:
            act_h2d_stream = torch.cuda.Stream(device=dev)
            act_d2h_stream = torch.cuda.Stream(device=dev)
            engine._lf_h2d_stream = act_h2d_stream
            engine._lf_d2h_stream = act_d2h_stream
        h2d_ready = [torch.cuda.Event(), torch.cuda.Event()]
        comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        d2h_done = [torch.cuda.Event(), torch.cuda.Event()]

    # PLE helpers (only needed for PLE layers, i.e., layer 1)
    from .ple import build_ple_metadata, commit_ngram_context

    # Step 1 prep: MoE Super-Batching across S chunks (16K-32K tokens)
    use_gr_fusion = zipinfer_active()
    layer_times_ms: list[float] = []
    r_final_last: torch.Tensor | None = None
    attn_backend = engine.attn_backend
    hidden_size = int(config.model_config.hidden_size)

    use_sb = False
    sb_chunks = 1
    r_mid_gpu: torch.Tensor | None = None
    x_mlp_gpu: torch.Tensor | None = None
    inj_mlp_gpu: torch.Tensor | None = None
    sb_vmm_slabs = 0
    sb_vmm_restore = 0

    try:
        # Step 0: Embed all chunks into R_vram (0 PCIe!) or Z_host / R_host
        with torch.cuda.stream(compute_stream):
            if use_r_vram:
                assert r_vram is not None
                for off_c, clen_c, batch_c in chunks:
                    with engine.ctx.forward_batch(batch_c):
                        emb = embed_input_ids(model.embed_tokens, batch_c.input_ids, batch_c)
                        r_vram[off_c : off_c + clen_c].copy_(emb.repeat(1, hc_count))
            else:
                emb_ov_used = 0
                if use_zip_act:
                    ov_cnt[0].zero_()
                for c, (off_c, clen_c, batch_c) in enumerate(chunks):
                    b_idx = c & 1
                    if c >= 2:
                        compute_stream.wait_event(d2h_done[b_idx])
                    with engine.ctx.forward_batch(batch_c):
                        emb = embed_input_ids(model.embed_tokens, batch_c.input_ids, batch_c)
                        r_gpu[b_idx][:clen_c].copy_(emb.repeat(1, hc_count))
                        if use_zip_act:
                            emb_ov_used = _encode_zipact_chunk_checked(
                                r_gpu[b_idx][:clen_c],
                                z_gpu[b_idx][: clen_c * blks_per_tok],
                                0,
                                emb_ov_used,
                                C - 1 - c,
                                is_embed=True,
                            )
                    comp_done[b_idx].record(compute_stream)
                    with torch.cuda.stream(act_d2h_stream):
                        act_d2h_stream.wait_event(comp_done[b_idx])
                        if use_zip_act:
                            z_host[off_c * blks_per_tok : (off_c + clen_c) * blks_per_tok].copy_(
                                z_gpu[b_idx][: clen_c * blks_per_tok], non_blocking=True
                            )
                            act_d2h_bytes += clen_c * blks_per_tok * z_stride
                        else:
                            r_host[off_c : off_c + clen_c].copy_(r_gpu[b_idx][:clen_c], non_blocking=True)
                            act_d2h_bytes += clen_c * r_dim * raw_elem_bytes
                        d2h_done[b_idx].record(act_d2h_stream)
        if not use_r_vram:
            # Fence H2D stream behind initial embedding D2H writes
            for b_idx in range(min(C, 2)):
                act_h2d_stream.wait_event(d2h_done[b_idx])

        if moe_superbatch_enabled() and C >= 2:
            free_sb_b, _ = torch.cuda.mem_get_info(dev)
            sb_target = moe_superbatch_target_tokens()
            cand_sb = min(C, max(2, sb_target // max_extend))
            topk_m = int(getattr(config.model_config, "num_experts_per_tok", 8) or 8)
            is_fp8_moe = bool(cache is not None and getattr(cache, "quant_format", "") == "fp8_block")
            # Transient single-layer QSA raw KV reserve at ctx_len (only if qsa_lf_transient_ok)
            qsa_kv_res = (((ctx_len + 63) // 64) * 64 * 2 * 256 * 2 * 2) if qsa_lf_transient_ok else 0
            while cand_sb >= 2:
                need_t = min(total_tokens, cand_sb * max_extend)
                b_rmid = need_t * r_dim * raw_elem_bytes
                b_xmlp = need_t * hidden_size * raw_elem_bytes
                b_inj = need_t * hc_count * raw_elem_bytes
                need_bytes = b_rmid + b_xmlp + b_inj
                # Peak MoE intermediate ic3 ([need_t, topk, H]) + PLE/GDN working set (~900 MiB)
                moe_ws = (need_t * topk_m * hidden_size * raw_elem_bytes) if is_fp8_moe else (256 << 20)
                if vmm_ctrl is not None and free_sb_b >= moe_ws + qsa_kv_res + (900 << 20):
                    sb_b = vmm_ctrl.borrow_transient_vram("lf.sb", need_bytes)
                    if sb_b is not None:
                        sb_u8, sb_vmm_slabs, sb_vmm_restore = sb_b
                        r_mid_gpu = sb_u8[:b_rmid].view(engine.dtype).view(need_t, r_dim)
                        x_mlp_gpu = sb_u8[b_rmid : b_rmid + b_xmlp].view(engine.dtype).view(need_t, hidden_size)
                        inj_mlp_gpu = sb_u8[b_rmid + b_xmlp : need_bytes].view(engine.dtype).view(need_t, hc_count)
                        use_sb = True
                        sb_chunks = cand_sb
                        break
                if free_sb_b >= need_bytes + moe_ws + qsa_kv_res + (900 << 20):
                    use_sb = True
                    sb_chunks = cand_sb
                    r_mid_gpu = torch.empty((need_t, r_dim), dtype=engine.dtype, device=dev)
                    x_mlp_gpu = torch.empty((need_t, hidden_size), dtype=engine.dtype, device=dev)
                    inj_mlp_gpu = torch.empty((need_t, hc_count), dtype=engine.dtype, device=dev)
                    break
                cand_sb //= 2

        with torch.cuda.stream(compute_stream):
            if use_sb and not use_r_vram:
                for b_idx in range(min(C, 2)):
                    compute_stream.wait_event(d2h_done[b_idx])
            if cache is not None and cache.prefill_overlap:
                cache.begin_prefill()

            for lid, layer in enumerate(layers):
                tl0 = time.perf_counter()
                is_last_layer = (lid == num_layers - 1)
                has_ple = (layer.ple is not None)
                is_qsa = (not layer._is_linear)
                if is_qsa and qsa_lf_transient_ok and hasattr(attn_backend, "begin_layer_first_qsa"):
                    # At 1M BF16, release 150 MiB double-buffer before Raw SL-VRAM (2.00 GiB) allocates,
                    # so Raw SL-VRAM gets +150 MiB headroom and run_zip_bf16_blob_prefill re-sizes to 75 MiB!
                    if total_tokens >= 1048576 and cache is not None and getattr(cache, "_zip_bf16_pf_scratch", None) is not None:
                        if getattr(attn_backend, "_lf_raw_k", None) is None:
                            cache._zip_bf16_pf_scratch = None
                            torch.cuda.synchronize(dev)
                            torch.cuda.empty_cache()
                    attn_backend.begin_layer_first_qsa(lid, ctx_len)

                # Kick off chunk 0 H2D FIRST (host fallback only) before lid+1 expert prefetch
                cur_ov = lid & 1
                nxt_ov = (lid + 1) & 1
                layer_ov_used = 0
                if use_zip_act and not is_last_layer:
                    ov_cnt[nxt_ov].zero_()
                if (not use_r_vram) and (not use_sb):
                    off0, clen0, _ = chunks[0]
                    with torch.cuda.stream(act_h2d_stream):
                        if use_zip_act:
                            z_gpu[0][: clen0 * blks_per_tok].copy_(
                                z_host[off0 * blks_per_tok : (off0 + clen0) * blks_per_tok], non_blocking=True
                            )
                            act_h2d_bytes += clen0 * blks_per_tok * z_stride
                        else:
                            r_gpu[0][:clen0].copy_(r_host[off0 : off0 + clen0], non_blocking=True)
                            act_h2d_bytes += clen0 * r_dim * raw_elem_bytes
                        h2d_ready[0].record(act_h2d_stream)

                # Prefetch layer lid + overlap next layer lid+1 while all C chunks run!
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
                    assert r_mid_gpu is not None and x_mlp_gpu is not None and inj_mlp_gpu is not None
                    for cs in range(0, C, sb_chunks):
                        ce = min(cs + sb_chunks, C)
                        g_start = chunks[cs][0]
                        g_end = chunks[ce - 1][0] + chunks[ce - 1][1]
                        t_super = g_end - g_start

                        # Kick off first chunk H2D of this macro-group on act_h2d_stream (host fallback only)
                        off_cs, clen_cs, _ = chunks[cs]
                        if not use_r_vram:
                            with torch.cuda.stream(act_h2d_stream):
                                if cs > 0:
                                    act_h2d_stream.wait_event(d2h_done[0])
                                    act_h2d_stream.wait_event(d2h_done[1])
                                if use_zip_act:
                                    z_gpu[0][: clen_cs * blks_per_tok].copy_(
                                        z_host[off_cs * blks_per_tok : (off_cs + clen_cs) * blks_per_tok], non_blocking=True
                                    )
                                    act_h2d_bytes += clen_cs * blks_per_tok * z_stride
                                else:
                                    r_gpu[0][:clen_cs].copy_(r_host[off_cs : off_cs + clen_cs], non_blocking=True)
                                    act_h2d_bytes += clen_cs * r_dim * raw_elem_bytes
                                h2d_ready[0].record(act_h2d_stream)

                        # Stage 1: Exact chronological Attention / GDN / PLE + mlp_hc.mix per chunk
                        for loc_i, c in enumerate(range(cs, ce)):
                            b_idx = loc_i & 1
                            nxt = b_idx ^ 1
                            off_c, clen_c, batch_c = chunks[c]
                            loc0 = off_c - g_start
                            loc1 = loc0 + clen_c
                            if use_r_vram:
                                assert r_vram is not None
                                r_in = r_vram[off_c : off_c + clen_c]
                            else:
                                if c + 1 < ce:
                                    off_n, clen_n, _ = chunks[c + 1]
                                    with torch.cuda.stream(act_h2d_stream):
                                        if loc_i >= 1:
                                            act_h2d_stream.wait_event(comp_done[nxt])
                                        if use_zip_act:
                                            z_gpu[nxt][: clen_n * blks_per_tok].copy_(
                                                z_host[off_n * blks_per_tok : (off_n + clen_n) * blks_per_tok], non_blocking=True
                                            )
                                            act_h2d_bytes += clen_n * blks_per_tok * z_stride
                                        else:
                                            r_gpu[nxt][:clen_n].copy_(r_host[off_n : off_n + clen_n], non_blocking=True)
                                            act_h2d_bytes += clen_n * r_dim * raw_elem_bytes
                                        h2d_ready[nxt].record(act_h2d_stream)

                                compute_stream.wait_event(h2d_ready[b_idx])
                                r_in = r_gpu[b_idx][:clen_c]
                                if use_zip_act:
                                    kv_ext.zipact_decode(z_gpu[b_idx][: clen_c * blks_per_tok], ov_host[cur_ov], r_in)

                            if has_ple:
                                with engine.ctx.forward_batch(batch_c), lm.forward_host_ctx(batch_c, False):
                                    ple_meta = build_ple_metadata(batch_c, layer.ple.args, dev)
                                    layer.ple.start_prefetch(batch_c, ple_meta)
                                    h_cur = r_in + layer.ple.forward(r_in, batch_c)
                                    b_in, inj_a = layer.attn_hyper_connection.mix(h_cur)
                                    b_out = layer.linear_attn.forward(b_in) if layer._is_linear else layer.self_attn.forward(b_in, batch_c)
                                    if use_gr_fusion:
                                        h_mid, mlp_rn = layer.attn_hyper_connection.combine_and_rmsnorm(
                                            h_cur,
                                            b_out,
                                            inj_a,
                                            layer.mlp_hyper_connection.hc_norm,
                                            out=r_mid_gpu[loc0:loc1],
                                        )
                                        x_m, inj_m = layer.mlp_hyper_connection.mix_from_normed(mlp_rn)
                                    else:
                                        h_mid = layer.attn_hyper_connection.combine(h_cur, b_out, inj_a)
                                        x_m, inj_m = layer.mlp_hyper_connection.mix(h_mid)
                                    commit_ngram_context(ple_meta, getattr(batch_c, "fla_metadata", None))
                            else:
                                with engine.ctx.forward_batch(batch_c):
                                    b_in, inj_a = layer.attn_hyper_connection.mix(r_in)
                                    b_out = layer.linear_attn.forward(b_in) if layer._is_linear else layer.self_attn.forward(b_in, batch_c)
                                    if use_gr_fusion:
                                        h_mid, mlp_rn = layer.attn_hyper_connection.combine_and_rmsnorm(
                                            r_in,
                                            b_out,
                                            inj_a,
                                            layer.mlp_hyper_connection.hc_norm,
                                            out=r_mid_gpu[loc0:loc1],
                                        )
                                        x_m, inj_m = layer.mlp_hyper_connection.mix_from_normed(mlp_rn)
                                    else:
                                        h_mid = layer.attn_hyper_connection.combine(r_in, b_out, inj_a)
                                        x_m, inj_m = layer.mlp_hyper_connection.mix(h_mid)

                            if h_mid.data_ptr() != r_mid_gpu[loc0:loc1].data_ptr():
                                r_mid_gpu[loc0:loc1].copy_(h_mid)
                            x_mlp_gpu[loc0:loc1].copy_(x_m)
                            inj_mlp_gpu[loc0:loc1].copy_(inj_m)
                            if not use_r_vram:
                                comp_done[b_idx].record(compute_stream)

                        # Stage 2: ONE single super-batched MoE forward over ALL t_super tokens!
                        with engine.ctx.forward_batch(chunks[cs][2]):
                            y_mlp_all = layer.mlp.forward(x_mlp_gpu[:t_super])

                        # Stage 3: mlp_hc.combine + spec_sink + R_vram HBM write or async D2H writeback per chunk
                        for loc_i, c in enumerate(range(cs, ce)):
                            b_idx = loc_i & 1
                            off_c, clen_c, batch_c = chunks[c]
                            loc0 = off_c - g_start
                            loc1 = loc0 + clen_c
                            if (not use_r_vram) and loc_i >= 2 and not is_last_layer:
                                compute_stream.wait_event(d2h_done[b_idx])
                            with engine.ctx.forward_batch(batch_c):
                                r_out = layer.mlp_hyper_connection.combine(
                                    r_mid_gpu[loc0:loc1], y_mlp_all[loc0:loc1], inj_mlp_gpu[loc0:loc1]
                                )

                            if full_spec_sink is not None and lid in full_spec_sink.wanted_layers:
                                ov_lo = max(off_c, spec_win_start)
                                ov_hi = min(off_c + clen_c, total_tokens)
                                if ov_lo < ov_hi:
                                    src_win = r_out[ov_lo - off_c : ov_hi - off_c]
                                    col = full_spec_sink.cols[lid]
                                    h_dim = full_spec_sink.hidden
                                    dst_win = full_spec_sink.aux[
                                        ov_lo - spec_win_start : ov_hi - spec_win_start,
                                        col * h_dim : (col + 1) * h_dim,
                                    ]
                                    if hc_count > 1:
                                        dst_win.copy_(src_win.view(src_win.shape[0], hc_count, h_dim).float().mean(1))
                                    else:
                                        dst_win.copy_(src_win)
                                    full_spec_sink.got.add(lid)
                            elif c == C - 1 and batch_c.features is not None and lid in batch_c.features.wanted_layers:
                                batch_c.features.layer_output(lid, r_out, num_streams=hc_count)

                            if not is_last_layer:
                                if use_r_vram:
                                    assert r_vram is not None
                                    r_vram[off_c : off_c + clen_c].copy_(r_out)
                                else:
                                    if use_zip_act:
                                        layer_ov_used = _encode_zipact_chunk_checked(
                                            r_out,
                                            z_gpu[b_idx][: clen_c * blks_per_tok],
                                            nxt_ov,
                                            layer_ov_used,
                                            C - 1 - c,
                                            is_embed=False,
                                        )
                                    else:
                                        r_gpu[b_idx][:clen_c].copy_(r_out)
                                    comp_done[b_idx].record(compute_stream)
                                    with torch.cuda.stream(act_d2h_stream):
                                        act_d2h_stream.wait_event(comp_done[b_idx])
                                        if use_zip_act:
                                            z_host[off_c * blks_per_tok : (off_c + clen_c) * blks_per_tok].copy_(
                                                z_gpu[b_idx][: clen_c * blks_per_tok], non_blocking=True
                                            )
                                            act_d2h_bytes += clen_c * blks_per_tok * z_stride
                                        else:
                                            r_host[off_c : off_c + clen_c].copy_(r_gpu[b_idx][:clen_c], non_blocking=True)
                                            act_d2h_bytes += clen_c * r_dim * raw_elem_bytes
                                        d2h_done[b_idx].record(act_d2h_stream)
                            else:
                                if c == C - 1:
                                    if full_spec_sink is not None:
                                        full_spec_sink.final_hidden(r_out)
                                    elif batch_c.features is not None:
                                        batch_c.features.final_hidden(r_out)
                                    r_final_last = r_out[-1:].contiguous()
                                if not use_r_vram:
                                    comp_done[b_idx].record(compute_stream)
                                    d2h_done[b_idx].record(compute_stream)

                    if (not use_r_vram) and (not is_last_layer):
                        act_h2d_stream.wait_event(d2h_done[0])
                        act_h2d_stream.wait_event(d2h_done[1])
                else:
                    # Inner loop over chunks c = 0..C-1 (in-place HBM when R_vram, else full-duplex ping-pong!)
                    for c, (off_c, clen_c, batch_c) in enumerate(chunks):
                        b_idx = c & 1
                        nxt = (c + 1) & 1

                        if use_r_vram:
                            assert r_vram is not None
                            r_in = r_vram[off_c : off_c + clen_c]
                        else:
                            # Pipeline next chunk's H2D while computing chunk c!
                            if c + 1 < C:
                                off_n, clen_n, _ = chunks[c + 1]
                                with torch.cuda.stream(act_h2d_stream):
                                    if c >= 1:
                                        act_h2d_stream.wait_event(d2h_done[nxt])
                                    if use_zip_act:
                                        z_gpu[nxt][: clen_n * blks_per_tok].copy_(
                                            z_host[off_n * blks_per_tok : (off_n + clen_n) * blks_per_tok], non_blocking=True
                                        )
                                        act_h2d_bytes += clen_n * blks_per_tok * z_stride
                                    else:
                                        r_gpu[nxt][:clen_n].copy_(r_host[off_n : off_n + clen_n], non_blocking=True)
                                        act_h2d_bytes += clen_n * r_dim * raw_elem_bytes
                                    h2d_ready[nxt].record(act_h2d_stream)

                            compute_stream.wait_event(h2d_ready[b_idx])
                            r_in = r_gpu[b_idx][:clen_c]
                            if use_zip_act:
                                kv_ext.zipact_decode(z_gpu[b_idx][: clen_c * blks_per_tok], ov_host[cur_ov], r_in)

                        if has_ple:
                            with engine.ctx.forward_batch(batch_c), lm.forward_host_ctx(batch_c, False):
                                ple_meta = build_ple_metadata(batch_c, layer.ple.args, dev)
                                layer.ple.start_prefetch(batch_c, ple_meta)
                                r_out = layer.forward(r_in, batch_c)
                                commit_ngram_context(ple_meta, getattr(batch_c, "fla_metadata", None))
                        else:
                            with engine.ctx.forward_batch(batch_c):
                                r_out = layer.forward(r_in, batch_c)

                        if full_spec_sink is not None and lid in full_spec_sink.wanted_layers:
                            ov_lo = max(off_c, spec_win_start)
                            ov_hi = min(off_c + clen_c, total_tokens)
                            if ov_lo < ov_hi:
                                src_win = r_out[ov_lo - off_c : ov_hi - off_c]
                                col = full_spec_sink.cols[lid]
                                h_dim = full_spec_sink.hidden
                                dst_win = full_spec_sink.aux[
                                    ov_lo - spec_win_start : ov_hi - spec_win_start,
                                    col * h_dim : (col + 1) * h_dim,
                                ]
                                if hc_count > 1:
                                    dst_win.copy_(src_win.view(src_win.shape[0], hc_count, h_dim).float().mean(1))
                                else:
                                    dst_win.copy_(src_win)
                                full_spec_sink.got.add(lid)
                        elif c == C - 1 and batch_c.features is not None and lid in batch_c.features.wanted_layers:
                            batch_c.features.layer_output(lid, r_out, num_streams=hc_count)

                        if not is_last_layer:
                            if use_r_vram:
                                if r_out.data_ptr() != r_in.data_ptr():
                                    r_in.copy_(r_out)
                            else:
                                if use_zip_act:
                                    layer_ov_used = _encode_zipact_chunk_checked(
                                        r_out,
                                        z_gpu[b_idx][: clen_c * blks_per_tok],
                                        nxt_ov,
                                        layer_ov_used,
                                        C - 1 - c,
                                        is_embed=False,
                                    )
                                elif r_out.data_ptr() != r_in.data_ptr():
                                    r_in.copy_(r_out)
                                comp_done[b_idx].record(compute_stream)
                                with torch.cuda.stream(act_d2h_stream):
                                    act_d2h_stream.wait_event(comp_done[b_idx])
                                    if use_zip_act:
                                        z_host[off_c * blks_per_tok : (off_c + clen_c) * blks_per_tok].copy_(
                                            z_gpu[b_idx][: clen_c * blks_per_tok], non_blocking=True
                                        )
                                        act_d2h_bytes += clen_c * blks_per_tok * z_stride
                                    else:
                                        r_host[off_c : off_c + clen_c].copy_(r_gpu[b_idx][:clen_c], non_blocking=True)
                                        act_d2h_bytes += clen_c * r_dim * raw_elem_bytes
                                    d2h_done[b_idx].record(act_d2h_stream)
                        else:
                            # Last layer: no D2H needed! Just capture the very last token's hidden state!
                            if c == C - 1:
                                if full_spec_sink is not None:
                                    full_spec_sink.final_hidden(r_out)
                                elif batch_c.features is not None:
                                    batch_c.features.final_hidden(r_out)
                                r_final_last = r_out[-1:].contiguous()
                            if not use_r_vram:
                                comp_done[b_idx].record(compute_stream)
                                d2h_done[b_idx].record(compute_stream)

                    # Fence next layer's H2D behind all D2H writes of this layer
                    if (not use_r_vram) and (not is_last_layer):
                        act_h2d_stream.wait_event(d2h_done[(C - 1) & 1])
                        if C >= 2:
                            act_h2d_stream.wait_event(d2h_done[(C - 2) & 1])

                if is_qsa and qsa_lf_transient_ok and hasattr(attn_backend, "end_layer_first_qsa"):
                    attn_backend.end_layer_first_qsa(lid)
                if cache is not None:
                    cache._pinned_layer_first_views = None
                    cache.release_prefill_layer(lid)

                layer_times_ms.append(round((time.perf_counter() - tl0) * 1000.0, 2))

            # Step 2: Final HC mixer + LM head on the single final token!
            assert r_final_last is not None
            _, _, last_batch = chunks[-1]
            with engine.ctx.forward_batch(last_batch):
                x_last = model.hyper_connection_mixer.mix(r_final_last)[0]
                last_logits = lm.lm_head.logits(x_last)
            if spec_runner is not None:
                nt = torch.argmax(last_logits[-1:], dim=-1).to(torch.int32)
                spec_runner.on_prefill(full_spec_batch if full_spec_batch is not None else last_batch, nt)
    finally:
        if getattr(attn_backend, "_lf_raw_k", None) is not None:
            resolved_transient_kv_mode = "raw"
        elif getattr(attn_backend, "_lf_zip_k", None) is not None:
            resolved_transient_kv_mode = "zipkv4"
        elif hasattr(attn_backend, "begin_layer_first_qsa"):
            resolved_transient_kv_mode = "host_fallback"
        else:
            resolved_transient_kv_mode = "none"
        res_mode = "vmm_vram" if use_r_vram else ("zipact" if use_zip_act else "raw_bf16")
        engine._last_lf_zipact_stats = {
            "enabled": bool(use_zip_act),
            "zip_act_requested": bool(zip_act_requested),
            "zip_act_resolved_mode": res_mode,
            "free_vram_before_prefill_gib": round(free_pf_b / 2**30, 3),
            "resolved_transient_kv_mode": resolved_transient_kv_mode,
            "activation_h2d_bytes": int(act_h2d_bytes),
            "activation_d2h_bytes": int(act_d2h_bytes),
            "activation_staging_bytes": int(act_h2d_bytes + act_d2h_bytes),
            "initial_ov_cap": int(init_ov_cap),
            "final_ov_caps": [int(ov_host[0].shape[0]), int(ov_host[1].shape[0])] if ov_host is not None else [],
            "overflow_expansions": int(zipact_overflow_expansions),
            "embed_expansions": int(zipact_embed_expansions),
            "layer_expansions": int(zipact_layer_expansions),
            "peak_ov_used": int(zipact_peak_ov_used),
        }
        if cache is not None:
            cache._pinned_layer_first_views = None
            if hasattr(cache, "_zip_bf16_pf_scratch"):
                cache._zip_bf16_pf_scratch = None
            if hasattr(cache, "_zipmp_moe_pf_scratch"):
                cache._zipmp_moe_pf_scratch = None
        r_mid_gpu = None
        x_mlp_gpu = None
        inj_mlp_gpu = None
        if hasattr(attn_backend, "free_layer_first_qsa"):
            attn_backend.free_layer_first_qsa()
        r_vram = None
        if vmm_ctrl is not None and sb_vmm_slabs > 0:
            vmm_ctrl.release_transient_vram("lf.sb", sb_vmm_slabs, sb_vmm_restore)
        if vmm_ctrl is not None and vmm_borrowed_slabs > 0:
            vmm_ctrl.release_transient_vram("lf.residual", vmm_borrowed_slabs, vmm_restore_moe_slots)

    torch.cuda.synchronize(dev)
    lf_ms = (time.perf_counter() - t_lf_start) * 1000.0
    logger.info_rank0(
        f"Layer-First Prefill: ctx={ctx_len} (new={total_tokens}, cached={start_offset}), C={C}, "
        f"residual={res_mode}, sb={sb_chunks if use_sb else 1}, kv={resolved_transient_kv_mode}, "
        f"act_pcie={(act_h2d_bytes + act_d2h_bytes) / 2**20:.1f} MiB, {lf_ms:.1f} ms "
        f"({total_tokens / max(lf_ms / 1000.0, 1e-6):.0f} tok/s)"
    )
    return last_logits, total_tokens, layer_times_ms
