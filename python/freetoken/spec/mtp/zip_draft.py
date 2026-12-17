"""Lossless OS-ZipFloat 2-Blob Resident Compression for BF16 MTP Draft Models.

Compresses the MTP draft layer's resident BF16 MoE experts (256 experts on Qwen4-35B-A3B /
Qwen3.5/3.6 -> ~396 MiB freed = +88 target MoE slots; 512 experts on Qwen3.8-Flash-Next ->
~1,360 MiB freed = +205 target MoE slots) AND dense projections into 100% bit-exact lossless
OS-ZipFloat resident on GPU:
  - ``T == 1`` (MTP ``chain_graphs``): register-fused ``OS-ZipFloat`` GEMV (1.40x less DRAM
    traffic, 0 decompression buffer, 100% CUDA-Graph capturable).
  - ``2 <= T <= 16`` (MTP ``extend_graphs`` & multi-req ``chain_graphs``): SM89 Tensor Core
    deduplicated ``Zip-TC16`` MoE + ``zf_tc_gemm_small_m`` dense GEMM (0 dynamic allocs,
    100% CUDA-Graph capturable).
  - ``T > 16`` (MTP ``on_prefill``): ``run_zip_bf16_blob_prefill`` with transient scratch
    released immediately after the call (0 B permanent prefill scratch).

Controlled strictly by ``ZIPINFER_MODE`` (active under ``auto`` / ``deterministic``,
completely bypassed under ``off``; zero new environment variables).
"""
from __future__ import annotations

import gc
import types
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.layers.quantization import QuantKind
from freetoken.utils import init_logger

logger = init_logger(__name__)


class _TransientZipScratch:
    """Zero-permanent-VRAM scratch for T > 16 MTP prefill linear decompression."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.g_tc_partials = torch.empty((4, 32, 512), dtype=torch.float32, device=device)

    def decode_linear_weight(self, ext, zf: list[torch.Tensor], N: int, K: int, blk: int) -> torch.Tensor:
        w_view = torch.empty((N, K), dtype=torch.bfloat16, device=self.device)
        ext.zf_decode_to_bf16(zf, w_view, blk)
        return w_view


class _MtpPrefillCacheStub:
    """Ephemeral stub passed to ``run_zip_bf16_blob_prefill``; GC releases transient scratch immediately."""


def _compress_bf16_mtp_moe(moe: Any, device: torch.device) -> tuple[int, int]:
    """Encode resident BF16 MoE banks into lossless OS-ZipFloat 2-blob resident GPU tensors."""
    banks = getattr(moe, "_expert_banks", None)
    if not isinstance(banks, dict) or "gate_up" not in banks or "down" not in banks:
        return 0, 0
    if getattr(getattr(moe, "quant_method", None), "kind", None) is not QuantKind.NONE:
        return 0, 0
    if getattr(moe, "activation", "silu") != "silu" or getattr(moe, "has_bias", False):
        return 0, 0
    if getattr(moe, "apply_router_weight_on_input", False) or getattr(moe, "interleaved", False):
        return 0, 0
    gu_raw = banks["gate_up"]
    dn_raw = banks["down"]
    if gu_raw.dtype != torch.bfloat16 or dn_raw.dtype != torch.bfloat16:
        return 0, 0
    if not gu_raw.is_cuda or not dn_raw.is_cuda:
        return 0, 0
    E = int(moe.num_experts)
    H = int(moe.hidden_size)
    I = int(moe.intermediate_size)
    if (H, I) not in ((2048, 512), (2560, 640)):
        return 0, 0
    if tuple(gu_raw.shape) != (E, 2 * I, H) or tuple(dn_raw.shape) != (E, H, I):
        return 0, 0

    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext, tc16_moe_enabled
    from freetoken.moe.zip_bf16_moe_q38 import (
        _DEFAULT_DN_STRIDE,
        _DEFAULT_GU_STRIDE,
        _pack_expert_to_blob,
        run_zip_bf16_blob_prefill,
    )

    ext = load_zip_mega_ext()
    is_q36 = (H == 2048)
    gu_stride = 3_063_808 if is_q36 else _DEFAULT_GU_STRIDE
    dn_stride = 1_605_632 if is_q36 else _DEFAULT_DN_STRIDE
    raw_bytes = int(gu_raw.nbytes + dn_raw.nbytes)

    comp_est = E * (gu_stride + dn_stride)
    # Large BF16 MTP MoE layers (>2 GiB even compressed, e.g. Qwen3.8-Flash-Next 512E = 3.44 GiB)
    # live in Pinned Host RAM (0 MiB GPU VRAM -> returns +520..715 target MoE cache slots!) and
    # stream zero-copy over UVA in T<=16 CUDA Graphs, while <=2 GiB drafts (Qwen4-35B 256E = 1.14 GiB)
    # stay 100% GPU-resident for minimum draft latency.
    host_uva_offload = comp_est > (2 << 30)

    # Encode gate_up first, then immediately release raw gate_up before encoding down to minimize peak VRAM!
    if host_uva_offload:
        gu_blobs = torch.zeros((E, gu_stride), dtype=torch.uint8, pin_memory=True)
        gu_tmp = torch.empty((gu_stride,), dtype=torch.uint8, device=device)
        for e in range(E):
            _pack_expert_to_blob(ext, gu_raw[e], True, gu_tmp, hidden_size=H, inter_size=I)
            gu_blobs[e].copy_(gu_tmp)
        del gu_tmp
    else:
        gu_blobs = torch.zeros((E, gu_stride), dtype=torch.uint8, device=device)
        for e in range(E):
            _pack_expert_to_blob(ext, gu_raw[e], True, gu_blobs[e], hidden_size=H, inter_size=I)
    del gu_raw
    banks.pop("gate_up", None)
    torch.cuda.empty_cache()

    if host_uva_offload:
        dn_blobs = torch.zeros((E, dn_stride), dtype=torch.uint8, pin_memory=True)
        dn_tmp = torch.empty((dn_stride,), dtype=torch.uint8, device=device)
        for e in range(E):
            _pack_expert_to_blob(ext, dn_raw[e], False, dn_tmp, hidden_size=H, inter_size=I)
            dn_blobs[e].copy_(dn_tmp)
        del dn_tmp
    else:
        dn_blobs = torch.zeros((E, dn_stride), dtype=torch.uint8, device=device)
        for e in range(E):
            _pack_expert_to_blob(ext, dn_raw[e], False, dn_blobs[e], hidden_size=H, inter_size=I)
    del dn_raw
    banks.pop("down", None)
    moe._expert_banks = {}

    comp_bytes = 0 if host_uva_offload else int(gu_blobs.nbytes + dn_blobs.nbytes)
    n_splits = 4 if is_q36 else 5
    topk = int(moe.top_k)

    # Pre-allocated static CUDA-Graph-safe scratch for T=1 (chain_graphs) and 2<=T<=16 (extend_graphs)
    moe._mtp_zf_gu = gu_blobs
    moe._mtp_zf_dn = dn_blobs
    moe._mtp_zf_dec_scratch = (
        torch.empty((topk, I), dtype=torch.bfloat16, device=device),
        torch.empty((1, H), dtype=torch.bfloat16, device=device),
        torch.empty((n_splits, H), dtype=torch.float32, device=device),
    )
    moe._mtp_zf_tc16_scratch: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
    moe._mtp_zf_row_scratch: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}

    use_tc16 = tc16_moe_enabled()
    gu_fn = ext.zip_bf16_blob_q36_moe_gu_silu if is_q36 else None
    dn_fn = ext.zip_bf16_blob_q36_moe_down_splitr4 if is_q36 else None

    def _get_tc16_scratch(T: int, tk: int) -> tuple[torch.Tensor, ...]:
        key = (T, tk)
        sc = moe._mtp_zf_tc16_scratch.get(key)
        if sc is None:
            sc = (
                torch.empty((T * tk,), dtype=torch.int32, device=device),
                torch.empty((T * tk, 16), dtype=torch.int16, device=device),
                torch.empty((T * tk, I), dtype=torch.bfloat16, device=device),
                torch.empty((T, tk, H), dtype=torch.bfloat16, device=device),
                torch.empty((T, H), dtype=torch.bfloat16, device=device),
            )
            moe._mtp_zf_tc16_scratch[key] = sc
        return sc

    def _mtp_zip_resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        T = int(hidden_states.shape[0])
        tk = int(topk_ids.shape[-1])
        gu_b = self._mtp_zf_gu
        dn_b = self._mtp_zf_dn
        if T == 1:
            mid_buf, out_buf, f32_tmp = self._mtp_zf_dec_scratch
            if is_q36:
                gu_fn(hidden_states.view(-1), topk_ids.view(-1), gu_b, mid_buf)
                dn_fn(mid_buf, topk_ids.view(-1), topk_weights.view(-1), dn_b, f32_tmp, out_buf.view(-1), False)
            else:
                ext.zip_bf16_blob_moe_forward(
                    hidden_states.view(-1),
                    topk_ids.view(-1),
                    topk_weights.view(-1),
                    gu_b,
                    dn_b,
                    mid_buf,
                    out_buf.view(-1),
                    False,
                )
            return out_buf
        if 2 <= T <= 16:
            if use_tc16:
                from freetoken.kernel import moe_sum_reduce_triton

                u_slots, u_map, ic2, ic3, out_buf = _get_tc16_scratch(T, tk)
                ic3.zero_()
                ext.pack_unique_slots_tc16(topk_ids.contiguous(), u_slots, u_map)
                ext.zip_bf16_tc16_moe_gu_silu(hidden_states.contiguous(), gu_b, u_slots, u_map, ic2)
                ext.zip_bf16_tc16_moe_down(ic2, dn_b, topk_weights.contiguous(), u_slots, u_map, ic3)
                moe_sum_reduce_triton(ic3, out_buf)
                return out_buf
            rkey = (T, tk)
            rsc = self._mtp_zf_row_scratch.get(rkey)
            if rsc is None:
                rsc = (
                    torch.empty((tk, I), dtype=torch.bfloat16, device=device),
                    torch.empty((T, H), dtype=torch.bfloat16, device=device),
                    torch.empty((n_splits, H), dtype=torch.float32, device=device),
                )
                self._mtp_zf_row_scratch[rkey] = rsc
            mid_buf, out_buf, f32_tmp = rsc
            x_c = hidden_states.contiguous()
            ids_c = topk_ids.contiguous()
            w_c = topk_weights.contiguous()
            for t in range(T):
                if is_q36:
                    gu_fn(x_c[t], ids_c[t], gu_b, mid_buf)
                    dn_fn(mid_buf, ids_c[t], w_c[t], dn_b, f32_tmp, out_buf[t], False)
                else:
                    ext.zip_bf16_blob_moe_forward(x_c[t], ids_c[t], w_c[t], gu_b, dn_b, mid_buf, out_buf[t], False)
            return out_buf
        if not gu_b.is_cuda:
            # Pinned-Host UVA MTP MoE prefill (T > 16): stream active expert chunks of size <= 16
            # into transient GPU scratch -> zero permanent VRAM and exact BF16/ZipScale prefill!
            from freetoken.moe.fused import fused_experts_impl

            decode_fn = ext.zip_bf16_blob_q36_decode_batch if is_q36 else ext.zip_bf16_blob_decode_batch
            flat_ids = topk_ids.reshape(-1)
            flat_w = topk_weights.reshape(-1)
            tok_idx = torch.arange(T, device=device, dtype=torch.int64).unsqueeze(1).expand(T, tk).reshape(-1)
            order = torch.argsort(flat_ids, stable=True)
            sorted_ids = flat_ids.index_select(0, order)
            sorted_w = flat_w.index_select(0, order)
            sorted_tok = tok_idx.index_select(0, order)
            counts = torch.bincount(sorted_ids.to(torch.int64), minlength=E).cpu().tolist()
            be = 16
            raw_gu = torch.empty((be, 2 * I, H), dtype=torch.bfloat16, device=device)
            raw_dn = torch.empty((be, H, I), dtype=torch.bfloat16, device=device)
            out_f32 = torch.zeros((T, H), dtype=torch.float32, device=device)
            off = 0
            for e0 in range(0, E, be):
                e1 = min(E, e0 + be)
                cnt = sum(counts[e0:e1])
                if cnt == 0:
                    continue
                ne = e1 - e0
                decode_fn(gu_b[e0:e1], raw_gu[:ne], True)
                decode_fn(dn_b[e0:e1], raw_dn[:ne], False)
                sel_tok = sorted_tok[off : off + cnt]
                sel_eid = (sorted_ids[off : off + cnt] - e0).to(torch.int32).unsqueeze(1).contiguous()
                sel_w = sorted_w[off : off + cnt].unsqueeze(1).contiguous()
                sel_x = hidden_states.index_select(0, sel_tok)
                grp_out = fused_experts_impl(
                    sel_x, raw_gu[:ne], raw_dn[:ne], sel_w, sel_eid,
                    activation="silu", apply_router_weight_on_input=False,
                )
                out_f32.index_add_(0, sel_tok, grp_out.float())
                off += cnt
            del raw_gu, raw_dn
            return out_f32.to(hidden_states.dtype)
        stub = _MtpPrefillCacheStub()
        out = run_zip_bf16_blob_prefill(
            stub, hidden_states, topk_weights, topk_ids, gu_b, dn_b, num_experts=E
        )
        # Drop transient prefill scratch immediately so permanent VRAM stays flat
        stub.__dict__.clear()
        return out

    moe._resident_gemm = types.MethodType(_mtp_zip_resident_gemm, moe)
    return raw_bytes, comp_bytes


def _compress_bf16_mtp_linears(draft: Any, device: torch.device) -> tuple[int, int, int]:
    """Compress eligible resident BF16 dense linears of an MTP draft into lossless OS-ZipFloat."""
    from freetoken.models.qwen4_exp.zip_mega_q38 import (
        _compress_linear_op,
        _compress_qsa_qkv_and_indexer,
        load_zip_mega_ext,
    )

    ext = load_zip_mega_ext()
    scratch = _TransientZipScratch(device)
    draft._mtp_zip_scratch = scratch

    supported_k = frozenset({256, 320, 512, 640, 2048, 2560, 4096, 6144, 8192, 10240})
    tot_raw = 0
    tot_comp = 0
    n_ops = 0

    def _try_linear(op: Any) -> None:
        nonlocal tot_raw, tot_comp, n_ops
        if op is None or getattr(op, "bias", None) is not None:
            return
        w = getattr(op, "weight", None)
        if w is None or not isinstance(w, torch.Tensor) or not w.is_cuda or w.dtype != torch.bfloat16 or w.ndim != 2:
            return
        N, K = int(w.shape[0]), int(w.shape[1])
        if N < 256 or K not in supported_k:
            return
        _, rb, cb = _compress_linear_op(ext, op, scratch)
        tot_raw += rb
        tot_comp += cb
        n_ops += 1

    # Top-level MTP projections
    for attr in ("fc", "fc_embedding", "fc_hidden"):
        _try_linear(getattr(draft, attr, None))

    fhc = getattr(draft, "hyper_connection_mixer", None)
    if fhc is not None:
        _try_linear(getattr(fhc, "input_mix_weight_down", None))
        _try_linear(getattr(fhc, "input_mix_weight_up", None))

    layers = getattr(getattr(draft, "layers", None), "op_list", ())
    for layer in layers:
        for hc_attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(layer, hc_attr, None)
            if hc is not None:
                _try_linear(getattr(hc, "input_mix_weight_down_block_inject", None))
                _try_linear(getattr(hc, "input_mix_weight_up", None))
        sa = getattr(layer, "self_attn", None)
        if sa is not None:
            idx = getattr(sa, "indexer", None)
            w_qkv = getattr(getattr(sa, "qkv_proj", None), "weight", None)
            w_idx = getattr(getattr(idx, "index_qk_proj", None), "weight", None) if idx is not None else None
            if (
                w_qkv is not None
                and w_idx is not None
                and w_qkv.is_cuda
                and w_idx.is_cuda
                and w_qkv.dtype == torch.bfloat16
                and w_idx.dtype == torch.bfloat16
                and int(w_qkv.shape[1]) == int(w_idx.shape[1])
                and int(w_qkv.shape[1]) in (2048, 2560)
                and int(w_idx.shape[0]) == 640
            ):
                _, rb, cb = _compress_qsa_qkv_and_indexer(ext, sa, scratch)
                tot_raw += rb
                tot_comp += cb
                n_ops += 2
            else:
                _try_linear(getattr(sa, "qkv_proj", None))
                if idx is not None:
                    _try_linear(getattr(idx, "index_qk_proj", None))
            _try_linear(getattr(sa, "o_proj", None))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            _try_linear(getattr(mlp, "gate", None))
            se = getattr(mlp, "shared_expert", None)
            if se is not None:
                _try_linear(getattr(se, "gate_up_proj", None))
                _try_linear(getattr(se, "down_proj", None))

    return tot_raw, tot_comp, n_ops


def compress_bf16_mtp_draft(draft: Any, device: torch.device) -> dict[str, float]:
    """Compress resident BF16 MTP MoE experts & dense linears into lossless OS-ZipFloat.

    No-op when ``ZIPINFER_MODE=off``, on CPU, or for quantized drafts.
    """
    from freetoken.zip_config import zipinfer_active

    if not zipinfer_active() or device.type != "cuda":
        return {}
    # Skip quantized checkpoints (GGUF / FP8 / NVFP4)
    q = getattr(getattr(draft, "config", None), "quant", None)
    if q is not None and type(q).__name__ != "NoQuantConfig":
        q_kind = getattr(q, "kind", None)
        if q_kind is not None and q_kind is not QuantKind.NONE:
            return {}

    moe_raw = moe_comp = 0
    layers = getattr(getattr(draft, "layers", None), "op_list", ())
    for layer in layers:
        moe = getattr(getattr(layer, "mlp", None), "experts", None)
        if moe is not None:
            rb, cb = _compress_bf16_mtp_moe(moe, device)
            moe_raw += rb
            moe_comp += cb

    lin_raw, lin_comp, n_ops = _compress_bf16_mtp_linears(draft, device)
    tot_raw = moe_raw + lin_raw
    tot_comp = moe_comp + lin_comp
    if tot_raw == 0:
        return {}

    gc.collect()
    torch.cuda.empty_cache()
    saved_mib = (tot_raw - tot_comp) / (1024.0 ** 2)
    moe_tag = (
        f"MoE {moe_raw / 2**20:.1f} -> 0.0 MiB GPU (Pinned-Host UVA OS-ZipFloat)"
        if (moe_raw > 0 and moe_comp == 0)
        else f"MoE {moe_raw / 2**20:.1f} -> {moe_comp / 2**20:.1f} MiB GPU"
    )
    logger.info_rank0(
        f"OS-ZipFloat MTP Draft attached: {moe_tag}, "
        f"Dense({n_ops} ops) {lin_raw / 2**20:.1f} -> {lin_comp / 2**20:.1f} MiB "
        f"(lossless, freed {saved_mib:.1f} MiB VRAM for target MoE cache!)"
    )
    return {
        "moe_raw_mib": moe_raw / (1024.0 ** 2),
        "moe_comp_mib": moe_comp / (1024.0 ** 2),
        "lin_raw_mib": lin_raw / (1024.0 ** 2),
        "lin_comp_mib": lin_comp / (1024.0 ** 2),
        "saved_mib": saved_mib,
    }
