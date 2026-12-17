"""Inline-dequant block-FP8 (W8A16) grouped-MoE decode kernel.

Reads the routed experts' fp8-e4m3 weights directly and dequantizes inside the K-loop
(per 128x128 ``weight_scale_inv`` block), so the grouped MoE GEMM never materializes a
gather/copy or a separate bf16 dequant of the experts (the "index_select -> _dequant ->
bf16 GEMM" path it replaces was ~45% of decode GPU time). Activation stays bf16 (W8A16:
weight-only fp8); for bs=1 decode the GEMM is memory-bound, so reading fp8 weights is the
win and bf16 compute is free. Structure mirrors ``nvfp4_fused_moe._decode_nvfp4_moe_kernel``
(route x N-tile grid), with the fp4-LUT dequant swapped for ``fp8 * bf16-block-scale``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.e4m3_compat import (
    e4m3_act_dtype,
    e4m3_kernel_view,
    e4m3_native,
    e4m3_native_cx,
    e4m3_u8_to_f32,
    f32_to_e4m3,
    round_e4m3,
)

_TL = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _decode_fp8_moe_kernel(
    a_ptr,        # [M, K] activation (compute dtype, bf16)
    w_ptr,        # [E, N, K] float8_e4m3fn
    s_ptr,        # [E, N//128, K//128] bf16 (weight_scale_inv)
    c_ptr,        # [M, TOP_K, N] output
    topk_weights_ptr, topk_ids_ptr,
    total_routes, N, K,
    stride_am, stride_ak,
    stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk,
    stride_cm, stride_ck, stride_cn,
    stride_twm, stride_twk, stride_tidm, stride_tidk,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  # BLOCK_K == 128 (one weight scale block)
    TOP_K: tl.constexpr, A_ROW_IS_ROUTE: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr,
    compute_type: tl.constexpr, EVEN_K: tl.constexpr, ZERO_INACTIVE: tl.constexpr = True,
):
    route_id = tl.program_id(0)
    n_block = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K
    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    sn = offs_n // 128  # weight-scale N-block per output row

    slot = tl.load(topk_ids_ptr + token_id * stride_tidm + route_k * stride_tidk).to(tl.int64)
    c_ptrs = c_ptr + token_id * stride_cm + route_k * stride_ck + offs_n * stride_cn
    if slot < 0:
        # Both GEMMs clear inactive routes on the first pass; hit+miss split leaves hit routes untouched on pass 2!
        if ZERO_INACTIVE:
            tl.store(c_ptrs, 0, mask=(route_id < total_routes) & n_mask)
        return
    a_row = route_id if A_ROW_IS_ROUTE else token_id
    a_base = a_ptr + a_row * stride_am
    w_slot = w_ptr + slot * stride_we
    s_slot = s_ptr + slot * stride_se

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in range(tl.cdiv(K, BLOCK_K)):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        if EVEN_K:
            k_mask = tl.full((BLOCK_K,), True, tl.int1)
        else:
            k_mask = offs_k < K
        if e4m3_native_cx():
            w = tl.load(
                w_slot + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :], other=0.0,
            ).to(tl.float32)
        else:
            w = e4m3_u8_to_f32(tl.load(
                w_slot + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :], other=0,
            ))
        sc = tl.load(s_slot + sn * stride_sn + kb * stride_sk, mask=n_mask, other=0.0).to(tl.float32)
        # load the activation row at the weight tile shape so it gets the weight tile layout (no shared-memory layout conversion)
        a_ptrs = tl.broadcast_to(a_base + offs_k[None, :] * stride_ak, (BLOCK_N, BLOCK_K))
        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * a, axis=1) * sc

    if MUL_ROUTED_WEIGHT:
        acc *= tl.load(topk_weights_ptr + token_id * stride_twm + route_k * stride_twk)
    tl.store(c_ptrs, acc.to(compute_type), mask=(route_id < total_routes) & n_mask)


def _decode_gemm(a, w, s, c, topk_weights, topk_ids, mul_routed_weight, a_row_is_route, zero_inactive: bool = True):
    M, top_k = topk_ids.shape
    N = w.shape[1]
    total_routes = M * top_k
    w = e4m3_kernel_view(w)
    # bs=1 has few routes -> small BLOCK_N raises program count for SM occupancy.
    BLOCK_N = 16
    grid = (total_routes, triton.cdiv(N, BLOCK_N))
    _decode_fp8_moe_kernel[grid](
        a, w, s, c, topk_weights, topk_ids, total_routes, N, w.shape[2],
        a.stride(0), a.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        s.stride(0), s.stride(1), s.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        topk_weights.stride(0), topk_weights.stride(1), topk_ids.stride(0), topk_ids.stride(1),
        BLOCK_N=BLOCK_N, BLOCK_K=128, TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route, MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_TL.get(c.dtype, tl.bfloat16), EVEN_K=w.shape[2] % 128 == 0,
        ZERO_INACTIVE=zero_inactive, num_warps=4,
    )


def fp8_decode_gu_act_into(
    hidden_states, gate_up, gate_up_scale, ic1, ic2, topk_weights, topk_ids,
    *, zero_inactive: bool, activation="silu", act_alpha=1.0, act_limit=float("inf"),
) -> None:
    from freetoken.layers import gated_act_and_mul

    two_i = gate_up.shape[1]
    _decode_gemm(hidden_states, gate_up, gate_up_scale, ic1, topk_weights, topk_ids, False, False, zero_inactive=zero_inactive)
    gated_act_and_mul(activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit)


def fp8_decode_down_into(
    ic2, down, down_scale, ic3, topk_weights, topk_ids, *, zero_inactive: bool,
) -> None:
    _decode_gemm(ic2, down, down_scale, ic3, topk_weights, topk_ids, True, True, zero_inactive=zero_inactive)


def fused_experts_decode_fp8_blockscale(
    hidden_states, gate_up, gate_up_scale, down, down_scale,
    topk_weights, topk_ids, activation="silu", act_alpha=1.0, act_limit=float("inf"),
) -> torch.Tensor:
    """Decode (bs-1) inline-dequant block-fp8 MoE. ``topk_ids`` index rows of the expert
    banks (resident: expert id; offload: cache slot); negative slots produce zero."""
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.layers import gated_act_and_mul

    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype

    ic1 = torch.empty((M, top_k, two_i), device=dev, dtype=dt)
    _decode_gemm(hidden_states, gate_up, gate_up_scale, ic1, topk_weights, topk_ids, False, False)
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    gated_act_and_mul(activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit)
    ic3 = torch.empty((M, top_k, H), device=dev, dtype=dt)
    _decode_gemm(ic2, down, down_scale, ic3, topk_weights, topk_ids, True, True)
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


# ======================================================================================
# Prefill: M-tiled inline-dequant grouped GEMM (moe_align_block_size) with fp8*bf16-block-scale dequant.
# BLOCK_SIZE_N == BLOCK_SIZE_K == 128 so each tile maps to one weight scale block.
# ======================================================================================
@triton.jit
def _prefill_fp8_moe_kernel(
    a_ptr, w_ptr, s_ptr, c_ptr,
    topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    a_scale_ptr,
    N, K, EM, num_valid_tokens, num_experts,
    stride_am, stride_ak,
    stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk,
    stride_asm, stride_ask,
    stride_cm, stride_cn,
    stride_tw,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr,
    compute_type: tl.constexpr, USE_F16_ACC: tl.constexpr = False,
):
    """W8A8: ``a`` is fp8 (per-128-K-group act scale ``a_scale``), ``w`` fp8 (per-128x128
    block scale ``s``); ``tl.dot`` runs on fp8 tensor cores, both scales applied per K-block."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_rows = offs_token // top_k
    a_ptrs = a_ptr + (a_rows[:, None] * stride_am + offs_k[None, :] * stride_ak)
    slot = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if slot < 0 or slot >= num_experts:
        return
    w_base = w_ptr + slot * stride_we + offs_bn[None, :] * stride_wn
    sn = pid_n  # BLOCK_SIZE_N == 128 -> one weight-scale N-block per tile
    s_base = s_ptr + slot * stride_se + sn * stride_sn
    as_base = a_scale_ptr + a_rows * stride_asm  # per-token act scale, indexed per K-block

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for kb in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        kmask = offs_k[None, :] < K - kb * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & kmask, other=0.0)  # fp8 (emu: bf16 grid)
        w_mask = offs_k[:, None] < K - kb * BLOCK_SIZE_K
        if e4m3_native_cx():
            w = tl.load(w_base + offs_k[:, None] * stride_wk, mask=w_mask, other=0.0)  # fp8
        else:
            w = e4m3_u8_to_f32(tl.load(w_base + offs_k[:, None] * stride_wk, mask=w_mask, other=0)).to(tl.bfloat16)
        wsc = tl.load(s_base + kb * stride_sk).to(tl.float32)
        asc = tl.load(as_base + kb * stride_ask, mask=token_mask, other=0.0).to(tl.float32)
        if USE_F16_ACC:
            acc += tl.dot(a, w, out_dtype=tl.float16).to(tl.float32) * asc[:, None] * wsc
        else:
            acc += tl.dot(a, w, out_dtype=tl.float32) * asc[:, None] * wsc
        a_ptrs += BLOCK_SIZE_K * stride_ak
        w_base += BLOCK_SIZE_K * stride_wk

    if MUL_ROUTED_WEIGHT:
        mw = tl.load(topk_weights_ptr + offs_token * stride_tw, mask=token_mask, other=0.0)
        acc = acc * mw[:, None]
    acc = acc.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc, mask=token_mask[:, None] & (offs_cn[None, :] < N))


def _prefill_gemm(a_fp8, a_scale, w, s, c, tw, sorted_ids, expert_ids, ntpp, num_valid,
                  kernel_top_k, mul_routed_weight, cfg, *, use_f16_acc: bool = False):
    num_experts, N, K = w.shape[0], w.shape[1], w.shape[2]
    EM = sorted_ids.shape[0]
    w = e4m3_kernel_view(w)
    grid = lambda META: (triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)  # noqa: E731
    _prefill_fp8_moe_kernel[grid](
        a_fp8, w, s, c, tw, sorted_ids, expert_ids, ntpp, a_scale, N, K, EM, num_valid, num_experts,
        a_fp8.stride(0), a_fp8.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        s.stride(0), s.stride(1), s.stride(2),
        a_scale.stride(0), a_scale.stride(1),
        c.stride(1), c.stride(2), tw.stride(0),
        MUL_ROUTED_WEIGHT=mul_routed_weight, top_k=kernel_top_k,
        compute_type=_TL.get(c.dtype, tl.bfloat16),
        USE_F16_ACC=bool(use_f16_acc and e4m3_native()), **cfg,
    )


@triton.jit
def _fused_silu_mul_quant_fp8_kernel(
    gu_ptr,      # [M, 2*I] bf16
    out_fp8_ptr, # [M, I] float8_e4m3fn (or bf16 on emulated pre-SM89)
    out_sc_ptr,  # [M, I//128] fp32
    M, I,
    stride_gum, stride_om, stride_sm,
    FP8_MAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Single-pass fused SiLU(gate) * up -> per-128-group E4M3 quantization (eliminates ic2 HBM round-trip!)."""
    row = tl.program_id(0)
    grp = tl.program_id(1)
    if row >= M:
        return
    offs = grp * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    g = tl.load(gu_ptr + row * stride_gum + offs).to(tl.float32)
    u = tl.load(gu_ptr + row * stride_gum + I + offs).to(tl.float32)
    y = ((g / (1.0 + tl.exp(-g))) * u).to(gu_ptr.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-10)
    sc = amax / FP8_MAX
    q = tl.clamp(y / sc, -FP8_MAX, FP8_MAX)
    if e4m3_native_cx():
        q = f32_to_e4m3(q)
    else:
        q = round_e4m3(q).to(tl.bfloat16)
    tl.store(out_fp8_ptr + row * stride_om + offs, q)
    tl.store(out_sc_ptr + row * stride_sm + grp, sc)


def fused_silu_mul_quant_fp8(gu_bf16: torch.Tensor, fp8_max: float = 448.0) -> tuple[torch.Tensor, torch.Tensor]:
    M, two_i = gu_bf16.shape
    I = two_i // 2
    assert (I % 128) == 0, f"fused_silu_mul_quant_fp8 requires inter % 128 == 0, got {I}"
    out_fp8 = torch.empty((M, I), dtype=e4m3_act_dtype(), device=gu_bf16.device)
    out_sc = torch.empty((M, I // 128), dtype=torch.float32, device=gu_bf16.device)
    grid = (M, I // 128)
    _fused_silu_mul_quant_fp8_kernel[grid](
        gu_bf16, out_fp8, out_sc, M, I,
        gu_bf16.stride(0), out_fp8.stride(0), out_sc.stride(0),
        FP8_MAX=float(fp8_max), GROUP_SIZE=128, num_warps=4,
    )
    return out_fp8, out_sc


def fused_experts_fp8_blockscale(
    hidden_states, gate_up, gate_up_scale, down, down_scale,
    topk_weights, topk_ids, num_experts, activation="silu", act_alpha=1.0, act_limit=float("inf"),
    has_masked_routes: bool = False,
) -> torch.Tensor:
    """Prefill inline-dequant block-fp8 MoE. ``topk_ids`` index expert rows in [0, num_experts)
    (materialized layer: position == expert id)."""
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.layers import gated_act_and_mul
    from freetoken.kernel.triton.fp8_block_linear import (
        ZIPSCALE_FP8_ZT_ACT_MAX,
        per_token_group_quant_fp8,
    )
    from freetoken.moe.fused import moe_align_block_size
    from freetoken.zip_config import zipscale_fp8_enabled

    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype

    # ZipScale-FP8 (660T FP8-acc-FP16) activates only above the real-weight SM89 compute crossover
    # (m_avg = M*top_k/E >= 64 and M >= 2048) where MoE breaks out of the HBM weight-read floor.
    # Uses exact 448/2^9 = 0.875 zero-weight-touch activation anchoring (0 overflow, 0 weight mods).
    m_avg = (M * top_k) / max(int(num_experts), 1)
    use_f16 = (
        M >= 2048
        and m_avg >= 64.0
        and e4m3_native()
        and zipscale_fp8_enabled(dev.index if dev.type == "cuda" else None)
    )
    act_max = ZIPSCALE_FP8_ZT_ACT_MAX if use_f16 else 448.0

    # Real-weight SM89 calibrated tile schedule:
    # - ZipScale-FP8 compute regime (m_avg>=64): BM=64 (w=8 at M<=4096, w=4 at M>4096)
    # - Memory-bound / FP32-acc regime: BM=16 (M<=64), BM=32 (M<=4096), BM=64 (M>4096)
    if use_f16:
        bm = 64
        nw = 8 if M <= 4096 else 4
    else:
        bm = 16 if M <= 64 else (32 if M <= 4096 else 64)
        nw = 4
    cfg = dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=8, num_warps=nw, num_stages=3)

    # When 3-Way heavy-tail CPU/GPU prefill delegates light experts to CPU, masked slots carry -1.
    # Remap -1 -> num_experts (dummy bin supported by moe_align_block_size(..., num_experts+1)),
    # skip slot >= num_experts inside _prefill_fp8_moe_kernel, and zero-init ic1/ic3 so masked
    # routes contribute exact 0.0 before CPU partial outputs are added.
    align_ids = torch.where(topk_ids < 0, num_experts, topk_ids) if has_masked_routes else topk_ids
    sorted_ids, expert_ids, ntpp = moe_align_block_size(align_ids, cfg["BLOCK_SIZE_M"], num_experts)
    tw = topk_weights.reshape(-1).contiguous()
    num_valid = topk_ids.numel()

    # W8A8: quantize the activation to fp8 per-128-K group before each grouped GEMM so the
    # kernel runs on fp8 tensor cores (compute-bound prefill); both block scales applied in-loop.
    a1_fp8, a1_scale = per_token_group_quant_fp8(hidden_states, 128, fp8_max=act_max)
    ic1 = torch.zeros((M, top_k, two_i), device=dev, dtype=dt) if has_masked_routes else torch.empty((M, top_k, two_i), device=dev, dtype=dt)
    _prefill_gemm(a1_fp8, a1_scale, gate_up, gate_up_scale, ic1, tw, sorted_ids, expert_ids, ntpp,
                  num_valid, top_k, False, cfg, use_f16_acc=use_f16)
    if (
        activation == "silu"
        and act_alpha == 1.0
        and act_limit == float("inf")
        and (inter % 128 == 0)
    ):
        a2_fp8, a2_scale = fused_silu_mul_quant_fp8(ic1.view(-1, two_i), fp8_max=act_max)
    else:
        ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
        gated_act_and_mul(activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit)
        a2_fp8, a2_scale = per_token_group_quant_fp8(ic2, 128, fp8_max=act_max)
        del ic2
    # Release stage-1 buffers before allocating ic3 ([M, top_k, H] = 800 MiB at M=16K, top_k=10, H=2560)
    del ic1, a1_fp8, a1_scale
    ic3 = torch.zeros((M, top_k, H), device=dev, dtype=dt) if has_masked_routes else torch.empty((M, top_k, H), device=dev, dtype=dt)
    _prefill_gemm(a2_fp8, a2_scale, down, down_scale, ic3, tw, sorted_ids, expert_ids, ntpp,
                  num_valid, 1, True, cfg, use_f16_acc=use_f16)
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


__all__ = [
    "fused_experts_decode_fp8_blockscale",
    "fused_experts_fp8_blockscale",
    "fused_silu_mul_quant_fp8",
    "_decode_fp8_moe_kernel",
    "_prefill_fp8_moe_kernel",
]
