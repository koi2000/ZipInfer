"""Trailer-route copy+GEMV fusion: the last expert row's H2D *is* its GEMV.

Research path (``FREETOKEN_FUSED_GROUP_COPY_GEMV=1``, implies
``FREETOKEN_FUSED_GROUP_TRAILER``). The trailer schedule leaves one expert row's
copy (6 MiB, ~243us) on the decode critical path and then pays one route's GEMV
(~10.7us) *after* it. This module removes that tail: the trailer route's two
kernels read the expert row straight from pinned host memory as they compute,
and write the same bytes into the cache slot on the way, so the copy and the
GEMV are one pass. The slot ends up byte-identical, and the H2D byte count is
unchanged (the same 6 MiB crosses PCIe, just consumed in registers instead of
staged then re-read from HBM).

Why this is exact: the dot products keep the reference tile and reduction order
(``BLOCK_K=64`` chunks, ``tl.sum(axis=0)`` over the tile, bf16 intermediate
rounding, weighted bf16 route row, fp32 fold in 0..topk-1 order), so each route
row is bit-identical to ``group_gate_up_act``/``group_down``. Only the address of
the bytes being multiplied changes: host instead of the slot copy.

How the "no copy needed" step works: ``trailer_copy_plan_kernel`` reports a
trailer-column miss count of 0 when the whole layer hits. The kernels then read
the slot instead of the host row. Both loads are issued under complementary
predicates, so exactly one memory path is touched per step and neither the host
address (``plan_ptr`` is stale when there is no miss) nor the destination is
dereferenced on the other path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _fast_ex2(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;", "=f,f", [x],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def trailer_gate_up_act_copy_kernel(
    x_ptr,              # [M, H] bf16
    w1_ptr,             # [slots, 2I, H] bf16, this layer's pool view
    act_ptr,            # [M, TOPK, I] bf16
    topk_ids_ptr,       # [M, TOPK] int32 (slot ids)
    route_ptr,          # int32[1]: trailer column
    host_w1_ptr,        # [E, 2I, H] bf16 pinned host bank
    src_row_ptr,        # int32[1]: host expert row of the trailer miss (stale if none)
    num_miss_ptr,       # int64[1]: trailer-column miss count (0 or 1 at bs=1)
    M,
    H: tl.constexpr,
    I: tl.constexpr,
    stride_xm,
    stride_xh,
    stride_am,
    stride_ak,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """w1 GEMV + gated activation for the trailer route, copying its row in pass.

    ``tl.load`` from the host bank stays predicated on the miss flag, so a
    full-hit step only reads the slot. The tile stores reproduce the copy the
    pure H2D kernel would have made.
    """
    m = tl.program_id(0)
    route = tl.load(route_ptr)
    n_blk = tl.program_id(1)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    miss = tl.load(num_miss_ptr) > 0
    slot = tl.load(topk_ids_ptr + m * TOPK + route).to(tl.int64)
    src_row = tl.load(src_row_ptr).to(tl.int64)

    row = offs_n[None, :] * H + offs_k[:, None]
    slot_base = w1_ptr + slot * (2 * I * H) + row
    host_base = host_w1_ptr + src_row * (2 * I * H) + row
    up_row = I * H

    x_base = x_ptr + m * stride_xm + offs_k * stride_xh
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, H // BLOCK_K):
        # Exactly one of the two predicated loads touches memory; the disabled one
        # yields +0.0, so the sum is the selected tile. (`tl.where` on a 2D bf16
        # tile is miscompiled by Triton 3.6 here, hence the sum.)
        hg = tl.load(host_base, mask=miss, other=0.0)
        sg = tl.load(slot_base, mask=~miss, other=0.0)
        wg = hg + sg
        hu = tl.load(host_base + up_row, mask=miss, other=0.0)
        su = tl.load(slot_base + up_row, mask=~miss, other=0.0)
        wu = hu + su
        # store the host tile itself so the slot keeps the source bytes
        tl.store(slot_base, hg, mask=miss)
        tl.store(slot_base + up_row, hu, mask=miss)
        xk = tl.load(x_base)
        acc_g += tl.sum(xk[:, None] * wg, axis=0)
        acc_u += tl.sum(xk[:, None] * wu, axis=0)
        x_base += BLOCK_K * stride_xh
        slot_base += BLOCK_K
        host_base += BLOCK_K

    g = acc_g.to(tl.bfloat16).to(tl.float32)
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    y = (g / (1.0 + _fast_ex2(-g * _LOG2E))) * u
    tl.store(act_ptr + m * stride_am + route * stride_ak + offs_n, y.to(tl.bfloat16))


@triton.jit
def trailer_down_fold_copy_kernel(
    act_ptr,            # [M, TOPK, I] bf16
    w2_ptr,             # [slots, H, I] bf16, this layer's pool view
    out_ptr,            # [M, H] bf16
    partial_ptr,        # [M, TOPK, H] bf16, group 0's route rows
    topk_weights_ptr,   # [M, TOPK] fp32
    topk_ids_ptr,       # [M, TOPK] int32
    route_ptr,          # int32[1]: trailer column
    host_w2_ptr,        # [E, H, I] bf16 pinned host bank
    src_row_ptr,        # int32[1]: host expert row of the trailer miss (stale if none)
    num_miss_ptr,       # int64[1]: trailer-column miss count
    M,
    H: tl.constexpr,
    I: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_om,
    stride_pm,
    stride_pk,
    stride_tw_m,
    stride_tw_k,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """w2 GEMV for the trailer route, copying its row in pass, then the fold.

    The fold is ``group_down_kernel``'s ``FOLD_ALL`` form verbatim: one weighted
    bf16 route row, then rows ``0..TOPK-1`` added in ascending order with this
    row substituted at the trailer position.
    """
    m = tl.program_id(0)
    route = tl.load(route_ptr)
    n_blk = tl.program_id(1)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    miss = tl.load(num_miss_ptr) > 0
    slot = tl.load(topk_ids_ptr + m * TOPK + route).to(tl.int64)
    src_row = tl.load(src_row_ptr).to(tl.int64)
    weight = tl.load(topk_weights_ptr + m * stride_tw_m + route * stride_tw_k)

    row = offs_n[None, :] * I + offs_k[:, None]
    slot_base = w2_ptr + slot * (H * I) + row
    host_base = host_w2_ptr + src_row * (H * I) + row
    a_ptr = act_ptr + m * stride_xm + route * stride_xk + offs_k

    route_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, I // BLOCK_K):
        hb = tl.load(host_base, mask=miss, other=0.0)
        sb = tl.load(slot_base, mask=~miss, other=0.0)
        b = hb + sb
        tl.store(slot_base, hb, mask=miss)
        a = tl.load(a_ptr)
        route_acc += tl.sum(a[:, None] * b, axis=0)
        a_ptr += BLOCK_K
        slot_base += BLOCK_K
        host_base += BLOCK_K

    y = (route_acc * weight).to(tl.bfloat16)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for j in tl.static_range(TOPK):
        prev = tl.load(
            partial_ptr + m * stride_pm + j * stride_pk + offs_n,
            mask=offs_n < H, other=0.0,
        )
        acc += tl.where(j == route, y, prev).to(tl.float32)
    tl.store(out_ptr + m * stride_om + offs_n, acc.to(tl.bfloat16), mask=offs_n < H)


def trailer_gate_up_act_copy(
    x: torch.Tensor,
    w1: torch.Tensor,
    act: torch.Tensor,
    topk_ids: torch.Tensor,
    trailer: torch.Tensor,
    host_w1: torch.Tensor,
    src_row: torch.Tensor,
    num_miss: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    topk: int,
    block_n: int = 32,
    block_k: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    m = topk_ids.shape[0]
    assert m == 1, "the trailer copy+GEMV path is only defined at bs=1"
    grid = (m, triton.cdiv(intermediate, block_n))
    trailer_gate_up_act_copy_kernel[grid](
        x, w1, act, topk_ids, trailer, host_w1, src_row, num_miss,
        m, hidden, intermediate,
        x.stride(0), x.stride(1),
        act.stride(0), act.stride(1),
        TOPK=topk, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages,
    )


def trailer_down_fold_copy(
    act: torch.Tensor,
    w2: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    trailer: torch.Tensor,
    host_w2: torch.Tensor,
    src_row: torch.Tensor,
    num_miss: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    topk: int,
    block_n: int = 32,
    block_k: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    m = topk_ids.shape[0]
    assert m == 1, "the trailer copy+GEMV path is only defined at bs=1"
    grid = (m, triton.cdiv(hidden, block_n))
    trailer_down_fold_copy_kernel[grid](
        act, w2, out, partial, topk_weights, topk_ids, trailer,
        host_w2, src_row, num_miss,
        m, hidden, intermediate,
        act.stride(0), act.stride(1),
        out.stride(0),
        partial.stride(0), partial.stride(1),
        topk_weights.stride(0), topk_weights.stride(1),
        TOPK=topk, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages,
    )
