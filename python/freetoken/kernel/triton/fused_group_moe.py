"""Per-group decode MoE kernels: route group -> w1 GEMV -> gated act -> w2 GEMV -> sum.

Research path (``FREETOKEN_FUSED_GROUP_MOE=1``). Decode splits top-8 into two
4-route groups so group 1 computes while group 2's expert rows are still copying
in over PCIe. The reference decode path needs four launches for all 8 routes
(w1 GEMV, activation, w2 GEMV, sum-reduce); here each group needs two:

* :func:`group_gate_up_act_kernel` writes the activated expert width for the
  group's routes (gate/up dot products rounded to bf16 exactly like the
  reference w1 kernel, then the same silu the activation kernel applies).
* :func:`group_down_kernel` computes the route outputs (bit-identical to the
  reference w2 GEMV per route); the last group either stores per-route bf16 rows
  (``SUM_ROUTES=False``, an exact prefix for ``moe_sum_reduce``) or reads the
  first group's rows and folds the 8 routes in reference order (``SUM_ROUTES``,
  the two-kernel-per-group form).

``ROUTE_MAP`` selects the columns a group walks. 0 is the fixed contiguous
``[GROUP_START, GROUP_START + GROUP_SIZE)`` split above. 1 is "every column but
the trailer", 2 is "the trailer column only"; the trailer is the top-k column
with the most misses this step, loaded from device memory (selected by
:func:`trailer_copy_plan_kernel`). That makes the last group one route, so the
exposed tail after the demand copy is one route's GEMV instead of four, without
adding a launch. ``FOLD_ALL`` is the matching last-group form: it folds every
top-k row, substituting its own route row at the trailer position, which keeps
``moe_sum_reduce``'s 0..topk-1 fp32 accumulation order exactly.

:func:`scatter_group_rows_kernel` is the GGUF exact fold: the quant method returns
each group's per-route down rows and this kernel puts them back in reference top-k
column order so one ``moe_weighted_sum`` can sum them in the reference fp32 order.

Everything is bf16-only, contiguous, fixed-shape and CUDA-graph capturable.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# log2(e), the same constant the in-repo activation kernel uses. flashinfer's
# silu_and_mul and that Triton kernel are bitwise identical on this host, so the
# pooled activation below reproduces the dedicated launch exactly.
_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _fast_ex2(x):
    # PTX ex2.approx.f32, matching the activation kernel this fuses.
    return tl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;", "=f,f", [x],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _mapped_route(route_ptr, route_mode: tl.constexpr, group_start, i):
    """Resolve a group-local program id to a top-k column (see module docstring)."""
    if route_mode == 0:
        return i + group_start
    elif route_mode == 1:
        trailer = tl.load(route_ptr)
        return i + (i >= trailer).to(tl.int32)
    else:
        return tl.load(route_ptr)


@triton.jit
def group_gate_up_act_kernel(
    x_ptr,              # [M, H] bf16
    w1_ptr,             # [slots, 2I, H] bf16
    act_ptr,            # [M, TOPK, I] bf16, group's columns written
    topk_ids_ptr,       # [M, TOPK] int32 (cache slot ids)
    route_ptr,          # int32[1]: trailer column for ROUTE_MAP 1|2, else unused
    M,
    H: tl.constexpr,
    I: tl.constexpr,
    stride_xm,
    stride_xh,
    stride_we,
    stride_wn,
    stride_wk,
    stride_am,
    stride_ak,
    TOPK: tl.constexpr,
    GROUP_START: tl.constexpr,
    ROUTE_MAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """w1 GEMV + gated activation for one route group.

    Mirrors ``fused_moe_decode_kernel``: tile ``[BLOCK_K, BLOCK_N]`` of the
    gate rows and the matching ``up`` rows ``I + n``, ``tl.sum(..., axis=0)``
    accumulation in fp32, then rounds each dot product to bf16 before the
    activation -- the round trip through the reference's bf16 intermediate.
    """
    m = tl.program_id(0)
    route = _mapped_route(route_ptr, ROUTE_MAP, GROUP_START, tl.program_id(1))
    n_blk = tl.program_id(2)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    slot = tl.load(topk_ids_ptr + m * TOPK + route).to(tl.int64)
    x_row = x_ptr + m * stride_xm

    base = w1_ptr + slot * stride_we + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
    up_base = base + I * stride_wn

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, H // BLOCK_K):
        xk = tl.load(x_row + offs_k * stride_xh)
        wg = tl.load(base)
        wu = tl.load(up_base)
        acc_g += tl.sum(xk[:, None] * wg, axis=0)
        acc_u += tl.sum(xk[:, None] * wu, axis=0)
        x_row += BLOCK_K * stride_xh
        base += BLOCK_K * stride_wk
        up_base += BLOCK_K * stride_wk

    g = acc_g.to(tl.bfloat16).to(tl.float32)
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    y = (g / (1.0 + _fast_ex2(-g * _LOG2E))) * u

    out = act_ptr + m * stride_am + route * stride_ak + offs_n
    tl.store(out, y.to(tl.bfloat16), mask=offs_n < I)


@triton.jit
def group_down_kernel(
    act_ptr,            # [M, TOPK, I] bf16
    w2_ptr,             # [slots, H, I] bf16
    out_ptr,            # SUM_ROUTES/FOLD_ALL ? [M, H] : [M, TOPK, H] bf16
    partial_ptr,        # prefix rows of the earlier groups, [M, TOPK, H] bf16
    topk_weights_ptr,   # [M, TOPK] fp32
    topk_ids_ptr,       # [M, TOPK] int32
    route_ptr,          # int32[1]: trailer column for ROUTE_MAP 1|2 / FOLD_ALL
    M,
    H: tl.constexpr,
    I: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_om,
    stride_ok,
    stride_pm,
    stride_pk,
    stride_tw_m,
    stride_tw_k,
    TOPK: tl.constexpr,
    GROUP_START: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ROUTE_MAP: tl.constexpr,
    SUM_ROUTES: tl.constexpr,
    PARTIAL_ROWS: tl.constexpr,
    FOLD_ALL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """w2 GEMV for one route group.

    ``SUM_ROUTES=False``: store each route's weighted bf16 output at
    ``partial[m, route, n]`` (an earlier group's output feeds the last kernel).
    ``SUM_ROUTES=True``: read the earlier groups' ``PARTIAL_ROWS`` bf16 rows,
    then add this group's route outputs in route order. ``FOLD_ALL=True``: the
    group owns exactly the trailer column; compute that one route, then fold
    rows ``0..TOPK-1`` with the own row substituted at the trailer position.

    Both fold forms add in ascending top-k order with the same fp32 ``+=``
    ``moe_sum_reduce`` uses, so the result is bit-identical to the reference
    reduce before the final bf16 store.
    """
    m = tl.program_id(0)
    n_blk = tl.program_id(1)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w_base = w2_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    if FOLD_ALL:
        trailer = tl.load(route_ptr)
        slot = tl.load(topk_ids_ptr + m * TOPK + trailer).to(tl.int64)
        weight = tl.load(topk_weights_ptr + m * stride_tw_m + trailer * stride_tw_k)
        a_ptr = act_ptr + m * stride_xm + trailer * stride_xk + offs_k
        b_ptr = w_base + slot * stride_we
        route_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for _ in range(0, I // BLOCK_K):
            a = tl.load(a_ptr)
            b = tl.load(b_ptr)
            route_acc += tl.sum(a[:, None] * b, axis=0)
            a_ptr += BLOCK_K
            b_ptr += BLOCK_K * stride_wk
        # the reference w2 kernel rounds each weighted route to bf16 before the reduce
        y = (route_acc * weight).to(tl.bfloat16)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for j in tl.static_range(TOPK):
            prev = tl.load(partial_ptr + m * stride_pm + j * stride_pk + offs_n, mask=offs_n < H, other=0.0)
            acc += tl.where(j == trailer, y, prev).to(tl.float32)
        tl.store(out_ptr + m * stride_om + offs_n, acc.to(tl.bfloat16), mask=offs_n < H)
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if SUM_ROUTES:
            for j in tl.static_range(PARTIAL_ROWS):
                prev = tl.load(partial_ptr + m * stride_pm + j * stride_pk + offs_n, mask=offs_n < H, other=0.0)
                acc += prev.to(tl.float32)

        act_row = act_ptr + m * stride_xm
        for j in tl.static_range(GROUP_SIZE):
            route = _mapped_route(route_ptr, ROUTE_MAP, GROUP_START, j)
            slot = tl.load(topk_ids_ptr + m * TOPK + route).to(tl.int64)
            weight = tl.load(topk_weights_ptr + m * stride_tw_m + route * stride_tw_k)
            a_ptr = act_row + route * stride_xk + offs_k
            b_ptr = w_base + slot * stride_we
            route_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for _ in range(0, I // BLOCK_K):
                a = tl.load(a_ptr)
                b = tl.load(b_ptr)
                route_acc += tl.sum(a[:, None] * b, axis=0)
                a_ptr += BLOCK_K
                b_ptr += BLOCK_K * stride_wk
            # the reference w2 kernel rounds each weighted route to bf16 before the reduce
            y = (route_acc * weight).to(tl.bfloat16)
            if not SUM_ROUTES:
                tl.store(
                    partial_ptr + m * stride_pm + route * stride_pk + offs_n,
                    y, mask=offs_n < H,
                )
            acc += y.to(tl.float32)

        if SUM_ROUTES:
            tl.store(out_ptr + m * stride_om + offs_n, acc.to(tl.bfloat16), mask=offs_n < H)


@triton.jit
def split_copy_plan_kernel(
    evict_slots_ptr,    # [max_plan] int32: destination slot per miss
    src_indices_ptr,    # [max_plan] int32: source (layer-local expert) row per miss
    num_indices_ptr,    # [1] int64: valid plan entries
    topk_ids_ptr,       # [M, TOPK] int32, already rewritten to cache slot ids
    dst0_ptr,           # [max_plan] int32 out: group-0 copy destinations
    src0_ptr,           # [max_plan] int32 out
    num0_ptr,           # [1] int64 out
    dst1_ptr,           # [max_plan] int32 out: group-1 copy destinations
    src1_ptr,           # [max_plan] int32 out
    num1_ptr,           # [1] int64 out
    TOPK: tl.constexpr,
    GROUP_START: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition the single ensure plan into two ordered copy plans.

    A missed expert belongs to group 0 when one of group 0's routes landed in
    its new slot; every other miss is only needed by group 1. Compacting
    device-side keeps the whole decode chain graph-capturable.
    """
    i = tl.arange(0, BLOCK)
    valid = i < tl.load(num_indices_ptr)
    slot = tl.load(evict_slots_ptr + i, mask=valid, other=-1)
    src = tl.load(src_indices_ptr + i, mask=valid, other=0)

    in0 = tl.zeros((BLOCK,), dtype=tl.int1)
    for m in tl.static_range(M):
        for j in tl.static_range(GROUP_SIZE):
            q = tl.load(topk_ids_ptr + m * TOPK + GROUP_START + j)
            in0 = in0 | (slot == q)
    in0 = in0 & valid
    in1 = valid & (~in0)

    pos0 = tl.cumsum(in0.to(tl.int32), axis=0) - 1
    pos1 = tl.cumsum(in1.to(tl.int32), axis=0) - 1
    tl.store(dst0_ptr + pos0, slot, mask=in0)
    tl.store(src0_ptr + pos0, src, mask=in0)
    tl.store(dst1_ptr + pos1, slot, mask=in1)
    tl.store(src1_ptr + pos1, src, mask=in1)
    tl.store(num0_ptr, tl.sum(in0.to(tl.int64)))
    tl.store(num1_ptr, tl.sum(in1.to(tl.int64)))


@triton.jit
def trailer_copy_plan_kernel(
    evict_slots_ptr,    # [max_plan] int32: destination slot per miss
    src_indices_ptr,    # [max_plan] int32: source (layer-local expert) row per miss
    num_indices_ptr,    # [1] int64: valid plan entries
    topk_ids_ptr,       # [M, TOPK] int32, already rewritten to cache slot ids
    dst0_ptr,           # [max_plan] int32 out: group-0 (non-trailer) destinations
    src0_ptr,           # [max_plan] int32 out
    num0_ptr,           # [1] int64 out
    dst1_ptr,           # [max_plan] int32 out: group-1 (trailer) destinations
    src1_ptr,           # [max_plan] int32 out
    num1_ptr,           # [1] int64 out
    trailer_ptr,        # int32[1] out: top-k column with the most misses this step
    stats_ptr,          # int64[TOPK + 3] out (optional): per-column miss counts
    force_trailer,      # int32: >= 0 pins the trailer column (measurement control)
    perm_ids_ptr,       # [M, TOPK] int32 out (optional): top-k columns, trailer last
    perm_w_ptr,         # [M, TOPK] fp32 out (optional): matching router weights
    weights_ptr,        # [M, TOPK] fp32 in: router weights
    TOPK: tl.constexpr,
    TOP2: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
    TRACK: tl.constexpr,
    PERM: tl.constexpr,
    DUPLICATE: tl.constexpr,
):
    """Split the ensure plan into "the busiest top-k column" and "everything else".

    The trailer is the column with the most misses this step; its misses are
    copied last and its single route is the last compute group. Every miss is
    copied exactly once. Picking the *busiest* column, not a fixed one, matters:
    the per-column miss counts swing per layer, so a fixed last group is either
    the whole copy (compute-exposed) or nearly empty (first-group compute
    exposed). The busiest column always holds >= 1/topk of the bytes, which is
    enough to hide the seven-route group's GEMV.

    ``TRACK`` accumulates per-column and per-group miss counts across graph
    replays into ``stats_ptr`` (research measurement, never on by default).
    """
    i = tl.arange(0, BLOCK)
    valid = i < tl.load(num_indices_ptr)
    slot = tl.load(evict_slots_ptr + i, mask=valid, other=-1)
    src = tl.load(src_indices_ptr + i, mask=valid, other=0)

    r = tl.arange(0, TOP2)
    r_valid = r < TOPK
    match = tl.zeros((BLOCK, TOP2), dtype=tl.int1)
    for m in tl.static_range(M):
        q = tl.load(topk_ids_ptr + m * TOPK + r, mask=r_valid, other=-1)
        match = match | (slot[:, None] == q[None, :])
    counts = tl.sum((match & valid[:, None]).to(tl.int32), axis=0)
    if force_trailer >= 0:
        trailer = force_trailer.to(tl.int32)
    else:
        trailer = tl.argmax(counts, axis=0).to(tl.int32)

    in1 = tl.zeros((BLOCK,), dtype=tl.int1)
    for m in tl.static_range(M):
        q = tl.load(topk_ids_ptr + m * TOPK + trailer)
        in1 = in1 | (slot == q)
    in1 = in1 & valid
    if DUPLICATE:
        # A miss shared by the trailer column and a non-trailer column is copied in group 0
        # (before event 0) and NOT again in group 1: group 0 reads that slot while group 1
        # copies, and a concurrent rewrite of the same slot would expose a mixed row.
        not_trailer = r != trailer
        in0 = valid & (tl.sum((match & not_trailer[None, :]).to(tl.int32), axis=1) > 0)
        in1 = in1 & (~in0)
    else:
        in0 = valid & (~in1)

    pos0 = tl.cumsum(in0.to(tl.int32), axis=0) - 1
    pos1 = tl.cumsum(in1.to(tl.int32), axis=0) - 1
    tl.store(dst0_ptr + pos0, slot, mask=in0)
    tl.store(src0_ptr + pos0, src, mask=in0)
    tl.store(dst1_ptr + pos1, slot, mask=in1)
    tl.store(src1_ptr + pos1, src, mask=in1)
    tl.store(num0_ptr, tl.sum(in0.to(tl.int64)))
    tl.store(num1_ptr, tl.sum(in1.to(tl.int64)))
    tl.store(trailer_ptr, trailer)

    if PERM:
        # Same permutation the compute groups take, so group 0 = every column but the
        # trailer and group 1 = the trailer column. Written here to avoid extra launches.
        for m in tl.static_range(M):
            for j in tl.static_range(TOPK):
                if j == TOPK - 1:
                    src_col = trailer
                else:
                    src_col = j + (j >= trailer).to(tl.int32)
                tl.store(perm_ids_ptr + m * TOPK + j, tl.load(topk_ids_ptr + m * TOPK + src_col))
                tl.store(perm_w_ptr + m * TOPK + j, tl.load(weights_ptr + m * TOPK + src_col))

    if TRACK:
        tl.store(stats_ptr + r, tl.load(stats_ptr + r) + counts.to(tl.int64), mask=r_valid)
        tl.store(stats_ptr + TOPK, tl.load(stats_ptr + TOPK) + tl.sum(in0.to(tl.int64)))
        tl.store(stats_ptr + TOPK + 1, tl.load(stats_ptr + TOPK + 1) + tl.sum(in1.to(tl.int64)))
        tl.store(stats_ptr + TOPK + 2, tl.load(stats_ptr + TOPK + 2) + 1)


@triton.jit
def scatter_group_rows_kernel(
    y0_ptr,             # [M, K0, H] bf16: group 0's per-route down rows
    y1_ptr,             # [M, K1, H] bf16: group 1's per-route down rows
    out_ptr,            # [M, TOPK, H] bf16: reference top-k column order
    trailer_ptr,        # int32[1]: trailer column for ROUTE_MAP 1, else unused
    stride_y0m,
    stride_y0k,
    stride_y1m,
    stride_y1k,
    H,
    TOPK: tl.constexpr,
    ROUTE_MAP: tl.constexpr,
    GROUP0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Scatter two groups' route rows into one [M, TOPK, H] reference-order buffer.

    ``ROUTE_MAP=0`` is the fixed split: group 0 owns columns ``[0, GROUP0)`` and
    group 1 the rest. ``ROUTE_MAP=1`` is the dynamic trailer: group 0 owns every
    column but the device-selected ``trailer`` (which group 1 owns), so a ref
    column ``j`` reads group 0's row ``j - (j > trailer)``. Masked loads keep the
    traffic at one row per column; the result of the following
    ``moe_weighted_sum`` is then the reference sum, not a per-group partial.
    """
    m = tl.program_id(0)
    j = tl.program_id(1)
    h = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = h < H
    if ROUTE_MAP == 1:
        trailer = tl.load(trailer_ptr)
        second = j == trailer
        k0 = j - (j > trailer).to(tl.int32)
        k1 = 0
    else:
        second = j >= GROUP0
        k0 = j
        k1 = j - GROUP0
    v0 = tl.load(y0_ptr + m * stride_y0m + k0 * stride_y0k + h, mask=mask & ~second, other=0.0)
    v1 = tl.load(y1_ptr + m * stride_y1m + k1 * stride_y1k + h, mask=mask & second, other=0.0)
    tl.store(out_ptr + (m * TOPK + j) * H + h, tl.where(second, v1, v0), mask=mask)


# ---------------------------------------------------------------------------
# Python launch wrappers
# ---------------------------------------------------------------------------


def group_gate_up_act(
    x: torch.Tensor,
    w1: torch.Tensor,
    act: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_start: int,
    hidden: int,
    intermediate: int,
    topk: int,
    group_size: int = 4,
    route_mode: int = 0,
    trailer: torch.Tensor | None = None,
    block_n: int = 16,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> None:
    m = topk_ids.shape[0]
    grid = (m, group_size, triton.cdiv(intermediate, block_n))
    group_gate_up_act_kernel[grid](
        x, w1, act, topk_ids,
        topk_ids if trailer is None else trailer,
        m, hidden, intermediate,
        x.stride(0), x.stride(1),
        w1.stride(0), w1.stride(1), w1.stride(2),
        act.stride(0), act.stride(1),
        TOPK=topk, GROUP_START=group_start, ROUTE_MAP=route_mode,
        BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages,
    )


def group_down(
    act: torch.Tensor,
    w2: torch.Tensor,
    out: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_start: int,
    sum_routes: bool,
    partial: torch.Tensor | None = None,
    hidden: int,
    intermediate: int,
    topk: int,
    group_size: int = 4,
    route_mode: int = 0,
    partial_rows: int = 0,
    fold_all: bool = False,
    trailer: torch.Tensor | None = None,
    block_n: int = 16,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> None:
    m = topk_ids.shape[0]
    grid = (m, triton.cdiv(hidden, block_n))
    if partial is None:
        partial = out
    if sum_routes and partial_rows == 0:
        partial_rows = group_size
    group_down_kernel[grid](
        act, w2, out, partial, topk_weights, topk_ids,
        topk_ids if trailer is None else trailer,
        m, hidden, intermediate,
        act.stride(0), act.stride(1),
        w2.stride(0), w2.stride(1), w2.stride(2),
        out.stride(0),
        out.stride(1) if out.dim() == 3 else 1,
        partial.stride(0),
        partial.stride(1),
        topk_weights.stride(0), topk_weights.stride(1),
        TOPK=topk, GROUP_START=group_start, GROUP_SIZE=group_size,
        ROUTE_MAP=route_mode,
        SUM_ROUTES=sum_routes, PARTIAL_ROWS=partial_rows, FOLD_ALL=fold_all,
        BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages,
    )


def trailer_copy_plan(
    evict_slots: torch.Tensor,
    src_indices: torch.Tensor,
    num_indices: torch.Tensor,
    topk_ids: torch.Tensor,
    dst0: torch.Tensor,
    src0: torch.Tensor,
    num0: torch.Tensor,
    dst1: torch.Tensor,
    src1: torch.Tensor,
    num1: torch.Tensor,
    trailer: torch.Tensor,
    *,
    topk: int,
    stats: torch.Tensor | None = None,
    force_trailer: int = -1,
    weights: torch.Tensor | None = None,
    perm_ids: torch.Tensor | None = None,
    perm_w: torch.Tensor | None = None,
    duplicate: bool = False,
) -> None:
    m = topk_ids.shape[0]
    block = triton.next_power_of_2(m * topk)
    perm = perm_ids is not None
    assert perm == (perm_w is not None) and perm == (weights is not None), (
        "perm_ids, perm_w and weights go together"
    )
    trailer_copy_plan_kernel[(1,)](
        evict_slots, src_indices, num_indices, topk_ids,
        dst0, src0, num0, dst1, src1, num1, trailer,
        trailer if stats is None else stats,
        force_trailer,
        topk_ids if perm_ids is None else perm_ids,
        topk_ids if perm_w is None else perm_w,
        topk_ids if weights is None else weights,
        TOPK=topk, TOP2=triton.next_power_of_2(topk), M=m, BLOCK=block, TRACK=stats is not None,
        PERM=perm, DUPLICATE=duplicate,
        num_warps=1,
    )


def split_copy_plan(
    evict_slots: torch.Tensor,
    src_indices: torch.Tensor,
    num_indices: torch.Tensor,
    topk_ids: torch.Tensor,
    dst0: torch.Tensor,
    src0: torch.Tensor,
    num0: torch.Tensor,
    dst1: torch.Tensor,
    src1: torch.Tensor,
    num1: torch.Tensor,
    *,
    group_start: int,
    group_size: int,
    topk: int,
) -> None:
    m = topk_ids.shape[0]
    block = triton.next_power_of_2(m * topk)
    split_copy_plan_kernel[(1,)](
        evict_slots, src_indices, num_indices, topk_ids,
        dst0, src0, num0, dst1, src1, num1,
        TOPK=topk, GROUP_START=group_start, GROUP_SIZE=group_size,
        M=m, BLOCK=block, num_warps=1,
    )


def scatter_group_rows(
    y0: torch.Tensor,
    y1: torch.Tensor,
    out: torch.Tensor,
    *,
    topk: int,
    group0: int,
    route_map: int = 0,
    trailer: torch.Tensor | None = None,
    block: int = 1024,
) -> None:
    """Write ``y0``/``y1``'s route rows into the reference columns of ``out``.

    ``route_map`` 0 is the fixed split (``group0`` = first group-1 column), 1 is
    the dynamic trailer (``trailer`` is the one-route group-1 column).
    """
    m, _, hidden = y0.shape
    assert out.shape == (m, topk, hidden)
    assert y1.shape[0] == m and y1.shape[2] == hidden
    assert (route_map == 1) == (trailer is not None)
    grid = (m, topk, triton.cdiv(hidden, block))
    scatter_group_rows_kernel[grid](
        y0, y1, out, y0 if trailer is None else trailer,
        y0.stride(0), y0.stride(1), y1.stride(0), y1.stride(1),
        hidden,
        TOPK=topk, ROUTE_MAP=route_map, GROUP0=group0, BLOCK=block,
        num_warps=4,
    )
