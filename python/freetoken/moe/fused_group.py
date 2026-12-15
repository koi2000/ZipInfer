"""Per-group fused decode MoE orchestration (FREETOKEN_FUSED_GROUP_MOE=1).

The repository's decode path runs four kernels over all eight routes (w1 GEMV,
gated activation, w2 GEMV, sum-reduce) and can only start after every missing
expert row has crossed PCIe. Here the routes are split into two groups: the
single ensure plan is partitioned device-side into two copy plans, the first
group's rows land first, and its two kernels run while the second group's rows
are still copying.

Two layouts:

* 4+4 (default): the fixed contiguous ``[0,4)`` / ``[4,8)`` split.
* trailer (``FREETOKEN_FUSED_GROUP_TRAILER=1``): the first group is every
  column but the one with the most misses this step; the last group is that one
  column. The last group's exposed GEMV is then one route instead of four, and
  because the busiest column always owns at least 1/topk of the miss bytes it
  is always large enough to hide the first group's compute. Exactness is
  unchanged: the last kernel folds all top-k rows in reference order.

Both groups use the same two kernels:

* ``group_gate_up_act`` -- w1 GEMV + gated activation for the group's routes;
* ``group_down`` -- w2 GEMV; the first group stores its weighted bf16 route
  rows, the last reads them and folds all routes in reference order.

The per-route math (``BLOCK_SIZE_K`` chunking, bf16 intermediate rounding, silu,
weighted bf16 output, fp32 accumulation order) matches the reference kernels, so
the result is bit-identical (see ``benchmarks/fused_group_moe_micro.py``).
"""

from __future__ import annotations

import os

import torch

from freetoken.kernel.triton.fused_group_copy_gemv import (
    trailer_down_fold_copy,
    trailer_gate_up_act_copy,
)
from freetoken.kernel.triton.fused_group_moe import group_down, group_gate_up_act

# The reference decode kernels use BLOCK_SIZE_N=32 / BLOCK_SIZE_K=64 / 8 warps.
# A different tile changes the fp32 reduction order, and one bf16 ulp can flip a
# greedy token over 512 steps (measured: BLOCK_N=8/16 changes the output sha), so
# the defaults mirror the reference tile. Matched layouts that are also bitwise
# identical (verified over random tokens) are BLOCK_N=16/warps=4 and 32/8; the
# env overrides exist to re-check a new device, not to ship a faster tile.
BLOCK_N = int(os.getenv("FREETOKEN_FUSED_GROUP_BN", "32"))
DOWN_BLOCK_N = int(os.getenv("FREETOKEN_FUSED_GROUP_DOWN_BN", "32"))
BLOCK_K = 64
NUM_WARPS = int(os.getenv("FREETOKEN_FUSED_GROUP_WARPS", "8"))
DOWN_WARPS = int(os.getenv("FREETOKEN_FUSED_GROUP_DOWN_WARPS", str(NUM_WARPS)))
NUM_STAGES = 2

# Copy+GEMV trailer kernels: same tile defaults as the group kernels (bitwise
# identical to the reference), with the pipeline depth and grid width exposed so a
# new device can re-check them. They read the row over PCIe while group 0 computes,
# so more in-flight bytes / more CTAs can matter here even when solo throughput is
# already at the copy kernel's.
COPY_BN = int(os.getenv("FREETOKEN_FUSED_GROUP_COPY_BN", str(BLOCK_N)))
COPY_WARPS = int(os.getenv("FREETOKEN_FUSED_GROUP_COPY_WARPS", str(NUM_WARPS)))
COPY_DOWN_BN = int(os.getenv("FREETOKEN_FUSED_GROUP_COPY_DOWN_BN", str(DOWN_BLOCK_N)))
COPY_DOWN_WARPS = int(os.getenv("FREETOKEN_FUSED_GROUP_COPY_DOWN_WARPS", str(DOWN_WARPS)))
COPY_STAGES = int(os.getenv("FREETOKEN_FUSED_GROUP_COPY_STAGES", str(NUM_STAGES)))

GROUP_SIZE = 4


def decode_groups(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    events,
    cache,
    copy_gemv=None,
) -> torch.Tensor:
    """Run the two fused route groups; returns the routed output [M, H].

    ``copy_gemv`` is ``(host gate_up bank, host down bank, src_row, num_miss)`` when
    ``FREETOKEN_FUSED_GROUP_COPY_GEMV`` is active: the trailer route's kernels then
    pull its row straight out of host memory (copying it into the slot in pass)
    instead of waiting for a separate H2D. At bs=1 that row is the last thing on the
    copy critical path, so this removes the one-route GEMV tail after it.
    """
    m, topk = topk_ids.shape
    hidden = hidden_states.shape[1]
    intermediate = w2.shape[2]
    assert hidden_states.is_contiguous() and hidden_states.dtype == torch.bfloat16
    assert w1.is_contiguous() and w2.is_contiguous()
    assert w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
    assert w1.shape[1] == 2 * intermediate and w2.shape[1] == hidden
    assert topk_weights.is_contiguous() and topk_ids.is_contiguous()
    assert topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
    assert topk % 2 == 0 and topk > 1
    assert hidden % BLOCK_K == 0 and intermediate % BLOCK_K == 0
    act = torch.empty((m, topk, intermediate), device=hidden_states.device, dtype=hidden_states.dtype)
    partial = torch.empty((m, topk, hidden), device=hidden_states.device, dtype=hidden_states.dtype)
    out = torch.empty_like(hidden_states)

    if copy_gemv is not None:
        # Same 7+1 schedule, but the trailer row is moved by its own GEMV kernels:
        # the gate_up half starts on the copy stream right after copy 0 (overlapping
        # group 0's compute) and the down half runs once group 0's route rows exist.
        trailer = cache.fused_group_trailer_slot
        host_gu, host_dn, src_row, num_miss = copy_gemv
        cache.wait_copy_done(events[0])
        side = cache.copy_stream()
        with torch.cuda.stream(side):
            trailer_gate_up_act_copy(
                hidden_states, w1, act, topk_ids, trailer, host_gu, src_row, num_miss,
                hidden=hidden, intermediate=intermediate, topk=topk,
                block_n=COPY_BN, block_k=BLOCK_K, num_warps=COPY_WARPS, num_stages=COPY_STAGES,
            )
            gate_up_done = torch.cuda.Event()
            gate_up_done.record(side)
        group_gate_up_act(
            hidden_states, w1, act, topk_ids, group_start=0,
            hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=topk - 1, route_mode=1, trailer=trailer,
            block_n=BLOCK_N, block_k=BLOCK_K, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
        )
        group_down(
            act, w2, out, topk_weights, topk_ids, group_start=0, sum_routes=False,
            partial=partial, hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=topk - 1, route_mode=1, trailer=trailer,
            block_n=DOWN_BLOCK_N, block_k=BLOCK_K, num_warps=DOWN_WARPS, num_stages=NUM_STAGES,
        )
        torch.cuda.current_stream(hidden_states.device).wait_event(gate_up_done)
        trailer_down_fold_copy(
            act, w2, out, partial, topk_weights, topk_ids, trailer, host_dn, src_row, num_miss,
            hidden=hidden, intermediate=intermediate, topk=topk,
            block_n=COPY_DOWN_BN, block_k=BLOCK_K, num_warps=COPY_DOWN_WARPS,
            num_stages=COPY_STAGES,
        )
        return out

    if getattr(cache, "fused_group_trailer_active", getattr(cache, "fused_group_trailer", False)):
        trailer = cache.fused_group_trailer_slot
        cache.wait_copy_done(events[0])
        group_gate_up_act(
            hidden_states, w1, act, topk_ids, group_start=0,
            hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=topk - 1, route_mode=1, trailer=trailer,
            block_n=BLOCK_N, block_k=BLOCK_K, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
        )
        group_down(
            act, w2, out, topk_weights, topk_ids, group_start=0, sum_routes=False,
            partial=partial, hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=topk - 1, route_mode=1, trailer=trailer,
            block_n=DOWN_BLOCK_N, block_k=BLOCK_K, num_warps=DOWN_WARPS, num_stages=NUM_STAGES,
        )

        prefetch = getattr(cache, "decode_prefetch", None)
        if prefetch is not None:
            from freetoken.kernel.triton.l2_prefetch import l2_touch

            # Copy 1 is still in flight and the main stream is about to block on it;
            # spend that idle window pulling the next layer's projections into L2. The
            # gate skips the warm-up when the trailer column hit and copy 1 is empty,
            # where it would otherwise run serially instead of under the copy.
            l2_touch(prefetch, gate=getattr(cache, "_group_num1", None))
        cache.wait_copy_done(events[1])
        group_gate_up_act(
            hidden_states, w1, act, topk_ids, group_start=0,
            hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=1, route_mode=2, trailer=trailer,
            block_n=BLOCK_N, block_k=BLOCK_K, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
        )
        group_down(
            act, w2, out, topk_weights, topk_ids, group_start=0, sum_routes=False,
            partial=partial, hidden=hidden, intermediate=intermediate, topk=topk,
            group_size=1, route_mode=2, fold_all=True, trailer=trailer,
            block_n=DOWN_BLOCK_N, block_k=BLOCK_K, num_warps=DOWN_WARPS, num_stages=NUM_STAGES,
        )
        return out

    cache.wait_copy_done(events[0])
    group_gate_up_act(
        hidden_states, w1, act, topk_ids, group_start=0,
        hidden=hidden, intermediate=intermediate, topk=topk,
        group_size=GROUP_SIZE,
        block_n=BLOCK_N, block_k=BLOCK_K, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
    )
    group_down(
        act, w2, out, topk_weights, topk_ids, group_start=0, sum_routes=False, partial=partial,
        hidden=hidden, intermediate=intermediate, topk=topk, group_size=GROUP_SIZE,
        block_n=DOWN_BLOCK_N, block_k=BLOCK_K, num_warps=DOWN_WARPS, num_stages=NUM_STAGES,
    )

    cache.wait_copy_done(events[1])
    group_gate_up_act(
        hidden_states, w1, act, topk_ids, group_start=GROUP_SIZE,
        hidden=hidden, intermediate=intermediate, topk=topk, group_size=GROUP_SIZE,
        block_n=BLOCK_N, block_k=BLOCK_K, num_warps=NUM_WARPS, num_stages=NUM_STAGES,
    )
    group_down(
        act, w2, out, topk_weights, topk_ids, group_start=GROUP_SIZE, sum_routes=True, partial=partial,
        hidden=hidden, intermediate=intermediate, topk=topk, group_size=GROUP_SIZE,
        partial_rows=GROUP_SIZE,
        block_n=DOWN_BLOCK_N, block_k=BLOCK_K, num_warps=DOWN_WARPS, num_stages=NUM_STAGES,
    )
    return out
