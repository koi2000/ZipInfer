from __future__ import annotations

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from flashlib.kernels.slot_cache import lru_ensure

# Hybrid backend: which of a step's missing experts to fetch (when capped below the miss
# count). "recency" (default) fetches the experts most-recently active before this step
# (LRU on the expert -> prioritizes recurring misses, lowering the steady miss rate);
# "lowest_id" fetches the smallest expert ids (the original, routing-blind heuristic).
_HYBRID_FETCH_BY_RECENCY = (
    os.getenv("FREETOKEN_HYBRID_FETCH", "recency").strip().lower() != "lowest_id"
)
# How fetch_fraction * misses becomes a fetch count: "min-wait" (default) picks the integer
# that makes the PCIe fetch and the CPU compute finish closest together, "stochastic" rounds
# up with probability equal to the fractional part, "prefer-fetch" always rounds up.
_HYBRID_FETCH_ROUNDING = {"min-wait": 0, "stochastic": 1, "prefer-fetch": 2}
_hybrid_fetch_round = (os.getenv("FREETOKEN_HYBRID_FETCH_ROUND") or "min-wait").strip().lower()
if _hybrid_fetch_round not in _HYBRID_FETCH_ROUNDING:
    raise ValueError(f"FREETOKEN_HYBRID_FETCH_ROUND={_hybrid_fetch_round!r}: expected one of {sorted(_HYBRID_FETCH_ROUNDING)}")
_HYBRID_FETCH_ROUND = _HYBRID_FETCH_ROUNDING[_hybrid_fetch_round]
_HYBRID_FETCH_SEED = 0
# Phase 2 of the hybrid ensure kernel scans a pool wider than this in tiles of this width.
_HYBRID_EVICT_CHUNK = 8192


def ensure_experts(
    cache, layer_id: int, expert_ids: torch.Tensor, *, plan_slot: int = 0
) -> None:
    """Make this layer's routed experts resident; rewrite ``expert_ids`` to slot ids.

    Delegates to flashlib's slot cache when static, or our dynamic ``active_slots_gpu``
    LRU kernel when a ``UnifiedVMMPool`` backs this cache (0 Graph recapture on shrink/grow).
    ``plan_slot=1`` writes the copy plan to the secondary Ping-Pong plan buffers so two
    microbatches can overlap H2D without racing on ``evict_slots/src_indices/num_indices``.
    """
    id_of_slot, usage = cache.pool_state(layer_id)
    if plan_slot == 0:
        evict_slots, src_indices, num_indices = cache.evict_slots, cache.src_indices, cache.num_indices
    else:
        evict_slots, src_indices, num_indices = cache._pp_evict_slots, cache._pp_src_indices, cache._pp_num_indices
    if getattr(cache, "vmm_pool", None) is not None and len(cache.pool_sizes) == 1:
        _ensure_experts_gpu_vmm(
            cache,
            layer_id,
            expert_ids,
            id_of_slot,
            usage,
            evict_slots=evict_slots,
            src_indices=src_indices,
            num_indices=num_indices,
        )
        return
    lru_ensure(
        expert_ids,
        cache.slot_for_id.view(-1),
        id_of_slot,
        usage,
        cache.step,
        expert_ids,
        src_indices,
        evict_slots,
        num_indices,
        stats=cache.lru_stats[layer_id] if cache.collect_stats else None,
        id_base=layer_id * cache.num_experts,
    )


def prefetch_experts_capped(
    cache,
    layer_id: int,
    pred_ids: torch.Tensor,
    max_fetch: int,
    *,
    plan_slot: int = 0,
) -> None:
    """Speculative capped-fetch LRU prefetch into dedicated prefetch plan buffers.

    100% CUDA-Graph safe, respects dynamic ``active_slots_gpu``, NEVER mutates ``pred_ids``
    or ``lru_stats``, caps fetches strictly to ``max_fetch``, and prioritizes multi-token
    missing candidates by rank-weighted frequency ``sum(k_pref - rank)``.
    """
    assert pred_ids.is_cuda, "prefetch_experts_capped runs on GPU"
    id_of_slot, usage = cache.pool_state(layer_id)
    num_slots = id_of_slot.numel()
    block_e = triton.next_power_of_2(cache.num_experts)
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    num_warps = 8 if chunk >= 4096 else 4
    k_pref = int(pred_ids.shape[-1]) if pred_ids.ndim >= 2 else int(pred_ids.numel())
    k_pref = max(1, k_pref)
    slot_idx = int(plan_slot) & 1
    pref_evict = cache._pref_evict_slots[slot_idx]
    pref_src = cache._pref_src_indices[slot_idx]
    pref_num = cache._pref_num_indices[slot_idx]
    pref_stats = getattr(cache, "pref_stats", None)
    collect_pref = bool(cache.collect_stats and pref_stats is not None)
    _prefetch_experts_capped_kernel[(1,)](
        pred_ids.contiguous(),
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        pref_evict,
        pref_src,
        pref_num,
        cache.active_slots_gpu,
        pref_stats if collect_pref else pred_ids,
        layer_id,
        int(pred_ids.numel()),
        k_pref,
        int(max(0, max_fetch)),
        cache.num_experts,
        num_slots,
        BLOCK_E=block_e,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        PREF_STATS=collect_pref,
        num_warps=num_warps,
    )


class HybridRoutes(NamedTuple):
    """One layer's routes split between the GPU and the CPU, each [bs, top_k]."""

    gpu_slots: torch.Tensor  # cache slot of each route; a CPU route is -1, or 0 with clamp
    gpu_w: torch.Tensor  # router weights, 0 for a CPU route
    cpu_ids: torch.Tensor  # expert ids, -1 for a GPU route


def ensure_experts_hybrid(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    max_fetch: int,
    fetch_fraction: float = 0.0,
    clamp: bool = False,
    fetch_cap: int | None = None,
    pcie_only_thresh: int = 0,
    pcie_only_thresh_lo: int = 0,
    shadow_fetch: int = 0,
) -> HybridRoutes:
    """Capped-fetch variant of ``ensure_experts`` (hybrid backend).

    Identical LRU bookkeeping, but only the first ``max_fetch`` of this step's missing
    experts are given a slot and scheduled for copy; the overflow misses stay
    non-resident and their ``expert_ids`` positions are rewritten to ``-1`` (compute on
    the CPU). ``fetch_fraction`` > 0 replaces the fixed cap with the bandwidth-matched
    split (fraction = pcie_ov / (pcie_ov + cpu_ov)): fetch ~fraction of the step's misses,
    rounded as ``FREETOKEN_HYBRID_FETCH_ROUND`` says (default: the integer that makes the
    PCIe fetch and the CPU overflow compute finish closest together).
    ``pcie_only_thresh`` / ``pcie_only_thresh_lo`` dynamically gate small-miss layers to
    100% PCIe (``cpu_misses == 0``, zero CPU wakeup/sync bubble, full GPU LRU warming)
    selecting between high-residency (>=28% live VMM slots) and low-residency thresholds
    device-side without CUDA graph recapture.
    ``num_indices`` = capped fetch count (copy_missing); ``num_missing_full`` =
    pre-cap miss count (stats).

    The same launch splits the routes: ``expert_ids`` becomes the GPU slots in place, and
    ``clamp`` gives CPU routes slot 0 instead of -1 for GEMM kernels that read every slot.
    ``fetch_cap`` bounds the fetch count after ``max_fetch`` / ``fetch_fraction`` (a fixed-size staging buffer)."""
    assert expert_ids.is_cuda, "the hybrid ensure kernel runs on the GPU"
    # Q16 fixed point: the kernel caps in integers.
    frac_q16 = min(1 << 16, max(0, round(fetch_fraction * (1 << 16))))
    weights = weights.contiguous()
    routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    cap = cache.num_experts if fetch_cap is None else fetch_cap
    _ensure_experts_hybrid_gpu(
        cache,
        layer_id,
        expert_ids,
        weights,
        routes,
        clamp,
        max_fetch,
        frac_q16,
        cap,
        int(max(0, pcie_only_thresh)),
        int(max(0, pcie_only_thresh_lo)),
        int(max(0, shadow_fetch)),
    )
    return routes


def prefill_hit_compact(cache, layer_id: int) -> None:
    """Compact this layer's cache-resident experts into gather indices, device-side.

    hit = slot_for_id[layer_id][e] in [threshold, active_slots_gpu) (the double buffer owns
    slots below threshold, and VMM shrink unmaps slots >= active_slots_gpu).
    """
    num_experts = cache.num_experts
    _prefill_hit_compact_kernel[(1,)](
        cache.slot_for_id[layer_id],
        cache._prefill_hit_dst,
        cache._prefill_hit_src,
        cache._prefill_hit_num,
        cache.active_slots_gpu,
        cache._pool_stable_from[cache.pool_of_layer[layer_id]],
        num_experts,
        BLOCK=triton.next_power_of_2(num_experts),
    )


def materialize_layer(cache, layer_id: int) -> None:
    if len(cache.pool_sizes) == 1:
        _materialize_layer_gpu(cache, layer_id)
        return
    # staging buffer 0 may overlap several pools, so it only holds the layer for this forward and registers nothing
    E = cache.num_experts
    cache._invalidate_prefill_buffer(0, layer_id)
    rows = torch.arange(E, dtype=torch.int32, device=cache.device)
    cache.evict_slots[:E].copy_(rows)
    cache.src_indices[:E].copy_(rows)
    cache.num_indices.fill_(E)


def reset_cache(cache) -> None:
    _reset_cache_gpu(cache)






def _ensure_experts_gpu_vmm(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    id_of_slot: torch.Tensor,
    usage: torch.Tensor,
    *,
    evict_slots: torch.Tensor | None = None,
    src_indices: torch.Tensor | None = None,
    num_indices: torch.Tensor | None = None,
) -> None:
    num_slots = id_of_slot.numel()
    block_e = triton.next_power_of_2(cache.num_experts)
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    num_warps = 8 if chunk >= 4096 else 4
    stats_ptr = cache.lru_stats[layer_id] if cache.collect_stats else expert_ids
    _ensure_experts_gpu_vmm_kernel[(1,)](
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.evict_slots if evict_slots is None else evict_slots,
        cache.src_indices if src_indices is None else src_indices,
        cache.num_indices if num_indices is None else num_indices,
        cache.active_slots_gpu,
        stats_ptr,
        layer_id,
        expert_ids.numel(),
        cache.num_experts,
        num_slots,
        BLOCK_E=block_e,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        STATS=cache.collect_stats,
        num_warps=num_warps,
    )


def _ensure_experts_hybrid_gpu(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    routes: HybridRoutes,
    clamp: bool,
    max_fetch: int,
    frac_q16: int,
    fetch_cap: int,
    pcie_only_thresh: int = 0,
    pcie_only_thresh_lo: int = 0,
    shadow_fetch: int = 0,
) -> None:
    from freetoken.zip_config import zipinfer_active, zipinfer_deterministic

    id_of_slot, usage = cache.pool_state(layer_id)
    num_slots = id_of_slot.numel()
    block_e = triton.next_power_of_2(cache.num_experts)
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    # with 4 warps a 4096+ chunk spills on sm80-sm89
    num_warps = 8 if chunk >= 4096 else 4
    small = num_slots <= chunk
    expert_freq = getattr(cache, "_expert_freq", None)
    tiny_lfu_bip = (
        zipinfer_active()
        and (not zipinfer_deterministic())
        and _HYBRID_FETCH_BY_RECENCY
        and len(cache.pool_sizes) == 1
        and small
        and expert_freq is not None
        and expert_ids.numel() >= 32
    )
    use_pcie_gate = (pcie_only_thresh > 0) or (pcie_only_thresh_lo > 0) or (shadow_fetch > 0)
    _ensure_experts_hybrid_kernel[(1,)](
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.num_missing_full,
        cache.expert_recency,
        expert_freq if expert_freq is not None else cache.active_mask,
        weights,
        routes.cpu_ids,
        routes.gpu_w,
        *(cache.hybrid_stats if cache.collect_stats else (expert_ids,) * 2),
        cache.active_slots_gpu,
        layer_id,
        expert_ids.numel(),
        int(max_fetch),
        int(frac_q16),
        int(fetch_cap),
        int(pcie_only_thresh),
        int(pcie_only_thresh_lo),
        int(shadow_fetch),
        cache.num_experts,
        cache.num_layers,
        num_slots,
        _HYBRID_FETCH_SEED,
        BLOCK_E=block_e,
        CHUNK=chunk,
        SMALL=small,
        BY_RECENCY=_HYBRID_FETCH_BY_RECENCY,
        ROUND=_HYBRID_FETCH_ROUND,
        CLAMP=clamp,
        STATS=cache.collect_stats,
        TINY_LFU_BIP=tiny_lfu_bip,
        USE_PCIE_GATE=use_pcie_gate,
        num_warps=num_warps,
    )


def _materialize_layer_gpu(cache, layer_id: int) -> None:
    block = triton.next_power_of_2(max(cache.num_experts, cache.cache_size))
    _materialize_layer_kernel[(1,)](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.active_slots_gpu,
        layer_id,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


def _reset_cache_gpu(cache) -> None:
    block = 256
    total_ids = cache.num_layers * cache.num_experts
    grid = (triton.cdiv(max(total_ids, cache.cache_size), block),)
    _reset_cache_kernel[grid](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.active_mask,
        cache.num_indices,
        cache.active_slots_gpu,
        total_ids,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


@triton.jit
def _reset_cache_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    num_indices_ptr,
    active_slots_ptr,
    total_ids: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    eff_active = tl.minimum(tl.load(active_slots_ptr), cache_size)
    tl.store(slot_for_id_ptr + off, -1, mask=off < total_ids)
    tl.store(id_of_slot_ptr + off, -1, mask=off < cache_size)
    # Keep unmapped VMM tail slots [eff_active, cache_size) permanently locked at INT64_MAX!
    u_init = tl.where(off < eff_active, tl.zeros((BLOCK,), dtype=tl.int64), 9223372036854775807)
    tl.store(usage_ptr + off, u_init, mask=off < cache_size)
    tl.store(active_mask_ptr + off, 0, mask=off < num_experts)
    if tl.program_id(0) == 0:
        tl.store(step_ptr, 0)
        tl.store(num_indices_ptr, 0)


@triton.jit
def _materialize_layer_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    active_slots_ptr,
    layer_id: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    eff_active = tl.minimum(tl.load(active_slots_ptr), cache_size)
    expert_mask = off < num_experts
    slot_mask = off < eff_active
    slot = off

    base = layer_id * num_experts
    old_id = tl.load(id_of_slot_ptr + slot, mask=slot_mask, other=-1)
    # Flat ids make "belongs to this layer" a range check instead of a field compare.
    same_layer = slot_mask & (old_id >= base) & (old_id < base + num_experts)
    tl.store(id_of_slot_ptr + slot, -1, mask=same_layer)
    tl.store(usage_ptr + slot, 0, mask=same_layer)

    old_valid = expert_mask & (old_id >= 0) & (~same_layer)
    tl.store(slot_for_id_ptr + old_id, -1, mask=old_valid)

    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    tl.store(id_of_slot_ptr + slot, base + off, mask=expert_mask)
    tl.store(slot_for_id_ptr + base + off, slot, mask=expert_mask)
    tl.store(usage_ptr + slot, step, mask=expert_mask)
    tl.store(evict_slots_ptr + off, slot, mask=expert_mask)
    tl.store(src_indices_ptr + off, off, mask=expert_mask)  # layer-local row
    tl.store(num_indices_ptr, num_experts)


@triton.jit(do_not_specialize=["layer_id", "num_active", "cache_size", "id_of_slot_ptr", "usage_ptr"])
def _ensure_experts_gpu_vmm_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    active_slots_ptr,
    stats_ptr,
    layer_id,
    num_active,
    num_experts: tl.constexpr,
    cache_size,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    STATS: tl.constexpr,
):
    """Pure-GPU LRU ensure respecting dynamic ``active_slots_gpu`` (0 Graph recapture on VMM shrink/grow)."""
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    eff_cache_size = tl.minimum(tl.load(active_slots_ptr), cache_size)
    base = layer_id * num_experts

    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    is_active = tl.zeros((BLOCK_E,), dtype=tl.int1)
    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        is_active = is_active | (off_e == e)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_hit = is_active & (slot >= 0) & (slot < eff_cache_size)
    is_missing = is_active & (~is_hit) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    tl.store(num_indices_ptr, num_missing.to(tl.int64))
    tl.store(usage_ptr + slot, step, mask=is_hit)

    missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1
    if num_missing > 0:
        off_k = tl.arange(0, CHUNK)
        tl.debug_barrier()
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < eff_cache_size, other=9223372036854775807).to(tl.int64)
        for i in tl.range(num_missing):
            if SMALL:
                victim = tl.argmin(u_reg, axis=0).to(tl.int32)
                u_reg = tl.where(off_k == victim, step, u_reg)
            else:
                best_u = tl.full((), 9223372036854775807, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, eff_cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < eff_cache_size, other=9223372036854775807).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s
            old_id = tl.load(id_of_slot_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
            e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(slot_for_id_ptr + base + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(evict_slots_ptr + i, victim)
            tl.store(src_indices_ptr + i, e)
            tl.debug_barrier()
    tl.debug_barrier()

    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        s = tl.load(slot_for_id_ptr + base + e)
        tl.debug_barrier()
        tl.store(expert_ids_ptr + i, s)

    # flashlib Stat column layout: [0]=ACTIVE, [1]=MISS, [2]=CALLS
    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + n_active)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_missing)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + 1)


@triton.jit(
    do_not_specialize=[
        "layer_id",
        "num_pred",
        "k_pref",
        "max_fetch",
        "cache_size",
        "id_of_slot_ptr",
        "usage_ptr",
        "pref_evict_ptr",
        "pref_src_ptr",
        "pref_num_ptr",
    ]
)
def _prefetch_experts_capped_kernel(
    pred_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    pref_evict_ptr,
    pref_src_ptr,
    pref_num_ptr,
    active_slots_ptr,
    pref_stats_ptr,
    layer_id,
    num_pred,
    k_pref,
    max_fetch,
    num_experts: tl.constexpr,
    cache_size,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    PREF_STATS: tl.constexpr,
):
    """Capped speculative LRU prefetch into dedicated plan buffers (0 lru_stats mutation)."""
    eff_cache_size = tl.minimum(tl.load(active_slots_ptr), cache_size)
    base = layer_id * num_experts

    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    cand_score = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for i in tl.range(num_pred):
        e = tl.load(pred_ids_ptr + i)
        rank = i % k_pref
        w = k_pref - rank
        cand_score += tl.where(off_e == e, w, 0)

    is_cand = (cand_score > 0) & e_mask
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_hit = is_cand & (slot >= 0) & (slot < eff_cache_size)
    is_missing = is_cand & (~is_hit) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    n_hits = tl.sum(is_hit.to(tl.int32))
    avail_slots = tl.maximum(eff_cache_size - n_hits, 0)
    num_fetch = tl.minimum(tl.minimum(num_missing, max_fetch), avail_slots)
    tl.store(pref_num_ptr, num_fetch.to(tl.int64))

    if num_fetch > 0:
        step = tl.load(step_ptr) + 1
        tl.store(step_ptr, step)
        # Protect predicted resident hits of this layer from ever being chosen as victims.
        tl.store(usage_ptr + slot, step, mask=is_hit)
        score = tl.where(
            is_missing,
            cand_score.to(tl.int64) * num_experts + (num_experts - 1 - off_e),
            -1,
        ).to(tl.int64)

        off_k = tl.arange(0, CHUNK)
        tl.debug_barrier()
        if SMALL:
            u_reg = tl.load(
                usage_ptr + off_k, mask=off_k < eff_cache_size, other=9223372036854775807
            ).to(tl.int64)
        for i in tl.range(num_fetch):
            if SMALL:
                victim = tl.argmin(u_reg, axis=0).to(tl.int32)
                u_reg = tl.where(off_k == victim, step, u_reg)
            else:
                best_u = tl.full((), 9223372036854775807, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, eff_cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(
                        usage_ptr + offs, mask=offs < eff_cache_size, other=9223372036854775807
                    ).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s
            old_id = tl.load(id_of_slot_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
            e = tl.argmax(score, axis=0).to(tl.int32)
            score = tl.where(off_e == e, -1, score)
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(slot_for_id_ptr + base + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(pref_evict_ptr + i, victim)
            tl.store(pref_src_ptr + i, e)
            tl.debug_barrier()

    if PREF_STATS:
        tl.store(pref_stats_ptr + 0, tl.load(pref_stats_ptr + 0) + num_missing.to(tl.int64))
        tl.store(pref_stats_ptr + 1, tl.load(pref_stats_ptr + 1) + num_fetch.to(tl.int64))
        tl.store(pref_stats_ptr + 2, tl.load(pref_stats_ptr + 2) + 1)




@triton.jit(
    do_not_specialize=[
        "layer_id",
        "num_active",
        "max_fetch",
        "fetch_frac_q16",
        "fetch_cap",
        "pcie_only_thresh",
        "pcie_only_thresh_lo",
        "shadow_fetch",
        "cache_size",
        "id_of_slot_ptr",
        "usage_ptr",
    ]
)
def _ensure_experts_hybrid_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    num_missing_full_ptr,
    expert_recency_ptr,
    expert_freq_ptr,
    weights_ptr,
    cpu_ids_ptr,
    gpu_w_ptr,
    stats_ptr,
    stats_layer_ptr,
    active_slots_ptr,
    layer_id,
    num_active,
    max_fetch,
    fetch_frac_q16,
    fetch_cap,
    pcie_only_thresh,
    pcie_only_thresh_lo,
    shadow_fetch,
    num_experts: tl.constexpr,
    num_layers: tl.constexpr,
    cache_size,
    seed,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    BY_RECENCY: tl.constexpr,
    ROUND: tl.constexpr,
    CLAMP: tl.constexpr,
    STATS: tl.constexpr,
    TINY_LFU_BIP: tl.constexpr,
    USE_PCIE_GATE: tl.constexpr,
):
    """Capped-fetch timestamp-LRU (hybrid backend) with dynamic ``active_slots_gpu`` upper bound,
    live-VMM-aware small-miss PCIe-only gating (never slower than offload), and optional
    TinyLFU-BIP scan-resistant bypass insertion for multi-token verify/batch."""
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    eff_cache_size = tl.minimum(tl.load(active_slots_ptr), cache_size)
    base = layer_id * num_experts

    # ---- Phase 1: active + missing over experts ----
    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    if TINY_LFU_BIP:
        tok_cnt = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for i in tl.range(num_active):
            e = tl.load(expert_ids_ptr + i)
            tok_cnt += (off_e == e).to(tl.int32)
        is_active = tok_cnt > 0
    else:
        is_active = tl.zeros((BLOCK_E,), dtype=tl.int1)
        for i in tl.range(num_active):
            e = tl.load(expert_ids_ptr + i)
            is_active = is_active | (off_e == e)
    tl.store(active_mask_ptr + off_e, is_active.to(tl.int32), mask=e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_hit = is_active & (slot >= 0) & (slot < eff_cache_size)
    is_missing = is_active & (~is_hit) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    # Cap the fetches; the overflow misses are computed on the CPU (left non-resident).
    if fetch_frac_q16 > 0:
        if USE_PCIE_GATE:
            # Live VMM-aware residency checks (zero Graph recapture when KV shrinks MoE slots!):
            #   - >=28% VRAM residency: high-residency small-miss gate to avoid CPU sync bubbles.
            #   - >=42% VRAM residency: very-high-residency regime where GPU shadow (shared + hits)
            #     hides `shadow_fetch` PCIe fetches for free; reserving them prevents 20-33pp LRU collapse.
            is_high_res = (eff_cache_size * 100) >= (num_layers * num_experts * 28)
            is_vhigh_res = (eff_cache_size * 100) >= (num_layers * num_experts * 42)
            eff_pcie_gate = tl.where(is_high_res, pcie_only_thresh, pcie_only_thresh_lo)
            eff_shadow = tl.where(is_vhigh_res, shadow_fetch, 0)
            eff_pcie_gate = tl.maximum(eff_pcie_gate, tl.where(eff_shadow > 0, eff_shadow + 1, 0))
            if num_missing <= eff_pcie_gate:
                # Small miss count: fetch 100% over PCIe (cpu_misses == 0 -> publish_kernel skips
                # CPU doorbell -> zero sync bubble + full GPU LRU cache warm-up!).
                max_fetch = num_missing
            else:
                # First `eff_shadow` fetches are hidden behind the GPU shadow window for free;
                # balance only the overflow `(num_missing - eff_shadow)` by PCIe/CPU bandwidth ratio.
                rem_miss = num_missing - eff_shadow
                lo = (rem_miss * fetch_frac_q16) >> 16
                if ROUND == 1:
                    # step is unique per launch, so each (layer, step) draws its own number
                    rem = (rem_miss * fetch_frac_q16) & 0xFFFF
                    u = tl.rand(seed, (step & 0x7FFFFFFF).to(tl.int32))
                    split_f = lo + ((u * 65536.0) < rem.to(tl.float32)).to(tl.int32)
                elif ROUND == 2:
                    split_f = (rem_miss * fetch_frac_q16 + 0xFFFF) >> 16
                else:
                    cost_lo = tl.maximum(lo * ((1 << 16) - fetch_frac_q16), (rem_miss - lo) * fetch_frac_q16)
                    cost_hi = tl.maximum(
                        (lo + 1) * ((1 << 16) - fetch_frac_q16), (rem_miss - lo - 1) * fetch_frac_q16
                    )
                    split_f = tl.where(cost_lo <= cost_hi, lo, lo + 1)
                max_fetch = eff_shadow + split_f
                # On very-high-residency models (>=42%, e.g. Qwen4-FP8) or high-gate weak CPUs (gate>=2),
                # never starve the GPU LRU completely when misses > gate. On mid-residency (~30% ZipBF16)
                # with strong AVX2 (gate=1), allow pure bandwidth-optimal split when num_missing > 1.
                if (is_vhigh_res & (eff_pcie_gate > 0)) | (is_high_res & (eff_pcie_gate >= 2)):
                    max_fetch = tl.maximum(max_fetch, 1)
        else:
            lo = (num_missing * fetch_frac_q16) >> 16
            if ROUND == 1:
                rem = (num_missing * fetch_frac_q16) & 0xFFFF
                u = tl.rand(seed, (step & 0x7FFFFFFF).to(tl.int32))
                max_fetch = lo + ((u * 65536.0) < rem.to(tl.float32)).to(tl.int32)
            elif ROUND == 2:
                max_fetch = (num_missing * fetch_frac_q16 + 0xFFFF) >> 16
            else:
                cost_lo = tl.maximum(lo * ((1 << 16) - fetch_frac_q16), (num_missing - lo) * fetch_frac_q16)
                cost_hi = tl.maximum(
                    (lo + 1) * ((1 << 16) - fetch_frac_q16), (num_missing - lo - 1) * fetch_frac_q16
                )
                max_fetch = tl.where(cost_lo <= cost_hi, lo, lo + 1)
    # a pool smaller than num_experts may hold fewer free slots than misses
    num_fetch = tl.minimum(tl.minimum(num_missing, tl.minimum(max_fetch, fetch_cap)), eff_cache_size - tl.sum(is_hit.to(tl.int32)))
    tl.store(num_missing_full_ptr, num_missing.to(tl.int64))
    tl.store(num_indices_ptr, num_fetch.to(tl.int64))
    mru_stamp = step + 1 if TINY_LFU_BIP else step
    tl.store(usage_ptr + slot, mru_stamp, mask=is_hit)

    # Fetch-selection priority: encode (recency desc, id asc) -- or (decayed_freq desc, recency desc, id asc)
    # under TINY_LFU_BIP -- into one strictly-ordered int64 score so argmax has no ties.
    if USE_PCIE_GATE:
        fetch_all_fast = (num_fetch == num_missing) & (~TINY_LFU_BIP)
        missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1
    if TINY_LFU_BIP:
        rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
        freq = tl.load(expert_freq_ptr + base + off_e, mask=e_mask, other=0).to(tl.int64)
        age_passes = tl.where(rec >= 0, (step - rec) // num_layers, 64)
        decayed_freq = tl.where(age_passes >= 32, freq >> 2, tl.where(age_passes >= 12, freq >> 1, freq))
        new_freq = tl.minimum(decayed_freq + tok_cnt.to(tl.int64), 255)
        score = tl.where(
            is_missing,
            (new_freq << 42) + ((rec + 2) * num_experts) + (num_experts - 1 - off_e),
            -1152921504606846976,
        ).to(tl.int64)
        is_thrashing = (num_fetch * num_layers * 4) > eff_cache_size
    elif BY_RECENCY:
        rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
        score = tl.where(
            is_missing, rec * num_experts + (num_experts - 1 - off_e), -1152921504606846976
        ).to(tl.int64)
    else:
        if not USE_PCIE_GATE:
            missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1

    # ---- Phase 2: evict victims by argmin(usage), strictly within [0, eff_cache_size) ----
    if num_fetch > 0:
        off_k = tl.arange(0, CHUNK)
        tl.debug_barrier()  # the scan below must see the hit stamps
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < eff_cache_size, other=9223372036854775807).to(tl.int64)
        for i in tl.range(num_fetch):
            if SMALL:
                victim = tl.argmin(u_reg, axis=0).to(tl.int32)
                u_reg = tl.where(off_k == victim, mru_stamp, u_reg)
            else:
                best_u = tl.full((), 9223372036854775807, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, eff_cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < eff_cache_size, other=9223372036854775807).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s
            old_id = tl.load(id_of_slot_ptr + victim)
            if TINY_LFU_BIP:
                old_u = tl.load(usage_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
            if TINY_LFU_BIP:
                e = tl.argmax(score, axis=0).to(tl.int32)
                e_score = tl.max(score, axis=0)
                score = tl.where(off_e == e, -1152921504606846976, score)
            elif BY_RECENCY:
                if USE_PCIE_GATE:
                    if fetch_all_fast:
                        e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
                    else:
                        e = tl.argmax(score, axis=0).to(tl.int32)
                        score = tl.where(off_e == e, -1152921504606846976, score)
                else:
                    e = tl.argmax(score, axis=0).to(tl.int32)
                    score = tl.where(off_e == e, -1152921504606846976, score)
            else:
                e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(slot_for_id_ptr + base + e, victim)
            if TINY_LFU_BIP:
                # TinyLFU-BIP bypass insertion: in cyclic-thrashing regimes, stamp cold 1-hit scan
                # misses with usage=1 (bypass) so the next layer reuses these transient slots instead
                # of evicting other layers' hot experts. u_reg already holds mru_stamp so this layer
                # never picks victim twice (SMALL=True is guaranteed whenever TINY_LFU_BIP=True).
                if is_thrashing & (old_u >= 1):
                    e_freq = (e_score >> 42) & 0xFFFF
                    safe_oid = tl.maximum(old_id, 0)
                    old_f = tl.where(old_id >= 0, tl.load(expert_freq_ptr + safe_oid).to(tl.int64), 0)
                    old_r = tl.where(old_id >= 0, tl.load(expert_recency_ptr + safe_oid).to(tl.int64), -1)
                    old_age = tl.where(old_r >= 0, (step - old_r) // num_layers, 64)
                    old_df = tl.where(old_age >= 32, old_f >> 2, tl.where(old_age >= 12, old_f >> 1, old_f))
                    admit = tl.where(old_u == 1, (i == 0) & (e_freq >= 4), e_freq > old_df)
                    tl.store(usage_ptr + victim, tl.where(admit, mru_stamp, 1))
                else:
                    tl.store(usage_ptr + victim, mru_stamp)
            else:
                tl.store(usage_ptr + victim, mru_stamp)
            tl.store(evict_slots_ptr + i, victim)
            tl.store(src_indices_ptr + i, e)  # layer-local row
            tl.debug_barrier()  # the next scan must see this victim's stamp
    tl.debug_barrier()  # Phase 3 reads slot_for_id entries written above

    # ---- Phase 3: rewrite expert_ids -> slot id (hit/fetched) or -1 (overflow -> CPU) ----
    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        s = tl.load(slot_for_id_ptr + base + e)
        # every warp loads e, one thread stores below; a warp that loads after that store indexes with a slot id
        tl.debug_barrier()
        on_gpu = s >= 0
        tl.store(cpu_ids_ptr + i, tl.where(on_gpu, -1, e))
        tl.store(gpu_w_ptr + i, tl.where(on_gpu, tl.load(weights_ptr + i), 0.0))
        if CLAMP:
            s = tl.maximum(s, 0)
        tl.store(expert_ids_ptr + i, s)

    # stats_ptr: (missing, fetched, active, calls); stats_layer_ptr: the same per layer, [num_layers, 4]
    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + num_missing)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_fetch)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_active)
        tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + 1)
        row = stats_layer_ptr + layer_id * 4
        tl.store(row + 0, tl.load(row + 0) + num_missing)
        tl.store(row + 1, tl.load(row + 1) + num_fetch)
        tl.store(row + 2, tl.load(row + 2) + n_active)
        tl.store(row + 3, tl.load(row + 3) + 1)

    # Bump every active expert's recency (and decayed frequency under TINY_LFU_BIP) to this step.
    if TINY_LFU_BIP:
        tl.store(expert_freq_ptr + base + off_e, new_freq.to(tl.int32), mask=is_active & e_mask)
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)
    elif BY_RECENCY:
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)


@triton.jit(do_not_specialize=["threshold"])
def _prefill_hit_compact_kernel(
    slot_ptr,     # [num_experts] int32: this layer's slot_for_id row
    dst_ptr,      # [num_experts] int32 out: buffer rows (expert ids), compacted
    src_ptr,      # [num_experts] int32 out: pool-local slots, compacted
    num_ptr,      # [1] int64 out: hit count
    active_slots_ptr,  # [1] int32: dynamic VMM active upper bound
    threshold,    # first pool-local slot outside the staging buffers
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    lane = offs < num_experts
    eff_active = tl.load(active_slots_ptr)
    slots = tl.load(slot_ptr + offs, mask=lane, other=-1)
    is_hit = lane & (slots >= threshold) & (slots < eff_active)
    pos = tl.cumsum(is_hit.to(tl.int32)) - 1
    tl.store(dst_ptr + pos, offs.to(tl.int32), mask=is_hit)
    tl.store(src_ptr + pos, slots, mask=is_hit)
    tl.store(num_ptr, tl.sum(is_hit.to(tl.int64)))


@triton.jit
def _invalidate_slice_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    start,
    count,
    total_ids,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < count
    s = start + off
    old_id = tl.load(id_of_slot_ptr + s, mask=m, other=-1)
    valid = m & (old_id >= 0) & (old_id < total_ids)
    tl.store(slot_for_id_ptr + old_id, -1, mask=valid)
    tl.store(id_of_slot_ptr + s, -1, mask=m)
    tl.store(usage_ptr + s, 0, mask=m)


@triton.jit
def _invalidate_idx_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    slots_ptr,
    count,
    total_ids,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < count
    s = tl.load(slots_ptr + off, mask=m, other=0)
    old_id = tl.load(id_of_slot_ptr + s, mask=m, other=-1)
    valid = m & (old_id >= 0) & (old_id < total_ids)
    tl.store(slot_for_id_ptr + old_id, -1, mask=valid)
    tl.store(id_of_slot_ptr + s, -1, mask=m)
    tl.store(usage_ptr + s, 0, mask=m)


def invalidate_prefill_slots(cache, slots: slice | torch.Tensor) -> None:
    """Zero-sync GPU invalidation of prefill staging slots (avoids PyTorch nonzero() host sync)."""
    total_ids = int(cache.slot_for_id.numel())
    if isinstance(slots, slice):
        start, stop, step = slots.indices(int(cache.id_of_slot.numel()))
        if step == 1:
            count = max(0, stop - start)
            if count == 0:
                return
            block = 256
            _invalidate_slice_kernel[(triton.cdiv(count, block),)](
                cache.slot_for_id.view(-1),
                cache.id_of_slot,
                cache.usage,
                start,
                count,
                total_ids,
                BLOCK=block,
            )
            return
        slots = torch.arange(start, stop, step, dtype=torch.int64, device=cache.device)
    count = int(slots.numel())
    if count == 0:
        return
    block = 256
    _invalidate_idx_kernel[(triton.cdiv(count, block),)](
        cache.slot_for_id.view(-1),
        cache.id_of_slot,
        cache.usage,
        slots,
        count,
        total_ids,
        BLOCK=block,
    )
