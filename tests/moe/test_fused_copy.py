"""The fused multi-bank ``copy_missing`` path must move exactly the same bytes as the
legacy per-bank ``fast_index_copy_jit`` loop, for every miss count (including the
zero-copy case), across banks of differing per-row sizes.
"""

from __future__ import annotations

import time

import pytest
import torch

from freetoken.moe.offload_cache import _BANK_SCHEMAS, OffloadMoeCache

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# mxfp4_triton 6-bank schema with mixed 16B-aligned per-row sizes (bytes), >=256 so the
# legacy per-bank kernel's vectorized template is valid. Sizes not covered by a model in
# kernel/aot_models.py must be listed in its TEST_FEATURE_SIZES so the per-bank kernels
# stay prebuilt under FREETOKEN_DISABLE_JIT=1.
FEATS = [8192, 512, 256, 4096, 512, 256]


def _build_cache(num_layers, num_experts, cache_size):
    dev = torch.device("cuda")
    cache = OffloadMoeCache(
        num_layers=num_layers, num_experts=num_experts, cache_size=cache_size,
        device=dev, cache_policy="lru", prefill_overlap=False, quant_format="mxfp4_triton",
    )
    schema = _BANK_SCHEMAS["mxfp4_triton"]
    # Views into one flat tensor: only per-layer addressing matters here, not
    # independent allocations.
    sources = {
        name: list(torch.randint(0, 256, (num_layers * num_experts, feat), dtype=torch.uint8, device=dev)
                   .split(num_experts))
        for name, feat in zip(schema, FEATS)
    }
    cache.set_bank_sources(sources)  # also builds the fused-copy descriptor
    return cache


@CUDA
@pytest.mark.slow
@pytest.mark.parametrize("num_indices", [0, 1, 4, 8])
def test_fused_copy_matches_per_bank(num_indices):
    num_layers, num_experts, cache_size = 8, 8, 32
    layer_id = 3  # exercise a non-zero per-layer source selection, not just layer 0
    cache = _build_cache(num_layers, num_experts, cache_size)
    assert cache._copy_fused_ok, "fused copy should activate for 16B-aligned banks"
    # copy_missing resolves the per-layer source through this (normally set by
    # ensure_experts/materialize_layer); poked directly here since this test drives
    # evict_slots/src_indices/num_indices by hand.
    cache._pending_src_layer = layer_id

    cache.num_indices.fill_(num_indices)
    if num_indices:
        dev = torch.device("cuda")
        cache.evict_slots[:num_indices] = torch.arange(num_indices, dtype=torch.int32, device=dev) % cache_size
        # src_indices are layer-local expert rows (0..num_experts) under the new contract.
        cache.src_indices[:num_indices] = torch.arange(num_indices, dtype=torch.int32, device=dev) % num_experts

    # reference: legacy per-bank loop
    for _, c in cache.banks:
        c.zero_()
    cache._copy_fused_ok = False
    cache.copy_missing()
    torch.cuda.synchronize()
    ref = [c.clone() for _, c in cache.banks]

    # fused multi-bank launch
    for _, c in cache.banks:
        c.zero_()
    cache._copy_fused_ok = True
    cache.copy_missing()
    torch.cuda.synchronize()

    for b, (r, (_, c)) in enumerate(zip(ref, cache.banks)):
        assert torch.equal(r, c), f"bank {b} (feat={FEATS[b]}) fused != per-bank at num_indices={num_indices}"


@CUDA
@pytest.mark.parametrize("num_indices", [0, 1, 4, 8])
def test_bank_split_copy_matches_per_bank(monkeypatch, num_indices):
    """FREETOKEN_HYBRID_BANK_SPLIT's two-launch (gate_up then down) copy must move the
    same bytes as the single fused launch, for every miss count including zero."""
    monkeypatch.setenv("FREETOKEN_SHARED_OVERLAP", "1")
    monkeypatch.setenv("FREETOKEN_HYBRID_BANK_SPLIT", "1")
    num_layers, num_experts, cache_size = 8, 8, 32
    layer_id = 3
    cache = _build_cache(num_layers, num_experts, cache_size)
    assert cache._copy_fused_ok and cache._copy_bank_split_ok
    cache._pending_src_layer = layer_id

    cache.num_indices.fill_(num_indices)
    if num_indices:
        dev = torch.device("cuda")
        cache.evict_slots[:num_indices] = torch.arange(num_indices, dtype=torch.int32, device=dev) % cache_size
        cache.src_indices[:num_indices] = torch.arange(num_indices, dtype=torch.int32, device=dev) % num_experts

    # reference: the single fused multi-bank launch
    for _, c in cache.banks:
        c.zero_()
    cache.copy_missing()
    torch.cuda.synchronize()
    ref = [c.clone() for _, c in cache.banks]

    for _, c in cache.banks:
        c.zero_()
    events = cache.copy_missing_async(bank_split=True)
    assert isinstance(events, tuple) and len(events) == 2, "bank split must return two events"
    torch.cuda.synchronize()

    for b, (r, (_, c)) in enumerate(zip(ref, cache.banks)):
        assert torch.equal(r, c), f"bank {b} (feat={FEATS[b]}) bank-split copy != fused copy"


@CUDA
def test_bank_split_falls_back_on_whole_layer_copy(monkeypatch):
    """A whole-layer (prefill materialize) copy is not a per-slot fetch: the split must
    decline and return the single completion event instead of an event pair."""
    monkeypatch.setenv("FREETOKEN_SHARED_OVERLAP", "1")
    monkeypatch.setenv("FREETOKEN_HYBRID_BANK_SPLIT", "1")
    cache = _build_cache(4, 8, 32)
    cache._pending_src_layer = 1
    cache._pending_whole_layer = True
    cache.evict_slots[0] = 0
    cache.src_indices[0] = 0
    cache.num_indices.fill_(1)
    ev = cache.copy_missing_async(bank_split=True)
    assert ev is not None and not isinstance(ev, tuple)
    torch.cuda.synchronize()


@CUDA
def test_fused_copy_identity_rows_and_wait_flag():
    # without src_indices row i copies source row i; with wait_flag the copy holds until the flag is set (the locked-layer staging)
    from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
    from freetoken.kernel.pinned import alloc_pinned_tensor, device_ptr

    dev = torch.device("cuda")
    feats = [512, 256]
    src = [alloc_pinned_tensor(4 * f, dtype=torch.uint8) for f in feats]
    for t in src:
        t.random_(0, 256)
    dst = [torch.zeros(16 * f, dtype=torch.uint8, device=dev) for f in feats]
    dst_ptrs = torch.tensor([t.data_ptr() for t in dst], dtype=torch.int64, device=dev)
    src_ptrs = torch.tensor([device_ptr(t) for t in src], dtype=torch.int64, device=dev)
    feat_bytes = torch.tensor(feats, dtype=torch.int64, device=dev)
    slots = torch.tensor([5, 2, 9, 0], dtype=torch.int32, device=dev)
    num = torch.tensor([3], dtype=torch.int64, device=dev)
    flag = alloc_pinned_tensor(1, dtype=torch.int64)
    flag.fill_(0)

    fast_index_copy_multi_jit(dst_ptrs, src_ptrs, feat_bytes, slots, None, num, wait_flag=device_ptr(flag))
    time.sleep(0.2)
    assert not torch.cuda.current_stream().query(), "the copy ran before its flag was set"
    flag.fill_(1)
    torch.cuda.synchronize()
    for d, s, f in zip(dst, src, feats):
        for i, slot in enumerate([5, 2, 9]):
            assert torch.equal(d[slot * f:(slot + 1) * f].cpu(), s[i * f:(i + 1) * f])
        assert not d[0:f].any(), "num_indices bounds the rows"


@CUDA
def test_trailer_copy_gemv_matches_copy_then_kernels():
    """Fused trailer copy+GEMV: same math and same slot bytes as copy-then-GEMV.

    The trailer route's kernels read its expert row zero-copy from host memory and
    write the slot in passing (``FREETOKEN_FUSED_GROUP_COPY_GEMV``), so they must
    reproduce ``fast_index_copy_multi_jit`` + the trailer group kernels bitwise.
    Also checks the full-hit path, where there is nothing to copy and the kernels
    must read the slot instead.
    """
    from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
    from freetoken.kernel.pinned import alloc_pinned_tensor
    from freetoken.kernel.triton.fused_group_copy_gemv import (
        trailer_down_fold_copy,
        trailer_gate_up_act_copy,
    )
    from freetoken.kernel.triton.fused_group_moe import group_down, group_gate_up_act

    dev = torch.device("cuda")
    # BLOCK_K=64 chunks the reference reduction, so H and I must be multiples of it.
    H, I, E, TOPK, BN, BK, warps = 256, 128, 8, 8, 32, 64, 8
    S, slot, src_row = 8, 2, 5
    torch.manual_seed(0)
    host_gu = alloc_pinned_tensor(E, 2 * I, H, dtype=torch.bfloat16)
    host_dn = alloc_pinned_tensor(E, H, I, dtype=torch.bfloat16)
    host_gu.normal_()
    host_dn.normal_()
    w1 = torch.zeros(S, 2 * I, H, dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros(S, H, I, dtype=torch.bfloat16, device=dev)
    x = torch.randn(1, H, dtype=torch.bfloat16, device=dev)
    topk_weights = torch.rand(1, TOPK, dtype=torch.float32, device=dev)
    topk_ids = torch.tensor([[slot, 0, 1, 3, 4, 5, 6, 7]], dtype=torch.int32, device=dev)
    partial = torch.randn(1, TOPK, H, dtype=torch.bfloat16, device=dev)
    trailer = torch.zeros(1, dtype=torch.int32, device=dev)
    src = torch.tensor([src_row], dtype=torch.int32, device=dev)

    dst_ptrs = torch.tensor([w1.data_ptr(), w2.data_ptr()], dtype=torch.int64, device=dev)
    src_ptrs = torch.tensor([host_gu.data_ptr(), host_dn.data_ptr()], dtype=torch.int64, device=dev)
    feat = torch.tensor([2 * I * H * 2, H * I * 2], dtype=torch.int64, device=dev)
    dst = torch.tensor([slot], dtype=torch.int32, device=dev)
    num_one = torch.tensor([1], dtype=torch.int64, device=dev)

    def reference(num_miss):
        # the shipped path: one H2D for both banks, then the trailer group kernels
        w1.zero_()
        w2.zero_()
        fast_index_copy_multi_jit(dst_ptrs, src_ptrs, feat, dst, src, num_one, blocks_per_bank=8)
        act = torch.zeros(1, TOPK, I, dtype=torch.bfloat16, device=dev)
        out = torch.empty(1, H, dtype=torch.bfloat16, device=dev)
        group_gate_up_act(
            x, w1, act, topk_ids, group_start=0, hidden=H, intermediate=I, topk=TOPK,
            group_size=1, route_mode=2, trailer=trailer,
            block_n=BN, block_k=BK, num_warps=warps, num_stages=2,
        )
        group_down(
            act, w2, out, topk_weights, topk_ids, group_start=0, sum_routes=False,
            partial=partial, hidden=H, intermediate=I, topk=TOPK, group_size=1,
            route_mode=2, fold_all=True, trailer=trailer,
            block_n=BN, block_k=BK, num_warps=warps, num_stages=2,
        )
        torch.cuda.synchronize()
        return act, out

    ref_act, ref_out = reference(1)
    ref_w1, ref_w2 = w1[slot].clone(), w2[slot].clone()

    def fused(num_miss):
        act = torch.zeros(1, TOPK, I, dtype=torch.bfloat16, device=dev)
        out = torch.empty(1, H, dtype=torch.bfloat16, device=dev)
        n = torch.tensor([num_miss], dtype=torch.int64, device=dev)
        trailer_gate_up_act_copy(
            x, w1, act, topk_ids, trailer, host_gu, src, n,
            hidden=H, intermediate=I, topk=TOPK, block_n=BN, block_k=BK,
            num_warps=warps, num_stages=2,
        )
        trailer_down_fold_copy(
            act, w2, out, partial, topk_weights, topk_ids, trailer, host_dn, src, n,
            hidden=H, intermediate=I, topk=TOPK, block_n=BN, block_k=BK,
            num_warps=warps, num_stages=2,
        )
        torch.cuda.synchronize()
        return act, out

    # miss path: the row is pulled from host and written into the slot in passing
    w1.zero_()
    w2.zero_()
    act, out = fused(1)
    assert torch.equal(act, ref_act), "miss path: act differs from copy-then-GEMV"
    assert torch.equal(out, ref_out), "miss path: out differs from copy-then-GEMV"
    assert torch.equal(w1[slot], ref_w1), "miss path: gate_up slot row is not the copied row"
    assert torch.equal(w2[slot], ref_w2), "miss path: down slot row is not the copied row"

    # hit path: no miss, so the kernels must read the slot and copy nothing
    act, out = fused(0)
    assert torch.equal(act, ref_act), "hit path: act differs from copy-then-GEMV"
    assert torch.equal(out, ref_out), "hit path: out differs from copy-then-GEMV"
    assert torch.equal(w1[slot], ref_w1), "hit path must not rewrite the slot"
    assert torch.equal(w2[slot], ref_w2), "hit path must not rewrite the slot"
