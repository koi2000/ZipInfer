"""Unit tests for Phase 1 Pure-GPU 0T optimizations:
  - M3-b: Universal Lossless Cross-Layer Lookahead Prefetch (_prefetch_experts_capped_kernel + solve_offload_lookahead)
  - M3-c: Dual-Microbatch Ping-Pong plan-slot isolation & live VMM residency gating
"""
from __future__ import annotations

import pytest
import torch

from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.zip_planner import OffloadLookaheadPlan, solve_offload_lookahead


def test_solve_offload_lookahead_gating_and_bounds():
    # 1. Pure-CPU / none strategies stay off; Hybrid strategy enables conservative shadow-bounded M3-b!
    p_cpu = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, moe_strategy="cpu",
    )
    assert p_cpu.mode == "off" and p_cpu.k_pref == 0 and p_cpu.max_fetch == 0
    p_hyb_lo = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, moe_strategy="hybrid", cpu_b1_gbs=110.0,
    )
    assert p_hyb_lo.mode == "full" and p_hyb_lo.k_pref == 3 and p_hyb_lo.max_fetch == 2
    # Strong AVX2 (>=50 GB/s) on high-residency (>=20%) bypasses to avoid GDN shadow stall:
    p_hyb_mid_avx2 = solve_offload_lookahead(
        residency_f=0.33, num_experts=256, topk=8, expert_slot_mib=4.45,
        m_tok=1, hidden_size=2048, moe_strategy="hybrid", cpu_b1_gbs=80.0,
    )
    assert p_hyb_mid_avx2.mode == "off"
    # Weak / no-AVX CPU (<50 GB/s) on mid-residency bypasses B=1 (uses 0T fast-path)
    # and engages Hybrid M3-b on multi-token B>=2/Verify; high-residency (>=38%) always bypasses!
    p_hyb_mid_noavx_b1 = solve_offload_lookahead(
        residency_f=0.33, num_experts=256, topk=8, expert_slot_mib=4.45,
        m_tok=1, hidden_size=2048, moe_strategy="hybrid", cpu_b1_gbs=30.0,
    )
    assert p_hyb_mid_noavx_b1.mode == "off"
    p_hyb_mid_noavx_b2 = solve_offload_lookahead(
        residency_f=0.33, num_experts=256, topk=8, expert_slot_mib=4.45,
        m_tok=2, hidden_size=2048, moe_strategy="hybrid", cpu_b1_gbs=30.0,
    )
    assert p_hyb_mid_noavx_b2.mode == "full" and p_hyb_mid_noavx_b2.k_pref == 2 and p_hyb_mid_noavx_b2.max_fetch == 1
    p_hyb_mid_noavx_b4 = solve_offload_lookahead(
        residency_f=0.33, num_experts=256, topk=8, expert_slot_mib=4.45,
        m_tok=4, hidden_size=2048, moe_strategy="hybrid", cpu_b1_gbs=30.0,
    )
    assert p_hyb_mid_noavx_b4.mode == "full" and p_hyb_mid_noavx_b4.k_pref == 2 and p_hyb_mid_noavx_b4.max_fetch == 2
    p_hyb_hi_noavx = solve_offload_lookahead(
        residency_f=0.45, num_experts=256, topk=8, expert_slot_mib=3.01,
        m_tok=4, hidden_size=2048, moe_strategy="hybrid", cpu_b1_gbs=30.0,
    )
    assert p_hyb_hi_noavx.mode == "off"

    # 2. High-residency Qwen4-FP8 @ 1K (45.4%): B=1..4 MUST bypass with zero overhead!
    for m in (1, 2, 4):
        p_hi = solve_offload_lookahead(
            residency_f=0.454, num_experts=256, topk=8, expert_slot_mib=3.01,
            m_tok=m, hidden_size=2048, is_linear=True, is_verify=False,
        )
        assert p_hi.mode == "off", f"Expected high-residency bypass at m={m}, got {p_hi}"

    # 3. High-residency Qwen4-FP8 @ 1K with large verify (DFlash2 T=16) engages safely.
    p_hi_v = solve_offload_lookahead(
        residency_f=0.454, num_experts=256, topk=8, expert_slot_mib=3.01,
        m_tok=16, hidden_size=2048, is_linear=True, is_verify=True,
    )
    assert p_hi_v.mode == "full" and p_hi_v.k_pref >= 2 and 2 <= p_hi_v.max_fetch <= 5

    # 4. Medium-residency Qwen4-BF16 (30.4%) & 32K VMM-shrunk Qwen4-FP8 (30%): engages bounded by shadow!
    p_med_gdn = solve_offload_lookahead(
        residency_f=0.304, num_experts=256, topk=8, expert_slot_mib=4.45,
        m_tok=1, hidden_size=2048, is_linear=True,
    )
    assert p_med_gdn.mode == "full" and p_med_gdn.k_pref == 2 and 1 <= p_med_gdn.max_fetch <= 3

    # 5. Low-residency Qwen3.8-FP8 (7.5%): QSA gets larger shadow cap than GDN.
    p_lo_gdn = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, is_linear=True,
    )
    p_lo_qsa = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, is_linear=False,
    )
    assert p_lo_gdn.mode == "full" and p_lo_gdn.k_pref == 4 and p_lo_gdn.max_fetch == 4
    assert p_lo_qsa.mode == "full" and p_lo_qsa.k_pref == 4 and p_lo_qsa.max_fetch == 5

    # 6. Half/Full-layer mode overrides work and respect env_mode="0" disable.
    p_half = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=4, hidden_size=2560, is_linear=True, env_mode="half",
    )
    assert p_half.mode == "half" and p_half.max_fetch >= 4
    p_off = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, is_linear=True, env_mode="0",
    )
    assert p_off.mode == "off"

    # 7. host_zip disables lookahead on QSA layers (avoid PCIe contention with KV) but allows GDN.
    p_hz_qsa = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, is_linear=False, kv_tier="host_zip",
    )
    p_hz_gdn = solve_offload_lookahead(
        residency_f=0.075, num_experts=512, topk=10, expert_slot_mib=4.6875,
        m_tok=1, hidden_size=2560, is_linear=True, kv_tier="host_zip",
    )
    assert p_hz_qsa.mode == "off" and p_hz_gdn.mode == "full"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefetch_experts_capped_kernel_priority_cap_and_stats():
    device = torch.device("cuda:0")
    cache = OffloadMoeCache(
        num_layers=4, num_experts=64, cache_size=128, device=device
    )
    cache.collect_stats = True
    # Limit active slots dynamically (simulating VMM shrink to 80 slots)
    cache._active_slots = 80
    cache.active_slots_gpu.fill_(80)
    cache.usage[80:].fill_(9223372036854775807)

    # Multi-token prediction [M=4, k=3]:
    # Expert 17 appears at rank 0 on all 4 tokens -> score = 4 * 3 = 12 (highest)
    # Expert 9  appears at rank 1 on 3 tokens   -> score = 3 * 2 = 6  (second)
    # Expert 23 appears at rank 1 on 1 token + rank 2 on 2 tokens -> score = 4 (third)
    # Experts 1, 2, 3 appear once at rank 2     -> score = 1
    pred = torch.tensor(
        [
            [17, 9, 1],
            [17, 9, 23],
            [17, 9, 23],
            [17, 23, 3],
        ],
        dtype=torch.int32,
        device=device,
    )
    pred_orig = pred.clone()

    # Cap to max_fetch=2 -> MUST pick ONLY experts {17, 9}, NEVER mutate pred, NEVER mutate lru_stats!
    cache.prefetch_experts_capped(layer_id=1, pred_ids=pred, max_fetch=2, plan_slot=1)
    torch.cuda.synchronize()

    assert torch.equal(pred, pred_orig), "prefetch_experts_capped must not mutate pred_ids"
    assert int(cache.lru_stats.sum().item()) == 0, "prefetch_experts_capped must NEVER touch lru_stats"
    assert int(cache._pref_num_indices[1].item()) == 2
    fetched_src = cache._pref_src_indices[1][:2].tolist()
    fetched_slots = cache._pref_evict_slots[1][:2].tolist()
    assert fetched_src == [17, 9], f"Expected priority order [17, 9], got {fetched_src}"
    assert all(0 <= s < 80 for s in fetched_slots), f"Prefetch evicted past active_slots=80: {fetched_slots}"
    # Verify slot_for_id bijection
    for e, s in zip(fetched_src, fetched_slots):
        assert int(cache.slot_for_id[1, e].item()) == s
        assert int(cache.id_of_slot[s].item()) == 1 * 64 + e
    # Verify pref_stats recorded (missing=5 unique candidates, fetched=2, calls=1)
    assert cache.pref_stats.tolist() == [5, 2, 1]

    # Now true ensure_experts on [17, 9, 23] should hit on 17 & 9 and only miss on 23!
    true_ids = torch.tensor([[17, 9, 23]], dtype=torch.int32, device=device)
    cache.ensure_experts(layer_id=1, expert_ids=true_ids, plan_slot=0)
    torch.cuda.synchronize()
    assert int(cache.num_indices.item()) == 1
    assert int(cache.src_indices[0].item()) == 23
    # Dedicated prefetch buffer (slot 1) was NOT clobbered by ensure_experts (slot 0)!
    assert int(cache._pref_num_indices[1].item()) == 2
    assert cache._pref_src_indices[1][:2].tolist() == [17, 9]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pingpong_dual_plan_slot_isolation():
    device = torch.device("cuda:0")
    cache = OffloadMoeCache(
        num_layers=4, num_experts=64, cache_size=128, device=device
    )
    cache.collect_stats = True
    # MB0 misses on [10, 11] in layer 0 -> plan_slot=0
    ids0 = torch.tensor([[10, 11]], dtype=torch.int32, device=device)
    cache.ensure_experts(layer_id=0, expert_ids=ids0, plan_slot=0)
    # MB1 misses on [11, 12, 13] in layer 0 -> plan_slot=1: 11 MUST be a hit from MB0, only {12, 13} missed!
    ids1 = torch.tensor([[11, 12, 13]], dtype=torch.int32, device=device)
    cache.ensure_experts(layer_id=0, expert_ids=ids1, plan_slot=1)
    torch.cuda.synchronize()

    # Plan slot 0 must still hold [10, 11] untouched!
    assert int(cache.num_indices.item()) == 2
    assert set(cache.src_indices[:2].tolist()) == {10, 11}
    # Plan slot 1 must hold ONLY [12, 13] (zero duplicate copy of 11!)
    assert int(cache._pp_num_indices.item()) == 2
    assert set(cache._pp_src_indices[:2].tolist()) == {12, 13}
    # Shared expert 11 resolves to the exact same GPU slot for both MB0 and MB1!
    assert int(ids0[0, 1].item()) == int(ids1[0, 0].item())


def test_ple_prefill_conv_chunked_inplace_bit_exact():
    """Chunked in-place PLELayer._prefill_conv must be bit-exact to monolithic packed conv1d."""
    from dataclasses import dataclass
    import torch.nn as nn
    import torch.nn.functional as F
    from freetoken.models.qwen4_exp.ple import PLELayer

    @dataclass
    class _Meta:
        seq_lens: list
        state_slots: torch.Tensor
        fresh_slots: torch.Tensor
        is_decode: bool = False
        is_verify: bool = False

    torch.manual_seed(7)
    W, K, dil = 64, 4, 3
    state_len = (K - 1) * dil
    lens = [0, 3, 9, 17, 1029, 2051]
    T = sum(lens)
    obj = object.__new__(PLELayer)
    obj.state_len = state_len
    obj.dilation = dil
    obj.conv1d = nn.Conv1d(W, W, kernel_size=K, groups=W, bias=False).to(torch.float32)

    x = torch.randn(T, W, dtype=torch.float32)
    gated0 = torch.randn(T, W, dtype=torch.float32)
    states0 = torch.randn(8, W, state_len, dtype=torch.float32)
    slots = torch.tensor([0, 2, 3, 5, 6, 7], dtype=torch.int64)
    fresh = torch.tensor([False, True, False, True, False, True], dtype=torch.bool)
    meta = _Meta(seq_lens=lens, state_slots=slots, fresh_slots=fresh)

    states_ref = states0.clone()
    out_idx, st_idx, nxt_idx = obj._prefill_indices(lens, x.device)
    st_r = obj._read_state(meta, states_ref, x.dtype)
    hist = x.new_empty(W, T + len(lens) * state_len)
    hist.index_copy_(1, st_idx, st_r.permute(1, 0, 2).reshape(W, -1))
    hist.index_copy_(1, out_idx + state_len, x.transpose(0, 1).contiguous())
    out_r = F.conv1d(hist.unsqueeze(0), obj.conv1d.weight, groups=W, dilation=dil).squeeze(0)
    ns_r = hist.index_select(1, nxt_idx).view(W, len(lens), state_len)
    states_ref.index_copy_(0, slots, ns_r.permute(1, 0, 2).contiguous())
    y_ref = gated0 + F.silu(out_r.index_select(1, out_idx).transpose(0, 1))

    states_new = states0.clone()
    gated_new = gated0.clone()
    y_new = obj._prefill_conv(x, meta, states_new, add_to=gated_new, chunk_tokens=512)
    assert y_new is gated_new
    assert torch.allclose(y_ref, y_new, atol=1e-5, rtol=1e-5)
    assert torch.equal(states_ref, states_new)
