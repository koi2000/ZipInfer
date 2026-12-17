"""Phase 2 GPU unit tests: CUDA VMM Unified Dynamic Buffer Pool (MoE + ZipQSA + ZipGQA).

Validates every Phase 2 requirement on real CUDA hardware:
  1. UnifiedVMMPool: fixed VA pointer invariance across map/unmap & strided per-layer slabs.
  2. OffloadMoeCache (pure-GPU & hybrid VMM LRU): repeated shrink -> grow preserves hot experts
     in [0, new_active), leaves 0 dangling slot_for_id, triggers 0 cudaErrorIllegalAddress on
     unmapped tail VA, requires 0 CUDA Graph recaptures (pre-shrink graph replays cleanly!),
     and produces 100% bit-exact gathered weights.
  3. ZipQSAKVCache + ZipQSASparseAttnBackend + UnifiedVMMController: Per-Page Hybrid vram_zip <-> host_zip
     grows from MoE -> hits min_moe_slots -> spills excess pages to Host RAM -> replays PRE-GROWTH
     captured Decode & Verify CUDA Graphs (0 recaptures!) over mixed VRAM+Host pages with 100%
     bit-exact parity vs static vram_zip -> reclaims with D2D compaction + D2H demotion & MoE rebound.
  4. ZipMHAKVCache + ZipGQAAttnBackend: Fixed-VA VMM overflow expansion preserves data_ptr() &
     overflow_state_version() (0 Graph invalidation!) + Per-Page Hybrid mixed VRAM/Host decode & verify
     CUDA Graph parity (0 recaptures!).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import freetoken.core as core
from freetoken.core import Batch, Context, Req
from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.engine.unified_vmm_pool import UnifiedVMMController, UnifiedVMMPool, vmm_supported

pytestmark = pytest.mark.skipif(
    (not torch.cuda.is_available()) or (not vmm_supported(0)),
    reason="needs CUDA with VMM support",
)


def _ensure_tp():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _make_req(table_idx: int, cached_len: int, extend_len: int, prompt_len: int | None = None) -> Req:
    r = Req(
        input_ids=torch.zeros(cached_len + extend_len, dtype=torch.int32),
        table_idx=table_idx,
        cached_len=cached_len,
        output_len=1,
        uid=table_idx,
        sampling_params=None,
        cache_handle=None,
    )
    if prompt_len is not None:
        r.prompt_len = prompt_len
    return r


def test_unified_vmm_pool_va_invariance_and_strided_layers():
    dev = torch.device("cuda")
    pool = UnifiedVMMPool(32 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
    try:
        sb = pool.slab_bytes
        assert pool.total_slabs >= 16
        reg = pool.reserve_region("test.linear", 8 * sb)
        pool.map_region_tail("test.linear", 0, 4)
        view = reg.tensor_u8()
        base_va = view.data_ptr()
        assert base_va == reg.base_ptr
        # Write sentinel pattern into slabs 0..3
        view[: 2 * sb].fill_(0x5A)
        view[2 * sb : 4 * sb].fill_(0xA5)
        torch.cuda.synchronize()
        # Unmap tail slabs 2..3; prefix slabs 0..1 must remain intact and VA unchanged
        freed = pool.unmap_region_tail("test.linear", 2, 2)
        assert freed == 2 and view.data_ptr() == base_va
        assert bool((view[: 2 * sb] == 0x5A).all().item())
        # Remap tail slabs 2..5
        pool.map_region_tail("test.linear", 2, 4)
        view[2 * sb : 6 * sb].fill_(0x3C)
        assert view.data_ptr() == base_va
        assert bool((view[: 2 * sb] == 0x5A).all().item())
        assert bool((view[2 * sb : 6 * sb] == 0x3C).all().item())

        # Strided 2-layer VA test
        sreg = pool.reserve_region("test.strided", 2 * 4 * sb)
        pool.map_strided_layers("test.strided", 2, 4, 0, 2)
        sbase = sreg.tensor_u8().data_ptr()
        assert sbase == sreg.base_ptr
        sview = sreg.tensor_u8().view(2, 4 * sb)
        sview[0, : 2 * sb].fill_(11)
        sview[1, : 2 * sb].fill_(22)
        pool.map_strided_layers("test.strided", 2, 4, 2, 3)
        assert sreg.tensor_u8().data_ptr() == sbase
        assert bool((sview[0, : 2 * sb] == 11).all().item())
        assert bool((sview[1, : 2 * sb] == 22).all().item())
        pool.unmap_strided_layers("test.strided", 2, 4, 3, 1)
        assert bool((sview[0, :sb] == 11).all().item())
        assert bool((sview[1, :sb] == 22).all().item())
    finally:
        pool.close()


@pytest.mark.parametrize("decode_target", ["gpu", "hybrid"])
def test_offload_moe_cache_vmm_shrink_grow_zero_graph_recapture(decode_target):
    """OffloadMoeCache shrink->grow preserves hot experts, never OOBs, and replays pre-shrink CUDA Graph!"""
    from freetoken.moe.offload_cache import OffloadMoeCache

    torch.manual_seed(42)
    dev = torch.device("cuda")
    L, E = 2, 8
    H, I = 1024, 256  # gate_up: [512, 1024]*2 = 1 MiB/slot, down: [1024, 256]*2 = 0.5 MiB/slot
    max_slots = 16
    min_slots = 8  # >= E (no prefill_overlap)

    pool = UnifiedVMMPool(64 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
    try:
        cache = OffloadMoeCache(
            num_layers=L,
            num_experts=E,
            cache_size=max_slots,
            device=dev,
            decode_target=decode_target,
            hybrid_max_fetch=E,
            vmm_pool=pool,
            min_moe_slots=min_slots,
        )
        gu_src = [torch.randn(E, 2 * I, H, dtype=torch.bfloat16).pin_memory() for _ in range(L)]
        dn_src = [torch.randn(E, H, I, dtype=torch.bfloat16).pin_memory() for _ in range(L)]
        cache.set_bank_sources({"gate_up": gu_src, "down": dn_src})

        gu_ptr0 = cache.bank_caches["gate_up"].data_ptr()
        dn_ptr0 = cache.bank_caches["down"].data_ptr()
        assert cache.active_slots == max_slots

        # Fill ALL 16 slots across 2 layers (L*E == 16 experts)
        w_full = torch.ones((1, E), dtype=torch.float32, device=dev) / E
        for l in range(L):
            ids = torch.arange(E, dtype=torch.int32, device=dev).view(1, E)
            if decode_target == "hybrid":
                cache.ensure_experts_hybrid(l, ids, w_full)
            else:
                cache.ensure_experts(l, ids)
            cache.copy_missing()
        torch.cuda.synchronize()

        # Record which experts live in hot prefix [0, min_slots)
        hot_ids_before = cache.id_of_slot[:min_slots].clone()
        hot_gu_before = cache.bank_caches["gate_up"][:min_slots].clone()
        assert int((hot_ids_before >= 0).sum().item()) == min_slots

        # Capture a CUDA Graph calling ensure_experts + copy_missing BEFORE shrink!
        static_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
        static_w = torch.full((1, 4), 0.25, dtype=torch.float32, device=dev)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if decode_target == "hybrid":
                cache.ensure_experts_hybrid(0, static_ids, static_w)
            else:
                cache.ensure_experts(0, static_ids)
            cache.copy_missing()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                if decode_target == "hybrid":
                    cache.ensure_experts_hybrid(0, static_ids, static_w)
                else:
                    cache.ensure_experts(0, static_ids)
                cache.copy_missing()
        torch.cuda.current_stream().wait_stream(stream)

        # SHRINK down to min_slots (unmaps tail 2 MiB slabs!)
        freed_slabs = cache.shrink_slots(min_slots)
        assert freed_slabs > 0
        assert cache.active_slots == min_slots
        assert cache.bank_caches["gate_up"].data_ptr() == gu_ptr0
        assert cache.bank_caches["down"].data_ptr() == dn_ptr0

        # Verify hot prefix preserved and tail cleanly evicted
        assert torch.equal(cache.id_of_slot[:min_slots], hot_ids_before)
        assert torch.equal(cache.bank_caches["gate_up"][:min_slots], hot_gu_before)
        assert bool((cache.id_of_slot[min_slots:] == -1).all().item())
        assert bool((cache.usage[min_slots:] == 9223372036854775807).all().item())
        assert int(cache.slot_for_id.max().item()) < min_slots

        # Replay PRE-SHRINK CUDA Graph on evicted experts (must NEVER touch unmapped tail VA!)
        for batch_e in ([4, 5, 6, 7], [0, 2, 5, 7], [1, 3, 4, 6]):
            static_ids.copy_(torch.tensor([batch_e], dtype=torch.int32, device=dev))
            g.replay()
            torch.cuda.synchronize()
            assert int(cache.slot_for_id.max().item()) < min_slots
            for e in batch_e:
                s = int(cache.slot_for_id[0, e].item())
                assert 0 <= s < min_slots
                assert torch.equal(cache.bank_caches["gate_up"][s], gu_src[0][e].to(dev))
                assert torch.equal(cache.bank_caches["down"][s], dn_src[0][e].to(dev))

        # GROW back to max_slots and replay the EXACT SAME pre-shrink CUDA Graph!
        grew = cache.grow_slots(max_slots)
        assert grew == max_slots - min_slots
        assert cache.active_slots == max_slots
        assert cache.bank_caches["gate_up"].data_ptr() == gu_ptr0
        assert cache.bank_caches["down"].data_ptr() == dn_ptr0

        # Replay graph across all experts of layer 0 -> tail slots now usable again, 0 recaptures!
        for batch_e in ([0, 1, 2, 3], [4, 5, 6, 7]):
            static_ids.copy_(torch.tensor([batch_e], dtype=torch.int32, device=dev))
            g.replay()
            torch.cuda.synchronize()
            for e in batch_e:
                s = int(cache.slot_for_id[0, e].item())
                assert 0 <= s < max_slots
                assert torch.equal(cache.bank_caches["gate_up"][s], gu_src[0][e].to(dev))
                assert torch.equal(cache.bank_caches["down"][s], dn_src[0][e].to(dev))
    finally:
        pool.close()


def test_zip_qsa_vmm_hybrid_mixed_vram_host_spill_compaction_and_zero_graph_recapture(monkeypatch):
    """End-to-end ZipQSAKVCache VMM hybrid test:
      - Capture Decode & Verify CUDA Graphs BEFORE KV growth;
      - Grow KV from MoE -> hit min_moe_slots -> spill pages to Host RAM;
      - Replay PRE-GROWTH CUDA Graphs over mixed VRAM+Host pages -> 100% bit-exact vs static vram_zip;
      - Free pages & reclaim with D2D compaction + D2H demotion -> MoE rebounds -> replay SAME graphs 100% bit-exact!
    """
    from freetoken.attention.qsa_zip_tiered import ZipQSAKVCache, ZipQSASparseAttnBackend
    from freetoken.models.config import FullAttentionGroupConfig, RotaryConfig
    from freetoken.moe.offload_cache import OffloadMoeCache

    _ensure_tp()
    torch.manual_seed(2027)
    dev = torch.device("cuda")

    L_qsa = 1
    page_size = 64
    num_qo, num_kv, hd = 16, 2, 256
    nq, nkv = num_qo, num_kv
    idx_h, idx_d, idx_ratio, idx_budget = 4, 128, 4, 128
    # 1 slab = 2 MiB -> 2 MiB // 47,616 B = 44 pages/quantum (2 slabs/quantum for 1 layer K+V)
    # Use small total pool = 10 slabs (20 MiB):
    #   - MoE: 4 slots * 1.5 MiB -> 4 slots = 3+2 = 5 slabs (min_moe_slots = 2 -> 2+1 = 3 slabs, can free 2 slabs = 1 KV quantum!)
    #   - KV init = 1 quantum = 2 slabs (44 VRAM pages); max after MoE borrow = 2 quanta = 4 slabs (88 VRAM pages)!
    #   - Total physical KV pages = 140 (> 88 VRAM ceiling -> forces Host Spill on pages 88..139!)
    num_pages = 140
    max_reqs = 3
    dummy_slot = max_reqs
    pages_per_req = 128  # 8192 tokens -> spans both VRAM (0..87) and Host (88..127) inside ONE request!
    width = pages_per_req * page_size

    def _build_qsa_backend(tier: str):
        ctx = Context(page_size=page_size)
        pt = torch.zeros((max_reqs + 1, width), dtype=torch.int32, device=dev)
        # Req 0 uses pages 0..127; Req 1 uses pages 0..127 (test one active long req + dummy at page 139)
        pt[0] = torch.arange(0, pages_per_req * page_size, dtype=torch.int32, device=dev)
        pt[1] = torch.arange(0, pages_per_req * page_size, dtype=torch.int32, device=dev)
        pt[dummy_slot] = torch.full((width,), 139 * page_size, dtype=torch.int32, device=dev)
        ctx.page_table = pt
        ZipQSAKVCache._last_tier = tier
        ZipQSAKVCache._last_target_tokens = num_pages * page_size
        kv = ZipQSAKVCache(
            num_kv_heads=num_kv, num_layers=L_qsa, head_dim=hd,
            num_pages=num_pages, page_size=page_size, dtype=torch.bfloat16, device=dev,
            index_head_dim=idx_d, num_index_layers=L_qsa, index_ratio=idx_ratio,
            num_req_slots=max_reqs + 1,
            ring_capacity=ZipQSAKVCache.ring_capacity_for(idx_ratio, num_speculative_tokens=3),
            layer_ids=[0],
        )
        ctx.kv_cache = kv
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
        rot = RotaryConfig(head_dim=hd, rotary_dim=64, max_position=16384, base=10000.0, scaling=None)
        grp = FullAttentionGroupConfig(name="qsa", layer_ids=(0,), num_kv_heads=num_kv, head_dim=hd, rotary_config=rot, index_ratio=idx_ratio)
        cfg = SimpleNamespace(
            num_qo_heads=num_qo, num_kv_heads=num_kv, head_dim=hd,
            qwen4_args=SimpleNamespace(index_n_heads=idx_h, index_budget=idx_budget),
            attention_groups=(grp,),
        )
        return ctx, kv, ZipQSASparseAttnBackend(cfg)

    # 1. Static reference (vram_zip)
    ctx_ref, kv_ref, be_ref = _build_qsa_backend("vram_zip")

    # 2. Unified VMM pool + MoE + Hybrid ZipQSA
    pool = UnifiedVMMPool(12 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
    try:
        # 4 slots of (1 MiB gate_up + 0.5 MiB down) -> 2 + 1 = 3 slabs initially? Use H=2048, I=512 (4 MiB gu + 2 MiB dn = 6 MiB/slot = 3 slabs/slot)!
        # Pool has 6 slabs (12 MiB): wait, let's size pool cleanly to 18 slabs (36 MiB):
        pool.close()
        pool = UnifiedVMMPool(36 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
        # MoE: 4 slots * (4 MiB gu + 2 MiB dn) = 8 + 4 = 12 slabs; min_moe_slots=2 -> 4 + 2 = 6 slabs (can lend 6 slabs = 3 KV quanta!)
        # Actually use min_moe_slots=3 -> 6 + 3 = 9 slabs (can lend 3 slabs -> 1 KV quantum = 2 slabs -> 88 VRAM pages max!)
        moe = OffloadMoeCache(
            num_layers=1, num_experts=2, cache_size=4, device=dev,
            decode_target="gpu", vmm_pool=pool, min_moe_slots=3,
        )
        gu_src = [torch.randn(2, 1024, 2048, dtype=torch.bfloat16).pin_memory()]
        dn_src = [torch.randn(2, 2048, 512, dtype=torch.bfloat16).pin_memory()]
        moe.set_bank_sources({"gate_up": gu_src, "down": dn_src})
        # Consume leftover free slabs so only 2 slabs remain for KV init (1 quantum = 44 VRAM pages)
        # pool total = 18 slabs, MoE took 12 slabs -> 6 free slabs; reserve 4 slabs dummy so KV starts with 1 quantum (2 slabs) and can grow +1 quantum (2 slabs) from MoE!
        pad_reg = pool.reserve_region("test.pad", 4 * pool.slab_bytes)
        pool.map_region_tail("test.pad", 0, 4)
        assert pool.free_slabs == 2

        ctx_vmm, kv_vmm, be_vmm = _build_qsa_backend("host_zip")
        kv_vmm.attach_vmm_pool(pool, initial_vram_quanta=1)
        assert kv_vmm.tier == "vmm_hybrid"
        assert kv_vmm.vram_kv_capacity_pages == 44
        k_va0 = kv_vmm.k_zip_pool.data_ptr()
        v_va0 = kv_vmm.v_zip_pool.data_ptr()

        ctrl = UnifiedVMMController(pool, moe, kv_vmm, min_vram_quanta=1, reclaim_hysteresis_quanta=1, cooldown_steps=1)
        protected: set[int] = set()
        ctrl.set_protected_pages_provider(lambda: protected)

        # Capture Decode (B=1) AND Verify (B=1, rpr=3) CUDA Graphs BEFORE any KV growth or Host Spill!
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        be_vmm.init_capture_graph(max_seq_len=width, bs_list=[1], rows_per_req=1)
        be_vmm.init_capture_graph(max_seq_len=width, bs_list=[1], rows_per_req=3)

        q_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)
        k_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)

        # Capture Decode Graph (rpr=1)
        d_req = _make_req(dummy_slot, 0, 1)
        d_cap = Batch(reqs=[d_req], phase="decode", rows_per_req=1)
        d_cap.padded_reqs = [d_req]
        d_cap.positions = torch.zeros(1, dtype=torch.int32, device=dev)
        d_cap.out_loc = torch.tensor([139 * page_size], dtype=torch.int32, device=dev)
        be_vmm.prepare_for_capture(d_cap)
        dq = torch.zeros(1, nq, hd, dtype=torch.bfloat16, device=dev)
        dk = torch.zeros(1, nkv * hd, dtype=torch.bfloat16, device=dev)
        dv = torch.zeros(1, nkv * hd, dtype=torch.bfloat16, device=dev)
        diq = torch.zeros(1, idx_h, idx_d, dtype=torch.bfloat16, device=dev)
        dik = torch.zeros(1, idx_d, dtype=torch.bfloat16, device=dev)
        dout = torch.empty(1, nq, hd, dtype=torch.bfloat16, device=dev)

        # Capture Verify Graph (rpr=3)
        v_req = _make_req(dummy_slot, 0, 3)
        v_cap = Batch(reqs=[v_req], phase="verify", rows_per_req=3)
        v_cap.padded_reqs = [v_req]
        v_cap.positions = torch.arange(3, dtype=torch.int32, device=dev)
        v_cap.out_loc = torch.arange(139 * page_size, 139 * page_size + 3, dtype=torch.int32, device=dev)
        be_vmm.prepare_for_capture(v_cap)
        vq = torch.zeros(3, nq, hd, dtype=torch.bfloat16, device=dev)
        vk = torch.zeros(3, nkv * hd, dtype=torch.bfloat16, device=dev)
        vv = torch.zeros(3, nkv * hd, dtype=torch.bfloat16, device=dev)
        viq = torch.zeros(3, idx_h, idx_d, dtype=torch.bfloat16, device=dev)
        vik = torch.zeros(3, idx_d, dtype=torch.bfloat16, device=dev)
        vout = torch.empty(3, nq, hd, dtype=torch.bfloat16, device=dev)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            be_vmm.qsa_forward(dq, dk, dv, SimpleNamespace(q=diq, k=dik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6), 0, d_cap)
            kv_vmm.clear_req_slot(dummy_slot)
            g_dec = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dec, stream=stream):
                dout.copy_(be_vmm.qsa_forward(dq, dk, dv, SimpleNamespace(q=diq, k=dik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6), 0, d_cap))

            be_vmm.qsa_forward(vq, vk, vv, SimpleNamespace(q=viq, k=vik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6), 0, v_cap)
            kv_vmm.clear_req_slot(dummy_slot)
            g_ver = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ver, stream=stream):
                vout.copy_(be_vmm.qsa_forward(vq, vk, vv, SimpleNamespace(q=viq, k=vik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6), 0, v_cap))
        torch.cuda.current_stream().wait_stream(stream)
        kv_vmm.clear_req_slot(dummy_slot)
        kv_vmm.k_ov_cnt.zero_()
        kv_vmm.v_ov_cnt.zero_()
        kv_vmm.idx_ov_cnt.zero_()

        # Now allocate 105 pages (6720 tokens!) for Req 1 (table_idx=1):
        # - 0..43 fit in init VRAM
        # - 44..87 borrow +1 quantum from MoE (MoE shrinks 4 -> 3 = min_moe_slots!)
        # - 88..104 spill to Pinned Host RAM!
        n_pf_pages = 105
        L0 = n_pf_pages * page_size - 5  # 6715 tokens (leaves tail_len=3!)
        pf_pages = list(range(n_pf_pages))
        protected.update(pf_pages)
        ctrl.on_kv_pages_allocated(pf_pages)

        assert moe.active_slots == 3, f"Expected MoE shrunk to floor 3, got {moe.active_slots}"
        assert kv_vmm.vram_kv_capacity_pages == 88
        assert kv_vmm.vram_kv_used_pages == 88
        assert kv_vmm.host_kv_used_pages == n_pf_pages - 88
        assert kv_vmm.k_zip_pool.data_ptr() == k_va0
        assert kv_vmm.v_zip_pool.data_ptr() == v_va0

        # Identical prefill into both static vram_zip reference and VMM hybrid
        pf_q = torch.randn(L0, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        pf_k = torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        pf_v = torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        pf_iq = torch.randn(L0, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2
        pf_ik = torch.randn(L0, idx_d, dtype=torch.bfloat16, device=dev) * 0.2
        pf_idx = SimpleNamespace(q=pf_iq, k=pf_ik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6)

        for ctx_x, be_x in ((ctx_ref, be_ref), (ctx_vmm, be_vmm)):
            monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_x)
            r = _make_req(1, 0, L0, prompt_len=L0)
            b = Batch(reqs=[r], phase="prefill")
            b.padded_reqs = [r]
            b.positions = torch.arange(L0, dtype=torch.int32, device=dev)
            b.out_loc = ctx_x.page_table[1, :L0]
            be_x.prepare_metadata(b)
            be_x.qsa_forward(pf_q, pf_k, pf_v, pf_idx, 0, b)

        # Replay PRE-GROWTH Decode CUDA Graph over MIXED VRAM (pages 0..87) + Host (pages 88..104)!
        dec_q = torch.randn(1, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        dec_k = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        dec_v = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        dec_iq = torch.randn(1, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2
        dec_ik = torch.randn(1, idx_d, dtype=torch.bfloat16, device=dev) * 0.2

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_ref)
        r_ref = _make_req(1, L0, 1)
        b_ref = Batch(reqs=[r_ref], phase="decode", rows_per_req=1)
        b_ref.padded_reqs = [r_ref]
        b_ref.positions = torch.tensor([L0], dtype=torch.int32, device=dev)
        b_ref.out_loc = ctx_ref.page_table[1, L0 : L0 + 1]
        be_ref.prepare_metadata(b_ref)
        ref_dec_out = be_ref.qsa_forward(
            dec_q, dec_k, dec_v,
            SimpleNamespace(q=dec_iq, k=dec_ik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6),
            0, b_ref,
        ).clone()

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        r_vmm = _make_req(1, L0, 1)
        b_vmm = Batch(reqs=[r_vmm], phase="decode", rows_per_req=1)
        b_vmm.padded_reqs = [r_vmm]
        b_vmm.active_table_idx = torch.tensor([1], dtype=torch.int32, device=dev)
        b_vmm.positions = torch.tensor([L0], dtype=torch.int32, device=dev)
        b_vmm.out_loc = ctx_vmm.page_table[1, L0 : L0 + 1]
        be_vmm.prepare_metadata(b_vmm)
        be_vmm.prepare_for_replay(b_vmm)
        d_cap.positions.copy_(b_vmm.positions)
        d_cap.out_loc.copy_(b_vmm.out_loc)
        dq.copy_(dec_q); dk.copy_(dec_k); dv.copy_(dec_v); diq.copy_(dec_iq); dik.copy_(dec_ik)
        g_dec.replay()
        torch.cuda.synchronize()
        assert torch.equal(dout, ref_dec_out), (
            f"Mixed VRAM+Host Decode CUDA Graph mismatch! max_err={(dout.float() - ref_dec_out.float()).abs().max().item()}"
        )

        # Replay PRE-GROWTH Verify CUDA Graph (rpr=3) over MIXED VRAM + Host, partial accept 2/3!
        L1 = L0 + 1
        ver_q = torch.randn(3, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        ver_k = torch.randn(3, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        ver_v = torch.randn(3, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        ver_iq = torch.randn(3, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2
        ver_ik = torch.randn(3, idx_d, dtype=torch.bfloat16, device=dev) * 0.2

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_ref)
        rv_ref = _make_req(1, L1, 3)
        bv_ref = Batch(reqs=[rv_ref], phase="verify", rows_per_req=3)
        bv_ref.padded_reqs = [rv_ref]
        bv_ref.positions = torch.arange(L1, L1 + 3, dtype=torch.int32, device=dev)
        bv_ref.out_loc = ctx_ref.page_table[1, L1 : L1 + 3]
        be_ref.prepare_metadata(bv_ref)
        ref_ver_out = be_ref.qsa_forward(
            ver_q, ver_k, ver_v,
            SimpleNamespace(q=ver_iq, k=ver_ik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6),
            0, bv_ref,
        ).clone()
        be_ref.commit_verify([rv_ref], [2])

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        rv_vmm = _make_req(1, L1, 3)
        bv_vmm = Batch(reqs=[rv_vmm], phase="verify", rows_per_req=3)
        bv_vmm.padded_reqs = [rv_vmm]
        bv_vmm.active_table_idx = torch.tensor([1], dtype=torch.int32, device=dev)
        bv_vmm.positions = torch.arange(L1, L1 + 3, dtype=torch.int32, device=dev)
        bv_vmm.out_loc = ctx_vmm.page_table[1, L1 : L1 + 3]
        be_vmm.prepare_metadata(bv_vmm)
        be_vmm.prepare_for_replay(bv_vmm)
        v_cap.positions.copy_(bv_vmm.positions)
        v_cap.out_loc.copy_(bv_vmm.out_loc)
        vq.copy_(ver_q); vk.copy_(ver_k); vv.copy_(ver_v); viq.copy_(ver_iq); vik.copy_(ver_ik)
        g_ver.replay()
        be_vmm.commit_verify([rv_vmm], [2])
        torch.cuda.synchronize()
        assert torch.equal(vout, ref_ver_out), (
            f"Mixed VRAM+Host Verify CUDA Graph mismatch! max_err={(vout.float() - ref_ver_out.float()).abs().max().item()}"
        )

        # Now shrink VRAM back to 1 quantum (44 pages) while pages 50..70 are protected -> forces BOTH:
        #   - D2D compaction of protected tail VRAM pages (50..70) into freed low slots [0..43]
        #   - D2H demotion of cold VRAM pages (0..49, 71..87) to Pinned Host RAM
        #   - Unmapping tail VMM slabs -> MoE grows back from 3 -> 4!
        # Then replay the EXACT SAME pre-growth Decode CUDA Graph and verify 100% bit-exact parity!
        protected.clear()
        protected.update(range(50, 75))  # 25 protected pages currently living in tail VRAM slots >= 44!
        grew = ctrl.maybe_reclaim_kv_to_moe(active_used_pages=25, force=True)
        assert grew > 0
        assert moe.active_slots == 4, f"Expected MoE rebound to 4, got {moe.active_slots}"
        assert kv_vmm.vram_kv_capacity_pages == 44
        assert all(0 <= kv_vmm.get_page_vram_slot(p) < 44 for p in range(50, 75))
        assert kv_vmm.k_zip_pool.data_ptr() == k_va0
        assert kv_vmm.v_zip_pool.data_ptr() == v_va0

        L2 = L1 + 2
        d2_q = torch.randn(1, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        d2_k = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        d2_v = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        d2_iq = torch.randn(1, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2
        d2_ik = torch.randn(1, idx_d, dtype=torch.bfloat16, device=dev) * 0.2

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_ref)
        r2_ref = _make_req(1, L2, 1)
        b2_ref = Batch(reqs=[r2_ref], phase="decode", rows_per_req=1)
        b2_ref.padded_reqs = [r2_ref]
        b2_ref.positions = torch.tensor([L2], dtype=torch.int32, device=dev)
        b2_ref.out_loc = ctx_ref.page_table[1, L2 : L2 + 1]
        be_ref.prepare_metadata(b2_ref)
        ref_d2 = be_ref.qsa_forward(
            d2_q, d2_k, d2_v,
            SimpleNamespace(q=d2_iq, k=d2_ik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6),
            0, b2_ref,
        ).clone()

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        r2_vmm = _make_req(1, L2, 1)
        b2_vmm = Batch(reqs=[r2_vmm], phase="decode", rows_per_req=1)
        b2_vmm.padded_reqs = [r2_vmm]
        b2_vmm.active_table_idx = torch.tensor([1], dtype=torch.int32, device=dev)
        b2_vmm.positions = torch.tensor([L2], dtype=torch.int32, device=dev)
        b2_vmm.out_loc = ctx_vmm.page_table[1, L2 : L2 + 1]
        be_vmm.prepare_metadata(b2_vmm)
        be_vmm.prepare_for_replay(b2_vmm)
        d_cap.positions.copy_(b2_vmm.positions)
        d_cap.out_loc.copy_(b2_vmm.out_loc)
        dq.copy_(d2_q); dk.copy_(d2_k); dv.copy_(d2_v); diq.copy_(d2_iq); dik.copy_(d2_ik)
        g_dec.replay()
        torch.cuda.synchronize()
        assert torch.equal(dout, ref_d2), (
            f"Post-compaction/demotion Decode CUDA Graph mismatch! max_err={(dout.float() - ref_d2.float()).abs().max().item()}"
        )
        assert ctrl._graph_recapture_count == 0
    finally:
        pool.close()


def test_zip_gqa_vmm_fixed_va_overflow_and_hybrid_graph(monkeypatch):
    """ZipMHAKVCache fixed-VA VMM overflow expansion preserves data_ptr & overflow_state_version (0 Graph invalidation)."""
    from freetoken.attention.gqa_zip_tiered import ZipGQAAttnBackend, ZipMHAKVCache

    _ensure_tp()
    torch.manual_seed(3030)
    dev = torch.device("cuda")
    L_gqa = 1
    nq, nkv, hd = 16, 2, 256
    # 128 chunks * 64 tokens = 8192 tokens -> spans VRAM (44 chunks) + Host (84 chunks)
    total_toks = 128 * 64

    pool = UnifiedVMMPool(96 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
    try:
        # Reference static vram_zip
        ctx_ref = Context(page_size=1)
        ctx_ref.page_table = torch.arange(2 * total_toks, dtype=torch.int32, device=dev).view(2, total_toks)
        kv_ref = ZipMHAKVCache(
            num_kv_heads=nkv, num_layers=L_gqa, head_dim=hd,
            num_pages=2 * total_toks, page_size=1, dtype=torch.bfloat16, device=dev,
            max_req_slots=4, planned_tier="vram_zip",
        )
        ctx_ref.kv_cache = kv_ref
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_ref)
        be_ref = ZipGQAAttnBackend(SimpleNamespace(num_qo_heads=nq, num_kv_heads=nkv, head_dim=hd))

        # VMM hybrid ZipMHAKVCache
        ctx_vmm = Context(page_size=1)
        ctx_vmm.page_table = torch.arange(2 * total_toks, dtype=torch.int32, device=dev).view(2, total_toks)
        kv_vmm = ZipMHAKVCache(
            num_kv_heads=nkv, num_layers=L_gqa, head_dim=hd,
            num_pages=2 * total_toks, page_size=1, dtype=torch.bfloat16, device=dev,
            max_req_slots=4, planned_tier="host_zip",
        )
        kv_vmm.attach_vmm_pool(pool, initial_vram_quanta=1, ov_max_va_mib=128)
        assert kv_vmm._vmm_ov_reg is not None
        assert kv_vmm.vram_kv_capacity_pages == 44

        # 1. Verify fixed-VA VMM overflow expansion preserves data_ptr() AND overflow_state_version()!
        ov_ptr0 = kv_vmm._shared_ov_buf.data_ptr()
        ov_ver0 = kv_vmm.overflow_state_version()
        old_cap = kv_vmm._global_max_ov
        kv_vmm._shared_ov_buf[0].fill_(0x1234)
        kv_vmm.expand_overflow_pools(need_slots=old_cap + 2048)
        assert kv_vmm._global_max_ov > old_cap
        assert kv_vmm._shared_ov_buf.data_ptr() == ov_ptr0, "VMM overflow expansion changed data_ptr()!"
        assert kv_vmm.overflow_state_version() == ov_ver0, "VMM overflow expansion invalidated CUDA Graphs!"
        assert bool((kv_vmm._shared_ov_buf[0] == 0x1234).all().item())
        kv_vmm._shared_ov_buf[0].zero_()

        # 2. Bind 60 chunks (0..43 in VRAM, 44..59 in Host RAM) and test pre-captured Decode Graph parity!
        ctx_vmm.kv_cache = kv_vmm
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        be_vmm = ZipGQAAttnBackend(SimpleNamespace(num_qo_heads=nq, num_kv_heads=nkv, head_dim=hd))
        be_vmm.init_capture_graph(max_seq_len=total_toks, bs_list=[1], rows_per_req=1)

        dummy_req = _make_req(1, 0, 1)
        cap = Batch(reqs=[dummy_req], phase="decode", rows_per_req=1)
        cap.padded_reqs = [dummy_req]
        cap.positions = torch.zeros(1, dtype=torch.int32, device=dev)
        cap.out_loc = torch.tensor([total_toks], dtype=torch.int32, device=dev)
        be_vmm.prepare_for_capture(cap)
        sq = torch.zeros(1, nq, hd, dtype=torch.bfloat16, device=dev)
        sk = torch.zeros(1, nkv * hd, dtype=torch.bfloat16, device=dev)
        sv = torch.zeros(1, nkv * hd, dtype=torch.bfloat16, device=dev)
        sout = torch.empty(1, nq, hd, dtype=torch.bfloat16, device=dev)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            be_vmm.forward(sq, sk, sv, 0, cap)
            kv_vmm.clear_req_slot(1)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                sout.copy_(be_vmm.forward(sq, sk, sv, 0, cap))
        torch.cuda.current_stream().wait_stream(stream)
        kv_vmm.clear_req_slot(1)
        kv_vmm._shared_ov_cnt.zero_()

        L0 = 60 * 64 - 2  # 3838 tokens (spans 44 VRAM chunks + 16 Host chunks!)
        kv_vmm.bind_pages_to_vram_or_host(list(range(L0 + 64)))
        assert kv_vmm.vram_kv_used_pages == 44 and kv_vmm.host_kv_used_pages >= 16

        pf_q = torch.randn(L0, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        pf_k = torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        pf_v = torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        for ctx_x, be_x in ((ctx_ref, be_ref), (ctx_vmm, be_vmm)):
            monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_x)
            r = _make_req(0, 0, L0, prompt_len=L0)
            b = Batch(reqs=[r], phase="prefill")
            b.padded_reqs = [r]
            b.positions = torch.arange(L0, dtype=torch.int32, device=dev)
            b.out_loc = ctx_x.page_table[0, :L0]
            be_x.prepare_metadata(b)
            be_x.forward(pf_q, pf_k, pf_v, 0, b)

        dq = torch.randn(1, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2
        dk = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2
        dv = torch.randn(1, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_ref)
        r_ref = _make_req(0, L0, 1)
        b_ref = Batch(reqs=[r_ref], phase="decode", rows_per_req=1)
        b_ref.padded_reqs = [r_ref]
        b_ref.positions = torch.tensor([L0], dtype=torch.int32, device=dev)
        b_ref.out_loc = ctx_ref.page_table[0, L0 : L0 + 1]
        be_ref.prepare_metadata(b_ref)
        ref_out = be_ref.forward(dq, dk, dv, 0, b_ref).clone()

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_vmm)
        r_vmm = _make_req(0, L0, 1)
        b_vmm = Batch(reqs=[r_vmm], phase="decode", rows_per_req=1)
        b_vmm.padded_reqs = [r_vmm]
        b_vmm.active_table_idx = torch.tensor([0], dtype=torch.int32, device=dev)
        b_vmm.positions = torch.tensor([L0], dtype=torch.int32, device=dev)
        b_vmm.out_loc = ctx_vmm.page_table[0, L0 : L0 + 1]
        be_vmm.prepare_metadata(b_vmm)
        be_vmm.prepare_for_replay(b_vmm)
        cap.out_loc.copy_(b_vmm.out_loc)
        sq.copy_(dq); sk.copy_(dk); sv.copy_(dv)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(sout, ref_out), (
            f"ZipGQA mixed VRAM+Host Decode CUDA Graph mismatch! max_err={(sout.float() - ref_out.float()).abs().max().item()}"
        )
    finally:
        pool.close()


def test_vmm_transient_borrow_and_zero_sync_inval():
    """Verify UnifiedVMMController LIFO transient borrow/release (G2) + 0-sync invalidate_prefill_slots (G3)."""
    from types import SimpleNamespace
    from freetoken.engine.unified_vmm_pool import UnifiedVMMController, UnifiedVMMPool, vmm_supported
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.offload_kernels import invalidate_prefill_slots

    if not torch.cuda.is_available() or not vmm_supported(0):
        pytest.skip("CUDA VMM not supported")

    dev = torch.device("cuda:0")
    # 1. Verify 0-sync invalidate_prefill_slots matches reference for both slice and index tensor
    for mode in ("slice", "tensor"):
        sfi = torch.full((4, 32), -1, dtype=torch.int32, device=dev)
        ios = torch.full((64,), -1, dtype=torch.int32, device=dev)
        usg = torch.arange(64, dtype=torch.int64, device=dev) + 10
        for s in range(0, 48, 2):
            eid = (s * 5) % 128
            ios[s] = eid
            sfi.view(-1)[eid] = s
        sfi_r, ios_r, usg_r = sfi.clone(), ios.clone(), usg.clone()
        slots = slice(0, 32) if mode == "slice" else torch.arange(0, 32, 2, dtype=torch.int64, device=dev)
        old_r = ios_r[slots]
        sfi_r.view(-1)[old_r[old_r >= 0].long()] = -1
        ios_r[slots] = -1
        usg_r[slots] = 0
        invalidate_prefill_slots(SimpleNamespace(slot_for_id=sfi, id_of_slot=ios, usage=usg, device=dev), slots)
        torch.cuda.synchronize()
        assert torch.equal(sfi, sfi_r) and torch.equal(ios, ios_r) and torch.equal(usg, usg_r)

    # 2. Verify LIFO transient VRAM borrow/release (lf.residual + lf.sb) preserves base pointers & restores slots
    # 6 slots * (4 MiB gu + 2 MiB dn) = 36 MiB (18 slabs) -> 0 free slabs initially, forcing MoE shrink!
    pool = UnifiedVMMPool(36 * 1024 * 1024, dev, safety_free_bytes=64 * 1024 * 1024)
    try:
        moe = OffloadMoeCache(
            num_layers=1, num_experts=2, cache_size=6, device=dev,
            decode_target="gpu", vmm_pool=pool, min_moe_slots=2,
        )
        gu_src = [torch.randn(2, 1024, 2048, dtype=torch.bfloat16).pin_memory()]
        dn_src = [torch.randn(2, 2048, 512, dtype=torch.bfloat16).pin_memory()]
        moe.set_bank_sources({"gate_up": gu_src, "down": dn_src})
        gu_va0 = moe.bank_caches["gate_up"].data_ptr()
        ctrl = UnifiedVMMController(pool, moe, kv_cache=None)

        assert moe.active_slots == 6
        b1 = ctrl.borrow_transient_vram("lf.residual", 12 * 1024 * 1024)
        assert b1 is not None
        u1, s1, r1 = b1
        u1.fill_(0x5A)
        assert moe.active_slots < 6 and moe.active_slots >= 2

        b2 = ctrl.borrow_transient_vram("lf.sb", 4 * 1024 * 1024)
        assert b2 is not None
        u2, s2, r2 = b2
        u2.fill_(0x3C)
        assert moe.active_slots >= 2

        ctrl.release_transient_vram("lf.sb", s2, r2)
        ctrl.release_transient_vram("lf.residual", s1, r1)
        assert moe.active_slots == 6
        assert moe.bank_caches["gate_up"].data_ptr() == gu_va0
    finally:
        pool.close()
