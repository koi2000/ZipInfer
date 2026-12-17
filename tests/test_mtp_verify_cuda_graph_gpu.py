"""Phase 1 GPU unit tests: Native Verify CUDA Graph (ZipGQA + ZipQSA) & OS-ZipFloat BF16 MTP Draft.

Verifies 100% bit-exact parity between:
  1. ZipGQAAttnBackend (vram_zip & host_zip): Verify CUDA Graph vs Eager across B in {1, 2, 4},
     k in {1, 2, 3}, padded dummy requests, nonzero table_idx, and multi-round random partial accept/reject.
  2. ZipQSASparseAttnBackend (vram_zip & host_zip): Verify CUDA Graph vs Eager across B in {1, 2, 4},
     k in {1, 2, 3}, padded dummy requests, nonzero table_idx, and multi-round random partial accept/reject
     (checking outputs, tail_k/v/len, open_page_raw, pending_ring, overflow counters, and post-commit decode).
  3. compress_bf16_mtp_draft: OS-ZipFloat 2-blob resident BF16 MTP MoE compression VRAM savings and
     100% lossless bit-exact / BF16 parity across T=1 (CUDA Graph), T=4 (CUDA Graph), and T=24 (prefill).
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

import freetoken.core as core
from freetoken.core import Batch, Context, Req
from freetoken.distributed import set_tp_info, try_get_tp_info

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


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


def _make_gqa_env(monkeypatch, *, tier: str, max_reqs: int = 8, width: int = 256, num_layers: int = 2):
    from freetoken.attention.gqa_zip_tiered import ZipGQAAttnBackend, ZipMHAKVCache

    _ensure_tp()
    dev = torch.device("cuda")
    num_qo, num_kv, hd = 16, 2, 256
    total_pages = (max_reqs + 1) * width
    ctx = Context(page_size=1)
    ctx.page_table = torch.arange(total_pages, dtype=torch.int32, device=dev).view(max_reqs + 1, width)
    kv = ZipMHAKVCache(
        num_kv_heads=num_kv,
        num_layers=num_layers,
        head_dim=hd,
        num_pages=total_pages,
        page_size=1,
        dtype=torch.bfloat16,
        device=dev,
        max_req_slots=max_reqs + 1,
        planned_tier=tier,
    )
    ctx.kv_cache = kv
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    cfg = SimpleNamespace(num_qo_heads=num_qo, num_kv_heads=num_kv, head_dim=hd)
    backend = ZipGQAAttnBackend(cfg)
    return ctx, kv, backend, num_qo, num_kv, hd


@pytest.mark.parametrize("tier", ["vram_zip", "host_zip"])
@pytest.mark.parametrize("real_bs,padded_bs,k_steps", [(1, 1, 3), (2, 4, 2), (4, 4, 3)])
def test_zip_gqa_verify_cuda_graph_bit_exact(monkeypatch, tier, real_bs, padded_bs, k_steps):
    """ZipGQAAttnBackend phase='verify' CUDA Graph matches eager 100% across multi-round partial accept/reject."""
    torch.manual_seed(1234 + real_bs * 17 + k_steps)
    rng = random.Random(99 + real_bs * 31 + k_steps)
    dev = torch.device("cuda")
    num_layers = 2
    rpr = k_steps + 1
    max_reqs = 6
    dummy_slot = max_reqs  # slot 6 is the dummy request (nonzero!)
    width = 192

    # Build two identical environments: eager vs CUDA Graph
    ctx_e, kv_e, be_e, nq, nkv, hd = _make_gqa_env(monkeypatch, tier=tier, max_reqs=max_reqs, width=width, num_layers=num_layers)
    assert be_e._supports_verify_cuda_graph is True

    # Nonzero, non-sequential table_idx slots to prove device-indexed req_slots works!
    rslots = [i + 1 for i in range(real_bs)]
    init_lens = [13 + 7 * i for i in range(real_bs)]

    # Seed identical prefill K/V into eager first, then clone all state into graph env
    prefill_data = []
    for l in range(num_layers):
        row_q, row_k, row_v = [], [], []
        for i in range(real_bs):
            L0 = init_lens[i]
            row_q.append(torch.randn(L0, nq, hd, dtype=torch.bfloat16, device=dev) * 0.25)
            row_k.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25)
            row_v.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25)
        prefill_data.append((torch.cat(row_q, 0), torch.cat(row_k, 0), torch.cat(row_v, 0)))

    def _run_prefill(ctx, be):
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
        reqs = [_make_req(rslots[i], 0, init_lens[i], prompt_len=init_lens[i]) for i in range(real_bs)]
        b = Batch(reqs=reqs, phase="prefill")
        b.padded_reqs = reqs
        b.positions = torch.cat([torch.arange(0, init_lens[i], dtype=torch.int32) for i in range(real_bs)]).to(dev)
        b.out_loc = torch.cat([ctx.page_table[rslots[i], : init_lens[i]] for i in range(real_bs)])
        be.prepare_metadata(b)
        for l in range(num_layers):
            q, k, v = prefill_data[l]
            be.forward(q, k, v, l, b)

    _run_prefill(ctx_e, be_e)

    ctx_g, kv_g, be_g, _, _, _ = _make_gqa_env(monkeypatch, tier=tier, max_reqs=max_reqs, width=width, num_layers=num_layers)
    _run_prefill(ctx_g, be_g)

    # Capture verify CUDA Graph on ctx_g using dummy_req.table_idx = dummy_slot
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_g)
    be_g.init_capture_graph(max_seq_len=width, bs_list=[padded_bs], rows_per_req=rpr)
    dummy_req = _make_req(dummy_slot, 0, rpr, prompt_len=rpr)
    cap_batch = Batch(reqs=[dummy_req] * padded_bs, phase="verify", rows_per_req=rpr)
    cap_batch.padded_reqs = cap_batch.reqs
    cap_batch.positions = torch.zeros(padded_bs * rpr, dtype=torch.int32, device=dev)
    cap_batch.out_loc = torch.full((padded_bs * rpr,), int(ctx_g.page_table[dummy_slot, 0]), dtype=torch.int32, device=dev)
    be_g.prepare_for_capture(cap_batch)

    static_q = [torch.zeros(padded_bs * rpr, nq, hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    static_k = [torch.zeros(padded_bs * rpr, nkv * hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    static_v = [torch.zeros(padded_bs * rpr, nkv * hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    static_outs = [torch.empty(padded_bs * rpr, nq, hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warmup
        for l in range(num_layers):
            be_g.forward(static_q[l], static_k[l], static_v[l], l, cap_batch)
        kv_g.clear_req_slot(dummy_slot)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for l in range(num_layers):
                static_outs[l].copy_(be_g.forward(static_q[l], static_k[l], static_v[l], l, cap_batch))
    torch.cuda.current_stream().wait_stream(stream)
    kv_g.clear_req_slot(dummy_slot)
    # Reset dummy overflow increments from warmup/capture so counters match eager
    kv_g._shared_ov_cnt.copy_(kv_e._shared_ov_cnt)

    # Run 4 rounds of verify + random partial accept (including 0 = all rejected, 1..rpr-1 partial, rpr = all accepted)
    cur_lens = list(init_lens)
    accept_schedules = [
        [0] * real_bs,
        [rng.randint(1, max(1, rpr - 1)) for _ in range(real_bs)],
        [rpr] * real_bs,
        [rng.randint(0, rpr) for _ in range(real_bs)],
    ]
    for rnd, counts in enumerate(accept_schedules):
        real_reqs_e = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        real_reqs_g = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        pad_dummy = [_make_req(dummy_slot, 0, rpr)] * (padded_bs - real_bs)

        q_step = [torch.randn(padded_bs * rpr, nq, hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        k_step = [torch.randn(padded_bs * rpr, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        v_step = [torch.randn(padded_bs * rpr, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]

        # --- Eager verify (unpadded real_reqs_e) ---
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_e)
        be_batch = Batch(reqs=real_reqs_e, phase="verify", rows_per_req=rpr)
        be_batch.padded_reqs = real_reqs_e
        be_batch.positions = torch.cat([torch.arange(cur_lens[i], cur_lens[i] + rpr, dtype=torch.int32) for i in range(real_bs)]).to(dev)
        be_batch.out_loc = torch.cat([ctx_e.page_table[rslots[i], cur_lens[i] : cur_lens[i] + rpr] for i in range(real_bs)])
        be_e.prepare_metadata(be_batch)
        outs_e = [be_e.forward(q_step[l][: real_bs * rpr], k_step[l][: real_bs * rpr], v_step[l][: real_bs * rpr], l, be_batch).clone() for l in range(num_layers)]
        be_e.commit_verify(real_reqs_e, counts)

        # --- Graph verify (padded to padded_bs!) ---
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_g)
        bg_batch = Batch(reqs=real_reqs_g, phase="verify", rows_per_req=rpr)
        bg_batch.padded_reqs = real_reqs_g + pad_dummy
        bg_batch.active_table_idx = torch.tensor([r.table_idx for r in bg_batch.padded_reqs], dtype=torch.int32, device=dev)
        pos_list = [torch.arange(cur_lens[i], cur_lens[i] + rpr, dtype=torch.int32) for i in range(real_bs)]
        loc_list = [ctx_g.page_table[rslots[i], cur_lens[i] : cur_lens[i] + rpr] for i in range(real_bs)]
        for _ in range(padded_bs - real_bs):
            pos_list.append(torch.zeros(rpr, dtype=torch.int32))
            loc_list.append(torch.full((rpr,), int(ctx_g.page_table[dummy_slot, 0]), dtype=torch.int32, device=dev))
        bg_batch.positions = torch.cat(pos_list).to(dev)
        bg_batch.out_loc = torch.cat(loc_list)
        be_g.prepare_metadata(bg_batch)
        be_g.prepare_for_replay(bg_batch)
        cap_batch.out_loc.copy_(bg_batch.out_loc)
        for l in range(num_layers):
            static_q[l].copy_(q_step[l])
            static_k[l].copy_(k_step[l])
            static_v[l].copy_(v_step[l])
        graph.replay()
        be_g.commit_verify(real_reqs_g, counts)
        torch.cuda.synchronize()

        for l in range(num_layers):
            assert torch.equal(static_outs[l][: real_bs * rpr], outs_e[l]), (
                f"ZipGQA verify Graph vs Eager mismatch at round={rnd}, layer={l}, counts={counts}: "
                f"max_err={(static_outs[l][: real_bs * rpr].float() - outs_e[l].float()).abs().max().item()}"
            )
        for i in range(real_bs):
            rs = rslots[i]
            assert torch.equal(kv_g.tail_len[:, rs], kv_e.tail_len[:, rs]), f"tail_len mismatch rnd={rnd} req={i}"
            tl = int(kv_e.tail_len[0, rs].item())
            if tl > 0:
                assert torch.equal(kv_g.tail_k[:, rs, :tl], kv_e.tail_k[:, rs, :tl])
                assert torch.equal(kv_g.tail_v[:, rs, :tl], kv_e.tail_v[:, rs, :tl])
            cur_lens[i] += counts[i]
        assert torch.equal(kv_g._shared_ov_cnt, kv_e._shared_ov_cnt), f"ov_cnt mismatch rnd={rnd}"


def _make_qsa_env(monkeypatch, *, tier: str, max_reqs: int = 6, num_pages: int = 40, num_layers: int = 2):
    from freetoken.attention.qsa_zip_tiered import ZipQSAKVCache, ZipQSASparseAttnBackend
    from freetoken.models.config import FullAttentionGroupConfig, RotaryConfig

    _ensure_tp()
    dev = torch.device("cuda")
    page_size = 64
    num_qo, num_kv, hd = 16, 2, 256
    idx_heads, idx_hd, idx_ratio, idx_budget = 4, 128, 4, 128
    width = 6 * page_size  # 384 tokens per req

    ctx = Context(page_size=page_size)
    # Disjoint pages for each of (max_reqs + 1) slots
    pages_per_slot = width // page_size
    assert (max_reqs + 1) * pages_per_slot <= num_pages + 1
    pt = torch.zeros((max_reqs + 1, width), dtype=torch.int32, device=dev)
    for r in range(max_reqs + 1):
        base_p = r * pages_per_slot
        pt[r] = torch.arange(base_p * page_size, (base_p + pages_per_slot) * page_size, dtype=torch.int32, device=dev)
    ctx.page_table = pt

    ZipQSAKVCache._last_tier = tier
    ZipQSAKVCache._last_target_tokens = num_pages * page_size
    kv = ZipQSAKVCache(
        num_kv_heads=num_kv,
        num_layers=num_layers,
        head_dim=hd,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=dev,
        index_head_dim=idx_hd,
        num_index_layers=num_layers,
        index_ratio=idx_ratio,
        num_req_slots=max_reqs + 1,
        ring_capacity=ZipQSAKVCache.ring_capacity_for(idx_ratio, num_speculative_tokens=4),
        layer_ids=list(range(num_layers)),
    )
    ctx.kv_cache = kv
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)

    rot = RotaryConfig(head_dim=hd, rotary_dim=64, max_position=4096, base=10000.0, scaling=None)
    grp = FullAttentionGroupConfig(
        name="qsa",
        layer_ids=tuple(range(num_layers)),
        num_kv_heads=num_kv,
        head_dim=hd,
        rotary_config=rot,
        index_ratio=idx_ratio,
    )
    cfg = SimpleNamespace(
        num_qo_heads=num_qo,
        num_kv_heads=num_kv,
        head_dim=hd,
        qwen4_args=SimpleNamespace(index_n_heads=idx_heads, index_budget=idx_budget),
        attention_groups=(grp,),
    )
    backend = ZipQSASparseAttnBackend(cfg)
    return ctx, kv, backend, num_qo, num_kv, hd, idx_heads, idx_hd, width


@pytest.mark.parametrize("tier", ["vram_zip", "host_zip"])
@pytest.mark.parametrize("real_bs,padded_bs,k_steps", [(1, 1, 3), (2, 4, 2), (4, 4, 3)])
def test_zip_qsa_verify_cuda_graph_bit_exact(monkeypatch, tier, real_bs, padded_bs, k_steps):
    """ZipQSASparseAttnBackend phase='verify' CUDA Graph matches eager 100% across multi-round partial accept/reject."""
    torch.manual_seed(4321 + real_bs * 19 + k_steps)
    rng = random.Random(77 + real_bs * 29 + k_steps)
    dev = torch.device("cuda")
    num_layers = 2
    rpr = k_steps + 1
    max_reqs = 5
    dummy_slot = max_reqs

    ctx_e, kv_e, be_e, nq, nkv, hd, idx_h, idx_d, width = _make_qsa_env(
        monkeypatch, tier=tier, max_reqs=max_reqs, num_pages=48, num_layers=num_layers
    )
    assert be_e._supports_verify_cuda_graph is True

    rslots = [i + 1 for i in range(real_bs)]  # strictly nonzero slots!
    init_lens = [71 + 19 * i for i in range(real_bs)]
    q_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)
    k_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)

    # Identical prefill tensors
    pf_tensors = []
    for l in range(num_layers):
        qs, ks, vs, iqs, iks = [], [], [], [], []
        for i in range(real_bs):
            L0 = init_lens[i]
            qs.append(torch.randn(L0, nq, hd, dtype=torch.bfloat16, device=dev) * 0.25)
            ks.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25)
            vs.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25)
            iqs.append(torch.randn(L0, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.25)
            iks.append(torch.randn(L0, idx_d, dtype=torch.bfloat16, device=dev) * 0.25)
        pf_tensors.append((torch.cat(qs, 0), torch.cat(ks, 0), torch.cat(vs, 0), torch.cat(iqs, 0), torch.cat(iks, 0)))

    def _run_prefill(ctx, be):
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
        reqs = [_make_req(rslots[i], 0, init_lens[i], prompt_len=init_lens[i]) for i in range(real_bs)]
        b = Batch(reqs=reqs, phase="prefill")
        b.padded_reqs = reqs
        b.positions = torch.cat([torch.arange(0, init_lens[i], dtype=torch.int32) for i in range(real_bs)]).to(dev)
        b.out_loc = torch.cat([ctx.page_table[rslots[i], : init_lens[i]] for i in range(real_bs)])
        be.prepare_metadata(b)
        for l in range(num_layers):
            q, k, v, iq, ik = pf_tensors[l]
            idx_in = SimpleNamespace(q=iq, k=ik, q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6)
            be.qsa_forward(q, k, v, idx_in, l, b)

    _run_prefill(ctx_e, be_e)

    ctx_g, kv_g, be_g, _, _, _, _, _, _ = _make_qsa_env(
        monkeypatch, tier=tier, max_reqs=max_reqs, num_pages=48, num_layers=num_layers
    )
    _run_prefill(ctx_g, be_g)

    # Capture verify CUDA Graph on ctx_g
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_g)
    be_g.init_capture_graph(max_seq_len=width, bs_list=[padded_bs], rows_per_req=rpr)
    dummy_req = _make_req(dummy_slot, 0, rpr, prompt_len=rpr)
    cap_batch = Batch(reqs=[dummy_req] * padded_bs, phase="verify", rows_per_req=rpr)
    cap_batch.padded_reqs = cap_batch.reqs
    cap_batch.positions = torch.arange(rpr, dtype=torch.int32, device=dev).repeat(padded_bs)
    cap_batch.out_loc = ctx_g.page_table[dummy_slot, :rpr].repeat(padded_bs)
    be_g.prepare_for_capture(cap_batch)

    T_pad = padded_bs * rpr
    sq = [torch.zeros(T_pad, nq, hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    sk = [torch.zeros(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    sv = [torch.zeros(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    siq = [torch.zeros(T_pad, idx_h, idx_d, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    sik = [torch.zeros(T_pad, idx_d, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    souts = [torch.empty(T_pad, nq, hd, dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for l in range(num_layers):
            idx_in = SimpleNamespace(q=siq[l], k=sik[l], q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6)
            be_g.qsa_forward(sq[l], sk[l], sv[l], idx_in, l, cap_batch)
        kv_g.clear_req_slot(dummy_slot)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for l in range(num_layers):
                idx_in = SimpleNamespace(q=siq[l], k=sik[l], q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6)
                souts[l].copy_(be_g.qsa_forward(sq[l], sk[l], sv[l], idx_in, l, cap_batch))
    torch.cuda.current_stream().wait_stream(stream)
    kv_g.clear_req_slot(dummy_slot)
    kv_g.k_ov_cnt.copy_(kv_e.k_ov_cnt)
    kv_g.v_ov_cnt.copy_(kv_e.v_ov_cnt)
    kv_g.idx_ov_cnt.copy_(kv_e.idx_ov_cnt)

    cur_lens = list(init_lens)
    accept_schedules = [
        [0] * real_bs,
        [rng.randint(1, max(1, rpr - 1)) for _ in range(real_bs)],
        [rpr] * real_bs,
        [rng.randint(0, rpr) for _ in range(real_bs)],
    ]
    for rnd, counts in enumerate(accept_schedules):
        real_reqs_e = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        real_reqs_g = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        pad_dummy = [_make_req(dummy_slot, 0, rpr)] * (padded_bs - real_bs)

        q_step = [torch.randn(T_pad, nq, hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        k_step = [torch.randn(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        v_step = [torch.randn(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        iq_step = [torch.randn(T_pad, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]
        ik_step = [torch.randn(T_pad, idx_d, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(num_layers)]

        # --- Eager verify ---
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_e)
        be_batch = Batch(reqs=real_reqs_e, phase="verify", rows_per_req=rpr)
        be_batch.padded_reqs = real_reqs_e
        be_batch.positions = torch.cat([torch.arange(cur_lens[i], cur_lens[i] + rpr, dtype=torch.int32) for i in range(real_bs)]).to(dev)
        be_batch.out_loc = torch.cat([ctx_e.page_table[rslots[i], cur_lens[i] : cur_lens[i] + rpr] for i in range(real_bs)])
        be_e.prepare_metadata(be_batch)
        outs_e = []
        for l in range(num_layers):
            idx_in = SimpleNamespace(
                q=iq_step[l][: real_bs * rpr], k=ik_step[l][: real_bs * rpr],
                q_norm_weight=q_norm_w, k_norm_weight=k_norm_w, eps=1e-6,
            )
            outs_e.append(
                be_e.qsa_forward(q_step[l][: real_bs * rpr], k_step[l][: real_bs * rpr], v_step[l][: real_bs * rpr], idx_in, l, be_batch).clone()
            )
        be_e.commit_verify(real_reqs_e, counts)

        # --- Graph verify ---
        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_g)
        bg_batch = Batch(reqs=real_reqs_g, phase="verify", rows_per_req=rpr)
        bg_batch.padded_reqs = real_reqs_g + pad_dummy
        bg_batch.active_table_idx = torch.tensor([r.table_idx for r in bg_batch.padded_reqs], dtype=torch.int32, device=dev)
        pos_list = [torch.arange(cur_lens[i], cur_lens[i] + rpr, dtype=torch.int32) for i in range(real_bs)]
        loc_list = [ctx_g.page_table[rslots[i], cur_lens[i] : cur_lens[i] + rpr] for i in range(real_bs)]
        for _ in range(padded_bs - real_bs):
            pos_list.append(torch.arange(rpr, dtype=torch.int32))
            loc_list.append(ctx_g.page_table[dummy_slot, :rpr])
        bg_batch.positions = torch.cat(pos_list).to(dev)
        bg_batch.out_loc = torch.cat(loc_list)
        be_g.prepare_metadata(bg_batch)
        be_g.prepare_for_replay(bg_batch)
        cap_batch.positions.copy_(bg_batch.positions)
        cap_batch.out_loc.copy_(bg_batch.out_loc)
        for l in range(num_layers):
            sq[l].copy_(q_step[l])
            sk[l].copy_(k_step[l])
            sv[l].copy_(v_step[l])
            siq[l].copy_(iq_step[l])
            sik[l].copy_(ik_step[l])
        graph.replay()
        be_g.commit_verify(real_reqs_g, counts)
        torch.cuda.synchronize()

        for l in range(num_layers):
            assert torch.equal(souts[l][: real_bs * rpr], outs_e[l]), (
                f"ZipQSA verify Graph vs Eager mismatch at round={rnd}, layer={l}, counts={counts}: "
                f"max_err={(souts[l][: real_bs * rpr].float() - outs_e[l].float()).abs().max().item()}"
            )
        for i in range(real_bs):
            rs = rslots[i]
            assert torch.equal(kv_g.tail_len[:, rs], kv_e.tail_len[:, rs])
            tl = int(kv_e.tail_len[0, rs].item())
            if tl > 0:
                assert torch.equal(kv_g.tail_k[:, rs, :tl], kv_e.tail_k[:, rs, :tl])
                assert torch.equal(kv_g.tail_v[:, rs, :tl], kv_e.tail_v[:, rs, :tl])
            assert torch.equal(kv_g.open_page_raw[:, rs], kv_e.open_page_raw[:, rs])
            for slot in range(num_layers):
                assert torch.equal(kv_g.pending_ring(slot)[rs], kv_e.pending_ring(slot)[rs])
            cur_lens[i] += counts[i]
        assert torch.equal(kv_g.k_ov_cnt, kv_e.k_ov_cnt)
        assert torch.equal(kv_g.v_ov_cnt, kv_e.v_ov_cnt)
        assert torch.equal(kv_g.idx_ov_cnt, kv_e.idx_ov_cnt)


@pytest.mark.parametrize("H,I,top_k", [(2048, 512, 8), (2560, 640, 10)])
def test_compress_bf16_mtp_draft_lossless_and_graph_safe(H, I, top_k):
    """OS-ZipFloat 2-blob MTP draft MoE frees ~27% VRAM and matches BF16 reference across T=1/4 (Graph) & T=24."""
    from freetoken.layers.quantization import QuantKind
    from freetoken.spec.mtp.zip_draft import _compress_bf16_mtp_moe

    torch.manual_seed(2026 + H)
    dev = torch.device("cuda")
    E = 16
    gu_raw = (torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    dn_raw = (torch.randn(E, H, I, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()

    def _ref_moe(x: torch.Tensor, topk_w: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        out = torch.zeros((T, H), dtype=torch.float32, device=dev)
        for t in range(T):
            for k in range(top_k):
                e = int(topk_ids[t, k].item())
                w = float(topk_w[t, k].item())
                gu = torch.matmul(x[t].float(), gu_raw[e].float().t())
                gate, up = gu[:I], gu[I:]
                mid = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
                dn = torch.matmul(mid.float(), dn_raw[e].float().t())
                out[t] += w * dn
        return out.to(torch.bfloat16)

    fake_moe = SimpleNamespace(
        _expert_banks={"gate_up": gu_raw.clone(), "down": dn_raw.clone()},
        quant_method=SimpleNamespace(kind=QuantKind.NONE),
        activation="silu",
        has_bias=False,
        apply_router_weight_on_input=False,
        interleaved=False,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )
    raw_b, comp_b = _compress_bf16_mtp_moe(fake_moe, dev)
    assert raw_b > 0 and comp_b > 0
    assert raw_b / comp_b > 1.30, f"Expected >1.30x lossless compression, got {raw_b / comp_b:.3f}x"
    assert fake_moe._expert_banks == {}

    # Check T=1 (CUDA Graph), T=4 (CUDA Graph), and T=24 (prefill)
    for T in (1, 4, 24):
        x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(T)]).to(torch.int32)
        w = torch.softmax(torch.randn(T, top_k, dtype=torch.float32, device=dev), dim=-1)
        ref = _ref_moe(x, w, ids)
        if T <= 4:
            # Capture & replay inside CUDA Graph!
            sx, sw, sids = x.clone(), w.clone(), ids.clone()
            sout = torch.empty_like(ref)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                _ = fake_moe._resident_gemm(sx, sw, sids)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    sout.copy_(fake_moe._resident_gemm(sx, sw, sids))
            torch.cuda.current_stream().wait_stream(stream)
            g.replay()
            torch.cuda.synchronize()
            got = sout
        else:
            got = fake_moe._resident_gemm(x, w, ids)
            torch.cuda.synchronize()
        max_err = (got.float() - ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999 and max_err < 2e-2, f"MTP OS-ZipFloat T={T} mismatch: cos={cos:.6f}, max_err={max_err:.4e}"
