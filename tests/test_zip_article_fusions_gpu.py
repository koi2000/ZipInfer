"""GPU verification suite for Qwen3.8-Next x ZipInfer lossless fusions:
  - Fusion A: Q_Block=4 sparse paged core attention (`qsa_sparse_paged_attention_qb4`)
  - Fusion B: Large-M fused `hc_silu + input_mix_weight_up + hc_gate_mix` (`hc_silu_up_gate_mix_prefill`)
  - Fusion C: TinyLFU-BIP scan-resistant bypass insertion in `_ensure_experts_hybrid_kernel`
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@_NEEDS_CUDA
@pytest.mark.parametrize("nq", [16, 24])
@pytest.mark.parametrize("start_pos", [0, 128, 1025, 1803])
def test_fusion_a_qsa_qb4_exact_parity(nq: int, start_pos: int):
    from freetoken.kernel.triton.qsa import (
        expand_qsa_block_indices,
        qsa_sparse_paged_attention,
        qsa_sparse_paged_attention_qb4,
    )
    from freetoken.kvcache.format import NONE

    dev = torch.device("cuda")
    torch.manual_seed(100 + nq + start_pos)
    T = 131  # non-multiple of 4 to cover partial Q-block + all 0..3 open causal tail alignments
    seq_len = start_pos + T
    num_pages = (seq_len + 63) // 64
    ntop = 64
    q = torch.randn(T, nq, 256, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(num_pages, 64, 2, 256, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(num_pages, 64, 2, 256, device=dev, dtype=torch.bfloat16) * 0.25
    positions = torch.arange(start_pos, start_pos + T, device=dev, dtype=torch.int32)
    bt = torch.randperm(num_pages, device=dev, dtype=torch.int32)

    num_qb = (T + 3) // 4
    max_blk = max(1, seq_len // 4)
    qb_blocks = torch.full((num_qb, ntop), -1, device=dev, dtype=torch.int32)
    for r in range(num_qb):
        k_take = min(ntop, max_blk)
        qb_blocks[r, :k_take] = torch.randperm(max_blk, device=dev, dtype=torch.int32)[:k_take]

    out_qb4 = torch.empty_like(q)
    qsa_sparse_paged_attention_qb4(q, k, v, qb_blocks, positions, bt, seq_len, out_qb4)

    # Exact PyTorch FP32 ground truth over ALL valid blocks {b in qb_blocks[r//4] : 0 <= b < vis_r} + open tail [4*vis_r..pos_r]
    G = nq // 2
    scale = 256.0 ** -0.5
    out_pt = torch.zeros_like(q, dtype=torch.float32)
    bt_cpu = bt.cpu().tolist()
    pos_cpu = positions.cpu().tolist()
    qb_cpu = qb_blocks.cpu().tolist()
    for r in range(T):
        pr = pos_cpu[r]
        vr = min((pr + 1) // 4, seq_len // 4)
        toks = []
        for lb in qb_cpu[r // 4]:
            if 0 <= lb < vr:
                toks.extend([lb * 4, lb * 4 + 1, lb * 4 + 2, lb * 4 + 3])
        for tp in range(vr * 4, pr + 1):
            if tp < seq_len:
                toks.append(tp)
        if not toks:
            continue
        p_idx = torch.tensor([bt_cpu[t // 64] for t in toks], device=dev, dtype=torch.long)
        o_idx = torch.tensor([t % 64 for t in toks], device=dev, dtype=torch.long)
        for kvh in range(2):
            qr = q[r, kvh * G : (kvh + 1) * G].float()  # [G, 256]
            kr = k[p_idx, o_idx, kvh].float()           # [S, 256]
            vr_t = v[p_idx, o_idx, kvh].float()         # [S, 256]
            w = torch.softmax((qr @ kr.T) * scale, dim=-1)
            out_pt[r, kvh * G : (kvh + 1) * G] = w @ vr_t

    max_abs_pt = float((out_qb4.float() - out_pt).abs().max().item())
    mean_abs_pt = float((out_qb4.float() - out_pt).abs().mean().item())
    assert max_abs_pt < 5e-3 and mean_abs_pt < 2e-4, f"vs PyTorch ref: max_abs={max_abs_pt}, mean_abs={mean_abs_pt}"

    # When complete_blocks >= ntop, expand_qsa_block_indices keeps all ntop columns, so upstream Triton matches 1-to-1 too!
    if start_pos >= ntop * 4:
        vis_tok = torch.minimum((positions + 1) // 4, torch.tensor(seq_len // 4, device=dev, dtype=torch.int32))
        bk_exp = qb_blocks.repeat_interleave(4, dim=0)[:T]
        bk_exp = torch.where(bk_exp < vis_tok.unsqueeze(1), bk_exp, -1)
        indices = torch.empty((T, ntop * 4 + 3), device=dev, dtype=torch.int32)
        t2r = torch.zeros(T, device=dev, dtype=torch.int32)
        seq_t = torch.tensor([seq_len], device=dev, dtype=torch.int32)
        expand_qsa_block_indices(bk_exp, positions, seq_t, t2r, 4, ntop * 4, indices)
        out_ref = torch.empty_like(q)
        qsa_sparse_paged_attention(q, k, v, indices, bt.unsqueeze(0), t2r, out_ref, kv_format=NONE)
        max_abs = float((out_qb4.float() - out_ref.float()).abs().max().item())
        mean_abs = float((out_qb4.float() - out_ref.float()).abs().mean().item())
        assert max_abs < 5e-3 and mean_abs < 2e-4, f"vs Triton ref: max_abs={max_abs}, mean_abs={mean_abs}"


@_NEEDS_CUDA
@pytest.mark.parametrize("H,K", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("T", [64, 131, 512])
@pytest.mark.parametrize("perm_w", [False, True])
def test_fusion_b_hc_silu_up_gate_mix_prefill_parity(H: int, K: int, T: int, perm_w: bool):
    from freetoken.kernel.triton.hc import hc_gate_mix, hc_silu, hc_silu_up_gate_mix_prefill

    dev = torch.device("cuda")
    torch.manual_seed(200 + K + T)
    N = 4 * H
    pad = (-(K + 4)) % 16
    down_buf = torch.randn(T, K + 4 + pad, device=dev, dtype=torch.bfloat16)
    lora = down_buf[:, :K]  # non-contiguous row stride, matching GatedResidual._down
    rn = torch.randn(T, N, device=dev, dtype=torch.bfloat16)
    w_orig = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    w_in = w_orig.view(4, H, K).transpose(0, 1).contiguous().view(N, K) if perm_w else w_orig

    ref = hc_gate_mix(rn, F.linear(hc_silu(lora, 4), w_orig), 4)
    out = hc_silu_up_gate_mix_prefill(lora, rn, w_in, 4, perm_w=perm_w)

    max_abs = float((out.float() - ref.float()).abs().max().item())
    assert max_abs <= 0.015, f"max_abs={max_abs} for H={H}, K={K}, T={T}, perm_w={perm_w}"


@_NEEDS_CUDA
def test_fusion_c_tiny_lfu_bip_invariants_graph_and_antithrash(monkeypatch):
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.distributed import set_tp_info

    try:
        set_tp_info(rank=0, size=1)
    except Exception:
        pass

    dev = torch.device("cuda")
    L, E, topk, slots, T = 48, 512, 10, 1172, 8
    torch.manual_seed(321)
    ranks = torch.arange(1, E + 1, dtype=torch.float32)
    base_p = (1.0 / (ranks ** 1.18))
    base_p = base_p / base_p.sum()
    perms = [torch.randperm(E) for _ in range(L)]
    n_steps = 45
    trace = [
        [perms[l][torch.multinomial(base_p.expand(T, E), topk, replacement=False)].to(torch.int32).to(dev) for l in range(L)]
        for _ in range(n_steps)
    ]

    hit_rates = {}
    for mode in ("deterministic", "auto"):
        monkeypatch.setenv("ZIPINFER_MODE", mode)
        cache = OffloadMoeCache(
            num_layers=L, num_experts=E, cache_size=slots, device=dev,
            decode_target="hybrid", hybrid_max_fetch=E,
        )
        cache.hybrid_fetch_fraction = [0.5] * L
        cache.collect_stats = True
        w = torch.full((T, topk), 1.0 / topk, dtype=torch.float32, device=dev)

        for st in range(n_steps):
            if st == 15:
                cache.reset_decode_stats()
            for l in range(L):
                eids = trace[st][l].clone()
                orig = eids.clone()
                routes = cache.ensure_experts_hybrid(l, eids, w, clamp=False)
                if st == n_steps - 1 and l in (0, L // 2, L - 1):
                    on_gpu = routes.gpu_slots >= 0
                    on_cpu = routes.cpu_ids >= 0
                    assert bool((on_gpu ^ on_cpu).all().item()), "Route must execute on exactly one of GPU/CPU"
                    assert bool((routes.cpu_ids[on_cpu] == orig[on_cpu]).all().item())
                    nf = int(cache.num_indices.item())
                    if nf > 1:
                        assert int(torch.unique(cache.evict_slots[:nf]).numel()) == nf, "Duplicate victim slot!"
        miss = int(cache.stat_missing.item())
        active = int(cache.stat_active.item())
        hit_rates[mode] = 100.0 * (1.0 - miss / max(active, 1))

    # Verify TinyLFU-BIP (auto) breaks cyclic thrashing (deterministic ~4% -> auto >25%)!
    assert hit_rates["auto"] >= hit_rates["deterministic"] + 20.0, (
        f"Expected TinyLFU-BIP anti-thrashing win, got {hit_rates}"
    )

    # Verify CUDA Graph capture & replay safety under ZIPINFER_MODE=auto
    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=slots, device=dev,
        decode_target="hybrid", hybrid_max_fetch=E,
    )
    cache.hybrid_fetch_fraction = [0.5] * L
    e_in = trace[0][0].clone()
    w = torch.full((T, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        cache.ensure_experts_hybrid(0, e_in.clone(), w, clamp=False)
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    e_cap = trace[0][0].clone()
    with torch.cuda.graph(g, stream=s):
        routes_g = cache.ensure_experts_hybrid(0, e_cap, w, clamp=False)
    s.synchronize()
    e_cap.copy_(trace[1][0])
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert bool(((routes_g.gpu_slots >= 0) ^ (routes_g.cpu_ids >= 0)).all().item())
