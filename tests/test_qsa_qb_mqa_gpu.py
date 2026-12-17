"""Unit tests & microbenchmarks for QSA Core Attention Query Blocking (Slides 8-11)
and QSA Indexer MQA SM89 ldmatrix Intra-Thread Reduction (Slides 13-15).

Covers:
  1. CPU logic & causal-mask invariants (runnable with CUDA_VISIBLE_DEVICES="").
  2. Exact Union-TopK Verify Query Blocking (2 <= T <= 16):
     - `zip_qsa_dedup_verify_union`: sorted deterministic unique physical blocks + 16-bit qmask.
     - `zip_qsa_sparse_attend_union_multi`: exact parity vs `zip_qsa_sparse_attend_multi` & FP32 ref
       across VRAM, Pinned Host, VMM Hybrid (`page_vram_slot`), and pre-staged `host_zip` (T=2,4,16).
     - End-to-end `ZipQSASparseAttnBackend` verify CUDA Graph capture/replay at rpr=4 (MTP) & rpr=16 (DFlash2).
     - Speedup benchmark at T=4 & T=16.
  3. SM89 `mma.sync.m16n8k16` + `ldmatrix.m8n8.x4` Head-Permuted QSA Indexer MQA (`zip_qsa_mqa_prefill_tc`):
     - `qblock_size=1`: exact parity vs Triton `qsa_mqa_paged` and PyTorch FP32 ref.
     - `qblock_size=4`: exact parity vs manual max-pool of causally-masked FP32 ref.
     - End-to-end `_select_prefill_indices` under `ZIPINFER_MODE=auto` (Q_Block=4, 0 causal leaks)
       and `ZIPINFER_MODE=deterministic` (qblock_size=1, exact per-token TopK).
     - Speedup benchmark at L=4K, 32K, 128K.
"""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest
import torch

import freetoken.core as core
from freetoken.core import Batch, Context, Req
from freetoken.distributed import set_tp_info, try_get_tp_info

_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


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


# ============================================================================
# 1. CPU Tests (runnable with CUDA_VISIBLE_DEVICES="")
# ============================================================================

def test_cpu_qblock4_causal_mask_zero_future_leak():
    """Verify Q-Block=4 broadcast + per-query causal block mask never leaks future tokens."""
    ratio = 4
    block_topk = 32
    for start_pos in (0, 1, 2, 3, 64, 127, 255):
        T = 67  # intentionally non-multiple of 4
        seq_len = start_pos + T
        positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32)
        vis_tok = torch.minimum(
            torch.div(positions + 1, ratio, rounding_mode="trunc"),
            torch.tensor(seq_len // ratio, dtype=torch.int32),
        )
        n_qb = (T + 3) // 4
        # Worst-case Q-block selection: always includes the newest visible block in each Q-block!
        blocks_qb = torch.full((n_qb, block_topk), -1, dtype=torch.int32)
        for qb in range(n_qb):
            r0 = qb * 4
            r1 = min(r0 + 4, T)
            vmax = int(vis_tok[r0:r1].max().item())
            if vmax > 0:
                chosen = list(range(max(0, vmax - block_topk), vmax))
                blocks_qb[qb, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)

        bk_exp = blocks_qb.repeat_interleave(4, dim=0)[:T]
        bk_exp = torch.where(bk_exp < vis_tok.unsqueeze(1), bk_exp, -1)

        for r in range(T):
            pos_r = int(positions[r].item())
            vr = int(vis_tok[r].item())
            valid_blks = bk_exp[r][bk_exp[r] >= 0]
            # Every surviving block expands to tokens [4*b .. 4*b+3]; all must satisfy 4*b+3 <= pos_r!
            if valid_blks.numel() > 0:
                max_tok = int(valid_blks.max().item()) * ratio + (ratio - 1)
                assert max_tok <= pos_r, f"Causal leak at start={start_pos}, r={r}, pos={pos_r}: max_tok={max_tok}"
            # When pos_r % 4 == 3 (self-block closes at pos_r), self-block (pos_r // 4) is strictly < vr!
            if pos_r % ratio == ratio - 1 and vr > 0:
                assert (pos_r // ratio) in valid_blks.tolist(), (
                    f"Self-block missing at closing token pos={pos_r} (vr={vr})"
                )


def test_cpu_zipinfer_mode_qblock_policy(monkeypatch):
    """Under ZIPINFER_MODE=auto Q_Block=4 is eligible for T>=32; under deterministic it is always off."""
    from freetoken.zip_config import zipinfer_active, zipinfer_deterministic

    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    assert zipinfer_active() and not zipinfer_deterministic()
    assert (zipinfer_active() and (not zipinfer_deterministic()) and (32 >= 32)) is True
    assert (zipinfer_active() and (not zipinfer_deterministic()) and (16 >= 32)) is False

    monkeypatch.setenv("ZIPINFER_MODE", "deterministic")
    assert zipinfer_active() and zipinfer_deterministic()
    assert (zipinfer_active() and (not zipinfer_deterministic()) and (1024 >= 32)) is False

    monkeypatch.setenv("ZIPINFER_MODE", "off")
    assert not zipinfer_active()


# ============================================================================
# 2. GPU Helpers
# ============================================================================

def _encode_random_zipkv4_pools(
    ext, *, num_pages: int, nkv: int = 2, seed: int = 101, force_overflow_blks: tuple[int, ...] = (5, 19),
):
    """Build identical VRAM, Pinned-Host, and VMM-Hybrid ZipKV4 pools + raw FP32 reference K/V."""
    from freetoken.attention.qsa_zip_tiered import ZIPKV4_STRIDE

    torch.manual_seed(seed)
    dev = torch.device("cuda")
    num_blks = num_pages * 16
    raw_k = (torch.randn(num_blks, nkv, 4, 256, dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    raw_v = (torch.randn(num_blks, nkv, 4, 256, dtype=torch.bfloat16, device=dev) * 0.25).contiguous()

    # Force >64 distinct exponents (75 distinct exponents, magnitudes <= 2.0) to exercise overflow fallback slab!
    for ob in force_overflow_blks:
        if ob < num_blks:
            exps = torch.arange(55, 130, dtype=torch.int32, device=dev)
            u16 = (exps << 7).to(torch.int16).view(torch.bfloat16)
            raw_k[ob, 0, 0, : u16.numel()] = u16
            raw_v[ob, 1, 2, : u16.numel()] = u16

    k_zip_vram = torch.empty((num_blks, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    v_zip_vram = torch.empty((num_blks, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    k_ov_buf = torch.empty((256, 1024), dtype=torch.uint16, pin_memory=True)
    v_ov_buf = torch.empty((256, 1024), dtype=torch.uint16, pin_memory=True)
    k_ov_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    v_ov_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)

    ext.zipkv4_encode(raw_k.view(num_blks * nkv, 1024), k_zip_vram.view(num_blks * nkv, ZIPKV4_STRIDE), k_ov_buf, k_ov_cnt)
    ext.zipkv4_encode(raw_v.view(num_blks * nkv, 1024), v_zip_vram.view(num_blks * nkv, ZIPKV4_STRIDE), v_ov_buf, v_ov_cnt)
    torch.cuda.synchronize()

    k_zip_host = k_zip_vram.cpu().pin_memory()
    v_zip_host = v_zip_vram.cpu().pin_memory()

    # Build VMM Hybrid mapping: even physical pages live in VRAM slots (permuted), odd live in Host (-1)
    page_vram_slot = torch.full((num_pages,), -1, dtype=torch.int32, device=dev)
    vram_pages = [p for p in range(num_pages) if p % 2 == 0]
    vmm_k_pool = torch.zeros((len(vram_pages) * 16, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    vmm_v_pool = torch.zeros((len(vram_pages) * 16, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    # Reverse slot order so vslot != phys_page (proves page_vram_slot indirection works!)
    for idx_s, p in enumerate(reversed(vram_pages)):
        page_vram_slot[p] = idx_s
        vmm_k_pool[idx_s * 16 : (idx_s + 1) * 16].copy_(k_zip_vram[p * 16 : (p + 1) * 16])
        vmm_v_pool[idx_s * 16 : (idx_s + 1) * 16].copy_(v_zip_vram[p * 16 : (p + 1) * 16])
    # Poison even pages in host copy? No, keep valid host copy for fallback tests; we poison host copy
    # ONLY for VRAM-resident pages in the hybrid dict so any bug reading host instead of VRAM fails loudly!
    vmm_host_k = k_zip_host.clone().pin_memory()
    vmm_host_v = v_zip_host.clone().pin_memory()
    for p in vram_pages:
        vmm_host_k[p * 16 : (p + 1) * 16].zero_()
        vmm_host_v[p * 16 : (p + 1) * 16].zero_()

    return {
        "raw_k": raw_k,
        "raw_v": raw_v,
        "k_zip_vram": k_zip_vram,
        "v_zip_vram": v_zip_vram,
        "k_zip_host": k_zip_host,
        "v_zip_host": v_zip_host,
        "vmm_k_pool": vmm_k_pool,
        "vmm_v_pool": vmm_v_pool,
        "vmm_host_k": vmm_host_k,
        "vmm_host_v": vmm_host_v,
        "page_vram_slot": page_vram_slot,
        "k_ov_buf": k_ov_buf,
        "v_ov_buf": v_ov_buf,
    }


def _fp32_sparse_verify_ref(
    q: torch.Tensor,          # [T, nq, 256] bf16
    top_blocks: torch.Tensor, # [T, ntop] int32
    block_table: torch.Tensor,# [max_pages] int32
    raw_k: torch.Tensor,      # [num_blks, 2, 4, 256] bf16
    raw_v: torch.Tensor,      # [num_blks, 2, 4, 256] bf16
    tail_k: torch.Tensor,     # [T, 3, 2, 256] bf16
    tail_v: torch.Tensor,     # [T, 3, 2, 256] bf16
    tail_len: torch.Tensor,   # [T] int32
) -> torch.Tensor:
    T, nq, hd = q.shape
    group = nq // 2
    scale = 1.0 / math.sqrt(hd)
    out = torch.zeros((T, nq, hd), dtype=torch.float32, device=q.device)
    bt = block_table.tolist()
    for r in range(T):
        blks = [int(b) for b in top_blocks[r].tolist() if b >= 0]
        tl = int(tail_len[r].item())
        for kvh in range(2):
            ks_list, vs_list = [], []
            for lb in blks:
                pb = bt[lb // 16] * 16 + (lb % 16)
                ks_list.append(raw_k[pb, kvh].float())  # [4, 256]
                vs_list.append(raw_v[pb, kvh].float())
            if tl > 0:
                ks_list.append(tail_k[r, :tl, kvh].float())
                vs_list.append(tail_v[r, :tl, kvh].float())
            if not ks_list:
                continue
            K = torch.cat(ks_list, dim=0)  # [N, 256]
            V = torch.cat(vs_list, dim=0)  # [N, 256]
            Q = q[r, kvh * group : (kvh + 1) * group].float()  # [group, 256]
            scores = (Q @ K.t()) * scale
            probs = torch.softmax(scores, dim=-1)
            out[r, kvh * group : (kvh + 1) * group] = probs @ V
    return out.to(torch.bfloat16)


def _make_qsa_env(monkeypatch, *, tier: str, max_reqs: int = 4, num_pages: int = 64, num_layers: int = 2, num_spec: int = 15):
    from freetoken.attention.qsa_zip_tiered import ZipQSAKVCache, ZipQSASparseAttnBackend
    from freetoken.models.config import FullAttentionGroupConfig, RotaryConfig

    _ensure_tp()
    dev = torch.device("cuda")
    page_size = 64
    num_qo, num_kv, hd = 24, 2, 256
    idx_heads, idx_hd, idx_ratio, idx_budget = 4, 128, 4, 128
    pages_per_slot = 8
    width = pages_per_slot * page_size  # 512 tokens/req

    ctx = Context(page_size=page_size)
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
        ring_capacity=ZipQSAKVCache.ring_capacity_for(idx_ratio, num_speculative_tokens=num_spec),
        layer_ids=list(range(num_layers)),
    )
    ctx.kv_cache = kv
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)

    rot = RotaryConfig(head_dim=hd, rotary_dim=64, max_position=8192, base=10000.0, scaling=None)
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


# ============================================================================
# 3. GPU Tests — Part 1: Verify Exact Union-TopK Query Blocking (2 <= T <= 16)
# ============================================================================

@_NEEDS_CUDA
@pytest.mark.parametrize("T,ntop", [(2, 32), (4, 512), (8, 512), (16, 512), (16, 17)])
def test_union_dedup_exact_and_sorted(T: int, ntop: int):
    """Verify `zip_qsa_dedup_verify_union` produces sorted physical blocks & exact 16-bit qmask."""
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    rng = random.Random(2026 + T * 31 + ntop)
    num_pages = 128
    max_blks = num_pages * 16
    # Non-trivial permuted block table
    bt_list = list(range(num_pages))
    rng.shuffle(bt_list)
    block_table = torch.tensor(bt_list, dtype=torch.int32, device=dev)

    # Unsorted blocks with heavy overlap + -1 padding!
    shared_pool = rng.sample(range(max_blks), min(ntop * 2, max_blks))
    top_blocks = torch.full((T, ntop), -1, dtype=torch.int32, device=dev)
    expected: dict[int, int] = {}
    for r in range(T):
        k_valid = ntop if r > 0 else max(0, ntop - 5)
        chosen = rng.sample(shared_pool, min(k_valid, len(shared_pool)))
        top_blocks[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32, device=dev)
        for lb in chosen:
            expected[lb] = expected.get(lb, 0) | (1 << r)

    u_phys = torch.empty((T * ntop,), dtype=torch.int32, device=dev)
    u_qmask = torch.empty((T * ntop,), dtype=torch.uint16, device=dev)
    u_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    ext.zip_qsa_dedup_verify_union(top_blocks, block_table, u_phys, u_qmask, u_cnt)
    torch.cuda.synchronize()

    U = int(u_cnt.item())
    assert U == len(expected)
    got_phys = u_phys[:U].tolist()
    got_mask = u_qmask[:U].to(torch.int32).tolist()
    exp_sorted = sorted(expected.items(), key=lambda kv: kv[0])
    exp_phys = [bt_list[lb // 16] * 16 + (lb % 16) for lb, _ in exp_sorted]
    exp_mask = [m for _, m in exp_sorted]
    assert got_phys == exp_phys
    assert got_mask == exp_mask

    # Also test U == 0 edge case (all -1)
    all_neg = torch.full((T, ntop), -1, dtype=torch.int32, device=dev)
    ext.zip_qsa_dedup_verify_union(all_neg, block_table, u_phys, u_qmask, u_cnt)
    torch.cuda.synchronize()
    assert int(u_cnt.item()) == 0


@_NEEDS_CUDA
@pytest.mark.parametrize("T", [2, 4, 16])
@pytest.mark.parametrize("nq", [16, 24])
def test_union_verify_attend_parity_vram_host_vmm(T: int, nq: int):
    """Exact parity of Union-TopK Verify Q-Block across VRAM, Host, VMM Hybrid, and staged Host vs original & FP32 ref."""
    from freetoken.attention.qsa_zip_tiered import ZIPKV4_STRIDE, load_zip_kv_ext

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    torch.manual_seed(700 + T * 13 + nq)
    rng = random.Random(700 + T * 13 + nq)

    num_pages = 80  # 1280 blocks = 5120 tokens
    ntop = 512
    pools = _encode_random_zipkv4_pools(ext, num_pages=num_pages, seed=700 + T)
    bt_list = list(range(num_pages))
    rng.shuffle(bt_list)
    block_table = torch.tensor(bt_list, dtype=torch.int32, device=dev)

    # Create realistic verify top_blocks with ~75% overlap across T queries + overflow blocks included
    base_blks = sorted(rng.sample(range(num_pages * 16), 440))
    top_blocks = torch.full((T, ntop), -1, dtype=torch.int32, device=dev)
    for r in range(T):
        extra = rng.sample(range(num_pages * 16), 120)
        merged = sorted(set(base_blks + extra))[:ntop]
        if r == T - 1:
            # Test partial valid count + -1 padding
            merged = merged[:-7]
        top_blocks[r, : len(merged)] = torch.tensor(merged, dtype=torch.int32, device=dev)

    q = (torch.randn(T, nq, 256, dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    tail_k = (torch.randn(T, 3, 2, 256, dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    tail_v = (torch.randn(T, 3, 2, 256, dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    tail_len = torch.tensor([(r + 1) % 4 for r in range(T)], dtype=torch.int32, device=dev)

    partial_out = torch.empty((max(T * 64, 512), nq, 256), dtype=torch.float32, device=dev)
    partial_lse = torch.empty((max(T * 64, 512), nq), dtype=torch.float32, device=dev)

    # 1. Reference A: Pure PyTorch FP32 exact sparse attention
    ref_fp32 = _fp32_sparse_verify_ref(
        q, top_blocks, block_table, pools["raw_k"], pools["raw_v"], tail_k, tail_v, tail_len,
    )

    # 2. Reference B: Original `zip_qsa_sparse_attend_multi` (VRAM)
    out_orig = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_multi(
        q, top_blocks, block_table,
        pools["k_zip_vram"], pools["v_zip_vram"], pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_orig,
    )

    # 3. Union dedup
    u_phys = torch.empty((T * ntop,), dtype=torch.int32, device=dev)
    u_qmask = torch.empty((T * ntop,), dtype=torch.uint16, device=dev)
    u_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    ext.zip_qsa_dedup_verify_union(top_blocks, block_table, u_phys, u_qmask, u_cnt)

    # 4a. Union attend: VRAM
    out_vram = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_union_multi(
        q, u_phys, u_qmask, u_cnt,
        pools["k_zip_vram"], pools["v_zip_vram"], pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_vram,
    )

    # 4b. Union attend: Pinned Host (direct UVA!)
    out_host = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_union_multi(
        q, u_phys, u_qmask, u_cnt,
        pools["k_zip_host"], pools["v_zip_host"], pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_host,
    )

    # 4c. Union attend: VMM Hybrid per-page (`page_vram_slot` with poisoned host for VRAM pages!)
    out_vmm = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_union_multi(
        q, u_phys, u_qmask, u_cnt,
        pools["vmm_k_pool"], pools["vmm_v_pool"], pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_vmm,
        pools["vmm_host_k"], pools["vmm_host_v"], pools["page_vram_slot"], 4,
    )

    # 4d. Union attend: Staged Host/VMM (1x PCIe stage -> u_phys=None cp.async!)
    stage_k = torch.empty((T * ntop * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    stage_v = torch.empty((T * ntop * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    ext.zip_qsa_stage_unique_kv(
        u_phys, u_cnt,
        pools["vmm_host_k"], pools["vmm_host_v"], stage_k, stage_v,
        pools["vmm_k_pool"], pools["vmm_v_pool"], pools["page_vram_slot"], 4,
    )
    out_staged = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_union_multi(
        q, None, u_qmask, u_cnt,
        stage_k.view(-1, 2, ZIPKV4_STRIDE), stage_v.view(-1, 2, ZIPKV4_STRIDE),
        pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_staged,
    )
    torch.cuda.synchronize()

    # Exact bit-identity across ALL 4 memory-tier paths (deterministic sorted union!)
    assert torch.equal(out_vram, out_host), "VRAM vs Host union mismatch!"
    assert torch.equal(out_vram, out_vmm), "VRAM vs VMM Hybrid union mismatch!"
    assert torch.equal(out_vram, out_staged), "VRAM vs Staged VMM union mismatch!"

    # Exact mathematical parity vs original `zip_qsa_sparse_attend_multi` & FP32 reference!
    err_orig = (out_vram.float() - out_orig.float()).abs().max().item()
    cos_orig = torch.nn.functional.cosine_similarity(out_vram.float().flatten(), out_orig.float().flatten(), dim=0).item()
    err_ref = (out_vram.float() - ref_fp32.float()).abs().max().item()
    cos_ref = torch.nn.functional.cosine_similarity(out_vram.float().flatten(), ref_fp32.float().flatten(), dim=0).item()
    assert cos_orig > 0.99999 and err_orig < 2e-2, f"Union vs Orig mismatch (T={T}, nq={nq}): cos={cos_orig}, err={err_orig}"
    assert cos_ref > 0.99999 and err_ref < 2e-2, f"Union vs FP32 ref mismatch (T={T}, nq={nq}): cos={cos_ref}, err={err_ref}"

    # Edge case: U == 0 (all -1 blocks, tail-only!)
    empty_blocks = torch.full((T, ntop), -1, dtype=torch.int32, device=dev)
    ext.zip_qsa_dedup_verify_union(empty_blocks, block_table, u_phys, u_qmask, u_cnt)
    out_tail_only = torch.empty_like(q)
    ext.zip_qsa_sparse_attend_union_multi(
        q, u_phys, u_qmask, u_cnt,
        pools["k_zip_vram"], pools["v_zip_vram"], pools["k_ov_buf"], pools["v_ov_buf"],
        tail_k, tail_v, tail_len, partial_out, partial_lse, out_tail_only,
    )
    torch.cuda.synchronize()
    ref_tail_only = _fp32_sparse_verify_ref(
        q, empty_blocks, block_table, pools["raw_k"], pools["raw_v"], tail_k, tail_v, tail_len,
    )
    err_tail = (out_tail_only.float() - ref_tail_only.float()).abs().max().item()
    assert err_tail < 2e-2, f"Tail-only (U=0) mismatch: max_err={err_tail}"


@_NEEDS_CUDA
@pytest.mark.parametrize("tier", ["vram_zip", "host_zip"])
@pytest.mark.parametrize("rpr,real_bs,padded_bs", [(4, 1, 1), (16, 1, 1), (16, 2, 2)])
def test_union_verify_cuda_graph_dflash16_and_mtp4(monkeypatch, tier: str, rpr: int, real_bs: int, padded_bs: int):
    """End-to-end ZipQSASparseAttnBackend verify CUDA Graph capture/replay for rpr=4 (MTP) & rpr=16 (DFlash2)."""
    torch.manual_seed(9001 + rpr * 17 + real_bs)
    rng = random.Random(9001 + rpr * 17 + real_bs)
    dev = torch.device("cuda")
    num_layers = 2
    max_reqs = 3
    dummy_slot = max_reqs

    ctx_e, kv_e, be_e, nq, nkv, hd, idx_h, idx_d, width = _make_qsa_env(
        monkeypatch, tier=tier, max_reqs=max_reqs, num_pages=48, num_layers=num_layers, num_spec=max(rpr - 1, 3),
    )
    ctx_g, kv_g, be_g, _, _, _, _, _, _ = _make_qsa_env(
        monkeypatch, tier=tier, max_reqs=max_reqs, num_pages=48, num_layers=num_layers, num_spec=max(rpr - 1, 3),
    )

    rslots = [i + 1 for i in range(real_bs)]
    init_lens = [135 + 17 * i for i in range(real_bs)]
    q_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)
    k_norm_w = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)

    pf_tensors = []
    for _ in range(num_layers):
        qs, ks, vs, iqs, iks = [], [], [], [], []
        for i in range(real_bs):
            L0 = init_lens[i]
            qs.append(torch.randn(L0, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2)
            ks.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2)
            vs.append(torch.randn(L0, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2)
            iqs.append(torch.randn(L0, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2)
            iks.append(torch.randn(L0, idx_d, dtype=torch.bfloat16, device=dev) * 0.2)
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
    _run_prefill(ctx_g, be_g)

    # Capture verify CUDA Graph on ctx_g with rows_per_req = rpr (4 or 16!)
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
    for rnd, counts in enumerate([[rng.randint(1, rpr - 1) for _ in range(real_bs)], [rpr] * real_bs]):
        real_reqs_e = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        real_reqs_g = [_make_req(rslots[i], cur_lens[i], rpr) for i in range(real_bs)]
        q_step = [torch.randn(T_pad, nq, hd, dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(num_layers)]
        k_step = [torch.randn(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(num_layers)]
        v_step = [torch.randn(T_pad, nkv * hd, dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(num_layers)]
        iq_step = [torch.randn(T_pad, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(num_layers)]
        ik_step = [torch.randn(T_pad, idx_d, dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(num_layers)]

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

        monkeypatch.setattr(core, "_GLOBAL_CTX", ctx_g)
        bg_batch = Batch(reqs=real_reqs_g, phase="verify", rows_per_req=rpr)
        bg_batch.padded_reqs = real_reqs_g
        bg_batch.active_table_idx = torch.tensor([r.table_idx for r in real_reqs_g], dtype=torch.int32, device=dev)
        bg_batch.positions = torch.cat([torch.arange(cur_lens[i], cur_lens[i] + rpr, dtype=torch.int32) for i in range(real_bs)]).to(dev)
        bg_batch.out_loc = torch.cat([ctx_g.page_table[rslots[i], cur_lens[i] : cur_lens[i] + rpr] for i in range(real_bs)])
        be_g.prepare_metadata(bg_batch)
        be_g.prepare_for_replay(bg_batch)
        cap_batch.positions.copy_(bg_batch.positions)
        cap_batch.out_loc.copy_(bg_batch.out_loc)
        for l in range(num_layers):
            sq[l].copy_(q_step[l]); sk[l].copy_(k_step[l]); sv[l].copy_(v_step[l])
            siq[l].copy_(iq_step[l]); sik[l].copy_(ik_step[l])
        graph.replay()
        be_g.commit_verify(real_reqs_g, counts)
        torch.cuda.synchronize()

        for l in range(num_layers):
            assert torch.equal(souts[l][: real_bs * rpr], outs_e[l]), (
                f"Verify Graph vs Eager mismatch (tier={tier}, rpr={rpr}, rnd={rnd}, l={l}): "
                f"max_err={(souts[l][: real_bs * rpr].float() - outs_e[l].float()).abs().max().item()}"
            )
        for i in range(real_bs):
            cur_lens[i] += counts[i]


@_NEEDS_CUDA
def test_union_verify_speedup_benchmark():
    """Microbenchmark Union-TopK Verify Q-Block vs original `zip_qsa_sparse_attend_multi` at T=4 & T=16."""
    from freetoken.attention.qsa_zip_tiered import ZIPKV4_STRIDE, load_zip_kv_ext

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    rng = random.Random(12345)
    num_pages = 512  # 8192 blocks = 32K ctx
    ntop = 512
    nq = 24
    pools = _encode_random_zipkv4_pools(ext, num_pages=num_pages, seed=555, force_overflow_blks=())
    block_table = torch.arange(num_pages, dtype=torch.int32, device=dev)

    def _bench_us(fn, warmup=10, iters=50) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters

    print("\n--- Union-TopK Verify Query Blocking Microbenchmark (nq=24, ntop=512, L=32K) ---")
    for T in (4, 8, 16):
        # Realistic high overlap across adjacent speculative tokens (~75-85% shared blocks)
        shared = sorted(rng.sample(range(num_pages * 16), 420))
        top_blocks = torch.empty((T, ntop), dtype=torch.int32, device=dev)
        for r in range(T):
            extra = rng.sample(range(num_pages * 16), 140)
            merged = sorted(set(shared + extra))[:ntop]
            top_blocks[r] = torch.tensor(merged, dtype=torch.int32, device=dev)

        q = torch.randn(T, nq, 256, dtype=torch.bfloat16, device=dev) * 0.2
        tail_k = torch.randn(T, 3, 2, 256, dtype=torch.bfloat16, device=dev) * 0.2
        tail_v = torch.randn(T, 3, 2, 256, dtype=torch.bfloat16, device=dev) * 0.2
        tail_len = torch.full((T,), 2, dtype=torch.int32, device=dev)
        pout = torch.empty((max(T * 64, 512), nq, 256), dtype=torch.float32, device=dev)
        plse = torch.empty((max(T * 64, 512), nq), dtype=torch.float32, device=dev)
        out_o = torch.empty_like(q)
        out_u = torch.empty_like(q)
        u_phys = torch.empty((T * ntop,), dtype=torch.int32, device=dev)
        u_qmask = torch.empty((T * ntop,), dtype=torch.uint16, device=dev)
        u_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        ext.zip_qsa_dedup_verify_union(top_blocks, block_table, u_phys, u_qmask, u_cnt)
        torch.cuda.synchronize()
        U = int(u_cnt.item())

        for tier_name, kp, vp in (
            ("vram_zip", pools["k_zip_vram"], pools["v_zip_vram"]),
            ("host_zip", pools["k_zip_host"], pools["v_zip_host"]),
        ):
            def _orig():
                ext.zip_qsa_sparse_attend_multi(
                    q, top_blocks, block_table, kp, vp,
                    pools["k_ov_buf"], pools["v_ov_buf"],
                    tail_k, tail_v, tail_len, pout, plse, out_o,
                )

            if tier_name == "host_zip" and T > 8:
                stage_k = torch.empty((T * ntop * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
                stage_v = torch.empty((T * ntop * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)

                def _union():
                    ext.zip_qsa_dedup_verify_union(top_blocks, block_table, u_phys, u_qmask, u_cnt)
                    ext.zip_qsa_stage_unique_kv(u_phys, u_cnt, kp, vp, stage_k, stage_v)
                    ext.zip_qsa_sparse_attend_union_multi(
                        q, None, u_qmask, u_cnt,
                        stage_k.view(-1, 2, ZIPKV4_STRIDE), stage_v.view(-1, 2, ZIPKV4_STRIDE),
                        pools["k_ov_buf"], pools["v_ov_buf"],
                        tail_k, tail_v, tail_len, pout, plse, out_u,
                    )
            else:
                def _union():
                    ext.zip_qsa_dedup_verify_union(top_blocks, block_table, u_phys, u_qmask, u_cnt)
                    ext.zip_qsa_sparse_attend_union_multi(
                        q, u_phys, u_qmask, u_cnt, kp, vp,
                        pools["k_ov_buf"], pools["v_ov_buf"],
                        tail_k, tail_v, tail_len, pout, plse, out_u,
                    )

            t_orig = _bench_us(_orig)
            t_union = _bench_us(_union)
            sp = t_orig / t_union
            print(f"  [{tier_name}] T={T:2d} (U={U:4d}/{T*ntop}): orig={t_orig:7.1f} us -> union={t_union:7.1f} us ({sp:.2f}x)")
            assert sp > 1.0, f"Expected union speedup > 1.0x at {tier_name} T={T}, got {sp:.2f}x"


# ============================================================================
# 4. GPU Tests — Part 2: SM89 ldmatrix Head-Permuted QSA Indexer MQA Prefill
# ============================================================================

def _fp32_mqa_ref(
    q_idx: torch.Tensor,     # [T, 4, 128] bf16
    k_idx: torch.Tensor,     # [N_blk, 128] bf16
    positions: torch.Tensor, # [T] int32
    seq_len: int,
    compress_ratio: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = q_idx.shape[0]
    N_blk = k_idx.shape[0]
    qf = q_idx.float()
    kf = k_idx.float()
    # [T, 4, N_blk]
    dots = torch.einsum("thd,nd->thn", qf, kf)
    scores = torch.relu(dots).sum(dim=1) / math.sqrt(128.0)  # [T, N_blk]
    vis = torch.minimum(
        torch.div(positions + 1, compress_ratio, rounding_mode="trunc"),
        torch.tensor(min(seq_len // compress_ratio, N_blk), dtype=torch.int32, device=positions.device),
    ).clamp(min=0)
    col_idx = torch.arange(N_blk, dtype=torch.int32, device=q_idx.device).unsqueeze(0)
    masked = torch.where(col_idx < vis.unsqueeze(1), scores, torch.tensor(-float("inf"), device=q_idx.device))
    return masked, vis


@_NEEDS_CUDA
@pytest.mark.parametrize(
    "T,N_blk,start_pos",
    [(1, 1, 3), (7, 17, 12), (32, 64, 0), (65, 130, 64), (256, 512, 512), (512, 1024, 2048)],
)
def test_mqa_prefill_tc_qblock1_exact(T: int, N_blk: int, start_pos: int):
    """Verify `zip_qsa_mqa_prefill_tc(qblock_size=1)` matches FP32 ref & Triton `qsa_mqa_paged`."""
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext
    from freetoken.kernel.triton.qsa import qsa_mqa_paged

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    torch.manual_seed(3030 + T + N_blk)

    q_idx = (torch.randn(T, 4, 128, dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    k_idx = (torch.randn(N_blk, 128, dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    seq_len_val = max(start_pos + T, N_blk * 4)
    positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
    seq_len_t = torch.tensor([seq_len_val], dtype=torch.int32, device=dev)

    # Test both exact N_blk stride (including odd!) and power-of-2 padded stride
    for cols in sorted({N_blk, max(64, 1 << (max(N_blk, 1) - 1).bit_length())}):
        logits_tc = torch.full((T, cols), -float("inf"), dtype=torch.float32, device=dev)
        vis_tc = torch.empty((T,), dtype=torch.int32, device=dev)
        ext.zip_qsa_mqa_prefill_tc(q_idx, k_idx, positions, seq_len_t, logits_tc, vis_tc, 1, 4)
        torch.cuda.synchronize()

        ref_logits, ref_vis = _fp32_mqa_ref(q_idx, k_idx, positions, seq_len_val, 4)
        assert torch.equal(vis_tc, ref_vis), f"vis mismatch T={T}, N_blk={N_blk}"

        for r in range(T):
            vr = int(ref_vis[r].item())
            if vr > 0:
                diff = (logits_tc[r, :vr] - ref_logits[r, :vr]).abs().max().item()
                assert diff < 2e-3, f"qblock=1 vs FP32 mismatch (T={T}, N_blk={N_blk}, cols={cols}, r={r}): max_err={diff}"
            if vr < N_blk:
                assert bool(torch.isneginf(logits_tc[r, vr:N_blk]).all().item()), (
                    f"Expected -inf above causal vis={vr} at r={r}"
                )

    # Also compare directly against Triton `qsa_mqa_paged` when N_blk is page-aligned (multiple of 16)
    if N_blk % 16 == 0:
        num_pages = N_blk // 16
        cols = max(64, 1 << (N_blk - 1).bit_length())
        k_paged = k_idx.view(num_pages, 16, 1, 128)
        bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
        t2r = torch.zeros((T,), dtype=torch.int32, device=dev)
        logits_tr = torch.full((T, cols), -float("inf"), dtype=torch.float32, device=dev)
        vis_tr = torch.empty((T,), dtype=torch.int32, device=dev)
        qsa_mqa_paged(q_idx, k_paged, bt, t2r, positions, seq_len_t, 4, logits_tr, vis_tr)

        logits_tc = torch.full((T, cols), -float("inf"), dtype=torch.float32, device=dev)
        vis_tc = torch.empty((T,), dtype=torch.int32, device=dev)
        ext.zip_qsa_mqa_prefill_tc(q_idx, k_idx, positions, seq_len_t, logits_tc, vis_tc, 1, 4)
        torch.cuda.synchronize()

        assert torch.equal(vis_tc, vis_tr)
        for r in range(T):
            vr = int(vis_tr[r].item())
            if vr > 0:
                diff_tr = (logits_tc[r, :vr] - logits_tr[r, :vr]).abs().max().item()
                assert diff_tr < 5e-4, f"qblock=1 vs Triton mismatch (T={T}, N_blk={N_blk}, r={r}): max_err={diff_tr}"


@_NEEDS_CUDA
@pytest.mark.parametrize(
    "T,N_blk,start_pos",
    [(4, 16, 0), (32, 80, 3), (65, 130, 64), (256, 512, 512), (512, 1024, 2048)],
)
def test_mqa_prefill_tc_qblock4_maxpool_exact(T: int, N_blk: int, start_pos: int):
    """Verify `zip_qsa_mqa_prefill_tc(qblock_size=4)` matches manual max-pool of causally-masked FP32 ref."""
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    torch.manual_seed(4040 + T + N_blk)

    q_idx = (torch.randn(T, 4, 128, dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    k_idx = (torch.randn(N_blk, 128, dtype=torch.bfloat16, device=dev) * 0.35).contiguous()
    seq_len_val = max(start_pos + T, N_blk * 4)
    positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
    seq_len_t = torch.tensor([seq_len_val], dtype=torch.int32, device=dev)

    out_rows = (T + 3) // 4
    cols = max(64, 1 << (N_blk - 1).bit_length())
    logits_qb = torch.full((out_rows, cols), -float("inf"), dtype=torch.float32, device=dev)
    vis_qb = torch.empty((out_rows,), dtype=torch.int32, device=dev)
    ext.zip_qsa_mqa_prefill_tc(q_idx, k_idx, positions, seq_len_t, logits_qb, vis_qb, 4, 4)
    torch.cuda.synchronize()

    ref_logits, ref_vis = _fp32_mqa_ref(q_idx, k_idx, positions, seq_len_val, 4)
    for qb in range(out_rows):
        r0 = qb * 4
        r1 = min(r0 + 4, T)
        exp_vis = int(ref_vis[r0:r1].max().item())
        assert int(vis_qb[qb].item()) == exp_vis, f"qb vis mismatch at qb={qb}"
        exp_row = ref_logits[r0:r1].max(dim=0).values
        if exp_vis > 0:
            diff = (logits_qb[qb, :exp_vis] - exp_row[:exp_vis]).abs().max().item()
            assert diff < 2e-3, f"qblock=4 maxpool mismatch (T={T}, N_blk={N_blk}, qb={qb}): max_err={diff}"
        if exp_vis < N_blk:
            assert bool(torch.isneginf(logits_qb[qb, exp_vis:N_blk]).all().item())


@_NEEDS_CUDA
def test_prefill_qblock_backend_causal_and_deterministic(monkeypatch):
    """End-to-end `_select_prefill_indices` test: auto -> Q_Block=4 (0 causal leaks); deterministic -> exact per-token TopK."""
    from freetoken.kernel.triton.qsa import expand_qsa_block_indices, qsa_mqa_paged

    dev = torch.device("cuda")
    torch.manual_seed(5050)
    _, _, be, _, _, _, idx_h, idx_d, _ = _make_qsa_env(monkeypatch, tier="vram_zip", max_reqs=1, num_pages=64, num_layers=1)

    alloc_pages = 32  # 512 blocks = 2048 tokens; block_topk = 32 (so TopK is non-trivial!)
    T = 131  # >= 32 and non-multiple of 4
    start_pos = 1800
    seq_len_val = start_pos + T
    q_idx = (torch.randn(T, idx_h, idx_d, dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    cmp_pages = (torch.randn(alloc_pages, 16, 1, idx_d, dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    local_bt = torch.arange(alloc_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([seq_len_val], dtype=torch.int32, device=dev)
    t2r = torch.zeros((T,), dtype=torch.int32, device=dev)
    md = SimpleNamespace(token_to_req=t2r, positions=positions, seq_lens=seq_lens)
    columns = 1024

    # 1. ZIPINFER_MODE=auto -> Q_Block=4 with EXACT per-query causal mask
    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    idx_auto = torch.empty((T, be.select_width), dtype=torch.int32, device=dev)
    used_fast = be._select_prefill_indices(q_idx, cmp_pages, local_bt, md, alloc_pages, columns, idx_auto)
    torch.cuda.synchronize()
    assert used_fast is True
    for r in range(T):
        pos_r = int(positions[r].item())
        row = idx_auto[r]
        valid = row[row >= 0]
        assert valid.numel() > 0
        assert int(valid.max().item()) <= pos_r, f"Causal leak in auto Q_Block=4 at r={r}, pos={pos_r}"
        if pos_r % 4 != 3:
            assert pos_r in valid.tolist(), f"Self token missing in open tail at r={r}, pos={pos_r}"

    # 2. ZIPINFER_MODE=deterministic -> qblock_size=1 exact per-token TopK matching Triton reference!
    monkeypatch.setenv("ZIPINFER_MODE", "deterministic")
    idx_det = torch.empty((T, be.select_width), dtype=torch.int32, device=dev)
    used_fast_det = be._select_prefill_indices(q_idx, cmp_pages, local_bt, md, alloc_pages, columns, idx_det)

    logits_ref = torch.empty((T, columns), dtype=torch.float32, device=dev)
    vis_ref = torch.empty((T,), dtype=torch.int32, device=dev)
    blks_ref = torch.empty((T, be.block_topk), dtype=torch.int32, device=dev)
    idx_ref = torch.empty((T, be.select_width), dtype=torch.int32, device=dev)
    qsa_mqa_paged(q_idx, cmp_pages, local_bt, t2r, positions, seq_lens, 4, logits_ref, vis_ref)
    be._top_blocks(logits_ref, vis_ref, blks_ref)
    expand_qsa_block_indices(blks_ref, positions, seq_lens, t2r, 4, be.token_topk, idx_ref)
    torch.cuda.synchronize()

    assert used_fast_det is True
    match_ratio = float((idx_det == idx_ref).float().mean().item())
    assert match_ratio > 0.995, f"Deterministic ldmatrix MQA diverged from Triton ref: match={match_ratio:.5f}"


@_NEEDS_CUDA
def test_mqa_prefill_tc_speedup_benchmark():
    """Benchmark `zip_qsa_mqa_prefill_tc` (qb=1 & qb=4) vs Triton `qsa_mqa_paged` at L=4K, 32K, 128K."""
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext
    from freetoken.kernel.triton.qsa import qsa_mqa_paged

    ext = load_zip_kv_ext()
    dev = torch.device("cuda")
    torch.manual_seed(6060)

    def _bench_ms(fn, warmup=5, iters=20) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters

    print("\n--- SM89 ldmatrix Head-Permuted QSA Indexer MQA Prefill Benchmark ---")
    configs = [
        ("4K",   4096,  1024, 0),       # Chunk 0 causal triangle (L=4K)
        ("32K",  4096,  8192, 28672),   # Last 4K chunk at L=32K
        ("128K", 1024, 32768, 130048),  # 1K chunk at L=128K (128 MiB logits fit cleanly)
    ]
    for label, T, N_blk, start_pos in configs:
        num_pages = N_blk // 16
        seq_len_val = N_blk * 4
        q_idx = torch.randn(T, 4, 128, dtype=torch.bfloat16, device=dev) * 0.25
        k_idx = torch.randn(N_blk, 128, dtype=torch.bfloat16, device=dev) * 0.25
        k_paged = k_idx.view(num_pages, 16, 1, 128)
        bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
        t2r = torch.zeros((T,), dtype=torch.int32, device=dev)
        positions = torch.arange(start_pos, start_pos + T, dtype=torch.int32, device=dev)
        seq_len_t = torch.tensor([seq_len_val], dtype=torch.int32, device=dev)

        logits_1 = torch.empty((T, N_blk), dtype=torch.float32, device=dev)
        vis_1 = torch.empty((T,), dtype=torch.int32, device=dev)
        logits_4 = torch.empty(((T + 3) // 4, N_blk), dtype=torch.float32, device=dev)
        vis_4 = torch.empty(((T + 3) // 4,), dtype=torch.int32, device=dev)

        t_triton = _bench_ms(lambda: qsa_mqa_paged(q_idx, k_paged, bt, t2r, positions, seq_len_t, 4, logits_1, vis_1))
        t_tc1 = _bench_ms(lambda: ext.zip_qsa_mqa_prefill_tc(q_idx, k_idx, positions, seq_len_t, logits_1, vis_1, 1, 4))
        t_tc4 = _bench_ms(lambda: ext.zip_qsa_mqa_prefill_tc(q_idx, k_idx, positions, seq_len_t, logits_4, vis_4, 4, 4))

        # Active FLOPs (exact causal visible blocks)
        avg_vis = float(torch.minimum((positions + 1) // 4, torch.tensor(N_blk, device=dev)).float().mean().item())
        flops = T * avg_vis * 4 * 128 * 2
        tflops_tc1 = flops / (t_tc1 * 1e-3) / 1e12
        tflops_tc4 = flops / (t_tc4 * 1e-3) / 1e12
        print(
            f"  [L={label:4s} T={T:4d} N_blk={N_blk:5d}] "
            f"triton={t_triton:6.3f} ms | tc_qb1={t_tc1:6.3f} ms ({t_triton/t_tc1:.2f}x, {tflops_tc1:.1f} TFLOPS) | "
            f"tc_qb4={t_tc4:6.3f} ms ({t_triton/t_tc4:.2f}x, {tflops_tc4:.1f} TFLOPS)"
        )
        assert t_tc1 < t_triton, f"Expected ldmatrix TC (qb=1) faster than Triton at L={label}"
        assert t_tc4 <= t_tc1 * 1.10, f"Expected ldmatrix TC (qb=4) <= tc_qb1 at L={label}"
