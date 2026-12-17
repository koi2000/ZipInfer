"""Zero-Overhead Pipelined Triton ZipScale-FP16 (330-TF HMMA.F16.F16) Grouped MoE Prefill.

Eliminates all index_select / index_add_ / atomicAdd overhead for compute-bound SuperBatch
BF16 ZipFloat MoE prefill (m_avg > 288, e.g. 16K+ tokens/layer):
  - Single moe_align_block_size across all experts
  - GateUp writes coalesced compact [EM_g, 2*I]
  - Fused CUDA SiLU(gate)*up -> power-of-2 ZipScale-FP16 quantizer
  - Down reads compact [EM_g, I] and scatters coalesced to [T*topk, H] (0 atomicAdd)
  - Final moe_sum_reduce_triton over topk -> deterministic BF16 [T, H]
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _zs_moe_f16_330t_gu_compact_kernel(
    a_ptr, ea_ptr, b_ptr, eb_ptr, c_compact_ptr,
    sorted_token_ids_ptr, expert_ids_ptr,
    N, K, EM_g, num_valid_tokens, e0_offset,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_ebe, stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr, K_CHUNK_STEPS: tl.constexpr, top_k: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM_g, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_local = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_local).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_row = offs_token // top_k
    a_ptrs = a_ptr + (a_row[:, None] * stride_am + offs_k[None, :] * stride_ak)
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64) - e0_offset
    b_ptrs = b_ptr + off_expert * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc32 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc16 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float16)
    num_k = tl.cdiv(K, BLOCK_SIZE_K)
    for k in range(0, num_k):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc16 = tl.dot(a, b, acc16, out_dtype=tl.float16)
        if ((k + 1) % K_CHUNK_STEPS == 0) or (k + 1 == num_k):
            acc32 += acc16.to(tl.float32)
            acc16 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float16)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    ea = tl.load(ea_ptr + a_row, mask=token_mask, other=0).to(tl.int32)
    eb = tl.load(eb_ptr + off_expert * stride_ebe + offs_bn).to(tl.int32)
    scale = ((ea[:, None] + eb[None, :] + 127) << 23).to(tl.float32, bitcast=True)
    acc32 = acc32 * scale
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_compact_ptr + stride_cm * offs_local[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc32.to(tl.bfloat16), mask=(offs_local[:, None] < EM_g) & (offs_cn[None, :] < N))


@triton.jit
def _zs_moe_f16_330t_dn_from_compact_kernel(
    m_compact_ptr, em_compact_ptr, b_ptr, eb_ptr, c_out_ptr,
    topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr,
    N, K, EM_g, num_valid_tokens, e0_offset,
    stride_mm, stride_mk,
    stride_be, stride_bk, stride_bn,
    stride_ebe, stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr, K_CHUNK_STEPS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM_g, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_local = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_local).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = m_compact_ptr + (offs_local[:, None] * stride_mm + offs_k[None, :] * stride_mk)
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64) - e0_offset
    b_ptrs = b_ptr + off_expert * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc32 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc16 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float16)
    num_k = tl.cdiv(K, BLOCK_SIZE_K)
    for k in range(0, num_k):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc16 = tl.dot(a, b, acc16, out_dtype=tl.float16)
        if ((k + 1) % K_CHUNK_STEPS == 0) or (k + 1 == num_k):
            acc32 += acc16.to(tl.float32)
            acc16 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float16)
        a_ptrs += BLOCK_SIZE_K * stride_mk
        b_ptrs += BLOCK_SIZE_K * stride_bk

    ea = tl.load(em_compact_ptr + offs_local, mask=token_mask, other=0).to(tl.int32)
    eb = tl.load(eb_ptr + off_expert * stride_ebe + offs_bn).to(tl.int32)
    scale = ((ea[:, None] + eb[None, :] + 127) << 23).to(tl.float32, bitcast=True)
    mw = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
    acc32 = acc32 * scale * mw[:, None]
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_out_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc32.to(tl.bfloat16), mask=token_mask[:, None] & (offs_cn[None, :] < N))


def run_zero_overhead_zipscale_triton_moe(
    zs,
    cache,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gu_blobs: torch.Tensor,
    dn_blobs: torch.Tensor,
    num_experts: int,
    is_q36: bool,
    batch_experts: int = 32,
) -> torch.Tensor:
    """Pipelined 330-TF ZipScale-FP16 Grouped MoE (ZERO index_select / atomicAdd)."""
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.moe.fused import moe_align_block_size

    dev = hidden_states.device
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    I_dim = 512 if is_q36 else 640
    N_gu = 2 * I_dim
    topk = int(topk_ids.shape[1])
    num_valid = T * topk
    bm, bn, bk = 64, 128, 64

    X_f16, e_X = zs.quantize_x(hidden_states.contiguous())
    sorted_ids, expert_ids, ntpp = moe_align_block_size(topk_ids, bm, num_experts)
    n_active_blks = int(ntpp.item()) // bm
    if n_active_blks <= 0:
        return torch.zeros_like(hidden_states)

    act_eids = expert_ids[:n_active_blks]
    be = max(1, min(int(batch_experts), num_experts))
    edges = list(range(0, num_experts, be)) + [num_experts]
    edges_t = torch.tensor(edges, dtype=expert_ids.dtype, device=dev)
    blk_bounds = torch.searchsorted(act_eids, edges_t).cpu().tolist()
    groups = [
        (edges[i], edges[i + 1], blk_bounds[i], blk_bounds[i + 1])
        for i in range(len(edges) - 1)
        if blk_bounds[i + 1] > blk_bounds[i]
    ]
    if not groups:
        return torch.zeros_like(hidden_states)

    max_em = max((b1 - b0) * bm for _, _, b0, b1 in groups)
    gu_c = torch.empty((max_em, N_gu), dtype=torch.bfloat16, device=dev)
    M_f16 = torch.empty((max_em, I_dim), dtype=torch.float16, device=dev)
    e_M = torch.empty((max_em,), dtype=torch.int8, device=dev)
    dn_out = torch.empty((T, topk, H), dtype=torch.bfloat16, device=dev)
    dn_flat = dn_out.view(num_valid, H)
    tw_flat = topk_weights.reshape(-1).float().contiguous()

    sc2 = getattr(cache, "_zipscale_triton_moe_sc", None)
    if sc2 is None:
        sc2 = {"dec_stream": torch.cuda.Stream(device=dev)}
        cache._zipscale_triton_moe_sc = sc2
    dec_stream = sc2["dec_stream"]
    main_stream = torch.cuda.current_stream(dev)
    single_stream = bool(getattr(cache, "_green_prefill_single_stream", False))
    nbuf = 1 if (single_stream or len(groups) <= 1) else 2

    W_gu = [torch.empty((be, N_gu, H), dtype=torch.float16, device=dev) for _ in range(nbuf)]
    e_gu = [torch.empty((be, N_gu), dtype=torch.int8, device=dev) for _ in range(nbuf)]
    W_dn = [torch.empty((be, H, I_dim), dtype=torch.float16, device=dev) for _ in range(nbuf)]
    e_dn = [torch.empty((be, H), dtype=torch.int8, device=dev) for _ in range(nbuf)]

    def _tc(bi: int, e0: int, e1: int) -> None:
        ne = e1 - e0
        zs.zf_blob_batch_to_zipscale_fp16_into(gu_blobs[e0:e1], W_gu[bi][:ne], e_gu[bi][:ne], N_gu, H, is_q36, True)
        zs.zf_blob_batch_to_zipscale_fp16_into(dn_blobs[e0:e1], W_dn[bi][:ne], e_dn[bi][:ne], H, I_dim, is_q36, False)

    def _run_group(bi: int, e0: int, e1: int, blk0: int, blk1: int) -> None:
        ne = e1 - e0
        n_mblks = blk1 - blk0
        EM_g = n_mblks * bm
        sids_g = sorted_ids[blk0 * bm : blk1 * bm]
        eids_g = expert_ids[blk0 : blk1]
        g1 = (n_mblks * triton.cdiv(N_gu, bn),)
        _zs_moe_f16_330t_gu_compact_kernel[g1](
            X_f16, e_X, W_gu[bi][:ne], e_gu[bi][:ne], gu_c[:EM_g],
            sids_g, eids_g, N_gu, H, EM_g, num_valid, e0,
            X_f16.stride(0), X_f16.stride(1),
            W_gu[bi].stride(0), W_gu[bi].stride(2), W_gu[bi].stride(1),
            e_gu[bi].stride(0), gu_c.stride(0), gu_c.stride(1),
            BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=8, K_CHUNK_STEPS=512 // bk, top_k=topk,
            num_warps=4, num_stages=3,
        )
        zs.fused_silu_mul_quant_into(gu_c[:EM_g], M_f16[:EM_g], e_M[:EM_g])
        g2 = (n_mblks * triton.cdiv(H, bn),)
        _zs_moe_f16_330t_dn_from_compact_kernel[g2](
            M_f16[:EM_g], e_M[:EM_g], W_dn[bi][:ne], e_dn[bi][:ne], dn_flat,
            tw_flat, sids_g, eids_g, H, I_dim, EM_g, num_valid, e0,
            M_f16.stride(0), M_f16.stride(1),
            W_dn[bi].stride(0), W_dn[bi].stride(2), W_dn[bi].stride(1),
            e_dn[bi].stride(0), dn_flat.stride(0), dn_flat.stride(1),
            BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=8, K_CHUNK_STEPS=512 // bk,
            num_warps=4, num_stages=3,
        )

    if nbuf == 1:
        for e0, e1, blk0, blk1 in groups:
            _tc(0, e0, e1)
            _run_group(0, e0, e1, blk0, blk1)
    else:
        for bi in range(2):
            W_gu[bi].record_stream(dec_stream)
            e_gu[bi].record_stream(dec_stream)
            W_dn[bi].record_stream(dec_stream)
            e_dn[bi].record_stream(dec_stream)
        dec_ready = [torch.cuda.Event(), torch.cuda.Event()]
        gemm_done = [torch.cuda.Event(), torch.cuda.Event()]
        st_ev = torch.cuda.Event()
        st_ev.record(main_stream)
        with torch.cuda.stream(dec_stream):
            dec_stream.wait_event(st_ev)
            _tc(0, groups[0][0], groups[0][1])
            dec_ready[0].record(dec_stream)
        for gi, (e0, e1, blk0, blk1) in enumerate(groups):
            cur, nxt = gi & 1, (gi & 1) ^ 1
            if gi + 1 < len(groups):
                with torch.cuda.stream(dec_stream):
                    if gi >= 1:
                        dec_stream.wait_event(gemm_done[nxt])
                    _tc(nxt, groups[gi + 1][0], groups[gi + 1][1])
                    dec_ready[nxt].record(dec_stream)
            main_stream.wait_event(dec_ready[cur])
            _run_group(cur, e0, e1, blk0, blk1)
            gemm_done[cur].record(main_stream)
        main_stream.wait_stream(dec_stream)

    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(dn_out, out)
    return out


__all__ = ["run_zero_overhead_zipscale_triton_moe"]
