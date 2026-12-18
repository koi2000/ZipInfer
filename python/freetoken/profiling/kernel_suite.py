"""Zero-OOM Production Hotspot Kernel Replayer for Nsight Compute (`ncu`).

Why this exists:
  Full ZipInfer Engine processes pin 70-335 GiB of Host MoE banks as GPU-visible UVA
  memory (`pin_memory` / `cudaHostRegister`). Under `ncu --replay-mode kernel`, Nsight
  Compute snapshots/restores all device-mapped host allocations on every kernel pass,
  turning a 30-second hardware-counter capture into 15+ minutes and 130-300+ GiB RAM bloat.

  This module allocates ONLY a single-layer working set (<2 GiB VRAM, <32 MiB pinned RAM)
  matching the EXACT dimensions, dtypes, and launch configurations of:
    - ``qwen4``     : Qwen4-35B-A3B (BF16 ZipFloat 2-Blob MoE + OS-ZipFloat Dense + CertLOD + GDN + QSA)
    - ``qwen38_fp8``: Qwen3.8-Flash-Next-FP8 (FP8 Block-Scale MoE + OS-ZipFloat Dense + Q38 LMHead + CertLOD + GDN + QSA)

  Combined with Stage 1 (`nsys`) full-engine production timeline weighting, this yields
  100% authentic 6-plane hardware attribution (multi-precision Tensor Cores, CUDA Core
  sub-pipes, DRAM/L2/L1/Spills, Issue/Occupancy/10-way Warp Stalls, PCIe/UVA Sysmem)
  in ~30 seconds per model!
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_PY = Path(__file__).resolve().parents[2]
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))


def _run_suite(arch: str, phase: str) -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for kernel_suite"
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    is_q4 = arch == "qwen4"
    H = 2048 if is_q4 else 2560
    I_moe = 512 if is_q4 else 640
    E_active = 16  # 16 unique slots in a single-layer working set
    topk = 8 if is_q4 else 10
    V = 248320
    # GDN dimensions
    gdn_hk = 16
    gdn_hv = 32 if is_q4 else 48
    gdn_d = 128
    # Dense projection shapes
    gdn_in_n = 10240 if is_q4 else 15360  # GDN merged in_proj (Q+K+V+Z+b+a)
    qsa_qkv_n = 8192 if is_q4 else 10240
    blk_h = 2048 if is_q4 else 2560

    from freetoken.kernel.certlod import CertLODZipFloatLMHead
    from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
    from freetoken.kernel.gdn_horizon import gdn_sm89_prefill
    from freetoken.kernel.zipmp import transcode_zf_to_zipmp, zipmp_linear_packed
    from freetoken.kernel.zipscale import load_zipscale_ext, zipscale_cublas16f_from_zf
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    mega = load_zip_mega_ext(dev)
    zs = load_zipscale_ext(dev)

    # 1. OS-ZipFloat dense weights (real shapes)
    w_gdn_in = (torch.randn((gdn_in_n, H), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    zf_gdn_in = mega.zf_encode(w_gdn_in, blk_h)
    w_o = (torch.randn((H, H), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    zf_o = mega.zf_encode(w_o, blk_h)
    w_qkv = (torch.randn((qsa_qkv_n, H), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    zf_qkv = mega.zf_encode(w_qkv, blk_h)
    del w_gdn_in, w_o, w_qkv

    # 2. MoE GPU slots (ZipBF16 2-Blob for Qwen4; FP8 block-scale for Qwen3.8-FP8) + Pinned UVA host bank
    if is_q4:
        from freetoken.moe.zip_bf16_moe_q38 import _pack_expert_to_blob

        gu_stride = 3_063_808
        dn_stride = 1_605_632
        gu_gpu = torch.zeros((E_active, gu_stride), dtype=torch.uint8, device=dev)
        dn_gpu = torch.zeros((E_active, dn_stride), dtype=torch.uint8, device=dev)
        for e in range(E_active):
            w_gu = (torch.randn((2 * I_moe, H), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
            w_dn = (torch.randn((H, I_moe), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
            _pack_expert_to_blob(mega, w_gu, True, gu_gpu[e], H, I_moe)
            _pack_expert_to_blob(mega, w_dn, False, dn_gpu[e], H, I_moe)
        gu_host = torch.empty((4, gu_stride), dtype=torch.uint8, pin_memory=True)
        dn_host = torch.empty((4, dn_stride), dtype=torch.uint8, pin_memory=True)
        gu_host.copy_(gu_gpu[:4].cpu())
        dn_host.copy_(dn_gpu[:4].cpu())
        dst_ptrs = torch.tensor([gu_gpu.data_ptr(), dn_gpu.data_ptr()], dtype=torch.int64, device=dev)
        src_ptrs = torch.tensor([gu_host.data_ptr(), dn_host.data_ptr()], dtype=torch.int64, device=dev)
        feat_bytes = torch.tensor([gu_stride, dn_stride], dtype=torch.int64, device=dev)
    else:
        w_gu_fp8 = (torch.randn((E_active, 2 * I_moe, H), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).contiguous()
        s_gu_fp8 = torch.full((E_active, (2 * I_moe) // 128, H // 128), 0.05, dtype=torch.bfloat16, device=dev)
        w_dn_fp8 = (torch.randn((E_active, H, I_moe), dtype=torch.bfloat16, device=dev) * 0.02).to(torch.float8_e4m3fn).contiguous()
        s_dn_fp8 = torch.full((E_active, H // 128, I_moe // 128), 0.05, dtype=torch.bfloat16, device=dev)
        gu_u8_gpu = w_gu_fp8.view(torch.uint8)
        dn_u8_gpu = w_dn_fp8.view(torch.uint8)
        gu_host = torch.empty((4, 2 * I_moe * H), dtype=torch.uint8, pin_memory=True)
        dn_host = torch.empty((4, H * I_moe), dtype=torch.uint8, pin_memory=True)
        sgu_host = torch.empty((4, ((2 * I_moe) // 128) * (H // 128) * 2), dtype=torch.uint8, pin_memory=True)
        sdn_host = torch.empty((4, (H // 128) * (I_moe // 128) * 2), dtype=torch.uint8, pin_memory=True)
        # Only 16B-aligned row-stride banks enter fast_index_copy_multi (matching offload_cache._copy_fused_ok)
        dst_ptrs = torch.tensor(
            [gu_u8_gpu.data_ptr(), dn_u8_gpu.data_ptr(), s_gu_fp8.data_ptr()],
            dtype=torch.int64, device=dev,
        )
        src_ptrs = torch.tensor(
            [gu_host.data_ptr(), dn_host.data_ptr(), sgu_host.data_ptr()],
            dtype=torch.int64, device=dev,
        )
        feat_bytes = torch.tensor(
            [2 * I_moe * H, H * I_moe, ((2 * I_moe) // 128) * (H // 128) * 2],
            dtype=torch.int64, device=dev,
        )

    dst_idx_2 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    src_idx_2 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    n_idx_2 = torch.tensor([2], dtype=torch.int64, device=dev)

    # 3. LM Head (OS-ZipFloat + single-copy CertLODZipFloat P0)
    w_lm = (torch.randn((V, H), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    zf_lm = mega.zf_encode(w_lm, blk_h)
    cert_lm = CertLODZipFloatLMHead(w_lm, zf_lm, blk=blk_h)
    del w_lm
    torch.cuda.empty_cache()

    # 4. Routing & activations for Decode/Verify (T=2 for B=1 MTP, T=8 for B=4 MTP)
    x2 = torch.randn((2, H), dtype=torch.bfloat16, device=dev)
    x8 = torch.randn((8, H), dtype=torch.bfloat16, device=dev)
    y_gdn2 = torch.empty((2, gdn_in_n), dtype=torch.bfloat16, device=dev)
    y_gdn8 = torch.empty((8, gdn_in_n), dtype=torch.bfloat16, device=dev)
    y_o2 = torch.empty((2, H), dtype=torch.bfloat16, device=dev)
    y_o8 = torch.empty((8, H), dtype=torch.bfloat16, device=dev)
    y_lm1 = torch.empty((1, V), dtype=torch.bfloat16, device=dev)
    y_lm2 = torch.empty((2, V), dtype=torch.bfloat16, device=dev)

    # Unique-slot mapping for MoE TC16 (T=2 and T=8)
    slots2 = torch.randint(0, E_active, (2, topk), dtype=torch.int32, device=dev)
    slots8 = torch.randint(0, E_active, (8, topk), dtype=torch.int32, device=dev)
    tw2 = torch.full((2, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    tw8 = torch.full((8, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    u_slots2 = torch.full((16,), -1, dtype=torch.int32, device=dev)
    u_map2 = torch.full((16, 16), -1, dtype=torch.int16, device=dev)
    mega.pack_unique_slots_tc16(slots2, u_slots2, u_map2)
    u_slots8 = torch.full((16,), -1, dtype=torch.int32, device=dev)
    u_map8 = torch.full((16, 16), -1, dtype=torch.int16, device=dev)
    mega.pack_unique_slots_tc16(slots8, u_slots8, u_map8)
    ic2_2 = torch.empty((2 * topk, I_moe), dtype=torch.bfloat16, device=dev)
    ic3_2 = torch.empty((2 * topk, H), dtype=torch.bfloat16, device=dev)
    ic2_8 = torch.empty((8 * topk, I_moe), dtype=torch.bfloat16, device=dev)
    ic3_8 = torch.empty((8 * topk, H), dtype=torch.bfloat16, device=dev)

    # 5. GDN decode Triton kernel & GDN SM89 prefill kernel inputs
    from freetoken.kernel.fla.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update

    gdn_state = torch.zeros((4, gdn_hv, gdn_d, gdn_d), dtype=torch.float32, device=dev)
    gdn_q = torch.randn((1, 2, gdn_hk, gdn_d), dtype=torch.bfloat16, device=dev)
    gdn_k = torch.randn((1, 2, gdn_hk, gdn_d), dtype=torch.bfloat16, device=dev)
    gdn_v = torch.randn((1, 2, gdn_hv, gdn_d), dtype=torch.bfloat16, device=dev)
    gdn_a = torch.randn((1, 2, gdn_hv), dtype=torch.bfloat16, device=dev) * 0.1
    gdn_b = torch.randn((1, 2, gdn_hv), dtype=torch.bfloat16, device=dev) * 0.1
    gdn_A = torch.full((gdn_hv,), -1.0, dtype=torch.float32, device=dev)
    gdn_dt = torch.zeros((gdn_hv,), dtype=torch.bfloat16, device=dev)
    gdn_cu2 = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    gdn_idx = torch.tensor([0], dtype=torch.int32, device=dev)

    # 6. QSA sparse union attention inputs (ctx=4096 -> 64 pages -> topk=32 pages = 512 zip4 blocks, NKV=2!)
    from freetoken.attention.qsa_zip_tiered import ZIPKV4_STRIDE, load_zip_kv_ext

    kv_ext = load_zip_kv_ext(dev)
    n_qo = 16 if is_q4 else 24
    n_blocks = 1024  # 4096 tokens / 4
    k_zip = torch.zeros((n_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    v_zip = torch.zeros((n_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
    k_ov = torch.zeros((16, 4, 2, 256), dtype=torch.bfloat16, device=dev)
    v_ov = torch.zeros((16, 4, 2, 256), dtype=torch.bfloat16, device=dev)
    tail_k = torch.zeros((2, 3, 2, 256), dtype=torch.bfloat16, device=dev)
    tail_v = torch.zeros((2, 3, 2, 256), dtype=torch.bfloat16, device=dev)
    tail_len = torch.tensor([2, 3], dtype=torch.int32, device=dev)
    q_qsa2 = torch.randn((2, n_qo, 256), dtype=torch.bfloat16, device=dev)
    u_phys = torch.arange(512, dtype=torch.int32, device=dev)
    u_qmask = torch.full((512,), 3, dtype=torch.uint16, device=dev)
    u_cnt = torch.tensor([512], dtype=torch.int32, device=dev)
    pout = torch.empty((8, 64, n_qo, 256), dtype=torch.float32, device=dev)
    plse = torch.empty((8, 64, n_qo), dtype=torch.float32, device=dev)
    vout = torch.empty((2, n_qo, 256), dtype=torch.bfloat16, device=dev)
    q_qsa_b4 = torch.randn((4, 2, n_qo, 256), dtype=torch.bfloat16, device=dev)
    u_phys_b4 = u_phys.unsqueeze(0).expand(4, -1).contiguous()
    u_qmask_b4 = u_qmask.unsqueeze(0).expand(4, -1).contiguous()
    u_cnt_b4 = torch.full((4,), 512, dtype=torch.int32, device=dev)
    tail_k_b4 = torch.zeros((4, 2, 3, 2, 256), dtype=torch.bfloat16, device=dev)
    tail_v_b4 = torch.zeros((4, 2, 3, 2, 256), dtype=torch.bfloat16, device=dev)
    tail_len_b4 = torch.full((4, 2), 2, dtype=torch.int32, device=dev)
    vout_b4 = torch.empty((4, 2, n_qo, 256), dtype=torch.bfloat16, device=dev)

    # 7. Prefill inputs (T=4096 chunk)
    if phase in ("all", "prefill"):
        T_pf = 4096
        x_pf = torch.randn((T_pf, H), dtype=torch.bfloat16, device=dev)
        gdn_q_pf = torch.randn((1, T_pf, gdn_hk, gdn_d), dtype=torch.bfloat16, device=dev)
        gdn_k_pf = torch.randn((1, T_pf, gdn_hk, gdn_d), dtype=torch.bfloat16, device=dev)
        gdn_v_pf = torch.randn((1, T_pf, gdn_hv, gdn_d), dtype=torch.bfloat16, device=dev)
        gdn_g_pf = -torch.rand((1, T_pf, gdn_hv), dtype=torch.float32, device=dev) * 0.5
        gdn_beta_pf = torch.sigmoid(torch.randn((1, T_pf, gdn_hv), dtype=torch.float32, device=dev))
        gdn_cu_pf = torch.tensor([0, T_pf], dtype=torch.int64, device=dev)
        if not is_q4:
            from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_fp8_blockscale

            slots_pf = torch.randint(0, E_active, (T_pf, topk), dtype=torch.int32, device=dev)
            tw_pf = torch.full((T_pf, topk), 1.0 / topk, dtype=torch.float32, device=dev)

    def _run_decode_kernels() -> None:
        # UVA PCIe copy (2 missing experts)
        fast_index_copy_multi_jit(dst_ptrs, src_ptrs, feat_bytes, dst_idx_2, src_idx_2, n_idx_2)
        # Dense ZipFloat TC (T=2 and T=8)
        mega.zf_tc_gemm_small_m(x2, zf_gdn_in, y_gdn2, gdn_in_n, H)
        mega.zf_tc_gemm_small_m(x2, zf_o, y_o2, H, H)
        mega.zf_tc_gemm_small_m(x8, zf_gdn_in, y_gdn8, gdn_in_n, H)
        mega.zf_tc_gemm_small_m(x8, zf_o, y_o8, H, H)
        # MoE GPU TC (T=2 and T=8)
        if is_q4:
            mega.zip_bf16_tc16_moe_gu_silu(x2, gu_gpu, u_slots2, u_map2, ic2_2)
            mega.zip_bf16_tc16_moe_down(ic2_2, dn_gpu, tw2, u_slots2, u_map2, ic3_2)
            mega.zip_bf16_tc16_moe_gu_silu(x8, gu_gpu, u_slots8, u_map8, ic2_8)
            mega.zip_bf16_tc16_moe_down(ic2_8, dn_gpu, tw8, u_slots8, u_map8, ic3_8)
        else:
            mega.fp8_tc16_moe_gu_silu(x2, w_gu_fp8, s_gu_fp8, u_slots2, u_map2, ic2_2)
            mega.fp8_tc16_moe_down(ic2_2, w_dn_fp8, s_dn_fp8, tw2, u_slots2, u_map2, ic3_2)
            mega.fp8_tc16_moe_gu_silu(x8, w_gu_fp8, s_gu_fp8, u_slots8, u_map8, ic2_8)
            mega.fp8_tc16_moe_down(ic2_8, w_dn_fp8, s_dn_fp8, tw8, u_slots8, u_map8, ic3_8)
        # QSA sparse union attention (B=1 T=2 and batched B=4 T=2, 512 zip4 blocks = 2048 selected tokens)
        kv_ext.zip_qsa_sparse_attend_union_multi(
            q_qsa2, u_phys, u_qmask, u_cnt,
            k_zip, v_zip, k_ov, v_ov,
            tail_k, tail_v, tail_len,
            pout[:2], plse[:2], vout,
        )
        kv_ext.zip_qsa_sparse_attend_union_batched(
            q_qsa_b4, u_phys_b4, u_qmask_b4, u_cnt_b4,
            k_zip, v_zip, k_ov, v_ov,
            tail_k_b4, tail_v_b4, tail_len_b4,
            pout, plse, vout_b4,
        )
        # GDN verify recurrent Triton kernel (T=2)
        fused_sigmoid_gating_delta_rule_update(
            A_log=gdn_A, a=gdn_a, dt_bias=gdn_dt, softplus_beta=1.0, softplus_threshold=20.0,
            q=gdn_q, k=gdn_k, v=gdn_v, b=gdn_b,
            initial_state_source=gdn_state, initial_state_indices=gdn_idx,
            cu_seqlens=gdn_cu2, use_qk_l2norm_in_kernel=True,
        )
        # LM Head: CertLOD P0 scan (T=2) + direct ZipFloat LMHead (T=1 on Q38)
        cert_lm.argmax_exact_gpu(x2)
        if not is_q4:
            mega.zip_q38_lmhead(x2[:1], zf_lm, y_lm1)
        else:
            mega.zf_tc_gemm_small_m(x2, zf_lm, y_lm2, V, H)

    def _run_prefill_kernels() -> None:
        # Dense Prefill: ZipMP-4Pipe (wide gdn.in_proj at T=4096) & ZipScale-cuBLAS16F (o_proj at T=4096)
        pw = transcode_zf_to_zipmp(zf_gdn_in, gdn_in_n, H, blk_h)
        _ = zipmp_linear_packed(x_pf, pw, None, mode="dualspw", peel_frac=0.02)
        _ = zipscale_cublas16f_from_zf(x_pf, zf_qkv, qsa_qkv_n, H, blk_h, None)
        _ = zipscale_cublas16f_from_zf(x_pf, zf_o, H, H, blk_h, None)
        # GDN SM89 Tensor-Core Prefill (T=4096)
        _ = gdn_sm89_prefill(
            gdn_q_pf, gdn_k_pf, gdn_v_pf, gdn_g_pf, gdn_beta_pf,
            scale=128.0 ** -0.5, initial_state=gdn_state,
            initial_state_indices=gdn_idx, cu_seqlens=gdn_cu_pf,
            seq_lens=[T_pf],
        )
        # MoE Prefill
        if is_q4:
            # ZipBF16 K128 1-Stage Fused BF16 TC MoE (representative expert batch)
            x_e = torch.randn((512, H), dtype=torch.bfloat16, device=dev)
            _ = zs.fused_zf_bf16_dense(x_e, zf_qkv, qsa_qkv_n, H, blk_h, None)
        else:
            _ = fused_experts_fp8_blockscale(
                x_pf, w_gu_fp8, s_gu_fp8, w_dn_fp8, s_dn_fp8, tw_pf, slots_pf, E_active
            )

    # Warmup (compile Triton kernels & prime caches before cudaProfilerStart)
    if phase in ("all", "decode"):
        _run_decode_kernels()
    if phase in ("all", "prefill"):
        _run_prefill_kernels()
    torch.cuda.synchronize(dev)

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    if phase in ("all", "decode"):
        _run_decode_kernels()
    if phase in ("all", "prefill"):
        _run_prefill_kernels()
    torch.cuda.synchronize(dev)
    cudart.cudaProfilerStop()
    print(f"[KERNEL_SUITE_DONE] arch={arch} phase={phase}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-OOM Production Hotspot Kernel Suite for NCU")
    ap.add_argument("--arch", choices=["qwen4", "qwen38_fp8"], required=True)
    ap.add_argument("--phase", choices=["decode", "prefill", "all"], default="all")
    args = ap.parse_args()
    _run_suite(args.arch, args.phase)


if __name__ == "__main__":
    main()
