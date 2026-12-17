"""ZipPipe-Ring2 INT8 KV Ring Attention (Zero-Copy Direct-NHD + Fused GSK + Fused Hop-1 Merge + ZipPipe-SHM).

Eliminates ~9.8 ms/layer of redundant HBM traffic on 2x RTX 4090:
  - Reads strided Q, K, V [T_chunk, H, 128] directly (zero permute/contiguous from qkv.split!)
  - Overlaps 28 KB Global Smooth-K AllReduce behind quant_q_nhd
  - Fuses km_global subtraction into quant_kv_nhd_into, writing (k8, vt, sk, sv) DIRECTLY into ZipPipe-SHM buf0
  - Fuses Hop-1 FP32 online-softmax merge + direct NHD [T_chunk, H, 128] output inside attn_v3_fwd epilogue
  - Persistent pre-allocated scratch buffers (zero per-layer workspace allocations!)
"""
from __future__ import annotations

import math
import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_RING_MOD = None
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_attn_v3_ring.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "attn_v3_ring_cont_v1")
_SCRATCH_CACHE: dict[tuple, dict] = {}
_SINGLE_SCRATCH_CACHE: dict[tuple, dict] = {}
_RING_OP_REG = False
_DEFERRED_PREFETCH_CB = None


def set_post_shm_callback(cb):
    """Register callback invoked immediately after shm_ring.wait_exchange() (for PCIe TDM offload prefetch!)."""
    global _DEFERRED_PREFETCH_CB
    _DEFERRED_PREFETCH_CB = cb


def get_ring_v3_mod():
    global _RING_MOD
    if _RING_MOD is not None:
        return _RING_MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    maj, mino = torch.cuda.get_device_capability()
    sm = f"{maj}{mino}"
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    decls = [
        "#include <torch/extension.h>",
        "void ziptc_ring_fused_qnorm_rope_quant_q_nhd(torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions, double eps, torch::Tensor q8, torch::Tensor sq);",
        "void ziptc_ring_fused_knorm_rope_ksum_nhd(torch::Tensor k, torch::Tensor kw, torch::Tensor cos_sin, torch::Tensor positions, double eps, int64_t n_used, c10::optional<torch::Tensor> sum_out);",
        "void ziptc_ring_k_sum_nhd(torch::Tensor k, int64_t n_used, torch::Tensor sum_out);",
        "void ziptc_ring_quant_q_nhd_into(torch::Tensor q, int64_t bkq, torch::Tensor q8, torch::Tensor sq);",
        "void ziptc_ring_quant_kv_nhd_into(torch::Tensor k, torch::Tensor v, int64_t n_used, int64_t bkq, c10::optional<torch::Tensor> km_global, double sm_scale, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv);",
        "void ziptc_ring_attn_fwd_into(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t bkq, int64_t merge_mode);",
        "void ziptc_ring_attn_fwd_into_opt(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t bkq, int64_t merge_mode, double pv_skip_tau);",
        "std::vector<torch::Tensor> ziptc_ring_quant_q(torch::Tensor q, int64_t bkq);",
        "std::vector<torch::Tensor> ziptc_ring_quant_kv(torch::Tensor k, torch::Tensor v, int64_t bkq, bool smooth_k, double sm_scale, int64_t pad_len);",
        "std::vector<torch::Tensor> ziptc_ring_attn_fwd_lse(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv, int64_t Nkv, int64_t bkq, int64_t cfg);",
    ]
    with open(_CU_PATH) as fp:
        src = fp.read()
    _RING_MOD = load_inline(
        name=f"ziptc_attn_v3_ring_cont_v1_sm{sm}",
        cpp_sources="\n".join(decls),
        cuda_sources=src,
        functions=[
            "ziptc_ring_fused_qnorm_rope_quant_q_nhd",
            "ziptc_ring_fused_knorm_rope_ksum_nhd",
            "ziptc_ring_k_sum_nhd",
            "ziptc_ring_quant_q_nhd_into",
            "ziptc_ring_quant_kv_nhd_into",
            "ziptc_ring_attn_fwd_into",
            "ziptc_ring_attn_fwd_into_opt",
            "ziptc_ring_quant_q",
            "ziptc_ring_quant_kv",
            "ziptc_ring_attn_fwd_lse",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _RING_MOD


def _get_scratch(device: torch.device, H: int, T_chunk: int, bkq: int) -> dict:
    Np = ((T_chunk + 127) // 128) * 128
    NB = 128 // bkq
    key = (device.index if device.index is not None else 0, H, T_chunk, Np, bkq)
    sc = _SCRATCH_CACHE.get(key)
    if sc is not None:
        return sc

    # Pre-allocate persistent buffers for zero allocator churn
    q8 = torch.empty((1, H, T_chunk, 128), dtype=torch.int8, device=device)
    sq = torch.empty((1, H, T_chunk, NB), dtype=torch.float32, device=device)
    k_sum = torch.empty((H, 128), dtype=torch.float32, device=device)
    o0 = torch.empty((1, H, T_chunk, 128), dtype=torch.bfloat16, device=device)
    lse0 = torch.empty((1, H, T_chunk), dtype=torch.float32, device=device)

    # Flat packed ring buffers [buf0, buf1] with zero-copy tensor views inside!
    k8_b = H * Np * 128
    vt_b = H * (Np // 128) * 128 * 128
    sk_b = H * Np * NB * 4
    sv_b = H * (Np // 128) * 128 * 4
    pad_b = (16 - ((k8_b + vt_b) % 16)) % 16
    f_off = k8_b + vt_b + pad_b
    total_b = f_off + sk_b + sv_b

    bufs = [
        torch.empty((total_b,), dtype=torch.uint8, device=device),
        torch.empty((total_b,), dtype=torch.uint8, device=device),
    ]

    def make_views(buf: torch.Tensor):
        v_k8 = buf[:k8_b].view(torch.int8).view(1, H, Np, 128)
        v_vt = buf[k8_b : k8_b + vt_b].view(torch.int8).view(1, H, Np // 128, 128, 128)
        v_sk = buf[f_off : f_off + sk_b].view(torch.float32).view(1, H, Np, NB)
        v_sv = buf[f_off + sk_b : f_off + sk_b + sv_b].view(torch.float32).view(1, H, Np // 128, 128)
        return v_k8, v_sk, v_vt, v_sv

    views = [make_views(bufs[0]), make_views(bufs[1])]
    sc = {
        "Np": Np,
        "q8": q8,
        "sq": sq,
        "k_sum": k_sum,
        "o0": o0,
        "lse0": lse0,
        "bufs": bufs,
        "views": views,
    }
    # Keep cache small (clear older shapes if resolution changes)
    if len(_SCRATCH_CACHE) > 4:
        _SCRATCH_CACHE.clear()
    _SCRATCH_CACHE[key] = sc
    return sc


def _get_single_gpu_scratch(device: torch.device, H: int, T: int, bkq: int) -> dict:
    Np = ((T + 127) // 128) * 128
    NB = 128 // bkq
    key = (device.index if device.index is not None else 0, H, T, Np, bkq)
    sc = _SINGLE_SCRATCH_CACHE.get(key)
    if sc is not None:
        return sc
    q8 = torch.empty((1, H, T, 128), dtype=torch.int8, device=device)
    sq = torch.empty((1, H, T, NB), dtype=torch.float32, device=device)
    k_sum = torch.empty((H, 128), dtype=torch.float32, device=device)
    k8 = torch.empty((1, H, Np, 128), dtype=torch.int8, device=device)
    vt = torch.empty((1, H, Np // 128, 128, 128), dtype=torch.int8, device=device)
    sk = torch.empty((1, H, Np, NB), dtype=torch.float32, device=device)
    sv = torch.empty((1, H, Np // 128, 128), dtype=torch.float32, device=device)
    sc = {"Np": Np, "q8": q8, "sq": sq, "k_sum": k_sum, "k8": k8, "sk": sk, "vt": vt, "sv": sv}
    if len(_SINGLE_SCRATCH_CACHE) > 4:
        _SINGLE_SCRATCH_CACHE.clear()
    _SINGLE_SCRATCH_CACHE[key] = sc
    return sc


def single_gpu_attn_v3_nhd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bkq: int = 128,
    smooth_k: bool = True,
) -> torch.Tensor:
    """Self-contained zero-copy Direct-NHD single-GPU V3+++ Continuous-FP32 INT8 Attention.

    Accepts strided [T, H, 128] BF16 Q/K/V directly and returns contiguous [T, H, 128] BF16
    with zero permute/transpose copies and 50% lower scratch VRAM than 2-GPU ring buffers.
    """
    mod = get_ring_v3_mod()
    if q.stride(2) != 1:
        q = q.contiguous()
    if k.stride(2) != 1:
        k = k.contiguous()
    if v.stride(2) != 1:
        v = v.contiguous()
    T, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    sm_scale = 1.0 / math.sqrt(float(D))
    sc = _get_single_gpu_scratch(q.device, H, T, bkq)
    q8, sq, k_sum = sc["q8"], sc["sq"], sc["k_sum"]
    k8, sk, vt, sv = sc["k8"], sc["sk"], sc["vt"], sc["sv"]
    km_global = None
    if smooth_k and T > 0:
        mod.ziptc_ring_k_sum_nhd(k, T, k_sum)
        k_sum.mul_(1.0 / float(T))
        km_global = k_sum
    mod.ziptc_ring_quant_q_nhd_into(q, bkq, q8, sq)
    mod.ziptc_ring_quant_kv_nhd_into(k, v, T, bkq, km_global, sm_scale, k8, sk, vt, sv)
    out_nhd = torch.empty((T, H, D), dtype=torch.bfloat16, device=q.device)
    pv_tau_ln = float(os.environ.get("ZIPH3_V3_PV_SKIP_TAU", "0.0"))
    pv_tau = pv_tau_ln * 1.4426950408889634 if pv_tau_ln > 0.0 else 0.0
    mod.ziptc_ring_attn_fwd_into_opt(q8, sq, k8, sk, vt, sv, out_nhd, None, None, None, T, bkq, 2, pv_tau)
    return out_nhd


def ring_attn_v3_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    real_seq_len: int,
    ring_ws: int,
    bkq: int = 128,
    smooth_k: bool = True,
    use_shm_ring: bool = True,
    fused_qknorm_rope_args: tuple | None = None,
) -> torch.Tensor:
    """Zero-Copy Direct-NHD ZipPipe-Ring2 replacement for `_ring_attention_varlen`.

    Accepts strided `q, k, v` of shape `[T_chunk, H, 128]` (directly from `qkv.split`!)
    and returns contiguous `[T_chunk, H, 128]` (BF16).
    If `fused_qknorm_rope_args` is provided as `(qw, kw, cos_sin, positions, eps)`,
    fuses QK-Norm + 3D NeoX RoPE directly into `quant_q_nhd` and `k_sum_nhd` (-0.6 ms/layer!).
    """
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
    from ziph3_profiler import PROF

    mod = get_ring_v3_mod()
    ring_pg = get_sp_group().ring_group
    _, ring_rank = get_ring_ctx()
    if not torch.compiler.is_compiling():
        _p = PROF.active
    else:
        _p = False
    if _p:
        PROF.mark("ring_attn_s")

    # Fast Zero-Copy Direct-NHD path for 3D [T_chunk, H, 128] & ring_ws == 2
    if q.ndim == 3 and ring_ws == 2 and q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1:
        T_chunk, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        sm_scale = 1.0 / math.sqrt(float(D))
        sc = _get_scratch(q.device, H, T_chunk, bkq)
        q8, sq = sc["q8"], sc["sq"]
        k_sum, o0, lse0 = sc["k_sum"], sc["o0"], sc["lse0"]
        bufs, views = sc["bufs"], sc["views"]

        local_used = min(max(real_seq_len - ring_rank * T_chunk, 0), T_chunk)
        peer_rank = 1 - ring_rank
        remote_used = min(max(real_seq_len - peer_rank * T_chunk, 0), T_chunk)

        if _p:
            PROF.mark("attn_quant_q_s")

        # 1 & 2. Fused QK-Norm+RoPE+KSum+QuantQ (or standard Direct-NHD KSum+QuantQ),
        # overlapping 28 KB Global Smooth-K AllReduce behind Q processing!
        ar_work = None
        if fused_qknorm_rope_args is not None and bkq == 128:
            qw_n, kw_n, cos_sin, positions, eps_qk = fused_qknorm_rope_args
            ks_target = k_sum if (smooth_k and real_seq_len > 0) else None
            mod.ziptc_ring_fused_knorm_rope_ksum_nhd(k, kw_n, cos_sin, positions, float(eps_qk), local_used, ks_target)
            if ks_target is not None:
                ar_work = torch.distributed.all_reduce(k_sum, group=ring_pg, async_op=True)
            mod.ziptc_ring_fused_qnorm_rope_quant_q_nhd(q, qw_n, cos_sin, positions, float(eps_qk), q8, sq)
        else:
            if smooth_k and real_seq_len > 0:
                mod.ziptc_ring_k_sum_nhd(k, local_used, k_sum)
                ar_work = torch.distributed.all_reduce(k_sum, group=ring_pg, async_op=True)
            mod.ziptc_ring_quant_q_nhd_into(q, bkq, q8, sq)

        if _p:
            PROF.mark("attn_gsk_s")
        km_global = None
        if ar_work is not None:
            ar_work.wait()
            k_sum.mul_(1.0 / float(real_seq_len))
            km_global = k_sum

        # 3. Quantize strided K (fusing -km_global!) and strided V DIRECTLY into bufs[0]!
        if _p:
            PROF.mark("attn_quant_kv_s")
        k8_0, sk_0, vt_0, sv_0 = views[0]
        mod.ziptc_ring_quant_kv_nhd_into(k, v, local_used, bkq, km_global, sm_scale, k8_0, sk_0, vt_0, sv_0)

        if _p:
            PROF.mark("attn_pack_s")

        # 4. Kick off overlapped full-duplex ZipPipe-SHM DMA exchange (bufs[0] <-> bufs[1])
        shm_ring = None
        pending_ops = None
        if remote_used > 0 or local_used > 0:
            if use_shm_ring:
                from zippipe_shm import get_shm_ring
                slot_bytes = max(512 * 1024 * 1024, ((bufs[0].numel() + (16 << 20) - 1) // (16 << 20)) * (16 << 20))
                shm_ring = get_shm_ring(ring_pg, ring_rank, slot_bytes=slot_bytes, num_chunks=8)
                shm_ring.start_exchange(bufs[0], bufs[1])
            else:
                peer_global = torch.distributed.get_global_rank(ring_pg, peer_rank)
                pending_ops = torch.distributed.batch_isend_irecv([
                    torch.distributed.P2POp(torch.distributed.isend, bufs[0], peer_global, group=ring_pg),
                    torch.distributed.P2POp(torch.distributed.irecv, bufs[1], peer_global, group=ring_pg),
                ])

        out_nhd = torch.empty((T_chunk, H, D), dtype=torch.bfloat16, device=q.device)

        pv_tau_ln = float(os.environ.get("ZIPH3_V3_PV_SKIP_TAU", "0.0"))
        pv_tau = 0.0
        if pv_tau_ln > 0.0:
            min_step = int(os.environ.get("ZIPH3_V3_PV_SKIP_MIN_STEP", "0"))
            guard_first = int(os.environ.get("ZIPH3_V3_PV_SKIP_GUARD_FIRST", "0"))
            from ziph3_plugin import _STEP_STATE
            if _STEP_STATE["step_idx"] >= min_step and _STEP_STATE["layer_idx"] >= guard_first:
                # Kernel scores (s, m0, lse_floor) are scaled by log2(e); convert natural-log tau -> base-2!
                pv_tau = pv_tau_ln * 1.4426950408889634
        # 5. Hop 0: Attend to local KV chunk (overlapped with ZipPipe-SHM DMA!)
        if local_used > 0 and remote_used > 0:
            if _p:
                PROF.mark("attn_hop0_s")
            mod.ziptc_ring_attn_fwd_into_opt(q8, sq, k8_0, sk_0, vt_0, sv_0, o0, lse0, None, None, local_used, bkq, 0, pv_tau)
            if _p:
                PROF.mark("attn_hop0_e")

            # Wait for peer KV chunk (typically 0.001 ms — 100% hidden!)
            if _p:
                PROF.mark("attn_shm_wait_s")
            if shm_ring is not None:
                shm_ring.wait_exchange()
            elif pending_ops is not None:
                for op in pending_ops:
                    op.wait()
            # PCIe TDM: fire deferred offload H2D weight prefetch NOW (exclusive PCIe for next 45 ms!)
            if _DEFERRED_PREFETCH_CB is not None:
                _DEFERRED_PREFETCH_CB()

            # 6. Hop 1: Fused Online-Softmax Merge with (o0, lse0) + Direct NHD write into out_nhd!
            k8_1, sk_1, vt_1, sv_1 = views[1]
            if _p:
                PROF.mark("attn_hop1_s")
            mod.ziptc_ring_attn_fwd_into_opt(q8, sq, k8_1, sk_1, vt_1, sv_1, out_nhd, None, o0, lse0, remote_used, bkq, 1, pv_tau)
            if _p:
                PROF.mark("attn_hop1_e")
        else:
            # Edge case: only one chunk is non-empty
            if shm_ring is not None:
                shm_ring.wait_exchange()
            elif pending_ops is not None:
                for op in pending_ops:
                    op.wait()
            if _DEFERRED_PREFETCH_CB is not None:
                _DEFERRED_PREFETCH_CB()
            if local_used > 0:
                mod.ziptc_ring_attn_fwd_into_opt(q8, sq, k8_0, sk_0, vt_0, sv_0, out_nhd, None, None, None, local_used, bkq, 2, pv_tau)
            elif remote_used > 0:
                k8_1, sk_1, vt_1, sv_1 = views[1]
                mod.ziptc_ring_attn_fwd_into_opt(q8, sq, k8_1, sk_1, vt_1, sv_1, out_nhd, None, None, None, remote_used, bkq, 2, pv_tau)
            else:
                out_nhd.zero_()

        if _p:
            PROF.mark("ring_attn_e")
        return out_nhd

    # Fallback for general ring_ws != 2 or 4D tensors
    from sglang.multimodal_gen.runtime.layers.usp import _ring_merge_attention

    is_3d = (q.ndim == 3)
    q4 = q.permute(1, 0, 2).unsqueeze(0).contiguous() if is_3d else q.permute(0, 2, 1, 3).contiguous()
    k4 = k.permute(1, 0, 2).unsqueeze(0).contiguous() if is_3d else k.permute(0, 2, 1, 3).contiguous()
    v4 = v.permute(1, 0, 2).unsqueeze(0).contiguous() if is_3d else v.permute(0, 2, 1, 3).contiguous()
    B, H, T_chunk, D = q4.shape
    sm_scale = 1.0 / math.sqrt(float(D))
    q8, sq = mod.ziptc_ring_quant_q(q4, bkq)
    local_used = min(max(real_seq_len - ring_rank * T_chunk, 0), T_chunk)
    k_real = k4[:, :, :local_used, :].contiguous() if local_used < T_chunk else k4
    v_real = v4[:, :, :local_used, :].contiguous() if local_used < T_chunk else v4
    if smooth_k and real_seq_len > 0:
        ks = k_real.float().sum(dim=2) if local_used > 0 else torch.zeros((B, H, D), device=k.device, dtype=torch.float32)
        torch.distributed.all_reduce(ks, group=ring_pg)
        if local_used > 0:
            k_real = (k_real - (ks / float(real_seq_len)).to(k_real.dtype).unsqueeze(2)).contiguous()
    k8, sk, vt, sv, _ = mod.ziptc_ring_quant_kv(k_real, v_real, bkq, False, sm_scale, T_chunk)
    out_acc, lse_acc = None, None
    next_global = torch.distributed.get_global_rank(ring_pg, (ring_rank + 1) % ring_ws)
    prev_global = torch.distributed.get_global_rank(ring_pg, (ring_rank - 1) % ring_ws)
    k8_b, vt_b, sk_b, sv_b = k8.numel(), vt.numel(), sk.numel() * 4, sv.numel() * 4
    pad_b = (16 - ((k8_b + vt_b) % 16)) % 16
    f_off = k8_b + vt_b + pad_b
    buf0 = torch.empty((f_off + sk_b + sv_b,), dtype=torch.uint8, device=q.device)
    buf0[:k8_b].copy_(k8.view(torch.uint8).reshape(-1))
    buf0[k8_b : k8_b + vt_b].copy_(vt.view(torch.uint8).reshape(-1))
    buf0[f_off : f_off + sk_b].copy_(sk.view(torch.uint8).reshape(-1))
    buf0[f_off + sk_b : f_off + sk_b + sv_b].copy_(sv.view(torch.uint8).reshape(-1))
    bufs = [buf0, torch.empty_like(buf0)]
    cur = 0
    for step in range(ring_ws):
        nxt = 1 - cur
        ops = None
        if step < ring_ws - 1:
            ops = torch.distributed.batch_isend_irecv([
                torch.distributed.P2POp(torch.distributed.isend, bufs[cur], next_global, group=ring_pg),
                torch.distributed.P2POp(torch.distributed.irecv, bufs[nxt], prev_global, group=ring_pg),
            ])
        src_rank = (ring_rank - step) % ring_ws
        remote_used = min(max(real_seq_len - src_rank * T_chunk, 0), T_chunk)
        if remote_used > 0:
            b = bufs[cur]
            ck8 = b[:k8_b].view(torch.int8).view(k8.shape)
            cvt = b[k8_b : k8_b + vt_b].view(torch.int8).view(vt.shape)
            csk = b[f_off : f_off + sk_b].view(torch.float32).view(sk.shape)
            csv = b[f_off + sk_b : f_off + sk_b + sv_b].view(torch.float32).view(sv.shape)
            so, sl = mod.ziptc_ring_attn_fwd_lse(q8, sq, ck8, csk, cvt, csv, remote_used, bkq, 0)
            out_acc, lse_acc = _ring_merge_attention(
                out_acc, lse_acc, so[0].permute(1, 0, 2) if is_3d else so.permute(0, 2, 1, 3), sl[0] if is_3d else sl
            )
        if ops is not None:
            for op in ops:
                op.wait()
            cur = nxt
    if _DEFERRED_PREFETCH_CB is not None:
        _DEFERRED_PREFETCH_CB()
    if out_acc is None:
        return torch.zeros_like(q)
    return out_acc.to(q.dtype)


def register_ring_v3_op():
    """Register ziph3::ring_attn_v3 as a torch.library.custom_op for zero-graph-break torch.compile."""
    global _RING_OP_REG
    if _RING_OP_REG:
        return
    _RING_OP_REG = True

    @torch.library.custom_op(
        "ziph3::ring_attn_v3",
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v, int real_seq_len, int ring_ws, int bkq, bool smooth_k, bool use_shm_ring) -> Tensor",
    )
    def ring_attn_v3_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        real_seq_len: int, ring_ws: int, bkq: int, smooth_k: bool, use_shm_ring: bool,
    ) -> torch.Tensor:
        return ring_attn_v3_varlen(
            q, k, v,
            real_seq_len=real_seq_len, ring_ws=ring_ws, bkq=bkq,
            smooth_k=smooth_k, use_shm_ring=use_shm_ring,
        )

    @ring_attn_v3_op.register_fake
    def _(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        real_seq_len: int, ring_ws: int, bkq: int, smooth_k: bool, use_shm_ring: bool,
    ) -> torch.Tensor:
        return torch.empty(q.shape, device=q.device, dtype=q.dtype)


def ring_attn_v3_compiled(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    *, real_seq_len: int, ring_ws: int, bkq: int = 128, smooth_k: bool = True, use_shm_ring: bool = True,
) -> torch.Tensor:
    register_ring_v3_op()
    return torch.ops.ziph3.ring_attn_v3(q, k, v, int(real_seq_len), int(ring_ws), int(bkq), bool(smooth_k), bool(use_shm_ring))
