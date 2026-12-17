"""Zero-Copy Direct-NHD ZipPipe-Ring2 INT4 Attention V5-H (455 TFLOPS) & V5-Full U4xS4 (571 TFLOPS).

Overlaps 28KB/56KB Global Smooth-K (+ Global Smooth-V for V5-Full) AllReduce behind FWHT-128 Q4 quant,
packs K4 + V4/V8 directly into ZipPipe-SHM buf0 (118 MiB for V5-Full / 173 MiB for V5-H),
and fires PCIe TDM offload prefetch right after shm_ring.wait_exchange().
"""
from __future__ import annotations

import math
import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_V5_MOD = None
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_attn_v5_int4_ring.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "attn_v5_int4_v4")
_V5_SCRATCH: dict[tuple, dict] = {}


def get_ring_v5_mod():
    global _V5_MOD
    if _V5_MOD is not None:
        return _V5_MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    maj, mino = torch.cuda.get_device_capability()
    sm = f"{maj}{mino}"
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    decls = """
#include <torch/extension.h>
void ziptc_v5_quant_q_sym_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm);
void ziptc_v5_quant_kv_full_s4_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used, c10::optional<torch::Tensor> km_global, c10::optional<torch::Tensor> vm_global, double sm_scale, torch::Tensor k4, torch::Tensor km, torch::Tensor vt4, torch::Tensor sv);
void ziptc_v5_full_ring_attn_fwd_into(torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km, torch::Tensor vt4, torch::Tensor sv, c10::optional<torch::Tensor> vm_global, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t merge_mode);
void ziptc_v5_quant_kv_s4_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used, c10::optional<torch::Tensor> km_global, double sm_scale, torch::Tensor k4, torch::Tensor km, torch::Tensor vt, torch::Tensor sv);
void ziptc_v5_ring_attn_fwd_into(torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km, torch::Tensor vt, torch::Tensor sv, torch::Tensor O, c10::optional<torch::Tensor> LSE, c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev, int64_t Nkv, int64_t merge_mode, bool has_zp);
void ziptc_v5_quant_q_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm);
"""
    with open(_CU_PATH) as fp:
        src = fp.read()
    _V5_MOD = load_inline(
        name=f"ziptc_attn_v5_int4_v4_sm{sm}",
        cpp_sources=decls,
        cuda_sources=src,
        functions=[
            "ziptc_v5_quant_q_sym_s4_nhd",
            "ziptc_v5_quant_kv_full_s4_nhd",
            "ziptc_v5_full_ring_attn_fwd_into",
            "ziptc_v5_quant_kv_s4_nhd",
            "ziptc_v5_ring_attn_fwd_into",
            "ziptc_v5_quant_q_s4_nhd",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _V5_MOD


def _get_v5_scratch(device: torch.device, H: int, T_chunk: int, full_u4: bool, *, single_gpu: bool = False) -> dict:
    Np = ((T_chunk + 127) // 128) * 128
    key = (device.index if device.index is not None else 0, H, T_chunk, Np, full_u4, single_gpu)
    sc = _V5_SCRATCH.get(key)
    if sc is not None:
        return sc

    q4 = torch.empty((1, H, T_chunk, 64), dtype=torch.uint8, device=device)
    qm = torch.empty((1, H, T_chunk, 4), dtype=torch.float32, device=device)
    kv_sum = torch.empty((2 if full_u4 else 1, H, 128), dtype=torch.float32, device=device)
    o0 = None if single_gpu else torch.empty((1, H, T_chunk, 128), dtype=torch.bfloat16, device=device)
    lse0 = None if single_gpu else torch.empty((1, H, T_chunk), dtype=torch.float32, device=device)

    k4_b = H * Np * 64
    vt_b = H * (Np // 128) * 128 * (64 if full_u4 else 128)
    km_b = H * Np * 4 * 4
    sv_b = H * (Np // 128) * 128 * 4
    pad_b = (16 - ((k4_b + vt_b) % 16)) % 16
    f_off = k4_b + vt_b + pad_b
    total_b = f_off + km_b + sv_b

    num_bufs = 1 if single_gpu else 2
    bufs = [torch.empty((total_b,), dtype=torch.uint8, device=device) for _ in range(num_bufs)]

    def make_views(buf: torch.Tensor):
        v_k4 = buf[:k4_b].view(torch.uint8).view(1, H, Np, 64)
        if full_u4:
            v_vt = buf[k4_b : k4_b + vt_b].view(torch.uint8).view(1, H, Np // 128, 128, 64)
        else:
            v_vt = buf[k4_b : k4_b + vt_b].view(torch.int8).view(1, H, Np // 128, 128, 128)
        v_km = buf[f_off : f_off + km_b].view(torch.float32).view(1, H, Np, 4)
        v_sv = buf[f_off + km_b : f_off + km_b + sv_b].view(torch.float32).view(1, H, Np // 128, 128)
        return v_k4, v_km, v_vt, v_sv

    views = [make_views(b) for b in bufs]
    sc = {
        "Np": Np, "q4": q4, "qm": qm, "kv_sum": kv_sum,
        "o0": o0, "lse0": lse0, "bufs": bufs, "views": views,
    }
    if len(_V5_SCRATCH) > 4:
        _V5_SCRATCH.clear()
    _V5_SCRATCH[key] = sc
    return sc


def single_gpu_attn_v5_nhd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    full_u4: bool = True,
    smooth_k: bool = True,
    smooth_v: bool = True,
) -> torch.Tensor:
    """Zero-copy single-GPU Direct-NHD INT4 Attention (V5-Full @ 566 TFLOPS / V5-H @ 427 TFLOPS).

    Uses merge_mode=2 with a single KV buffer and zero torch.distributed overhead.
    """
    import ziph3_ring_attn as zra

    T, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if T == 0:
        return torch.empty_like(q)
    v5_mod = get_ring_v5_mod()
    v3_mod = zra.get_ring_v3_mod()
    sm_scale = 1.0 / math.sqrt(float(D))

    sc = _get_v5_scratch(q.device, H, T, full_u4, single_gpu=True)
    q4, qm, kv_sum = sc["q4"], sc["qm"], sc["kv_sum"]
    k4_0, km_0, vt_0, sv_0 = sc["views"][0]

    km_global = None
    vm_global = None
    if smooth_k:
        v3_mod.ziptc_ring_k_sum_nhd(k, T, kv_sum[0])
        if full_u4 and smooth_v:
            v3_mod.ziptc_ring_k_sum_nhd(v, T, kv_sum[1])
        kv_sum.mul_(1.0 / float(T))
        km_global = kv_sum[0]
        if full_u4 and smooth_v:
            vm_global = kv_sum[1]

    out_nhd = torch.empty((T, H, D), dtype=torch.bfloat16, device=q.device)
    if full_u4:
        v5_mod.ziptc_v5_quant_q_sym_s4_nhd(q, q4, qm)
        v5_mod.ziptc_v5_quant_kv_full_s4_nhd(k, v, T, km_global, vm_global, sm_scale, k4_0, km_0, vt_0, sv_0)
        v5_mod.ziptc_v5_full_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, vm_global, out_nhd, None, None, None, T, 2)
    else:
        v5_mod.ziptc_v5_quant_q_s4_nhd(q, q4, qm)
        v5_mod.ziptc_v5_quant_kv_s4_nhd(k, v, T, km_global, sm_scale, k4_0, km_0, vt_0, sv_0)
        v5_mod.ziptc_v5_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, out_nhd, None, None, None, T, 2, True)
    return out_nhd


def ring_attn_v5_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    real_seq_len: int,
    ring_ws: int,
    full_u4: bool = True,
    smooth_k: bool = True,
    smooth_v: bool = True,
    use_shm_ring: bool = True,
) -> torch.Tensor:
    """Direct-NHD ZipPipe-Ring2 INT4 Attention (V5-Full @ 571 TFLOPS or V5-H @ 455 TFLOPS)."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
    from ziph3_profiler import PROF
    import ziph3_ring_attn as zra

    v5_mod = get_ring_v5_mod()
    v3_mod = zra.get_ring_v3_mod()
    ring_pg = get_sp_group().ring_group
    _, ring_rank = get_ring_ctx()

    _p = PROF.active if not torch.compiler.is_compiling() else False
    if _p:
        PROF.mark("ring_attn_s")
        PROF.mark("attn_quant_q_s")

    T_chunk, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    sm_scale = 1.0 / math.sqrt(float(D))
    sc = _get_v5_scratch(q.device, H, T_chunk, full_u4)
    q4, qm, kv_sum = sc["q4"], sc["qm"], sc["kv_sum"]
    o0, lse0, bufs, views = sc["o0"], sc["lse0"], sc["bufs"], sc["views"]

    local_used = min(max(real_seq_len - ring_rank * T_chunk, 0), T_chunk)
    peer_rank = 1 - ring_rank
    remote_used = min(max(real_seq_len - peer_rank * T_chunk, 0), T_chunk)

    # 1. Compute local K sum (+ V sum for V5-Full) & launch single async AllReduce overlapped behind quant_q!
    ar_work = None
    if smooth_k and real_seq_len > 0:
        v3_mod.ziptc_ring_k_sum_nhd(k, local_used, kv_sum[0])
        if full_u4 and smooth_v:
            v3_mod.ziptc_ring_k_sum_nhd(v, local_used, kv_sum[1])
        ar_work = torch.distributed.all_reduce(kv_sum, group=ring_pg, async_op=True)

    # 2. Quantize Q with FWHT-128 + Sym-s4 (for V5-Full) or Asym-s4 (for V5-H matching quant_kv_s4_nhd)
    use_asym = not full_u4
    if use_asym:
        v5_mod.ziptc_v5_quant_q_s4_nhd(q, q4, qm)
    else:
        v5_mod.ziptc_v5_quant_q_sym_s4_nhd(q, q4, qm)

    if _p:
        PROF.mark("attn_gsk_s")
    km_global = None
    vm_global = None
    if ar_work is not None:
        ar_work.wait()
        kv_sum.mul_(1.0 / float(real_seq_len))
        km_global = kv_sum[0]
        if full_u4 and smooth_v:
            vm_global = kv_sum[1]

    # 3. Quantize K & V directly into ZipPipe-SHM bufs[0]
    if _p:
        PROF.mark("attn_quant_kv_s")
    k4_0, km_0, vt_0, sv_0 = views[0]
    if full_u4:
        v5_mod.ziptc_v5_quant_kv_full_s4_nhd(k, v, local_used, km_global, vm_global, sm_scale, k4_0, km_0, vt_0, sv_0)
    else:
        # Note: for Sym V5-H we also reuse quant_k_sym + quant_v_int8? Wait: quant_kv_s4_nhd does Asym-s4 K + INT8 V;
        # when use_asym=False, we want Sym-s4 K! Let's check: quant_kv_s4_nhd fills km=[sk, zk, ssk, 0];
        # if use_asym=False, pass has_zp=True (Asym-s4 K + Asym-s4 Q -> 397 TFLOPS) OR Sym-s4!
        v5_mod.ziptc_v5_quant_kv_s4_nhd(k, v, local_used, km_global, sm_scale, k4_0, km_0, vt_0, sv_0)

    if _p:
        PROF.mark("attn_pack_s")

    # 4. Kick off overlapped full-duplex ZipPipe-SHM DMA (only 118 MiB for V5-Full!)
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

    # 5. Hop 0 + Wait + PCIe TDM + Hop 1 Fused Merge + Direct NHD write!
    if local_used > 0 and remote_used > 0:
        if _p:
            PROF.mark("attn_hop0_s")
        if full_u4:
            v5_mod.ziptc_v5_full_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, None, o0, lse0, None, None, local_used, 0)
        else:
            v5_mod.ziptc_v5_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, o0, lse0, None, None, local_used, 0, use_asym)
        if _p:
            PROF.mark("attn_hop0_e")
            PROF.mark("attn_shm_wait_s")

        if shm_ring is not None:
            shm_ring.wait_exchange()
        elif pending_ops is not None:
            for op in pending_ops:
                op.wait()
        if zra._DEFERRED_PREFETCH_CB is not None:
            zra._DEFERRED_PREFETCH_CB()

        k4_1, km_1, vt_1, sv_1 = views[1]
        if _p:
            PROF.mark("attn_hop1_s")
        if full_u4:
            v5_mod.ziptc_v5_full_ring_attn_fwd_into(q4, qm, k4_1, km_1, vt_1, sv_1, vm_global, out_nhd, None, o0, lse0, remote_used, 1)
        else:
            v5_mod.ziptc_v5_ring_attn_fwd_into(q4, qm, k4_1, km_1, vt_1, sv_1, out_nhd, None, o0, lse0, remote_used, 1, use_asym)
        if _p:
            PROF.mark("attn_hop1_e")
    else:
        if shm_ring is not None:
            shm_ring.wait_exchange()
        elif pending_ops is not None:
            for op in pending_ops:
                op.wait()
        if zra._DEFERRED_PREFETCH_CB is not None:
            zra._DEFERRED_PREFETCH_CB()
        if local_used > 0:
            if full_u4:
                v5_mod.ziptc_v5_full_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, vm_global, out_nhd, None, None, None, local_used, 2)
            else:
                v5_mod.ziptc_v5_ring_attn_fwd_into(q4, qm, k4_0, km_0, vt_0, sv_0, out_nhd, None, None, None, local_used, 2, use_asym)
        elif remote_used > 0:
            k4_1, km_1, vt_1, sv_1 = views[1]
            if full_u4:
                v5_mod.ziptc_v5_full_ring_attn_fwd_into(q4, qm, k4_1, km_1, vt_1, sv_1, vm_global, out_nhd, None, None, None, remote_used, 2)
            else:
                v5_mod.ziptc_v5_ring_attn_fwd_into(q4, qm, k4_1, km_1, vt_1, sv_1, out_nhd, None, None, None, remote_used, 2, use_asym)
        else:
            out_nhd.zero_()

    if _p:
        PROF.mark("ring_attn_e")
    return out_nhd
