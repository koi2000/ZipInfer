"""Qwen3.8-Flash-Next Lossless ZipFloat Dense Compression + 1-Launch Cooperative Decode Megakernel.

Opt-in via ``FREETOKEN_Q38_ZIP_MEGA=1`` (default OFF; zero overhead when disabled).

What it does:
  1. Right after dense weights load (BEFORE ``Engine.__init__`` computes ``_weights_bytes`` and runs
     ``resolve_moe_cache_auto``), encodes ALL 7.971 GiB of BF16 text dense weights into 100% bit-exact
     ZipFloat (``1.42x`` lossless -> ``5.61 GiB``) and frees the raw BF16 weight tensors.
     Net permanent VRAM freed: **~2.28 GiB** (after reserving one shared 85 MiB prefill scratch),
     immediately converted by ``resolve_moe_cache_auto`` into **+480 FP8 / +340 BF16 MoE slots**!
  2. Prefill / verify (``T > 1``): decompresses each projection into the shared 85 MiB GPU scratch
     (bit-exact at >600 GB/s, ~0.1 ms) and runs full cuBLAS BF16 Tensor Core GEMMs.
  3. Decode (``T == 1``, CUDA-graph safe):
     - GDN layers (36/48): ONE cooperative launch ``zip_q38_layer_gdn_coop`` replaces ~18 kernels
       (HC_attn + GDN in_proj + fused Conv1d+SiLU + Split-V GDN Recurrence + Sigmoid-GatedRMSNorm
       + GDN out_proj + HC_combine + HC_mlp + Router + SharedGU_SiLU + SharedGate)!
     - QSA layers (12/48): ``zip_q38_layer_qsa_pre_coop`` + QSA backend + ``zip_q38_layer_qsa_post_coop``!
     - Final mixer + LM Head: ``zip_q38_final_hc_mix_coop`` + ``zip_q38_lmhead`` (95.1% DRAM SOL, 1.39x cuBLAS!).
"""
from __future__ import annotations

import gc
import os
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from freetoken.core import get_global_ctx
from freetoken.kernel.zipmp import zipmp_enabled, zipmp_linear_from_zf, zipmp_min_m
from freetoken.utils import init_logger

logger = init_logger(__name__)

_EXT = None


def zip_mega_q38_enabled() -> bool:
    from freetoken.zip_config import dense_zip_enabled

    return dense_zip_enabled("qwen4")


def decode_overlap_enabled() -> bool:
    from freetoken.zip_config import decode_overlap_enabled_cfg

    return decode_overlap_enabled_cfg()


def zip_tc_gemm_enabled() -> bool:
    from freetoken.zip_config import zip_tc_gemm_enabled_cfg

    return zip_tc_gemm_enabled_cfg()


def verify_opt_enabled() -> bool:
    """ZipSpec-TC multi-token verify/batch overlap + Tensor-Core MoE dedup (default ON with ZipInfer)."""
    from freetoken.zip_config import verify_opt_enabled_cfg

    return verify_opt_enabled_cfg()


def tc16_moe_enabled() -> bool:
    from freetoken.zip_config import tc16_moe_enabled_cfg

    return tc16_moe_enabled_cfg()


def xlayer_prefetch_k(
    moe_strategy: str = "hybrid",
    kv_tier: str = "vram_zip",
    hit_rate: float | None = None,
    verify_width: int = 1,
    num_attn_layers: int = 12,
    is_bf16: bool = False,
    ctx_len: int = 4096,
) -> int:
    # Live closed-form prefetch depth K* (Eq. 9) when set to "auto"; explicit integer overrides supported
    raw = os.getenv("FREETOKEN_Q38_XLAYER_PREFETCH_K", "auto").strip().lower()
    if raw == "auto":
        from freetoken.zip_planner import (
            TierHardware,
            default_spec_for_qsa,
            resolve_prefetch_k_from_spec,
            solve_prefetch_k,
        )

        spec = default_spec_for_qsa(num_attn_layers=num_attn_layers, is_bf16=is_bf16)
        hw = TierHardware(cpu_threads=(0 if moe_strategy == "offload" else 40))
        if hit_rate is None:
            k_opt, _, _ = resolve_prefetch_k_from_spec(
                hw, spec, ctx_len=ctx_len, moe_strategy=moe_strategy, kv_tier=kv_tier, verify_width=verify_width
            )
            return k_opt
        return solve_prefetch_k(hw, spec, moe_strategy=moe_strategy, kv_tier=kv_tier, hit_rate=hit_rate, verify_width=verify_width)
    try:
        return max(0, min(10, int(raw)))
    except ValueError:
        return 0


def resolve_runtime_offload_lookahead(
    cache,
    m_tok: int,
    *,
    hidden_size: int = 2048,
    is_linear: bool = True,
    is_verify: bool = False,
    gctx=None,
    residency_override: float | None = None,
):
    """Resolve M3-b shadow-bounded lookahead plan for offload (0T) and hybrid (GPU+CPU) across Qwen4 & Qwen3.8."""
    from freetoken.zip_config import zipinfer_active
    from freetoken.zip_planner import OffloadLookaheadPlan, solve_offload_lookahead

    if cache is None:
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    is_hybrid = getattr(cache, "decode_target", "") == "hybrid"
    raw_hyb = os.getenv("FREETOKEN_HYBRID_LOOKAHEAD", "").strip().lower()
    raw_off = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD", "").strip().lower()
    if is_hybrid:
        env_mode = raw_hyb or raw_off or "auto"
    else:
        env_mode = raw_off or "auto"
    if not zipinfer_active() and not (raw_hyb if is_hybrid else raw_off):
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)

    if env_mode in ("0", "off", "false", "none", "disabled", "legacy"):
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)

    if gctx is None:
        from freetoken.core import get_global_ctx
        gctx = get_global_ctx()
    cfg = getattr(gctx, "config", None)
    kv_pool = getattr(gctx, "kv_cache", None)
    strat = str(
        getattr(cfg, "moe_strategy", "")
        or ("hybrid" if is_hybrid else "offload")
    )
    if strat not in ("offload", "hybrid"):
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    kv_tier = str(getattr(kv_pool, "tier", getattr(kv_pool, "_tier", "vram_zip")))

    num_layers = max(1, int(getattr(cache, "num_layers", 40)))
    num_experts = max(1, int(getattr(cache, "num_experts", 256)))
    total_e = num_layers * num_experts
    if residency_override is not None:
        residency_f = float(residency_override)
    else:
        act_slots = int(getattr(cache, "active_slots", getattr(cache, "cache_size", 0)))
        residency_f = float(act_slots) / float(total_e)

    row_bytes_list = getattr(cache, "_row_bytes", None)
    if row_bytes_list and len(row_bytes_list) > 0:
        slot_mib = sum(int(x) for x in row_bytes_list[0]) / 1_048_576.0
    else:
        slot_mib = 4.6875 if hidden_size >= 2560 else 4.45
    topk = 10 if num_experts >= 512 else 8

    k_raw = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD_K", "").strip()
    mf_raw = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD_MAX_FETCH", "").strip()
    fast_pred = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD_FAST", "0").strip().lower() in ("1", "true", "yes", "on")
    k_override = int(k_raw) if k_raw.isdigit() else None
    mf_override = int(mf_raw) if mf_raw.isdigit() else None

    cal_bw = getattr(cache, "hybrid_calibrated_bw", None)
    cpu_b1_gbs = float(cal_bw["cpu_b1_gbs"]) if isinstance(cal_bw, dict) and "cpu_b1_gbs" in cal_bw else None
    return solve_offload_lookahead(
        residency_f=residency_f,
        num_experts=num_experts,
        topk=topk,
        expert_slot_mib=slot_mib,
        m_tok=int(m_tok),
        hidden_size=int(hidden_size),
        is_linear=bool(is_linear),
        is_verify=bool(is_verify),
        kv_tier=kv_tier,
        moe_strategy=strat,
        env_mode=env_mode,
        k_override=k_override,
        max_fetch_override=mf_override,
        fast_pred=fast_pred,
        cpu_b1_gbs=cpu_b1_gbs,
    )


def resolve_runtime_prefetch_k(cache, verify_width: int = 1, gctx=None) -> int:
    """Resolve Eq. (9) prefetch depth from live execution-plan config, KV pool, and cache."""
    if gctx is None:
        from freetoken.core import get_global_ctx
        gctx = get_global_ctx()
    cfg = getattr(gctx, "config", None)
    kv_pool = getattr(gctx, "kv_cache", None)
    strat = str(
        getattr(cfg, "moe_strategy", "")
        or ("hybrid" if (cache is not None and getattr(cache, "decode_target", "") == "hybrid") else "offload")
    )
    kv_tier = str(getattr(kv_pool, "tier", getattr(kv_pool, "_tier", "vram_zip")))
    mcfg = getattr(cfg, "model_config", None) if cfg is not None else None
    if mcfg is not None:
        eq = str(getattr(mcfg, "expert_quant", "") or "").strip().lower()
        is_bf16 = (
            (not eq or eq == "none")
            and getattr(mcfg, "quant", None) is None
            and getattr(mcfg, "quant_config", None) is None
        )
    else:
        is_bf16 = False
    # Resolve actual attention layer count (12 for Qwen3.8, 10 for Qwen4) and KV reservation length
    num_attn_layers = 12
    if mcfg is not None and hasattr(mcfg, "kv_cache_group_specs"):
        try:
            n_full = sum(int(s.num_layers) for s in mcfg.kv_cache_group_specs() if not getattr(s, "is_swa", False))
            if n_full > 0:
                num_attn_layers = n_full
        except Exception:
            pass
    elif kv_pool is not None:
        num_attn_layers = int(getattr(kv_pool, "_num_layers", getattr(kv_pool, "_num_storage_layers", 12)) or 12)
    ctx_len = int(getattr(cfg, "kv_reserve_tokens", 0) or 0) if cfg is not None else 0
    if ctx_len <= 0 and kv_pool is not None:
        ctx_len = int(getattr(kv_pool, "_last_target_tokens", 0) or 0)
        if ctx_len <= 0:
            npages = int(getattr(kv_pool, "_num_pages", getattr(kv_pool, "num_pages", 0)) or 0)
            psize = int(getattr(kv_pool, "_page_size", getattr(kv_pool, "page_size", 64)) or 64)
            ctx_len = npages * psize
    if ctx_len <= 0:
        ctx_len = 4096
    return xlayer_prefetch_k(
        moe_strategy=strat,
        kv_tier=kv_tier,
        verify_width=int(verify_width),
        num_attn_layers=num_attn_layers,
        is_bf16=is_bf16,
        ctx_len=ctx_len,
    )


def load_zip_mega_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from freetoken.kernel._jit import load_cuda_ext

    pkg_root = Path(__file__).resolve().parents[2]
    csrc = pkg_root / "kernel/csrc/zipmega/zip_q38_megakernel.cu"
    _EXT = load_cuda_ext(
        name="zip_q38_megakernel_v4_ext",
        sources=[csrc],
        build_subdir="zip_q38_megakernel_sm{sm}_v4",
        device=device,
        fast_math=True,
        lineinfo=True,
    )
    return _EXT


def _zf_nbytes(zf: list[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in zf)


def _select_block_elems(K: int) -> int:
    if K == 10240:
        return 640
    if K == 2560:
        return 2560
    if K % 2048 == 0:
        return 2048
    if K == 640:
        return 640
    if K == 512:
        return 512
    if K == 320:
        return 320
    if K == 256:
        return 256
    raise ValueError(f"Unsupported ZipFloat K={K}")


class _ZipScratchPool:
    """Shared reusable GPU scratch buffers for prefill decompression & M=1 cooperative decode."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.bfloat16, hidden_size: int = 2560) -> None:
        self.device = device
        self.hidden_size = hidden_size
        # Small-M Split-K=4 TC scratch (256 KB, M <= 32, N <= 512) shared by both H=2048 & H=2560
        self.g_tc_partials = torch.empty((4, 32, 512), dtype=torch.float32, device=device)
        if hidden_size == 2048:
            # Max single dense weight is lm_head chunk [16384, 2048] = 64.0 MiB (gdn.in_proj is [12352, 2048] = 48.25 MiB)
            self.w_scratch = torch.empty(16384 * 2048, dtype=dtype, device=device)
            self.logits_1d = torch.empty(248320, dtype=dtype, device=device)
            return
        # Max single dense weight is gdn_in_proj [16480, 2560] = 42,188,800 bf16 = 80.5 MiB
        # (LM head chunked at 16384 x 2560 = 80.0 MiB if M > 1!)
        self.w_scratch = torch.empty(16480 * 2560, dtype=dtype, device=device)
        # Tiny decode scratch (~0.25 MiB total), reused across all 48 layers (CUDA-graph safe!)
        self.g_rn = torch.empty(10240, dtype=dtype, device=device)
        self.g_partials = torch.empty(8192, dtype=torch.float32, device=device)
        self.g_lora = torch.empty(320, dtype=dtype, device=device)
        self.g_s_attn = torch.empty(4, dtype=dtype, device=device)
        self.g_x = torch.empty(2560, dtype=dtype, device=device)
        self.g_proj = torch.empty(16480, dtype=dtype, device=device)
        self.g_mixed = torch.empty(10240, dtype=dtype, device=device)
        self.g_gdn_out = torch.empty(6144, dtype=dtype, device=device)
        self.g_s_mlp = torch.empty(4, dtype=dtype, device=device)
        self.g_router = torch.empty(512, dtype=dtype, device=device)
        self.g_shared_mid = torch.empty(640, dtype=dtype, device=device)
        self.g_shared_out = torch.empty(2560, dtype=dtype, device=device)
        self.g_shared_gate = torch.empty(1, dtype=dtype, device=device)
        # QSA decode outputs
        self.qsa_q = torch.empty((24, 256), dtype=dtype, device=device)
        self.qsa_gate = torch.empty((24, 256), dtype=dtype, device=device)
        self.qsa_k = torch.empty((2, 256), dtype=dtype, device=device)
        self.qsa_v = torch.empty((2, 256), dtype=dtype, device=device)
        self.qsa_idx_q = torch.empty((4, 128), dtype=dtype, device=device)
        self.qsa_idx_k = torch.empty((128,), dtype=dtype, device=device)
        # Final mixer + LM head output
        self.x_final = torch.empty(2560, dtype=dtype, device=device)
        self.logits_1d = torch.empty(248320, dtype=dtype, device=device)
        self.fallback_slot0 = torch.zeros(1, dtype=torch.int32, device=device)
        # P3-B3 speculative router prediction buffers (g_x_pred strictly disjoint from g_x for Full-Layer lookahead!)
        self.g_x_pred = torch.empty(2560, dtype=dtype, device=device)
        self.g_router_pred = torch.empty(512, dtype=dtype, device=device)

    def decode_linear_weight(self, ext, zf: list[torch.Tensor], N: int, K: int, blk: int) -> torch.Tensor:
        w_view = self.w_scratch[: N * K].view(N, K)
        ext.zf_decode_to_bf16(zf, w_view, blk)
        return w_view


def _compress_linear_op(
    ext, op, scratch: _ZipScratchPool, *, perm_hc_up: bool = False, blk_override: int | None = None
) -> tuple[list[torch.Tensor], int, int]:
    """Encode a BF16 Linear op into ZipFloat, drop its raw .weight, and patch .forward for prefill/verify."""
    w = op.weight
    assert w.dtype == torch.bfloat16 and w.is_cuda, f"Expected CUDA BF16 weight, got {w.dtype} on {w.device}"
    N, K = w.shape
    raw_bytes = w.numel() * w.element_size()
    if perm_hc_up:
        # [10240, 320] -> [4, 2560, 320] -> [2560, 4, 320] -> [10240, 320]
        w_enc = w.view(4, 2560, 320).transpose(0, 1).contiguous().view(10240, 320)
        blk = 320
    else:
        w_enc = w.contiguous()
        blk = blk_override if blk_override is not None else _select_block_elems(K)
    zf = ext.zf_encode(w_enc, blk)
    comp_bytes = _zf_nbytes(zf)
    op._zf = zf
    op._zf_shape = (N, K)
    op._zf_blk = blk
    op._zf_perm_hc_up = perm_hc_up
    op._zf_scratch = scratch
    op._zf_ext = ext
    # Free raw BF16 weight!
    op.weight = None

    use_tc = zip_tc_gemm_enabled()
    splitk4_eligible = (
        use_tc
        and (not perm_hc_up)
        and N <= 512
        and (K, blk) in ((10240, 640), (8192, 2048), (2560, 640), (2048, 512))
    )
    default_blk_ok = (blk == _select_block_elems(K))
    small_m_k_ok = (
        default_blk_ok
        and K in (2560, 6144, 640, 2048, 4096, 8192, 512, 256)
        and (N >= 512 or K in (2048, 4096, 8192, 512, 256))
    )
    gemv_k_ok = default_blk_ok and K in (2560, 6144, 10240, 640, 2048, 4096, 8192, 512, 256)

    def _zf_forward(self, x: torch.Tensor) -> torch.Tensor:
        n, k = self._zf_shape
        T = x.shape[0]
        if self._zf_perm_hc_up:
            if 2 <= T <= 32 and use_tc and k == 320:
                y = torch.empty((T, n), dtype=x.dtype, device=x.device)
                ext.zf_tc_gemm_k320_perm(x.contiguous(), self._zf, y, n, True)
                return y
            tmp = scratch.decode_linear_weight(ext, self._zf, n, k, 320)
            w_raw = tmp.view(2560, 4, 320).transpose(0, 1).contiguous().view(10240, 320)
            return F.linear(x, w_raw)
        if 1 <= T <= 32 and splitk4_eligible:
            y = torch.empty((T, n), dtype=x.dtype, device=x.device)
            ext.zf_tc_gemm_splitk4(x.contiguous(), self._zf, scratch.g_tc_partials, y, n, k)
            return y
        if T == 1 and gemv_k_ok:
            y = torch.empty((1, n), dtype=x.dtype, device=x.device)
            ext.zf_gemv_out(x.view(-1), self._zf, y.view(-1), n, k)
            return y
        if small_m_k_ok and ((use_tc and 2 <= T <= 32) or ((not use_tc) and 2 <= T <= 16)):
            y = torch.empty((T, n), dtype=x.dtype, device=x.device)
            if use_tc:
                ext.zf_tc_gemm_small_m(x.contiguous(), self._zf, y, n, k)
            else:
                ext.zf_gemm_small_m(x.contiguous(), self._zf, y, n, k)
            return y
        if zipmp_enabled() and T >= zipmp_min_m() and k >= 512 and (k % 128 == 0) and n >= 512 and not getattr(self, "prefix", "").endswith(".gate"):
            return zipmp_linear_from_zf(x, self._zf, n, k, self._zf_blk, getattr(self, "bias", None))
        w_raw = scratch.decode_linear_weight(ext, self._zf, n, k, self._zf_blk)
        return F.linear(x, w_raw)

    op.forward = types.MethodType(_zf_forward, op)
    return zf, raw_bytes, comp_bytes


def _compress_qsa_qkv_and_indexer(ext, attn, scratch: _ZipScratchPool) -> tuple[list[torch.Tensor], int, int]:
    """Fuse qkv_proj + indexer.index_qk_proj into ONE ZipFloat [N_qkv + N_idx, K] matrix!"""
    w_qkv = attn.qkv_proj.weight
    w_idx = attn.indexer.index_qk_proj.weight
    assert w_qkv.dtype == torch.bfloat16 and w_idx.dtype == torch.bfloat16
    N_qkv, K = int(w_qkv.shape[0]), int(w_qkv.shape[1])
    N_idx, K2 = int(w_idx.shape[0]), int(w_idx.shape[1])
    assert K == K2 and K in (2048, 2560) and N_idx == 640
    N_tot = N_qkv + N_idx
    raw_bytes = (w_qkv.numel() + w_idx.numel()) * 2

    fused = torch.cat([w_qkv, w_idx], dim=0).contiguous()  # [N_tot, K]
    zf_fused = ext.zf_encode(fused, K)
    del fused
    comp_bytes = _zf_nbytes(zf_fused)

    # Free both raw BF16 weights!
    attn.qkv_proj.weight = None
    attn.indexer.index_qk_proj.weight = None
    attn._zf_qkv_idx = zf_fused

    # Decode (T==1), Small-M Verify (2<=T<=16), and Prefill (T>16) hooks:
    # - T==1 (H==2048) & 2<=T<=16: fused ZipGEMV / Zip-TC-GEMM computes ALL N_tot rows ONCE,
    #   caches the [T, N_idx] indexer slice so index_qk_proj reads ZERO extra weight bytes!
    # - Prefill (T > 16): decompress into scratch once -> cuBLAS Tensor Core GEMM.
    attn._zf_qkv_cached_idx_out = None

    use_tc = zip_tc_gemm_enabled()

    def _qkv_prefill_fwd(self, x: torch.Tensor) -> torch.Tensor:
        T = int(x.shape[0])
        if T == 1:
            y_all = torch.empty((1, N_tot), dtype=x.dtype, device=x.device)
            ext.zf_gemv_out(x.view(-1), attn._zf_qkv_idx, y_all.view(-1), N_tot, K)
            attn._zf_qkv_cached_idx_out = y_all[:, N_qkv:N_tot].contiguous()
            return y_all[:, :N_qkv].contiguous()
        if (use_tc and 2 <= T <= 32) or ((not use_tc) and 2 <= T <= 16):
            y_all = torch.empty((T, N_tot), dtype=x.dtype, device=x.device)
            if use_tc:
                ext.zf_tc_gemm_small_m(x.contiguous(), attn._zf_qkv_idx, y_all, N_tot, K)
            else:
                ext.zf_gemm_small_m(x.contiguous(), attn._zf_qkv_idx, y_all, N_tot, K)
            attn._zf_qkv_cached_idx_out = y_all[:, N_qkv:N_tot].contiguous()
            return y_all[:, :N_qkv].contiguous()
        if zipmp_enabled() and T >= zipmp_min_m() and (K % 128 == 0):
            y_all = zipmp_linear_from_zf(x, attn._zf_qkv_idx, N_tot, K, K)
            attn._zf_qkv_cached_idx_out = y_all[:, N_qkv:N_tot].contiguous()
            return y_all[:, :N_qkv].contiguous()
        attn._zf_qkv_cached_idx_out = None
        w_all = scratch.decode_linear_weight(ext, attn._zf_qkv_idx, N_tot, K, K)
        return F.linear(x, w_all[:N_qkv])

    def _idx_prefill_fwd(self, x: torch.Tensor) -> torch.Tensor:
        cached = attn._zf_qkv_cached_idx_out
        if cached is not None and cached.shape[0] == x.shape[0]:
            attn._zf_qkv_cached_idx_out = None
            return cached
        T = int(x.shape[0])
        if T == 1:
            y_all = torch.empty((1, N_tot), dtype=x.dtype, device=x.device)
            ext.zf_gemv_out(x.view(-1), attn._zf_qkv_idx, y_all.view(-1), N_tot, K)
            return y_all[:, N_qkv:N_tot].contiguous()
        if (use_tc and 2 <= T <= 32) or ((not use_tc) and 2 <= T <= 16):
            y_all = torch.empty((T, N_tot), dtype=x.dtype, device=x.device)
            if use_tc:
                ext.zf_tc_gemm_small_m(x.contiguous(), attn._zf_qkv_idx, y_all, N_tot, K)
            else:
                ext.zf_gemm_small_m(x.contiguous(), attn._zf_qkv_idx, y_all, N_tot, K)
            return y_all[:, N_qkv:N_tot].contiguous()
        w_all = scratch.decode_linear_weight(ext, attn._zf_qkv_idx, N_tot, K, K)
        return F.linear(x, w_all[N_qkv:N_tot])

    attn.qkv_proj.forward = types.MethodType(_qkv_prefill_fwd, attn.qkv_proj)
    attn.indexer.index_qk_proj.forward = types.MethodType(_idx_prefill_fwd, attn.indexer.index_qk_proj)
    return zf_fused, raw_bytes, comp_bytes


def _compress_lm_head(ext, lm_head, scratch: _ZipScratchPool) -> tuple[list[torch.Tensor], int, int]:
    w = lm_head.weight
    if w is None or not w.is_cuda or w.dtype != torch.bfloat16:
        return [], 0, 0
    V, K = int(w.shape[0]), int(w.shape[1])
    assert K in (2048, 2560), f"Unsupported lm_head K={K}"
    raw_bytes = w.numel() * 2
    zf_lm = ext.zf_encode(w.contiguous(), K)
    comp_bytes = _zf_nbytes(zf_lm)
    from freetoken.zip_config import certlod_lmhead_enabled

    if (
        certlod_lmhead_enabled()
        and V >= 65536
        and (K % 256 == 0)
        and getattr(lm_head, "bias", None) is None
        and getattr(lm_head, "tp_size", 1) == 1
    ):
        from freetoken.kernel.certlod import CertLODZipFloatLMHead

        cert = CertLODZipFloatLMHead(w.contiguous(), zf_lm, K)
        lm_head._certlod_zf = cert
        comp_bytes += cert.index_bytes
    lm_head._zf_lm = zf_lm
    lm_head._zf_vocab = V
    lm_head._zf_k = K
    lm_head.weight = None

    # Resize scratch logits if vocab differs
    if scratch.logits_1d.numel() != V:
        scratch.logits_1d = torch.empty(V, dtype=torch.bfloat16, device=scratch.device)

    # Precompute 16384-row sub-chunks ONCE at init (zero .item() at runtime -> 100% CUDA-graph safe!)
    p8, ec, lut, eo, esc = zf_lm
    eo_cpu = eo.cpu().tolist()
    chunk = 16384
    lm_chunks = []
    for s in range(0, V, chunk):
        e = min(s + chunk, V)
        n_sub = e - s
        eo_sub = (eo[s : e + 1] - eo[s]).contiguous()
        esc_sub = esc[eo_cpu[s] : eo_cpu[e]]
        lm_chunks.append((s, e, n_sub, [p8[s:e], ec[s:e], lut[s:e], eo_sub, esc_sub]))
    lm_head._zf_lm_chunks = lm_chunks

    use_tc = zip_tc_gemm_enabled()

    def _lm_logits(self, x: torch.Tensor) -> torch.Tensor:
        T = int(x.shape[0])
        k = self._zf_k
        if T == 1:
            out = scratch.logits_1d
            if k == 2560:
                ext.zip_q38_lmhead(x.view(-1), self._zf_lm, out)
            else:
                ext.zf_gemv_out(x.view(-1), self._zf_lm, out, self._zf_vocab, k)
            return out.view(1, self._zf_vocab)
        if (use_tc and 2 <= T <= 32) or ((not use_tc) and 2 <= T <= 16):
            # P1-A1: SM89 Tensor Core Zip-TC-GEMM (m16n8k16, M_TILES in {1, 2}) for speculative verify / small batch!
            out = torch.empty((T, self._zf_vocab), dtype=x.dtype, device=x.device)
            if use_tc:
                ext.zf_tc_gemm_small_m(x.contiguous(), self._zf_lm, out, self._zf_vocab, k)
            else:
                ext.zf_gemm_small_m(x.contiguous(), self._zf_lm, out, self._zf_vocab, k)
            return out
        # Multi-row large batch path: 0 host syncs, 100% CUDA-graph capturable!
        out = torch.empty((T, self._zf_vocab), dtype=x.dtype, device=x.device)
        for s, e, n_sub, zf_sub in self._zf_lm_chunks:
            w_sub = scratch.decode_linear_weight(ext, zf_sub, n_sub, k, k)
            out[:, s:e] = F.linear(x, w_sub)
        return out

    lm_head.logits = types.MethodType(_lm_logits, lm_head)
    return zf_lm, raw_bytes, comp_bytes


def _attach_layer_decode_megakernel(
    ext, layer, scratch: _ZipScratchPool, mode: str = "opt", next_layer=None
) -> None:
    """Hook Qwen4ExpDecoderLayer.forward so M=1 decode executes our Zip-Megakernel!
    mode='opt' (default): Occupancy-Aware Stage-Fused v4 (5-6 CTAs/SM, ~90% DRAM SOL).
    mode='coop': 1-Launch Cooperative Megakernel v3 (for paper ablation).
    """
    orig_forward = layer.forward
    use_coop = (mode == "coop")

    # Pre-bind static tensors/views to minimize Python overhead (and keep CUDA graph capture ultra-clean!)
    ahc = layer.attn_hyper_connection
    mhc = layer.mlp_hyper_connection
    attn_hc_norm = ahc.hc_norm.weight.contiguous()
    attn_hc_down = ahc.input_mix_weight_down_block_inject._zf
    attn_hc_up = ahc.input_mix_weight_up._zf

    mlp_hc_norm = mhc.hc_norm.weight.contiguous()
    mlp_hc_down = mhc.input_mix_weight_down_block_inject._zf
    mlp_hc_up = mhc.input_mix_weight_up._zf

    router_zf = layer.mlp.gate._zf
    shared_gu_zf = layer.mlp.shared_expert.gate_up_proj._zf
    shared_dn_zf = layer.mlp.shared_expert.down_proj._zf
    shared_gate_w = layer.mlp.shared_expert_gate.weight.view(-1).contiguous()

    if layer._is_linear:
        gdn = layer.linear_attn
        gdn_in_zf = gdn.in_proj._zf
        gdn_out_zf = gdn.out_proj._zf
        conv_w = gdn.conv1d.weight.squeeze(1).contiguous()
        A_log = gdn.A_log.contiguous()
        dt_bias = gdn.dt_bias.contiguous()
        gdn_norm = gdn.norm.weight.contiguous()
        layer_id = gdn.layer_id

        def _gdn_layer_forward(self, hidden: torch.Tensor, batch) -> torch.Tensor:
            if hidden.shape[0] != 1 or getattr(batch, "phase", None) != "decode":
                return orig_forward(hidden, batch)
            if self.ple is not None:
                hidden = hidden + self.ple.forward(hidden, batch)
            ctx = get_global_ctx()
            pool = ctx.linear_state_pool
            fla = batch.fla_metadata
            if fla is None:
                from freetoken.attention.linear import build_fla_metadata
                fla = build_fla_metadata(batch, hidden.device, pool)
                batch.fla_metadata = fla
            li = pool.local_index(layer_id)
            slot_idx = fla.cache_indices  # [1] int32 device tensor (CUDA-graph safe!)

            R_1d = hidden.view(-1)
            use_overlap = (not use_coop) and decode_overlap_enabled() and hasattr(self.mlp.experts, "forward_decode_overlapped")
            if use_overlap:
                prefetch_ev = getattr(batch, "_xlayer_pref_ev", None)
                if prefetch_ev is not None:
                    batch._xlayer_pref_ev = None
                cache = getattr(self.mlp.experts, "offload_cache", None)
                post_h2d_hook = None
                prefetch_shared_plan = False
                la_env = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD", "auto").strip().lower()
                if cache is not None and not cache.is_cpu_layer(layer_id):
                    if la_env == "legacy":
                        k_pref = resolve_runtime_prefetch_k(cache, verify_width=int(hidden.shape[0]), gctx=ctx)
                        if k_pref > 0:
                            ext.zip_q38_xlayer_predict_router(
                                R_1d, mlp_hc_norm, mlp_hc_down, mlp_hc_up, router_zf,
                                scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                            )
                            pred_ids = torch.topk(scratch.g_router_pred.view(1, 512), k=k_pref, dim=-1).indices.to(torch.int32)
                            cache.ensure_experts(layer_id, pred_ids)
                            prefetch_ev = cache.copy_missing_async_q38(bank_split=False)
                            prefetch_shared_plan = True
                    else:
                        res_ov = getattr(ctx, "_graph_residency_override", None)
                        plan = resolve_runtime_offload_lookahead(
                            cache, 1, hidden_size=2560, is_linear=True, is_verify=False,
                            gctx=ctx, residency_override=res_ov,
                        )
                        if plan.mode == "half" or (plan.mode == "full" and prefetch_ev is None):
                            ext.zip_q38_xlayer_predict_router(
                                R_1d, mlp_hc_norm, mlp_hc_down, mlp_hc_up, router_zf,
                                scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                            )
                            pred_ids = torch.topk(scratch.g_router_pred.view(1, 512), k=plan.k_pref, dim=-1).indices.to(torch.int32)
                            cache.prefetch_experts_capped(layer_id, pred_ids, plan.max_fetch, plan_slot=layer_id & 1)
                            prefetch_ev = cache.copy_prefetch_async(layer_id, plan_slot=layer_id & 1)
                        nxt = next_layer
                        if plan.mode == "full" and nxt is not None and not cache.is_cpu_layer(nxt._layer_id):
                            nxt_plan = resolve_runtime_offload_lookahead(
                                cache, 1, hidden_size=2560, is_linear=nxt._is_linear, is_verify=False,
                                gctx=ctx, residency_override=res_ov,
                            )
                            if nxt_plan.mode == "full" and nxt_plan.max_fetch > 0:
                                nxt_mhc = nxt.mlp_hyper_connection
                                nxt_norm = nxt_mhc.hc_norm.weight.contiguous()
                                nxt_down = nxt_mhc.input_mix_weight_down_block_inject._zf
                                nxt_up = nxt_mhc.input_mix_weight_up._zf
                                nxt_rtr = nxt.mlp.gate._zf
                                nxt_lid = nxt._layer_id

                                def _post_h2d_full():
                                    ext.zip_q38_xlayer_predict_router(
                                        R_1d, nxt_norm, nxt_down, nxt_up, nxt_rtr,
                                        scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                                    )
                                    p_ids = torch.topk(
                                        scratch.g_router_pred.view(1, 512), k=nxt_plan.k_pref, dim=-1
                                    ).indices.to(torch.int32)
                                    cache.prefetch_experts_capped(nxt_lid, p_ids, nxt_plan.max_fetch, plan_slot=nxt_lid & 1)
                                    batch._xlayer_pref_ev = cache.copy_prefetch_async(nxt_lid, plan_slot=nxt_lid & 1)

                                post_h2d_hook = _post_h2d_full
                ext.zip_q38_layer_gdn_opt_router_only(
                    R_1d, attn_hc_norm, attn_hc_down, attn_hc_up,
                    gdn_in_zf, conv_w, A_log, dt_bias, gdn_norm, gdn_out_zf,
                    pool.conv_states[li], pool.recurrent_states[li], slot_idx,
                    mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf,
                    scratch.g_rn, scratch.g_partials, scratch.g_s_attn,
                    scratch.g_x, scratch.g_proj, scratch.g_mixed, scratch.g_gdn_out,
                    scratch.g_s_mlp, scratch.g_router,
                )
                x_mlp_2d = scratch.g_x.view(1, 2560)
                router_2d = scratch.g_router.view(1, 512)

                def _run_shared():
                    ext.zip_q38_shared_expert_with_gate(
                        scratch.g_x, shared_gu_zf, shared_gate_w, shared_dn_zf,
                        scratch.g_shared_mid, scratch.g_shared_gate, scratch.g_shared_out,
                    )

                routed = self.mlp.experts.forward_decode_overlapped(
                    x_mlp_2d, router_2d, _run_shared,
                    prefetch_ev=prefetch_ev, post_h2d_hook=post_h2d_hook,
                    prefetch_shared_plan=prefetch_shared_plan,
                )
                ext.zip_q38_mlp_combine(
                    R_1d, routed.view(-1), scratch.g_shared_out, scratch.g_shared_gate, scratch.g_s_mlp
                )
                return hidden

            if use_coop:
                ext.zip_q38_layer_gdn_coop(
                    R_1d, attn_hc_norm, attn_hc_down, attn_hc_up,
                    gdn_in_zf, conv_w, A_log, dt_bias, gdn_norm, gdn_out_zf,
                    pool.conv_states[li], pool.recurrent_states[li], slot_idx,
                    mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf, shared_gu_zf, shared_gate_w,
                    scratch.g_rn, scratch.g_partials, scratch.g_lora, scratch.g_s_attn,
                    scratch.g_x, scratch.g_proj, scratch.g_mixed, scratch.g_gdn_out,
                    scratch.g_s_mlp, scratch.g_router, scratch.g_shared_mid, scratch.g_shared_gate,
                    True,
                )
            else:
                ext.zip_q38_layer_gdn_opt(
                    R_1d, attn_hc_norm, attn_hc_down, attn_hc_up,
                    gdn_in_zf, conv_w, A_log, dt_bias, gdn_norm, gdn_out_zf,
                    pool.conv_states[li], pool.recurrent_states[li], slot_idx,
                    mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf, shared_gu_zf, shared_gate_w,
                    scratch.g_rn, scratch.g_partials, scratch.g_s_attn,
                    scratch.g_x, scratch.g_proj, scratch.g_mixed, scratch.g_gdn_out,
                    scratch.g_s_mlp, scratch.g_router, scratch.g_shared_mid, scratch.g_shared_gate,
                )
            # Routed MoE + Shared Down (5.0 us!) + Fused MLP Combine!
            x_mlp_2d = scratch.g_x.view(1, 2560)
            router_2d = scratch.g_router.view(1, 512)
            ext.zip_q38_shared_down(scratch.g_shared_mid, shared_dn_zf, scratch.g_shared_out)
            routed = self.mlp.experts.forward(hidden_states=x_mlp_2d, router_logits=router_2d)
            ext.zip_q38_mlp_combine(
                R_1d, routed.view(-1), scratch.g_shared_out, scratch.g_shared_gate, scratch.g_s_mlp
            )
            return hidden

        layer.forward = types.MethodType(_gdn_layer_forward, layer)
    else:
        attn = layer.self_attn
        qkv_idx_zf = attn._zf_qkv_idx
        o_proj_zf = attn.o_proj._zf
        q_norm_w = attn.q_norm.weight.contiguous()
        k_norm_w = attn.k_norm.weight.contiguous()
        idx_q_norm_w = attn.indexer.q_layernorm.weight.contiguous()
        idx_k_norm_w = attn.indexer.k_layernorm.weight.contiguous()
        idx_eps = attn.indexer.eps
        cos_sin_cache = attn.rotary._cos_sin_cache.contiguous()
        layer_id = attn.layer_id

        from .attention import QSAIndexerInputs

        def _qsa_layer_forward(self, hidden: torch.Tensor, batch) -> torch.Tensor:
            if hidden.shape[0] != 1 or getattr(batch, "phase", None) != "decode":
                return orig_forward(hidden, batch)
            if self.ple is not None:
                hidden = hidden + self.ple.forward(hidden, batch)
            R_1d = hidden.view(-1)
            # Use static batch.positions[:1] (int32 device tensor, CUDA-graph safe!)
            pos_1d = batch.positions[:1]
            use_overlap = (not use_coop) and decode_overlap_enabled() and hasattr(self.mlp.experts, "forward_decode_overlapped")
            prefetch_ev = getattr(batch, "_xlayer_pref_ev", None) if use_overlap else None
            if prefetch_ev is not None:
                batch._xlayer_pref_ev = None
            post_h2d_hook = None
            prefetch_shared_plan = False
            if use_overlap:
                ctx = get_global_ctx()
                cache = getattr(self.mlp.experts, "offload_cache", None)
                la_env = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD", "auto").strip().lower()
                if cache is not None and not cache.is_cpu_layer(layer_id):
                    if la_env == "legacy":
                        k_pref = resolve_runtime_prefetch_k(cache, verify_width=int(hidden.shape[0]), gctx=ctx)
                        if k_pref > 0:
                            ext.zip_q38_xlayer_predict_router(
                                R_1d, mlp_hc_norm, mlp_hc_down, mlp_hc_up, router_zf,
                                scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                            )
                            pred_ids = torch.topk(scratch.g_router_pred.view(1, 512), k=k_pref, dim=-1).indices.to(torch.int32)
                            cache.ensure_experts(layer_id, pred_ids)
                            prefetch_ev = cache.copy_missing_async_q38(bank_split=False)
                            prefetch_shared_plan = True
                    else:
                        res_ov = getattr(ctx, "_graph_residency_override", None)
                        plan = resolve_runtime_offload_lookahead(
                            cache, 1, hidden_size=2560, is_linear=False, is_verify=False,
                            gctx=ctx, residency_override=res_ov,
                        )
                        if plan.mode == "half" or (plan.mode == "full" and prefetch_ev is None):
                            ext.zip_q38_xlayer_predict_router(
                                R_1d, mlp_hc_norm, mlp_hc_down, mlp_hc_up, router_zf,
                                scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                            )
                            pred_ids = torch.topk(scratch.g_router_pred.view(1, 512), k=plan.k_pref, dim=-1).indices.to(torch.int32)
                            cache.prefetch_experts_capped(layer_id, pred_ids, plan.max_fetch, plan_slot=layer_id & 1)
                            prefetch_ev = cache.copy_prefetch_async(layer_id, plan_slot=layer_id & 1)
                        nxt = next_layer
                        if plan.mode == "full" and nxt is not None and not cache.is_cpu_layer(nxt._layer_id):
                            nxt_plan = resolve_runtime_offload_lookahead(
                                cache, 1, hidden_size=2560, is_linear=nxt._is_linear, is_verify=False,
                                gctx=ctx, residency_override=res_ov,
                            )
                            if nxt_plan.mode == "full" and nxt_plan.max_fetch > 0:
                                nxt_mhc = nxt.mlp_hyper_connection
                                nxt_norm = nxt_mhc.hc_norm.weight.contiguous()
                                nxt_down = nxt_mhc.input_mix_weight_down_block_inject._zf
                                nxt_up = nxt_mhc.input_mix_weight_up._zf
                                nxt_rtr = nxt.mlp.gate._zf
                                nxt_lid = nxt._layer_id

                                def _post_h2d_full_qsa():
                                    ext.zip_q38_xlayer_predict_router(
                                        R_1d, nxt_norm, nxt_down, nxt_up, nxt_rtr,
                                        scratch.g_rn, scratch.g_partials, scratch.g_x_pred, scratch.g_router_pred,
                                    )
                                    p_ids = torch.topk(
                                        scratch.g_router_pred.view(1, 512), k=nxt_plan.k_pref, dim=-1
                                    ).indices.to(torch.int32)
                                    cache.prefetch_experts_capped(nxt_lid, p_ids, nxt_plan.max_fetch, plan_slot=nxt_lid & 1)
                                    batch._xlayer_pref_ev = cache.copy_prefetch_async(nxt_lid, plan_slot=nxt_lid & 1)

                                post_h2d_hook = _post_h2d_full_qsa
            # 1. Pre-QSA Zip-Megakernel (HC_attn + QKV_Idx_proj + GemmaNorm + mRoPE64!)
            if use_coop:
                ext.zip_q38_layer_qsa_pre_coop(
                    R_1d, pos_1d, attn_hc_norm, attn_hc_down, attn_hc_up,
                    qkv_idx_zf, q_norm_w, k_norm_w, idx_q_norm_w, cos_sin_cache,
                    scratch.g_rn, scratch.g_partials, scratch.g_lora, scratch.g_s_attn,
                    scratch.g_x, scratch.g_proj,
                    scratch.qsa_q, scratch.qsa_gate, scratch.qsa_k, scratch.qsa_v,
                    scratch.qsa_idx_q, scratch.qsa_idx_k,
                )
            else:
                ext.zip_q38_layer_qsa_pre_opt(
                    R_1d, pos_1d, attn_hc_norm, attn_hc_down, attn_hc_up,
                    qkv_idx_zf, q_norm_w, k_norm_w, idx_q_norm_w, cos_sin_cache,
                    scratch.g_rn, scratch.g_partials, scratch.g_s_attn,
                    scratch.g_x, scratch.g_proj,
                    scratch.qsa_q, scratch.qsa_gate, scratch.qsa_k, scratch.qsa_v,
                    scratch.qsa_idx_q, scratch.qsa_idx_k,
                )
            # 2. QSA Sparse Attention Backend (supports BOTH ZipKV4 tiered backend AND vanilla FreeToken QSA!)
            backend = get_global_ctx().attn_backend
            if hasattr(backend, "qsa_forward_zip_megakernel"):
                attn_o, already_gated = backend.qsa_forward_zip_megakernel(
                    scratch.qsa_q, scratch.qsa_k, scratch.qsa_v,
                    scratch.qsa_idx_q, scratch.qsa_idx_k, scratch.qsa_gate,
                    idx_k_norm_w, idx_eps, layer_id, batch,
                )
            else:
                # Pass RAW pre-norm idx_q slice (g_proj[13312:13824]) to vanilla qsa_forward
                raw_iq = scratch.g_proj[13312:13824].view(1, 4, 128)
                raw_ik = scratch.qsa_idx_k.view(1, 128)
                idx_in = QSAIndexerInputs(
                    q=raw_iq, k=raw_ik,
                    q_norm_weight=idx_q_norm_w, k_norm_weight=idx_k_norm_w, eps=idx_eps,
                )
                attn_o = backend.qsa_forward(
                    scratch.qsa_q.view(1, 24, 256),
                    scratch.qsa_k.view(1, 512),
                    scratch.qsa_v.view(1, 512),
                    idx_in, layer_id, batch,
                )
                already_gated = False

            # 3. Post-QSA Zip-Megakernel
            if use_overlap:
                ext.zip_q38_layer_qsa_post_opt_router_only(
                    attn_o.view(-1), scratch.qsa_gate.view(-1), scratch.g_s_attn, R_1d,
                    o_proj_zf, mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf,
                    scratch.g_rn, scratch.g_partials, scratch.g_s_mlp,
                    scratch.g_x, scratch.g_router,
                    not already_gated,
                )
                x_mlp_2d = scratch.g_x.view(1, 2560)
                router_2d = scratch.g_router.view(1, 512)

                def _run_shared_qsa():
                    ext.zip_q38_shared_expert_with_gate(
                        scratch.g_x, shared_gu_zf, shared_gate_w, shared_dn_zf,
                        scratch.g_shared_mid, scratch.g_shared_gate, scratch.g_shared_out,
                    )

                routed = self.mlp.experts.forward_decode_overlapped(
                    x_mlp_2d, router_2d, _run_shared_qsa,
                    prefetch_ev=prefetch_ev, post_h2d_hook=post_h2d_hook,
                    prefetch_shared_plan=prefetch_shared_plan,
                )
                ext.zip_q38_mlp_combine(
                    R_1d, routed.view(-1), scratch.g_shared_out, scratch.g_shared_gate, scratch.g_s_mlp
                )
                return hidden

            if use_coop:
                ext.zip_q38_layer_qsa_post_coop(
                    attn_o.view(-1), scratch.qsa_gate.view(-1), scratch.g_s_attn, R_1d,
                    o_proj_zf, mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf, shared_gu_zf, shared_gate_w,
                    scratch.g_rn, scratch.g_partials, scratch.g_lora, scratch.g_s_mlp,
                    scratch.g_x, scratch.g_router, scratch.g_shared_mid, scratch.g_shared_gate,
                    not already_gated, True,
                )
            else:
                ext.zip_q38_layer_qsa_post_opt(
                    attn_o.view(-1), scratch.qsa_gate.view(-1), scratch.g_s_attn, R_1d,
                    o_proj_zf, mlp_hc_norm, mlp_hc_down, mlp_hc_up,
                    router_zf, shared_gu_zf, shared_gate_w,
                    scratch.g_rn, scratch.g_partials, scratch.g_s_mlp,
                    scratch.g_x, scratch.g_router, scratch.g_shared_mid, scratch.g_shared_gate,
                    not already_gated,
                )
            # 4. Routed MoE + Shared Down + MLP Combine!
            x_mlp_2d = scratch.g_x.view(1, 2560)
            router_2d = scratch.g_router.view(1, 512)
            ext.zip_q38_shared_down(scratch.g_shared_mid, shared_dn_zf, scratch.g_shared_out)
            routed = self.mlp.experts.forward(hidden_states=x_mlp_2d, router_logits=router_2d)
            ext.zip_q38_mlp_combine(
                R_1d, routed.view(-1), scratch.g_shared_out, scratch.g_shared_gate, scratch.g_s_mlp
            )
            return hidden

        layer.forward = types.MethodType(_qsa_layer_forward, layer)


def attach_q38_zip_mega(model, config, device: torch.device) -> dict[str, Any]:
    """Compress all BF16 dense weights of Qwen4Exp / Qwen4MoE to lossless ZipFloat and attach
    decode hooks (full megakernel on H=2560 Qwen3.8, register-fused ZipFloat + Fused QSA +
    Shared/Hit-First overlap on H=2048 Qwen4-35B-A3B). Call BEFORE ``_weights_bytes`` / cache budgeting!"""
    if getattr(config.model_config, "model_type", "") not in (
        "qwen4_exp", "qwen3_next", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"
    ):
        # Check class name fallback (e.g. Qwen4ExpForCausalLM or multimodal wrapper)
        inner = getattr(model, "language_model", model)
        if not hasattr(inner, "model") or not hasattr(inner.model, "hyper_connection_mixer"):
            logger.warning("FREETOKEN_Q38_ZIP_MEGA=1 ignored: model is not Qwen4Exp/Qwen4Moe")
            return {}
    lm = getattr(model, "language_model", model)
    H = int(config.model_config.hidden_size)
    is_q38_mega = (H == 2560 and int(config.model_config.num_qo_heads) == 24)
    ext = load_zip_mega_ext()
    scratch = _ZipScratchPool(device, dtype=torch.bfloat16, hidden_size=H)

    mode = os.getenv("FREETOKEN_Q38_ZIP_MEGA_MODE", "opt").strip().lower()
    use_coop = (mode == "coop")
    raw_total = 0
    comp_total = 0

    all_layers = lm.model.layers.op_list
    for l_idx, layer in enumerate(all_layers):
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            _, rb, cb = _compress_linear_op(ext, hc.input_mix_weight_down_block_inject, scratch)
            raw_total += rb; comp_total += cb
            _, rb, cb = _compress_linear_op(ext, hc.input_mix_weight_up, scratch, perm_hc_up=is_q38_mega)
            raw_total += rb; comp_total += cb

        if layer._is_linear:
            assert not layer.linear_attn._split_in_proj, "ZipInfer dense megakernel requires merged GDN in_proj (BF16 dense)"
            _, rb, cb = _compress_linear_op(ext, layer.linear_attn.in_proj, scratch)
            raw_total += rb; comp_total += cb
            _, rb, cb = _compress_linear_op(ext, layer.linear_attn.out_proj, scratch)
            raw_total += rb; comp_total += cb
        else:
            _, rb, cb = _compress_qsa_qkv_and_indexer(ext, layer.self_attn, scratch)
            raw_total += rb; comp_total += cb
            _, rb, cb = _compress_linear_op(ext, layer.self_attn.o_proj, scratch)
            raw_total += rb; comp_total += cb

        # MoE dense weights: router (Split-K=4 blk=640 in Q38 opt / blk=512 in Qwen4 H=2048) + shared expert
        router_blk = (640 if not use_coop else 2560) if is_q38_mega else (512 if H == 2048 else None)
        _, rb, cb = _compress_linear_op(ext, layer.mlp.gate, scratch, blk_override=router_blk)
        raw_total += rb; comp_total += cb
        _, rb, cb = _compress_linear_op(ext, layer.mlp.shared_expert.gate_up_proj, scratch)
        raw_total += rb; comp_total += cb
        _, rb, cb = _compress_linear_op(ext, layer.mlp.shared_expert.down_proj, scratch)
        raw_total += rb; comp_total += cb

    if is_q38_mega:
        for l_idx, layer in enumerate(all_layers):
            nxt_layer = all_layers[l_idx + 1] if (l_idx + 1) < len(all_layers) else None
            _attach_layer_decode_megakernel(ext, layer, scratch, mode=mode, next_layer=nxt_layer)

    # Final hyper_connection_mixer (use_combine=False)
    fhc = lm.model.hyper_connection_mixer
    zf_fdown, rb, cb = _compress_linear_op(ext, fhc.input_mix_weight_down, scratch)
    raw_total += rb; comp_total += cb
    zf_fup, rb, cb = _compress_linear_op(ext, fhc.input_mix_weight_up, scratch, perm_hc_up=is_q38_mega)
    raw_total += rb; comp_total += cb
    if is_q38_mega:
        fhc_norm = fhc.hc_norm.weight.contiguous()
        orig_fhc_mix = fhc.mix

        def _final_hc_mix(self, R: torch.Tensor):
            if R.shape[0] == 1 and R.is_cuda:
                if use_coop:
                    ext.zip_q38_final_hc_mix_coop(
                        R.view(-1), fhc_norm, zf_fdown, zf_fup,
                        scratch.g_rn, scratch.g_partials, scratch.g_lora, scratch.x_final,
                    )
                else:
                    ext.zip_q38_final_hc_mix_opt(
                        R.view(-1), fhc_norm, zf_fdown, zf_fup,
                        scratch.g_rn, scratch.g_partials, scratch.x_final,
                    )
                return scratch.x_final.view(1, 2560), None
            return orig_fhc_mix(R)

        fhc.mix = types.MethodType(_final_hc_mix, fhc)

    # LM head (only if not tied & CUDA BF16)
    if getattr(lm, "lm_head", None) is not None and getattr(lm.lm_head, "weight", None) is not None:
        _, rb, cb = _compress_lm_head(ext, lm.lm_head, scratch)
        raw_total += rb; comp_total += cb

    lm._zip_mega_scratch = scratch
    gc.collect()
    torch.cuda.empty_cache()

    scratch_bytes = scratch.w_scratch.numel() * scratch.w_scratch.element_size()
    net_saved = raw_total - comp_total - scratch_bytes
    tag = f"Q38 coop_grid={ext.zip_q38_gdn_coop_grid()}" if is_q38_mega else f"Qwen4-H{H}"
    logger.info_rank0(
        f"OS-ZipFloat ({tag}) attached: dense BF16 {raw_total / 2**30:.2f} -> {comp_total / 2**30:.2f} GiB "
        f"({raw_total / max(comp_total, 1):.3f}x lossless) + {scratch_bytes / 2**20:.0f} MiB scratch "
        f"=> NET +{net_saved / 2**30:.2f} GiB VRAM freed!"
    )
    return {
        "raw_gib": raw_total / 2**30,
        "comp_gib": comp_total / 2**30,
        "ratio": raw_total / max(comp_total, 1),
        "net_saved_gib": net_saved / 2**30,
    }
