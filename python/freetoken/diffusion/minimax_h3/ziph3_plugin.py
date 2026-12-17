"""Zero-invasive ZipH3 plugin for SGLang 0.5.23 MiniMax-H3 (no site-packages edits).

Unifies three complementary acceleration layers:
  1. ZipTC GEMM (ZIPH3_GEMM=plain|topk64|topk32|bk64_topk64|auto):
     Online zero-calibration block-aligned INT8 quantization (1.016 B/elem = 1.97x smaller!)
     packed via zero-copy `.view(torch.bfloat16)` into native LayerwiseOffloadManager,
     running Zero-Spill MAGIC_I INT8->INT32 TC + Compact Zero-Duplicate Top-K epilogue.
  2. ZipTC Attention (ZIPH3_ATTN=v3_bk64|v3_bk128|sage + ZIPH3_ATTN_ANCHOR=k):
     High-throughput ZipTC Attn V3 (368 TFLOPS, 2.25x vs FA2) with optional Trajectory-Anchored
     exact FA2 on the first k high-noise chaotic steps for ultra-high PSNR/SSIM near-lossless fidelity.
  3. ZipMega L0 Bit-Exact Text Encoder Offload (ZIPH3_ZIPFLOAT_TE=1):
     Reuses prebuilt ZipFloat lossless cache for Qwen3-VL-32B (-22% text encode, bit-exact).
  4. Optional ZipTC Video VAE (ZIPH3_VAE=1) and 2-GPU ZipPipe-Ring2 INT8 KV Ring (ZIPH3_RING_V3=1).
"""
from __future__ import annotations

import atexit
import gc
import itertools
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
ZIPTC_REPO = os.environ.get("ZIPH3_ZIPTC_REPO", "")
H3_SCRIPTS = os.environ.get("ZIPH3_H3_SCRIPTS", "")
SAGE_PKGS = os.environ.get("ZIPH3_SAGE_PKGS", "")
DEFAULT_ZF_CACHE = os.environ.get("ZIPH3_ZF_CACHE", os.path.expanduser("~/.cache/zipinfer/h3_zf_te"))

for _p in (ZIPTC_REPO, H3_SCRIPTS):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

_INSTALLED = False
_STEP_STATE = {"step_idx": 0, "last_t": None, "layer_idx": 0}
_ATTN_STATS = {"v3_calls": 0, "v5_calls": 0, "exact_calls": 0, "ring_v3_calls": 0, "ring_v5_calls": 0}
_GEMM_STATS = {"quantized_layers": 0, "raw_bytes": 0, "zip_bytes": 0}
_TDM_STATE = {"active": False, "pending": [], "orig_prefetch": None, "flushes": 0, "deferred": 0}
_PRECOMP_COLMAX = {"qkv": False, "fc1": False}
_PREQUANT_QKV = {"ws": None}


def _tdm_flush_pending() -> None:
    """Execute all deferred offload weight prefetches right after ZipPipe-SHM DMA finishes."""
    pend = _TDM_STATE["pending"]
    if not pend:
        return
    orig = _TDM_STATE["orig_prefetch"]
    items = list(pend)
    pend.clear()
    _TDM_STATE["flushes"] += 1
    for mgr, idx in items:
        orig(mgr, idx, non_blocking=True)


def _log(msg: str) -> None:
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    print(f"[ziph3 r{rank}] {msg}", flush=True)


def _get_ziptc_device():
    import torch
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


_BK_OP_REG = False


def _ziptc_chunked_linear(x, qw, sw, bias, bk: int, ko: int, m_chunk: int = 8192, precomputed_colmax: bool = False):
    import torch
    from ziph3_bk128 import get_re, get_arena

    orig_shape = x.shape
    N, K = qw.shape[0], qw.shape[1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.size(0)
    re = get_re()
    out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    if M <= 4:
        re.real_gemv_decode_into(x2, qw, sw, out, bk)
    else:
        arena = get_arena(x2.device)
        use_ko = ko if (ko > 0 and M >= 64) else 0
        for start in range(0, M, m_chunk):
            end = min(M, start + m_chunk)
            xc = x2[start:end]
            mc = end - start
            oc = out[start:end]
            ws = arena.slice_ws(mc, N, K, bk, use_ko)
            if use_ko > 0:
                use_pre = bool(precomputed_colmax and start == 0 and end == M)
                re.real_gemm_topk_compact_into(xc, qw, sw, ws, oc, bk, use_ko, use_pre, -1, -1)
            else:
                re.real_gemm_into(xc, qw, sw, ws, oc, bk, -1, -1)
    if bias is not None:
        out.add_(bias)
    return out.view(*orig_shape[:-1], N)


_BK_SWIGLU_ACT_BUF: dict[int, "torch.Tensor"] = {}


def _ziptc_bk_fused_swiglu_linear(gate_up, qw, sw, bk: int, ko: int, m_chunk: int = 16384):
    import torch
    from ziph3_bk128 import get_re, get_arena

    orig_shape = gate_up.shape
    N, K = qw.shape[0], qw.shape[1]
    gu2 = gate_up.reshape(-1, 2 * K)
    if not gu2.is_contiguous():
        gu2 = gu2.contiguous()
    M = gu2.size(0)
    re = get_re()
    arena = get_arena(gu2.device)
    out = torch.empty((M, N), device=gu2.device, dtype=torch.bfloat16)
    use_ko = ko if (ko > 0 and M >= 64) else 0
    dev_idx = gu2.device.index if gu2.device.index is not None else 0

    for start in range(0, M, m_chunk):
        end = min(M, start + m_chunk)
        mc = end - start
        guc = gu2[start:end]
        oc = out[start:end]
        gate = guc[:, :K]
        up = guc[:, K:]
        ws = arena.slice_ws(mc, N, K, bk, use_ko)
        if use_ko > 0:
            need = mc * K
            ab = _BK_SWIGLU_ACT_BUF.get(dev_idx)
            if ab is None or ab.numel() < need:
                ab = torch.empty((need,), device=gu2.device, dtype=torch.bfloat16)
                _BK_SWIGLU_ACT_BUF[dev_idx] = ab
            act = ab[:need].view(mc, K)
            re.fused_swiglu_colmax_into(gate, up, act, ws[2])
            re.real_gemm_topk_compact_into(act, qw, sw, ws, oc, bk, use_ko, True, -1, -1)
        else:
            re.fused_swiglu_quant_into(gate, up, ws[0], ws[1], bk)
            empty_c = torch.empty((0,), device=gu2.device, dtype=torch.bfloat16)
            re.real_gemm_prequant_into(ws[0], ws[1], qw, sw, empty_c, empty_c, ws[9], oc, bk, -1, -1)
    return out.view(*orig_shape[:-1], N)


def _register_bk_op():
    global _BK_OP_REG
    if _BK_OP_REG:
        return
    _BK_OP_REG = True
    import torch

    @torch.library.custom_op(
        "ziph3::bk_linear",
        mutates_args=(),
        schema="(Tensor x, Tensor qw_bf16, Tensor sw, Tensor? bias, int N, int K, int bk, int ko, int m_chunk) -> Tensor",
    )
    def bk_linear_op(x, qw_bf16, sw, bias, N, K, bk, ko, m_chunk):
        qw = qw_bf16.view(torch.int8).view(N, K)
        return _ziptc_chunked_linear(x, qw, sw, bias, bk, ko, m_chunk=m_chunk)

    @bk_linear_op.register_fake
    def _(x, qw_bf16, sw, bias, N, K, bk, ko, m_chunk):
        return torch.empty((*x.shape[:-1], N), device=x.device, dtype=torch.bfloat16)

    @torch.library.custom_op(
        "ziph3::bk_swiglu_linear",
        mutates_args=(),
        schema="(Tensor gate_up, Tensor qw_bf16, Tensor sw, int N, int K, int bk, int ko, int m_chunk) -> Tensor",
    )
    def bk_swiglu_op(gate_up, qw_bf16, sw, N, K, bk, ko, m_chunk):
        qw = qw_bf16.view(torch.int8).view(N, K)
        return _ziptc_bk_fused_swiglu_linear(gate_up, qw, sw, bk, ko, m_chunk=m_chunk)

    @bk_swiglu_op.register_fake
    def _(gate_up, qw_bf16, sw, N, K, bk, ko, m_chunk):
        return torch.empty((*gate_up.shape[:-1], N), device=gate_up.device, dtype=torch.bfloat16)


def _select_gemm_cfg(mode: str, mod_name: str, N: int, K: int) -> tuple[int, int] | None:
    """Return (bk, ko) for an eligible linear layer, or None to keep BF16.

    bk conventions:
      -16 : ZipScale-FP16 (330-TF HMMA.F16.F16 + K_chunk=512 FP32 acc, 0-bit mantissa loss)
      -12 : ZipMP 4-Pipe (1x INT8 + 2x 2:4 SpINT4 + 1-2% BF16 peel; ko=0 per-row, ko=256 G=256)
       -4 : ZipH3 2S-FWHT PerRow INT4 (800-905 TOPS)
        0 : ZipH3 FastPerRow INT8 (480-500 TOPS)
      > 0 : ZipH3 Bk-aligned INT8 (bk=64 or 128, ko=0/32/64 Top-K BF16 residual)
    """
    low = mod_name.lower()
    if not any(tag in low for tag in ("qkv_proj", "out_proj", "fc1", "fc2")):
        return None
    if "adaln" in low or "final_layer" in low or "patch_proj" in low or "condition_proj" in low:
        return None

    if mode.startswith("zipscale"):
        if N < 512 or K < 512 or (K % 64 != 0) or (N % 2 != 0):
            return None
        if mode in ("zipscale", "zipscale_all"):
            return (-16, 0)
        return None

    if mode.startswith("zipmp"):
        if N < 512 or K < 512 or (N % 128 != 0) or (K % 128 != 0):
            return None
        if mode in ("zipmp", "zipmp_dualspw"):
            return (-12, 0)
        if mode == "zipmp_g256":
            return (-12, 256) if (K % 256 == 0) else (-12, 0)
        return None

    if mode.startswith("mp_"):
        if N < 512 or K < 512 or (N % 256 != 0) or (K % 64 != 0):
            if N >= 512 and K >= 512 and (N % 128 == 0) and (K % 128 == 0):
                return (128, 64)
            return None
        bk128_ok = (K % 128 == 0)
        if mode == "mp_zipscale_ultrafid":
            # Layer 0 (outlier bomb) protected with 0-bit-mantissa-loss ZipScale-FP16;
            # Layers 1..49 run P6+++ UltraFid INT8!
            if "blocks.0." in low:
                return (-16, 0)
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            if "out_proj" in low:
                return (128, 0) if bk128_ok else (0, 0)
            return (0, 0)
        if mode == "mp_zipmp_ultrafid":
            # Layer 0 & SwiGLU fc2 run 4-Pipe ZipMP (INT8 + 2:4 SpINT4 + BF16 peel);
            # qkv/out/fc1 run high-throughput INT8!
            if ("blocks.0." in low or "fc2" in low) and bk128_ok:
                return (-12, 0)
            if "qkv_proj" in low:
                return (128, 64) if bk128_ok else (0, 64)
            if "out_proj" in low:
                return (128, 0) if bk128_ok else (0, 0)
            return (0, 0)
        if mode == "mp_zipscale_int4":
            # Layer 0 protected with ZipScale-FP16; L1..49 qkv+fc1 run 800-TOPS INT4 2S-FWHT
            # (with INT8 anchor/guard), fc2 runs Bk128-TopK64 INT8, out_proj runs PerRow INT8!
            if "blocks.0." in low:
                return (-16, 0)
            if not bk128_ok:
                return (0, 64) if ("qkv_proj" in low or "fc2" in low) else (0, 0)
            if "qkv_proj" in low or "fc1" in low:
                return (-4, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "mp_zipscale_int4_all4":
            # Layer 0 protected with ZipScale-FP16; L1..49 all 4 GEMMs run INT4 2S-FWHT (+ INT8 anchor/guard)
            if "blocks.0." in low:
                return (-16, 0)
            return (-4, 0) if bk128_ok else (0, 0)
        return None

    if mode.startswith("int4"):
        if N < 512 or K < 512 or (N % 256 != 0) or (K % 128 != 0):
            if N >= 512 and K >= 512 and (N % 128 == 0) and (K % 128 == 0):
                return (128, 64)
            return None
        if mode == "int4_qkv_only":
            if "qkv_proj" in low:
                return (-4, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "int4_qkv_fc1":
            if "qkv_proj" in low or "fc1" in low:
                return (-4, 0)
            if "fc2" in low:
                return (128, 64)
            return (0, 0)
        if mode == "int4_fc1_only":
            if "fc1" in low:
                return (-4, 0)
            if "out_proj" in low:
                return (0, 0)
            return (128, 64)
        if mode == "int4_out_fc1":
            if "out_proj" in low or "fc1" in low:
                return (-4, 0)
            return (128, 64)
        if mode == "int4_out_fc1_fc2_plain":
            if "qkv_proj" in low:
                return (128, 64)
            return (-4, 0)
        if mode == "int4_out_fc1_fc2_topk64":
            if "qkv_proj" in low:
                return (128, 64)
            if "fc2" in low:
                return (-4, 64)
            return (-4, 0)
        if mode == "int4_all4_plain":
            return (-4, 0)
        if mode == "int4_all4_topk64":
            if "qkv_proj" in low or "fc2" in low:
                return (-4, 64)
            return (-4, 0)
        return None

    if mode.startswith("perrow"):
        if N < 512 or K < 512 or (N % 256 != 0) or (K % 64 != 0):
            # Fallback to bk=128 if N % 256 != 0
            if N >= 512 and K >= 512 and (N % 128 == 0) and (K % 128 == 0):
                return (128, 64)
            return None
        bk128_ok = (K % 128 == 0)
        if mode == "perrow_plain":
            return (0, 0)
        if mode == "perrow_topk64":
            return (0, 64)
        if mode == "perrow_topk32":
            return (0, 32)
        if mode == "perrow_auto":
            # Protect qkv_proj & fc2 with Top-K64; run out_proj & fc1 at full 473 TOPS Plain!
            if "qkv_proj" in low or "fc2" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_hybrid":
            # qkv/out/fc1 use Per-Row (qkv TopK64, out/fc1 Plain); fc2 uses Bk=128 TopK64!
            if "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            if "qkv_proj" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_hybrid_topk64":
            if "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 64)
        if mode == "perrow_qkv_fc2_bk128":
            # Protect attention QKV (pre-softmax) and MLP fc2 (post-SwiGLU) with Bk=128 TopK64;
            # run out_proj and fc1 with 500-TOPS Per-Row TopK64!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 64)
        if mode == "perrow_l0guard":
            # Eliminate L0 fc1 8.15% PerRow error bomb (8.5x lower!) at +0.06s zero speed cost!
            if "blocks.0." in low or "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 0)
        if mode == "perrow_standalone_ultrafid":
            # 100% self-contained Zero-Inner-Rescale PerRow INT8 + In-Register Top-K64 residual:
            # L0 (1/50 layers) kept exact BF16 to eliminate the L0 outlier bomb; L1..49 all 4 GEMMs
            # run PerRow-TopK64 (+ Fused SwiGLU-TopK64 & Fused DiT Pre-Ops) with zero external deps!
            if "blocks.0." in low:
                return None
            return (0, 64)
        if mode == "perrow_standalone_auto":
            # 100% self-contained speed/fidelity sweet spot: L0 exact BF16; L1..49 qkv/out/fc2
            # PerRow-TopK64 (+ Fused SwiGLU-TopK64), fc1 PerRow-Plain (+ Fused gate+norm2+AdaLN+Quant)!
            if "blocks.0." in low:
                return None
            if "fc1" in low:
                return (0, 0)
            return (0, 64)
        if mode == "perrow_ultrafid":
            # L0 all 4 GEMMs Bk128-TopK64; L1..49 qkv/fc2 Bk128-TopK64, out_proj Bk128-Plain (2x lower residual err!), fc1 PerRow!
            if "blocks.0." in low or "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            if "out_proj" in low:
                return (128, 0) if bk128_ok else (0, 0)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_auto":
            # Protect qkv & fc2 with Bk=128 TopK64; run out_proj & fc1 at full 500-TOPS Per-Row Plain (+ fused gate+norm2+quant)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_plain":
            # Full zero-TopK high-speed: qkv & fc2 use Bk=128 Plain (+ fused SwiGLU->INT8), out & fc1 use Per-Row Plain (+ fused gate+norm2->INT8)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 0) if bk128_ok else (0, 0)
            return (0, 0)
        if mode == "perrow_qkv_plain_fc2_topk32":
            if "qkv_proj" in low:
                return (128, 0) if bk128_ok else (0, 0)
            if "fc2" in low:
                return (128, 32) if bk128_ok else (0, 32)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_topk32":
            if "qkv_proj" in low or "fc2" in low:
                return (128, 32) if bk128_ok else (0, 32)
            return (0, 0)
        if mode == "perrow_qkv_plain_fc2_topk64":
            # qkv uses Bk=128 Plain (+ fused norm1+AdaLN->Bk128 INT8!), out/fc1 use PerRow Plain (+ fused gate+norm2->PerRow INT8!),
            # fc2 uses full Bk=128 TopK64 (+ fused SwiGLU+ColMax)!
            if "qkv_proj" in low:
                return (128, 0) if bk128_ok else (0, 0)
            if "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 0)
        if mode == "perrow_qkv_fc2_bk128_fc1plain":
            # Protect qkv & fc2 with Bk=128 TopK64, out_proj with Per-Row TopK64, fc1 with Per-Row Plain (+ fused gate+norm2+quant)!
            if "qkv_proj" in low or "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            if "out_proj" in low:
                return (0, 64)
            return (0, 0)
        if mode == "perrow_fc1_only":
            if "fc1" in low:
                return (0, 64)
            return (128, 64) if bk128_ok else (0, 64)
        if mode == "perrow_hybrid_topk128":
            if "fc2" in low:
                return (128, 64) if bk128_ok else (0, 64)
            return (0, 128)
        return None

    bk = 64 if "bk64" in mode else 128
    if N < 512 or K < 512 or (N % 128 != 0) or (K % bk != 0):
        return None
    if mode == "plain":
        return (128, 0)
    if mode == "topk64":
        return (128, 64)
    if mode == "topk32":
        return (128, 32)
    if mode == "bk64_topk64":
        return (64, 64)
    if mode == "bk64_plain":
        return (64, 0)
    if mode == "auto":
        if "qkv_proj" in low or "fc2" in low:
            return (128, 64)
        return (128, 0)
    return None


def _quantize_dit_module_online(module, mode: str) -> None:
    """Convert eligible DiT LinearBase layers to ZipTC (qw.view(bf16), sw) BEFORE offload consolidation."""
    import torch
    import torch.nn as nn

    if getattr(module, "_ziph3_gemm_quantized", False):
        return
    t0 = time.perf_counter()
    dev = _get_ziptc_device()
    perrow_mod = None
    if mode.startswith(("perrow", "int4", "mp_")):
        from ziph3_perrow import get_perrow_mod
        perrow_mod = get_perrow_mod()
    int4_sigma = float(os.environ.get("ZIPH3_INT4_SIGMA", "2.8"))
    if mode.startswith("int4") or "int4" in mode:
        from ziph3_int4 import prepare_weight_int4_2sfwht
    if "zipscale" in mode:
        from ziph3_mp_gemm import prepare_weight_zipscale
    if "zipmp" in mode:
        from ziph3_mp_gemm import prepare_weight_zipmp
    n_conv = 0
    raw_b = 0
    zip_b = 0

    for mod_name, sub in module.named_modules():
        w_param = getattr(sub, "weight", None)
        if not isinstance(w_param, nn.Parameter):
            continue
        if w_param.ndim != 2 or w_param.dtype != torch.bfloat16:
            continue
        N, K = int(w_param.shape[0]), int(w_param.shape[1])
        cfg = _select_gemm_cfg(mode, mod_name, N, K)
        if cfg is None:
            continue
        bk, ko = cfg
        orig_dev = w_param.device
        w_gpu = w_param.data.to(device=dev, dtype=torch.bfloat16, non_blocking=False).contiguous()
        extra_b = 0
        if bk == -16:
            w_f16, e_w = prepare_weight_zipscale(w_gpu)
            del w_gpu
            qw_bf16_view = w_f16.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = e_w.view(torch.bfloat16).to(device=orig_dev).contiguous()
            del w_f16, e_w
            raw_b += N * K * 2
            zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2
            sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
            sub.register_parameter("zipscale_ew", nn.Parameter(sw_host, requires_grad=False))
        elif bk == -12:
            w_hi8, w_lo4_sp, w_lo4_meta, w_top4_sp, w_top4_meta, sw_mp = prepare_weight_zipmp(w_gpu, group_size=ko)
            del w_gpu
            qw_bf16_view = w_hi8.view(torch.bfloat16).to(device=orig_dev).contiguous()
            lo4_sp_h = w_lo4_sp.view(torch.bfloat16).to(device=orig_dev).contiguous()
            lo4_meta_h = w_lo4_meta.view(torch.bfloat16).to(device=orig_dev).contiguous()
            top4_sp_h = w_top4_sp.view(torch.bfloat16).to(device=orig_dev).contiguous()
            top4_meta_h = w_top4_meta.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_mp_h = sw_mp.view(torch.bfloat16).to(device=orig_dev).contiguous()
            del w_hi8, w_lo4_sp, w_lo4_meta, w_top4_sp, w_top4_meta, sw_mp
            raw_b += N * K * 2
            zip_b += sum(t.numel() * 2 for t in (qw_bf16_view, lo4_sp_h, lo4_meta_h, top4_sp_h, top4_meta_h, sw_mp_h))
            sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
            sub.register_parameter("zipmp_w_lo4_sp", nn.Parameter(lo4_sp_h, requires_grad=False))
            sub.register_parameter("zipmp_w_lo4_meta", nn.Parameter(lo4_meta_h, requires_grad=False))
            sub.register_parameter("zipmp_w_top4_sp", nn.Parameter(top4_sp_h, requires_grad=False))
            sub.register_parameter("zipmp_w_top4_meta", nn.Parameter(top4_meta_h, requires_grad=False))
            sub.register_parameter("zipmp_sw", nn.Parameter(sw_mp_h, requires_grad=False))
        elif bk == -4:
            qw_gpu, sw_gpu = prepare_weight_int4_2sfwht(w_gpu, sigma_mult=int4_sigma)
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            need_w8 = (
                (ko > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_ANCHOR", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_BACK", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_FIRST", "0")) > 0)
                or (int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_LAST", "0")) > 0)
            )
            if need_w8:
                qw8_gpu, sw8_gpu = perrow_mod.prepare_weight_perrow(w_gpu)
                w8_host = qw8_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
                sw8_host = sw8_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
                sub.register_parameter("ziptc_w8", nn.Parameter(w8_host, requires_grad=False))
                sub.register_parameter("ziptc_sw8", nn.Parameter(sw8_host, requires_grad=False))
                extra_b = w8_host.numel() * 2 + sw8_host.numel() * 2
                del qw8_gpu, sw8_gpu
            del w_gpu, qw_gpu, sw_gpu
            raw_b += N * K * 2
            zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2 + extra_b
            sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
            sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))
        elif bk == 0:
            qw_gpu, sw_gpu = perrow_mod.prepare_weight_perrow(w_gpu)
            del w_gpu
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            # Pack float32 sw [N] as zero-copy bfloat16 [2*N] so native offload streams it uniformly!
            sw_host = sw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            del qw_gpu, sw_gpu
            raw_b += N * K * 2
            zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2
            sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
            sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))
        else:
            from ziph3_bk128 import prepare_weight_ziptc
            qw_gpu, sw_gpu = prepare_weight_ziptc(w_gpu, bk=bk)
            del w_gpu
            qw_bf16_view = qw_gpu.view(torch.bfloat16).to(device=orig_dev).contiguous()
            sw_host = sw_gpu.to(device=orig_dev, dtype=torch.bfloat16).contiguous()
            del qw_gpu, sw_gpu
            raw_b += N * K * 2
            zip_b += qw_bf16_view.numel() * 2 + sw_host.numel() * 2
            sub.weight = nn.Parameter(qw_bf16_view, requires_grad=False)
            sub.register_parameter("ziptc_sw", nn.Parameter(sw_host, requires_grad=False))

        low = mod_name.lower()
        role = "qkv" if "qkv_proj" in low else ("out" if "out_proj" in low else ("fc1" if "fc1" in low else "fc2"))
        sub._ziptc_meta = (N, K, bk, ko, role)
        n_conv += 1

    torch.cuda.empty_cache()
    gc.collect()
    module._ziph3_gemm_quantized = True
    _GEMM_STATS["quantized_layers"] += n_conv
    _GEMM_STATS["raw_bytes"] += raw_b
    _GEMM_STATS["zip_bytes"] += zip_b
    dt = time.perf_counter() - t0
    _log(
        f"ZipTC online quantized {n_conv} DiT layers (mode={mode}) in {dt:.2f}s: "
        f"{raw_b / 2**30:.2f} GiB -> {zip_b / 2**30:.2f} GiB ({raw_b / max(1, zip_b):.3f}x)"
    )


def _install_gemm_hook(mode: str, sgl_linear=None) -> None:
    if sgl_linear is None:
        from sglang.multimodal_gen.runtime.layers import linear as sgl_linear

    ulm = sgl_linear.UnquantizedLinearMethod
    if not getattr(ulm.apply, "_ziph3_patched", False):
        orig_apply = ulm.apply
        _register_bk_op()
        if mode.startswith(("perrow", "int4", "mp_")):
            from ziph3_perrow import register_perrow_ops
            register_perrow_ops()

        def patched_apply(self, layer, x, bias=None):
            meta = getattr(layer, "_ziptc_meta", None)
            if meta is None:
                return orig_apply(self, layer, x, bias)
            N, K, bk, ko, role = meta
            m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "8192"))
            # Skip profiler marks when torch.compile is tracing to keep graph clean!
            if not torch.compiler.is_compiling():
                from ziph3_profiler import PROF
                prof_on = PROF.active
                if prof_on:
                    PROF.mark(f"gemm_{role}_s")
            else:
                prof_on = False

            pre_cm = False
            if role in _PRECOMP_COLMAX and _PRECOMP_COLMAX[role]:
                pre_cm = True
                _PRECOMP_COLMAX[role] = False

            pre_qkv_ws = None
            if role == "qkv" and _PREQUANT_QKV["ws"] is not None:
                pre_qkv_ws = _PREQUANT_QKV["ws"]
                _PREQUANT_QKV["ws"] = None

            if bk == -16:
                from ziph3_mp_gemm import zipscale_chunked_linear
                out = zipscale_chunked_linear(x, layer.weight, layer.zipscale_ew, bias, N, K, m_chunk=m_chunk)
            elif bk == -12:
                from ziph3_mp_gemm import zipmp_chunked_linear
                pf = float(os.environ.get("ZIPH3_ZIPMP_PEEL", "0.01" if ko == 256 else "0.02"))
                out = zipmp_chunked_linear(
                    x,
                    layer.weight,
                    layer.zipmp_w_lo4_sp,
                    layer.zipmp_w_lo4_meta,
                    layer.zipmp_w_top4_sp,
                    layer.zipmp_w_top4_meta,
                    layer.zipmp_sw,
                    bias,
                    N,
                    K,
                    group_size=ko,
                    peel_frac=pf,
                    m_chunk=m_chunk,
                )
            elif bk == -4:
                g_anchor = int(os.environ.get("ZIPH3_INT4_GEMM_ANCHOR", "0"))
                g_back = int(os.environ.get("ZIPH3_INT4_GEMM_BACK", "0"))
                g_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                g_guard_first = int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_FIRST", "0"))
                g_guard = int(os.environ.get("ZIPH3_INT4_GEMM_GUARD_LAST", "0"))
                sidx = _STEP_STATE["step_idx"]
                lidx = _STEP_STATE["layer_idx"]
                use_w8_anchor = (
                    hasattr(layer, "ziptc_w8")
                    and (
                        (g_anchor > 0 and sidx < g_anchor)
                        or (g_back > 0 and sidx >= (g_steps - g_back))
                        or (g_guard_first > 0 and lidx < g_guard_first)
                        or (g_guard > 0 and lidx >= (50 - g_guard))
                    )
                )
                if use_w8_anchor:
                    anc_ko = 64 if role in ("qkv", "fc2") else 0
                    out = torch.ops.ziph3.perrow_linear(x, layer.ziptc_w8, layer.ziptc_sw8, bias, N, K, anc_ko, m_chunk)
                else:
                    from ziph3_int4 import int4_2sfwht_linear
                    out = int4_2sfwht_linear(
                        x, layer.weight, layer.ziptc_sw, bias, N, K, ko,
                        w8_bf16=getattr(layer, "ziptc_w8", None),
                        sw8_bf16=getattr(layer, "ziptc_sw8", None),
                        m_chunk=m_chunk,
                    )
            elif bk == 0:
                if pre_cm and not torch.compiler.is_compiling():
                    from ziph3_perrow import _perrow_linear_impl
                    out = _perrow_linear_impl(x, layer.weight, layer.ziptc_sw, bias, N, K, ko, m_chunk, precomputed_colmax=True)
                else:
                    out = torch.ops.ziph3.perrow_linear(x, layer.weight, layer.ziptc_sw, bias, N, K, ko, m_chunk)
            else:
                if pre_qkv_ws is not None and not torch.compiler.is_compiling():
                    from ziph3_bk128 import get_re
                    qw = layer.weight.view(torch.int8).view(N, K)
                    out = torch.empty((x.shape[0], N), device=x.device, dtype=torch.bfloat16)
                    empty_c = torch.empty((0,), device=x.device, dtype=torch.bfloat16)
                    get_re().real_gemm_prequant_into(pre_qkv_ws[0], pre_qkv_ws[1], qw, layer.ziptc_sw, empty_c, empty_c, pre_qkv_ws[9], out, bk, -1, -1)
                    if bias is not None:
                        out.add_(bias)
                elif pre_cm and not torch.compiler.is_compiling():
                    qw = layer.weight.view(torch.int8).view(N, K)
                    out = _ziptc_chunked_linear(x, qw, layer.ziptc_sw, bias, bk, ko, m_chunk=m_chunk, precomputed_colmax=True)
                else:
                    out = torch.ops.ziph3.bk_linear(x, layer.weight, layer.ziptc_sw, bias, N, K, bk, ko, m_chunk)

            if prof_on:
                from ziph3_profiler import PROF
                PROF.mark(f"gemm_{role}_e")
            return out

        import torch
        patched_apply._ziph3_patched = True
        ulm.apply = patched_apply
        _log(f"hooked UnquantizedLinearMethod.apply for ZipTC GEMM (mode={mode})")


def _install_vae_ziptc(vae_mod=None) -> None:
    """Optionally quantize MiniMaxH3VideoVAE decoder ViT linear layers to ZipTC."""
    import torch
    import torch.nn as nn
    from ziph3_bk128 import prepare_weight_ziptc
    if vae_mod is None:
        from sglang.multimodal_gen.runtime.models.vaes import minimax_h3 as vae_mod
    MiniMaxH3VideoVAE = vae_mod.MiniMaxH3VideoVAE

    orig_decode = MiniMaxH3VideoVAE.decode
    if getattr(orig_decode, "_ziph3_vae_patched", False):
        return

    def patched_decode(self, z, *args, **kwargs):
        if not getattr(self, "_ziph3_vae_quantized", False):
            t0 = time.perf_counter()
            n_q = 0
            dev = z.device
            for name, sub in self.decoder.named_modules():
                if isinstance(sub, nn.Linear) and sub.weight.ndim == 2:
                    N, K = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                    if N >= 1024 and K >= 1024 and N % 128 == 0 and K % 128 == 0:
                        w_bf16 = sub.weight.data.to(device=dev, dtype=torch.bfloat16).contiguous()
                        qw, sw = prepare_weight_ziptc(w_bf16, bk=128)
                        sub._ziptc_qw = qw
                        sub._ziptc_sw = sw
                        sub._ziptc_orig_fwd = sub.forward

                        def _make_fwd(mod):
                            def _fwd(x):
                                x_in = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
                                b = mod.bias.to(torch.bfloat16) if mod.bias is not None else None
                                out = _ziptc_chunked_linear(x_in, mod._ziptc_qw, mod._ziptc_sw, b, 128, 0, m_chunk=8192)
                                return out.to(x.dtype) if out.dtype != x.dtype else out
                            return _fwd

                        sub.forward = _make_fwd(sub)
                        # Free original weight to save VRAM
                        sub.weight.data = torch.empty((1,), device=dev, dtype=sub.weight.dtype)
                        n_q += 1
            torch.cuda.empty_cache()
            self._ziph3_vae_quantized = True
            _log(f"ZipTC quantized {n_q} Video VAE ViT linear layers in {time.perf_counter() - t0:.2f}s")
        return orig_decode(self, z, *args, **kwargs)

    patched_decode._ziph3_vae_patched = True
    MiniMaxH3VideoVAE.decode = patched_decode
    _log("hooked MiniMaxH3VideoVAE.decode for ZipTC VAE acceleration")


def _install_step_tracker(m=None) -> None:
    """Track current denoising step index cleanly inside MiniMaxH3DiTModel.forward."""
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m

    cls = m.MiniMaxH3DiTModel
    if getattr(cls.forward, "_ziph3_step_patched", False):
        return
    orig_fwd = cls.forward

    def patched_fwd(self, *args, **kwargs):
        # MiniMaxH3DiTModel.forward receives `unique_timesteps` (1.0 - sigma),
        # which monotonically INCREASES from ~0.0 (step 0, highest noise) toward ~1.0!
        t_val = None
        for key in ("unique_timesteps", "timestep", "timesteps", "t"):
            if key in kwargs and kwargs[key] is not None:
                val = kwargs[key]
                try:
                    t_val = float(val.reshape(-1).min().item())
                except Exception:
                    pass
                break
        if t_val is not None:
            prev = _STEP_STATE["last_t"]
            if prev is None or t_val < prev - 1e-4:
                _STEP_STATE["step_idx"] = 0
            elif abs(t_val - prev) > 1e-6:
                _STEP_STATE["step_idx"] += 1
            _STEP_STATE["last_t"] = t_val
            anchor = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
            if anchor > 0 and _STEP_STATE["step_idx"] in (0, anchor - 1, anchor):
                _log(f"step {_STEP_STATE['step_idx']} (t={t_val:.4f}) -> {'EXACT_FA2_ANCHOR' if _STEP_STATE['step_idx'] < anchor else 'ZIPTC_V3'}")
        else:
            try:
                from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
                ct = get_forward_context().current_timestep
                if ct is not None:
                    _STEP_STATE["step_idx"] = int(ct)
            except Exception:
                pass
        from ziph3_profiler import PROF
        PROF.begin_step(_STEP_STATE["step_idx"])
        anchor = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
        tdm_on = (
            os.environ.get("ZIPH3_PCIE_TDM", "1") == "1"
            and os.environ.get("ZIPH3_RING_V3", "0") == "1"
            and _STEP_STATE["step_idx"] >= anchor
        )
        _TDM_STATE["active"] = tdm_on
        _STEP_STATE["layer_idx"] = 0
        try:
            res = orig_fwd(self, *args, **kwargs)
        finally:
            _STEP_STATE["adaln_all"] = None
            _TDM_STATE["active"] = False
            _tdm_flush_pending()
        PROF.end_step(_STEP_STATE["step_idx"])
        return res

    patched_fwd._ziph3_step_patched = True
    cls.forward = patched_fwd

    # Always track MiniMaxH3DiTBlock layer index (0..49) unless fused_blk_fwd already handles it
    blk_cls = m.MiniMaxH3DiTBlock
    if not getattr(blk_cls.forward, "_ziph3_prof_patched", False) and not getattr(blk_cls.forward, "_ziph3_fused_blk_patched", False):
        orig_blk_fwd = blk_cls.forward

        def prof_blk_fwd(self, *args, **kwargs):
            bidx = getattr(self, "_ziph3_blk_idx", None)
            lidx = bidx if bidx is not None else _STEP_STATE["layer_idx"]
            _STEP_STATE["layer_idx"] = lidx
            adaln_all = _STEP_STATE.get("adaln_all")
            if bidx is not None and adaln_all is not None and getattr(self, "preserve_input_for_cache_dit", False):
                kwargs["adaln_params"] = adaln_all[bidx]
            prof_on = False
            if os.environ.get("ZIPH3_PROFILE", "0") == "1":
                from ziph3_profiler import PROF
                if PROF.active:
                    prof_on = True
                    PROF.begin_block(lidx)
            try:
                return orig_blk_fwd(self, *args, **kwargs)
            finally:
                _STEP_STATE["layer_idx"] = lidx + 1
                if prof_on:
                    from ziph3_profiler import PROF
                    PROF.end_block()

        prof_blk_fwd._ziph3_prof_patched = True
        blk_cls.forward = prof_blk_fwd


def _install_attn_hook(attn_mode: str, anchor_steps: int, m=None) -> None:
    """Replace H3 packed attention with ZipTC Attn V3 (or Sage) + Trajectory-Anchored exact FA2 steps."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m

    original = m._minimax_h3_attention_core_impl
    if getattr(original, "_ziph3_attn_patched", False):
        return

    use_sage = attn_mode == "sage"
    bkq = 64 if "64" in attn_mode else 128
    smooth_k = os.environ.get("ZIPH3_ATTN_SMOOTH_K", "1") == "1"
    a3_mod = None
    sage_fn = None

    if use_sage:
        if SAGE_PKGS and SAGE_PKGS not in sys.path:
            sys.path.insert(0, SAGE_PKGS)
        from sageattention import sageattn
        sage_fn = sageattn
    else:
        from ziph3_ring_attn import get_ring_v3_mod, single_gpu_attn_v3_nhd
        get_ring_v3_mod()
        a3_mod = single_gpu_attn_v3_nhd

    ring_v3_enabled = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    ring_v3_fn = None
    if ring_v3_enabled:
        from ziph3_ring_attn import ring_attn_v3_compiled, register_ring_v3_op, set_post_shm_callback
        register_ring_v3_op()
        set_post_shm_callback(_tdm_flush_pending)
        ring_v3_fn = ring_attn_v3_compiled

    def patched(
        attention, q, k, v, *, cu_seqlens, cu_seqlens_host=None,
        max_seqlen, ulysses_active=False, ring_active=False,
        gate_compress=None, subblock_sparse_query_block_mask=None,
    ):
        step_idx = _STEP_STATE["step_idx"]
        # Anchor high-noise initial steps to 100% exact BF16 FA2!
        if step_idx < anchor_steps:
            _tdm_flush_pending()
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        if ulysses_active or gate_compress is not None or subblock_sparse_query_block_mask is not None:
            _tdm_flush_pending()
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        if ring_active:
            if ring_v3_fn is not None and not use_sage and max_seqlen >= 256 and int(attention.head_dim) == 128 and q.dtype == torch.bfloat16:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                ring_ws, _ = get_ring_ctx()
                if attn_mode.startswith("v5_int4") and ring_ws == 2:
                    v5_guard = int(os.environ.get("ZIPH3_V5_GUARD_LAST", "5"))
                    v5_anchor = int(os.environ.get("ZIPH3_V5_ANCHOR", "0"))
                    v5_back = int(os.environ.get("ZIPH3_V5_BACK", "0"))
                    v5_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                    lidx = _STEP_STATE["layer_idx"]
                    in_back = (v5_back > 0) and (step_idx >= (v5_steps - v5_back))
                    if step_idx >= v5_anchor and (not in_back) and lidx < (50 - v5_guard):
                        from ziph3_ring_attn_v5 import ring_attn_v5_varlen
                        _ATTN_STATS["ring_v5_calls"] += 1
                        return ring_attn_v5_varlen(
                            q, k, v, real_seq_len=max_seqlen, ring_ws=ring_ws,
                            full_u4=("full" in attn_mode), smooth_k=smooth_k, smooth_v=True, use_shm_ring=True,
                        )
                _ATTN_STATS["ring_v3_calls"] += 1
                return ring_v3_fn(q, k, v, real_seq_len=max_seqlen, ring_ws=ring_ws, bkq=bkq, smooth_k=smooth_k)
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        total = int(q.shape[0])
        bounds = (
            tuple(int(x) for x in cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(x) for x in cu_seqlens.tolist())
        )
        heads = int(attention.num_heads)
        head_dim = int(attention.head_dim)
        if head_dim != 128 or q.dtype != torch.bfloat16:
            _ATTN_STATS["exact_calls"] += 1
            return original(
                attention, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                ulysses_active=ulysses_active, ring_active=ring_active,
                gate_compress=gate_compress,
                subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        use_v5_1g = False
        if attn_mode.startswith("v5_int4") and not use_sage:
            v5_guard = int(os.environ.get("ZIPH3_V5_GUARD_LAST", "5"))
            v5_anchor = int(os.environ.get("ZIPH3_V5_ANCHOR", "0"))
            v5_back = int(os.environ.get("ZIPH3_V5_BACK", "0"))
            v5_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
            lidx = _STEP_STATE["layer_idx"]
            in_back = (v5_back > 0) and (step_idx >= (v5_steps - v5_back))
            use_v5_1g = (step_idx >= v5_anchor) and (not in_back) and (lidx < (50 - v5_guard))

        out = torch.empty((total, heads, head_dim), dtype=q.dtype, device=q.device)
        did_v5 = False
        for start, stop in itertools.pairwise(bounds):
            seg_len = stop - start
            if seg_len <= 0:
                continue
            if seg_len < 128:
                # Tiny padding tail -> exact SDPA (<0.02 ms)
                qs = q[start:stop].permute(1, 0, 2).unsqueeze(0)
                ks = k[start:stop].permute(1, 0, 2).unsqueeze(0)
                vs = v[start:stop].permute(1, 0, 2).unsqueeze(0)
                o = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
                out[start:stop] = o[0].permute(1, 0, 2)
                continue
            if use_sage:
                qs = q[start:stop].unsqueeze(0)
                ks = k[start:stop].unsqueeze(0)
                vs = v[start:stop].unsqueeze(0)
                out[start:stop] = sage_fn(qs, ks, vs, tensor_layout="NHD", is_causal=False)[0]
            elif use_v5_1g:
                # Single-GPU Direct-NHD V5-Full (566 TFLOPS U4xS4) / V5-H (427 TFLOPS)!
                from ziph3_ring_attn_v5 import single_gpu_attn_v5_nhd
                out[start:stop] = single_gpu_attn_v5_nhd(
                    q[start:stop], k[start:stop], v[start:stop],
                    full_u4=("full" in attn_mode), smooth_k=smooth_k, smooth_v=True,
                )
                did_v5 = True
            else:
                # Self-contained Zero-Copy Direct-NHD V3+++ Continuous-FP32 INT8 Attention!
                out[start:stop] = a3_mod(q[start:stop], k[start:stop], v[start:stop], bkq=bkq, smooth_k=smooth_k)
        if did_v5:
            _ATTN_STATS["v5_calls"] += 1
        else:
            _ATTN_STATS["v3_calls"] += 1
        return out

    patched._ziph3_attn_patched = True
    m._minimax_h3_attention_core_impl = patched
    _log(f"hooked _minimax_h3_attention_core_impl (mode={attn_mode}, anchor_steps={anchor_steps}, smooth_k={smooth_k}, ring_v3={ring_v3_enabled})")

    # Also fuse QK-Norm + 3D NeoX RoPE directly into Ring-V3 quant_q & k_sum (-0.6 ms/layer, zero loss!)
    if ring_v3_enabled and not use_sage and bkq == 128 and os.environ.get("ZIPH3_FUSED_QKROPE", "1") == "1":
        attn_cls = m.MiniMaxH3Attention
        if not getattr(attn_cls._attend, "_ziph3_fused_qkrope", False):
            orig_attend = attn_cls._attend
            from ziph3_ring_attn import ring_attn_v3_varlen

            def fused_attend(
                self, x, q, k, v, *, rope_cache, cu_seqlens, cu_seqlens_host=None,
                max_seqlen, subblock_sparse_query_block_mask=None,
                ulysses_active=False, ring_active=False,
            ):
                step_idx = _STEP_STATE["step_idx"]
                use_v5_here = False
                if attn_mode.startswith("v5_int4"):
                    v5_guard = int(os.environ.get("ZIPH3_V5_GUARD_LAST", "5"))
                    v5_anchor = int(os.environ.get("ZIPH3_V5_ANCHOR", "0"))
                    v5_back = int(os.environ.get("ZIPH3_V5_BACK", "0"))
                    v5_steps = int(os.environ.get("ZIPH3_V5_STEPS", "20"))
                    in_back = (v5_back > 0) and (step_idx >= (v5_steps - v5_back))
                    use_v5_here = (step_idx >= v5_anchor) and (not in_back) and (_STEP_STATE["layer_idx"] < (50 - v5_guard))
                can_fuse_qk = (
                    ring_active
                    and not ulysses_active
                    and not use_v5_here
                    and step_idx >= anchor_steps
                    and rope_cache is not None
                    and subblock_sparse_query_block_mask is None
                    and self._attention_backend_enum != m.AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
                    and max_seqlen >= 256
                    and int(self.head_dim) == 128
                    and q.dtype == torch.bfloat16
                    and q.ndim == 3
                    and not torch.compiler.is_compiling()
                )
                if can_fuse_qk:
                    cos_sin_cache, positions = rope_cache
                    if cos_sin_cache.dtype == torch.bfloat16 and cos_sin_cache.is_contiguous():
                        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx
                        ring_ws, _ = get_ring_ctx()
                        if ring_ws == 2:
                            _ATTN_STATS["ring_v3_calls"] += 1
                            eps_qk = self.q_norm.eps if self.q_norm.eps is not None else 1e-6
                            out = ring_attn_v3_varlen(
                                q, k, v,
                                real_seq_len=max_seqlen,
                                ring_ws=ring_ws,
                                bkq=128,
                                smooth_k=smooth_k,
                                fused_qknorm_rope_args=(self.q_norm.weight, self.k_norm.weight, cos_sin_cache, positions, eps_qk),
                            )
                            return out.reshape(x.shape[0], self.num_heads * self.head_dim)
                return orig_attend(
                    self, x, q, k, v, rope_cache=rope_cache, cu_seqlens=cu_seqlens,
                    cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                    subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_active, ring_active=ring_active,
                )

            fused_attend._ziph3_fused_qkrope = True
            attn_cls._attend = fused_attend
            _log("hooked MiniMaxH3Attention._attend for fused QK-Norm+RoPE+QuantQ+KSum (-0.6 ms/layer)")


def _attach_zipfloat_te(module, component_name: str) -> None:
    """Attach prebuilt L0 bit-exact ZipFloat compressed offload to Text Encoder."""
    cache_root = Path(os.environ.get("ZIPH3_ZF_CACHE", DEFAULT_ZF_CACHE))
    tag = "te_zf_b3_k4096_freq"
    if not (cache_root / tag).is_dir():
        _log(f"ZipFloat TE cache not found at {cache_root / tag}, skipping.")
        return
    os.environ["H3_ZIP_DIT_MODE"] = "load"
    os.environ["H3_ZIP_DIT_CACHE"] = str(cache_root)
    os.environ["H3_ZIP_TE_TAG"] = tag
    from h3prof import zip_plugin as old_zp
    old_zp._attach_module(module, component_name)


def _install_shm_ring_hook(usp_mod=None) -> None:
    """Replace NCCL SHM (4.4 GB/s) inside SGLang's `_ring_attention_varlen` with ZipPipe-SHM (18 GB/s, 100% bit-exact!)."""
    import torch
    if usp_mod is None:
        from sglang.multimodal_gen.runtime.layers import usp as usp_mod

    orig_fn = usp_mod._ring_attention_varlen
    if getattr(orig_fn, "_ziph3_shm_patched", False):
        return

    def patched_ring_varlen(q, k, v, *, attn_impl, real_seq_len: int, ring_ws: int) -> torch.Tensor:
        if ring_ws != 2:
            return orig_fn(q, k, v, attn_impl=attn_impl, real_seq_len=real_seq_len, ring_ws=ring_ws)
        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
        from zippipe_shm import get_shm_ring

        ring_pg = get_sp_group().ring_group
        ring_chunk_len = q.shape[-3]
        _, ring_rank = get_ring_ctx()
        kv0 = torch.stack((k, v)).contiguous()
        nbytes = kv0.numel() * kv0.element_size()
        # Only use ZipPipe-SHM for large KV payloads (>= 1 MiB); fall back for tiny text refiner calls
        if nbytes < 1024 * 1024 or nbytes > 512 * 1024 * 1024:
            return orig_fn(q, k, v, attn_impl=attn_impl, real_seq_len=real_seq_len, ring_ws=ring_ws)

        shm_ring = get_shm_ring(ring_pg, ring_rank, slot_bytes=512 * 1024 * 1024, num_chunks=8)
        kv_bufs = [kv0, torch.empty_like(kv0)]
        cur = 0
        out_acc = None
        lse_acc = None
        shm_pending = False

        for step in range(ring_ws):
            nxt = 1 - cur
            if step < ring_ws - 1:
                shm_ring.start_exchange(kv_bufs[cur], kv_bufs[nxt])
                shm_pending = True

            src_rank = (ring_rank - step) % ring_ws
            remote_used = min(max(real_seq_len - src_rank * ring_chunk_len, 0), ring_chunk_len)
            if remote_used > 0:
                key = kv_bufs[cur][0, ..., :remote_used, :, :]
                value = kv_bufs[cur][1, ..., :remote_used, :, :]
                if q.ndim == 3:
                    step_out, step_lse = attn_impl.forward_ring_kv_chunk(q, key, value)
                else:
                    step_out, step_lse, *_ = attn_impl.forward(
                        q, key, value, attn_metadata=None, return_softmax_lse=True
                    )
                out_acc, lse_acc = usp_mod._ring_merge_attention(out_acc, lse_acc, step_out, step_lse)

            if shm_pending:
                shm_ring.wait_exchange()
                shm_pending = False
                cur = nxt
        return out_acc.to(q.dtype)

    patched_ring_varlen._ziph3_shm_patched = True
    usp_mod._ring_attention_varlen = patched_ring_varlen
    # Also update reference in minimax_h3 if already imported!
    m_h3 = sys.modules.get("sglang.multimodal_gen.runtime.models.dits.minimax_h3")
    if m_h3 is not None and hasattr(m_h3, "_ring_attention_varlen"):
        m_h3._ring_attention_varlen = patched_ring_varlen
    _log("hooked usp._ring_attention_varlen with ZipPipe-SHM full-duplex DMA ring (18 GB/s, bit-exact)")


def _install_mlp_fused_swiglu(m=None) -> None:
    """Fuse MiniMaxH3MLP's `_silu_mul(hidden) -> fc2` into a single SwiGLU+Quant/ColMax+GEMM op."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m
    cls = m.MiniMaxH3MLP
    if getattr(cls.forward, "_ziph3_swiglu_patched", False):
        return
    orig_fwd = cls.forward

    def patched_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        fc2 = self.fc2
        meta = getattr(fc2, "_ziptc_meta", None)
        if meta is None or not x.is_cuda or x.dtype != torch.bfloat16:
            return orig_fwd(self, x)
        N, K, bk, ko, role = meta
        if bk < 0:
            return orig_fwd(self, x)
        hidden, _ = self.fc1(x)
        m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
        if not torch.compiler.is_compiling():
            from ziph3_profiler import PROF
            prof_on = PROF.active
            if prof_on:
                PROF.mark("gemm_fc2_s")
        else:
            prof_on = False
        if bk == 0:
            out = torch.ops.ziph3.perrow_swiglu_linear(hidden, fc2.weight, fc2.ziptc_sw, N, K, ko, m_chunk)
        else:
            out = torch.ops.ziph3.bk_swiglu_linear(hidden, fc2.weight, fc2.ziptc_sw, N, K, bk, ko, m_chunk)
        if prof_on:
            from ziph3_profiler import PROF
            PROF.mark("gemm_fc2_e")
        return out

    patched_mlp_fwd._ziph3_swiglu_patched = True
    cls.forward = patched_mlp_fwd
    _log("hooked MiniMaxH3MLP.forward for fused SwiGLU+fc2 (PerRow & Bk)")


def _install_fused_dit_block(m=None) -> None:
    """Fuse MiniMaxH3DiTBlock's norm1+AdaLN+colmax and gate1+norm2+AdaLN+colmax/quant (zero accuracy loss!)."""
    import torch
    if m is None:
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as m
    blk_cls = m.MiniMaxH3DiTBlock
    if getattr(blk_cls.forward, "_ziph3_fused_blk_patched", False):
        return
    orig_blk_fwd = blk_cls.forward
    _blk_counter = {"n": 0}

    def fused_blk_fwd(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host=None,
        max_seqlen: int,
        subblock_sparse_query_block_mask=None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        adaln_params=None,
    ) -> torch.Tensor:
        is_comp = torch.compiler.is_compiling()
        bidx = getattr(self, "_ziph3_blk_idx", None)
        lidx = bidx if bidx is not None else _STEP_STATE["layer_idx"]
        _STEP_STATE["layer_idx"] = lidx
        adaln_all = _STEP_STATE.get("adaln_all")
        if bidx is not None and adaln_all is not None and getattr(self, "preserve_input_for_cache_dit", False):
            # Fix upstream SGLang Cache-DiT + --adaln-cache indexing bug (CachedBlocks passes block 0's adaln_params to all blocks!)
            adaln_params = adaln_all[bidx]
        prof_on = False
        if not is_comp and os.environ.get("ZIPH3_PROFILE", "0") == "1":
            from ziph3_profiler import PROF
            if PROF.active:
                prof_on = True
                PROF.begin_block(lidx)

        try:
            qkv_meta = getattr(self.attn.qkv_proj, "_ziptc_meta", None)
            fc1_meta = getattr(self.mlp.fc1, "_ziptc_meta", None)
            fc2_meta = getattr(self.mlp.fc2, "_ziptc_meta", None)
            m_chunk = int(os.environ.get("ZIPH3_M_CHUNK", "16384"))
            can_fuse = (
                not is_comp
                and os.environ.get("ZIPH3_FUSED_DIT_BLOCK", "1") == "1"
                and qkv_meta is not None
                and fc1_meta is not None
                and fc2_meta is not None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and x.is_contiguous()
                and x.shape[1] <= 8192
                and x.shape[0] <= max(m_chunk, 32768)
                and x.shape[0] >= 256
            )
            if not can_fuse:
                return orig_blk_fwd(
                    self, x, adaln_input=adaln_input, combined_indices=combined_indices,
                    rope_cache=rope_cache, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
                    max_seqlen=max_seqlen, subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_active, ring_active=ring_active, adaln_params=adaln_params,
                )
            if self.preserve_input_for_cache_dit:
                # Preserve original input reference for Cache-DiT residual diff while keeping fused kernels active!
                x = x.clone()

            if adaln_params is None:
                if self.adaln_proj is None:
                    raise ValueError("MiniMax H3 AdaLN cache parameters are required")
                adaln_params = self.adaln_proj(adaln_input)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params

            from ziph3_dit_fused import get_dit_fused_mod, get_h_buf
            df = get_dit_fused_mod()
            M, K = int(x.shape[0]), int(x.shape[1])
            h_buf = get_h_buf(x.device, M, K)

            # 1. Fused norm1 + AdaLN + (direct Bk=128 Quant OR optional qkv col_max)!
            eps1 = self.norm1.eps if self.norm1.eps is not None else torch.finfo(x.dtype).eps
            N_qkv, K_qkv, bk_qkv, ko_qkv, _ = qkv_meta
            if bk_qkv == 128 and ko_qkv == 0 and K_qkv == K and M <= m_chunk:
                from ziph3_bk128 import get_arena
                ws_qkv = get_arena(x.device).slice_ws(M, N_qkv, K_qkv, 128, 0)
                df.fused_rmsnorm_adaln_bk128_quant_into(
                    x, self.norm1.weight, shift_msa, scale_msa, combined_indices, eps1, ws_qkv[0], ws_qkv[1]
                )
                _PREQUANT_QKV["ws"] = ws_qkv
                try:
                    h_attn = self.attn(
                        x, x_prequant=None, rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_active, ring_active=ring_active,
                    )
                finally:
                    _PREQUANT_QKV["ws"] = None
            else:
                cm_qkv = None
                if ko_qkv > 0 and bk_qkv >= 0 and K_qkv == K and M <= m_chunk:
                    if bk_qkv == 0:
                        from ziph3_perrow import get_perrow_arena
                        cm_qkv = get_perrow_arena(x.device).col_max[:K]
                    else:
                        from ziph3_bk128 import get_arena
                        cm_qkv = get_arena(x.device).slice_ws(M, N_qkv, K_qkv, bk_qkv, ko_qkv)[2]
                df.fused_rmsnorm_adaln_into(x, self.norm1.weight, shift_msa, scale_msa, combined_indices, eps1, h_buf, cm_qkv)
                _PRECOMP_COLMAX["qkv"] = (cm_qkv is not None)
                try:
                    h_attn = self.attn(
                        h_buf, x_prequant=None, rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_active, ring_active=ring_active,
                    )
                finally:
                    _PRECOMP_COLMAX["qkv"] = False

            # 2. Fused gate1 + norm2 + AdaLN + (fc1 direct PerRow Quant OR fc1 col_max!)
            eps2 = self.norm2.eps if self.norm2.eps is not None else torch.finfo(x.dtype).eps
            N_fc1, K_fc1, bk_fc1, ko_fc1, _ = fc1_meta
            N_fc2, K_fc2, bk_fc2, ko_fc2, _ = fc2_meta
            if bk_fc1 == 0 and ko_fc1 == 0 and K_fc1 == K:
                from ziph3_perrow import get_perrow_arena, perrow_prequant_linear_fast
                pa = get_perrow_arena(x.device)
                pa.ensure_qx(M * K)
                pa.ensure_sx(M)
                qx1 = pa.qx[: M * K].view(M, K)
                sx1 = pa.sx[:M]
                df.fused_gate_rmsnorm_adaln_perrow_quant_into(
                    x, h_attn, gate_msa, self.norm2.weight, shift_mlp, scale_mlp,
                    combined_indices, eps2, qx1, sx1, True,
                )
                if prof_on:
                    from ziph3_profiler import PROF
                    PROF.mark("gemm_fc1_s")
                hidden = perrow_prequant_linear_fast(qx1, sx1, self.mlp.fc1.weight, self.mlp.fc1.ziptc_sw, N_fc1, K_fc1)
                if prof_on:
                    from ziph3_profiler import PROF
                    PROF.mark("gemm_fc1_e")
                    PROF.mark("gemm_fc2_s")
                if bk_fc2 == 0:
                    h_mlp = torch.ops.ziph3.perrow_swiglu_linear(hidden, self.mlp.fc2.weight, self.mlp.fc2.ziptc_sw, N_fc2, K_fc2, ko_fc2, m_chunk)
                elif bk_fc2 > 0:
                    h_mlp = torch.ops.ziph3.bk_swiglu_linear(hidden, self.mlp.fc2.weight, self.mlp.fc2.ziptc_sw, N_fc2, K_fc2, bk_fc2, ko_fc2, m_chunk)
                else:
                    h_mlp, _ = self.mlp.fc2(m._silu_mul(hidden))
                if prof_on:
                    from ziph3_profiler import PROF
                    PROF.mark("gemm_fc2_e")
            else:
                cm_fc1 = None
                if ko_fc1 > 0 and bk_fc1 >= 0 and K_fc1 == K and M <= m_chunk:
                    if bk_fc1 == 0:
                        from ziph3_perrow import get_perrow_arena
                        cm_fc1 = get_perrow_arena(x.device).col_max[:K]
                    else:
                        from ziph3_bk128 import get_arena
                        cm_fc1 = get_arena(x.device).slice_ws(M, N_fc1, K_fc1, bk_fc1, ko_fc1)[2]
                df.fused_gate_rmsnorm_adaln_into(
                    x, h_attn, gate_msa, self.norm2.weight, shift_mlp, scale_mlp,
                    combined_indices, eps2, h_buf, cm_fc1, True,
                )
                _PRECOMP_COLMAX["fc1"] = (cm_fc1 is not None)
                try:
                    h_mlp = self.mlp(h_buf)
                finally:
                    _PRECOMP_COLMAX["fc1"] = False

            return m._modulate_gate(x, gate_mlp, h_mlp, combined_indices, dtype=m._BF16_DTYPE)
        finally:
            _STEP_STATE["layer_idx"] = lidx + 1
            if prof_on:
                from ziph3_profiler import PROF
                PROF.end_block()

    fused_blk_fwd._ziph3_fused_blk_patched = True
    blk_cls.forward = fused_blk_fwd
    _log("hooked MiniMaxH3DiTBlock.forward for zero-loss fused norm1/gate1+norm2+AdaLN+colmax/quant")


def _prewarm_kernels(gemm_mode: str, attn_mode: str, ring_v3: bool) -> None:
    """Pre-load compiled CUDA extensions & arenas before DenoisingStage to slash Step 0 warmup."""
    try:
        dev = _get_ziptc_device()
        if "zipscale" in gemm_mode:
            from ziph3_mp_gemm import get_zipscale_mod
            get_zipscale_mod()
        if "zipmp" in gemm_mode:
            from ziph3_mp_gemm import get_zipmp_mod
            get_zipmp_mod()
        if gemm_mode.startswith("int4") or "int4" in gemm_mode:
            from ziph3_int4 import get_int4_gemm_mod, get_int4_arena
            get_int4_gemm_mod()
            get_int4_arena(dev)
        if gemm_mode.startswith(("perrow", "int4", "mp_")):
            from ziph3_perrow import get_perrow_mod, get_perrow_arena
            get_perrow_mod()
            get_perrow_arena(dev)
        if gemm_mode not in ("", "off", "0", "none"):
            from ziph3_dit_fused import get_dit_fused_mod
            get_dit_fused_mod()
            if not gemm_mode.startswith(("perrow", "int4", "zipscale", "zipmp")) or gemm_mode.startswith("mp_"):
                from ziph3_bk128 import get_re, get_arena
                get_re()
                get_arena(dev)
        if attn_mode.startswith("v5_int4"):
            from ziph3_ring_attn_v5 import get_ring_v5_mod
            get_ring_v5_mod()
        if attn_mode not in ("", "off", "0", "none", "sage") or ring_v3:
            from ziph3_ring_attn import get_ring_v3_mod
            get_ring_v3_mod()
        if os.environ.get("ZIPH3_SHM_RING", "0") == "1" or ring_v3:
            from zippipe_shm import get_shm_ring_mod, get_shm_ring
            get_shm_ring_mod()
            try:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ring_ctx, get_sp_group
                rws, rrk = get_ring_ctx()
                if rws == 2:
                    get_shm_ring(get_sp_group().ring_group, rrk, slot_bytes=512 * 1024 * 1024, num_chunks=8)
            except Exception as exc:
                _log(f"shm ring prewarm note: {exc}")
    except Exception as exc:
        _log(f"kernel prewarm note: {exc}")


def _install_offload_hook(lo=None) -> None:
    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    ring_v3 = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    shm_ring = os.environ.get("ZIPH3_SHM_RING", "0") == "1"
    zf_te = os.environ.get("ZIPH3_ZIPFLOAT_TE", "0") == "1"
    if gemm_mode in ("", "off", "0", "none") and attn_mode in ("", "off", "0", "none") and not zf_te and not ring_v3 and not shm_ring:
        return
    if lo is None:
        import sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload as lo
    mixin = lo.LayerwiseOffloadableModuleMixin
    if getattr(mixin.configure_layerwise_offload, "_ziph3_offload_patched", False):
        return
    orig_cfg = mixin.configure_layerwise_offload

    def patched_cfg(self, server_args, *, pin_budget=None, component_name=None):
        cname = component_name or type(self).__name__
        is_dit = "DiT" in type(self).__name__ or cname in ("transformer", "dit", "video_dit")
        is_te = cname == "text_encoder" or "Encoder" in type(self).__name__
        if is_dit:
            # Stamp true layer index 0..49 on each DiT block & hook adaln_cache.block_all BEFORE Cache-DiT wraps blocks!
            if hasattr(self, "blocks") and self.blocks is not None:
                for _bi, _blk in enumerate(self.blocks):
                    _blk._ziph3_blk_idx = _bi
            _ac = getattr(self, "adaln_cache", None)
            if _ac is not None and not getattr(_ac.block_all, "_ziph3_ac_patched", False):
                _orig_ba = _ac.block_all

                def _wrapped_ba(*a, **kw):
                    _out = _orig_ba(*a, **kw)
                    _STEP_STATE["adaln_all"] = _out
                    return _out

                _wrapped_ba._ziph3_ac_patched = True
                _ac.block_all = _wrapped_ba
                _log("hooked adaln_cache.block_all for Cache-DiT per-block AdaLN routing")
            _prewarm_kernels(gemm_mode, attn_mode, ring_v3)
            if gemm_mode not in ("", "off", "0", "none"):
                _quantize_dit_module_online(self, gemm_mode)
        res = orig_cfg(self, server_args, pin_budget=pin_budget, component_name=component_name)
        if is_dit and ring_v3 and os.environ.get("ZIPH3_PCIE_TDM", "1") == "1":
            # Tag DiT offload managers for PCIe TDM deferral (prevents H2D collision with ZipPipe-SHM!)
            mgr_cls = lo.LayerwiseOffloadManager
            if _TDM_STATE["orig_prefetch"] is None:
                orig_pf = mgr_cls.prefetch_layer
                _TDM_STATE["orig_prefetch"] = orig_pf

                def tdm_prefetch_layer(mgr_self, layer_idx: int, non_blocking: bool = True) -> None:
                    if non_blocking and _TDM_STATE["active"] and getattr(mgr_self, "_ziph3_tdm_dit", False):
                        if layer_idx not in mgr_self._gpu_layers:
                            _TDM_STATE["pending"].append((mgr_self, layer_idx))
                            _TDM_STATE["deferred"] += 1
                            return
                    return orig_pf(mgr_self, layer_idx, non_blocking=non_blocking)

                mgr_cls.prefetch_layer = tdm_prefetch_layer
                _log("enabled PCIe TDM scheduling between ZipPipe-SHM and DiT layerwise offload prefetch")
            for mgr in getattr(self, "layerwise_offload_managers", []) or []:
                mgr._ziph3_tdm_dit = True
        if is_te and zf_te:
            _attach_zipfloat_te(self, cname)
        return res

    patched_cfg._ziph3_offload_patched = True
    mixin.configure_layerwise_offload = patched_cfg
    _log("hooked LayerwiseOffloadableModuleMixin.configure_layerwise_offload")


def on_module_loaded(tag: str, module) -> None:
    """Lazy hook invoked by sitecustomize MetaPathFinder AFTER SGLang platform init."""
    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    anchor_steps = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
    vae_on = os.environ.get("ZIPH3_VAE", "0") == "1"
    ring_v3 = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    shm_ring = os.environ.get("ZIPH3_SHM_RING", "0") == "1"

    if tag == "linear" and gemm_mode not in ("", "off", "0", "none"):
        _install_gemm_hook(gemm_mode, sgl_linear=module)
    elif tag == "usp" and shm_ring:
        _install_shm_ring_hook(usp_mod=module)
    elif tag == "minimax_h3":
        if shm_ring:
            _install_shm_ring_hook()
        if gemm_mode not in ("", "off", "0", "none") and os.environ.get("ZIPH3_FUSED_SWIGLU", "1") == "1":
            _install_mlp_fused_swiglu(m=module)
            _install_fused_dit_block(m=module)
        if attn_mode not in ("", "off", "0", "none") or ring_v3 or shm_ring or gemm_mode.startswith(("int4", "mp_")):
            _install_step_tracker(m=module)
        if attn_mode not in ("", "off", "0", "none") or ring_v3:
            _install_attn_hook(attn_mode if attn_mode not in ("", "off", "0", "none") else "v3_bk128", anchor_steps, m=module)
    elif tag == "video_vae" and vae_on:
        _install_vae_ziptc(vae_mod=module)
    elif tag == "layerwise_offload":
        _install_offload_hook(lo=module)


def _log_exit_stats() -> None:
    if any(_ATTN_STATS.values()) or _GEMM_STATS["quantized_layers"] > 0:
        _log(
            "STATS_SUMMARY="
            + json.dumps({"attn": dict(_ATTN_STATS), "gemm": dict(_GEMM_STATS)}, sort_keys=True)
        )


atexit.register(_log_exit_stats)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    gemm_mode = os.environ.get("ZIPH3_GEMM", "off").strip().lower()
    attn_mode = os.environ.get("ZIPH3_ATTN", "off").strip().lower()
    anchor_steps = int(os.environ.get("ZIPH3_ATTN_ANCHOR", "0"))
    vae_on = os.environ.get("ZIPH3_VAE", "0") == "1"
    ring_v3 = os.environ.get("ZIPH3_RING_V3", "0") == "1"
    shm_ring = os.environ.get("ZIPH3_SHM_RING", "0") == "1"
    zf_te = os.environ.get("ZIPH3_ZIPFLOAT_TE", "0") == "1"

    _log(f"install: gemm={gemm_mode}, attn={attn_mode} (anchor={anchor_steps}), vae={vae_on}, zipfloat_te={zf_te}")

    if gemm_mode not in ("", "off", "0", "none"):
        _install_gemm_hook(gemm_mode)
        if os.environ.get("ZIPH3_FUSED_SWIGLU", "1") == "1":
            _install_mlp_fused_swiglu()
            _install_fused_dit_block()

    if shm_ring:
        _install_shm_ring_hook()

    if attn_mode not in ("", "off", "0", "none") or ring_v3 or shm_ring or gemm_mode.startswith(("int4", "mp_")):
        _install_step_tracker()
    if attn_mode not in ("", "off", "0", "none") or ring_v3:
        _install_attn_hook(attn_mode if attn_mode not in ("", "off", "0", "none") else "v3_bk128", anchor_steps)

    if vae_on:
        _install_vae_ziptc()

    _install_offload_hook()
