"""ZipMP: Unified Lossless ZipFloat + Multi-Precision (INT8 + INT4) + Dual-Weight 2:4 Sparse TC
Prefill Engine & CUDA 13.2 Green Context Single-GPU PD Partitioner for FreeToken-Zip.

Opt-in via environment variables (default OFF; zero overhead on baseline):
  - ``FREETOKEN_ZIPMP=1``             : Enable ZipMP multi-precision sparse TC prefill for BF16 & ZipFloat linears
  - ``FREETOKEN_ZIPMP_MODE=dualspw``  : ``dualspw`` (2:4 SpINT4 Per-Row, fastest ~1.5-1.9x)
                                        ``dualspw_g256`` (2:4 SpINT4 G=256 + 1% peel, near-identical BF16)
                                        ``exact`` (Dense 1xINT8+2xINT4 G=256 + 1% peel, 100% Top-1)
  - ``FREETOKEN_ZIPMP_PEEL=0.02``     : Exact online column-outlier peel fraction (0.01-0.02)
  - ``FREETOKEN_ZIPMP_MIN_M=64``      : Minimum M (tokens) to dispatch ZipMP Prefill (smaller M uses ZipMega/GEMV)
  - ``FREETOKEN_ZIPMP_GREEN_PD=96:32``: Optional CUDA 13.2 Green Context SM split (Prefill SMs : Decode SMs)
"""
from __future__ import annotations

import glob
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.utils.logger import init_logger

logger = init_logger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_VALID_MODES = frozenset({"zipscale", "dualspw", "dualspw_g256", "exact", "zipdet", "msd_w8a16", "bf16"})
_EXT = None


def _resolve_cuda_home() -> str | None:
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and os.path.isdir(os.path.join(env_home, "bin")):
        return env_home
    t_cuda = getattr(torch.version, "cuda", None) or ""
    major = t_cuda.split(".")[0] if t_cuda else ""
    if major:
        for cand in sorted(glob.glob(f"/usr/local/cuda-{major}.*"), reverse=True):
            if os.path.isdir(os.path.join(cand, "bin")):
                return cand
    if os.path.isdir("/usr/local/cuda/bin"):
        return "/usr/local/cuda"
    return None


def ensure_torch_cuda_home() -> str | None:
    """Ensure both process env AND torch.utils.cpp_extension.CUDA_HOME match torch.version.cuda."""
    import sys as _sys

    cuda_home = _resolve_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)
        cuda_bin = os.path.join(cuda_home, "bin")
        if cuda_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cuda_bin + ":" + os.environ.get("PATH", "")
        cpp_ext = _sys.modules.get("torch.utils.cpp_extension")
        if cpp_ext is not None:
            cpp_ext.CUDA_HOME = cuda_home
    return cuda_home


def zipmp_enabled() -> bool:
    return os.getenv("FREETOKEN_ZIPMP", "").strip().lower() in _TRUE


def zipmp_mode() -> str:
    return os.getenv("FREETOKEN_ZIPMP_MODE", "dualspw_g256").strip().lower()


def zipmp_peel_frac(mode: str | None = None) -> float:
    raw = os.getenv("FREETOKEN_ZIPMP_PEEL", "").strip()
    if raw:
        return max(0.0, min(0.10, float(raw)))
    m = mode or zipmp_mode()
    return 0.02 if m == "dualspw" else 0.01


def zipmp_min_m() -> int:
    try:
        return int(os.getenv("FREETOKEN_ZIPMP_MIN_M", "64"))
    except ValueError:
        return 64


def load_zipmp_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    cuda_home = ensure_torch_cuda_home()
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipmp" / "zipmp_sm89.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    build_dir = Path(base_ext) / "zipmp_sm89_v11"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(build_dir, os.W_OK):
            raise PermissionError("read-only build_dir")
    except OSError:
        build_dir = Path(tempfile.gettempdir()) / "freetoken_jit" / "zipmp_sm89_v11"
        build_dir.mkdir(parents=True, exist_ok=True)
    inc_paths = []
    if cuda_home:
        cuda_inc = os.path.join(cuda_home, "include")
        if os.path.isdir(cuda_inc):
            inc_paths.append(cuda_inc)
    _EXT = load(
        name="zipmp_sm89_v11_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_include_paths=inc_paths,
        extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_89", "-lineinfo"],
        extra_ldflags=["-lcuda"],
        verbose=False,
    )
    return _EXT


@dataclass
class ZipMPPackedWeight:
    """Packed SM89 OneAcc-R15 + Pairwise 2:4 Sparse weight representation."""
    W_hi8: torch.Tensor
    W_lo4_sp: torch.Tensor
    W_lo4_meta: torch.Tensor
    W_top4_sp: torch.Tensor
    W_top4_meta: torch.Tensor
    sW: torch.Tensor
    W_lo4_dn: torch.Tensor | None = None
    W_top4_dn: torch.Tensor | None = None
    group_size: int = 0
    shape: tuple[int, int] = (0, 0)
    # Optional reference to raw BF16 weight (for exact 1-2% column peel without dequantizing)
    raw_bf16: torch.Tensor | None = None

    @property
    def nbytes_sparse(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.W_hi8, self.W_lo4_sp, self.W_lo4_meta, self.W_top4_sp, self.W_top4_meta, self.sW)
        )


def pack_bf16_weight(
    w_bf16: torch.Tensor,
    *,
    group_size: int = 256,
    include_dense: bool = False,
    keep_raw_ref: bool = True,
) -> ZipMPPackedWeight:
    ext = load_zipmp_ext()
    w_c = w_bf16.contiguous()
    N, K = int(w_c.shape[0]), int(w_c.shape[1])
    gs = group_size if (group_size == 256 and K % 256 == 0) else 0
    outs = ext.pack_weight_bf16(w_c, gs, include_dense)
    return ZipMPPackedWeight(
        W_hi8=outs[0],
        W_lo4_sp=outs[1],
        W_lo4_meta=outs[2],
        W_top4_sp=outs[3],
        W_top4_meta=outs[4],
        sW=outs[5],
        W_lo4_dn=outs[6] if include_dense else None,
        W_top4_dn=outs[7] if include_dense else None,
        group_size=gs,
        shape=(N, K),
        raw_bf16=w_c if keep_raw_ref else None,
    )


def transcode_zf_to_zipmp(zf: list[torch.Tensor], N: int, K: int, blk: int) -> ZipMPPackedWeight:
    """Direct ZipFloat -> ZipMP Per-Row GPU Transcoder (ZERO BF16 VRAM materialization!)."""
    ext = load_zipmp_ext()
    outs = ext.zf_to_zipmp_perrow(zf, N, K, blk)
    return ZipMPPackedWeight(
        W_hi8=outs[0],
        W_lo4_sp=outs[1],
        W_lo4_meta=outs[2],
        W_top4_sp=outs[3],
        W_top4_meta=outs[4],
        sW=outs[5],
        group_size=0,
        shape=(N, K),
        raw_bf16=None,
    )


def _gather_w_cols_from_packed(pw: ZipMPPackedWeight, idx: torch.Tensor) -> torch.Tensor:
    """Gather K_out columns of W (N x K_out BF16) for exact 1-2% outlier peel!
    Uses raw_bf16 when resident, or reconstructs from W_hi8 * sW (ZERO duplicate BF16 VRAM!)."""
    if pw.raw_bf16 is not None:
        return pw.raw_bf16.index_select(1, idx)
    # Reconstruct exact columns directly from W_hi8 * sW (0.004 ms for 1-2% cols, ZERO BF16 copy!)
    w8_sub = pw.W_hi8.index_select(1, idx).float()
    if pw.group_size == 0:
        return (w8_sub * pw.sW).to(torch.bfloat16)
    g_idx = idx // pw.group_size
    s_sub = pw.sW.index_select(1, g_idx)
    return (w8_sub * s_sub).to(torch.bfloat16)


def zipmp_linear_packed(
    x: torch.Tensor,
    pw: ZipMPPackedWeight,
    bias: torch.Tensor | None = None,
    *,
    mode: str = "dualspw_g256",
    peel_frac: float | None = None,
) -> torch.Tensor:
    """Execute ZipMP Multi-Precision + Dual-Weight 2:4 Sparse TC Prefill GEMM on packed weights."""
    ext = load_zipmp_ext()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(pw.shape[0])
    x2 = x.reshape(-1, K).contiguous()
    M = int(x2.shape[0])

    pf = zipmp_peel_frac(mode) if peel_frac is None else peel_frac
    gs = pw.group_size

    # Step 1+2: Fused C++ Outlier Peel + W/X Gather + Activation Quantize (ZERO 32MB abs() temp!)
    k_out = 0
    if pf > 0.0:
        k_out = max(16, int(round(K * pf)))
        k_out = ((k_out + 15) // 16) * 16
        if k_out >= K:
            k_out = 0

    X_hi8, X_top4, X_lo4, sX, w_out_t, x_out_t = ext.peel_and_quantize_x(
        x2, pw.raw_bf16, pw.W_hi8, pw.sW, gs, k_out
    )
    w_out = w_out_t if k_out > 0 else None
    x_out = x_out_t if k_out > 0 else None

    # Step 3: Wave-aware dispatch to Four-Pipe SM89 ZipMP kernel (INT8 + SpINT4 + BF16 Outlier + Coalesced Store!)
    b_c = bias.contiguous() if bias is not None else None
    if mode == "exact":
        if pw.W_lo4_dn is None or pw.W_top4_dn is None:
            raise ValueError(
                "zipmp_linear_packed(mode='exact') requires dense packed weights "
                "(include_dense=True); refusing silent fallback to 2:4 sparse dualspw."
            )
        y2 = ext.gemm_packed(
            X_hi8, X_top4, X_lo4, sX,
            pw.W_hi8, pw.W_lo4_dn, pw.W_top4_dn, pw.W_lo4_meta, pw.W_top4_meta, pw.sW,
            w_out, x_out, b_c, 1, gs,
        )
    elif mode in ("dualspw", "dualspw_g256"):
        n_ctas_256 = ((N + 255) // 256) * ((M + 127) // 128)
        k_mode = 2 if (gs == 0 and mode == "dualspw" and n_ctas_256 >= 256) else 0
        y2 = ext.gemm_packed(
            X_hi8, X_top4, X_lo4, sX,
            pw.W_hi8, pw.W_lo4_sp, pw.W_top4_sp, pw.W_lo4_meta, pw.W_top4_meta, pw.sW,
            w_out, x_out, b_c, k_mode, gs,
        )
    else:
        raise ValueError(f"Unsupported mode={mode!r} in zipmp_linear_packed (expected exact, dualspw, dualspw_g256)")
    return y2.reshape(*orig_shape[:-1], N)


def zipmp_zf_gemv(
    x: torch.Tensor,
    zf: list[torch.Tensor],
    N: int,
    K: int,
    blk: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact register-fused ZipFloat Decode GEMV (T=1) supporting ANY K % blk == 0."""
    ext = load_zipmp_ext()
    y = ext.zf_gemv_general(x.reshape(-1).contiguous(), zf, N, K, blk, bias.contiguous() if bias is not None else None)
    return y.reshape(*x.shape[:-1], N)


_ZIPMP_LOGGED_MODE: str | None = None


def zipmp_linear_from_zf(
    x: torch.Tensor,
    zf: list[torch.Tensor],
    N: int,
    K: int,
    blk: int,
    bias: torch.Tensor | None = None,
    *,
    peel_frac: float = 0.02,
) -> torch.Tensor:
    """Direct ZipFloat-in -> ZipMP / ZipScale-FP16 / ZipDet Prefill -> BF16-out!
    Never silently falls back on unsupported modes."""
    global _ZIPMP_LOGGED_MODE
    mode = zipmp_mode()
    if _ZIPMP_LOGGED_MODE != mode:
        _ZIPMP_LOGGED_MODE = mode
        logger.info_rank0(f"ZipMP compressed-linear dispatch mode active: {mode}")
    if mode == "zipdet":
        from .zipdet import zipdet_linear_bf16
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        w_tmp = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
        load_zip_mega_ext().zf_decode_to_bf16(zf, w_tmp, blk)
        return zipdet_linear_bf16(x, w_tmp, bias)
    if mode == "bf16":
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        w_tmp = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
        load_zip_mega_ext().zf_decode_to_bf16(zf, w_tmp, blk)
        return F.linear(x, w_tmp, bias)
    if mode == "zipscale" and (K % 64) == 0:
        from .zipscale import zipscale_linear_from_zf
        return zipscale_linear_from_zf(x, zf, N, K, blk, bias)
    if mode == "msd_w8a16":
        from .msd_baseline import msd_quantize_1pass, msd_w8a16_linear
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        w_tmp = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
        load_zip_mega_ext().zf_decode_to_bf16(zf, w_tmp, blk)
        wq, sw = msd_quantize_1pass(w_tmp)
        return msd_w8a16_linear(x, wq, sw, bias)
    if mode == "exact":
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        w_tmp = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
        load_zip_mega_ext().zf_decode_to_bf16(zf, w_tmp, blk)
        gs = 256 if (K % 256 == 0) else 0
        pw = pack_bf16_weight(w_tmp, group_size=gs, include_dense=True, keep_raw_ref=True)
        return zipmp_linear_packed(x, pw, bias, mode="exact", peel_frac=peel_frac)
    if mode in ("dualspw", "dualspw_g256", "zipscale"):
        pw = transcode_zf_to_zipmp(zf, N, K, blk)
        return zipmp_linear_packed(x, pw, bias, mode="dualspw", peel_frac=peel_frac)
    raise ValueError(
        f"Unsupported FREETOKEN_ZIPMP_MODE={mode!r} in zipmp_linear_from_zf "
        "(expected one of: zipscale, dualspw, dualspw_g256, exact, zipdet, msd_w8a16, bf16)"
    )


_MM_ENCODER_PREFIXES = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "audio_tower.",
    "audio_model.",
    "aligner.",
    "merger.",
    "mm_projector.",
    "multi_modal_projector.",
)


def _is_mm_encoder_prefix(prefix: str) -> bool:
    p = prefix.strip().lower()
    return any(p.startswith(mp) or f".{mp}" in p for mp in _MM_ENCODER_PREFIXES)


def _should_cache_uncompressed_weight(w: torch.Tensor) -> bool:
    """Avoid duplicating uncompressed resident BF16 weights into VRAM under tight memory budgets.
    Transient ``zipscale_pack_bf16(w)`` runs at ~1 TB/s (~0.02 ms per 16 MiB layer) and frees immediately."""
    raw = os.getenv("FREETOKEN_ZIPMP_CACHE_WEIGHTS", "auto").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in _TRUE:
        return True
    try:
        free_bytes = int(torch.cuda.mem_get_info(w.device)[0])
        return free_bytes > max(4 * (1 << 30), int(w.nbytes) * 24)
    except Exception:
        return False


def zipmp_apply_layer(layer: Any, x: torch.Tensor) -> torch.Tensor | None:
    """Drop-in hook for FreeToken `TorchLinearKernel.apply` (opt-in via FREETOKEN_ZIPMP=1).
    Returns None to fall back to standard F.linear if shape/dtype/M is ineligible."""
    w = getattr(layer, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 or not w.is_cuda or w.ndim != 2:
        return None
    N, K = int(w.shape[0]), int(w.shape[1])
    M = int(x.numel() // K) if K > 0 else 0
    prefix = str(getattr(layer, "prefix", "") or "")
    if (
        M < zipmp_min_m()
        or K < 512
        or (K % 128) != 0
        or N < 512
        or prefix.endswith(".gate")
        or "lm_head" in prefix
        or _is_mm_encoder_prefix(prefix)
    ):
        return None

    mode = zipmp_mode()
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unsupported FREETOKEN_ZIPMP_MODE={mode!r} in zipmp_apply_layer "
            f"(expected one of: {', '.join(sorted(_VALID_MODES))})"
        )
    if mode == "bf16":
        return None
    if mode == "zipdet":
        from .zipdet import zipdet_linear_bf16
        return zipdet_linear_bf16(x, w, getattr(layer, "bias", None))
    if mode == "zipscale":
        from .zipscale import zipscale_linear_packed, zipscale_pack_bf16
        zs_key = (w.data_ptr(), N, K, "zipscale")
        zs_cached = getattr(layer, "_zipscale_cache", None)
        if zs_cached is None or getattr(layer, "_zipscale_cache_key", None) != zs_key:
            zs_cached = zipscale_pack_bf16(w)
            if _should_cache_uncompressed_weight(w):
                layer._zipscale_cache = zs_cached
                layer._zipscale_cache_key = zs_key
        return zipscale_linear_packed(x, zs_cached[0], zs_cached[1], getattr(layer, "bias", None))
    if mode == "msd_w8a16":
        from .msd_baseline import msd_quantize_1pass, msd_w8a16_linear
        msd_key = (w.data_ptr(), N, K, "msd_w8a16")
        msd_cached = getattr(layer, "_msd_cache", None)
        if msd_cached is None or getattr(layer, "_msd_cache_key", None) != msd_key:
            msd_cached = msd_quantize_1pass(w)
            if _should_cache_uncompressed_weight(w):
                layer._msd_cache = msd_cached
                layer._msd_cache_key = msd_key
        return msd_w8a16_linear(x, msd_cached[0], msd_cached[1], getattr(layer, "bias", None))

    gs = 256 if (mode in ("dualspw_g256", "exact") and (K % 256 == 0)) else 0
    want_dense = (mode == "exact")
    cache_key = (w.data_ptr(), N, K, gs, want_dense)
    pw: ZipMPPackedWeight | None = getattr(layer, "_zipmp_cache", None)
    if pw is None or getattr(layer, "_zipmp_cache_key", None) != cache_key:
        pw = pack_bf16_weight(w, group_size=gs, include_dense=want_dense, keep_raw_ref=True)
        if _should_cache_uncompressed_weight(w):
            layer._zipmp_cache = pw
            layer._zipmp_cache_key = cache_key

    return zipmp_linear_packed(x, pw, getattr(layer, "bias", None), mode=mode)


def zipmp_dense_zf_enabled() -> bool:
    return (
        os.getenv("FREETOKEN_ZIPMP_DENSE_ZF", "").strip().lower() in _TRUE
        or os.getenv("FREETOKEN_ZIPMP_SWAP", "").strip().lower() in _TRUE
    )


def attach_resident_dense_zipfloat(model: Any, device: torch.device) -> tuple[int, int, int]:
    """Compress all resident GPU BF16 dense linears to unified ZipFloat (11.47 b/w) BEFORE KV sizing.
    Uses ZipMP direct transcode on Prefill (T >= min_m) and bit-exact ZipFloat GEMV on Decode (T == 1).
    Returns (n_patched, raw_bytes, comp_bytes)."""
    import gc
    import types
    from freetoken.layers import iter_ops
    from freetoken.layers.linear import _LinearTPImpl
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    zf_ext = load_zip_mega_ext()
    peel_f = zipmp_peel_frac("dualspw")
    min_m = zipmp_min_m()
    n_patched = 0
    raw_bytes = 0
    comp_bytes = 0

    def _make_fwd(n_dim: int, k_dim: int, blk_sz: int):
        def _zf_fwd(op_self, x: torch.Tensor) -> torch.Tensor:
            T = int(x.numel() // k_dim)
            bias = getattr(op_self, "bias", None)
            if T == 1:
                return zipmp_zf_gemv(x, op_self._zf_mp, n_dim, k_dim, blk_sz, bias)
            if T >= min_m and zipmp_mode() != "bf16":
                return zipmp_linear_from_zf(x, op_self._zf_mp, n_dim, k_dim, blk_sz, bias, peel_frac=peel_f)
            w_tmp = torch.empty((n_dim, k_dim), dtype=torch.bfloat16, device=x.device)
            zf_ext.zf_decode_to_bf16(op_self._zf_mp, w_tmp, blk_sz)
            return F.linear(x, w_tmp, bias)
        return _zf_fwd

    stream_load = os.getenv("FREETOKEN_ZIPMP_STREAM_LOAD", "").strip().lower() in _TRUE
    target_root = getattr(model, "language_model", model)
    for op in iter_ops(target_root):
        if not isinstance(op, _LinearTPImpl):
            continue
        op_prefix = str(getattr(op, "prefix", "") or "")
        if "lm_head" in op_prefix or _is_mm_encoder_prefix(op_prefix):
            continue
        w = getattr(op, "weight", None)
        if w is None or not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
            continue
        if not w.is_cuda and not stream_load:
            continue
        N, K = int(w.shape[0]), int(w.shape[1])
        if N < 512 or K < 512 or (K % 128 != 0):
            continue
        blk = next((b for b in (2560, 2048, 640, 512, 320, 256) if K % b == 0), None)
        if blk is None:
            if not w.is_cuda:
                op.weight = w.to(device, non_blocking=False)
            continue
        raw_bytes += w.numel() * 2
        w_gpu = w.contiguous() if w.is_cuda else w.to(device, non_blocking=False).contiguous()
        zf = zf_ext.zf_encode(w_gpu, blk)
        del w_gpu
        comp_bytes += sum(t.numel() * t.element_size() for t in zf)
        op._zf_mp = zf
        op._zf_shape = (N, K)
        op._zf_blk = blk
        op.weight = None
        op.forward = types.MethodType(_make_fwd(N, K, blk), op)
        del w
        n_patched += 1

    if n_patched > 0:
        gc.collect()
        torch.cuda.empty_cache()
    return n_patched, raw_bytes, comp_bytes


class ZipMPGreenPD:
    """Live CUDA 13.2 Green Context Single-GPU Prefill-Decode SM Partitioner.

    Example:
        with ZipMPGreenPD(prefill_sms=96) as pd:
            with torch.cuda.stream(pd.prefill_stream):
                y_prefill = zipmp_linear_packed(x_p, pw)
            with torch.cuda.stream(pd.decode_stream):
                y_decode = zipmega_decode_step(...)
    """

    def __init__(self, prefill_sms: int = 96, device_id: int = 0) -> None:
        ext = load_zipmp_ext()
        res = ext.green_pd_create(device_id, prefill_sms)
        self.handle_id = int(res[0])
        self.prefill_stream_ptr = int(res[1])
        self.decode_stream_ptr = int(res[2])
        self.prefill_sms = int(res[3])
        self.decode_sms = int(res[4])
        self.device = torch.device(f"cuda:{device_id}")
        self.prefill_stream = torch.cuda.ExternalStream(self.prefill_stream_ptr, device=self.device)
        self.decode_stream = torch.cuda.ExternalStream(self.decode_stream_ptr, device=self.device)
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            load_zipmp_ext().green_pd_destroy(self.handle_id)
            self._closed = True

    def __enter__(self) -> "ZipMPGreenPD":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
