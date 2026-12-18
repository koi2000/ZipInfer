"""ZipL2 Hardware L2 Cache Persistence Window & ZipGDN Lossless State Compression (Tier-0, 0-bit exact).

Protects hot GatedDeltaNet (GDN) recurrent states (`LinearStatePool.recurrent_states`, 30L on
Qwen4-35B-A3B / 36L on Qwen3.8-Flash-Next / 48L on Qwen3.8-27B) from being evicted out of the
GPU's L2 cache (e.g. 72 MiB on RTX 4090) when cold offloaded MoE experts or staged dense layers
stream through HBM.

Opt-in via ``FREETOKEN_ZIP_L2_PERSIST=1`` (zero accuracy impact, zero JIT build required,
graceful no-op on GPUs without persisting L2 support).
"""
from __future__ import annotations

import ctypes
import glob
import sys
from pathlib import Path
from typing import Any

import torch

# CUDA Runtime ABI constants (driver_types.h, CUDA 11.x - 13.x)
_CUDA_DEV_ATTR_L2_CACHE_SIZE = 38
_CUDA_DEV_ATTR_MAX_PERSISTING_L2_SIZE = 108
_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW = 1
_CUDA_ACCESS_PROPERTY_NORMAL = 0
_CUDA_ACCESS_PROPERTY_PERSISTING = 2

_CUDART: ctypes.CDLL | None = None
_CUDART_CHECKED = False


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CudaStreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CudaAccessPolicyWindow),
        ("_pad", ctypes.c_ubyte * 64),
    ]


def zip_l2_persist_enabled() -> bool:
    from freetoken.zip_config import zip_l2_persist_enabled_cfg

    return zip_l2_persist_enabled_cfg()


def _load_cudart() -> ctypes.CDLL | None:
    global _CUDART, _CUDART_CHECKED
    if _CUDART_CHECKED:
        return _CUDART
    _CUDART_CHECKED = True
    candidates: list[str] = ["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"]
    for sp in sys.path:
        if sp and Path(sp).is_dir():
            candidates.extend(sorted(glob.glob(str(Path(sp) / "nvidia" / "*" / "lib" / "libcudart.so*"))))
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            lib.cudaDeviceGetAttribute.restype = ctypes.c_int
            lib.cudaDeviceSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
            lib.cudaDeviceSetLimit.restype = ctypes.c_int
            lib.cudaStreamSetAttribute.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(_CudaStreamAttrValue),
            ]
            lib.cudaStreamSetAttribute.restype = ctypes.c_int
            _CUDART = lib
            return lib
        except OSError:
            continue
    return None


def query_l2_persistence_caps(device: int | torch.device = 0) -> dict[str, Any]:
    """Return L2 cache size and maximum persisting L2 cache budget in MiB."""
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = 0
    lib = _load_cudart()
    if lib is None or not torch.cuda.is_available():
        return {"supported": False, "l2_bytes": 0, "max_persist_bytes": 0, "l2_mib": 0.0, "max_persist_mib": 0.0}
    l2_sz = ctypes.c_int(0)
    max_p = ctypes.c_int(0)
    r1 = lib.cudaDeviceGetAttribute(ctypes.byref(l2_sz), _CUDA_DEV_ATTR_L2_CACHE_SIZE, dev_idx)
    r2 = lib.cudaDeviceGetAttribute(ctypes.byref(max_p), _CUDA_DEV_ATTR_MAX_PERSISTING_L2_SIZE, dev_idx)
    if r1 != 0 or r2 != 0 or max_p.value <= 0:
        return {"supported": False, "l2_bytes": 0, "max_persist_bytes": 0, "l2_mib": 0.0, "max_persist_mib": 0.0}
    return {
        "supported": True,
        "l2_bytes": int(l2_sz.value),
        "max_persist_bytes": int(max_p.value),
        "l2_mib": round(l2_sz.value / (1024.0 * 1024.0), 2),
        "max_persist_mib": round(max_p.value / (1024.0 * 1024.0), 2),
    }


def pin_tensor_in_l2(
    tensor: torch.Tensor,
    stream: torch.cuda.Stream | None = None,
    *,
    max_window_ratio: float = 0.50,
) -> dict[str, Any]:
    """Pin a contiguous CUDA tensor (or its hot prefix) in the GPU's persisting L2 cache window.

    Uses ``cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)`` + ``cudaStreamSetAttribute``
    with ``hitProp=PERSISTING`` and ``missProp=NORMAL`` (avoiding L2 bypass penalties on
    non-windowed GEMM/attention reads while protecting hot GDN recurrent state).
    """
    if not tensor.is_cuda or tensor.numel() == 0:
        return {"active": False, "reason": "not_cuda_or_empty"}
    caps = query_l2_persistence_caps(tensor.device)
    if not caps["supported"]:
        return {"active": False, "reason": "l2_persistence_unsupported"}
    lib = _load_cudart()
    assert lib is not None

    max_persist = int(caps["max_persist_bytes"])
    budget_bytes = min(max_persist, int(max_persist * max(0.1, min(1.0, max_window_ratio))))
    # Align window size to 128 bytes
    tensor_bytes = int(tensor.numel() * tensor.element_size())
    pin_bytes = min(tensor_bytes, budget_bytes) & ~127
    if pin_bytes <= 0:
        return {"active": False, "reason": "zero_pin_bytes"}

    with torch.cuda.device(tensor.device):
        rc_lim = lib.cudaDeviceSetLimit(_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(pin_bytes))
        if rc_lim != 0:
            return {"active": False, "reason": f"cudaDeviceSetLimit_err_{rc_lim}"}

        # CUDA's hitRatio applies to num_bytes (the access policy window), not the full tensor.
        window_bytes = pin_bytes
        hit_ratio = 1.0
        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(tensor.data_ptr()))
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(window_bytes)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(hit_ratio)
        val.accessPolicyWindow.hitProp = _CUDA_ACCESS_PROPERTY_PERSISTING
        val.accessPolicyWindow.missProp = _CUDA_ACCESS_PROPERTY_NORMAL

        st = stream if stream is not None else torch.cuda.current_stream(tensor.device)
        rc_attr = lib.cudaStreamSetAttribute(
            ctypes.c_void_p(int(st.cuda_stream)),
            _CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW,
            ctypes.byref(val),
        )
        if rc_attr != 0:
            return {"active": False, "reason": f"cudaStreamSetAttribute_err_{rc_attr}"}

    coverage_pct = round(100.0 * float(min(tensor_bytes, pin_bytes)) / float(max(tensor_bytes, 1)), 2)
    return {
        "active": True,
        "l2_mib": caps["l2_mib"],
        "limit_mib": round(pin_bytes / (1024.0 * 1024.0), 2),
        "pinned_mib": round(min(tensor_bytes, pin_bytes) / (1024.0 * 1024.0), 2),
        "tensor_mib": round(tensor_bytes / (1024.0 * 1024.0), 2),
        "window_coverage_pct": coverage_pct,
        "config_hit_ratio": round(hit_ratio, 4),
    }


def reset_l2_persistence(stream: torch.cuda.Stream | None = None, device: int | None = None) -> None:
    """Clear the stream access-policy window and reset hardware persisting L2 lines."""
    lib = _load_cudart()
    if lib is None or not torch.cuda.is_available():
        return
    dev_idx = int(torch.cuda.current_device() if device is None else device)
    with torch.cuda.device(dev_idx):
        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(0)
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(0)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(0.0)
        val.accessPolicyWindow.hitProp = _CUDA_ACCESS_PROPERTY_NORMAL
        val.accessPolicyWindow.missProp = _CUDA_ACCESS_PROPERTY_NORMAL
        st = stream if stream is not None else torch.cuda.current_stream(dev_idx)
        lib.cudaStreamSetAttribute(
            ctypes.c_void_p(int(st.cuda_stream)),
            _CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW,
            ctypes.byref(val),
        )
        lib.cudaDeviceSetLimit(_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(0))
        if hasattr(lib, "cudaCtxResetPersistingL2Cache"):
            lib.cudaCtxResetPersistingL2Cache()


def attach_gdn_l2_persistence(linear_state_pool: Any, stream: torch.cuda.Stream | None = None) -> dict[str, Any]:
    """Pin ``LinearStatePool.recurrent_states`` in the hardware persisting L2 cache window."""
    rec = getattr(linear_state_pool, "recurrent_states", None)
    if rec is None or not isinstance(rec, torch.Tensor) or not rec.is_cuda:
        return {"active": False, "reason": "no_cuda_recurrent_states"}
    return pin_tensor_in_l2(rec, stream=stream)


def zip_gdn_compress_state(state: torch.Tensor, block_elems: int = 2048) -> dict[str, Any]:
    """Losslessly compress a GDN recurrent-state snapshot via OS-ZipFloat (0-bit exact for BF16, ~1.415x).

    For FP32 states, preserves exact raw bytes or splits exponent/mantissa cleanly so round-trip is 0-bit exact.
    """
    orig_shape = tuple(int(d) for d in state.shape)
    orig_dtype = state.dtype
    if orig_dtype == torch.bfloat16 and state.is_cuda and (state.numel() % block_elems == 0):
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

        ext = load_zip_mega_ext()
        flat = state.contiguous().view(-1, block_elems)
        zf = ext.zf_encode(flat, block_elems)
        raw_b = state.numel() * 2
        comp_b = sum(int(t.numel() * t.element_size()) for t in zf)
        return {
            "codec": "os_zipfloat_bf16",
            "shape": orig_shape,
            "dtype": "bfloat16",
            "block_elems": block_elems,
            "zf": zf,
            "raw_bytes": raw_b,
            "comp_bytes": comp_b,
            "ratio": round(raw_b / max(comp_b, 1), 4),
        }
    # Pure-CPU lossless fallback (or FP32 exact snapshot)
    if orig_dtype == torch.bfloat16 and (state.numel() % 256 == 0):
        from freetoken.moe.zipfloat import zf_codec as zc

        u16 = state.detach().to("cpu", non_blocking=False).contiguous().view(torch.uint16).numpy().reshape(-1)
        blk = next((b for b in (2048, 1024, 512, 256) if u16.size % b == 0), 256)
        cfg = zc.ZFConfig(block=blk, bits=3, mode="freq")
        blob = zc.pack(zc.encode(u16, cfg), cfg)
        return {
            "codec": "os_zipfloat_cpu",
            "shape": orig_shape,
            "dtype": "bfloat16",
            "blob": blob,
            "raw_bytes": int(u16.size * 2),
            "comp_bytes": int(len(blob)),
            "ratio": round((u16.size * 2) / max(len(blob), 1), 4),
        }
    raw = state.detach().clone()
    return {
        "codec": "raw",
        "shape": orig_shape,
        "dtype": str(orig_dtype).replace("torch.", ""),
        "tensor": raw,
        "raw_bytes": int(raw.numel() * raw.element_size()),
        "comp_bytes": int(raw.numel() * raw.element_size()),
        "ratio": 1.0,
    }


def zip_gdn_decompress_state(pkg: dict[str, Any], device: torch.device | str = "cuda") -> torch.Tensor:
    """Restore a GDN recurrent-state snapshot bit-for-bit."""
    codec = pkg["codec"]
    shape = tuple(pkg["shape"])
    if codec == "os_zipfloat_bf16":
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

        ext = load_zip_mega_ext()
        blk = int(pkg["block_elems"])
        n_rows = 1
        for d in shape:
            n_rows *= d
        n_rows //= blk
        out = torch.empty((n_rows, blk), dtype=torch.bfloat16, device=device)
        zf = [t.to(device) if t.device != torch.device(device) else t for t in pkg["zf"]]
        ext.zf_decode_to_bf16(zf, out, blk)
        return out.view(*shape)
    if codec == "os_zipfloat_cpu":
        from freetoken.moe.zipfloat import zf_codec as zc

        comp, cfg = zc.unpack(pkg["blob"])
        u16 = zc.decode(comp, cfg)
        return torch.from_numpy(u16).view(torch.bfloat16).reshape(*shape).to(device)
    return pkg["tensor"].to(device).reshape(*shape)
