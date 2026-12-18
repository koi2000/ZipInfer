#!/usr/bin/env python3
"""Lossless HuggingFace BF16 <-> OS-ZipFloat Model Converter & Bit-Exact Verifier.

Supports both standard HuggingFace BF16 checkpoints and runtime-ready compressed formats:

  1. ``--mode moe``   : Stream-converts HuggingFace BF16 MoE expert weights
                        (e.g., Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-Flash-Next)
                        into the exact fixed-stride 2-Blob OS-ZipFloat cache
                        (``layer_XX_gu.bin``, ``layer_XX_dn.bin``, ``meta.json``)
                        consumed directly by ZipScale's MoE runtime
                        (``FREETOKEN_Q38_ZIP_BF16_MOE=1``).

  2. ``--mode dense`` : Stream-converts any HuggingFace BF16 dense checkpoint
                        (e.g., Qwen3.8-27B) into a self-contained lossless
                        OS-ZipFloat safetensors archive (~11.47 bits/param,
                        ~28-30% smaller on disk) with ``zipfloat_manifest.json``.

  3. ``--decompress`` : Losslessly restores an OS-ZipFloat dense archive back to
                        bit-exact HuggingFace BF16 ``.safetensors`` shards.

  4. ``--verify``     : Performs independent round-trip decoding and asserts
                        0 bit mismatches against the source BF16 bit patterns.

Backends:
  - ``--backend cpu``  : Pure NumPy/CPU encoder & decoder (0 GPU required, bit-identical
                         to the CUDA kernel).
  - ``--backend cuda`` : Fast GPU encoder via ZipScale's CUDA ``zf_encode`` kernel.
  - ``--backend auto`` : Uses ``cuda`` if available, else ``cpu``.

Examples:
  # 1) Pre-build MoE 2-Blob OS-ZipFloat cache for Qwen4-35B-A3B (GPU or CPU):
  python scripts/convert_to_zipfloat.py \\
      --model /path/to/Qwen4-35B-A3B \\
      --mode moe \\
      --cache-dir ~/.cache/freetoken/zf_bf16_cache \\
      --verify

  # 2) Compress a dense BF16 checkpoint (Qwen3.8-27B) into lossless OS-ZipFloat archive:
  python scripts/convert_to_zipfloat.py \\
      --model /path/to/Qwen3.8-27B \\
      --output /path/to/Qwen3.8-27B-OSZipFloat \\
      --mode dense --backend cpu --verify

  # 3) Losslessly restore BF16 safetensors from an OS-ZipFloat dense archive:
  python scripts/convert_to_zipfloat.py \\
      --model /path/to/Qwen3.8-27B-OSZipFloat \\
      --output /path/to/Qwen3.8-27B-Restored \\
      --decompress --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly from a source checkout without pip install.
_REPO_PY = Path(__file__).resolve().parents[1] / "python"
if _REPO_PY.is_dir() and str(_REPO_PY) not in sys.path:
    sys.path.insert(0, str(_REPO_PY))


# ---------------------------------------------------------------------------
# Exact OS-ZipFloat Byte Layout Constants (matching zip_q38_megakernel.cu)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MoEBlobSpec:
    hidden_size: int
    inter_size: int
    gu_stride: int
    dn_stride: int
    gu_off_p8: int
    gu_off_ec: int
    gu_off_lut: int
    gu_off_eo: int
    gu_off_esc: int
    dn_off_p8: int
    dn_off_ec: int
    dn_off_lut: int
    dn_off_eo: int
    dn_off_esc: int


MOE_SPEC_2560_640 = MoEBlobSpec(
    hidden_size=2560,
    inter_size=640,
    gu_stride=4_685_824,   # 4.469 MiB vs 6.250 MiB raw (1.399x)
    dn_stride=2_359_296,   # 2.250 MiB vs 3.125 MiB raw (1.389x)
    gu_off_p8=0,
    gu_off_ec=3_276_800,
    gu_off_lut=4_505_600,
    gu_off_eo=4_515_840,
    gu_off_esc=4_520_976,
    dn_off_p8=0,
    dn_off_ec=1_638_400,
    dn_off_lut=2_252_800,
    dn_off_eo=2_273_280,
    dn_off_esc=2_283_536,
)

MOE_SPEC_2048_512 = MoEBlobSpec(
    hidden_size=2048,
    inter_size=512,
    gu_stride=3_063_808,   # 2.922 MiB vs 4.000 MiB raw (1.369x)
    dn_stride=1_605_632,   # 1.531 MiB vs 2.000 MiB raw (1.306x)
    gu_off_p8=0,
    gu_off_ec=2_097_152,
    gu_off_lut=2_883_584,
    gu_off_eo=2_891_776,
    gu_off_esc=2_895_888,
    dn_off_p8=0,
    dn_off_ec=1_048_576,
    dn_off_lut=1_441_792,
    dn_off_eo=1_458_176,
    dn_off_esc=1_466_384,
)

_SUPPORTED_MOE_SPECS: dict[tuple[int, int], MoEBlobSpec] = {
    (2560, 640): MOE_SPEC_2560_640,
    (2048, 512): MOE_SPEC_2048_512,
}

_DENSE_SKIP_TOKENS = ("embed_tokens", "lm_head", "norm", "router", ".gate.")


def select_zf_block(k: int) -> int | None:
    """Select the largest OS-ZipFloat block size supported by ZipScale CUDA kernels."""
    for blk in (2560, 2048, 640, 512, 320, 256):
        if k % blk == 0:
            return blk
    return None


def is_eligible_dense_linear(name: str, shape: tuple[int, ...], dtype_str: str) -> int | None:
    """Return block size if a tensor is an eligible 2D BF16 projection, else None."""
    if dtype_str != "BF16" or len(shape) != 2:
        return None
    low = name.lower()
    if any(tok in low for tok in _DENSE_SKIP_TOKENS) or low.endswith(".gate.weight"):
        return None
    n, k = int(shape[0]), int(shape[1])
    if n < 512 or k < 512 or (k % 128) != 0:
        return None
    return select_zf_block(k)


# ---------------------------------------------------------------------------
# Pure-CPU Reference OS-ZipFloat Codec (Bit-Identical to CUDA zf_encode)
# ---------------------------------------------------------------------------

def encode_os_zipfloat_cpu(
    w_u16: np.ndarray,
    blk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode BF16 raw uint16 bit patterns into OS-ZipFloat streams (p8, ec, lut, eo, esc).

    Matches ``zf_count_kernel`` + ``zf_encode_guarded_kernel`` in ``zip_q38_megakernel.cu``
    bit-for-bit:
      - ``p8``  : uint8  [num_blocks * blk]       -> ((u >> 8) & 0x80) | (u & 0x7F)
      - ``ec``  : uint8  [num_blocks * 3*blk//8]  -> 3 little-endian code bit-planes per block
      - ``lut`` : uint8  [num_blocks, 8]          -> top-7 frequent exponents (ascending tie-break) + 0
      - ``eo``  : int32  [num_blocks + 1]         -> inclusive prefix sum of per-block escape counts
      - ``esc`` : uint8  [eo[-1]]                 -> raw 8-bit escape exponents in appearance order
    """
    arr = np.ascontiguousarray(w_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    if n == 0 or (n % blk) != 0:
        raise ValueError(f"Element count {n} is not a positive multiple of block size {blk}")
    nb = n // blk
    raw = arr.reshape(nb, blk)

    exp = ((raw >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    p8 = (((raw >> np.uint16(8)) & np.uint16(0x80)) | (raw & np.uint16(0x7F))).astype(np.uint8)

    # Exact per-block 256-bin histogram & stable top-7 selection (smaller exponent wins ties).
    offs = (np.arange(nb, dtype=np.int64) * 256)[:, None]
    hist = np.bincount((exp.astype(np.int64) + offs).ravel(), minlength=nb * 256).reshape(nb, 256)
    top7 = np.argsort(-hist, axis=1, kind="stable")[:, :7].astype(np.uint8)
    lut = np.zeros((nb, 8), dtype=np.uint8)
    lut[:, :7] = top7

    # Map exponent -> 3-bit code in 0..6, or 7 (escape).
    codemap = np.full((nb, 256), 7, dtype=np.uint8)
    row_ids = np.arange(nb)[:, None]
    codemap[row_ids, top7] = np.arange(7, dtype=np.uint8)
    codes = codemap[row_ids, exp]  # [nb, blk] in 0..7
    is_esc = codes == 7

    # Pack 3 little-endian bit-planes per block: [nb, 3, blk // 8].
    planes = [
        np.packbits(((codes >> b) & 1).astype(np.uint8), axis=1, bitorder="little")
        for b in range(3)
    ]
    ec = np.stack(planes, axis=1).reshape(-1)

    per_blk = is_esc.sum(axis=1, dtype=np.int64)
    eo = np.zeros(nb + 1, dtype=np.int32)
    eo[1:] = np.cumsum(per_blk, dtype=np.int64).astype(np.int32)
    esc = exp[is_esc].astype(np.uint8, copy=False)

    return p8.reshape(-1), ec, lut, eo, esc


def decode_os_zipfloat_cpu(
    p8: np.ndarray,
    ec: np.ndarray,
    lut: np.ndarray,
    eo: np.ndarray,
    esc: np.ndarray,
    blk: int,
) -> np.ndarray:
    """Independent CPU decoder: OS-ZipFloat streams -> exact BF16 uint16 bit patterns."""
    lut2 = np.asarray(lut, dtype=np.uint8).reshape(-1, 8)
    nb = int(lut2.shape[0])
    planes = np.asarray(ec, dtype=np.uint8).reshape(nb, 3, blk // 8)

    codes = np.zeros((nb, blk), dtype=np.uint8)
    for b in range(3):
        codes |= (np.unpackbits(planes[:, b, :], axis=1, bitorder="little")[:, :blk] << b).astype(np.uint8)

    exp = lut2[np.arange(nb)[:, None], codes].astype(np.uint8)
    is_esc = codes == 7
    n_esc = int(is_esc.sum())
    eo_i32 = np.asarray(eo, dtype=np.int32)
    if int(eo_i32[-1]) != n_esc:
        raise ValueError(f"Escape count mismatch: eo[-1]={int(eo_i32[-1])} vs mask sum={n_esc}")
    exp[is_esc] = np.asarray(esc, dtype=np.uint8)[:n_esc]

    p8_u16 = np.asarray(p8, dtype=np.uint8).reshape(nb, blk).astype(np.uint16)
    sign = (p8_u16 & np.uint16(0x80)) << np.uint16(8)
    mant = p8_u16 & np.uint16(0x7F)
    exp_u16 = exp.astype(np.uint16) << np.uint16(7)
    return (sign | exp_u16 | mant).reshape(-1)


def pack_moe_expert_blob_cpu(
    w_u16: np.ndarray,
    spec: MoEBlobSpec,
    is_gu: bool,
) -> tuple[np.ndarray, int]:
    """Pack one BF16 MoE expert ([2*I, H] or [H, I]) into a fixed-stride 2-Blob uint8 array."""
    blk = spec.hidden_size if is_gu else spec.inter_size
    stride = spec.gu_stride if is_gu else spec.dn_stride
    off_p8 = spec.gu_off_p8 if is_gu else spec.dn_off_p8
    off_ec = spec.gu_off_ec if is_gu else spec.dn_off_ec
    off_lut = spec.gu_off_lut if is_gu else spec.dn_off_lut
    off_eo = spec.gu_off_eo if is_gu else spec.dn_off_eo
    off_esc = spec.gu_off_esc if is_gu else spec.dn_off_esc

    p8, ec, lut, eo, esc = encode_os_zipfloat_cpu(w_u16, blk)
    used = off_esc + int(esc.size)
    if used > stride:
        raise RuntimeError(
            f"OS-ZipFloat MoE blob overflow (is_gu={is_gu}, H={spec.hidden_size}, I={spec.inter_size}): "
            f"needed {used} bytes > fixed stride {stride}"
        )

    blob = np.zeros(stride, dtype=np.uint8)
    blob[off_p8 : off_p8 + p8.size] = p8
    blob[off_ec : off_ec + ec.size] = ec
    blob[off_lut : off_lut + lut.size] = lut.ravel()
    eo_bytes = np.ascontiguousarray(eo, dtype=np.int32).view(np.uint8)
    blob[off_eo : off_eo + eo_bytes.size] = eo_bytes
    if esc.size > 0:
        blob[off_esc : off_esc + esc.size] = esc
    return blob, used


def unpack_moe_expert_blob_cpu(
    blob: np.ndarray,
    spec: MoEBlobSpec,
    is_gu: bool,
) -> np.ndarray:
    """Unpack one fixed-stride 2-Blob uint8 array back to exact BF16 uint16 bit patterns."""
    blk = spec.hidden_size if is_gu else spec.inter_size
    nb = (2 * spec.inter_size) if is_gu else spec.hidden_size
    off_p8 = spec.gu_off_p8 if is_gu else spec.dn_off_p8
    off_ec = spec.gu_off_ec if is_gu else spec.dn_off_ec
    off_lut = spec.gu_off_lut if is_gu else spec.dn_off_lut
    off_eo = spec.gu_off_eo if is_gu else spec.dn_off_eo
    off_esc = spec.gu_off_esc if is_gu else spec.dn_off_esc

    p8 = blob[off_p8 : off_p8 + nb * blk]
    ec = blob[off_ec : off_ec + nb * (blk * 3 // 8)]
    lut = blob[off_lut : off_lut + nb * 8].reshape(nb, 8)
    eo = blob[off_eo : off_eo + (nb + 1) * 4].view(np.int32)
    n_esc = int(eo[-1])
    esc = blob[off_esc : off_esc + n_esc]
    return decode_os_zipfloat_cpu(p8, ec, lut, eo, esc, blk)


# ---------------------------------------------------------------------------
# Safetensors Low-Level Helpers (Zero-Torch-GPU Dependency)
# ---------------------------------------------------------------------------

def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def _read_tensor_u16(shard_path: Path, key: str) -> tuple[np.ndarray, tuple[int, ...]]:
    data_start, hdr = _read_safetensors_header(shard_path)
    meta = hdr[key]
    if meta["dtype"] != "BF16":
        raise TypeError(f"Expected BF16 for {key}, got {meta['dtype']}")
    beg, end = meta["data_offsets"]
    shape = tuple(int(x) for x in meta["shape"])
    with open(shard_path, "rb") as f:
        f.seek(data_start + beg)
        raw = bytearray(end - beg)
        f.readinto(raw)
    return np.frombuffer(raw, dtype=np.uint16).reshape(shape), shape


def _write_safetensors_raw(out_path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Write a standard safetensors file directly from raw bytes (zero torch dependency)."""
    header: dict[str, Any] = {"__metadata__": {"format": "os-zipfloat-v1"}}
    offset = 0
    ordered_bytes: list[bytes] = []
    for name in sorted(tensors.keys()):
        dtype_str, shape, payload = tensors[name]
        nbytes = len(payload)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        ordered_bytes.append(payload)
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in ordered_bytes:
            f.write(chunk)
    tmp.replace(out_path)


def _resolve_backend(backend: str) -> str:
    if backend in ("cpu", "cuda"):
        return backend
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _compute_moe_cache_dir(model_path: Path, cache_root: Path) -> Path:
    """Match ``freetoken.moe.zip_bf16_moe_q38._cache_dir`` exactly so converted banks
    are auto-detected by the ZipInfer runtime with zero re-encoding."""
    old_zip_dir = os.environ.get("ZIPINFER_CACHE_DIR")
    old_legacy_dir = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR")
    try:
        os.environ["ZIPINFER_CACHE_DIR"] = str(cache_root)
        os.environ["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] = str(cache_root)
        from freetoken.moe.zip_bf16_moe_q38 import _cache_dir

        return Path(_cache_dir(str(model_path)))
    except Exception:
        h = hashlib.sha256()
        h.update(b"zip_bf16_blob_format_v1:strides=4685824:2359296\n")
        for mf in ("config.json", "model.safetensors.index.json"):
            fp = model_path / mf
            if fp.is_file():
                h.update(mf.encode())
                h.update(fp.read_bytes())
        for sf in sorted(model_path.glob("*.safetensors")):
            st = sf.stat()
            h.update(f"{sf.name}:{st.st_size}:{int(st.st_mtime_ns)}\n".encode())
        d = cache_root / f"q38_bf16_{h.hexdigest()[:16]}"
        d.mkdir(parents=True, exist_ok=True)
        return d
    finally:
        if old_zip_dir is None:
            os.environ.pop("ZIPINFER_CACHE_DIR", None)
        else:
            os.environ["ZIPINFER_CACHE_DIR"] = old_zip_dir
        if old_legacy_dir is None:
            os.environ.pop("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", None)
        else:
            os.environ["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] = old_legacy_dir


def _detect_moe_layout(model_path: Path) -> tuple[int, int, int, int, str]:
    """Inspect model.safetensors.index.json to discover MoE layer/expert/H/I dimensions."""
    idx_path = model_path / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}; MoE checkpoints must be sharded safetensors.")
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    by_prefix: dict[str, set[int]] = {}
    for k in wmap:
        if k.endswith(".mlp.experts.gate_up_proj"):
            parts = k.split(".layers.")
            if len(parts) == 2:
                pfx = parts[0]
                lid = int(parts[1].split(".")[0])
                by_prefix.setdefault(pfx, set()).add(lid)
    if not by_prefix:
        raise ValueError(
            f"Could not find '*.layers.<id>.mlp.experts.gate_up_proj' tensors in {idx_path}. "
            "Use --mode dense for non-MoE checkpoints."
        )
    # Pick the backbone prefix with the most layers (never accidentally selecting a 1-layer 'mtp' head)
    prefix, lid_set = max(by_prefix.items(), key=lambda kv: (len(kv[1]), "mtp" not in kv[0].lower()))
    layer_ids = sorted(lid_set)
    num_layers = max(layer_ids) + 1
    k0 = f"{prefix}.layers.{layer_ids[0]}.mlp.experts.gate_up_proj"
    _, hdr = _read_safetensors_header(model_path / wmap[k0])
    shape = hdr[k0]["shape"]  # [E, 2*I, H]
    num_experts = int(shape[0])
    inter_size = int(shape[1]) // 2
    hidden_size = int(shape[2])
    return num_layers, num_experts, hidden_size, inter_size, prefix


# ---------------------------------------------------------------------------
# Mode 1: MoE BF16 -> 2-Blob OS-ZipFloat Runtime Cache
# ---------------------------------------------------------------------------

def convert_moe_to_zipfloat(
    model_path: Path,
    out_dir: Path | None,
    cache_root: Path,
    backend: str,
    workers: int,
    verify: bool,
    layer_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    num_layers, num_experts, hidden_size, inter_size, prefix = _detect_moe_layout(model_path)
    spec = _SUPPORTED_MOE_SPECS.get((hidden_size, inter_size))
    if spec is None:
        raise ValueError(
            f"Unsupported MoE expert shape (H={hidden_size}, I={inter_size}). "
            f"Supported runtime 2-Blob shapes: {sorted(_SUPPORTED_MOE_SPECS.keys())}"
        )

    cdir = out_dir if out_dir is not None else _compute_moe_cache_dir(model_path, cache_root)
    cdir.mkdir(parents=True, exist_ok=True)
    idx_path = model_path / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    l_start = layer_range[0] if layer_range else 0
    l_end = min(num_layers, layer_range[1] + 1) if layer_range else num_layers
    exp_gu_bytes = num_experts * spec.gu_stride
    exp_dn_bytes = num_experts * spec.dn_stride

    print(
        f"[OS-ZipFloat MoE] Model={model_path.name} layers={l_start}..{l_end - 1} ({num_layers} total) "
        f"E={num_experts} H={hidden_size} I={inter_size} backend={backend}\n"
        f"  Output dir : {cdir}\n"
        f"  Strides    : gate_up={spec.gu_stride / 2**20:.3f} MiB, down={spec.dn_stride / 2**20:.3f} MiB"
    )

    ext = None
    gpu_gu_in = gpu_dn_in = gpu_gu_blob = gpu_dn_blob = None
    if backend == "cuda":
        import torch
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        from freetoken.moe.zip_bf16_moe_q38 import _pack_expert_to_blob

        ext = load_zip_mega_ext()
        dev = torch.device("cuda:0")
        gpu_gu_in = torch.empty((2 * inter_size, hidden_size), dtype=torch.bfloat16, device=dev)
        gpu_dn_in = torch.empty((hidden_size, inter_size), dtype=torch.bfloat16, device=dev)
        gpu_gu_blob = torch.empty((spec.gu_stride,), dtype=torch.uint8, device=dev)
        gpu_dn_blob = torch.empty((spec.dn_stride,), dtype=torch.uint8, device=dev)

    t0 = time.perf_counter()
    max_gu_used = 0
    max_dn_used = 0
    verified_experts = 0

    for lid in range(l_start, l_end):
        gu_path = cdir / f"layer_{lid:02d}_gu.bin"
        dn_path = cdir / f"layer_{lid:02d}_dn.bin"
        if (
            gu_path.is_file()
            and gu_path.stat().st_size == exp_gu_bytes
            and dn_path.is_file()
            and dn_path.stat().st_size == exp_dn_bytes
        ):
            print(f"  [Layer {lid:02d}] already converted (skipping)")
            continue

        k_gu = f"{prefix}.layers.{lid}.mlp.experts.gate_up_proj"
        k_dn = f"{prefix}.layers.{lid}.mlp.experts.down_proj"
        g_raw, _ = _read_tensor_u16(model_path / wmap[k_gu], k_gu)
        d_raw, _ = _read_tensor_u16(model_path / wmap[k_dn], k_dn)

        g_stage = np.empty((num_experts, spec.gu_stride), dtype=np.uint8)
        d_stage = np.empty((num_experts, spec.dn_stride), dtype=np.uint8)

        if backend == "cuda":
            import torch
            from freetoken.moe.zip_bf16_moe_q38 import _pack_expert_to_blob

            g_t = torch.from_numpy(g_raw).view(torch.bfloat16)
            d_t = torch.from_numpy(d_raw).view(torch.bfloat16)
            for e in range(num_experts):
                gpu_gu_in.copy_(g_t[e], non_blocking=False)
                gpu_gu_blob.zero_()
                u_g = _pack_expert_to_blob(ext, gpu_gu_in, True, gpu_gu_blob, hidden_size, inter_size)
                max_gu_used = max(max_gu_used, u_g)
                g_stage[e] = gpu_gu_blob.cpu().numpy()

                gpu_dn_in.copy_(d_t[e], non_blocking=False)
                gpu_dn_blob.zero_()
                u_d = _pack_expert_to_blob(ext, gpu_dn_in, False, gpu_dn_blob, hidden_size, inter_size)
                max_dn_used = max(max_dn_used, u_d)
                d_stage[e] = gpu_dn_blob.cpu().numpy()
        else:
            def _encode_one(e: int) -> tuple[int, int, int]:
                gb, ug = pack_moe_expert_blob_cpu(g_raw[e], spec, is_gu=True)
                db, ud = pack_moe_expert_blob_cpu(d_raw[e], spec, is_gu=False)
                g_stage[e] = gb
                d_stage[e] = db
                return e, ug, ud

            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                for _, ug, ud in ex.map(_encode_one, range(num_experts)):
                    max_gu_used = max(max_gu_used, ug)
                    max_dn_used = max(max_dn_used, ud)

        tmp_gu = gu_path.with_suffix(".bin.tmp")
        tmp_dn = dn_path.with_suffix(".bin.tmp")
        tmp_gu.write_bytes(g_stage.tobytes())
        tmp_dn.write_bytes(d_stage.tobytes())
        tmp_gu.replace(gu_path)
        tmp_dn.replace(dn_path)

        if verify:
            for e in sorted({0, num_experts // 2, num_experts - 1}):
                rec_g = unpack_moe_expert_blob_cpu(g_stage[e], spec, is_gu=True).reshape(g_raw[e].shape)
                rec_d = unpack_moe_expert_blob_cpu(d_stage[e], spec, is_gu=False).reshape(d_raw[e].shape)
                if not np.array_equal(rec_g, g_raw[e]) or not np.array_equal(rec_d, d_raw[e]):
                    raise AssertionError(f"Bit mismatch on layer {lid} expert {e}!")
                verified_experts += 1

        print(
            f"  [Layer {lid:02d}/{l_end - 1:02d}] encoded in {time.perf_counter() - t0:.1f}s "
            f"(max_gu={max_gu_used / 2**20:.3f}/{spec.gu_stride / 2**20:.3f} MiB, "
            f"max_dn={max_dn_used / 2**20:.3f}/{spec.dn_stride / 2**20:.3f} MiB)"
        )

    meta = {
        "format": "os-zipfloat-moe-2blob-v1",
        "num_layers": num_layers,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "inter_size": inter_size,
        "gu_stride": spec.gu_stride,
        "dn_stride": spec.dn_stride,
        "max_gu_used": max_gu_used,
        "max_dn_used": max_dn_used,
    }
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    raw_tot = (l_end - l_start) * num_experts * (3 * hidden_size * inter_size) * 2
    comp_tot = (l_end - l_start) * num_experts * (spec.gu_stride + spec.dn_stride)
    print(
        f"[DONE] MoE OS-ZipFloat conversion complete: "
        f"{raw_tot / 2**30:.2f} GiB -> {comp_tot / 2**30:.2f} GiB "
        f"({raw_tot / comp_tot:.3f}x lossless, {16.0 * comp_tot / raw_tot:.2f} bits/param"
        + (f", verified {verified_experts} experts with 0 bit mismatches)" if verify else ")")
    )
    return meta


# ---------------------------------------------------------------------------
# Mode 2 & 3: Dense BF16 <-> Self-Contained OS-ZipFloat Safetensors Archive
# ---------------------------------------------------------------------------

def convert_dense_to_zipfloat(
    model_path: Path,
    out_dir: Path,
    backend: str,
    verify: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    # Copy config, tokenizer, and auxiliary metadata verbatim.
    for item in model_path.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.name.startswith("."):
            continue
        dst = out_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)

    ext = None
    if backend == "cuda":
        from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
        ext = load_zip_mega_ext()

    manifest: dict[str, Any] = {
        "format": "os-zipfloat-dense-v1",
        "source_model": model_path.name,
        "shards": [],
        "compressed_tensors": {},
        "raw_tensors": {},
    }
    raw_bytes_total = 0
    comp_bytes_total = 0
    n_comp = 0
    n_raw = 0
    t0 = time.perf_counter()

    for s_idx, shard in enumerate(shards):
        data_start, hdr = _read_safetensors_header(shard)
        out_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        out_shard_name = shard.name.replace(".safetensors", ".zf.safetensors")

        with open(shard, "rb") as f:
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                dtype_str = meta["dtype"]
                shape = tuple(int(x) for x in meta["shape"])
                beg, end = meta["data_offsets"]
                f.seek(data_start + beg)
                payload = f.read(end - beg)
                raw_bytes_total += len(payload)

                blk = is_eligible_dense_linear(name, shape, dtype_str)
                if blk is None:
                    out_tensors[name] = (dtype_str, shape, payload)
                    comp_bytes_total += len(payload)
                    manifest["raw_tensors"][name] = {
                        "shard": out_shard_name,
                        "dtype": dtype_str,
                        "shape": list(shape),
                    }
                    n_raw += 1
                    continue

                w_u16 = np.frombuffer(payload, dtype=np.uint16).reshape(shape)
                if backend == "cuda":
                    import torch
                    w_gpu = torch.from_numpy(w_u16.copy()).view(torch.bfloat16).cuda()
                    p8_t, ec_t, lut_t, eo_t, esc_t = ext.zf_encode(w_gpu, blk)
                    p8 = p8_t.cpu().numpy().reshape(-1)
                    ec = ec_t.cpu().numpy().reshape(-1)
                    lut = lut_t.cpu().numpy()
                    eo = eo_t.cpu().numpy().reshape(-1)
                    esc = esc_t.cpu().numpy().reshape(-1)
                    del w_gpu, p8_t, ec_t, lut_t, eo_t, esc_t
                else:
                    p8, ec, lut, eo, esc = encode_os_zipfloat_cpu(w_u16, blk)

                if verify:
                    rec = decode_os_zipfloat_cpu(p8, ec, lut, eo, esc, blk).reshape(shape)
                    if not np.array_equal(rec, w_u16):
                        raise AssertionError(f"Round-trip bit mismatch on tensor {name}!")

                sub_map = {
                    f"{name}.__zf_p8": ("U8", p8.shape, p8.tobytes()),
                    f"{name}.__zf_ec": ("U8", ec.shape, ec.tobytes()),
                    f"{name}.__zf_lut": ("U8", lut.shape, lut.tobytes()),
                    f"{name}.__zf_eo": ("I32", eo.shape, np.ascontiguousarray(eo, dtype=np.int32).tobytes()),
                    f"{name}.__zf_esc": ("U8", esc.shape, esc.tobytes()),
                }
                out_tensors.update(sub_map)
                comp_sz = sum(len(v[2]) for v in sub_map.values())
                comp_bytes_total += comp_sz
                manifest["compressed_tensors"][name] = {
                    "shard": out_shard_name,
                    "shape": list(shape),
                    "blk": blk,
                    "raw_bytes": len(payload),
                    "comp_bytes": comp_sz,
                }
                n_comp += 1

        _write_safetensors_raw(out_dir / out_shard_name, out_tensors)
        manifest["shards"].append(out_shard_name)
        print(
            f"  [Shard {s_idx + 1}/{len(shards)}] {shard.name} -> {out_shard_name} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    manifest["summary"] = {
        "compressed_tensor_count": n_comp,
        "raw_tensor_count": n_raw,
        "raw_bytes": raw_bytes_total,
        "comp_bytes": comp_bytes_total,
        "ratio": round(raw_bytes_total / max(1, comp_bytes_total), 4),
        "effective_bits_per_param": round(16.0 * comp_bytes_total / max(1, raw_bytes_total), 3),
        "verified_bit_exact": bool(verify),
    }
    (out_dir / "zipfloat_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[DONE] Dense OS-ZipFloat archive written to {out_dir}: "
        f"{raw_bytes_total / 2**30:.2f} GiB -> {comp_bytes_total / 2**30:.2f} GiB "
        f"({manifest['summary']['ratio']:.3f}x lossless, "
        f"{manifest['summary']['effective_bits_per_param']:.2f} bits/param, "
        f"{n_comp} compressed + {n_raw} raw tensors)"
    )
    return manifest


def decompress_dense_from_zipfloat(
    zf_dir: Path,
    out_dir: Path,
    verify: bool,
) -> dict[str, Any]:
    manifest_path = zf_dir / "zipfloat_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}; not an OS-ZipFloat dense archive.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config & tokenizer metadata.
    for item in zf_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "zipfloat_manifest.json":
            continue
        if item.name.startswith("."):
            continue
        dst = out_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)

    by_shard_comp: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for name, info in manifest["compressed_tensors"].items():
        by_shard_comp.setdefault(info["shard"], []).append((name, info))
    by_shard_raw: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for name, info in manifest["raw_tensors"].items():
        by_shard_raw.setdefault(info["shard"], []).append((name, info))

    weight_map: dict[str, str] = {}
    total_bytes = 0
    t0 = time.perf_counter()

    for s_idx, zf_shard_name in enumerate(manifest["shards"]):
        zf_shard = zf_dir / zf_shard_name
        out_shard_name = zf_shard_name.replace(".zf.safetensors", ".safetensors")
        data_start, hdr = _read_safetensors_header(zf_shard)
        out_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

        with open(zf_shard, "rb") as f:
            def _load_sub(k: str, dt: Any) -> np.ndarray:
                m = hdr[k]
                beg, end = m["data_offsets"]
                f.seek(data_start + beg)
                return np.frombuffer(f.read(end - beg), dtype=dt).reshape(m["shape"])

            for name, info in by_shard_raw.get(zf_shard_name, []):
                m = hdr[name]
                beg, end = m["data_offsets"]
                f.seek(data_start + beg)
                payload = f.read(end - beg)
                out_tensors[name] = (info["dtype"], tuple(info["shape"]), payload)
                weight_map[name] = out_shard_name
                total_bytes += len(payload)

            for name, info in by_shard_comp.get(zf_shard_name, []):
                p8 = _load_sub(f"{name}.__zf_p8", np.uint8)
                ec = _load_sub(f"{name}.__zf_ec", np.uint8)
                lut = _load_sub(f"{name}.__zf_lut", np.uint8)
                eo = _load_sub(f"{name}.__zf_eo", np.int32)
                esc = _load_sub(f"{name}.__zf_esc", np.uint8)
                blk = int(info["blk"])
                shape = tuple(int(x) for x in info["shape"])
                rec_u16 = decode_os_zipfloat_cpu(p8, ec, lut, eo, esc, blk).reshape(shape)
                if verify:
                    p8_2, ec_2, lut_2, eo_2, esc_2 = encode_os_zipfloat_cpu(rec_u16, blk)
                    if not (
                        np.array_equal(p8.ravel(), p8_2.ravel())
                        and np.array_equal(ec.ravel(), ec_2.ravel())
                        and np.array_equal(lut.ravel(), lut_2.ravel())
                        and np.array_equal(eo.ravel(), eo_2.ravel())
                        and np.array_equal(esc.ravel(), esc_2.ravel())
                    ):
                        raise AssertionError(f"Re-encode verification mismatch on {name}!")
                payload = rec_u16.tobytes()
                out_tensors[name] = ("BF16", shape, payload)
                weight_map[name] = out_shard_name
                total_bytes += len(payload)

        _write_safetensors_raw(out_dir / out_shard_name, out_tensors)
        print(
            f"  [Shard {s_idx + 1}/{len(manifest['shards'])}] {zf_shard_name} -> {out_shard_name} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    if len(manifest["shards"]) > 1:
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    print(
        f"[DONE] Losslessly restored BF16 safetensors to {out_dir} "
        f"({total_bytes / 2**30:.2f} GiB, {len(weight_map)} tensors)"
    )
    return {"restored_bytes": total_bytes, "tensor_count": len(weight_map)}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_layer_range(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return int(lo), int(hi)
    v = int(spec)
    return v, v


def main() -> None:
    p = argparse.ArgumentParser(
        description="Lossless HuggingFace BF16 <-> OS-ZipFloat Model Converter & Bit-Exact Verifier"
    )
    p.add_argument("--model", required=True, type=Path, help="Input HF BF16 checkpoint or OS-ZipFloat archive")
    p.add_argument("--output", type=Path, default=None, help="Output directory (required for dense/decompress; optional override for moe)")
    p.add_argument(
        "--mode",
        choices=("auto", "moe", "dense"),
        default="auto",
        help="Conversion mode: 'moe' (2-Blob runtime cache), 'dense' (standalone .zf.safetensors), or 'auto'",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.path.expanduser("~/.cache/freetoken/zf_bf16_cache")),
        help="Root cache directory for --mode moe (matches FREETOKEN_Q38_ZIP_BF16_CACHE_DIR)",
    )
    p.add_argument("--decompress", action="store_true", help="Restore an OS-ZipFloat dense archive back to BF16 safetensors")
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto", help="Encoding backend (cpu requires 0 GPU)")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8), help="CPU worker threads for --backend cpu")
    p.add_argument("--layers", type=str, default=None, help="Optional MoE layer range, e.g. '0-39' or '0'")
    p.add_argument("--verify", action="store_true", help="Verify 0 bit mismatches via independent round-trip decoding")
    args = p.parse_args()

    if args.decompress:
        if args.output is None:
            p.error("--output is required with --decompress")
        decompress_dense_from_zipfloat(args.model, args.output, verify=args.verify)
        return

    mode = args.mode
    if mode == "auto":
        try:
            _detect_moe_layout(args.model)
            mode = "moe"
        except Exception:
            mode = "dense"
        print(f"[Auto-Detect] Selected mode={mode}")

    backend = _resolve_backend(args.backend)
    if mode == "moe":
        convert_moe_to_zipfloat(
            model_path=args.model,
            out_dir=args.output,
            cache_root=args.cache_dir,
            backend=backend,
            workers=args.workers,
            verify=args.verify,
            layer_range=_parse_layer_range(args.layers),
        )
    else:
        if args.output is None:
            p.error("--output is required for --mode dense")
        convert_dense_to_zipfloat(
            model_path=args.model,
            out_dir=args.output,
            backend=backend,
            verify=args.verify,
        )


if __name__ == "__main__":
    main()
