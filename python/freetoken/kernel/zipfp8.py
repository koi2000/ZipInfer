"""ZipFP8-Pair5: Standalone Link-Only Lossless FP8 E4M3 Codec (Top-31 Paired 5-Bit LUT, 0-Bit Exact).

Wraps ``kernel/csrc/zipmega/zip_fp8_pair5.cu`` with both a tier Roofline gate and a data-dependent
compressibility check (automatically falling back to raw passthrough on high-entropy / high-escape
tensors where 5-bit pair coding would bloat). Currently exposed as a standalone verified codec API.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import torch

_EXT = None
_HT_EXT = None


def _ensure_nvcc_on_path() -> None:
    from freetoken.kernel.zipmp import ensure_torch_cuda_home

    ensure_torch_cuda_home()


def load_zipfp8_hufftile_ext(device: torch.device | int | None = None):
    """Load the near-Shannon 0-bit lossless ZipFP8-HuffTile link codec extension."""
    global _HT_EXT
    if _HT_EXT is not None:
        return _HT_EXT
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipmega" / "zip_fp8_hufftile.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    dev_idx = device.index if isinstance(device, torch.device) else (device if isinstance(device, int) else torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev_idx if dev_idx is not None else 0)
    build_dir = Path(base_ext) / f"zip_fp8_hufftile_sm{major}{minor}_v1"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ensure_nvcc_on_path()
    _HT_EXT = load(
        name="zip_fp8_hufftile_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}"],
        verbose=False,
    )
    return _HT_EXT


def encode_fp8_hufftile(
    fp8_tensor: torch.Tensor, *, allow_raw_fallback: bool = True
) -> dict[str, Any]:
    """Encode an FP8 E4M3 CUDA tensor ``[N, K]`` (N%32==0, K%128==0) into near-Shannon
    0-bit lossless ZipFP8-HuffTile (1.181x mean / 1.158x fixed-stride on real MoE experts,
    1.15x-1.18x pipelined PCIe H2D+decode speedup; raw passthrough on high-entropy data)."""
    raw_u8 = fp8_tensor.view(torch.uint8).contiguous()
    assert raw_u8.is_cuda and raw_u8.ndim == 2 and (raw_u8.shape[0] % 32 == 0) and (raw_u8.shape[1] % 128 == 0)
    raw_b = int(raw_u8.numel())
    buf = torch.empty((raw_b + 4096,), dtype=torch.uint8, device=raw_u8.device)
    ext = load_zipfp8_hufftile_ext(raw_u8.device)
    used_b = int(ext.encode(raw_u8, buf))
    is_raw = bool(buf[560].item() != 0)
    if allow_raw_fallback and (is_raw or used_b >= raw_b):
        return {
            "codec": "raw_fp8",
            "shape": tuple(int(d) for d in raw_u8.shape),
            "raw": raw_u8.clone(),
            "raw_bytes": raw_b,
            "comp_bytes": raw_b,
            "ratio": 1.0,
            "beneficial": False,
        }
    return {
        "codec": "zipfp8_hufftile",
        "shape": tuple(int(d) for d in raw_u8.shape),
        "blob": buf[:used_b].contiguous(),
        "raw_bytes": raw_b,
        "comp_bytes": used_b,
        "ratio": round(raw_b / max(used_b, 1), 4),
        "beneficial": used_b < raw_b,
    }


def decode_fp8_hufftile(pkg: dict[str, Any]) -> torch.Tensor:
    """Bit-exact decode of a single ZipFP8-HuffTile (or raw passthrough) package to uint8 [N, K]."""
    if pkg.get("codec") == "raw_fp8":
        return pkg["raw"].clone()
    blob = pkg["blob"]
    N, K = pkg["shape"]
    out = torch.empty((1, N, K), dtype=torch.uint8, device=blob.device)
    ext = load_zipfp8_hufftile_ext(blob.device)
    ext.decode_batch(blob.unsqueeze(0), out)
    return out.squeeze(0)


def decode_fp8_hufftile_batch(blobs: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """High-bandwidth batched 0-bit exact decode of fixed-stride HuffTile blobs ``[B, stride]`` -> ``[B, N, K]`` uint8."""
    assert blobs.is_cuda and blobs.ndim == 2
    out = torch.empty((blobs.size(0), N, K), dtype=torch.uint8, device=blobs.device)
    ext = load_zipfp8_hufftile_ext(blobs.device)
    ext.decode_batch(blobs, out)
    return out


def load_zipfp8_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipmega" / "zip_fp8_pair5.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    dev_idx = device.index if isinstance(device, torch.device) else (device if isinstance(device, int) else torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev_idx if dev_idx is not None else 0)
    build_dir = Path(base_ext) / f"zip_fp8_pair5_sm{major}{minor}_v1"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ensure_nvcc_on_path()
    _EXT = load(
        name="zip_fp8_pair5_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}"],
        verbose=False,
    )
    return _EXT


def zipfp8_link_beneficial(tier: str) -> bool:
    """Roofline gate: ZipFP8-Pair5 targets PCIe/disk links (typical ~1.13-1.23x on Gaussian FP8 weights), never HBM/CPU compute."""
    return tier.strip().lower() in {"pcie", "h2d", "disk", "nvme", "link", "offload"}


def build_fp8_pair5_luts(fp8_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Top-31 exponent-pair LUT (`lut_pairs[32]` packed `(e0<<4)|e1`, `inv_lut[256]`) for lossless ZipFP8-Pair5."""
    flat = fp8_u8.reshape(-1)
    assert flat.numel() % 2 == 0, "ZipFP8-Pair5 requires even element count"
    exp = ((flat.to(torch.int32) >> 3) & 0x0F).view(-1, 2)
    pair_key = (exp[:, 0] << 4) | exp[:, 1]  # 0..255
    counts = torch.bincount(pair_key, minlength=256)
    top31 = torch.topk(counts, k=31).indices.to(torch.int32)
    lut_pairs = torch.zeros((32,), dtype=torch.uint8, device=fp8_u8.device)
    lut_pairs[:31] = top31.to(torch.uint8)
    inv_lut = torch.full((256,), 31, dtype=torch.uint8, device=fp8_u8.device)
    inv_lut.index_copy_(0, top31.to(torch.long), torch.arange(31, dtype=torch.uint8, device=fp8_u8.device))
    return lut_pairs.contiguous(), inv_lut.contiguous()


def encode_fp8_pair5(fp8_tensor: torch.Tensor, *, allow_raw_fallback: bool = True) -> dict[str, Any]:
    """Encode an FP8 E4M3 CUDA tensor `[N, K]` (K % 16 == 0) into lossless ZipFP8-Pair5 streams.

    When `allow_raw_fallback=True` and the compressed representation exceeds raw size (high-entropy /
    high-escape input), returns a 0-overhead raw passthrough package (`codec="raw_fp8"`, `ratio=1.0`).
    """
    raw_u8 = fp8_tensor.view(torch.uint8).contiguous()
    assert raw_u8.is_cuda and raw_u8.ndim == 2 and (raw_u8.shape[1] % 16 == 0)
    lut_pairs, inv_lut = build_fp8_pair5_luts(raw_u8)
    ext = load_zipfp8_ext(raw_u8.device)
    sm, code, esc, eo = ext.encode(raw_u8, inv_lut)
    raw_b = int(raw_u8.numel())
    comp_b = int(sm.nbytes + code.nbytes + esc.nbytes + eo.nbytes + lut_pairs.nbytes)
    raw_ratio = round(raw_b / max(comp_b, 1), 4)
    if allow_raw_fallback and comp_b >= raw_b:
        return {
            "codec": "raw_fp8",
            "shape": tuple(int(d) for d in raw_u8.shape),
            "raw": raw_u8.clone(),
            "raw_bytes": raw_b,
            "comp_bytes": raw_b,
            "ratio": 1.0,
            "attempted_pair5_ratio": raw_ratio,
            "beneficial": False,
        }
    return {
        "codec": "zipfp8_pair5",
        "shape": tuple(int(d) for d in raw_u8.shape),
        "sm": sm,
        "code": code,
        "esc": esc,
        "eo": eo,
        "lut_pairs": lut_pairs,
        "raw_bytes": raw_b,
        "comp_bytes": comp_b,
        "ratio": raw_ratio,
        "beneficial": comp_b < raw_b,
    }


def decode_fp8_pair5(pkg: dict[str, Any]) -> torch.Tensor:
    """Bit-exact decode of ZipFP8-Pair5 (or raw passthrough) back to raw uint8 (viewable as float8_e4m3fn)."""
    if pkg.get("codec") == "raw_fp8":
        return pkg["raw"].clone()
    ext = load_zipfp8_ext(pkg["sm"].device)
    _, K = pkg["shape"]
    return ext.decode(pkg["sm"], pkg["code"], pkg["esc"], pkg["eo"], pkg["lut_pairs"], K)
