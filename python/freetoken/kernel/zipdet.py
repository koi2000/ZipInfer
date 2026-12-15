"""ZipDet: 0-ULP Batch-, Chunk-, and Spec-Invariant Deterministic INT8 Tensor-Core Linear.

Wraps ``kernel/csrc/zipdet/zipdet_cuda.cu`` using per-row exact power-of-two scaling and associative
INT8xINT8->INT32 accumulation so greedy/RL/GRPO outputs are strictly identical across batch sizes
(M=1 vs M=4 vs M=16), chunk boundaries, and speculative verification steps.

Opt-in via ``FREETOKEN_ZIPMP=1 FREETOKEN_ZIPMP_MODE=zipdet`` (or ``--deterministic`` in zipinfer_launch.py).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

from freetoken.utils.logger import init_logger

logger = init_logger(__name__)

_EXT = None
_CALL_COUNT = 0
_LOGGED_ACTIVE = False


def get_call_count() -> int:
    """Return total number of `zipdet_linear_bf16` kernel invocations in this process."""
    return _CALL_COUNT


def reset_call_count() -> None:
    global _CALL_COUNT
    _CALL_COUNT = 0


def _ensure_nvcc_on_path() -> None:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = os.path.join(cuda_home, "bin")
        if os.path.isdir(cand) and cand not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cand + ":" + os.environ.get("PATH", "")
            return
    if shutil.which("nvcc") is None:
        for cand in ("/usr/local/cuda/bin",):
            if os.path.isdir(cand) and cand not in os.environ.get("PATH", ""):
                os.environ["PATH"] = cand + ":" + os.environ.get("PATH", "")
                break


def load_zipdet_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipdet" / "zipdet_cuda.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    dev_idx = device.index if isinstance(device, torch.device) else (device if isinstance(device, int) else torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev_idx if dev_idx is not None else 0)
    build_dir = Path(base_ext) / f"zipdet_cuda_sm{major}{minor}_v2"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ensure_nvcc_on_path()
    _EXT = load(
        name="zipdet_cuda_ext_v2",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=false",
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
        ],
        verbose=False,
    )
    return _EXT


def zipdet_linear_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP batch-invariant BF16->INT8->INT32->BF16 linear (`K % 128 == 0`, `M >= 1`)."""
    global _CALL_COUNT, _LOGGED_ACTIVE
    orig_shape = x.shape
    N, K = int(w.shape[0]), int(w.shape[1])
    x2 = x.reshape(-1, K).contiguous()
    ext = load_zipdet_ext(x2.device)
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info_rank0(f"ZipDet 0-ULP deterministic INT8 TC linear active (first shape M={x2.shape[0]}, N={N}, K={K})")
    _CALL_COUNT += 1
    qx, sx = ext.quant_cuda(x2)
    qw, sw = ext.quant_cuda(w.contiguous())
    y = ext.gemm_auto_cuda(qx, sx, qw, sw)
    if bias is not None:
        y = (y.float() + bias.float()).to(torch.bfloat16)
    return y.reshape(*orig_shape[:-1], N)
