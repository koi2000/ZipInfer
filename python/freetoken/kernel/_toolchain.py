"""CUDA/HIP toolchain/torch consistency checks.

Standalone on purpose: setup.py and the kernel-cache build backend load this
file by path, so it must not import the freetoken package.
"""

from __future__ import annotations

import functools
import glob
import os
import re
import shutil
import subprocess
import sys

ALLOW_MISMATCH_ENV = "FREETOKEN_ALLOW_CUDA_MISMATCH"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def _is_rocm() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _nvcc_path() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME:
        return os.path.join(CUDA_HOME, "bin", "nvcc")
    return shutil.which("nvcc")


def nvcc_release(nvcc: str) -> tuple[int, int] | None:
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"release (\d+)\.(\d+)", proc.stdout)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def torch_cuda_major() -> int | None:
    import torch

    cuda = getattr(torch.version, "cuda", None)
    return int(cuda.split(".")[0]) if cuda else None


def _auto_select_matching_cuda_home(torch_major: int) -> str | None:
    """Find an installed CUDA toolkit matching ``torch_major`` and activate it."""
    cands = sorted(glob.glob(f"/usr/local/cuda-{torch_major}.*"), reverse=True)
    cands.extend([f"/usr/local/cuda-{torch_major}", "/usr/local/cuda"])
    for cand in cands:
        nvcc_cand = os.path.join(cand, "bin", "nvcc")
        if not os.path.isfile(nvcc_cand):
            continue
        rel = nvcc_release(nvcc_cand)
        if rel is not None and rel[0] == torch_major:
            os.environ["CUDA_HOME"] = cand
            cuda_bin = os.path.join(cand, "bin")
            if cuda_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = cuda_bin + ":" + os.environ.get("PATH", "")
            cpp_ext = sys.modules.get("torch.utils.cpp_extension")
            if cpp_ext is not None:
                cpp_ext.CUDA_HOME = cand
            return nvcc_cand
    return None


@functools.cache
def check_nvcc_matches_torch() -> None:
    """Refuse to nvcc-compile kernels across CUDA majors.

    nvcc-built binaries link libcudart.so.<nvcc major>; at runtime only the
    torch wheel's own CUDA runtime is guaranteed to be loadable.
    """
    if _is_rocm():
        return  # ROCm uses hipcc, not nvcc
    if os.getenv(ALLOW_MISMATCH_ENV, "").strip().lower() in _TRUE_VALUES:
        return
    torch_major = torch_cuda_major()
    if torch_major is None:
        return
    nvcc = _nvcc_path()
    release = nvcc_release(nvcc) if nvcc is not None else None
    if release is None or release[0] != torch_major:
        matched = _auto_select_matching_cuda_home(torch_major)
        if matched is not None:
            return
    if nvcc is None or release is None:
        return
    if release[0] != torch_major:
        import torch

        raise RuntimeError(
            f"nvcc {release[0]}.{release[1]} would build kernels linking "
            f"libcudart.so.{release[0]}, but torch {torch.__version__} ships CUDA "
            f"{torch.version.cuda} (libcudart.so.{torch_major}). Install a CUDA "
            f"{torch_major}.x toolkit, or set {ALLOW_MISMATCH_ENV}=1 to override."
        )
