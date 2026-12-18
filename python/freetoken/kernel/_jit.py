"""Unified CUDA JIT extension loader for ZipInfer.

Centralizes:
  - CUDA toolkit resolution matching ``torch.version.cuda`` (``ensure_torch_cuda_home``)
  - Dynamic GPU SM capability detection (no hardcoded ``-arch=sm_89``)
  - Writable ``TORCH_EXTENSIONS_DIR`` resolution with ``/tmp`` fallback for read-only roots
"""
from __future__ import annotations

import glob
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch


def resolve_cuda_home() -> str | None:
    """Locate a CUDA toolkit directory matching ``torch.version.cuda``."""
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
    """Ensure both process env and ``torch.utils.cpp_extension.CUDA_HOME`` match ``torch.version.cuda``."""
    cuda_home = resolve_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)
        cuda_bin = os.path.join(cuda_home, "bin")
        if cuda_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cuda_bin + ":" + os.environ.get("PATH", "")
        cpp_ext = sys.modules.get("torch.utils.cpp_extension")
        if cpp_ext is not None:
            cpp_ext.CUDA_HOME = cuda_home
    return cuda_home


def detect_sm_arch(device: torch.device | int | None = None, default: tuple[int, int] = (8, 9)) -> tuple[int, int]:
    """Return ``(major, minor)`` SM capability for ``device`` (or ``default`` if CUDA is unavailable)."""
    if not torch.cuda.is_available():
        return default
    if isinstance(device, torch.device):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    return int(major), int(minor)


def resolve_build_dir(subdir: str) -> Path:
    """Return a writable JIT build directory under ``TORCH_EXTENSIONS_DIR`` (with tempdir fallback)."""
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    build_dir = Path(base_ext) / subdir
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(build_dir, os.W_OK):
            raise PermissionError(f"Read-only extension build directory: {build_dir}")
        return build_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "freetoken_jit" / subdir
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def load_cuda_ext(
    *,
    name: str,
    sources: Sequence[str | Path],
    build_subdir: str,
    device: torch.device | int | None = None,
    fast_math: bool = False,
    lineinfo: bool = True,
    extra_cflags: Sequence[str] | None = None,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    include_cuda_home: bool = False,
    use_gencode: bool = False,
    verbose: bool = False,
) -> Any:
    """Compile/load a CUDA C++ extension with dynamic SM arch detection and read-only cache fallback."""
    cuda_home = ensure_torch_cuda_home()
    from torch.utils.cpp_extension import load

    major, minor = detect_sm_arch(device)
    sm = f"{major}{minor}"
    sm_tag = f"sm_{sm}"
    fmt = {"sm": sm, "sm_tag": sm_tag}

    resolved_name = name.format(**fmt)
    resolved_dir = resolve_build_dir(build_subdir.format(**fmt))

    cuda_flags: list[str] = ["-O3"]
    if fast_math:
        cuda_flags.append("--use_fast_math")
    if use_gencode:
        cuda_flags.append(f"-gencode=arch=compute_{sm},code=sm_{sm}")
    else:
        cuda_flags.append(f"-arch={sm_tag}")
    if lineinfo:
        cuda_flags.append("-lineinfo")
    if extra_cuda_cflags:
        cuda_flags.extend(f.format(**fmt) for f in extra_cuda_cflags)

    inc_paths: list[str] | None = None
    if include_cuda_home and cuda_home:
        cuda_inc = os.path.join(cuda_home, "include")
        if os.path.isdir(cuda_inc):
            inc_paths = [cuda_inc]

    return load(
        name=resolved_name,
        sources=[str(s) for s in sources],
        build_directory=str(resolved_dir),
        extra_include_paths=inc_paths,
        extra_cflags=list(extra_cflags) if extra_cflags else None,
        extra_cuda_cflags=cuda_flags,
        extra_ldflags=list(extra_ldflags) if extra_ldflags else None,
        verbose=verbose,
    )
