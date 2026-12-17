"""MiniMax-H3 (37.8B FL2VA Joint Audio-Video DiT) Zero-Invasive SM89 Acceleration Plugin.

Integrates ZipTC-H3 kernels (PerRow INT8 + In-Register Top-K BF16 GEMM & Fused SwiGLU,
V3+++ Continuous-FP32 Direct-NHD INT8 Single-GPU & Ring Attention, 2S-FWHT INT4 GEMM/V5 Attn,
Fused DiT Pre-Ops, Full-Duplex POSIX-SHM ZipPipe Ring, and Goldilocks Zero-Order Step Caching)
cleanly into ZipInfer with zero edits to upstream SGLang site-packages.
"""
from __future__ import annotations

from pathlib import Path

CSRC_DIR = Path(__file__).resolve().parents[2] / "kernel" / "csrc" / "ziph3"
PLUGIN_DIR = Path(__file__).resolve().parent

__all__ = ["CSRC_DIR", "PLUGIN_DIR"]
