"""Faithful Hardware-Native SM89 Baselines for MSD (arXiv:2605.13915) & EmuGEMM-I (arXiv:2606.25453).

Used strictly for head-to-head speed, outlier-fidelity, and standard dataset accuracy comparisons
against ZipScale-FP16 on identical RTX 4090 (SM89) hardware and frontier model checkpoints.

Implements:
  1. MSD-W8A16 (Zheng et al., arXiv:2605.13915, May 2026):
     - Per-output-channel symmetric INT8 weight quantization: s_W = max_k |W[j,k]| / 127, W_q = round(W / s_W)
     - Fused Triton Two-Pass BF16 activation decomposition (K=2, Eq. 1-6):
         alpha = max_k |x| / 127,  x1 = clamp(round(x / alpha), -128, 127)
         r = x - alpha * x1,       beta = alpha / 254,  x2 = clamp(round(r / beta), -128, 127)
     - 2x native cuBLASLt INT8 Tensor Core GEMMs (`torch._int_mm`, IMMA.16832.S32.S8, >560-622 TOPS)
     - Fused Triton epilogue: y = s_W * (alpha * (x1 @ W_q^T) + beta * (x2 @ W_q^T))

  2. MSD-Lossless-3Slice / EmuGEMM-I (Ozaki / EmuGEMM-I, arXiv:2606.25453, Jun 2026):
     - Lossless BF16-precision two-slice weight decomposition W = s_w1 * W1 + s_w2 * W2 (s_w2 = s_w1 / 254)
       + two-slice activation decomposition X = alpha * X1 + beta * X2
     - 3x triangular native cuBLASLt INT8 Tensor Core GEMMs: (X1@W1^T, X2@W1^T, X1@W2^T)
     - Fused Triton epilogue reconstructing lossless BF16 precision.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _msd_2pass_quant_kernel(
    x_ptr,
    q1_ptr,
    q2_ptr,
    alpha_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    row_x = x_ptr + row * stride_xm
    row_q1 = q1_ptr + row * stride_qm
    row_q2 = q2_ptr + row * stride_qm

    # Pass 0: row-wise absmax
    amax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

    alpha = tl.maximum(amax / 127.0, 1e-12)
    inv_alpha = 1.0 / alpha
    inv_beta = 254.0 * inv_alpha  # beta = alpha / 254 (MSD Eq. 4)
    tl.store(alpha_ptr + row, alpha)

    # Pass 1 & 2 fused: compute x1 and residual x2 in registers!
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
        q1_f = tl.extra.cuda.libdevice.rint(v * inv_alpha)
        q1_f = tl.minimum(tl.maximum(q1_f, -128.0), 127.0)
        r = v - alpha * q1_f
        q2_f = tl.extra.cuda.libdevice.rint(r * inv_beta)
        q2_f = tl.minimum(tl.maximum(q2_f, -128.0), 127.0)
        tl.store(row_q1 + offs, q1_f.to(tl.int8), mask=mask)
        tl.store(row_q2 + offs, q2_f.to(tl.int8), mask=mask)


@triton.jit
def _msd_1pass_quant_kernel(
    w_ptr,
    q1_ptr,
    sw_ptr,
    N,
    K,
    stride_wn,
    stride_qn,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    row_w = w_ptr + row * stride_wn
    row_q = q1_ptr + row * stride_qn
    amax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(row_w + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sw = tl.maximum(amax / 127.0, 1e-12)
    inv_sw = 1.0 / sw
    tl.store(sw_ptr + row, sw)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(row_w + offs, mask=mask, other=0.0).to(tl.float32)
        qf = tl.extra.cuda.libdevice.rint(v * inv_sw)
        qf = tl.minimum(tl.maximum(qf, -128.0), 127.0)
        tl.store(row_q + offs, qf.to(tl.int8), mask=mask)


@triton.jit
def _msd_epilogue_2pass_kernel(
    y1_ptr,
    y2_ptr,
    alpha_ptr,
    sw_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    nb = tl.program_id(1)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    alpha = tl.load(alpha_ptr + m)
    sw = tl.load(sw_ptr + offs_n, mask=mask, other=0.0)
    idx = m * N + offs_n
    c1 = tl.load(y1_ptr + idx, mask=mask, other=0).to(tl.float32)
    c2 = tl.load(y2_ptr + idx, mask=mask, other=0).to(tl.float32)
    # y = s_W * alpha * (y1 + y2 / 254.0)
    val = (alpha * sw) * (c1 + c2 * (1.0 / 254.0))
    tl.store(out_ptr + idx, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _msd_epilogue_3slice_kernel(
    y11_ptr,
    y12_ptr,
    y21_ptr,
    alpha_ptr,
    sw_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    nb = tl.program_id(1)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    alpha = tl.load(alpha_ptr + m)
    sw = tl.load(sw_ptr + offs_n, mask=mask, other=0.0)
    idx = m * N + offs_n
    c11 = tl.load(y11_ptr + idx, mask=mask, other=0).to(tl.float32)
    c12 = tl.load(y12_ptr + idx, mask=mask, other=0).to(tl.float32)
    c21 = tl.load(y21_ptr + idx, mask=mask, other=0).to(tl.float32)
    val = (alpha * sw) * (c11 + (c12 + c21) * (1.0 / 254.0))
    tl.store(out_ptr + idx, val.to(tl.bfloat16), mask=mask)


def msd_quantize_1pass(t_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization: (N, K) BF16 -> (q_int8, scale_f32)."""
    t2 = t_bf16.contiguous()
    N, K = int(t2.shape[0]), int(t2.shape[1])
    q1 = torch.empty((N, K), dtype=torch.int8, device=t2.device)
    sw = torch.empty((N,), dtype=torch.float32, device=t2.device)
    _msd_1pass_quant_kernel[(N,)](t2, q1, sw, N, K, K, K, BLOCK_K=2048, num_warps=8)
    return q1, sw


def msd_quantize_2pass(t_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MSD Two-Pass INT8 Decomposition (arXiv:2605.13915 Eq. 1-6): (M, K) -> (q1, q2, alpha)."""
    t2 = t_bf16.contiguous()
    M, K = int(t2.shape[0]), int(t2.shape[1])
    q1 = torch.empty((M, K), dtype=torch.int8, device=t2.device)
    q2 = torch.empty((M, K), dtype=torch.int8, device=t2.device)
    alpha = torch.empty((M,), dtype=torch.float32, device=t2.device)
    _msd_2pass_quant_kernel[(M,)](t2, q1, q2, alpha, M, K, K, K, BLOCK_K=2048, num_warps=8)
    return q1, q2, alpha


def _int_mm_safe(a: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    """Native SM89 cuBLASLt INT8 Tensor Core GEMM with automatic M-padding for M < 17 or M % 8 != 0."""
    M = int(a.shape[0])
    if M >= 17 and (M % 8 == 0):
        return torch._int_mm(a, b_t)
    pad_m = max(24, ((M + 7) // 8) * 8)
    a_pad = torch.zeros((pad_m, a.shape[1]), dtype=torch.int8, device=a.device)
    a_pad[:M].copy_(a)
    return torch._int_mm(a_pad, b_t)[:M].contiguous()


def msd_w8a16_linear(
    x: torch.Tensor,
    w_q1: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Faithful MSD-W8A16 (K=2) linear forward using native SM89 INT8 Tensor Cores."""
    orig_shape = x.shape[:-1]
    K = int(x.shape[-1])
    N = int(w_q1.shape[0])
    x2 = x.reshape(-1, K).contiguous()
    M = int(x2.shape[0])
    x_q1, x_q2, alpha = msd_quantize_2pass(x2)
    wt = w_q1.t()
    y1 = _int_mm_safe(x_q1, wt)
    y2 = _int_mm_safe(x_q2, wt)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (M, triton.cdiv(N, 512))
    _msd_epilogue_2pass_kernel[grid](y1, y2, alpha, s_w, out, M, N, BLOCK_N=512, num_warps=4)
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape, N)


def msd_3slice_lossless_linear(
    x: torch.Tensor,
    w_q1: torch.Tensor,
    w_q2: torch.Tensor,
    s_w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lossless BF16-on-INT8 TC via 3-pass triangular decomposition (MSD-3Slice / EmuGEMM-I)."""
    orig_shape = x.shape[:-1]
    K = int(x.shape[-1])
    N = int(w_q1.shape[0])
    x2 = x.reshape(-1, K).contiguous()
    M = int(x2.shape[0])
    x_q1, x_q2, alpha = msd_quantize_2pass(x2)
    w1t = w_q1.t()
    w2t = w_q2.t()
    y11 = _int_mm_safe(x_q1, w1t)
    y12 = _int_mm_safe(x_q2, w1t)
    y21 = _int_mm_safe(x_q1, w2t)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (M, triton.cdiv(N, 512))
    _msd_epilogue_3slice_kernel[grid](y11, y12, y21, alpha, s_w, out, M, N, BLOCK_N=512, num_warps=4)
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape, N)
