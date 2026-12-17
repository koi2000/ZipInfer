# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/hc.py)
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from freetoken.utils.arch import is_sm90_supported


@functools.cache
def _pdl_supported() -> bool:
    return is_sm90_supported()


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    # row * stride can overflow int32 for large token counts.
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=_pdl_supported(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=_pdl_supported(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
    )
    return out


@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * inj[:, None]

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    # Launch row-major across streams (pid = row * HC + stream) so all HC streams
    # of a token execute concurrently and share block_output[row] in L2 cache
    # (prevents 4x L2 eviction of block_output at T=4096 prefill).
    pid = tl.program_id(0)
    stream = pid % HC
    row = (pid // HC).to(tl.int64)
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    # Keep the two-axis reduction: flattening the padded tile is ~40% slower
    # at decode sizes.
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # Loading the weight earlier helps decode but keeps the tile live across
    # the reduction and regresses larger batches, so defer it to the norm.
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def hc_combine_and_rmsnorm(
    R: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float,
    hc_count: int,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``hc_combine`` + ``grouped_gemma_rmsnorm`` in a single pass over ``R``.

    Computes:
      ``R_next = R + 2 * sigmoid(s / hc_count) * y``
      ``X_next = grouped_gemma_rmsnorm(R_next, next_norm_w, eps, hc_count)``

    Rounding ``R_next`` to ``R.dtype`` before accumulating RMS matches the
    unfused ``hc_combine -> grouped_gemma_rmsnorm`` boundary to 0 ULP on
    ``R_next`` and 0-1 ULP on ``X_next``. 100% CUDA-Graph safe & batch-invariant.
    """
    N, DIM = R.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert y.shape == (N, hc_dim)
    assert s.shape == (N, hc_count)
    assert R.stride(1) == 1
    assert y.stride(1) == 1
    assert s.stride(1) == 1
    assert next_norm_w.is_contiguous()
    assert next_norm_w.numel() in (hc_dim, DIM)

    if out is None:
        r_next = R.new_empty(R.shape)
    else:
        assert out.shape == R.shape and out.dtype == R.dtype and out.stride(1) == 1
        r_next = out
    x_next = R.new_empty(R.shape)
    if N == 0:
        return r_next, x_next

    BLOCK_SIZE = min(512, max(32, triton.next_power_of_2(hc_dim)))
    num_warps = 8 if hc_dim >= 2048 else 4
    _hc_combine_norm_kernel[(N * hc_count,)](
        y,
        R,
        s,
        next_norm_w,
        r_next,
        x_next,
        y.stride(0),
        R.stride(0),
        s.stride(0),
        r_next.stride(0),
        x_next.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=next_norm_w.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
        num_warps=num_warps,
    )
    return r_next, x_next


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible alias for :func:`hc_combine_and_rmsnorm`."""
    return hc_combine_and_rmsnorm(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


@triton.jit
def _hc_silu_up_gate_mix_m1_kernel(
    lora_ptr,
    rn_ptr,
    w_ptr,
    out_ptr,
    stride_wn,
    HC_DIM: tl.constexpr,
    K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Single-token (T == 1) fused hc_silu + input_mix_weight_up + hc_gate_mix."""
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    mix_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for stream in range(HC):
        gate_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        base_n = (stream * HC_DIM + n_offs).to(tl.int64)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                lk = tl.load(lora_ptr + k_offs).to(tl.float32) / HC
                wt = tl.load(
                    w_ptr + base_n[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mask = k_offs < K
                lk = tl.load(lora_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32) / HC
                wt = tl.load(
                    w_ptr + base_n[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            la = (lk * tl.sigmoid(lk)).to(lora_ptr.dtype.element_ty).to(tl.float32)
            gate_acc += tl.sum(wt * la[None, :], axis=1)
        gate_s = gate_acc.to(rn_ptr.dtype.element_ty).to(tl.float32)
        rn_s = tl.load(rn_ptr + base_n, mask=n_mask, other=0.0).to(tl.float32)
        mix_acc += tl.sigmoid(gate_s) * rn_s

    out = mix_acc / HC
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + n_offs, out, mask=n_mask)


@triton.jit
def _hc_silu_up_gate_mix_tc_kernel(
    lora_ptr,
    rn_ptr,
    w_ptr,
    out_ptr,
    N,
    stride_lora,
    stride_rn,
    stride_wn,
    stride_out,
    HC_DIM: tl.constexpr,
    K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Small-M Tensor-Core fused hc_silu + input_mix_weight_up + hc_gate_mix."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < N
    n_mask = n_offs < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    mix_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for stream in range(HC):
        gate_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        base_n = (stream * HC_DIM + n_offs).to(tl.int64)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                lk = (
                    tl.load(
                        lora_ptr + m_offs[:, None] * stride_lora + k_offs[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    / HC
                )
                wt = tl.load(
                    w_ptr + base_n[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = k_offs < K
                lk = (
                    tl.load(
                        lora_ptr + m_offs[:, None] * stride_lora + k_offs[None, :],
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    / HC
                )
                wt = tl.load(
                    w_ptr + base_n[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
            la = (lk * tl.sigmoid(lk)).to(lora_ptr.dtype.element_ty)
            gate_acc = tl.dot(la, tl.trans(wt), acc=gate_acc)
        gate_s = gate_acc.to(rn_ptr.dtype.element_ty).to(tl.float32)
        rn_s = tl.load(
            rn_ptr + m_offs[:, None] * stride_rn + base_n[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mix_acc += tl.sigmoid(gate_s) * rn_s

    out = mix_acc / HC
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        out_ptr + m_offs[:, None] * stride_out + n_offs[None, :],
        out,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def hc_silu_up_gate_mix(
    lora: torch.Tensor,
    rn: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    """Fused ``hc_silu(lora) -> F.linear(_, w_up) -> hc_gate_mix(rn, gate)`` for unquantized BF16/FP16 ``w_up``.

    Eliminates 2 kernel launches plus both ``[N, K]`` ``lora_act`` and ``[N, HC*H]`` ``gate`` HBM
    round-trips. Keeps exact BF16/FP16 rounding boundaries after ``hc_silu`` and ``w_up`` so
    outputs match the unfused chain to 0-1 ULP. 100% CUDA-Graph safe.
    """
    N, K = lora.shape
    N_rn, DIM = rn.shape
    assert N == N_rn
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert w_up.shape == (DIM, K)
    assert lora.dtype == rn.dtype == w_up.dtype
    assert lora.dtype in (torch.bfloat16, torch.float16)
    assert lora.stride(1) == 1
    assert rn.stride(1) == 1
    assert w_up.stride(1) == 1

    out = rn.new_empty(N, hc_dim)
    if N == 0:
        return out

    if N == 1:
        BLOCK_N = 8
        BLOCK_K = min(64, max(16, triton.next_power_of_2(K)))
        _hc_silu_up_gate_mix_m1_kernel[(triton.cdiv(hc_dim, BLOCK_N),)](
            lora,
            rn,
            w_up,
            out,
            w_up.stride(0),
            HC_DIM=hc_dim,
            K=K,
            HC=hc_count,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            EVEN_K=(K % BLOCK_K == 0),
            launch_pdl=_pdl_supported(),
            num_warps=4,
            num_stages=2,
        )
        return out

    BLOCK_M = 16
    BLOCK_N = 32
    BLOCK_K = 16 if K <= 16 else 32
    _hc_silu_up_gate_mix_tc_kernel[(triton.cdiv(N, BLOCK_M), triton.cdiv(hc_dim, BLOCK_N))](
        lora,
        rn,
        w_up,
        out,
        N,
        lora.stride(0),
        rn.stride(0),
        w_up.stride(0),
        out.stride(0),
        HC_DIM=hc_dim,
        K=K,
        HC=hc_count,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        EVEN_K=(K % BLOCK_K == 0),
        launch_pdl=_pdl_supported(),
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _hc_silu_up_gate_mix_prefill_kernel(
    lora_ptr,
    rn_ptr,
    w_ptr,
    out_ptr,
    stride_l_m,
    stride_rn_m,
    stride_w_n,
    stride_out_m,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    PERM_W: tl.constexpr,
) -> None:
    """Large-M fused ``hc_silu + input_mix_weight_up + hc_gate_mix`` (HC=4, 0 gate HBM roundtrip).

    Eliminates the ``[T, 4*H]`` ``gate`` HBM roundtrip (128-160 MiB/boundary at T=4096) and
    consumes ``w_ptr`` directly whether stored as ``[H, 4, K]`` (``PERM_W=True``, OS-ZipFloat
    permuted scratch) or ``[4, H, K]`` (``PERM_W=False``, standard BF16 layout).
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < T
    offs_h = pid_h * BH + tl.arange(0, BH)
    h_mask = offs_h < H

    BN: tl.constexpr = 4 * BH
    local_n = tl.arange(0, BN)
    if PERM_W:
        offs_n = pid_h * BN + local_n
        n_mask = offs_n < (4 * H)
    else:
        # Interleave streams per hidden column so reshape (BM, BH, 4) matches rn[m, s, h] directly!
        h_of_n = pid_h * BH + (local_n // 4)
        s_of_n = local_n % 4
        offs_n = s_of_n * H + h_of_n
        n_mask = h_of_n < H

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        l_raw = tl.load(
            lora_ptr + offs_m[:, None] * stride_l_m + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scaled = l_raw * 0.25
        la = (scaled * tl.sigmoid(scaled)).to(lora_ptr.dtype.element_ty)
        w_tile = tl.load(
            w_ptr + offs_n[None, :] * stride_w_n + offs_k[:, None],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(la, w_tile, acc=acc)

    # Exact BF16 gate boundary before sigmoid to match unfused F.linear -> hc_gate_mix (0-1 ULP).
    gates = tl.sigmoid(acc.to(rn_ptr.dtype.element_ty).to(tl.float32))
    gates_3d = tl.reshape(gates, (BM, BH, 4))
    s_offs = tl.arange(0, 4)
    rn_idx = s_offs[None, None, :] * H + offs_h[None, :, None]
    rn_3d = tl.load(
        rn_ptr + offs_m[:, None, None] * stride_rn_m + rn_idx,
        mask=m_mask[:, None, None] & h_mask[None, :, None],
        other=0.0,
    ).to(tl.float32)
    mixed = tl.sum(gates_3d * rn_3d, axis=2) * 0.25
    tl.store(
        out_ptr + offs_m[:, None] * stride_out_m + offs_h[None, :],
        mixed.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & h_mask[None, :],
    )


def hc_silu_up_gate_mix_prefill(
    lora: torch.Tensor,
    rn: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int = 4,
    *,
    perm_w: bool = False,
) -> torch.Tensor:
    """Large-M fused ``hc_silu + input_mix_weight_up + hc_gate_mix`` for ``hc_count == 4`` (BF16/FP16).

    Eliminates ``[T, 4*H]`` ``gate`` HBM roundtrip (1.42x-4.44x speedup on T=128..4096) and works
    directly over both ``[H, 4, K]`` (``perm_w=True``) and ``[4, H, K]`` (``perm_w=False``) layouts.
    """
    assert hc_count == 4
    T, K = lora.shape
    T_rn, DIM = rn.shape
    assert T == T_rn and DIM % 4 == 0
    H = DIM // 4
    assert w_up.shape == (DIM, K)
    assert lora.dtype == rn.dtype == w_up.dtype
    assert lora.dtype in (torch.bfloat16, torch.float16)
    assert lora.stride(1) == 1 and rn.stride(1) == 1 and w_up.stride(1) == 1

    out = rn.new_empty(T, H)
    if T == 0:
        return out

    # SM89 L0-tuned tiling: BM=64 for T<=512, BM=128 for T>512
    if T <= 256:
        bm, bh, bk, nw, ns = 64, 16, 64, 4, 2
    elif T <= 512:
        bm, bh, bk, nw, ns = 64, 32, 32, 8, 3
    else:
        bm, bh, bk, nw, ns = 128, 32, 32, 4, 3

    _hc_silu_up_gate_mix_prefill_kernel[(triton.cdiv(T, bm), triton.cdiv(H, bh))](
        lora,
        rn,
        w_up,
        out,
        lora.stride(0),
        rn.stride(0),
        w_up.stride(0),
        out.stride(0),
        T,
        H=H,
        K=K,
        BM=bm,
        BH=bh,
        BK=bk,
        PERM_W=perm_w,
        num_warps=nw,
        num_stages=ns,
    )
    return out


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_and_rmsnorm",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "hc_silu_up_gate_mix",
    "hc_silu_up_gate_mix_prefill",
]
