"""Triton decode kernels for the ZF (ZipFloat-style) lossless BF16 format.

The format is designed so decoding has no serial state and no data-dependent
branching on the hot path:

* the dense exponent code is a byte-sized bit-plane, so one lane owns exactly 8
  consecutive values and reads 1 byte per bit-plane (``bits`` bytes total);
* the per-block exponent table is 8 bytes, loaded once per program and addressed
  by a variable shift (``(table >> 3*code) & 0xFF``) -- no gather table;
* the 2.2% escape values need no index bits: their order of appearance matches
  the lane-major value order, so an intra-program prefix sum over the escape mask
  gives each escaped lane its rank into the per-block escape stream.

One program decodes one block (default 2048 values, one ``gate_up`` row) into a
preallocated BF16 buffer. Everything is fixed-shape, so this is CUDA-graph safe.

``zipfloat`` mode (the published layout: 8 window codes, no escape code, explicit
3-byte records) needs a second, tiny scatter pass (:func:`_zf_fixup_kernel`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:  # script and module import both work; the benchmark runs as a plain script
    from . import zf_codec as zc
except ImportError:
    import zf_codec as zc


@triton.jit
def _zf_decode_kernel(
    plane8_ptr,     # [n]        uint8  : (sign << 7) | mantissa, original order
    expcode_ptr,    # [nb*bits*(block/8)] uint8: code bit-planes, block-major then plane
    lut_ptr,        # [nb*8]     int32  : per-block exponent table (2 words = 8 entries)
    esc_ptr,        # [n_esc]    uint8  : escape exponents, block-major, order of appearance
    esc_off_ptr,    # [nb+1]     int32  : per-block escape start
    out_ptr,        # [n]        int16  : reconstructed BF16 bit patterns
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,     # values per block, must be a multiple of 8
    HAS_ESC: tl.constexpr,   # False for zipfloat mode (all 8 codes are window entries)
):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK // 8)
    j = tl.arange(0, 8)
    offs = pid * BLOCK + lane[:, None] * 8 + j[None, :]

    # One byte of each bit-plane per lane -> 8 dense codes per lane.
    planes = BLOCK // 8
    base = pid * (BITS * planes)
    code = (tl.load(expcode_ptr + base + lane)[:, None] >> j[None, :]) & 1
    if BITS > 1:
        code |= ((tl.load(expcode_ptr + base + planes + lane)[:, None] >> j[None, :]) & 1) << 1
    if BITS > 2:
        code |= ((tl.load(expcode_ptr + base + 2 * planes + lane)[:, None] >> j[None, :]) & 1) << 2

    # 8-entry exponent table, addressed by a variable shift (codes 0..BITS-1 are valid).
    t0 = tl.load(lut_ptr + pid * 2)
    t1 = tl.load(lut_ptr + pid * 2 + 1)
    exp = tl.where(code < 4, (t0 >> (code * 8)) & 0xFF, (t1 >> ((code - 4) * 8)) & 0xFF)

    if HAS_ESC:
        ESC: tl.constexpr = (1 << BITS) - 1
        esc = (code == ESC).to(tl.int32)
        rank_in = tl.cumsum(esc, axis=1) - esc
        lane_tot = tl.sum(esc, axis=1)
        lane_off = tl.cumsum(lane_tot, axis=0) - lane_tot
        rank = rank_in + lane_off[:, None]
        esc_base = tl.load(esc_off_ptr + pid)
        esc_val = tl.load(esc_ptr + esc_base + rank, mask=esc > 0, other=0).to(tl.int32)
        exp = tl.where(esc > 0, esc_val, exp)

    p8 = tl.load(plane8_ptr + offs).to(tl.int32)
    raw = ((p8 & 0x80) << 8) | (exp << 7) | (p8 & 0x7F)
    tl.store(out_ptr + offs, raw.to(tl.int16))


@triton.jit
def _zf_fixup_kernel(
    plane8_ptr,     # [n]     uint8 : (sign << 7) | mantissa
    esc_ptr,        # [n_esc] uint8 : 3-byte records (idx_lo, idx_hi, exponent)
    esc_off_ptr,    # [nb+1]  int32 : per-block record start
    out_ptr,        # [n]     int16 : values to patch
    BLOCK: tl.constexpr,
    REC: tl.constexpr,   # records handled per iteration (bounds the register vector)
):
    # zipfloat mode: the dense pass decoded every value from the 8-wide window, so
    # only the out-of-window values are patched, at scattered positions.
    pid = tl.program_id(0)
    start = tl.load(esc_off_ptr + pid)
    n = tl.load(esc_off_ptr + pid + 1) - start
    for c in range(0, n, REC):
        r = c + tl.arange(0, REC)
        m = r < n
        p = (start + r).to(tl.int64) * 3
        idx = tl.load(esc_ptr + p, mask=m, other=0).to(tl.int32)
        idx |= tl.load(esc_ptr + p + 1, mask=m, other=0).to(tl.int32) << 8
        exp = tl.load(esc_ptr + p + 2, mask=m, other=0).to(tl.int32)
        dst = pid * BLOCK + idx
        p8 = tl.load(plane8_ptr + dst, mask=m, other=0).to(tl.int32)
        raw = ((p8 & 0x80) << 8) | (exp << 7) | (p8 & 0x7F)
        tl.store(out_ptr + dst, raw.to(tl.int16), mask=m)


@triton.jit
def _zf_decode_gemv_kernel(
    plane8_ptr,
    expcode_ptr,
    lut_ptr,
    esc_ptr,
    esc_off_ptr,
    x_ptr,          # [BLOCK]  bf16 : activation row for this block
    out_ptr,        # [nb]     fp32 : y[i] = dot(x, decoded row i), fp32 accumulation
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ESC: tl.constexpr,
):
    # Decode one block straight into registers and consume it with a dot product, so the
    # 4 MiB BF16 row is never materialized: only the compressed bytes are read.
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK // 8)
    j = tl.arange(0, 8)
    planes = BLOCK // 8
    base = pid * (BITS * planes)
    code = (tl.load(expcode_ptr + base + lane)[:, None] >> j[None, :]) & 1
    if BITS > 1:
        code |= ((tl.load(expcode_ptr + base + planes + lane)[:, None] >> j[None, :]) & 1) << 1
    if BITS > 2:
        code |= ((tl.load(expcode_ptr + base + 2 * planes + lane)[:, None] >> j[None, :]) & 1) << 2

    t0 = tl.load(lut_ptr + pid * 2)
    t1 = tl.load(lut_ptr + pid * 2 + 1)
    exp = tl.where(code < 4, (t0 >> (code * 8)) & 0xFF, (t1 >> ((code - 4) * 8)) & 0xFF)
    if HAS_ESC:
        ESC: tl.constexpr = (1 << BITS) - 1
        esc = (code == ESC).to(tl.int32)
        rank_in = tl.cumsum(esc, axis=1) - esc
        lane_tot = tl.sum(esc, axis=1)
        lane_off = tl.cumsum(lane_tot, axis=0) - lane_tot
        rank = rank_in + lane_off[:, None]
        esc_base = tl.load(esc_off_ptr + pid)
        esc_val = tl.load(esc_ptr + esc_base + rank, mask=esc > 0, other=0).to(tl.int32)
        exp = tl.where(esc > 0, esc_val, exp)

    offs = pid * BLOCK + lane[:, None] * 8 + j[None, :]
    p8 = tl.load(plane8_ptr + offs).to(tl.int32)
    raw = ((p8 & 0x80) << 8) | (exp << 7) | (p8 & 0x7F)
    w = tl.load(x_ptr + lane[:, None] * 8 + j[None, :]).to(tl.float32)
    val = raw.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    y = tl.sum(val * w)
    tl.store(out_ptr + pid, y)


@triton.jit
def _zf_decode_plan_kernel(
    stage_ptr,      # [rows, stride] uint8 : row blobs staged over PCIe
    stage_i32,      # the same bytes viewed as int32 (mul of 4 stride)
    dst_ptr,        # [slots, row_values] int16 : per-pool bank cache view
    dst_slots,      # [rows] int32 : cache slot of each staged row
    num_ptr,        # [1]   int64 : number of valid staged rows
    PLANE8_OFF: tl.constexpr,   # byte offsets of each section inside a row blob
    EXPCODE_OFF: tl.constexpr,
    LUT_OFF: tl.constexpr,      # int32-element offsets (LUT_OFF % 4 == 0)
    ESC_OFF_OFF: tl.constexpr,
    ESC_OFF: tl.constexpr,
    ROW_STRIDE,                 # bytes between staged rows
    DST_ROW_BYTES,              # bytes between destination expert rows
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,        # values per block (multiple of 8)
    NB: tl.constexpr,           # blocks per expert row
    HAS_ESC: tl.constexpr,
):
    """Decode a batch of fixed-stride row blobs straight into their cache slots.

    One launch per (bank, route group): the grid is ``rows * NB`` programs and each
    program decodes one block of one staged row. ``num_ptr`` is device-side, so a
    full-hit step launches the same fixed grid and every program exits early; the
    kernel is CUDA-graph safe. Section offsets are compile-time constants of the
    expert shape (``pack_row`` puts the variable-length escapes last).
    """
    pid = tl.program_id(0)
    row = pid // NB
    blk = pid % NB
    n = tl.load(num_ptr)
    if row < n:
        row64 = row.to(tl.int64)
        stage = stage_ptr + row64 * ROW_STRIDE
        i32_row = stage_i32 + row64 * (ROW_STRIDE // 4)
        lane = tl.arange(0, BLOCK // 8)
        j = tl.arange(0, 8)
        planes = BLOCK // 8
        base = stage + EXPCODE_OFF + blk * (BITS * planes)
        code = (tl.load(base + lane)[:, None] >> j[None, :]) & 1
        if BITS > 1:
            code |= ((tl.load(base + planes + lane)[:, None] >> j[None, :]) & 1) << 1
        if BITS > 2:
            code |= ((tl.load(base + 2 * planes + lane)[:, None] >> j[None, :]) & 1) << 2

        t0 = tl.load(i32_row + LUT_OFF + blk * 2)
        t1 = tl.load(i32_row + LUT_OFF + blk * 2 + 1)
        exp = tl.where(code < 4, (t0 >> (code * 8)) & 0xFF, (t1 >> ((code - 4) * 8)) & 0xFF)
        if HAS_ESC:
            ESC: tl.constexpr = (1 << BITS) - 1
            esc = (code == ESC).to(tl.int32)
            rank_in = tl.cumsum(esc, axis=1) - esc
            lane_tot = tl.sum(esc, axis=1)
            lane_off = tl.cumsum(lane_tot, axis=0) - lane_tot
            rank = rank_in + lane_off[:, None]
            esc_base = tl.load(i32_row + ESC_OFF_OFF + blk)
            esc_val = tl.load(stage + ESC_OFF + esc_base + rank, mask=esc > 0, other=0).to(tl.int32)
            exp = tl.where(esc > 0, esc_val, exp)

        offs = blk * BLOCK + lane[:, None] * 8 + j[None, :]
        p8 = tl.load(stage + PLANE8_OFF + offs).to(tl.int32)
        raw = ((p8 & 0x80) << 8) | (exp << 7) | (p8 & 0x7F)
        slot = tl.load(dst_slots + row).to(tl.int64)
        tl.store(dst_ptr + slot * (DST_ROW_BYTES // 2) + offs, raw.to(tl.int16))


def zf_decode_plan(
    stage: torch.Tensor,
    dst: torch.Tensor,
    dst_slots: torch.Tensor,
    num: torch.Tensor,
    layout,
    *,
    row_stride: int,
    dst_row_bytes: int,
    rows: int,
    num_warps: int = 8,
) -> None:
    """Launch :func:`_zf_decode_plan_kernel` over ``rows`` staged row blobs.

    ``layout`` is a parsed row-blob header (``offsets`` from ``zf_codec.parse_header``)
    plus ``cfg``/``n_blocks``; every row of a bank shares it. ``stage`` is the flat
    uint8 staging buffer, ``dst`` the flat int16 view of the bank's slot cache.
    """
    offs = layout["offsets"]
    cfg = layout["cfg"]
    nb = layout["n_blocks"]
    stage_i32 = stage.view(torch.int32)
    _zf_decode_plan_kernel[(rows * nb,)](
        stage,
        stage_i32,
        dst,
        dst_slots,
        num,
        PLANE8_OFF=offs["plane8"],
        EXPCODE_OFF=offs["expcode"],
        LUT_OFF=offs["lut"] // 4,
        ESC_OFF_OFF=offs["esc_off"] // 4,
        ESC_OFF=offs["esc"],
        ROW_STRIDE=row_stride,
        DST_ROW_BYTES=dst_row_bytes,
        BITS=cfg.bits,
        BLOCK=cfg.block,
        NB=nb,
        HAS_ESC=cfg.mode != "zipfloat",
        num_warps=num_warps,
    )


class ZFBundle:
    """Compressed streams as GPU tensor views of a single H2D blob, plus launch config.

    Keeping one blob (instead of one allocation per stream) is what the H2D pipeline
    would copy, so the benchmark measures the same bytes that would cross PCIe.
    """

    def __init__(self, gpu_blob: torch.Tensor, hdr: dict):
        cfg = hdr["cfg"]
        self.blob = gpu_blob
        self.cfg = cfg
        self.n_values = hdr["n_values"]
        self.n_blocks = hdr["n_blocks"]
        offs, sizes, block = hdr["offsets"], hdr["sizes"], cfg.block
        self.plane8 = gpu_blob[offs["plane8"] : offs["plane8"] + sizes["plane8"]]
        self.expcode = gpu_blob[offs["expcode"] : offs["expcode"] + sizes["expcode"]]
        self.lut = gpu_blob[offs["lut"] : offs["lut"] + sizes["lut"]].view(torch.int32)
        self.esc = gpu_blob[offs["esc"] : offs["esc"] + sizes["esc"]]
        self.esc_off = gpu_blob[offs["esc_off"] : offs["esc_off"] + sizes["esc_off"]].view(
            torch.int32
        )
        assert block % 8 == 0
        assert self.lut.numel() == 2 * self.n_blocks, (self.lut.numel(), self.n_blocks)

    @property
    def nbytes(self) -> int:
        return self.blob.numel()

    def __repr__(self) -> str:
        return f"ZFBundle({self.cfg}, values={self.n_values}, blocks={self.n_blocks})"


def bundle_from_host(host_blob: bytes, device: str, non_blocking: bool = False) -> ZFBundle:
    """Parse the host blob's header and stage it to ``device`` as one contiguous buffer."""
    hdr = zc.parse_header(host_blob)
    if isinstance(host_blob, (bytes, bytearray)):
        host_blob = torch.frombuffer(bytearray(host_blob), dtype=torch.uint8)
    gpu = host_blob.to(device, non_blocking=non_blocking)
    return ZFBundle(gpu, hdr)


def zf_decode(
    bundle: ZFBundle,
    out: torch.Tensor | None = None,
    num_warps: int = 8,
    n_blocks: int | None = None,
) -> torch.Tensor:
    """Decode a bundle into exact BF16 bit patterns (returns an int16 buffer viewable as bf16)."""
    cfg = bundle.cfg
    block = cfg.block
    n_blocks = bundle.n_blocks if n_blocks is None else n_blocks
    if out is None:
        out = torch.empty(n_blocks * block, dtype=torch.int16, device=bundle.blob.device)
    has_esc = cfg.mode != "zipfloat"
    _zf_decode_kernel[(n_blocks,)](
        bundle.plane8,
        bundle.expcode,
        bundle.lut,
        bundle.esc,
        bundle.esc_off,
        out,
        BITS=cfg.bits,
        BLOCK=block,
        HAS_ESC=has_esc,
        num_warps=num_warps,
    )
    if not has_esc:
        _zf_fixup_kernel[(n_blocks,)](
            bundle.plane8, bundle.esc, bundle.esc_off, out, BLOCK=block, REC=256, num_warps=4
        )
    return out


def zf_decode_gemv(
    bundle: ZFBundle, x: torch.Tensor, out: torch.Tensor | None = None, num_warps: int = 8
) -> torch.Tensor:
    """Fused decode + row dot product: no BF16 row is materialized (``x`` is [block] bf16)."""
    cfg = bundle.cfg
    block = cfg.block
    if block != x.numel():
        raise ValueError(f"x must hold exactly one block ({block} values)")
    if out is None:
        out = torch.empty(bundle.n_blocks, dtype=torch.float32, device=bundle.blob.device)
    _zf_decode_gemv_kernel[(bundle.n_blocks,)](
        bundle.plane8,
        bundle.expcode,
        bundle.lut,
        bundle.esc,
        bundle.esc_off,
        x,
        out,
        BITS=cfg.bits,
        BLOCK=block,
        HAS_ESC=cfg.mode != "zipfloat",
        num_warps=num_warps,
    )
    return out
