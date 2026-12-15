"""Reference lossless BF16 row codec: format and independent numpy encoder/decoder.

Implements fixed-stride exponent-LUT coding (mode ``freq`` / ``window``) alongside the published
ZipFloat contiguous-window layout (DAC'26, https://dl.acm.org/doi/10.1145/3770743.3804017) for
lossless BF16 weight compression without serial entropy decoding. Sign and mantissa stay raw
(8 bits), so nothing is approximated and GPU decoding uses a pure gather/shift kernel.

This module is the single source of truth for the byte layout. ``decode`` is an
independent numpy implementation (no shared helpers with the encoder's code path
beyond the format constants) so an encoder bug cannot hide behind a matching decoder.

Per block of ``block`` values (default 2048 = one gate_up row of Qwen3.6):

==========================  ==============================================  ================
stream                      contents                                        bytes / block
==========================  ==============================================  ================
``plane8``                  ``(sign << 7) | mantissa``, one byte per value  ``block``
``expcode``                  ``bits`` bit-planes of the dense exponent code  ``bits*block/8``
``lut``                      7 exponent bytes + 1 spare (escape) byte           ``8``
``esc_off`` / ``esc``       per-block escape counts / escape payloads        ``4`` + payload
==========================  ==============================================  ================

The dense code is ``log2``-bit and either indexes an *arbitrary* per-block table of
``2**bits - 1`` exponents (mode ``freq``: the most frequent ones) or a *contiguous*
window (mode ``window``: best start; mode ``zipfloat``: ZipFloat's fixed rule
``[MD - delta, MD - delta + 8)``). The last dense code is the escape: its exponent
is not in the table, so it travels in the per-block ``esc`` stream, in order of
appearance. The decoder recovers each escape's slot with a prefix sum over the
escape mask (``rank``), so the escape stream needs no index bits -- 1 byte per
escape, against 2 bytes for ZipFloat's ``<11-bit index, 5-bit exponent>`` records.
``zipfloat`` mode uses all ``2**bits`` codes for the window and keeps explicit
3-byte ``(idx_lo, idx_hi, exp)`` records instead, because only 8 codes exist and
outliers then need their position (that is the published ZipFloat layout).

Lossless guarantee: exponent, sign and mantissa are copied as raw bit fields. NaN,
Inf, subnormals and +-0 round-trip like any other pattern -- no special cases.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

ZF_MAGIC = 0x5A464C31  # "ZFL1"
ZF_HEADER_BYTES = 256
_SECTION_ALIGN = 256

MODE_FREQ = 0  # arbitrary top-(2^bits-1) frequent exponents
MODE_WINDOW = 1  # best contiguous window of 2^bits-1 exponents
MODE_ZIPFLOAT = 2  # ZipFloat fixed rule: 8-wide window at MD - delta, sparse records
_MODE_IDS = {"freq": MODE_FREQ, "window": MODE_WINDOW, "zipfloat": MODE_ZIPFLOAT}
_MODE_NAMES = {v: k for k, v in _MODE_IDS.items()}


@dataclass(frozen=True)
class ZFConfig:
    """Codec parameters. ``bits`` is the dense exponent code width (2 or 3)."""

    bits: int = 3
    block: int = 2048
    mode: str = "freq"
    delta: int = 6  # only for mode="zipfloat"

    def __post_init__(self):
        if self.bits not in (2, 3):
            raise ValueError(f"bits must be 2 or 3, got {self.bits}")
        if self.mode not in _MODE_IDS:
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.block <= 0 or self.block % 8:
            raise ValueError("block must be a positive multiple of 8")
        if self.mode == "zipfloat" and self.bits != 3:
            raise ValueError("zipfloat mode needs bits=3 (8-wide window)")
        if self.mode == "zipfloat" and (1 << self.bits) != 8:
            raise ValueError("zipfloat window is 8 exponents")

    @property
    def n_codes(self) -> int:
        return 1 << self.bits

    @property
    def n_modes(self) -> int:
        """Table entries actually usable for exponents (the rest are escape)."""
        return 8 if self.mode == "zipfloat" else self.n_codes - 1

    @property
    def escape_code(self) -> int:
        return self.n_codes - 1  # freq/window only: last code is the escape


def _hist(exp: np.ndarray, nb: int, block: int) -> np.ndarray:
    """[nb, block] exponent bytes -> [nb, 256] int32 histogram."""
    offs = (np.arange(nb, dtype=np.int64) * 256)[:, None]
    flat = (exp.astype(np.int64) + offs).ravel()
    return np.bincount(flat, minlength=nb * 256).reshape(nb, 256).astype(np.int32)


def _window_sums(hist: np.ndarray, width: int) -> np.ndarray:
    """[nb, 256] counts -> [nb, 256] count inside the window starting at each exponent."""
    c = np.cumsum(hist, axis=1, dtype=np.int64)
    win = np.full(hist.shape, -1, dtype=np.int64)
    n_valid = 256 - width + 1
    win[:, :n_valid] = c[:, width - 1 :]
    win[:, 1:] -= c[:, :-1]
    win[:, n_valid:] = -1
    return win


def _select_lut(hist: np.ndarray, cfg: ZFConfig) -> np.ndarray:
    """Choose each block's exponent table -> [nb, 8] uint8 (7 entries + escape slot)."""
    nb = hist.shape[0]
    # Always 8 columns: the GPU kernel reads the table as two int32 words, so an
    # 8-byte slot per block keeps one code path for bits=2 and bits=3.
    lut = np.zeros((nb, 8), dtype=np.uint8)
    if cfg.mode == "freq":
        # argsort is stable, so equal counts keep the smaller exponent: deterministic.
        order = np.argsort(-hist, axis=1, kind="stable")[:, : cfg.n_modes]
        lut[:, : cfg.n_modes] = order.astype(np.uint8)
    elif cfg.mode == "window":
        lb = _window_sums(hist, cfg.n_modes).argmax(axis=1)
        lut[:, : cfg.n_modes] = lb[:, None] + np.arange(cfg.n_modes, dtype=np.uint8)
    else:  # zipfloat fixed rule, clamped into the byte range
        md = hist.argmax(axis=1)
        lb = np.clip(md - cfg.delta, 0, 256 - cfg.n_modes)
        lut[:, : cfg.n_modes] = lb[:, None] + np.arange(cfg.n_modes, dtype=np.uint8)
    return lut


def encode(x: np.ndarray, cfg: ZFConfig = ZFConfig()) -> dict:
    """Encode flat BF16 bit patterns (uint16) into the ZF streams."""
    x = np.ascontiguousarray(x)
    if x.dtype != np.uint16:
        raise TypeError(f"expected uint16 bit patterns, got {x.dtype}")
    n = x.size
    if n == 0 or n % cfg.block:
        raise ValueError(f"{n} values is not a positive multiple of block={cfg.block}")
    nb = n // cfg.block
    block = cfg.block
    raw = x.reshape(nb, block).astype(np.int32)
    exp = (raw >> 7) & 0xFF
    plane8 = ((((raw >> 15) & 1) << 7) | (raw & 0x7F)).astype(np.uint8)

    hist = _hist(exp, nb, block)
    lut = _select_lut(hist, cfg)

    # exponent -> dense code; anything not in the table keeps the escape sentinel.
    sentinel = 1 << 7  # one past any legal code, fits in uint8 for bits<=3
    codemap = np.full((nb, 256), sentinel, dtype=np.uint8)
    row_ids = np.arange(nb)[:, None]
    codemap[row_ids, lut[:, : cfg.n_modes]] = np.arange(cfg.n_modes, dtype=np.uint8)
    codes = codemap[row_ids, exp]  # [nb, block]
    is_esc = codes == sentinel
    # Escape slots still need *some* dense code: freq/window mark them with the
    # reserved escape code, zipfloat has no spare code so the sparse record
    # overwrites the decoded byte instead and the dense code is free.
    fill = 0 if cfg.mode == "zipfloat" else cfg.escape_code
    dense = np.where(is_esc, fill, codes).astype(np.uint8)

    # code bit-planes, block-major then plane: [nb, bits, block/8]
    planes = [
        np.packbits(((dense >> b) & 1).astype(np.uint8), axis=1, bitorder="little")
        for b in range(cfg.bits)
    ]
    expcode = np.stack(planes, axis=1).reshape(-1)

    per_block = is_esc.reshape(nb, block).sum(axis=1)  # [nb]
    esc_off = np.zeros(nb + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(per_block, dtype=np.uint64)
    flat_esc = is_esc.ravel()
    if cfg.mode == "zipfloat":
        pos = (np.nonzero(flat_esc)[0] % block).astype(np.uint32)
        esc = np.stack(
            [
                (pos & 0xFF).astype(np.uint8),
                (pos >> 8).astype(np.uint8),
                exp.ravel()[flat_esc].astype(np.uint8),
            ],
            axis=1,
        ).astype(np.uint8).reshape(-1)
    else:
        esc = exp.ravel()[flat_esc].astype(np.uint8)

    return {
        "plane8": plane8.reshape(-1),
        "expcode": expcode,
        "lut": lut.reshape(-1),
        "esc": esc,
        "esc_off": esc_off,
        "n_values": np.uint32(n),
        "n_blocks": np.uint32(nb),
    }


def concat_parts(parts: list[dict]) -> dict:
    """Merge independently encoded pieces (e.g. expert rows) into one set of streams.

    Rows are compressed one at a time and concatenated, which keeps host memory flat for
    a large benchmark working set; the format is row-agnostic, so a merged bundle is just
    a bigger blob (block ids are contiguous, escape offsets are shifted).
    """
    if not parts:
        raise ValueError("no parts")
    esc_off = []
    shift = 0
    for i, p in enumerate(parts):
        off = p["esc_off"].astype(np.int64) + shift
        esc_off.append(off if i == 0 else off[1:])  # drop the shared boundary entry
        shift += int(p["esc_off"][-1])
    n_blocks = sum(int(p["n_blocks"]) for p in parts)
    merged_off = np.concatenate(esc_off).astype(np.uint32)
    if merged_off.size != n_blocks + 1:
        raise AssertionError((merged_off.size, n_blocks))
    return {
        "lut": np.concatenate([p["lut"] for p in parts]),
        "plane8": np.concatenate([p["plane8"] for p in parts]),
        "expcode": np.concatenate([p["expcode"] for p in parts]),
        "esc": np.concatenate([p["esc"] for p in parts]),
        "esc_off": merged_off,
        "n_values": np.uint32(sum(int(p["n_values"]) for p in parts)),
        "n_blocks": np.uint32(n_blocks),
    }


def decode(comp: dict, cfg: ZFConfig = ZFConfig()) -> np.ndarray:
    """Decode the ZF streams back to exact BF16 bit patterns (uint16)."""
    n = int(comp["n_values"])
    nb = int(comp["n_blocks"])
    block = cfg.block
    if n != nb * block:
        raise ValueError("compressed header disagrees with config")

    planes = comp["expcode"].reshape(nb, cfg.bits, block // 8)
    codes = np.zeros((nb, block), dtype=np.uint8)
    for b in range(cfg.bits):
        codes |= (
            np.unpackbits(planes[:, b, :], axis=1, bitorder="little")[:, :block] << b
        ).astype(np.uint8)

    lut = comp["lut"].reshape(nb, 8)
    exp = lut[np.arange(nb)[:, None], codes].astype(np.uint8)  # escape slots are garbage
    flat_exp = exp.ravel()
    if cfg.mode == "zipfloat":
        esc_off = comp["esc_off"].astype(np.int64)
        rec = comp["esc"].reshape(-1, 3).astype(np.int64)
        blk = np.repeat(np.arange(nb), np.diff(esc_off))
        idx = (rec[:, 0] | (rec[:, 1] << 8)) + blk * block
        flat_exp[idx] = rec[:, 2]
    else:
        esc = comp["esc"].astype(np.uint8)
        mask = codes.ravel() == cfg.escape_code
        flat_exp[mask] = esc

    p8 = comp["plane8"].astype(np.int32)
    raw = ((p8 & 0x80) << 8) | (flat_exp.astype(np.int32) << 7) | (p8 & 0x7F)
    return (raw & 0xFFFF).astype(np.uint16)


def pack(comp: dict, cfg: ZFConfig) -> bytes:
    """Serialize the streams into one contiguous blob (sections 256B aligned)."""
    sections = ["lut", "plane8", "expcode", "esc", "esc_off"]
    blobs = {k: np.ascontiguousarray(comp[k]).tobytes() for k in sections}
    # The header sizes are derived from the counts, so mismatched arrays would silently
    # truncate the blob (a bug this check has already caught once).
    nb, n = int(comp["n_blocks"]), int(comp["n_values"])
    expect = {
        "lut": nb * 8,
        "plane8": n,
        "expcode": nb * cfg.bits * (cfg.block // 8),
        "esc": int(comp["esc_off"][-1]) * (3 if cfg.mode == "zipfloat" else 1),
        "esc_off": (nb + 1) * 4,
    }
    for k in sections:
        if len(blobs[k]) != expect[k]:
            raise ValueError(f"{k} stream has {len(blobs[k])} bytes, header says {expect[k]}")
    offs: dict[str, int] = {}
    cur = ZF_HEADER_BYTES
    for k in sections:
        pad = (-cur) % _SECTION_ALIGN
        cur += pad
        offs[k] = cur
        cur += len(blobs[k])
    hdr = struct.pack(
        "<IIIIIIIQ" + "Q" * len(sections),
        ZF_MAGIC,
        1,
        cfg.bits,
        cfg.block,
        int(comp["n_values"]),
        int(comp["n_blocks"]),
        _MODE_IDS[cfg.mode],
        int(comp["esc_off"][-1]),
        *(offs[k] for k in sections),
    )
    out = bytearray(cur)
    out[: len(hdr)] = hdr
    for k in sections:
        out[offs[k] : offs[k] + len(blobs[k])] = blobs[k]
    return bytes(out)


# Single-expert ("row blob") layout: the variable-length escape payload is LAST, so
# every other section has a fixed offset across rows of the same expert shape. The
# engine stages one whole row blob per expert at a fixed stride and decodes it with
# one offset per section; see ``pack_row``.
ROW_SECTIONS = ("lut", "plane8", "expcode", "esc_off", "esc")


def row_layout(comp: dict, cfg: ZFConfig) -> tuple[dict, dict, int]:
    """Offsets/sizes of a standalone row blob (esc last, each section 256B aligned)."""
    nb, n = int(comp["n_blocks"]), int(comp["n_values"])
    rec = 3 if cfg.mode == "zipfloat" else 1
    sizes = {
        "lut": nb * 8,
        "plane8": n,
        "expcode": nb * cfg.bits * (cfg.block // 8),
        "esc_off": (nb + 1) * 4,
        "esc": int(comp["esc_off"][-1]) * rec,
    }
    offs: dict[str, int] = {}
    cur = ZF_HEADER_BYTES
    for k in ROW_SECTIONS:
        cur += (-cur) % _SECTION_ALIGN
        offs[k] = cur
        cur += sizes[k]
    return offs, sizes, cur


def pack_row(comp: dict, cfg: ZFConfig, stride: int) -> bytes:
    """Serialize one expert row into a fixed-size padded blob (``stride`` bytes).

    Same header/streams as :func:`pack`, but ``esc`` is the last section, so all
    earlier section offsets depend only on the expert shape (not on the row's escape
    count). That is what lets the engine copy a batch of row blobs at one fixed stride
    and decode them with one set of per-section offsets.
    """
    offs, sizes, end = row_layout(comp, cfg)
    if end > stride:
        raise ValueError(f"row blob needs {end} bytes, stride is {stride}")
    nb = int(comp["n_blocks"])
    expect = {
        "lut": nb * 8,
        "plane8": int(comp["n_values"]),
        "expcode": nb * cfg.bits * (cfg.block // 8),
        "esc": 3 * int(comp["esc_off"][-1]) if cfg.mode == "zipfloat" else int(comp["esc_off"][-1]),
        "esc_off": (nb + 1) * 4,
    }
    for k in ROW_SECTIONS:
        nbytes = np.asarray(comp[k]).nbytes
        if nbytes != expect[k]:
            raise ValueError(f"{k} stream has {nbytes} bytes, header says {expect[k]}")
    hdr = struct.pack(
        "<IIIIIIIQ" + "Q" * len(_SECTIONS),
        ZF_MAGIC,
        2,  # version 2 = row blob (esc last); parse_header ignores the version
        cfg.bits,
        cfg.block,
        int(comp["n_values"]),
        nb,
        _MODE_IDS[cfg.mode],
        int(comp["esc_off"][-1]),
        *(offs[k] for k in _SECTIONS),
    )
    out = bytearray(stride)
    out[: len(hdr)] = hdr
    for k in ROW_SECTIONS:
        data = np.ascontiguousarray(comp[k]).tobytes()
        out[offs[k] : offs[k] + len(data)] = data
    return bytes(out)


_SECTIONS = ("lut", "plane8", "expcode", "esc", "esc_off")


def parse_header(blob: bytes) -> dict:
    """Read the fixed-size header: config, value/block counts, escape total, byte offsets."""
    n_sections = len(_SECTIONS)
    vals = struct.unpack_from("<IIIIIIIQ" + "Q" * n_sections, blob, 0)
    magic, _ver, bits, block, n, nb, mode_id = vals[:7]
    if magic != ZF_MAGIC:
        raise ValueError("not a ZF blob")
    esc_total = vals[7]
    offs = dict(zip(_SECTIONS, vals[8 : 8 + n_sections]))
    cfg = ZFConfig(bits=bits, block=block, mode=_MODE_NAMES[mode_id])
    rec = 3 if mode_id == MODE_ZIPFLOAT else 1
    sizes = {
        "lut": nb * 8,
        "plane8": n,
        "expcode": nb * bits * (block // 8),
        "esc": esc_total * rec,
        "esc_off": (nb + 1) * 4,
    }
    end = max(offs[k] + sizes[k] for k in _SECTIONS)
    if end > len(blob):
        raise ValueError(f"truncated ZF blob: header needs {end} bytes, got {len(blob)}")
    return {
        "cfg": cfg,
        "n_values": n,
        "n_blocks": nb,
        "esc_total": esc_total,
        "offsets": offs,
        "sizes": sizes,
    }


def unpack(blob: bytes) -> tuple[dict, ZFConfig]:
    """Inverse of :func:`pack`; returns streams plus the config read from the header."""
    hdr = parse_header(blob)
    cfg, n, nb, esc_total = hdr["cfg"], hdr["n_values"], hdr["n_blocks"], hdr["esc_total"]
    offs, sizes = hdr["offsets"], hdr["sizes"]

    def take(name, dtype):
        return np.frombuffer(blob, dtype=dtype, count=sizes[name] // np.dtype(dtype).itemsize,
                            offset=offs[name]).copy()

    comp = {
        "lut": take("lut", np.uint8),
        "plane8": take("plane8", np.uint8),
        "expcode": take("expcode", np.uint8),
        "esc": take("esc", np.uint8),
        "esc_off": take("esc_off", np.uint32),
        "n_values": np.uint32(n),
        "n_blocks": np.uint32(nb),
    }
    return comp, cfg


def bits_per_value(blob: bytes, n_values: int) -> float:
    return 8.0 * len(blob) / n_values
