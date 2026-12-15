"""Host-side compressed expert banks for the ZipFloat H2D path.

At model load (or on first use) every BF16 expert bank row is encoded once into a
standalone, fixed-stride ZipFloat row blob (``zf_codec.pack_row``) and pinned, so the
existing multi-bank H2D copy can move compressed rows with fixed strides. The
representation is cached on disk, keyed by a fingerprint of the source row bytes, so
repeated runs load instead of re-encoding.

Per expert row the blob is ``header | lut | plane8 | expcode | esc_off | esc`` with
``esc`` last: every other section offset depends only on the expert shape, so a batch
of rows can be decoded with one set of offsets (``zf_kernel.zf_decode_plan``). The
variable escape payload is the only reason rows differ in length; the fixed stride is
the max row length rounded to 4 KiB, so the ratio loss is a few KiB per row (~0.1%).

The BF16 banks stay resident: prefill still streams whole layers from them, and the
compressed copy is an additional decode-miss representation. Readers that cannot use
it (prefill, CPU/hybrid decode, non-divisible shapes) keep the raw path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from freetoken.moe.host_banks import HostBank, read_range_into
from freetoken.utils import init_logger

from . import zf_codec as zc
from . import zf_kernel as zk

logger = init_logger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_FILE_MAGIC = "ZFRB1"
_ROW_HEADER_BYTES = 4096  # file header; rows start page-aligned for O_DIRECT
# The format's block is one gate_up row (2048 values) and also divides a down expert;
# a flat per-expert encode is the best ratio and needs no row alignment.
_BLOCK = 2048
_BITS = 3
_MODE = "freq"
_DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "freetoken", "zipfloat")


def zipfloat_enabled() -> bool:
    return os.getenv("FREETOKEN_ZIPFLOAT_H2D", "").strip().lower() in _TRUE


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _workers() -> int:
    return max(1, _env_int("FREETOKEN_ZIPFLOAT_WORKERS", min(16, os.cpu_count() or 8)))


@dataclass
class ZFBankLayer:
    """One compressed (bank, layer): its pinned rows plus the row-blob layout."""

    host: HostBank
    stride: int
    n_values: int
    n_blocks: int
    layout: dict  # zf_codec.parse_header() of any row
    raw_bytes: int

    @property
    def rows(self) -> torch.Tensor:
        return self.host.tensor

    def __repr__(self) -> str:
        return (
            f"ZFBankLayer(experts={self.host.tensor.shape[0]}, "
            f"stride={self.stride / 2**20:.3f} MiB, ratio={self.raw_bytes / (self.stride * self.host.tensor.shape[0]):.3f}x)"
        )


class ZFHostBanks:
    """Compressed host representation of every BF16 expert bank, per layer."""

    def __init__(
        self,
        banks: dict[str, list[ZFBankLayer]],
        sources: dict[str, list[torch.Tensor]],
        cfg: zc.ZFConfig,
        cache_dir: str,
    ) -> None:
        self.banks = banks
        self.sources = sources
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.bank_names = tuple(banks)
        self.stride = {name: max(bl.stride for bl in per_layer) for name, per_layer in banks.items()}
        self.raw_bytes = {name: sum(bl.raw_bytes for bl in per_layer) for name, per_layer in banks.items()}
        self.comp_bytes = {
            name: sum(bl.stride * bl.host.tensor.shape[0] for bl in per_layer)
            for name, per_layer in banks.items()
        }

    # ------------------------------------------------------------------ stats

    def raw_total(self) -> int:
        return sum(self.raw_bytes.values())

    def comp_total(self) -> int:
        return sum(self.comp_bytes.values())

    def ratio(self) -> float:
        return self.raw_total() / self.comp_total() if self.comp_total() else 0.0

    def stats_line(self) -> str:
        parts = []
        for name, per_layer in self.banks.items():
            rows = sum(bl.host.tensor.shape[0] for bl in per_layer)
            parts.append(
                f"{name} {self.raw_bytes[name] / 2**30:.2f} GiB -> {self.comp_bytes[name] / 2**30:.2f} GiB "
                f"({self.raw_bytes[name] / self.comp_bytes[name]:.3f}x, {rows} experts)"
            )
        return (
            f"ZipFloat host banks: {self.raw_total() / 2**30:.2f} GiB BF16 -> "
            f"{self.comp_total() / 2**30:.2f} GiB compressed ({self.ratio():.3f}x); " + "; ".join(parts)
        )

    # ------------------------------------------------------------------ build / load

    @classmethod
    def build_or_load(
        cls,
        sources: dict[str, list[torch.Tensor]],
        bank_names: tuple[str, ...],
        cache_tag: str,
        device: torch.device,
        *,
        rebuild: bool | None = None,
    ) -> "ZFHostBanks | None":
        """Encode (or load from the on-disk cache) every row of ``sources``.

        Returns ``None`` with a logged reason when the banks are not a shape this path
        supports; callers then keep the raw H2D path.
        """
        cfg = zc.ZFConfig(bits=_BITS, block=_BLOCK, mode=_MODE)
        cache_root = os.getenv("FREETOKEN_ZIPFLOAT_CACHE_DIR", _DEFAULT_CACHE_DIR)
        cache_dir = os.path.join(cache_root, _safe_tag(cache_tag))
        os.makedirs(cache_dir, exist_ok=True)
        if rebuild is None:
            rebuild = os.getenv("FREETOKEN_ZIPFLOAT_REBUILD", "").strip().lower() in _TRUE

        # Validate shapes up front: one unsupported layer keeps the whole path off.
        specs: dict[tuple[str, int], tuple[tuple[int, ...], int]] = {}
        for name in bank_names:
            per_layer = sources.get(name)
            if per_layer is None:
                logger.warning(f"ZipFloat H2D: bank {name!r} missing; staying on the raw path")
                return None
            for layer, src in enumerate(per_layer):
                if src.dtype != torch.bfloat16 or not src.is_contiguous():
                    logger.warning(
                        f"ZipFloat H2D: bank {name!r} layer {layer} is {src.dtype} "
                        f"(contiguous={src.is_contiguous()}); staying on the raw path"
                    )
                    return None
                n_values = math.prod(src.shape[1:])
                if n_values % cfg.block:
                    logger.warning(
                        f"ZipFloat H2D: bank {name!r} layer {layer} has {n_values} values/expert, "
                        f"not a multiple of block={cfg.block}; staying on the raw path"
                    )
                    return None
                specs[(name, layer)] = (tuple(src.shape), n_values)

        layer_count = len(next(iter(sources.values())))
        exists = {key: _cache_path(cache_dir, sources, key, cfg) for key in specs}
        missing = [key for key, path in exists.items() if rebuild or not os.path.exists(path)]
        logger.info(
            f"ZipFloat H2D: {len(specs)} bank-layers, {len(specs) - len(missing)} cached, "
            f"{len(missing)} to encode; cache {cache_dir}"
        )
        if missing:
            n_workers = min(_workers(), len(missing))
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    list(ex.map(lambda key: _build_one(sources, exists[key], key, cfg, layer_count), missing))
            else:
                for key in missing:
                    _build_one(sources, exists[key], key, cfg, layer_count)

        banks: dict[str, list[ZFBankLayer]] = {name: [] for name in bank_names}

        def load(key):
            name, layer = key
            return name, layer, _load_one(exists[key], name, layer, specs[key][1])

        keys = list(specs)
        n_workers = min(_workers(), len(keys))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                results = list(ex.map(load, keys))
        else:
            results = [load(key) for key in keys]
        for name, layer, bl in sorted(results, key=lambda item: (item[0], item[1])):
            banks[name].append(bl)
        for name in banks:
            if len(banks[name]) != layer_count:
                raise RuntimeError(f"compressed bank {name!r} has {len(banks[name])} layers, expected {layer_count}")
        zf = cls(banks, sources, cfg, cache_dir)
        logger.info(zf.stats_line())
        return zf

    # ------------------------------------------------------------------ exactness

    def verify(self, rows_per_layer: int = 2, device: str = "cuda") -> tuple[int, int]:
        """Decode sampled rows of every bank-layer with the plan kernel and compare bitwise.

        This is the runtime guard against a stale/hand-edited disk cache: the compressed
        representation must reproduce the host row bytes, which the GEMM then reads.
        """
        checked = ok = 0
        for name, per_layer in self.banks.items():
            for layer, bl in enumerate(per_layer):
                src = self.sources[name][layer]
                E = src.shape[0]
                picks = sorted({0, E // 2, E - 1})[: max(1, rows_per_layer)]
                rows = src[picks].reshape(len(picks), -1)
                stage = bl.host.tensor[picks].to(device, non_blocking=False)
                out = torch.empty(rows.numel(), dtype=torch.int16, device=device)
                slots = torch.arange(len(picks), dtype=torch.int32, device=device)
                num = torch.tensor([len(picks)], dtype=torch.int64, device=device)
                zk.zf_decode_plan(
                    stage.reshape(-1),
                    out,
                    slots,
                    num,
                    bl.layout,
                    row_stride=bl.stride,
                    dst_row_bytes=bl.n_values * 2,
                    rows=len(picks),
                )
                got = out.view(torch.bfloat16).reshape(len(picks), -1).cpu()
                ok += int(torch.equal(got, rows))
                checked += 1
        if ok != checked:
            raise RuntimeError(f"ZipFloat self-check failed for {checked - ok}/{checked} bank-layers")
        logger.info(f"ZipFloat H2D: self-check {ok}/{checked} bank-layers bit-exact")
        return ok, checked


# ---------------------------------------------------------------------- helpers


def _safe_tag(tag: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:96]


def _source_fingerprint(src: torch.Tensor) -> str:
    """Cheap content identity: shape/dtype plus the first, middle and last expert rows."""
    h = hashlib.sha1()
    h.update(f"{tuple(src.shape)}|{src.dtype}".encode())
    E = src.shape[0]
    for e in sorted({0, E // 2, E - 1}):
        h.update(np.ascontiguousarray(src[e].reshape(-1).view(torch.int16).numpy().view(np.uint16)).tobytes())
    return h.hexdigest()


def _cache_path(cache_dir: str, sources, key: tuple[str, int], cfg: zc.ZFConfig) -> str:
    name, layer = key
    fp = _source_fingerprint(sources[name][layer])
    return os.path.join(cache_dir, f"{name}_L{layer}_{fp[:16]}_b{cfg.bits}x{cfg.block}.zfr")


def _encode_row(src_row: torch.Tensor, cfg: zc.ZFConfig) -> dict:
    x = src_row.reshape(-1).view(torch.int16).numpy().view(np.uint16)
    return zc.encode(x, cfg)


def _build_one(sources, path: str, key: tuple[str, int], cfg: zc.ZFConfig, layer_count: int) -> None:
    name, layer = key
    src = sources[name][layer]
    E, n_values = src.shape[0], math.prod(src.shape[1:])
    parts = []
    end = 0
    for e in range(E):
        comp = _encode_row(src[e], cfg)
        parts.append(comp)
        if e == 0:
            offs, sizes, end = zc.row_layout(comp, cfg)
        else:
            # The fixed-offset invariant is per expert shape; it must hold for every row.
            # Only the escape-length (and thus the blob end) may differ between rows.
            o2, _, end2 = zc.row_layout(comp, cfg)
            if o2 != offs:
                raise RuntimeError(f"row layout changed at {name} layer {layer} expert {e}")
            end = max(end, end2)
    stride = ((end + 4095) // 4096) * 4096
    header = {
        "magic": _FILE_MAGIC,
        "version": 1,
        "bank": name,
        "layer": layer,
        "num_layers": layer_count,
        "n_experts": E,
        "n_values": n_values,
        "stride": stride,
        "block": cfg.block,
        "bits": cfg.bits,
        "mode": cfg.mode,
        "offsets": offs,
        "sizes": sizes,
        "raw_bytes": int(src.numel() * 2),
    }
    tmp = path + ".tmp"
    with open(tmp, "wb", buffering=0) as f:
        blob = json.dumps(header).encode()
        if len(blob) > _ROW_HEADER_BYTES:
            raise RuntimeError("row-bank header too large")
        f.write(blob.ljust(_ROW_HEADER_BYTES, b"\0"))
        for comp in parts:
            f.write(zc.pack_row(comp, cfg, stride))
    os.replace(tmp, path)
    logger.info(
        f"ZipFloat H2D: encoded {name} layer {layer} ({E} experts, {src.numel() * 2 / 2**30:.2f} GiB -> "
        f"{E * stride / 2**30:.2f} GiB, {src.numel() * 2 / (E * stride):.3f}x)"
    )


def _load_one(path: str, name: str, layer: int, n_values: int) -> ZFBankLayer:
    with open(path, "rb") as f:
        blob = f.read(_ROW_HEADER_BYTES).rstrip(b"\0")
    hdr = json.loads(blob)
    if hdr.get("magic") != _FILE_MAGIC:
        raise RuntimeError(f"{path} is not a ZipFloat row-bank file")
    if hdr["n_values"] != n_values:
        raise RuntimeError(f"{path} holds {hdr['n_values']} values/expert, expected {n_values}")
    E, stride = hdr["n_experts"], hdr["stride"]
    expect = _ROW_HEADER_BYTES + E * stride
    if os.path.getsize(path) != expect:
        raise RuntimeError(f"{path} is {os.path.getsize(path)} bytes, header says {expect}")
    bank = HostBank((E, stride), torch.uint8)
    read_range_into(bank.memoryview(), path, file_offset=_ROW_HEADER_BYTES, nbytes=E * stride)
    # The file header claims offsets; parse one real row blob so the codec, not the
    # JSON, is the source of truth for them.
    first_row = bytes(bank.tensor[0].numpy())
    parsed = zc.parse_header(first_row)
    if parsed["n_blocks"] * parsed["cfg"].block != n_values:
        raise RuntimeError(f"{path}: row blob decodes to {parsed['n_blocks'] * parsed['cfg'].block} values")
    if parsed["offsets"] != {k: int(v) for k, v in hdr["offsets"].items()}:
        raise RuntimeError(f"{path}: header offsets disagree with the row blobs")
    bank.pin()
    return ZFBankLayer(
        host=bank,
        stride=stride,
        n_values=n_values,
        n_blocks=parsed["n_blocks"],
        layout=parsed,
        raw_bytes=hdr["raw_bytes"],
    )
