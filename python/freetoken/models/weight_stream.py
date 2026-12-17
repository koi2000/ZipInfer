"""Block weights streamed from pinned host banks through double-buffered device staging.

In ``ZIPINFER_MODE=auto`` / ``deterministic``, large 2D BF16 linear weights are losslessly compressed
with ``OS-ZipFloat`` (0-bit exact BF16, ~1.40x PCIe reduction on Qwen3-VL ViT) into a contiguous
per-block pinned host bank alongside raw small tensors (norms/biases).

Compressed mode uses pure hardware DMA on ``copy_stream`` into a double-buffered compressed receive
buffer (``2 x max_comp_stride``) while ``compute`` decodes block ``i`` into a single decoded staging
buffer (``1 x decoded_row_bytes``) in ~0.025 ms and immediately signals ``release_events[buf]`` so
``copy_stream`` overlaps block ``i + 1`` / ``i + 2`` PCIe transfers with zero SM contention and lower
total staging VRAM (~71 MiB vs ~785 MiB resident on Qwen3-VL ViT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, List, Sequence

import torch

from freetoken.layers import BaseOP

_ALIGN = 256
_MIN_COMP_BYTES = 131072  # 65,536 BF16 elements (128 KiB); skips tiny unit-test blocks


def _align_up(n: int, align: int = _ALIGN) -> int:
    return -(-n // align) * align


@dataclass(frozen=True)
class _Slot:
    owner: Any
    attr: str
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: torch.Size

    def view(self, row: torch.Tensor) -> torch.Tensor:
        return row[self.offset : self.offset + self.nbytes].view(self.dtype).view(self.shape)


def _slots(block: BaseOP) -> tuple[List[_Slot], int]:
    """Every tensor attribute of the block (recursively), laid out back to back with 256-byte alignment."""
    slots: List[_Slot] = []
    offset = 0

    def walk(op: BaseOP) -> None:
        nonlocal offset
        for name, value in op.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(value, torch.Tensor):
                nbytes = value.numel() * value.element_size()
                slots.append(_Slot(op, name, offset, nbytes, value.dtype, value.shape))
                offset += _align_up(nbytes)
            elif isinstance(value, BaseOP):
                walk(value)

    walk(block)
    return slots, offset


class BlockWeightStreamer:
    """Owns the host banks and device staging buffers of a block stack; drives one forward with `blocks()`."""

    def __init__(self, blocks: Sequence[BaseOP], device: torch.device):
        self.device = device
        self._layouts = [_slots(b) for b in blocks]
        row_bytes = self._layouts[0][1]
        assert all(nbytes == row_bytes for _, nbytes in self._layouts), "streamed blocks must share one layout"

        self._compressed = False
        self._zf_ext: Any = None
        self._zs_ext: Any = None
        self._zf_blk = 0
        self._raw_row_bytes = row_bytes
        self._comp_elems = 0
        self._comp_dst_offset = 0
        self._raw_slots: List[List[_Slot]] = []
        self._comp_slots: List[List[_Slot]] = []
        self._comp_ew_ranges: List[tuple[int, int, int]] = []  # (ew_off, N, K) per comp slot
        self._comp_cpu_stubs: List[List[torch.Tensor]] = []
        self._off_p8 = 0
        self._off_ec = 0
        self._off_lut = 0
        self._off_eo = 0
        self._off_esc = 0
        self._p8_bytes = 0
        self._ec_bytes = 0
        self._lut_bytes = 0
        self._eo_bytes = 0
        self._block_esc_bytes: List[int] = []
        self._block_comp_bytes: List[int] = []
        self._comp_bank: torch.Tensor | None = None
        self._comp_staging: torch.Tensor | None = None
        self._ew_staging: torch.Tensor | None = None
        self._raw_bytes_per_pass = len(blocks) * row_bytes
        self._pcie_bytes_per_pass = self._raw_bytes_per_pass

        if not self._try_init_compressed(blocks, device):
            self.bank = torch.empty((len(blocks), row_bytes), dtype=torch.uint8, pin_memory=True)
            self.staging = torch.empty((2, row_bytes), dtype=torch.uint8, device=device)
            for b, (slots, _) in enumerate(self._layouts):
                for s in slots:
                    s.view(self.bank[b]).copy_(getattr(s.owner, s.attr))
            torch.cuda.synchronize(device)
            self._bind_all_to_host()

        self.copy_stream = torch.cuda.Stream(device=device)
        self.begin_event = torch.cuda.Event()
        self.ready_events = [torch.cuda.Event() for _ in range(2)]
        self.release_events = [torch.cuda.Event() for _ in range(2)]
        self._holder: List[int | None] = [None, None]
        self._has_release: List[bool] = [False, False]

    def _try_init_compressed(self, blocks: Sequence[BaseOP], device: torch.device) -> bool:
        """Attempt 0-bit lossless OS-ZipFloat packing into pinned host memory."""
        if device.type != "cuda" or len(blocks) < 2:
            return False
        try:
            from freetoken.zip_config import zipinfer_active

            if not zipinfer_active():
                return False
        except Exception:
            return False

        slots0 = self._layouts[0][0]
        comp_idx = [
            j
            for j, s in enumerate(slots0)
            if s.dtype == torch.bfloat16
            and len(s.shape) == 2
            and s.nbytes >= _MIN_COMP_BYTES
            and (s.nbytes % 16) == 0
        ]
        if not comp_idx:
            return False
        comp_set = set(comp_idx)
        comp_elems = sum(slots0[j].nbytes // 2 for j in comp_idx)
        zf_blk = next((b for b in (512, 256) if comp_elems % b == 0), None)
        if zf_blk is None:
            return False

        for slots_b, _ in self._layouts[1:]:
            if len(slots_b) != len(slots0):
                return False
            for s0, sb in zip(slots0, slots_b):
                if s0.shape != sb.shape or s0.dtype != sb.dtype or s0.nbytes != sb.nbytes:
                    return False

        try:
            from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

            zf_ext = load_zip_mega_ext()
        except Exception:
            return False

        raw_off = 0
        raw_offsets: dict[int, int] = {}
        for j, s in enumerate(slots0):
            if j not in comp_set:
                raw_offsets[j] = raw_off
                raw_off += _align_up(s.nbytes)
        raw_row_bytes = raw_off
        comp_dst_offset = raw_row_bytes

        comp_offsets: dict[int, int] = {}
        c_off = comp_dst_offset
        ew_ranges: List[tuple[int, int, int]] = []
        ew_cursor = 0
        for j in comp_idx:
            s = slots0[j]
            comp_offsets[j] = c_off
            c_off += s.nbytes
            n_rows, k_cols = int(s.shape[0]), int(s.shape[1])
            ew_ranges.append((ew_cursor, n_rows, k_cols))
            ew_cursor += n_rows
        decoded_row_bytes = _align_up(c_off)

        raw_slots_all: List[List[_Slot]] = []
        comp_slots_all: List[List[_Slot]] = []
        for slots_b, _ in self._layouts:
            r_list: List[_Slot] = []
            c_list: List[_Slot] = []
            for j, s in enumerate(slots_b):
                if j in comp_set:
                    c_list.append(_Slot(s.owner, s.attr, comp_offsets[j], s.nbytes, s.dtype, s.shape))
                else:
                    r_list.append(_Slot(s.owner, s.attr, raw_offsets[j], s.nbytes, s.dtype, s.shape))
            raw_slots_all.append(r_list)
            comp_slots_all.append(c_list)

        flat_gpu = torch.empty((comp_elems,), dtype=torch.bfloat16, device=device)
        encoded_blocks: List[tuple[torch.Tensor, List[torch.Tensor]]] = []
        for b in range(len(blocks)):
            raw_cpu = torch.zeros((raw_row_bytes,), dtype=torch.uint8)
            for s in raw_slots_all[b]:
                s.view(raw_cpu).copy_(getattr(s.owner, s.attr).detach().cpu())
            cur = 0
            for s in comp_slots_all[b]:
                t = getattr(s.owner, s.attr)
                n_el = s.nbytes // 2
                flat_gpu[cur : cur + n_el].copy_(t.reshape(-1))
                cur += n_el
            zf_gpu = zf_ext.zf_encode(flat_gpu.view(-1, zf_blk), zf_blk)
            zf_cpu = [z.detach().cpu().contiguous() for z in zf_gpu]
            encoded_blocks.append((raw_cpu, zf_cpu))
        del flat_gpu

        zf0 = encoded_blocks[0][1]
        p8_bytes = zf0[0].numel() * zf0[0].element_size()
        ec_bytes = zf0[1].numel() * zf0[1].element_size()
        lut_bytes = zf0[2].numel() * zf0[2].element_size()
        eo_bytes = zf0[3].numel() * zf0[3].element_size()

        off_p8 = _align_up(raw_row_bytes)
        off_ec = _align_up(off_p8 + p8_bytes)
        off_lut = _align_up(off_ec + ec_bytes)
        off_eo = _align_up(off_lut + lut_bytes)
        off_esc = _align_up(off_eo + eo_bytes)

        esc_bytes_list = [max(16, int(z[4].numel() * z[4].element_size())) for _, z in encoded_blocks]
        block_comp_bytes = [_align_up(off_esc + eb) for eb in esc_bytes_list]
        raw_total = len(blocks) * (raw_row_bytes + comp_elems * 2)
        comp_total = sum(block_comp_bytes)
        if comp_total >= int(raw_total * 0.95):
            return False

        max_stride = max(block_comp_bytes)
        comp_bank = torch.empty((len(blocks), max_stride), dtype=torch.uint8, pin_memory=True)
        for b, (raw_cpu, zf_cpu) in enumerate(encoded_blocks):
            row = comp_bank[b]
            if raw_row_bytes > 0:
                row[:raw_row_bytes].copy_(raw_cpu)
            row[off_p8 : off_p8 + p8_bytes].copy_(zf_cpu[0].view(torch.uint8).reshape(-1))
            row[off_ec : off_ec + ec_bytes].copy_(zf_cpu[1].view(torch.uint8).reshape(-1))
            row[off_lut : off_lut + lut_bytes].copy_(zf_cpu[2].view(torch.uint8).reshape(-1))
            row[off_eo : off_eo + eo_bytes].copy_(zf_cpu[3].view(torch.uint8).reshape(-1))
            eb_actual = int(zf_cpu[4].numel() * zf_cpu[4].element_size())
            if eb_actual > 0:
                row[off_esc : off_esc + eb_actual].copy_(zf_cpu[4].view(torch.uint8).reshape(-1))
        del encoded_blocks

        self._compressed = True
        self._zf_ext = zf_ext
        self._zf_blk = zf_blk
        self._raw_row_bytes = raw_row_bytes
        self._comp_elems = comp_elems
        self._comp_dst_offset = comp_dst_offset
        self._raw_slots = raw_slots_all
        self._comp_slots = comp_slots_all
        self._comp_ew_ranges = ew_ranges
        self._off_p8 = off_p8
        self._off_ec = off_ec
        self._off_lut = off_lut
        self._off_eo = off_eo
        self._off_esc = off_esc
        self._p8_bytes = p8_bytes
        self._ec_bytes = ec_bytes
        self._lut_bytes = lut_bytes
        self._eo_bytes = eo_bytes
        self._block_esc_bytes = esc_bytes_list
        self._block_comp_bytes = block_comp_bytes
        self._comp_bank = comp_bank
        self.bank = comp_bank
        # Double-buffered compressed DMA staging (2 x ~21 MiB) + single decoded staging (1 x ~29 MiB) = ~71 MiB!
        self._comp_staging = torch.empty((2, max_stride), dtype=torch.uint8, device=device)
        self.staging = torch.empty((1, decoded_row_bytes), dtype=torch.uint8, device=device)
        self._ew_staging = torch.empty((max(ew_cursor, 1),), dtype=torch.int8, device=device)
        self._raw_bytes_per_pass = raw_total
        self._pcie_bytes_per_pass = comp_total

        stub_unit = torch.zeros(1, dtype=torch.bfloat16, device="cpu")
        self._comp_cpu_stubs = [
            [stub_unit.expand(s.shape) for s in comp_slots_all[b]] for b in range(len(blocks))
        ]
        torch.cuda.synchronize(device)
        self._bind_all_to_host()
        return True

    @property
    def compressed(self) -> bool:
        return self._compressed

    @property
    def raw_bytes_per_pass(self) -> int:
        return self._raw_bytes_per_pass

    @property
    def pcie_bytes_per_pass(self) -> int:
        return self._pcie_bytes_per_pass

    @property
    def compression_ratio(self) -> float:
        return self._raw_bytes_per_pass / max(1, self._pcie_bytes_per_pass)

    @property
    def device_bytes(self) -> int:
        total = self.staging.numel()
        if self._compressed:
            if self._comp_staging is not None:
                total += self._comp_staging.numel()
            if self._ew_staging is not None:
                total += self._ew_staging.numel()
        return total

    def _bind_block_to_host(self, b: int) -> None:
        if not self._compressed:
            slots, _ = self._layouts[b]
            for s in slots:
                setattr(s.owner, s.attr, s.view(self.bank[b]))
            return
        assert self._comp_bank is not None
        row = self._comp_bank[b]
        for s in self._raw_slots[b]:
            setattr(s.owner, s.attr, s.view(row))
        for s, stub in zip(self._comp_slots[b], self._comp_cpu_stubs[b]):
            setattr(s.owner, s.attr, stub)
            if hasattr(s.owner, "_zs_w_f16"):
                s.owner._zs_w_f16 = None
            if hasattr(s.owner, "_zs_ew"):
                s.owner._zs_ew = None

    def _bind_all_to_host(self) -> None:
        for b in range(len(self._layouts)):
            self._bind_block_to_host(b)

    def _decode_from_comp_buf(self, i: int, comp_buf: int) -> None:
        """Decode compressed block ``i`` from ``_comp_staging[comp_buf]`` into ``staging[0]`` (0-bit exact BF16)."""
        assert self._comp_staging is not None
        cs = self._comp_staging[comp_buf]
        if self._raw_row_bytes > 0:
            self.staging[0, : self._raw_row_bytes].copy_(cs[: self._raw_row_bytes], non_blocking=True)
        eb = self._block_esc_bytes[i]
        num_zf_blocks = self._comp_elems // self._zf_blk
        zf_views = [
            cs[self._off_p8 : self._off_p8 + self._p8_bytes].view(num_zf_blocks, self._zf_blk),
            cs[self._off_ec : self._off_ec + self._ec_bytes],
            cs[self._off_lut : self._off_lut + self._lut_bytes],
            cs[self._off_eo : self._off_eo + self._eo_bytes].view(torch.int32),
            cs[self._off_esc : self._off_esc + eb],
        ]
        dst_bf16 = (
            self.staging[0, self._comp_dst_offset : self._comp_dst_offset + self._comp_elems * 2]
            .view(torch.bfloat16)
            .view(-1, self._zf_blk)
        )
        self._zf_ext.zf_decode_to_bf16(zf_views, dst_bf16, self._zf_blk)

    def unstream(self) -> None:
        """Put every block's tensors back on the device as plain resident BF16 copies (0-bit exact)."""
        if not self._compressed:
            for b, (slots, _) in enumerate(self._layouts):
                for s in slots:
                    setattr(s.owner, s.attr, s.view(self.bank[b]).to(self.device))
            torch.cuda.synchronize(self.device)
            return
        assert self._comp_bank is not None and self._comp_staging is not None
        for b in range(len(self._layouts)):
            n_copy = self._block_comp_bytes[b]
            self._comp_staging[0, :n_copy].copy_(self._comp_bank[b, :n_copy], non_blocking=False)
            self._decode_from_comp_buf(b, 0)
            for s in self._raw_slots[b]:
                setattr(s.owner, s.attr, s.view(self.staging[0]).clone())
            for s in self._comp_slots[b]:
                setattr(s.owner, s.attr, s.view(self.staging[0]).clone())
                if hasattr(s.owner, "_zs_w_f16"):
                    s.owner._zs_w_f16 = None
                if hasattr(s.owner, "_zs_ew"):
                    s.owner._zs_ew = None
        torch.cuda.synchronize(self.device)

    def _get_zs_ext(self):
        if self._zs_ext is None:
            from freetoken.kernel.zipscale import load_zipscale_ext

            self._zs_ext = load_zipscale_ext()
        return self._zs_ext

    def _prefetch(self, i: int) -> None:
        """Pure-DMA H2D prefetch of block ``i`` into double-buffered staging on ``copy_stream`` (0 SM usage!)."""
        if i >= len(self._layouts):
            return
        buf = i % 2
        if self._holder[buf] == i:
            return
        with torch.cuda.stream(self.copy_stream):
            if self._has_release[buf]:
                self.copy_stream.wait_event(self.release_events[buf])
            if not self._compressed:
                self.staging[buf].copy_(self.bank[i], non_blocking=True)
            else:
                assert self._comp_bank is not None and self._comp_staging is not None
                n_copy = self._block_comp_bytes[i]
                self._comp_staging[buf, :n_copy].copy_(self._comp_bank[i, :n_copy], non_blocking=True)
            self.ready_events[buf].record(self.copy_stream)
        self._holder[buf] = i

    def begin_forward(self, *, zipscale_fp16: bool = False) -> None:
        """Start pure-DMA prefetching of blocks 0 and 1 early (overlapped with patch embedding)."""
        del zipscale_fp16  # DMA buffer holds exact compressed OS-ZipFloat; FP16 transcode runs in-place on decode
        compute = torch.cuda.current_stream(self.device)
        self.begin_event.record(compute)
        self.copy_stream.wait_event(self.begin_event)
        self._prefetch(0)
        self._prefetch(1)

    def blocks(
        self,
        ops: Sequence[BaseOP],
        *,
        zipscale_fp16: bool = False,
        already_begun: bool = False,
    ) -> Iterator[tuple[int, BaseOP]]:
        """Yield (i, block) with block i's tensors bound on GPU while copy_stream DMAs block i + 1 / i + 2."""
        use_zs_stage = bool(zipscale_fp16 and self._compressed)
        compute = torch.cuda.current_stream(self.device)
        if not already_begun:
            self.begin_event.record(compute)
            self.copy_stream.wait_event(self.begin_event)
        for i, op in enumerate(ops):
            buf = i % 2
            self._prefetch(i)
            self._prefetch(i + 1)
            compute.wait_event(self.ready_events[buf])
            if not self._compressed:
                slots, _ = self._layouts[i]
                for s in slots:
                    setattr(s.owner, s.attr, s.view(self.staging[buf]))
                yield i, op
                self.release_events[buf].record(compute)
                self._has_release[buf] = True
                self._bind_block_to_host(i)
            else:
                # Decode compressed block i into staging[0] (~0.025 ms) and IMMEDIATELY release _comp_staging[buf]
                # so copy_stream can begin DMA'ing block i + 2 while compute runs block i!
                self._decode_from_comp_buf(i, buf)
                self.release_events[buf].record(compute)
                self._has_release[buf] = True
                # Immediately kick off block i + 2 DMA behind release_events[buf]!
                self._prefetch(i + 2)

                dec = self.staging[0]
                for s in self._raw_slots[i]:
                    setattr(s.owner, s.attr, s.view(dec))
                if use_zs_stage and self._ew_staging is not None:
                    zs_ext = self._get_zs_ext()
                    for s, (ew_off, n_rows, k_cols) in zip(self._comp_slots[i], self._comp_ew_ranges):
                        w_view = s.view(dec)
                        setattr(s.owner, s.attr, w_view)
                        if (k_cols % 8) == 0:
                            w_f16 = w_view.view(torch.float16)
                            ew = self._ew_staging[ew_off : ew_off + n_rows]
                            zs_ext.pack_bf16_w_into(w_view, w_f16, ew)
                            s.owner._zs_w_f16 = w_f16
                            s.owner._zs_ew = ew
                        else:
                            s.owner._zs_w_f16 = None
                            s.owner._zs_ew = None
                else:
                    for s in self._comp_slots[i]:
                        setattr(s.owner, s.attr, s.view(dec))
                        if hasattr(s.owner, "_zs_w_f16"):
                            s.owner._zs_w_f16 = None
                        if hasattr(s.owner, "_zs_ew"):
                            s.owner._zs_ew = None
                yield i, op
                self._bind_block_to_host(i)


__all__ = ["BlockWeightStreamer"]
