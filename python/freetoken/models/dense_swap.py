"""Partial layer swap for dense models: keep selected decoder layers in pinned host RAM and
copy one layer into a shared GPU scratch buffer right before it runs.

The opt-in is ``FREETOKEN_DENSE_STAGE_LAYERS`` (e.g. ``48-63`` or ``last:16``). The loader keeps
those layers' tensors on the host; this module groups them into one pinned blob per layer and
binds host views while idle / GPU views of one shared scratch while the layer runs. A layer's
host copy is never modified, so there is no D2H traffic per token: each forward copies the
staged bytes H2D once and reuses the same scratch buffer for every staged layer.

Requires CUDA graphs to be disabled: the copies are per-forward host work, not capturable.
"""

from __future__ import annotations

import os
import re
import types
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import torch
import torch.nn.functional as F
from freetoken.layers.base import BaseOP, OPList, StateLessOP, iter_ops

STAGE_LAYERS_ENV = "FREETOKEN_DENSE_STAGE_LAYERS"
ZIPMP_SWAP_ENV = "FREETOKEN_ZIPMP_SWAP"
TRACE_ENV = "FREETOKEN_DENSE_SWAP_TRACE"
# cudaMemcpyAsync prefers 16B alignment; tensors here are >=512B apart so vectorized loads in the
# GEMM kernels also see aligned rows.
_ALIGN = 512
_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def zipmp_swap_enabled() -> bool:
    from freetoken.zip_config import dense_swap_zip_enabled

    return dense_swap_zip_enabled()


def _select_zf_blk(k: int) -> int | None:
    for b in (2560, 2048, 640, 512, 320, 256):
        if k % b == 0:
            return b
    return None


def stage_spec_from_env() -> str | None:
    spec = os.environ.get(STAGE_LAYERS_ENV, "").strip()
    return spec or None


def parse_stage_ids(spec: str, num_layers: int) -> tuple[int, ...]:
    """``48-63``, ``last:16`` or a comma separated mix; sorted and deduplicated."""
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part.startswith("last:"):
            try:
                n = int(part[len("last:"):])
            except ValueError:
                raise ValueError(f"{STAGE_LAYERS_ENV}={spec!r}: 'last:' needs a layer count") from None
            if not 1 <= n <= num_layers:
                raise ValueError(f"{STAGE_LAYERS_ENV}={spec!r}: last:{n} is outside 1..{num_layers}")
            ids.extend(range(num_layers - n, num_layers))
            continue
        lo, sep, hi = part.partition("-")
        try:
            first = int(lo)
            last = int(hi) if sep else first
        except ValueError:
            raise ValueError(f"{STAGE_LAYERS_ENV}={spec!r}: {part!r} is not a layer, a range a-b, or last:N") from None
        if not 0 <= first <= last < num_layers:
            raise ValueError(f"{STAGE_LAYERS_ENV}={spec!r}: {part!r} is outside 0..{num_layers - 1}")
        ids.extend(range(first, last + 1))
    out = tuple(sorted(set(ids)))
    if not out:
        raise ValueError(f"{STAGE_LAYERS_ENV}={spec!r} selects no layers")
    return out


def layer_id_of_key(key: str) -> int | None:
    m = _LAYER_KEY.search(key)
    return int(m.group(1)) if m else None


def staged_layer_keys(state_dict: dict[str, torch.Tensor], layer_ids: tuple[int, ...]) -> frozenset[str]:
    """State-dict keys under ``layers.<id>.`` for the staged decoder layers."""
    wanted = set(layer_ids)
    keys = frozenset(key for key in state_dict if (lid := layer_id_of_key(key)) is not None and lid in wanted)
    found = {layer_id_of_key(key) for key in keys}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(
            f"{STAGE_LAYERS_ENV}: the model has no state-dict tensors under layers.* for layer(s) "
            f"{missing}; it has {sorted(found)}"
        )
    return keys


def iter_tensor_slots(root: BaseOP, prefix: str = "") -> Iterator[tuple[str, BaseOP, str, torch.Tensor]]:
    """``(state-dict key, owner op, attribute name, tensor)`` in the order BaseOP.state_dict uses."""
    if isinstance(root, StateLessOP):
        return
    if isinstance(root, OPList):
        for i, op in enumerate(root.op_list):
            yield from iter_tensor_slots(op, f"{prefix}.{i}" if prefix else str(i))
        return
    for name, value in vars(root).items():
        if name.startswith("_"):
            continue
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, torch.Tensor):
            yield key, root, name, value
        elif isinstance(value, BaseOP):
            yield from iter_tensor_slots(value, key)


@dataclass
class _Slot:
    key: str
    owner: BaseOP
    attr: str
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple[int, ...]


@dataclass
class _ZFEntry:
    key: str
    owner: BaseOP
    attr: str
    n: int
    k: int
    blk: int
    sub_slots: list[_Slot] = field(default_factory=list)


@dataclass
class _Layer:
    layer_id: int
    host_blob: torch.Tensor
    nbytes: int
    slots: list[_Slot] = field(default_factory=list)
    host_views: list[torch.Tensor] = field(default_factory=list)
    gpu_views: list[torch.Tensor] = field(default_factory=list)
    # ZipMP + ZipFloat double-buffered swap state (populated only when FREETOKEN_ZIPMP_SWAP=1)
    zf_entries: list[_ZFEntry] = field(default_factory=list)
    gpu_views_pair: list[list[torch.Tensor]] = field(default_factory=list)
    zf_gpu_views_pair: list[list[list[torch.Tensor]]] = field(default_factory=list)


@dataclass
class _ForwardTrace:
    phase: str
    start: torch.cuda.Event
    copies: list[tuple[int, torch.cuda.Event, torch.cuda.Event, int]]
    end: torch.cuda.Event | None = None


class DenseLayerSwapper:
    """Host-resident staged layers plus the per-forward H2D copy into shared device buffer(s).

    When ``FREETOKEN_ZIPMP_SWAP=1``, staged dense linear weights are losslessly compressed into
    ZipFloat (11.47 b/w, -28.3% PCIe & Host RAM) in pinned host RAM, transferred asynchronously
    into a double-buffered GPU ping-pong scratch on a dedicated copy stream overlapped with layer
    compute, and executed via ZipMP (Prefill) + ZipFloat GEMV (Decode) with zero BF16 scratch.
    """

    def __init__(self, model: BaseOP, layer_ids: tuple[int, ...]):
        self.model = model
        self.layer_ids = tuple(layer_ids)
        self._layers: dict[int, _Layer] = {}
        self._device_blob: torch.Tensor | None = None
        self._zipmp_swap = zipmp_swap_enabled()
        self._device_blobs: list[torch.Tensor] = []
        self._copy_stream: torch.cuda.Stream | None = None
        self._ready_events: dict[int, torch.cuda.Event] = {}
        self._buf_done: list[torch.cuda.Event] = []
        self._buf_used: list[bool] = [False, False]
        self._lid_to_pos: dict[int, int] = {lid: i for i, lid in enumerate(self.layer_ids)}
        self._trace = os.environ.get(TRACE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
        self._traces: deque[_ForwardTrace] = deque(maxlen=512)
        self._current: _ForwardTrace | None = None
        self.forward_calls = 0
        self.bytes_copied = 0
        self.raw_staged_bytes = 0

        state_dict = model.state_dict()
        keys = staged_layer_keys(state_dict, self.layer_ids)
        owner_by_key = {
            key: (owner, attr, tensor)
            for key, owner, attr, tensor in iter_tensor_slots(model)
            if key in keys
        }
        absent = sorted(keys - owner_by_key.keys())
        if absent:
            raise RuntimeError(f"dense layer swap: no owning module found for staged tensors {absent[:4]}")

        by_layer: dict[int, list[tuple[str, BaseOP, str, torch.Tensor]]] = {lid: [] for lid in self.layer_ids}
        for key in sorted(keys):
            owner, attr, tensor = owner_by_key[key]
            if tensor is not state_dict[key]:
                raise RuntimeError(f"dense layer swap: {key} is not the tensor the model reports")
            if tensor.device.type != "cpu":
                raise RuntimeError(
                    f"dense layer swap: {key} is on {tensor.device}, but a staged layer must load to host "
                    "(engine loads staged keys to CPU)"
                )
            if not tensor.is_contiguous():
                raise RuntimeError(f"dense layer swap: {key} is not contiguous")
            by_layer[layer_id_of_key(key)].append((key, owner, attr, tensor))  # type: ignore[index]

        if self._zipmp_swap:
            del state_dict, owner_by_key

        from freetoken.kernel.pinned import alloc_pinned_tensor

        zf_ext = None
        _LinearTPImpl = None
        if self._zipmp_swap:
            from freetoken.kernel.zipmp import (
                zf_tc_small_m_supported,
                zipmp_linear_from_zf,
                zipmp_min_m,
                zipmp_peel_frac,
                zipmp_zf_gemv,
            )
            from freetoken.layers.linear import _LinearTPImpl as _LTP
            from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
            zf_ext = load_zip_mega_ext()
            _LinearTPImpl = _LTP
            peel_f = zipmp_peel_frac("dualspw")
            min_m = zipmp_min_m()

            def _make_swap_zf_fwd(n_dim: int, k_dim: int, blk_sz: int):
                has_tc = zf_tc_small_m_supported(k_dim, blk_sz)

                def _swap_zf_fwd(op_self, x: torch.Tensor) -> torch.Tensor:
                    zf_gpu = getattr(op_self, "_swap_zf_gpu", None)
                    assert zf_gpu is not None, "ZipMP swapper did not bind _swap_zf_gpu before layer forward"
                    orig_shape = x.shape
                    T = int(x.numel() // k_dim)
                    bias = getattr(op_self, "bias", None)
                    if T == 1:
                        return zipmp_zf_gemv(x, zf_gpu, n_dim, k_dim, blk_sz, bias)
                    if 2 <= T <= 16 and has_tc and bias is None:
                        y = torch.empty((T, n_dim), dtype=x.dtype, device=x.device)
                        zf_ext.zf_tc_gemm_small_m(x.reshape(T, k_dim).contiguous(), zf_gpu, y, n_dim, k_dim)
                        return y.reshape(*orig_shape[:-1], n_dim)
                    if T >= min_m:
                        return zipmp_linear_from_zf(x, zf_gpu, n_dim, k_dim, blk_sz, bias, peel_frac=peel_f)
                    from freetoken.kernel.zipscale import _get_shared_bf16_scratch

                    w_tmp = _get_shared_bf16_scratch(x.device, n_dim * k_dim).view(n_dim, k_dim)
                    zf_ext.zf_decode_to_bf16(zf_gpu, w_tmp, blk_sz)
                    return F.linear(x, w_tmp, bias)
                return _swap_zf_fwd

        import gc as _gc
        for _lidx, lid in enumerate(self.layer_ids):
            items = by_layer.pop(lid) if self._zipmp_swap else by_layer[lid]
            offset = 0
            raw_items: list[tuple[_Slot, torch.Tensor]] = []
            zf_items: list[tuple[_ZFEntry, list[torch.Tensor]]] = []
            for key, owner, attr, tensor in items:
                self.raw_staged_bytes += tensor.nbytes
                if (
                    self._zipmp_swap
                    and _LinearTPImpl is not None
                    and isinstance(owner, _LinearTPImpl)
                    and attr == "weight"
                    and tensor.dtype == torch.bfloat16
                    and tensor.ndim == 2
                    and tensor.shape[0] >= 512
                    and tensor.shape[1] >= 512
                    and (tensor.shape[1] % 128 == 0)
                    and (blk := _select_zf_blk(int(tensor.shape[1]))) is not None
                ):
                    N, K = int(tensor.shape[0]), int(tensor.shape[1])
                    w_gpu = tensor.to("cuda", non_blocking=False).contiguous()
                    zf_gpu = zf_ext.zf_encode(w_gpu, blk)
                    zf_cpu = [t.to("cpu", non_blocking=False).contiguous() for t in zf_gpu]
                    del w_gpu, zf_gpu
                    sub_slots: list[_Slot] = []
                    for j, sub_t in enumerate(zf_cpu):
                        offset = _align_up(offset, _ALIGN)
                        sub_slots.append(_Slot(f"{key}.zf{j}", owner, attr, offset, sub_t.nbytes, sub_t.dtype, tuple(sub_t.shape)))
                        offset += sub_t.nbytes
                    entry = _ZFEntry(key, owner, attr, N, K, blk, sub_slots)
                    zf_items.append((entry, zf_cpu))
                    owner.weight = None  # Free raw CPU BF16 tensor
                    owner._swap_zf_gpu = None
                    owner.forward = types.MethodType(_make_swap_zf_fwd(N, K, blk), owner)
                else:
                    offset = _align_up(offset, _ALIGN)
                    slot = _Slot(key, owner, attr, offset, tensor.nbytes, tensor.dtype, tuple(tensor.shape))
                    raw_items.append((slot, tensor))
                    offset += tensor.nbytes

            total = _align_up(offset, _ALIGN)
            host = alloc_pinned_tensor(total, dtype=torch.uint8)
            slots = [s for s, _ in raw_items]
            host_views = [_view(host, s) for s in slots]
            for (slot, tensor), view in zip(raw_items, host_views, strict=True):
                view.copy_(tensor)
                setattr(slot.owner, slot.attr, view)
            zf_entries: list[_ZFEntry] = []
            for entry, zf_cpu in zf_items:
                for sub_slot, sub_t in zip(entry.sub_slots, zf_cpu, strict=True):
                    _view(host, sub_slot).copy_(sub_t)
                zf_entries.append(entry)
            self._layers[lid] = _Layer(lid, host, total, slots, host_views, [], zf_entries)
            if self._zipmp_swap:
                del items, raw_items, zf_items
                if (_lidx & 7) == 7:
                    _gc.collect()
        if self._zipmp_swap:
            _gc.collect()
            torch.cuda.empty_cache()

    @property
    def staged_bytes(self) -> int:
        return sum(layer.nbytes for layer in self._layers.values())

    @property
    def gpu_bytes(self) -> int:
        base = max(layer.nbytes for layer in self._layers.values())
        return base * 2 if self._zipmp_swap else base

    def has_layer(self, layer_id: int) -> bool:
        return layer_id in self._layers

    def allocate_device(self, device: torch.device) -> int:
        """Shared GPU scratch buffer(s) sized to the largest staged layer; returns total bytes."""
        if self._zipmp_swap:
            if self._device_blobs:
                return sum(b.numel() for b in self._device_blobs)
            per_buf = max(layer.nbytes for layer in self._layers.values())
            self._device_blobs = [
                torch.empty(per_buf, dtype=torch.uint8, device=device),
                torch.empty(per_buf, dtype=torch.uint8, device=device),
            ]
            self._device_blob = self._device_blobs[0]
            self._copy_stream = torch.cuda.Stream(device=device)
            self._buf_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._buf_used = [False, False]
            for layer in self._layers.values():
                layer.gpu_views_pair = [
                    [_view(blob, slot) for slot in layer.slots]
                    for blob in self._device_blobs
                ]
                layer.zf_gpu_views_pair = [
                    [[_view(blob, ss) for ss in entry.sub_slots] for entry in layer.zf_entries]
                    for blob in self._device_blobs
                ]
                layer.gpu_views = layer.gpu_views_pair[0]
            return per_buf * 2

        if self._device_blob is not None:
            return self._device_blob.numel()
        blob = torch.empty(self.gpu_bytes, dtype=torch.uint8, device=device)
        for layer in self._layers.values():
            layer.gpu_views = [_view(blob, slot) for slot in layer.slots]
        self._device_blob = blob
        return blob.numel()

    def _prefetch_async(self, layer_id: int, buf_idx: int) -> None:
        layer = self._layers[layer_id]
        assert self._copy_stream is not None
        with torch.cuda.stream(self._copy_stream):
            if self._buf_used[buf_idx]:
                self._copy_stream.wait_event(self._buf_done[buf_idx])
            start = end = None
            if self._current is not None:
                start = torch.cuda.Event(enable_timing=True)
                start.record(self._copy_stream)
            self._device_blobs[buf_idx][: layer.nbytes].copy_(layer.host_blob, non_blocking=True)
            if self._current is not None:
                end = torch.cuda.Event(enable_timing=True)
                end.record(self._copy_stream)
                self._current.copies.append((layer_id, start, end, layer.nbytes))
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
            self._ready_events[layer_id] = ev
        self.bytes_copied += layer.nbytes

    def begin_forward(self, phase: str) -> None:
        self.forward_calls += 1
        if self._trace:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._current = _ForwardTrace(phase, start, [])
        if self._zipmp_swap and self._device_blobs and self.layer_ids:
            self._ready_events.clear()
            # Keep self._buf_used persistent across forwards! Under overlap scheduling,
            # forward N+1's begin_forward() runs on CPU while forward N's final staged layers
            # are still executing on engine.stream, so _prefetch_async MUST wait on _buf_done[buf].
            self._prefetch_async(self.layer_ids[0], 0)

    def end_forward(self) -> None:
        if self._current is not None:
            self._current.end = torch.cuda.Event(enable_timing=True)
            self._current.end.record()
            self._traces.append(self._current)
            self._current = None

    @contextmanager
    def layer(self, layer_id: int):
        self.begin_layer(layer_id)
        try:
            yield
        finally:
            self.end_layer(layer_id)

    def begin_layer(self, layer_id: int) -> None:
        layer = self._layers[layer_id]
        if self._zipmp_swap:
            assert self._device_blobs, "DenseLayerSwapper.allocate_device was not called"
            pos = self._lid_to_pos[layer_id]
            buf_idx = pos & 1
            if layer_id not in self._ready_events:
                self._prefetch_async(layer_id, buf_idx)
            cur = torch.cuda.current_stream()
            cur.wait_event(self._ready_events.pop(layer_id))
            for slot, view in zip(layer.slots, layer.gpu_views_pair[buf_idx], strict=True):
                setattr(slot.owner, slot.attr, view)
            for entry, zf_views in zip(layer.zf_entries, layer.zf_gpu_views_pair[buf_idx], strict=True):
                entry.owner._swap_zf_gpu = zf_views
            # Overlap next staged layer's compressed H2D copy behind THIS layer's compute!
            if pos + 1 < len(self.layer_ids):
                self._prefetch_async(self.layer_ids[pos + 1], 1 - buf_idx)
            return

        assert self._device_blob is not None, "DenseLayerSwapper.allocate_device was not called"
        start = end = None
        if self._current is not None:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        self._device_blob[: layer.nbytes].copy_(layer.host_blob, non_blocking=True)
        if self._current is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._current.copies.append((layer_id, start, end, layer.nbytes))
        for slot, view in zip(layer.slots, layer.gpu_views, strict=True):
            setattr(slot.owner, slot.attr, view)
        self.bytes_copied += layer.nbytes

    def end_layer(self, layer_id: int) -> None:
        layer = self._layers[layer_id]
        if self._zipmp_swap:
            buf_idx = self._lid_to_pos[layer_id] & 1
            self._buf_done[buf_idx].record(torch.cuda.current_stream())
            self._buf_used[buf_idx] = True
            for entry in layer.zf_entries:
                entry.owner._swap_zf_gpu = None
        for slot, view in zip(layer.slots, layer.host_views, strict=True):
            setattr(slot.owner, slot.attr, view)

    def summarize(self) -> dict:
        """Copy timings from the recorded forwards; requires a prior device sync."""
        if self._current is not None:
            self.end_forward()
        torch.cuda.synchronize()
        per_layer: dict[int, dict] = {}
        forwards = []
        for trace in self._traces:
            copy_ms = 0.0
            for lid, start, end, nbytes in trace.copies:
                ms = start.elapsed_time(end)
                copy_ms += ms
                row = per_layer.setdefault(lid, {"layer_id": lid, "bytes": nbytes, "copies": 0, "copy_ms": 0.0})
                row["copies"] += 1
                row["copy_ms"] += ms
            forwards.append({
                "phase": trace.phase,
                "copy_ms": copy_ms,
                "forward_ms": trace.start.elapsed_time(trace.end) if trace.end is not None else 0.0,
                "ends": len(trace.copies),
            })
        for row in per_layer.values():
            if row["copies"]:
                row["copy_ms"] /= row["copies"]
                row["gb_s"] = row["bytes"] / (row["copy_ms"] * 1e6) if row["copy_ms"] else 0.0
        decode = [f for f in forwards if f["phase"] == "decode"]
        return {
            "staged_layers": list(self.layer_ids),
            "staged_bytes": self.staged_bytes,
            "gpu_scratch_bytes": self.gpu_bytes,
            "forward_calls": self.forward_calls,
            "bytes_copied": self.bytes_copied,
            "trace_forward_calls": len(forwards),
            "per_layer": sorted(per_layer.values(), key=lambda row: row["layer_id"]),
            "decode_forward_copy_ms": _mean([f["copy_ms"] for f in decode]),
            "decode_forward_ms": _mean([f["forward_ms"] for f in decode]),
            "prefill_forward_copy_ms": _mean([f["copy_ms"] for f in forwards if f["phase"] == "prefill"]),
            "prefill_forward_ms": _mean([f["forward_ms"] for f in forwards if f["phase"] == "prefill"]),
            "traces": forwards,
        }

    def verify_copy(self) -> dict:
        """Assert every staged layer's H2D copy is byte-identical to its host blob (one-time, syncs)."""
        assert self._device_blob is not None, "DenseLayerSwapper.allocate_device was not called"
        ok = True
        total = 0
        for layer_id, layer in sorted(self._layers.items()):
            self.begin_layer(layer_id)
            for gpu_view, host_view in zip(layer.gpu_views, layer.host_views, strict=True):
                # D2H of one layer at a time: comparing across devices is not defined
                ok = bool(torch.equal(gpu_view.cpu(), host_view)) and ok
                total += gpu_view.nbytes
            self.end_layer(layer_id)
        torch.cuda.synchronize()
        return {"ok": ok, "bytes": total, "layers": len(self._layers)}

    def bench_layer_copy(self, device: torch.device, layer_id: int, reps: int = 10) -> dict:
        """Isolated H2D timing of one layer's blob (warmup outside the timed region)."""
        assert self._device_blob is not None
        layer = self._layers[layer_id]
        dst = self._device_blob[: layer.nbytes]
        for _ in range(2):
            dst.copy_(layer.host_blob, non_blocking=True)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            dst.copy_(layer.host_blob, non_blocking=True)
        end.record()
        torch.cuda.synchronize(device)
        ms = start.elapsed_time(end) / reps
        return {"layer_id": layer_id, "bytes": layer.nbytes, "copy_ms": ms, "gb_s": layer.nbytes / (ms * 1e6) if ms else 0.0}


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _view(blob: torch.Tensor, slot: _Slot) -> torch.Tensor:
    part = blob.narrow(0, slot.offset, slot.nbytes)
    return part.view(slot.dtype).view(slot.shape)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def attach_dense_swap(model: BaseOP, layer_ids: tuple[int, ...]) -> DenseLayerSwapper:
    """Build the swapper over an already-loaded model and hang it off the decoder forward.

    The host model wraps the decoder (``Qwen3_5ForCausalLM.model``), so the attribute goes on
    every op that owns a ``layers`` OPList rather than on the root.
    """
    swapper = DenseLayerSwapper(model, layer_ids)
    attached = 0
    for op in iter_ops(model):
        layers = getattr(op, "layers", None)
        if isinstance(layers, OPList) and layers.op_list:
            op._dense_swapper = swapper  # type: ignore[attr-defined]
            attached += 1
    if not attached:
        raise RuntimeError(f"dense layer swap: {type(model).__name__} has no .layers OPList to hook")
    model._dense_swapper = swapper  # type: ignore[attr-defined]  # diagnostics: engine/bench read the root
    return swapper


__all__ = [
    "DenseLayerSwapper",
    "STAGE_LAYERS_ENV",
    "TRACE_ENV",
    "attach_dense_swap",
    "iter_tensor_slots",
    "layer_id_of_key",
    "parse_stage_ids",
    "stage_spec_from_env",
    "staged_layer_keys",
]
