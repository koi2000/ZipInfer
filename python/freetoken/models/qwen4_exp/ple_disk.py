"""Disk-backed PLE table (--ple-backend disk): the C++ store hashes n-gram windows and batch-reads rows from the checkpoint's fp8 or bf16 shard tensors into pinned staging; the captured ``lookup`` is a fixed-shape H2D copy + dequant.

Hash windows are pure functions of ``req.input_ids`` + ``device_len`` (prefix hits, restores and COW forks need no bookkeeping); the decode input token lives device-side under overlap scheduling and is read back here.

``FREETOKEN_PLE_PREFETCH=1`` (opt-in, default off) moves an eager fill - prefill, or a decode without a graph - to a worker thread and joins it in ``lookup``, so the disk read overlaps embed + layer 0 instead of blocking the dispatch. ``FREETOKEN_PLE_CHUNK_PREFETCH=1`` (opt-in, needs prefetch) additionally reads the next prefill chunk's rows while the current chunk computes. ``FREETOKEN_PLE_TRACE=1`` logs per-fill disk time and the exposed wait. The graph path keeps the wait-sync flag protocol unchanged.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Sequence

import safetensors
import torch

from freetoken.mm import MM_PAD_SHIFT_VALUE, restore_placeholder

from freetoken.core import Batch
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.utils import init_logger

from .weight import (
    _PLE_SCALE_SUFFIX,
    _PLE_SHARD_RE,
    _PLE_ST_DTYPES,
    _ple_table_files,
    _safetensors_header,
)

_IO_URING_ENV = "FREETOKEN_PLE_IO_URING"  # =1 opts back into io_uring; the pread pool measured 1.8x faster (docs/research-ple-cold-prefill.md)
_SYNC_ENV = "FREETOKEN_PLE_SYNC"  # auto | wait | gate
_PREFETCH_ENV = "FREETOKEN_PLE_PREFETCH"  # opt-in: eager fills overlap the layers before the PLE layer
_TRACE_ENV = "FREETOKEN_PLE_TRACE"  # opt-in: log per-fill disk time and the exposed wait
_CHUNK_ENV = "FREETOKEN_PLE_CHUNK_PREFETCH"  # opt-in: read the next prefill chunk's rows while this chunk computes

logger = init_logger(__name__)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _context(ids: torch.Tensor, position: int, eos: int) -> list[int]:
    """The two token ids before ``position``; eos pads past the start."""
    return [int(ids[position - 2]) if position >= 2 else eos,
            int(ids[position - 1]) if position >= 1 else eos]


@dataclass(frozen=True)
class PleRowSource:
    """On-disk row layout: equal extents, row i of an extent at ``base + i * row_stride`` (a repacked flat file is one extent with its own stride)."""

    paths: list[str]
    extent_file: list[int]
    extent_base: list[int]
    rows_per_extent: int
    row_bytes: int
    row_stride: int
    scale: float
    # packed ggml rows (a GGUF table) of ``row_values`` values each; None for float rows of ``row_dtype``
    ggml_type: int | None = None
    row_values: int | None = None
    row_dtype: torch.dtype = torch.float8_e4m3fn

    @property
    def total_rows(self) -> int:
        return len(self.extent_base) * self.rows_per_extent


def source_from_safetensors(folder: str) -> PleRowSource:
    """Map the checkpoint's ``ngram_embedding.shard_<i>`` tensors in place: one extent per shard, no copy."""
    rows = cols = 0
    dtype: torch.dtype | None = None
    scale: torch.Tensor | None = None
    paths: list[str] = []
    path_idx: dict[str, int] = {}
    shards: dict[int, tuple[int, int]] = {}
    for path in _ple_table_files(folder):
        header, base = _safetensors_header(path)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if key.endswith(_PLE_SCALE_SUFFIX):
                with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                    scale = f.get_tensor(key).reshape(())
                continue
            match = _PLE_SHARD_RE.search(key)
            if match is None:
                continue
            shard_dtype = _PLE_ST_DTYPES.get(meta["dtype"])
            if shard_dtype is None or dtype not in (None, shard_dtype):
                raise ValueError(f"PLE shard {key} has dtype {meta['dtype']}, expected one of {sorted(_PLE_ST_DTYPES)} for every shard")
            dtype = shard_dtype
            if rows and tuple(meta["shape"]) != (rows, cols):
                raise ValueError(f"PLE shard {key} is {meta['shape']}, expected {[rows, cols]}")
            rows, cols = meta["shape"]
            if path not in path_idx:
                path_idx[path] = len(paths)
                paths.append(path)
            idx = int(match.group("shard"))
            if idx in shards:
                raise ValueError(f"duplicate PLE shard {idx} in {path}")
            shards[idx] = (path_idx[path], base + meta["data_offsets"][0])
    if sorted(shards) != list(range(len(shards))) or not shards:
        raise ValueError(f"PLE shard indices are not contiguous 0..N-1: {sorted(shards)[:8]}")
    if scale is None:
        if dtype is torch.float8_e4m3fn:
            raise ValueError("PLE table has no weight_scale")
        scale = torch.tensor(1.0)
    order = [shards[i] for i in range(len(shards))]
    row_bytes = cols * dtype.itemsize
    return PleRowSource(paths, [f for f, _ in order], [b for _, b in order], rows, row_bytes, row_bytes, float(scale),
                        row_values=cols, row_dtype=dtype)


def source_from_gguf(model_path: str) -> PleRowSource:
    """The GGUF ``per_layer_token_embd`` table in place: one extent of packed ggml rows."""
    from freetoken.layers.quantization.ggml_types import row_bytes

    from .gguf import ple_table_info

    info = ple_table_info(model_path)
    values, rows = info.ne
    nbytes = row_bytes(info.ggml_type, values)
    return PleRowSource([info.path], [0], [info.offset], rows, nbytes, nbytes, 1.0, info.ggml_type, values)


def resolve_row_source(model_path: str) -> PleRowSource:
    """Pick the row source for a checkpoint; the seam where a repacked format would plug in."""
    from freetoken.models.gguf.reader import gguf_config_source

    if (gguf_src := gguf_config_source(model_path)) is not None:
        return source_from_gguf(gguf_src)
    from freetoken.utils import download_hf_weight

    return source_from_safetensors(download_hf_weight(model_path))


class DiskRowTable:
    """``PLETableBackend`` whose rows are read from disk per fill (--ple-backend disk)."""

    def __init__(
        self,
        source: PleRowSource,
        hash_constants: dict,
        *,
        max_graph_rows: int = 256,
        max_eager_tokens: int = 8192,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from freetoken.kernel.row_store import PleStore
        from freetoken.layers.quantization.ggml_types import float_dtype

        self.num_rows = source.total_rows
        self.head_dim = source.row_values or source.row_bytes
        self._ggml_type = source.ggml_type
        self._row_bytes = source.row_bytes
        # float rows (fp8, or F32 / F16 / BF16 in a GGUF) are only cast; quantized ggml rows go through ggml
        self._row_dtype = source.row_dtype if source.ggml_type is None else float_dtype(source.ggml_type)
        self.dtype = dtype
        self.heads = int(hash_constants["num_ngram_heads"])
        self.scale = source.scale
        self.eos_token_id = int(hash_constants["eos_token_id"])
        self.image_token_id = hash_constants.get("image_token_id")
        sizes = [int(x) for x in hash_constants["per_head_vocab_sizes"]]
        offsets = [int(x) for x in hash_constants["per_head_offsets"]]
        need = max(o + s for o, s in zip(offsets, sizes))
        if need > source.total_rows:
            raise ValueError(
                f"PLE row source holds {source.total_rows} rows but the hash addresses {need}; incomplete checkpoint?"
            )
        self._store = PleStore(
            paths=list(source.paths),
            extent_file=list(source.extent_file),
            extent_base=list(source.extent_base),
            rows_per_extent=source.rows_per_extent,
            row_bytes=source.row_bytes,
            row_stride=source.row_stride,
            multipliers=[int(x) for x in hash_constants["layer_multipliers"]],
            head_vocab_sizes=sizes,
            head_offsets=offsets,
            eos_token_id=self.eos_token_id,
            use_io_uring=os.getenv(_IO_URING_ENV, "0") == "1",
        )
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._token_bytes = self.heads * self._row_bytes
        # allocated up front: pinned alloc inside stream capture is illegal; one replay consumes it at a time
        self._graph_pinned = alloc_pinned_tensor(max_graph_rows * self._token_bytes, dtype=torch.uint8)
        self._graph_pinned.zero_()  # padded decode lanes read whatever sits here
        # outlives any one graph: a cache rebuild recaptures against the same pointer
        self._graph_dev = torch.empty(
            max_graph_rows * self._token_bytes, dtype=torch.uint8, device=self._device
        )
        # completes once the last graph launch that read ``_graph_pinned`` has run (recorded by the
        # dispatch context after the step's fill: a record inside the capture would not be observable)
        self._graph_consumed = torch.cuda.Event()
        eager_bytes = max_eager_tokens * self._token_bytes
        # the overlap scheduler fills batch k+1 while batch k's lookup copy may still be queued: the
        # eager staging alternates two pinned buffers, and each is rewritten only once the H2D copy
        # that last read it has run (``_eager_read[i]``, recorded right after that copy)
        self._eager_pinned = [alloc_pinned_tensor(eager_bytes, dtype=torch.uint8) for _ in range(2)]
        for buf in self._eager_pinned:
            buf.zero_()  # the warmup prefill stages nothing and reads whatever sits here
        self._eager_read = [torch.cuda.Event(), torch.cuda.Event()]
        self._eager_slot = 0
        self._eager_dev = torch.empty(eager_bytes, dtype=torch.uint8, device=self._device)
        # probe picks flag-sync (graph WAITs at the consume, host fills then signals) or launch-gating
        from freetoken.kernel.row_store import probe_wait_sync

        self._wait_sync = probe_wait_sync(os.getenv(_SYNC_ENV, "auto"), self._device)
        # one flag for all graphs: the readback event orders a fill after the previous graph, so signals never overlap
        from freetoken.kernel.row_store import alloc_sync_flag

        self._flag = alloc_sync_flag() if self._wait_sync else None
        self._token_readback = alloc_pinned_tensor(max_graph_rows, dtype=torch.int32)
        self._readback_event = torch.cuda.Event()
        sync = "wait-sync" if self._wait_sync else "launch-gating"
        logger.info_rank0(f"PLE disk backend: {self._store.io_backend()}, {sync}")
        self._worker = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-fill")
            if self._wait_sync and torch.version.hip is not None else None
        )
        self._pending: Future | None = None
        self._failed = False
        # Opt-in: an eager fill (prefill, or a decode that cannot use a graph) runs on a worker so
        # the layers before the PLE layer overlap the disk read; lookup joins it before the H2D.
        # CUDA only: on HIP the decode worker above owns the single fill thread.
        self._prefetch = (
            torch.version.hip is None
            and os.getenv(_PREFETCH_ENV, "0").strip().lower() in {"1", "true", "yes", "on"}
        )
        self._fill_worker: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-prefetch") if self._prefetch else None
        )
        self._eager_pending: Future | None = None
        # Opt-in: a chunked prefill knows its next chunk host-side (the scheduler keeps the full
        # prompt on the ChunkedReq), so those rows can be read while THIS chunk computes; the next
        # dispatch then finds them staged. Needs the eager worker above, and two pinned buffers so
        # the copy that reads one is never overwritten by the fill for the next.
        self._chunk_prefetch = self._prefetch and _env_flag(_CHUNK_ENV)
        self._eager_tokens = max_eager_tokens
        self._chunk_pinned = (
            [alloc_pinned_tensor(eager_bytes, dtype=torch.uint8) for _ in range(2)]
            if self._chunk_prefetch else []
        )
        for buf in self._chunk_pinned:
            buf.zero_()
        self._chunk_read = [torch.cuda.Event(), torch.cuda.Event()]
        self._chunk_write = 0
        self._chunk_pending: Future | None = None
        self._chunk_slot: int | None = None
        self._chunk_key: tuple | None = None
        self._chunk_active: int | None = None
        self._trace = _env_flag(_TRACE_ENV)
        if self._prefetch:
            logger.info_rank0("PLE disk prefetch: eager fills run on a worker (overlap before the PLE layer)")
        if self._chunk_prefetch:
            logger.info_rank0("PLE disk chunk prefetch: the next prefill chunk's rows are read during this one")

    def _fill_decode(self, histories: Sequence[Sequence[int]], bs: int, rows: int) -> None:
        try:
            t0 = time.perf_counter()
            self._readback_event.synchronize()
            tokens = self._token_readback[: bs * rows].to(torch.int64).tolist()
            runs = [torch.tensor([*history, *tokens[i * rows : (i + 1) * rows]], dtype=torch.int64)
                    for i, history in enumerate(histories)]
            if self._trace:
                logger.info_rank0(f"PLE trace decode_readback_ms={(time.perf_counter() - t0) * 1e3:.2f} rows={rows}")
            self.fill(runs, graph=True)
        except BaseException:
            from freetoken.kernel.row_store import signal

            # unblock the stream before surfacing; the step's output is discarded
            signal(self._flag)
            raise

    def _start_fill(self, histories: Sequence[Sequence[int]], bs: int, rows: int) -> None:
        @torch.inference_mode()
        def _complete() -> None:
            self._fill_decode(histories, bs, rows)

        # Like Engram, release HIP's WAIT independently of a queue-blocked graph launch.
        self._pending = self._worker.submit(_complete)

    def _await_pending(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            try:
                pending.result()
            except BaseException:
                self._failed = True
                if self._worker is not None:
                    # An interrupted waiter must drain the fill before recording its consumed event.
                    self._worker.shutdown(wait=True)
                raise

    def __del__(self) -> None:
        for name in ("_worker", "_fill_worker"):
            worker = getattr(self, name, None)
            if worker is not None:
                worker.shutdown(wait=False)

    def _fill_eager(self, runs: Sequence[torch.Tensor], slot: int) -> None:
        """Stage and read this dispatch's runs into ``_eager_pinned[slot]``; eager lookups never WAIT on the flag."""
        total_toks = sum(run.numel() - 2 for run in runs)
        if total_toks > self._eager_tokens:
            raise ValueError(
                f"PLE disk eager staging overflow: batch has {total_toks} tokens > buffer capacity {self._eager_tokens}"
            )
        t0 = time.perf_counter()
        self._eager_read[slot].synchronize()
        t1 = time.perf_counter()
        pinned = self._eager_pinned[slot]
        offset = 0
        for run in runs:
            self._store.stage(run.data_ptr(), run.numel() - 2, pinned.data_ptr() + offset * self._token_bytes)
            offset += run.numel() - 2
        t2 = time.perf_counter()
        self._store.flush(0)
        t3 = time.perf_counter()
        if self._trace:
            tokens = sum(run.numel() - 2 for run in runs)
            logger.info_rank0(
                f"PLE trace eager_fill_ms={(t3 - t0) * 1e3:.2f} tokens={tokens} prefetch={int(self._prefetch)}"
                f" stall_ms={(t1 - t0) * 1e3:.2f} stage_ms={(t2 - t1) * 1e3:.2f} read_ms={(t3 - t2) * 1e3:.2f}"
            )

    def _submit_eager_fill(self, runs: Sequence[torch.Tensor]) -> None:
        """Start an eager fill on the fill worker; the PLE layer's ``lookup`` joins it.

        The engine thread keeps enqueueing the layers before the PLE layer while the worker reads
        the rows, so only the part of the fill past those layers is exposed."""
        self._await_eager_fill()  # a dispatch ends by joining, so this is normally a no-op
        slot = self._eager_slot ^ 1
        self._eager_slot = slot

        @torch.inference_mode()
        def _complete() -> None:
            self._fill_eager(runs, slot)

        self._eager_pending = self._fill_worker.submit(_complete)

    def _await_eager_fill(self) -> None:
        """Join the worker's fill (a no-op once ``lookup`` already did), surfacing its error."""
        pending, self._eager_pending = self._eager_pending, None
        if pending is None:
            return
        t0 = time.perf_counter()
        try:
            pending.result()
        except BaseException:
            self._failed = True
            raise
        if self._trace:
            logger.info_rank0(f"PLE trace eager_join_ms={(time.perf_counter() - t0) * 1e3:.2f}")

    def _next_chunk_runs(self, batch: Batch) -> list[torch.Tensor] | None:
        """Runs for the chunk this batch's requests get next, or None when it cannot be known.

        A chunked prompt's next chunks hash the same way from the full host prompt: the two
        context ids and the next chunk's tokens are both already on the host, so these rows are
        byte-for-byte what the next dispatch's fill would read."""
        if not batch.is_prefill or getattr(batch, "rows_per_req", None):
            return None
        reqs = batch.padded_reqs
        single = len(reqs) == 1  # a lone request can prefetch a whole budget and reuse a prefix
        runs = []
        for req in reqs:
            full = getattr(req, "prompt_input_ids", None)
            uid = getattr(req, "uid", None)
            if full is None or uid is None:
                return None
            remain = req.prompt_len - req.device_len
            n = min(remain, self._eager_tokens if single else req.extend_len)
            if n <= 0:
                return None
            ids = self._ple_ids(full[req.device_len : req.device_len + n]).to(torch.int64)
            ctx = self._ple_context(full, req.device_len)
            runs.append(torch.cat((torch.tensor(ctx, dtype=torch.int64), ids)))
        return runs

    def _submit_chunk_fill(self, batch: Batch) -> None:
        """Read the rows for this batch's next prefill chunk while this chunk's forward runs."""
        if not self._chunk_prefetch:
            return
        runs = self._next_chunk_runs(batch)
        if runs is None:
            return
        self._discard_chunk_fill()  # at most one prefetched chunk exists at a time
        slot = self._chunk_write ^ 1
        self._chunk_write = slot
        pinned = self._chunk_pinned[slot]
        reqs = batch.padded_reqs
        self._chunk_slot = slot
        self._chunk_key = (
            tuple(r.uid for r in reqs),
            tuple(r.device_len for r in reqs),
            tuple(run.numel() - 2 for run in runs),
        )

        @torch.inference_mode()
        def _complete() -> None:
            t0 = time.perf_counter()
            # the copy that last read this buffer (two dispatches back) must have run
            self._chunk_read[slot].synchronize()
            t1 = time.perf_counter()
            offset = 0
            for run in runs:
                self._store.stage(run.data_ptr(), run.numel() - 2, pinned.data_ptr() + offset * self._token_bytes)
                offset += run.numel() - 2
            t2 = time.perf_counter()
            self._store.flush(0)
            if self._trace:
                logger.info_rank0(
                    f"PLE trace chunk_fill_ms={(time.perf_counter() - t0) * 1e3:.2f} tokens={offset}"
                    f" stall_ms={(t1 - t0) * 1e3:.2f} read_ms={(time.perf_counter() - t2) * 1e3:.2f}"
                )

        self._chunk_pending = self._fill_worker.submit(_complete)

    def _discard_chunk_fill(self) -> None:
        """Drop a prefetched chunk that the next dispatch did not ask for (joined, never both fills)."""
        pending, self._chunk_pending = self._chunk_pending, None
        self._chunk_key = None
        self._chunk_slot = None
        if pending is not None:
            try:
                pending.result()
            except BaseException:
                self._failed = True
                raise

    def _take_chunk_fill(self, batch: Batch) -> bool:
        """Adopt the rows prefetched for exactly this chunk; False when there is no usable match."""
        pending, self._chunk_pending = self._chunk_pending, None
        key, self._chunk_key = self._chunk_key, None
        slot, self._chunk_slot = self._chunk_slot, None
        if pending is None or key is None:
            return False
        t0 = time.perf_counter()
        try:
            pending.result()
        except BaseException:
            self._failed = True
            raise
        reqs = batch.padded_reqs
        counts = tuple(r.extend_len for r in reqs)
        if key[0] != tuple(getattr(r, "uid", None) for r in reqs) or key[1] != tuple(r.cached_len for r in reqs):
            return False
        if len(counts) == 1:
            # one request: the prefetch may be longer than the chunk that arrived, and the rows
            # for the first n tokens are the first n*heads rows of the buffer
            if counts[0] > key[2][0]:
                return False
        elif key[2] != counts:
            return False
        self._chunk_active = slot
        if self._trace:
            logger.info_rank0(
                f"PLE trace chunk_hit tokens={sum(counts)} prefetched={sum(key[2])}"
                f" join_ms={(time.perf_counter() - t0) * 1e3:.2f}"
            )
        return True

    # ---------------- host side (engine thread, before the forward launches) ----------------

    def fill(self, runs: Sequence[torch.Tensor], *, graph: bool) -> None:
        """Stage per-request token runs (two context ids, then the new tokens) in batch order."""
        if not graph:
            self._eager_slot ^= 1
            self._fill_eager(runs, self._eager_slot)
            return
        t0 = time.perf_counter()
        self._graph_consumed.synchronize()
        t1 = time.perf_counter()
        pinned = self._graph_pinned
        offset = 0
        for run in runs:
            self._store.stage(run.data_ptr(), run.numel() - 2, pinned.data_ptr() + offset * self._token_bytes)
            offset += run.numel() - 2
        t2 = time.perf_counter()
        self._store.flush(self._flag.data_ptr() if self._wait_sync else 0)
        t3 = time.perf_counter()
        if self._trace:
            logger.info_rank0(
                f"PLE trace graph_fill_ms={(t3 - t0) * 1e3:.2f} tokens={offset}"
                f" consumed_wait_ms={(t1 - t0) * 1e3:.2f} stage_ms={(t2 - t1) * 1e3:.2f} read_ms={(t3 - t2) * 1e3:.2f}"
            )

    def _ple_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.image_token_id is None:
            return input_ids
        return restore_placeholder(input_ids, self.image_token_id)

    def _ple_context(self, ids: torch.Tensor, position: int) -> list[int]:
        if self.image_token_id is None:
            return _context(ids, position, self.eos_token_id)
        return [self.image_token_id if t >= MM_PAD_SHIFT_VALUE else t for t in _context(ids, position, self.eos_token_id)]

    def host_fill_batch(self, batch: Batch, use_graph: bool):
        """Stage this batch's rows; returns the deferred fill for wait-sync without a worker."""
        self._chunk_active = None  # a dispatch that never reached lookup must not lend its buffer
        if torch.version.hip is not None:
            self._await_pending()
            if self._failed:
                raise RuntimeError("PLE disk table failed; recreate the engine before dispatch")
        eos = self.eos_token_id
        # decode and verify: rows_per_req tokens per request on the device, the first at device_len - rows_per_req
        rows = getattr(batch, "rows_per_req", None) or 1
        if batch.is_decode or rows > 1:
            reqs = list(batch.reqs)
            histories = [self._ple_context(r.input_ids, r.device_len - rows) for r in reqs]
            if use_graph and self._wait_sync:
                bs = batch.padded_size
                self._token_readback[: bs * rows].copy_(batch.input_ids, non_blocking=True)
                self._readback_event.record(torch.cuda.current_stream(self._device))
                if self._worker is not None:
                    self._start_fill(histories, bs, rows)
                    return None

                def _complete() -> None:
                    self._fill_decode(histories, bs, rows)

                return _complete
            # launch-gating: this D2H is the step's readback and orders the fill after sampling
            tokens = batch.input_ids.to("cpu").to(torch.int64).tolist()
            runs = [torch.tensor([*history, *tokens[i * rows : (i + 1) * rows]], dtype=torch.int64)
                    for i, history in enumerate(histories)]
            if self._prefetch and not use_graph:
                self._submit_eager_fill(runs)
            else:
                self.fill(runs, graph=use_graph)
            return None
        runs = [
            torch.cat((
                torch.tensor(self._ple_context(req.input_ids, req.cached_len), dtype=torch.int64),
                self._ple_ids(req.input_ids[req.cached_len : req.device_len]).to(torch.int64),
            ))
            for req in batch.padded_reqs
        ]
        if self._prefetch:
            # a chunk this backend read ahead for is already staged: skip the disk entirely
            if not self._take_chunk_fill(batch):
                self._submit_eager_fill(runs)
        else:
            self.fill(runs, graph=False)
        self._submit_chunk_fill(batch)
        return None

    @contextmanager
    def forward_host_ctx(self, batch: Batch, use_graph: bool):
        """Around one dispatch: stage on enter, finish the fill+signal on exit."""
        deferred = self.host_fill_batch(batch, use_graph)
        if self._fill_worker is not None:
            try:
                yield
                if deferred is not None:
                    deferred()
                # normally joined by lookup at the PLE layer; join here when the forward never
                # reached it, so a worker write cannot outlive the dispatch
                self._await_eager_fill()
                self._chunk_active = None
            except BaseException:
                # a deferred graph fill must not run after a failed launch (no WAIT is pending)
                try:
                    self._await_eager_fill()
                except BaseException:
                    self._failed = True
                raise
            if use_graph:
                self._graph_consumed.record(torch.cuda.current_stream(self._device))
            return
        if self._worker is not None:
            try:
                yield
            except BaseException:
                self._failed = True
                raise
            finally:
                try:
                    self._await_pending()
                finally:
                    # The worker must finish before recording the event it waits on at the next fill.
                    if use_graph:
                        self._graph_consumed.record(torch.cuda.current_stream(self._device))
            return
        yield
        # no try/finally: a failed launch leaves no WAIT pending, so the fill must not run
        if deferred is not None:
            deferred()
        if use_graph:
            # only after this step's fill: the next fill waits on this launch, not the fill on it
            self._graph_consumed.record(torch.cuda.current_stream(self._device))

    # ---------------- device side (PLETableBackend protocol) ----------------

    def lookup(self, row_ids: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        rows = row_ids.shape[0]
        stream = torch.cuda.current_stream(self._device)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and self._wait_sync:
            from freetoken.kernel.row_store import wait_reset

            wait_reset(stream, self._flag)
        exposure = None
        if not capturing:
            if self._trace:
                exposure = torch.cuda.Event(enable_timing=True)
                exposure.record(stream)
            self._await_eager_fill()
        chunk_slot = None if capturing else self._chunk_active
        self._chunk_active = None
        if capturing:
            pinned, dev = self._graph_pinned, self._graph_dev
        elif chunk_slot is not None:
            pinned, dev = self._chunk_pinned[chunk_slot], self._eager_dev
        else:
            pinned, dev = self._eager_pinned[self._eager_slot], self._eager_dev
        nbytes = rows * self._token_bytes
        dev[:nbytes].copy_(pinned[:nbytes], non_blocking=True)
        if not capturing:
            (self._chunk_read[chunk_slot] if chunk_slot is not None else self._eager_read[self._eager_slot]).record(stream)
            if exposure is not None:
                end = torch.cuda.Event(enable_timing=True)
                end.record(stream)
                end.synchronize()
                logger.info_rank0(f"PLE trace exposed_ms={exposure.elapsed_time(end):.3f} rows={rows}")
        if self._row_dtype is not None:
            # copy=True: rows already in self.dtype must not alias the staging buffer the next fill reuses
            values = dev[:nbytes].view(self._row_dtype).to(self.dtype, copy=True)
        else:
            from freetoken.kernel import ggml

            values = ggml.dequantize(dev[:nbytes].view(-1, self._row_bytes), self._ggml_type, self.head_dim, self.dtype)
        if self.scale != 1.0:
            values = values * self.scale
        values = values.view(*row_ids.shape[:-1], -1)
        if out is None:
            return values
        out.copy_(values)
        return out

    def prefetch(self, row_ids: torch.Tensor) -> None:
        return None
