"""Encoder embedding cache keyed by content hash, with an opt-in bounded pinned-host LRU
for cross-turn / cross-request multimodal reuse (0 B VRAM when ``storage == 'cpu'``)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Dict

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

# Default bounded cross-turn LRU budget used by Engine when storage='cpu'
# (0 B when storage='cuda' so VRAM stays strictly reserved for KV & MoE cache).
DEFAULT_HOST_LRU_BYTES = 256 << 20


@dataclass
class _Entry:
    tensor: torch.Tensor | None = None
    # uid -> embedding rows the request still has to gather, summed over its occurrences of the image
    remaining: Dict[int, int] = field(default_factory=dict)
    nbytes: int = 0
    # CUDA stream events tracking asynchronous D2H/H2D transfers on pinned host buffers so a buffer
    # is never freed or read before its DMA finishes.
    d2h_event: torch.cuda.Event | None = None
    h2d_events: list[torch.cuda.Event] = field(default_factory=list)


def _sync_entry_dma(entry: _Entry) -> None:
    """Wait for any in-flight async D2H/H2D DMA referencing ``entry.tensor`` before freeing it."""
    if entry.d2h_event is not None:
        if not entry.d2h_event.query():
            entry.d2h_event.synchronize()
        entry.d2h_event = None
    if entry.h2d_events:
        for ev in entry.h2d_events:
            if not ev.query():
                ev.synchronize()
        entry.h2d_events.clear()


class EncoderCache:
    def __init__(self, storage: str = "cpu", max_lru_bytes: int = 0) -> None:
        """Create an encoder embedding cache.

        ``max_lru_bytes`` defaults to ``0`` (strict claim-based lifetime: entries are freed as soon
        as all registered requests consume them). ``Engine`` passes ``DEFAULT_HOST_LRU_BYTES``
        (256 MiB pinned host RAM) when ``storage == 'cpu'`` to accelerate multi-turn agent reuse.
        """
        assert storage in ("cpu", "cuda")
        self._storage = storage
        self._lock = threading.RLock()
        self._entries: Dict[int, _Entry] = {}
        self._lru: OrderedDict[int, _Entry] = OrderedDict()
        self._lru_bytes: int = 0
        self._max_lru_bytes: int = max(0, int(max_lru_bytes)) if storage == "cpu" else 0
        self.lru_hits: int = 0
        self.lru_misses: int = 0
        self.lru_evictions: int = 0

    def register(self, item_hash: int, uid: int, rows: int) -> None:
        """Claim rows of the image for uid before any of its chunks run; a repeated image adds up."""
        if rows <= 0:
            return
        with self._lock:
            entry = self._entries.get(item_hash)
            if entry is None:
                parked = self._lru.pop(item_hash, None)
                if parked is not None:
                    self._lru_bytes -= parked.nbytes
                    self._entries[item_hash] = parked
                    entry = parked
                    self.lru_hits += 1
                else:
                    entry = _Entry()
                    self._entries[item_hash] = entry
                    self.lru_misses += 1
            entry.remaining[uid] = entry.remaining.get(uid, 0) + rows

    def has(self, item_hash: int) -> bool:
        """Return True iff ``item_hash`` is actively registered AND already holds an embedding tensor."""
        with self._lock:
            entry = self._entries.get(item_hash)
            return entry is not None and entry.tensor is not None

    def has_lru(self, item_hash: int) -> bool:
        """Return True iff ``item_hash`` is currently parked in the unreferenced host LRU."""
        with self._lock:
            parked = self._lru.get(item_hash)
            return parked is not None and parked.tensor is not None

    def put(self, item_hash: int, embedding: torch.Tensor) -> None:
        with self._lock:
            entry = self._entries.get(item_hash)
            assert entry is not None, f"image {item_hash} encoded before any request registered it"
            if entry.tensor is not None:
                return
            d2h_event: torch.cuda.Event | None = None
            if self._storage == "cpu":
                use_pin = embedding.is_cuda and torch.cuda.is_available()
                stored = torch.empty(
                    embedding.shape, dtype=embedding.dtype, device="cpu",
                    pin_memory=use_pin,
                )
                stored.copy_(embedding, non_blocking=use_pin)
                if use_pin:
                    d2h_event = torch.cuda.Event()
                    d2h_event.record(torch.cuda.current_stream(embedding.device))
            else:
                stored = embedding
            entry.tensor = stored
            entry.nbytes = stored.numel() * stored.element_size()
            entry.d2h_event = d2h_event

    def get_slice(self, item_hash: int, lo: int, hi: int, device: torch.device) -> torch.Tensor:
        with self._lock:
            entry = self._entries[item_hash]
            assert entry.tensor is not None, f"image {item_hash} has no embedding yet"
            if entry.d2h_event is not None:
                if device.type == "cuda":
                    torch.cuda.current_stream(device).wait_event(entry.d2h_event)
                else:
                    entry.d2h_event.synchronize()
                    entry.d2h_event = None
            view = entry.tensor[lo:hi]
            if view.device == device:
                return view
            non_blocking = device.type == "cuda" and view.is_pinned()
            out = view.to(device, non_blocking=non_blocking)
            if non_blocking:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(device))
                entry.h2d_events = [e for e in entry.h2d_events if not e.query()]
                entry.h2d_events.append(ev)
            return out

    def _park_or_drop_locked(self, item_hash: int, entry: _Entry) -> None:
        del self._entries[item_hash]
        if entry.tensor is None or self._max_lru_bytes <= 0 or entry.nbytes > self._max_lru_bytes:
            _sync_entry_dma(entry)
            return
        self._lru[item_hash] = entry
        self._lru.move_to_end(item_hash)
        self._lru_bytes += entry.nbytes
        while self._lru_bytes > self._max_lru_bytes and self._lru:
            _, victim = self._lru.popitem(last=False)
            self._lru_bytes -= victim.nbytes
            _sync_entry_dma(victim)
            self.lru_evictions += 1

    def consume(self, item_hash: int, uid: int, rows: int) -> None:
        """Account rows uid gathered; when no request holds rows, park in bounded LRU or free."""
        with self._lock:
            entry = self._entries[item_hash]
            left = entry.remaining[uid] - rows
            assert left >= 0, f"request {uid} gathered more rows of image {item_hash} than it registered"
            if left:
                entry.remaining[uid] = left
                return
            del entry.remaining[uid]
            if not entry.remaining:
                self._park_or_drop_locked(item_hash, entry)

    def release(self, uid: int, hashes: list[int]) -> None:
        """Drop uid's claims whatever it gathered (abort); unheld entries park in bounded LRU or free."""
        with self._lock:
            for h in hashes:
                entry = self._entries.get(h)
                if entry is None:
                    continue
                entry.remaining.pop(uid, None)
                if not entry.remaining:
                    self._park_or_drop_locked(h, entry)

    def clear_lru(self) -> None:
        """Evict all unreferenced LRU entries (active in-flight entries stay untouched)."""
        with self._lock:
            for victim in self._lru.values():
                _sync_entry_dma(victim)
            self._lru.clear()
            self._lru_bytes = 0

    def stats(self) -> tuple[int, int]:
        with self._lock:
            stored = [e.tensor for e in self._entries.values() if e.tensor is not None]
            lru_stored = [e.tensor for e in self._lru.values() if e.tensor is not None]
            all_t = stored + lru_stored
            return len(all_t), sum(t.numel() * t.element_size() for t in all_t)

    def lru_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "active_entries": len(self._entries),
                "lru_entries": len(self._lru),
                "lru_bytes": self._lru_bytes,
                "max_lru_bytes": self._max_lru_bytes,
                "lru_hits": self.lru_hits,
                "lru_misses": self.lru_misses,
                "lru_evictions": self.lru_evictions,
            }
