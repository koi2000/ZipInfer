"""CUDA VMM Unified Dynamic Buffer Pool for KV Cache + MoE Expert Cache.

Eliminates startup static partitioning between ``OffloadMoeCache`` and ``ZipQSAKVCache`` /
``ZipMHAKVCache`` by pooling GPU physical VRAM as ``2 MiB`` CUDA Driver VMM slabs
(``cuMemCreate``) shared across fixed contiguous virtual address (VA) reservations
(``cuMemAddressReserve``):

  - **Zero Pointer Churn / Zero CUDA Graph Recapture**: MoE bank VA bases (``gate_up``,
    ``down``) and KV pool VA bases (``k_zip_pool``, ``v_zip_pool``, ``_shared_ov_buf``)
    stay fixed for the lifetime of the server. Growing or shrinking only maps/unmaps
    ``2 MiB`` physical slabs at the tail of each VA range.
  - **Hot-Expert Preserving MoE Elasticity**: Shrinking ``OffloadMoeCache`` evicts only
    tail slots ``[new_active, old_active)`` down to a hard floor
    ``min_moe_slots >= max(2 * num_experts, config_floor)`` (protecting ``prefill_overlap``
    double buffers ``[0, 2*E)``) and updates ``active_slots_gpu`` + ``usage = INT64_MAX``.
  - **Per-Page ``vram_zip <-> host_zip`` Hybrid Residency (up to 1M Context)**:
    Each KV page carries a device-side ``page_vram_slot[phys_page]`` entry (``>= 0`` in
    GPU VRAM, ``-1`` in Pinned Host RAM). Short/medium contexts run 100% in GPU VRAM with
    maximum MoE cache; once MoE hits ``min_moe_slots``, excess cold KV pages seamlessly
    spill to Pinned Host RAM without OOM or MoE throughput collapse.
  - **Hysteresis + Cooldown Reclamation**: When requests finish or RadixCache releases
    pages, tail VRAM slots are compacted/demoted and their ``2 MiB`` physical slabs are
    unmapped and returned to ``OffloadMoeCache`` automatically.
  - **Graceful Fallback**: When CUDA VMM is unavailable or ``ZIPINFER_MODE=off``, the
    engine falls back transparently to static allocation.
"""
from __future__ import annotations

import ctypes
import math
import time
from typing import Any, Sequence

import torch

from freetoken.utils import init_logger
from freetoken.weight_holder import (
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_ALLOCATION_TYPE_PINNED,
    CU_MEM_LOCATION_TYPE_DEVICE,
    _CUmemAccessDesc,
    _CUmemAllocationProp,
    _CUmemLocation,
    _align_up,
    _cu_check,
    _load_libcuda,
    _wrap_cuda_ptr_as_uint8,
)

logger = init_logger(__name__)

_DEFAULT_SLAB_BYTES = 2 * 1024 * 1024  # 2 MiB hardware granularity on SM80/SM89/SM90+


def vmm_supported(dev_idx: int = 0) -> bool:
    """Return True iff CUDA Driver Virtual Memory Management is supported on ``dev_idx``."""
    if not torch.cuda.is_available():
        return False
    try:
        lib = _load_libcuda()
        val = ctypes.c_int(0)
        rc = lib.cuDeviceGetAttribute(
            ctypes.byref(val),
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            int(dev_idx),
        )
        return rc == 0 and bool(val.value)
    except Exception:
        return False


def vmm_granularity(dev_idx: int = 0) -> int:
    """Return hardware minimum VMM allocation granularity (typically 2 MiB)."""
    lib = _load_libcuda()
    prop = _CUmemAllocationProp()
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = 0
    prop.location = _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, int(dev_idx))
    gran = ctypes.c_size_t(0)
    _cu_check(
        lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity",
    )
    return max(int(gran.value), _DEFAULT_SLAB_BYTES)


class VMMVirtualRegion:
    """Fixed contiguous CUDA virtual address reservation backed dynamically by 2 MiB physical slabs."""

    def __init__(
        self,
        name: str,
        max_bytes: int,
        slab_bytes: int,
        dev_idx: int,
        device: torch.device,
    ) -> None:
        self.name = name
        self.slab_bytes = int(slab_bytes)
        self.dev_idx = int(dev_idx)
        self.device = device
        self.max_bytes = max(self.slab_bytes, _align_up(int(max_bytes), self.slab_bytes))
        self.max_slabs = self.max_bytes // self.slab_bytes

        lib = _load_libcuda()
        dptr = ctypes.c_uint64(0)
        _cu_check(
            lib.cuMemAddressReserve(ctypes.byref(dptr), self.max_bytes, self.slab_bytes, 0, 0),
            f"cuMemAddressReserve({name}, {self.max_bytes})",
        )
        self.base_ptr: int = int(dptr.value)
        self._mapped: list[int | None] = [None] * self.max_slabs
        self._mapped_count: int = 0
        self._closed: bool = False
        self._tensor_u8: torch.Tensor | None = None

    @property
    def mapped_slabs(self) -> int:
        return self._mapped_count

    @property
    def mapped_bytes(self) -> int:
        return self._mapped_count * self.slab_bytes

    def tensor_u8(self) -> torch.Tensor:
        """Zero-copy ``uint8[max_bytes]`` view over the fixed VA reservation (pointer never changes)."""
        if self._tensor_u8 is None:
            self._tensor_u8 = _wrap_cuda_ptr_as_uint8(self.base_ptr, self.max_bytes, self.device)
        return self._tensor_u8

    def map_range(self, start_slab: int, handles: Sequence[int]) -> None:
        """Map ``handles`` contiguously at ``[start_slab, start_slab + len(handles))`` and enable RW access."""
        count = len(handles)
        if count == 0:
            return
        if start_slab < 0 or start_slab + count > self.max_slabs:
            raise ValueError(
                f"VMMVirtualRegion({self.name}): map_range [{start_slab}, {start_slab + count}) "
                f"exceeds max_slabs={self.max_slabs}"
            )
        lib = _load_libcuda()
        sb = self.slab_bytes
        mapped_so_far = 0
        try:
            for i, h in enumerate(handles):
                idx = start_slab + i
                if self._mapped[idx] is not None:
                    raise RuntimeError(f"VMMVirtualRegion({self.name}): slab {idx} is already mapped")
                va = self.base_ptr + idx * sb
                _cu_check(lib.cuMemMap(va, sb, 0, int(h), 0), f"cuMemMap({self.name}[{idx}])")
                self._mapped[idx] = int(h)
                self._mapped_count += 1
                mapped_so_far += 1
            acc = _CUmemAccessDesc(
                _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx),
                CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            )
            _cu_check(
                lib.cuMemSetAccess(self.base_ptr + start_slab * sb, count * sb, ctypes.byref(acc), 1),
                f"cuMemSetAccess({self.name}[{start_slab}:{start_slab + count}])",
            )
        except Exception:
            if mapped_so_far > 0:
                lib.cuMemUnmap(self.base_ptr + start_slab * sb, mapped_so_far * sb)
                for i in range(mapped_so_far):
                    self._mapped[start_slab + i] = None
                    self._mapped_count -= 1
            raise

    def unmap_range(self, start_slab: int, count: int) -> list[int]:
        """Unmap ``[start_slab, start_slab + count)`` in one driver call and return freed physical handles."""
        if count <= 0:
            return []
        if start_slab < 0 or start_slab + count > self.max_slabs:
            raise ValueError(
                f"VMMVirtualRegion({self.name}): unmap_range [{start_slab}, {start_slab + count}) "
                f"exceeds max_slabs={self.max_slabs}"
            )
        freed: list[int] = []
        for idx in range(start_slab, start_slab + count):
            h = self._mapped[idx]
            if h is None:
                raise RuntimeError(f"VMMVirtualRegion({self.name}): slab {idx} is not mapped")
            freed.append(h)
        lib = _load_libcuda()
        sb = self.slab_bytes
        _cu_check(
            lib.cuMemUnmap(self.base_ptr + start_slab * sb, count * sb),
            f"cuMemUnmap({self.name}[{start_slab}:{start_slab + count}])",
        )
        for idx in range(start_slab, start_slab + count):
            self._mapped[idx] = None
            self._mapped_count -= 1
        return freed

    def unmap_all(self) -> list[int]:
        """Unmap every currently mapped contiguous run and return all freed physical handles."""
        freed: list[int] = []
        i = 0
        n = self.max_slabs
        while i < n:
            if self._mapped[i] is None:
                i += 1
                continue
            j = i + 1
            while j < n and self._mapped[j] is not None:
                j += 1
            freed.extend(self.unmap_range(i, j - i))
            i = j
        return freed

    def close(self) -> list[int]:
        if self._closed:
            return []
        self._closed = True
        self._tensor_u8 = None
        freed = self.unmap_all()
        lib = _load_libcuda()
        if self.base_ptr:
            lib.cuMemAddressFree(self.base_ptr, self.max_bytes)
            self.base_ptr = 0
        return freed


class UnifiedVMMPool:
    """Unified physical GPU slab pool backed by CUDA VMM ``2 MiB`` handles."""

    def __init__(
        self,
        total_bytes: int,
        device: torch.device,
        *,
        safety_free_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("UnifiedVMMPool requires a CUDA device")
        self.device = device
        self.dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.init()
        torch.cuda.set_device(self.dev_idx)
        # Ensure primary CUcontext is active
        _ = torch.empty((1,), dtype=torch.uint8, device=self.device)
        if not vmm_supported(self.dev_idx):
            raise RuntimeError(f"CUDA VMM is not supported on cuda:{self.dev_idx}")

        self.slab_bytes = vmm_granularity(self.dev_idx)
        target_slabs = max(1, int(total_bytes) // self.slab_bytes)

        lib = _load_libcuda()
        prop = _CUmemAllocationProp()
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location = _CUmemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx)

        self._all_handles: list[int] = []
        self._free_handles: list[int] = []
        self.regions: dict[str, VMMVirtualRegion] = {}
        self._closed = False

        # One-shot physical pool creation with safe OOM clamp respecting safety_free_bytes
        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        free_drv, _ = torch.cuda.mem_get_info(self.device)
        safe_cap_slabs = max(0, int(free_drv - safety_free_bytes) // self.slab_bytes)
        if safe_cap_slabs <= 0:
            raise RuntimeError(
                f"UnifiedVMMPool: insufficient free VRAM ({free_drv / 2**30:.2f} GiB) "
                f"beyond safety_free_bytes ({safety_free_bytes / 2**30:.2f} GiB)"
            )
        alloc_slabs = min(target_slabs, safe_cap_slabs)
        try:
            for _ in range(alloc_slabs):
                h = ctypes.c_uint64(0)
                rc = lib.cuMemCreate(ctypes.byref(h), self.slab_bytes, ctypes.byref(prop), 0)
                if rc != 0:
                    break
                hv = int(h.value)
                self._all_handles.append(hv)
                self._free_handles.append(hv)
        except Exception:
            self.close()
            raise

        if not self._all_handles:
            raise RuntimeError("UnifiedVMMPool failed to allocate any physical VMM slabs")

        self.total_slabs: int = len(self._all_handles)
        self.total_bytes: int = self.total_slabs * self.slab_bytes
        self.switch_count: int = 0
        self.last_switch_ms: float = 0.0
        self.total_switch_ms: float = 0.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.info_rank0(
            f"UnifiedVMMPool initialized on cuda:{self.dev_idx}: "
            f"{self.total_slabs} x {self.slab_bytes // (1024 * 1024)} MiB slabs = "
            f"{self.total_bytes / 2**30:.2f} GiB in {dt_ms:.1f} ms"
        )

    @property
    def free_slabs(self) -> int:
        return len(self._free_handles)

    @property
    def mapped_slabs(self) -> int:
        return self.total_slabs - len(self._free_handles)

    def slabs_for_prefix(self, prefix: str) -> int:
        return sum(r.mapped_slabs for k, r in self.regions.items() if k.startswith(prefix))

    def reserve_region(self, name: str, max_bytes: int) -> VMMVirtualRegion:
        if name in self.regions:
            raise ValueError(f"VMM region {name!r} already exists")
        reg = VMMVirtualRegion(name, max_bytes, self.slab_bytes, self.dev_idx, self.device)
        self.regions[name] = reg
        return reg

    def _take_handles(self, count: int) -> list[int]:
        if count > len(self._free_handles):
            raise RuntimeError(
                f"UnifiedVMMPool out of free slabs: need {count}, have {len(self._free_handles)}"
            )
        if count == 0:
            return []
        taken = self._free_handles[-count:]
        del self._free_handles[-count:]
        return taken

    def _return_handles(self, handles: Sequence[int]) -> None:
        self._free_handles.extend(int(h) for h in handles)

    def map_region_tail(self, name: str, start_slab: int, count: int) -> int:
        """Map ``count`` physical slabs from the free pool into ``region[start_slab : start_slab + count]``."""
        if count <= 0:
            return 0
        reg = self.regions[name]
        handles = self._take_handles(count)
        try:
            reg.map_range(start_slab, handles)
        except Exception:
            self._return_handles(handles)
            raise
        return count

    def unmap_region_tail(self, name: str, start_slab: int, count: int) -> int:
        """Unmap ``region[start_slab : start_slab + count]`` and return slabs to the free pool."""
        if count <= 0:
            return 0
        reg = self.regions[name]
        freed = reg.unmap_range(start_slab, count)
        self._return_handles(freed)
        return len(freed)

    def map_strided_layers(
        self,
        name: str,
        num_layers: int,
        layer_va_slabs: int,
        old_slabs_per_layer: int,
        new_slabs_per_layer: int,
    ) -> int:
        """Map ``[old, new)`` slabs inside every layer's strided VA slice (fixed layer base ptrs)."""
        delta = int(new_slabs_per_layer) - int(old_slabs_per_layer)
        if delta <= 0:
            return 0
        need = num_layers * delta
        reg = self.regions[name]
        handles = self._take_handles(need)
        mapped_layers = 0
        try:
            for l in range(num_layers):
                h_l = handles[l * delta : (l + 1) * delta]
                reg.map_range(l * layer_va_slabs + old_slabs_per_layer, h_l)
                mapped_layers += 1
        except Exception:
            for l in range(mapped_layers):
                freed = reg.unmap_range(l * layer_va_slabs + old_slabs_per_layer, delta)
                self._return_handles(freed)
            self._return_handles(handles[mapped_layers * delta :])
            raise
        return need

    def unmap_strided_layers(
        self,
        name: str,
        num_layers: int,
        layer_va_slabs: int,
        old_slabs_per_layer: int,
        new_slabs_per_layer: int,
    ) -> int:
        """Unmap ``[new, old)`` slabs inside every layer's strided VA slice and return to free pool."""
        delta = int(old_slabs_per_layer) - int(new_slabs_per_layer)
        if delta <= 0:
            return 0
        reg = self.regions[name]
        tot = 0
        for l in range(num_layers):
            freed = reg.unmap_range(l * layer_va_slabs + new_slabs_per_layer, delta)
            self._return_handles(freed)
            tot += len(freed)
        return tot

    def record_switch(self, elapsed_ms: float) -> None:
        self.switch_count += 1
        self.last_switch_ms = float(elapsed_ms)
        self.total_switch_ms += float(elapsed_ms)

    def status(self) -> dict[str, Any]:
        return {
            "slab_bytes": self.slab_bytes,
            "total_slabs": self.total_slabs,
            "free_slabs": self.free_slabs,
            "moe_slabs": self.slabs_for_prefix("moe."),
            "kv_slabs": self.slabs_for_prefix("kv."),
            "total_gib": round(self.total_bytes / (1024.0 ** 3), 3),
            "switch_count": self.switch_count,
            "last_switch_ms": round(self.last_switch_ms, 3),
            "total_switch_ms": round(self.total_switch_ms, 3),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        except Exception:
            pass
        for reg in list(self.regions.values()):
            try:
                freed = reg.close()
                self._return_handles(freed)
            except Exception:
                pass
        self.regions.clear()
        lib = _load_libcuda()
        for h in self._all_handles:
            try:
                lib.cuMemRelease(int(h))
            except Exception:
                pass
        self._all_handles.clear()
        self._free_handles.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class UnifiedVMMController:
    """Elastic KV <-> MoE slab coordinator with hysteresis, cooldown, and Per-Page Host spill.

    Runs strictly at step boundaries (never inside CUDA Graphs) so VA base pointers and
    captured Decode/Verify CUDA Graphs remain 100% valid (0 recaptures).
    """

    def __init__(
        self,
        pool: UnifiedVMMPool,
        moe_cache: Any,
        kv_cache: Any,
        *,
        min_vram_quanta: int = 2,
        reclaim_hysteresis_quanta: int = 2,
        reclaim_low_ratio: float = 0.55,
        cooldown_steps: int = 8,
    ) -> None:
        self.pool = pool
        self.moe_cache = moe_cache
        self.kv_cache = kv_cache
        self.min_vram_quanta = max(1, int(min_vram_quanta))
        self.reclaim_hysteresis_quanta = max(1, int(reclaim_hysteresis_quanta))
        self.reclaim_low_ratio = float(reclaim_low_ratio)
        self.cooldown_steps = max(1, int(cooldown_steps))
        self._low_streak: int = 0
        self._graph_recapture_count: int = 0
        self._protected_pages_fn = None  # optional callable returning set[int] of active-req page ids

    def set_protected_pages_provider(self, fn) -> None:
        """Register scheduler callback returning the set of physical page IDs owned by running requests."""
        self._protected_pages_fn = fn

    def _get_protected_pages(self) -> set[int]:
        if self._protected_pages_fn is None:
            return set()
        try:
            return set(self._protected_pages_fn())
        except Exception as exc:
            logger.warning_rank0(
                f"UnifiedVMM protected-pages callback failed ({exc!r}); "
                "protecting all mapped VRAM pages for this step to avoid evicting live KV"
            )
            kv = self.kv_cache
            page_to_slot = getattr(kv, "_vmm_page_to_slot", None)
            if isinstance(page_to_slot, dict):
                return set(int(p) for p in page_to_slot.keys())
            return set()

    def on_kv_pages_allocated(self, page_ids: Sequence[int] | torch.Tensor) -> None:
        """Assign newly allocated KV pages to GPU VRAM (growing from MoE if needed) or Host RAM."""
        kv = self.kv_cache
        if not getattr(kv, "_vmm_hybrid_active", False):
            return
        if isinstance(page_ids, torch.Tensor):
            pages = [int(p) for p in page_ids.detach().cpu().tolist()]
        else:
            pages = [int(p) for p in page_ids]
        if not pages:
            return
        self._low_streak = 0

        # How many of these pages need a VRAM slot?
        need = sum(1 for p in pages if kv.get_page_vram_slot(p) < 0)
        if need <= 0:
            return

        free_vram = kv.vram_free_page_count()
        if free_vram < need:
            # 1. Reclaim VRAM slots occupied by cold (unlocked / non-running RadixCache) pages first
            #    so stale cached prompts don't needlessly shrink MoE Expert Cache!
            protected = self._get_protected_pages() | set(pages)
            kv.demote_cold_vram_pages(need - free_vram, protected_pages=protected)
            free_vram = kv.vram_free_page_count()

        if free_vram < need:
            # 2. Active running requests genuinely need more VRAM KV -> borrow slabs from MoE!
            shortfall = need - free_vram
            moe = self.moe_cache
            if moe is not None and moe.can_shrink_slots() and kv.can_grow_vram_pages():
                ppq = kv.vram_pages_per_quantum
                want_quanta = max(1, math.ceil(shortfall / max(1, ppq)))
                self.grow_kv_from_moe(want_quanta)

        # 3. Bind as many pages as fit in VRAM; excess pages stay page_vram_slot=-1 (Pinned Host RAM!)
        kv.bind_pages_to_vram_or_host(pages)

    def on_kv_pages_freed(self, page_ids: Sequence[int] | torch.Tensor) -> None:
        """Release VRAM slot ownership for freed KV pages (0 bytes copied!)."""
        kv = self.kv_cache
        if not getattr(kv, "_vmm_hybrid_active", False):
            return
        if isinstance(page_ids, torch.Tensor):
            if page_ids.numel() == 0:
                return
            pages = [int(p) for p in page_ids.detach().cpu().tolist()]
        else:
            pages = [int(p) for p in page_ids]
        if pages:
            kv.unbind_freed_pages(pages)

    def grow_kv_from_moe(self, quanta: int) -> int:
        """Borrow ``quanta`` KV VRAM increments from ``OffloadMoeCache`` via CUDA VMM (0 Graph recapture)."""
        kv = self.kv_cache
        moe = self.moe_cache
        if quanta <= 0 or not getattr(kv, "_vmm_hybrid_active", False):
            return 0
        slabs_per_q = kv.vram_slabs_per_quantum
        max_add_q = kv.max_additional_vram_quanta()
        if max_add_q <= 0:
            return 0
        q_want = min(int(quanta), max_add_q)

        t0 = time.perf_counter()
        # Check how many slabs are already free in pool; shrink MoE for the rest
        need_slabs = q_want * slabs_per_q
        shortfall_slabs = max(0, need_slabs - self.pool.free_slabs)
        if shortfall_slabs > 0 and moe is not None:
            moe.shrink_for_slabs(shortfall_slabs)
        avail_q = min(q_want, self.pool.free_slabs // slabs_per_q)
        if avail_q <= 0:
            return 0
        added_pages = kv.grow_vram_quanta(avail_q)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.pool.record_switch(dt_ms)
        logger.info_rank0(
            f"UnifiedVMM [MoE -> KV]: +{added_pages} VRAM KV pages "
            f"(vram_kv={kv.vram_kv_capacity_pages}p, host_kv={kv.host_kv_used_pages}p, "
            f"active_moe_slots={moe.active_slots if moe else 0}) in {dt_ms:.2f} ms"
        )
        return added_pages

    def maybe_reclaim_kv_to_moe(
        self,
        active_used_pages: int,
        *,
        is_idle: bool = False,
        force: bool = False,
    ) -> int:
        """Reclaim excess GPU KV VRAM slabs back to ``OffloadMoeCache`` with hysteresis + cooldown."""
        kv = self.kv_cache
        moe = self.moe_cache
        if not getattr(kv, "_vmm_hybrid_active", False) or moe is None:
            return 0
        cur_cap = kv.vram_kv_capacity_pages
        ppq = kv.vram_pages_per_quantum
        min_pages = self.min_vram_quanta * ppq
        if cur_cap <= min_pages:
            self._low_streak = 0
            return 0

        # Target capacity: cover active_used_pages (+1 quantum headroom unless force=True), aligned up to quantum
        headroom = 0 if force else ppq
        target_quanta = max(self.min_vram_quanta, math.ceil((max(0, int(active_used_pages)) + headroom) / max(1, ppq)))
        target_cap = min(cur_cap, target_quanta * ppq)
        reclaimable_pages = cur_cap - target_cap
        min_hysteresis_pages = self.reclaim_hysteresis_quanta * ppq

        if reclaimable_pages < (ppq if force else min_hysteresis_pages):
            self._low_streak = 0
            return 0
        if not force and not is_idle and active_used_pages > int(cur_cap * self.reclaim_low_ratio):
            self._low_streak = 0
            return 0

        if not force:
            self._low_streak += 1
            need_steps = 1 if is_idle else self.cooldown_steps
            if self._low_streak < need_steps:
                return 0
        self._low_streak = 0

        t0 = time.perf_counter()
        protected = self._get_protected_pages()
        freed_pages = kv.shrink_vram_to_pages(target_cap, protected_pages=protected)
        grew_slots = moe.grow_slots_from_vmm() if freed_pages > 0 or self.pool.free_slabs > 0 else 0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if freed_pages > 0 or grew_slots > 0:
            self.pool.record_switch(dt_ms)
            logger.info_rank0(
                f"UnifiedVMM [KV -> MoE]: -{freed_pages} VRAM KV pages, +{grew_slots} MoE slots "
                f"(vram_kv={kv.vram_kv_capacity_pages}p, host_kv={kv.host_kv_used_pages}p, "
                f"active_moe_slots={moe.active_slots}) in {dt_ms:.2f} ms"
            )
        return grew_slots

    def borrow_transient_vram(
        self, name: str, need_bytes: int
    ) -> tuple[torch.Tensor, int, int] | None:
        """Temporarily borrow ``need_bytes`` of GPU VRAM from ``UnifiedVMMPool`` (shrinking MoE tail
        down to ``min_moe_slots`` if needed) for transient prefill staging (e.g., Layer-First residual
        stream ``R_vram``), preserving all base VA pointers and incurring 0 CUDA Graph recaptures.

        Returns ``(uint8_view[:need_bytes], mapped_slabs, prev_moe_active_slots)`` or ``None`` if
        insufficient shrinkable slabs exist. Caller MUST invoke ``release_transient_vram()`` in a
        ``finally:`` block to restore MoE slots before decode resumes.
        """
        need_bytes = int(need_bytes)
        if need_bytes <= 0:
            return None
        sb = int(self.pool.slab_bytes)
        need_slabs = math.ceil(need_bytes / sb)
        moe = self.moe_cache

        # Fast pre-check: can free_slabs + shrinkable MoE slabs cover need_slabs?
        shrinkable = 0
        if moe is not None and getattr(moe, "vmm_pool", None) is self.pool and moe.can_shrink_slots():
            cur_map = sum(moe._vmm_bank_mapped_slabs.values())
            min_map = sum(moe._vmm_slabs_needed_for_slots(moe.min_moe_slots).values())
            shrinkable = max(0, cur_map - min_map)
        if self.pool.free_slabs + shrinkable < need_slabs:
            return None

        t0 = time.perf_counter()
        reg = self.pool.regions.get(name)
        if reg is not None and reg.mapped_slabs > 0:
            return None  # region already actively borrowed
        if reg is None or reg.max_slabs < need_slabs:
            if reg is not None:
                self.pool.regions.pop(name, None)
                self.pool._return_handles(reg.close())
            # Reserve >= 4 GiB VA (or exact need_bytes if larger) so VA never re-reserves on <=128K
            va_bytes = max(need_bytes, 4 * (1024 ** 3))
            reg = self.pool.reserve_region(name, va_bytes)

        prev_moe_slots = int(moe.active_slots) if moe is not None else 0
        shortfall = max(0, need_slabs - self.pool.free_slabs)
        if shortfall > 0 and moe is not None:
            moe.shrink_for_slabs(shortfall)
        if self.pool.free_slabs < need_slabs:
            if moe is not None and prev_moe_slots > moe.active_slots:
                moe.grow_slots(prev_moe_slots)
            return None

        self.pool.map_region_tail(name, 0, need_slabs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.pool.record_switch(dt_ms)
        logger.info_rank0(
            f"UnifiedVMM [MoE -> {name}]: borrowed {need_slabs} slabs ({need_slabs * sb / 2**30:.2f} GiB, "
            f"active_moe_slots={prev_moe_slots}->{moe.active_slots if moe else 0}) in {dt_ms:.2f} ms"
        )
        return reg.tensor_u8()[:need_bytes], need_slabs, prev_moe_slots

    def release_transient_vram(self, name: str, mapped_slabs: int, restore_moe_slots: int) -> None:
        """Unmap transient VMM region ``name`` and return physical slabs to ``OffloadMoeCache``."""
        if mapped_slabs <= 0 or name not in self.pool.regions:
            return
        t0 = time.perf_counter()
        torch.cuda.synchronize(self.pool.device)
        self.pool.unmap_region_tail(name, 0, mapped_slabs)
        moe = self.moe_cache
        restored = 0
        if moe is not None and restore_moe_slots > moe.active_slots:
            restored = moe.grow_slots(restore_moe_slots)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.pool.record_switch(dt_ms)
        logger.info_rank0(
            f"UnifiedVMM [{name} -> MoE]: returned {mapped_slabs} slabs, +{restored} MoE slots "
            f"(active_moe_slots={moe.active_slots if moe else 0}) in {dt_ms:.2f} ms"
        )

    def status(self) -> dict[str, Any]:
        kv = self.kv_cache
        moe = self.moe_cache
        st = self.pool.status()
        st.update({
            "enabled": True,
            "vram_kv_pages": int(getattr(kv, "vram_kv_capacity_pages", 0)),
            "vram_kv_used_pages": int(getattr(kv, "vram_kv_used_pages", 0)),
            "host_kv_pages": int(getattr(kv, "host_kv_used_pages", 0)),
            "active_moe_slots": int(getattr(moe, "active_slots", getattr(moe, "cache_size", 0))) if moe else 0,
            "max_moe_slots": int(getattr(moe, "_max_slots_capacity", getattr(moe, "cache_size", 0))) if moe else 0,
            "min_moe_slots": int(getattr(moe, "min_moe_slots", 0)) if moe else 0,
            "graph_recapture_count": int(self._graph_recapture_count),
        })
        return st


__all__ = [
    "UnifiedVMMController",
    "UnifiedVMMPool",
    "VMMVirtualRegion",
    "vmm_granularity",
    "vmm_supported",
]
