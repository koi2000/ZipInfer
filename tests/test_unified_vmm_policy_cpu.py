"""CPU unit tests for Phase 2 Unified CUDA VMM Controller policy & zero-env-var config rules."""
from __future__ import annotations

import math

import pytest

from freetoken.engine.unified_vmm_pool import UnifiedVMMController
from freetoken.zip_config import unified_vmm_enabled


class _FakeVMMPool:
    def __init__(self, total_slabs: int, slab_bytes: int = 2 * 1024 * 1024) -> None:
        self.total_slabs = int(total_slabs)
        self.free_slabs = int(total_slabs)
        self.slab_bytes = int(slab_bytes)
        self.switch_count = 0
        self.last_switch_ms = 0.0
        self.total_switch_ms = 0.0
        self._moe_slabs = 0
        self._kv_slabs = 0

    def take(self, n: int, owner: str) -> None:
        assert 0 <= n <= self.free_slabs, (n, self.free_slabs)
        self.free_slabs -= n
        if owner == "moe":
            self._moe_slabs += n
        else:
            self._kv_slabs += n

    def give(self, n: int, owner: str) -> None:
        assert n >= 0
        self.free_slabs += n
        if owner == "moe":
            self._moe_slabs -= n
        else:
            self._kv_slabs -= n

    def record_switch(self, elapsed_ms: float) -> None:
        self.switch_count += 1
        self.last_switch_ms = float(elapsed_ms)
        self.total_switch_ms += float(elapsed_ms)

    def status(self) -> dict:
        return {
            "slab_bytes": self.slab_bytes,
            "total_slabs": self.total_slabs,
            "free_slabs": self.free_slabs,
            "moe_slabs": self._moe_slabs,
            "kv_slabs": self._kv_slabs,
            "total_gib": round(self.total_slabs * self.slab_bytes / (1024.0 ** 3), 3),
            "switch_count": self.switch_count,
            "last_switch_ms": round(self.last_switch_ms, 3),
            "total_switch_ms": round(self.total_switch_ms, 3),
        }


class _FakeMoeCache:
    """Models Qwen4-35B-A3B: ~4.45 MiB/slot -> 2.225 slabs/slot."""

    def __init__(self, pool: _FakeVMMPool, max_slots: int, min_slots: int, slabs_per_slot: int = 2) -> None:
        self.pool = pool
        self._max_slots_capacity = int(max_slots)
        self.cache_size = int(max_slots)
        self.min_moe_slots = int(min_slots)
        self.slabs_per_slot = int(slabs_per_slot)
        self._active_slots = int(max_slots)
        self.pool.take(self._active_slots * self.slabs_per_slot, "moe")

    @property
    def active_slots(self) -> int:
        return self._active_slots

    def can_shrink_slots(self) -> bool:
        return self._active_slots > self.min_moe_slots

    def shrink_for_slabs(self, need_slabs: int) -> int:
        if need_slabs <= 0 or not self.can_shrink_slots():
            return 0
        want_drop_slots = math.ceil(need_slabs / self.slabs_per_slot)
        new_active = max(self.min_moe_slots, self._active_slots - want_drop_slots)
        dropped = self._active_slots - new_active
        if dropped <= 0:
            return 0
        self._active_slots = new_active
        freed_slabs = dropped * self.slabs_per_slot
        self.pool.give(freed_slabs, "moe")
        return freed_slabs

    def grow_slots_from_vmm(self) -> int:
        can_add = min(
            self._max_slots_capacity - self._active_slots,
            self.pool.free_slabs // self.slabs_per_slot,
        )
        if can_add <= 0:
            return 0
        self._active_slots += can_add
        self.pool.take(can_add * self.slabs_per_slot, "moe")
        return can_add


class _FakeHybridKVCache:
    """Models Qwen4-35B-A3B 10-layer QSA ZipKV4: 20 slabs/quantum -> 44 pages/quantum."""

    def __init__(
        self,
        pool: _FakeVMMPool,
        *,
        init_quanta: int = 2,
        max_quanta: int = 32,
        pages_per_quantum: int = 44,
        slabs_per_quantum: int = 20,
    ) -> None:
        self.pool = pool
        self._vmm_hybrid_active = True
        self.vram_pages_per_quantum = pages_per_quantum
        self.vram_slabs_per_quantum = slabs_per_quantum
        self._max_quanta = max_quanta
        self._quanta = init_quanta
        self.pool.take(init_quanta * slabs_per_quantum, "kv")
        self._slot_of_page: dict[int, int] = {}
        self._host_pages: set[int] = set()
        self._next_vslot = 0

    @property
    def vram_kv_capacity_pages(self) -> int:
        return self._quanta * self.vram_pages_per_quantum

    @property
    def vram_kv_used_pages(self) -> int:
        return len(self._slot_of_page)

    @property
    def host_kv_used_pages(self) -> int:
        return len(self._host_pages)

    def vram_free_page_count(self) -> int:
        return max(0, self.vram_kv_capacity_pages - len(self._slot_of_page))

    def can_grow_vram_pages(self) -> bool:
        return self._quanta < self._max_quanta

    def max_additional_vram_quanta(self) -> int:
        return max(0, self._max_quanta - self._quanta)

    def get_page_vram_slot(self, p: int) -> int:
        return self._slot_of_page.get(int(p), -1)

    def bind_pages_to_vram_or_host(self, pages) -> tuple[int, int]:
        n_vram = n_host = 0
        for p in pages:
            p = int(p)
            if p in self._slot_of_page:
                continue
            if len(self._slot_of_page) < self.vram_kv_capacity_pages:
                self._slot_of_page[p] = self._next_vslot
                self._next_vslot += 1
                self._host_pages.discard(p)
                n_vram += 1
            else:
                self._host_pages.add(p)
                n_host += 1
        return n_vram, n_host

    def unbind_freed_pages(self, pages) -> int:
        freed = 0
        for p in pages:
            p = int(p)
            self._host_pages.discard(p)
            if p in self._slot_of_page:
                del self._slot_of_page[p]
                freed += 1
        return freed

    def grow_vram_quanta(self, quanta: int) -> int:
        add_q = min(int(quanta), self._max_quanta - self._quanta)
        if add_q <= 0:
            return 0
        self.pool.take(add_q * self.vram_slabs_per_quantum, "kv")
        self._quanta += add_q
        return add_q * self.vram_pages_per_quantum

    def demote_cold_vram_pages(self, count: int, *, protected_pages: set[int] | None = None) -> int:
        prot = protected_pages or set()
        victims = [p for p in list(self._slot_of_page.keys()) if p not in prot][:count]
        for p in victims:
            del self._slot_of_page[p]
            self._host_pages.add(p)
        return len(victims)

    def shrink_vram_to_pages(self, target_pages: int, *, protected_pages: set[int] | None = None) -> int:
        prot = protected_pages or set()
        new_q = max(1, math.ceil(max(1, int(target_pages)) / self.vram_pages_per_quantum))
        if new_q >= self._quanta:
            return 0
        old_cap = self.vram_kv_capacity_pages
        new_cap = new_q * self.vram_pages_per_quantum
        # Demote cold first, then excess protected if needed, so len(_slot_of_page) <= new_cap
        if len(self._slot_of_page) > new_cap:
            cold = [p for p in list(self._slot_of_page.keys()) if p not in prot]
            for p in cold:
                if len(self._slot_of_page) <= new_cap:
                    break
                del self._slot_of_page[p]
                self._host_pages.add(p)
        if len(self._slot_of_page) > new_cap:
            for p in list(self._slot_of_page.keys()):
                if len(self._slot_of_page) <= new_cap:
                    break
                del self._slot_of_page[p]
                self._host_pages.add(p)
        drop_q = self._quanta - new_q
        self._quanta = new_q
        self.pool.give(drop_q * self.vram_slabs_per_quantum, "kv")
        return old_cap - new_cap


def test_unified_vmm_config_rules(monkeypatch):
    for k in ("ZIPINFER_MODE", "ZIPINFER_KV_TIER", "FREETOKEN_Q38_ZIP_KV", "FREETOKEN_Q36_ZIP_KV"):
        monkeypatch.delenv(k, raising=False)
    assert unified_vmm_enabled() is True

    monkeypatch.setenv("ZIPINFER_MODE", "deterministic")
    assert unified_vmm_enabled() is True

    monkeypatch.setenv("ZIPINFER_MODE", "off")
    assert unified_vmm_enabled() is False

    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    monkeypatch.setenv("ZIPINFER_KV_TIER", "auto")
    assert unified_vmm_enabled() is True

    for static_tier in ("host_zip", "vram_zip", "raw_host", "off"):
        monkeypatch.setenv("ZIPINFER_KV_TIER", static_tier)
        assert unified_vmm_enabled() is False

    monkeypatch.delenv("ZIPINFER_KV_TIER", raising=False)
    monkeypatch.setenv("FREETOKEN_Q38_ZIP_KV", "host_zip")
    assert unified_vmm_enabled() is False


def test_cold_radix_demotion_precedes_moe_shrink():
    """Cold unlocked RadixCache pages in VRAM must be demoted to Host BEFORE shrinking MoE."""
    pool = _FakeVMMPool(total_slabs=240)
    moe = _FakeMoeCache(pool, max_slots=100, min_slots=50, slabs_per_slot=2)
    kv = _FakeHybridKVCache(pool, init_quanta=2, max_quanta=10, pages_per_quantum=44, slabs_per_quantum=20)
    ctrl = UnifiedVMMController(pool, moe, kv, min_vram_quanta=2)

    running_pages: set[int] = set()
    ctrl.set_protected_pages_provider(lambda: running_pages)

    # Request 1 fills initial 88 VRAM pages, then finishes (pages stay cached in RadixCache, unlocked!)
    req1_pages = list(range(1, 89))
    running_pages.update(req1_pages)
    ctrl.on_kv_pages_allocated(req1_pages)
    assert moe.active_slots == 100
    assert kv.vram_kv_used_pages == 88 and kv.host_kv_used_pages == 0

    # Request 1 finishes -> no longer protected!
    running_pages.clear()

    # Request 2 arrives needing 64 pages -> must evict cold Req1 pages to Host, NOT shrink MoE!
    req2_pages = list(range(100, 164))
    running_pages.update(req2_pages)
    ctrl.on_kv_pages_allocated(req2_pages)
    assert moe.active_slots == 100, "MoE must NOT shrink when cold RadixCache VRAM pages can be demoted!"
    assert kv.vram_kv_capacity_pages == 88
    assert kv.host_kv_used_pages == 64
    assert all(kv.get_page_vram_slot(p) >= 0 for p in req2_pages)


def test_elastic_moe_borrow_min_floor_host_spill_and_reclaim():
    """Full stepped lifecycle: grow KV from MoE -> hit min_moe_slots -> spill to Host -> hysteresis reclaim."""
    # 100 slots * 2 slabs = 200 slabs MoE, 2 quanta * 20 slabs = 40 slabs KV -> 240 total slabs.
    # min_moe_slots = 50 -> max borrowable from MoE = 50 slots = 100 slabs = 5 quanta (+220 pages -> 308 VRAM pages max).
    pool = _FakeVMMPool(total_slabs=240)
    moe = _FakeMoeCache(pool, max_slots=100, min_slots=50, slabs_per_slot=2)
    kv = _FakeHybridKVCache(pool, init_quanta=2, max_quanta=16, pages_per_quantum=44, slabs_per_quantum=20)
    ctrl = UnifiedVMMController(
        pool, moe, kv,
        min_vram_quanta=2,
        reclaim_hysteresis_quanta=2,
        reclaim_low_ratio=0.55,
        cooldown_steps=4,
    )
    running: set[int] = set()
    ctrl.set_protected_pages_provider(lambda: running)

    # Stage 1: 4K-style short prompt (64 pages <= 88 init VRAM) -> 0 MoE shrink
    p1 = list(range(0, 64))
    running.update(p1)
    ctrl.on_kv_pages_allocated(p1)
    assert moe.active_slots == 100
    assert kv.vram_kv_used_pages == 64 and kv.host_kv_used_pages == 0

    # Stage 2: medium prompt adds 136 pages (total 200 active pages) -> borrows 3 quanta (60 slabs = 30 MoE slots)
    p2 = list(range(64, 200))
    running.update(p2)
    ctrl.on_kv_pages_allocated(p2)
    assert moe.active_slots == 70
    assert kv.vram_kv_capacity_pages == 220
    assert kv.vram_kv_used_pages == 200 and kv.host_kv_used_pages == 0

    # Stage 3: super-long prompt adds 300 pages (total 500 active pages > 308 VRAM ceiling!)
    # MoE MUST stop at min_moe_slots=50, VRAM caps at 308 pages, remaining 192 pages spill to Host RAM!
    p3 = list(range(200, 500))
    running.update(p3)
    ctrl.on_kv_pages_allocated(p3)
    assert moe.active_slots == 50, f"MoE breached min_moe_slots floor! got {moe.active_slots}"
    assert kv.vram_kv_capacity_pages == 308
    assert kv.vram_kv_used_pages == 308
    assert kv.host_kv_used_pages == 192

    # Stage 4: release most pages down to 44 active pages; verify cooldown prevents premature thrashing!
    freed = list(range(44, 500))
    for p in freed:
        running.discard(p)
    ctrl.on_kv_pages_freed(freed)
    assert kv.vram_kv_used_pages <= 44 and kv.host_kv_used_pages == 0

    # Steps 1..3 < cooldown_steps(4): must NOT reclaim yet
    for _ in range(3):
        assert ctrl.maybe_reclaim_kv_to_moe(active_used_pages=44, is_idle=False) == 0
    assert moe.active_slots == 50

    # Step 4 == cooldown_steps(4): reclaims KV slabs back to MoE!
    grew = ctrl.maybe_reclaim_kv_to_moe(active_used_pages=44, is_idle=False)
    assert grew > 0
    assert kv.vram_kv_capacity_pages == 88  # min_vram_quanta=2 * 44
    assert moe.active_slots == 100
    assert pool.free_slabs == 0

    # Stage 5: force/idle reclaim immediately reclaims without waiting for cooldown
    p4 = list(range(1000, 1250))
    running.update(p4)
    ctrl.on_kv_pages_allocated(p4)
    assert moe.active_slots < 100
    running.clear()
    ctrl.on_kv_pages_freed(p4)
    grew_idle = ctrl.maybe_reclaim_kv_to_moe(active_used_pages=0, is_idle=True)
    assert grew_idle > 0
    assert moe.active_slots == 100
    st = ctrl.status()
    assert st["enabled"] is True
    assert st["graph_recapture_count"] == 0
    assert st["active_moe_slots"] == 100
    assert st["host_kv_pages"] == 0


def test_vmm_full_context_virtual_kv_page_planning():
    """Verify Unified VMM unlocks full native model context (256K / 1M) without static KV carving,
    while safely bounding virtual host backing on constrained-RAM hosts and honoring explicit overrides."""
    from freetoken.engine.engine import _plan_vmm_virtual_kv_pages

    GiB = 1024 ** 3

    # 1. Qwen4-35B-A3B (1M native, 10 QSA layers, RTX 4090 24 GiB, 440 GiB available RAM)
    pages_q4 = _plan_vmm_virtual_kv_pages(
        max_seq_len=1_048_576,
        page_size=64,
        explicit_num_pages=None,
        is_qsa=True,
        n_kv_layers=10,
        n_draft_kv_layers=1,
        num_kv_heads=2,
        is_mrope=True,
        max_running_req=4,
        avail_host_bytes=440 * GiB,
        vram_avail_for_pool_and_meta=15 * GiB,
        min_vmm_vram_bytes=3 * GiB,
    )
    assert pages_q4 == 16_384, f"Expected full 1M context (16384 pages), got {pages_q4}"

    # 2. Qwen3.8-Flash-Next-FP8 (256K native, 12 QSA layers, RTX 4090 24 GiB, 370 GiB available RAM)
    pages_q38 = _plan_vmm_virtual_kv_pages(
        max_seq_len=262_144,
        page_size=64,
        explicit_num_pages=None,
        is_qsa=True,
        n_kv_layers=12,
        n_draft_kv_layers=1,
        num_kv_heads=2,
        is_mrope=True,
        max_running_req=4,
        avail_host_bytes=370 * GiB,
        vram_avail_for_pool_and_meta=14 * GiB,
        min_vmm_vram_bytes=5 * GiB,
    )
    assert pages_q38 == 4_096, f"Expected full 256K context (4096 pages), got {pages_q38}"

    # 3. Tight 64 GiB laptop RAM (14 GiB MemAvailable after 47 GiB MoE): safely bounded below Host OOM
    pages_tight = _plan_vmm_virtual_kv_pages(
        max_seq_len=1_048_576,
        page_size=64,
        explicit_num_pages=None,
        is_qsa=True,
        n_kv_layers=10,
        n_draft_kv_layers=0,
        num_kv_heads=2,
        is_mrope=True,
        max_running_req=4,
        avail_host_bytes=14 * GiB,
        vram_avail_for_pool_and_meta=15 * GiB,
        min_vmm_vram_bytes=3 * GiB,
    )
    assert 2_048 <= pages_tight < 16_384, f"Expected safe tight-RAM bound, got {pages_tight}"

    # 4. Explicit --num-pages override is always honored verbatim
    pages_ov = _plan_vmm_virtual_kv_pages(
        max_seq_len=1_048_576,
        page_size=64,
        explicit_num_pages=512,
        is_qsa=True,
        n_kv_layers=10,
        n_draft_kv_layers=0,
        num_kv_heads=2,
        is_mrope=True,
        max_running_req=4,
        avail_host_bytes=440 * GiB,
        vram_avail_for_pool_and_meta=15 * GiB,
        min_vmm_vram_bytes=3 * GiB,
    )
    assert pages_ov == 512
