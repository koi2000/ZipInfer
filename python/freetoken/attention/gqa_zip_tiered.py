"""Lossless BF16 ZipKV4 + Tiered VRAM/Pinned-Host Dense GQA Backend (ZipKV-GQA, e.g., Qwen3.5/3.6 MoE).

Opt-in via ``FREETOKEN_Q36_ZIP_KV``:
  - ``""`` / ``"off"`` (default): vanilla FreeToken raw BF16 MHAKVCache + FlashInferBackend.
  - ``"vram_zip"``: 100% lossless ``ZipKV4`` (1.376x) in GPU VRAM (-27.3% KV VRAM & HBM read bytes).
  - ``"host_zip"``: 100% lossless ``ZipKV4`` in Pinned Host RAM (~0.03 GiB GPU KV overhead -> 60x+ GPU KV savings).
  - ``"auto"`` (Context-Adaptive Tiering): ``vram_zip`` up to threshold, ``host_zip`` beyond threshold.

ZERO QUANTIZATION: 100% bit-exact BF16 roundtrip for every token (via overflow fallback).
"""
from __future__ import annotations

import gc
import heapq
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.kvcache.base import BaseKVCachePool
from freetoken.kvcache.format import NONE, KVFormat
from freetoken.utils import div_even, init_logger

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata
from .qsa_zip_tiered import KVOverflowError, ZIPKV4_STRIDE, load_zip_kv_ext
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

logger = init_logger(__name__)


def zip_gqa_kv_mode() -> str:
    from freetoken.zip_config import kv_tier_setting
    return kv_tier_setting("FREETOKEN_Q36_ZIP_KV")


def zip_gqa_kv_enabled() -> bool:
    return zip_gqa_kv_mode() in ("auto", "vram_zip", "host_zip")


def resolve_gqa_zip_tier(
    num_tokens: int,
    moe_strategy: str = "",
    num_gqa_layers: int = 10,
    *,
    batch_size: int = 1,
    verify_width: int = 1,
    draft_gib: float = 0.0,
    num_kv_heads: int = 2,
) -> str:
    m = zip_gqa_kv_mode()
    if m == "host_zip":
        return "host_zip"
    if m == "vram_zip":
        return "vram_zip"
    env_thresh = os.getenv("FREETOKEN_Q36_ZIP_KV_HOST_THRESH", "").strip()
    if env_thresh:
        return "host_zip" if num_tokens > int(env_thresh) else "vram_zip"
    # For dense GQA models (no MoE offload, e.g. Qwen3.8-27B with num_kv_heads=4),
    # keep compressed ZipKV4 in VRAM unless KV pool would exceed 4.5 GiB (where host_zip preserves resident layers).
    if moe_strategy in ("", "none", "fused") and num_kv_heads >= 4:
        est_vram_gib = (num_tokens * num_gqa_layers * (1760 * num_kv_heads // 2)) / (1024.0 ** 3)
        return "host_zip" if est_vram_gib > 4.5 else "vram_zip"
    # Live closed-form Cross-Tier Execution Planner (Eqs. 7-8)
    from freetoken.zip_planner import TierHardware, default_spec_for_gqa, solve_kv_tier

    spec = default_spec_for_gqa(num_gqa_layers=num_gqa_layers)
    hw = TierHardware(cpu_threads=(0 if moe_strategy == "offload" else 40))
    b = max(1, int(batch_size))
    ctx_per_req = max(1, int(num_tokens) // b)
    return solve_kv_tier(
        hw, spec, ctx_len=ctx_per_req, moe_strategy=(moe_strategy or "hybrid"),
        batch_size=b, verify_width=max(1, int(verify_width)), draft_gib=float(draft_gib),
    )


class ZipMHAKVCache(BaseKVCachePool):
    """Lossless 4-token block-compressed GQA KV pool supporting ``vram_zip`` and ``host_zip`` tiers."""

    kv_formats = frozenset({"none"})
    _last_planned_tier: str | None = None
    _last_planned_res_tokens: int = 0
    _last_planned_batch_size: int = 1
    _last_planned_verify_width: int = 1
    _last_planned_draft_gib: float = 0.0

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        layer_ids: Sequence[int] | None = None,
        kv_format: KVFormat = NONE,
        max_req_slots: int = 32,
        moe_strategy: str = "",
        *,
        batch_size: int | None = None,
        verify_width: int | None = None,
        draft_gib: float | None = None,
        planned_tier: str | None = None,
    ) -> None:
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        assert local_kv_heads in (2, 4, 8) and head_dim == 256 and dtype == torch.bfloat16, (
            local_kv_heads, head_dim, dtype
        )
        self._num_layers = num_layers
        self.kv_format = kv_format
        self._dtype = dtype
        self._head_dim = head_dim
        self._page_size = page_size
        self._local_kv_heads = local_kv_heads
        self._max_req_slots = max(int(max_req_slots), 32)
        self._moe_strategy = moe_strategy
        self._batch_size = int(batch_size) if batch_size is not None else int(type(self)._last_planned_batch_size)
        self._verify_width = int(verify_width) if verify_width is not None else int(type(self)._last_planned_verify_width)
        self._draft_gib = float(draft_gib) if draft_gib is not None else float(type(self)._last_planned_draft_gib)
        self._planned_tier = planned_tier if planned_tier is not None else type(self)._last_planned_tier
        if layer_ids is None:
            num_storage_layers = num_layers
            self._layer_map: list[int] | None = None
        else:
            num_storage_layers = len(layer_ids)
            layer_map = [-1] * num_layers
            for dense, global_id in enumerate(layer_ids):
                layer_map[global_id] = dense
            self._layer_map = layer_map
        self._num_storage_layers = num_storage_layers
        self._device = device
        self.tier = "vram_zip"
        self._overflow_generation = 0
        # Unified CUDA VMM Per-Page Hybrid + Fixed-VA Overflow state (disabled until attach_vmm_pool)
        self._vmm_pool = None
        self._vmm_hybrid_active: bool = False
        self._vmm_k_reg = None
        self._vmm_v_reg = None
        self._vmm_ov_reg = None
        self._vmm_ov_mapped_slabs: int = 0
        self._vmm_ov_max_slots: int = 0
        self._vmm_layer_va_slabs: int = 0
        self._vmm_mapped_slabs_per_layer: int = 0
        self._vmm_blk_per_page_shift: int = 4
        self._vmm_blks_per_page: int = 16
        self._vmm_page_bytes: int = 16 * local_kv_heads * ZIPKV4_STRIDE
        self.host_k_zip_pool: torch.Tensor | None = None
        self.host_v_zip_pool: torch.Tensor | None = None
        self.page_vram_slot: torch.Tensor | None = None
        self._page_vram_slot_cpu: list[int] = []
        self._chunk_refcnt: list[int] = []
        self._vram_slot_owner: list[int] = []
        self._vram_free_slots: list[int] = []
        self._vram_used_count: int = 0
        self._host_used_pages: set[int] = set()
        self._alloc(num_pages * page_size, planned_tier=self._planned_tier)

    def _alloc(self, total_tokens: int, *, planned_tier: str | None = None) -> None:
        L = self._num_storage_layers
        nkv = self._local_kv_heads
        dev = self._device
        if planned_tier in ("vram_zip", "host_zip"):
            self.tier = planned_tier
        else:
            self.tier = resolve_gqa_zip_tier(
                total_tokens, self._moe_strategy, num_gqa_layers=L,
                batch_size=self._batch_size, verify_width=self._verify_width, draft_gib=self._draft_gib,
                num_kv_heads=nkv,
            )
        num_blks = max(64, (total_tokens + 15) // 4 + 64)
        # Under Unified CUDA VMM, attach_vmm_pool() immediately moves _shared_ov_buf into a
        # fixed-VA VMM region (kv.gqa_ov, 16 initial slabs = 32 MiB = 16,384 slots) that grows
        # in-place with 0 CUDA Graph recaptures; avoid a huge pre-VMM GPU overflow spike at 256K-1M.
        from freetoken.zip_config import unified_vmm_enabled

        if self.tier == "host_zip" and unified_vmm_enabled():
            global_max_ov = 16384
        else:
            # Cross-layer pooled VRAM overflow slab: 12.5% pooled K+V capacity scaled by nkv/2.
            global_max_ov = max(16384, (L * num_blks * nkv) // 4)
        self._global_max_ov = global_max_ov
        self._safe_ov_headroom = int(global_max_ov * 0.75)

        if self.tier == "host_zip":
            self.k_zip_pool = alloc_pinned_tensor(L, num_blks, nkv, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.v_zip_pool = alloc_pinned_tensor(L, num_blks, nkv, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.k_zip_pool[:, :16].zero_()
            self.v_zip_pool[:, :16].zero_()
            self._stage_k_zip = torch.zeros((2048 * (nkv // 2), ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self._stage_v_zip = torch.zeros((2048 * (nkv // 2), ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
        else:
            # Zero header bytes (or whole pool) so dummy CUDA-graph capture blocks have is_raw=0!
            self.k_zip_pool = torch.zeros((L, num_blks, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self.v_zip_pool = torch.zeros((L, num_blks, nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self._stage_k_zip = None
            self._stage_v_zip = None

        self._shared_ov_buf = torch.zeros((global_max_ov, 1024), dtype=torch.uint16, device=dev)
        self._shared_ov_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._mb_ov_bufs: list[torch.Tensor] | None = None
        self._mb_ov_cnts: list[torch.Tensor] | None = None
        self._mb_max_ovs: list[int] | None = None
        self._active_mb_ov: int = 0
        self.k_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
        self.v_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
        self.k_ov_cnt = self._shared_ov_cnt.unsqueeze(0).expand(L, -1)
        self.v_ov_cnt = self._shared_ov_cnt.unsqueeze(0).expand(L, -1)

        R = self._max_req_slots
        self.tail_k = torch.zeros((L, R, 4, nkv, 256), dtype=torch.bfloat16, device=dev)
        self.tail_v = torch.zeros((L, R, 4, nkv, 256), dtype=torch.bfloat16, device=dev)
        self.tail_len = torch.zeros((L, R), dtype=torch.int32, device=dev)
        self._num_blks = num_blks
        kv_gib = (
            (self.k_zip_pool.nbytes + self.v_zip_pool.nbytes) / (1024.0 ** 3)
            if self.tier != "host_zip"
            else 0.0
        )
        ov_gib = self._shared_ov_buf.nbytes / (1024.0 ** 3)
        logger.info_rank0(
            f"ZipMHAKVCache [{self.tier}] (H_kv={nkv}): num_blks={num_blks} ({total_tokens} tok) | "
            f"GPU KV={kv_gib:.3f} GiB | OV slab={ov_gib:.3f} GiB ({global_max_ov} slots)"
        )

    def _free_pools(self) -> None:
        if getattr(self, "_vmm_pool", None) is not None:
            L = self._num_storage_layers
            try:
                if self._device.type == "cuda":
                    torch.cuda.synchronize(self._device)
                if self._vmm_hybrid_active and self._vmm_mapped_slabs_per_layer > 0:
                    self._vmm_pool.unmap_strided_layers(
                        "kv.k_zip", L, self._vmm_layer_va_slabs, self._vmm_mapped_slabs_per_layer, 0
                    )
                    self._vmm_pool.unmap_strided_layers(
                        "kv.v_zip", L, self._vmm_layer_va_slabs, self._vmm_mapped_slabs_per_layer, 0
                    )
                    self._vmm_mapped_slabs_per_layer = 0
                if self._vmm_ov_reg is not None and self._vmm_ov_mapped_slabs > 0:
                    self._vmm_pool.unmap_region_tail("kv.gqa_ov", 0, self._vmm_ov_mapped_slabs)
                    self._vmm_ov_mapped_slabs = 0
                for rname in ("kv.k_zip", "kv.v_zip", "kv.gqa_ov"):
                    reg = self._vmm_pool.regions.pop(rname, None)
                    if reg is not None:
                        freed = reg.close()
                        self._vmm_pool._return_handles(freed)
            except Exception:
                pass
            self._vmm_k_reg = None
            self._vmm_v_reg = None
            self._vmm_ov_reg = None
            self._vmm_hybrid_active = False
        for attr in (
            "k_zip_pool", "v_zip_pool", "host_k_zip_pool", "host_v_zip_pool", "page_vram_slot",
            "_stage_k_zip", "_stage_v_zip",
            "_shared_ov_buf", "_shared_ov_cnt", "k_ov_buf", "v_ov_buf", "k_ov_cnt", "v_ov_cnt",
            "_mb_ov_bufs", "_mb_ov_cnts", "_mb_max_ovs",
            "tail_k", "tail_v", "tail_len",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()

    def enable_microbatch_overflow_isolation(self, num_mb: int = 2) -> None:
        """Partition the overflow slab budget into private disjoint per-microbatch slabs (zero extra VRAM).

        Allows overlapping speculative microbatches (e.g. mb0 || mb1 in concurrent verify) to
        independently rewind and reclaim rejected speculative overflow slots without ever disturbing
        a sibling microbatch's in-flight or committed overflow entries.
        """
        num_mb = max(1, int(num_mb))
        if num_mb == 1:
            self._mb_ov_bufs = None
            self._mb_ov_cnts = None
            self._mb_max_ovs = None
            return
        dev = self._device
        total_cap = int(self._global_max_ov)
        if self._mb_ov_bufs is not None:
            total_cap = sum(self._mb_max_ovs or [total_cap])
        cap_each = max(4096, total_cap // num_mb)
        # Release old shared slab before allocating disjoint per-microbatch slabs so peak VRAM stays flat
        self._shared_ov_buf = None
        self.k_ov_buf = None
        self.v_ov_buf = None
        self._mb_ov_bufs = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self._mb_ov_bufs = [torch.zeros((cap_each, 1024), dtype=torch.uint16, device=dev) for _ in range(num_mb)]
        self._mb_ov_cnts = [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in range(num_mb)]
        self._mb_max_ovs = [cap_each for _ in range(num_mb)]
        self.bind_microbatch_overflow(0)

    def bind_microbatch_overflow(self, mb: int) -> None:
        """Bind active K/V overflow buffer & counter pointers to microbatch `mb`'s private slab."""
        if self._mb_ov_bufs is None or self._mb_ov_cnts is None or self._mb_max_ovs is None:
            return
        idx = int(mb) % len(self._mb_ov_bufs)
        self._active_mb_ov = idx
        L = self._num_storage_layers
        self._shared_ov_buf = self._mb_ov_bufs[idx]
        self._shared_ov_cnt = self._mb_ov_cnts[idx]
        self._global_max_ov = self._mb_max_ovs[idx]
        self.k_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
        self.v_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
        self.k_ov_cnt = self._shared_ov_cnt.unsqueeze(0).expand(L, -1)
        self.v_ov_cnt = self._shared_ov_cnt.unsqueeze(0).expand(L, -1)

    def reset_overflow_and_tails(self) -> None:
        if getattr(self, "_mb_ov_cnts", None) is not None:
            for c in self._mb_ov_cnts:
                c.zero_()
            self.tail_len.zero_()
        elif getattr(self, "_shared_ov_cnt", None) is not None:
            self._shared_ov_cnt.zero_()
            self.tail_len.zero_()
        if getattr(self, "tail_k", None) is not None:
            self.tail_k.zero_()
        if getattr(self, "tail_v", None) is not None:
            self.tail_v.zero_()
        self._safe_ov_headroom = int(getattr(self, "_global_max_ov", 0) * 0.75)

    def clear_req_slot(self, rslot: int) -> None:
        if 0 <= rslot < self._max_req_slots and getattr(self, "tail_len", None) is not None:
            self.tail_len[:, rslot].zero_()

    def ensure_overflow_headroom(self, need_extra: int) -> None:
        """Proactively grow the VRAM overflow slab before prefill encodes so slab cannot saturate mid-batch."""
        if torch.cuda.is_current_stream_capturing() or getattr(self, "_shared_ov_cnt", None) is None:
            return
        used = int(self._shared_ov_cnt.item())
        cap = int(self._global_max_ov)
        if used + int(need_extra) >= int(cap * 0.85):
            self.expand_overflow_pools(need_slots=used + int(need_extra) + 2048)

    def has_safe_decode_headroom(self, batch_tokens: int) -> bool:
        """O(1) conservative host-side headroom check to skip per-token snapshot & `.item()` sync on decode."""
        if getattr(self, "_shared_ov_cnt", None) is None:
            return True
        worst = max(1, int(batch_tokens)) * int(self._num_storage_layers) * int(self._local_kv_heads) * 2
        rem = int(getattr(self, "_safe_ov_headroom", 0))
        if rem > worst:
            self._safe_ov_headroom = rem - worst
            return True
        return False

    def check_overflow_bounds(self) -> int:
        """Host-side guard verifying pooled VRAM overflow slab did not saturate (auto-expands at 80%)."""
        if getattr(self, "_shared_ov_cnt", None) is None:
            return 0
        used = int(self._shared_ov_cnt.item())
        cap = int(self._global_max_ov)
        if used >= cap:
            raise KVOverflowError(
                f"ZipMHAKVCache pooled VRAM overflow slab saturated ({used} >= {cap}); "
                "increase overflow slab ratio or spill KV to host tier."
            )
        if not torch.cuda.is_current_stream_capturing() and used >= int(cap * 0.80):
            try:
                self.expand_overflow_pools(need_slots=used + 2048)
                cap = int(self._global_max_ov)
            except Exception as exc:
                logger.warning_rank0(
                    f"ZipMHAKVCache proactive overflow expansion failed at {used}/{cap}: {exc}"
                )
                raise KVOverflowError(
                    f"ZipMHAKVCache overflow slab reached 80% ({used}/{cap}) and expansion failed: {exc}"
                ) from exc
        self._safe_ov_headroom = max(0, int(cap * 0.75) - used)
        return used

    def snapshot_step_state(self, req_slots: Sequence[int]) -> dict:
        """Device-side pre-step snapshot of shared overflow counter and active-request open tails."""
        uniq = sorted({int(s) for s in req_slots if 0 <= int(s) < self._max_req_slots})
        snap: dict = {
            "slots": uniq,
            "shared_ov_cnt": self._shared_ov_cnt.clone() if getattr(self, "_shared_ov_cnt", None) is not None else None,
        }
        if uniq:
            idx = torch.tensor(uniq, dtype=torch.long, device=self._device)
            snap["idx"] = idx
            snap["tail_k"] = self.tail_k.index_select(1, idx).clone()
            snap["tail_v"] = self.tail_v.index_select(1, idx).clone()
            snap["tail_len"] = self.tail_len.index_select(1, idx).clone()
        return snap

    def restore_step_state(self, snap: dict) -> None:
        """Restore pre-step overflow counter and active-request tails without disturbing sibling requests."""
        if not snap:
            return
        if snap.get("shared_ov_cnt") is not None and getattr(self, "_shared_ov_cnt", None) is not None:
            self._shared_ov_cnt.copy_(snap["shared_ov_cnt"])
        if snap.get("slots"):
            idx = snap["idx"]
            self.tail_k.index_copy_(1, idx, snap["tail_k"])
            self.tail_v.index_copy_(1, idx, snap["tail_v"])
            self.tail_len.index_copy_(1, idx, snap["tail_len"])

    def overflow_state_version(self) -> tuple[int, int, int]:
        """Monotonic version + live overflow slab pointer & captured capacity for CUDA-graph validity checks."""
        buf = getattr(self, "_shared_ov_buf", None)
        cap = int(buf.shape[0]) if buf is not None else int(getattr(self, "_global_max_ov", 0))
        return (
            int(getattr(self, "_overflow_generation", 0)),
            int(buf.data_ptr()) if buf is not None else 0,
            cap,
        )

    def expand_overflow_pools(self, *, min_factor: int = 2, need_slots: int = 0) -> None:
        """Grow pooled VRAM overflow slab while preserving all committed entries 0..old_cap-1 bit-for-bit.

        When VMM fixed-VA ``_vmm_ov_reg`` is active, maps additional ``2 MiB`` slabs in-place without
        changing ``_shared_ov_buf.data_ptr()`` or bumping ``_overflow_generation`` (0 CUDA Graph recaptures!).
        """
        if getattr(self, "_shared_ov_buf", None) is None:
            return
        old_cap = int(self._global_max_ov)
        cur_used = int(self._shared_ov_cnt.item()) if getattr(self, "_shared_ov_cnt", None) is not None else 0
        new_cap = max(old_cap * int(min_factor), max(cur_used, int(need_slots)) + 4096)

        if self._vmm_ov_reg is not None and self._vmm_pool is not None and self._mb_ov_bufs is None:
            slab_bytes = int(self._vmm_pool.slab_bytes)
            slots_per_slab = slab_bytes // 2048
            need_slabs = min(self._vmm_ov_reg.max_slabs, max(self._vmm_ov_mapped_slabs + 1, math.ceil(new_cap / slots_per_slab)))
            add_slabs = need_slabs - self._vmm_ov_mapped_slabs
            if add_slabs > 0 and self._vmm_pool.free_slabs >= add_slabs:
                self._vmm_pool.map_region_tail("kv.gqa_ov", self._vmm_ov_mapped_slabs, add_slabs)
                old_s = self._vmm_ov_mapped_slabs
                self._vmm_ov_mapped_slabs = need_slabs
                # Zero newly mapped tail slabs only
                self._shared_ov_buf[old_s * slots_per_slab : need_slabs * slots_per_slab].zero_()
                self._global_max_ov = need_slabs * slots_per_slab
                self._safe_ov_headroom = max(0, int(self._global_max_ov * 0.75) - cur_used)
                logger.info_rank0(
                    f"ZipMHAKVCache expanded VMM fixed-VA overflow slab in-place {old_cap} -> {self._global_max_ov} "
                    f"(0 Graph recaptures!)"
                )
                return

        L = self._num_storage_layers
        new_buf = torch.zeros((new_cap, 1024), dtype=torch.uint16, device=self._device)
        keep = min(old_cap, int(self._shared_ov_buf.shape[0]))
        if keep > 0:
            new_buf[:keep].copy_(self._shared_ov_buf[:keep])
        changed = False
        try:
            self._shared_ov_buf = new_buf
            self._global_max_ov = new_cap
            self._vmm_ov_reg = None
            changed = True
            if getattr(self, "_mb_ov_bufs", None) is not None and self._mb_max_ovs is not None:
                active_idx = self._active_mb_ov
                for mb_i in range(len(self._mb_ov_bufs)):
                    if mb_i == active_idx:
                        self._mb_ov_bufs[mb_i] = new_buf
                        self._mb_max_ovs[mb_i] = new_cap
                    elif self._mb_max_ovs[mb_i] < new_cap:
                        sib_old = self._mb_ov_bufs[mb_i]
                        sib_keep = min(int(self._mb_max_ovs[mb_i]), int(sib_old.shape[0]))
                        sib_new = torch.zeros((new_cap, 1024), dtype=torch.uint16, device=self._device)
                        if sib_keep > 0:
                            sib_new[:sib_keep].copy_(sib_old[:sib_keep])
                        self._mb_ov_bufs[mb_i] = sib_new
                        self._mb_max_ovs[mb_i] = new_cap
            self.k_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
            self.v_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
        finally:
            if changed:
                self._overflow_generation += 1
                self._safe_ov_headroom = max(0, int(self._global_max_ov * 0.75) - cur_used)
                logger.warning_rank0(
                    f"ZipMHAKVCache expanded pooled VRAM overflow slab {old_cap} -> {new_cap} "
                    f"(gen={self._overflow_generation})"
                )

    def rebuild(self, num_pages: int, *, planned_tier: str | None = None) -> None:
        self._free_pools()
        self._alloc(num_pages * self._page_size, planned_tier=planned_tier)

    def rebuild_from_config(
        self, config, num_pages: int, *, num_swa_pages: int | None = None
    ) -> None:
        del num_swa_pages
        self._moe_strategy = getattr(config, "moe_strategy", self._moe_strategy)
        self._max_req_slots = max(self._max_req_slots, int(getattr(config, "max_running_req", 16)) + 8)
        self._batch_size = max(1, int(getattr(config, "max_running_req", 1)))
        self._verify_width = max(1, 1 + int(getattr(config, "speculative_num_steps", 0) or 0))
        self._draft_gib = 1.6 if getattr(config, "speculative_draft_model_path", None) else 0.0
        res_toks = int(getattr(config, "kv_reserve_tokens", (num_pages + 1) * self._page_size))
        planned_tier = resolve_gqa_zip_tier(
            res_toks, self._moe_strategy, num_gqa_layers=self._num_storage_layers,
            batch_size=self._batch_size, verify_width=self._verify_width, draft_gib=self._draft_gib,
            num_kv_heads=self._local_kv_heads,
        )
        self._planned_tier = planned_tier
        self.rebuild(num_pages + 1, planned_tier=planned_tier)

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        specs = [s for s in config.model_config.kv_cache_group_specs() if not s.is_swa and s.num_layers > 0]
        n_layers = sum(s.num_layers for s in specs)
        tp_info = get_tp_info()
        nkv_raw = int(getattr(config.model_config, "num_kv_heads", 2) or 2)
        nkv = div_even(nkv_raw, tp_info.size, allow_replicate=True)
        res_toks = int(getattr(config, "kv_reserve_tokens", 8192))
        strat = str(getattr(config, "moe_strategy", ""))
        batch_size = max(1, int(getattr(config, "max_running_req", 1)))
        verify_width = max(1, 1 + int(getattr(config, "speculative_num_steps", 0) or 0))
        draft_gib = 1.6 if getattr(config, "speculative_draft_model_path", None) else 0.0
        tier = resolve_gqa_zip_tier(
            res_toks, strat, num_gqa_layers=n_layers,
            batch_size=batch_size, verify_width=verify_width, draft_gib=draft_gib,
            num_kv_heads=nkv,
        )
        cls._last_planned_tier = tier
        cls._last_planned_res_tokens = res_toks
        cls._last_planned_batch_size = batch_size
        cls._last_planned_verify_width = verify_width
        cls._last_planned_draft_gib = draft_gib
        ps = int(config.page_size)
        head_scale = max(1, nkv // 2)
        if tier == "host_zip":
            # Only pooled outlier overflow + tail scratch live in GPU VRAM!
            per_tok = n_layers * 272 * head_scale
            fixed = 48 * 1024 * 1024 * head_scale
        else:
            # 1488 B/tok/layer (ZipKV4) + 256 B/tok/layer (cross-layer pooled overflow) + 16 B pad = 1760 B/tok/layer per 2 KV heads
            per_tok = n_layers * 1760 * head_scale
            fixed = 40 * 1024 * 1024 * head_scale
        return per_tok * ps, fixed, ps, 0

    def unit_bytes(self) -> tuple[int, int]:
        L = self._num_storage_layers
        head_scale = max(1, self._local_kv_heads // 2)
        if self.tier == "host_zip":
            return L * 272 * head_scale, 48 * 1024 * 1024 * head_scale
        return L * 1760 * head_scale, 40 * 1024 * 1024 * head_scale

    def dense_slot(self, layer_id: int) -> int:
        if self._layer_map is None:
            return layer_id
        d = self._layer_map[layer_id]
        if d < 0:
            raise KeyError(f"layer {layer_id} has no paged KV storage")
        return d

    def k_cache(self, index: int) -> torch.Tensor:
        return self.k_zip_pool[self.dense_slot(index)]

    def v_cache(self, index: int) -> torch.Tensor:
        return self.v_zip_pool[self.dense_slot(index)]

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        raise RuntimeError("ZipGQAAttnBackend manages lossless ZipKV4 append/encode directly.")

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers

    # ----- Unified CUDA VMM Per-Page Hybrid + Fixed-VA Overflow API -----
    def hybrid_args(self, dense: int) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]:
        if self._vmm_hybrid_active:
            return (
                self.host_k_zip_pool[dense],
                self.host_v_zip_pool[dense],
                self.page_vram_slot,
                self._vmm_blk_per_page_shift,
            )
        return None, None, None, 4

    def _to_vmm_chunk_id(self, page_or_tok: int) -> int:
        if self._page_size >= 4:
            return int(page_or_tok)
        # page_size == 1 (token-level page_table): group 64 tokens (16 x 4-tok blocks) per VMM chunk
        return int(page_or_tok) >> (self._vmm_blk_per_page_shift + 2)

    @property
    def vram_pages_per_quantum(self) -> int:
        if not self._vmm_hybrid_active or self._vmm_pool is None:
            return 0
        return max(1, int(self._vmm_pool.slab_bytes // self._vmm_page_bytes))

    @property
    def vram_slabs_per_quantum(self) -> int:
        return 2 * self._num_storage_layers

    @property
    def vram_kv_capacity_pages(self) -> int:
        if not self._vmm_hybrid_active or self._vmm_pool is None:
            return (self._num_blks // self._vmm_blks_per_page) if self.tier == "vram_zip" else 0
        return int((self._vmm_mapped_slabs_per_layer * self._vmm_pool.slab_bytes) // self._vmm_page_bytes)

    @property
    def vram_kv_used_pages(self) -> int:
        return int(self._vram_used_count)

    @property
    def host_kv_used_pages(self) -> int:
        return len(self._host_used_pages)

    def vram_free_page_count(self) -> int:
        return len(self._vram_free_slots)

    def can_grow_vram_pages(self) -> bool:
        return self._vmm_hybrid_active and (self._vmm_mapped_slabs_per_layer < self._vmm_layer_va_slabs)

    def max_additional_vram_quanta(self) -> int:
        if not self._vmm_hybrid_active:
            return 0
        return max(0, int(self._vmm_layer_va_slabs - self._vmm_mapped_slabs_per_layer))

    def get_page_vram_slot(self, page_or_tok: int) -> int:
        if not self._vmm_hybrid_active:
            return -1
        c = self._to_vmm_chunk_id(page_or_tok)
        if 0 <= c < len(self._page_vram_slot_cpu):
            return self._page_vram_slot_cpu[c]
        return -1

    def _sync_page_vram_slots_gpu(self, updates: list[tuple[int, int]]) -> None:
        if not updates or self.page_vram_slot is None:
            return
        idx = torch.tensor([u[0] for u in updates], dtype=torch.int64, device=self._device)
        vals = torch.tensor([u[1] for u in updates], dtype=torch.int32, device=self._device)
        self.page_vram_slot.index_copy_(0, idx, vals)

    def attach_vmm_pool(
        self,
        vmm_pool,
        *,
        initial_vram_quanta: int = 2,
        max_vram_pages: int | None = None,
        ov_max_va_mib: int = 256,
    ) -> None:
        """Upgrade ZipMHAKVCache to VMM Per-Page Hybrid (vram_zip <-> host_zip) + VMM fixed-VA overflow."""
        if self._vmm_hybrid_active:
            return
        L = self._num_storage_layers
        nkv = self._local_kv_heads
        dev = self._device
        slab_bytes = int(vmm_pool.slab_bytes)

        # Resolve block-per-page shift (page_size >= 4 power-of-2, else 64-tok = 16-blk chunks)
        if self._page_size >= 4 and (self._page_size & (self._page_size - 1)) == 0:
            blks_per_page = self._page_size // 4
            shift = blks_per_page.bit_length() - 1
        else:
            blks_per_page = 16
            shift = 4
        self._vmm_blks_per_page = blks_per_page
        self._vmm_blk_per_page_shift = shift
        page_bytes = blks_per_page * nkv * ZIPKV4_STRIDE
        self._vmm_page_bytes = page_bytes
        num_chunks = max(1, (self._num_blks + blks_per_page - 1) // blks_per_page)
        aligned_blks = num_chunks * blks_per_page

        # 1. Fixed-VA VMM backing for _shared_ov_buf (eliminates overflow-triggered CUDA Graph recaptures!)
        if self._mb_ov_bufs is None and self._shared_ov_buf is not None:
            slots_per_slab = slab_bytes // 2048
            cur_ov_slots = int(self._global_max_ov)
            ov_init_slabs = max(1, math.ceil(cur_ov_slots / slots_per_slab))
            ov_max_slabs = max(ov_init_slabs, (int(ov_max_va_mib) * 1024 * 1024) // slab_bytes)
            if vmm_pool.free_slabs >= ov_init_slabs + 2 * L:
                old_ov = self._shared_ov_buf
                ov_reg = vmm_pool.reserve_region("kv.gqa_ov", ov_max_slabs * slab_bytes)
                vmm_pool.map_region_tail("kv.gqa_ov", 0, ov_init_slabs)
                max_ov_slots = (ov_max_slabs * slab_bytes) // 2048
                mapped_ov_slots = ov_init_slabs * slots_per_slab
                vmm_ov = ov_reg.tensor_u8()[: max_ov_slots * 2048].view(torch.uint16).view(max_ov_slots, 1024)
                vmm_ov[:mapped_ov_slots].zero_()
                keep = min(int(old_ov.shape[0]), mapped_ov_slots)
                if keep > 0:
                    vmm_ov[:keep].copy_(old_ov[:keep])
                self._shared_ov_buf = vmm_ov
                self.k_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
                self.v_ov_buf = self._shared_ov_buf.unsqueeze(0).expand(L, -1, -1)
                self._vmm_ov_reg = ov_reg
                self._vmm_ov_mapped_slabs = ov_init_slabs
                self._vmm_ov_max_slots = max_ov_slots
                self._global_max_ov = mapped_ov_slots
                self._safe_ov_headroom = int(mapped_ov_slots * 0.75)
                del old_ov
                torch.cuda.empty_cache()

        # 2. Reuse existing Pinned Host pool or allocate host backing
        if self.tier == "host_zip" and self.k_zip_pool is not None and not self.k_zip_pool.is_cuda and self.k_zip_pool.shape[1] >= aligned_blks:
            self.host_k_zip_pool = self.k_zip_pool
            self.host_v_zip_pool = self.v_zip_pool
        else:
            self.k_zip_pool = None
            self.v_zip_pool = None
            gc.collect()
            torch.cuda.empty_cache()
            self.host_k_zip_pool = alloc_pinned_tensor(L, aligned_blks, nkv, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.host_v_zip_pool = alloc_pinned_tensor(L, aligned_blks, nkv, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.host_k_zip_pool[:, :16].zero_()
            self.host_v_zip_pool[:, :16].zero_()

        if self._stage_k_zip is None:
            self._stage_k_zip = torch.empty((2048 * max(1, nkv // 2), ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self._stage_v_zip = torch.empty((2048 * max(1, nkv // 2), ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)

        # 3. Reserve strided per-layer VA regions kv.k_zip & kv.v_zip
        max_pool_q = max(1, vmm_pool.total_slabs // (2 * L))
        if max_vram_pages is not None:
            cap_pages = min(num_chunks, max(1, int(max_vram_pages)))
            layer_va_slabs = max(1, min(max_pool_q, math.ceil((cap_pages * page_bytes) / slab_bytes)))
        else:
            layer_va_slabs = max(1, min(max_pool_q, math.ceil((num_chunks * page_bytes) / slab_bytes)))

        init_q = max(1, min(int(initial_vram_quanta), layer_va_slabs, vmm_pool.free_slabs // (2 * L)))
        k_reg = vmm_pool.reserve_region("kv.k_zip", L * layer_va_slabs * slab_bytes)
        v_reg = vmm_pool.reserve_region("kv.v_zip", L * layer_va_slabs * slab_bytes)
        vmm_pool.map_strided_layers("kv.k_zip", L, layer_va_slabs, 0, init_q)
        vmm_pool.map_strided_layers("kv.v_zip", L, layer_va_slabs, 0, init_q)

        layer_stride_b = layer_va_slabs * slab_bytes
        max_vram_blks = layer_stride_b // (nkv * ZIPKV4_STRIDE)
        self.k_zip_pool = k_reg.tensor_u8().as_strided(
            (L, max_vram_blks, nkv, ZIPKV4_STRIDE),
            (layer_stride_b, nkv * ZIPKV4_STRIDE, ZIPKV4_STRIDE, 1),
        )
        self.v_zip_pool = v_reg.tensor_u8().as_strided(
            (L, max_vram_blks, nkv, ZIPKV4_STRIDE),
            (layer_stride_b, nkv * ZIPKV4_STRIDE, ZIPKV4_STRIDE, 1),
        )
        init_blks = (init_q * slab_bytes) // (nkv * ZIPKV4_STRIDE)
        for l in range(L):
            self.k_zip_pool[l, :init_blks].zero_()
            self.v_zip_pool[l, :init_blks].zero_()

        self._vmm_pool = vmm_pool
        self._vmm_k_reg = k_reg
        self._vmm_v_reg = v_reg
        self._vmm_layer_va_slabs = layer_va_slabs
        self._vmm_mapped_slabs_per_layer = init_q
        self._vmm_hybrid_active = True
        self.tier = "vmm_hybrid"

        init_cap = self.vram_kv_capacity_pages
        self.page_vram_slot = torch.full((num_chunks,), -1, dtype=torch.int32, device=dev)
        self._page_vram_slot_cpu = [-1] * num_chunks
        self._chunk_refcnt = [0] * num_chunks
        self._vram_slot_owner = [-1] * init_cap
        self._vram_free_slots = list(range(init_cap))
        heapq.heapify(self._vram_free_slots)
        self._vram_used_count = 0
        self._host_used_pages = set()
        logger.info_rank0(
            f"ZipMHAKVCache [vmm_hybrid] (H_kv={nkv}): init_vram={init_cap} chunks "
            f"({init_q * 2 * L * slab_bytes / 2**20:.0f} MiB), ov_vmm={self._vmm_ov_reg is not None}"
        )

    def bind_pages_to_vram_or_host(self, pages: Sequence[int]) -> tuple[int, int]:
        if not self._vmm_hybrid_active:
            return 0, 0
        updates: list[tuple[int, int]] = []
        n_vram = 0
        n_host = 0
        n_tot = len(self._page_vram_slot_cpu)
        use_ref = self._page_size < 4
        for raw_p in pages:
            c = self._to_vmm_chunk_id(raw_p)
            if c < 0 or c >= n_tot:
                continue
            if use_ref:
                self._chunk_refcnt[c] += 1
            if self._page_vram_slot_cpu[c] >= 0:
                continue
            if self._vram_free_slots:
                vslot = heapq.heappop(self._vram_free_slots)
                self._page_vram_slot_cpu[c] = vslot
                self._vram_slot_owner[vslot] = c
                self._vram_used_count += 1
                self._host_used_pages.discard(c)
                updates.append((c, vslot))
                n_vram += 1
            else:
                self._host_used_pages.add(c)
                n_host += 1
        if updates:
            self._sync_page_vram_slots_gpu(updates)
        return n_vram, n_host

    def unbind_freed_pages(self, pages: Sequence[int]) -> int:
        if not self._vmm_hybrid_active:
            return 0
        updates: list[tuple[int, int]] = []
        n_tot = len(self._page_vram_slot_cpu)
        use_ref = self._page_size < 4
        freed = 0
        for raw_p in pages:
            c = self._to_vmm_chunk_id(raw_p)
            if c < 0 or c >= n_tot:
                continue
            if use_ref:
                if self._chunk_refcnt[c] > 0:
                    self._chunk_refcnt[c] -= 1
                if self._chunk_refcnt[c] > 0:
                    continue
            self._host_used_pages.discard(c)
            vslot = self._page_vram_slot_cpu[c]
            if vslot >= 0:
                self._page_vram_slot_cpu[c] = -1
                if vslot < len(self._vram_slot_owner):
                    self._vram_slot_owner[vslot] = -1
                    heapq.heappush(self._vram_free_slots, vslot)
                self._vram_used_count = max(0, self._vram_used_count - 1)
                updates.append((c, -1))
                freed += 1
        if updates:
            self._sync_page_vram_slots_gpu(updates)
        return freed

    def grow_vram_quanta(self, quanta: int) -> int:
        if not self._vmm_hybrid_active or quanta <= 0:
            return 0
        old_s = self._vmm_mapped_slabs_per_layer
        new_s = min(self._vmm_layer_va_slabs, old_s + int(quanta))
        if new_s <= old_s:
            return 0
        L = self._num_storage_layers
        old_cap = self.vram_kv_capacity_pages
        self._vmm_pool.map_strided_layers("kv.k_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_pool.map_strided_layers("kv.v_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        # Zero newly mapped slabs (may be recycled from MoE weight banks) so partial-page blocks
        # never interpret stale weight bytes as invalid ZipKV4 overflow headers.
        sb = int(self._vmm_pool.slab_bytes)
        lstride = self._vmm_layer_va_slabs * sb
        k_u8 = self._vmm_k_reg.tensor_u8()
        v_u8 = self._vmm_v_reg.tensor_u8()
        for l in range(L):
            b0 = l * lstride + old_s * sb
            b1 = l * lstride + new_s * sb
            k_u8[b0:b1].zero_()
            v_u8[b0:b1].zero_()
        self._vmm_mapped_slabs_per_layer = new_s
        new_cap = self.vram_kv_capacity_pages
        added = new_cap - old_cap
        if added > 0:
            self._vram_slot_owner.extend([-1] * added)
            for s in range(old_cap, new_cap):
                heapq.heappush(self._vram_free_slots, s)
        return added

    def demote_cold_vram_pages(self, count: int, *, protected_pages: set[int] | None = None) -> int:
        if not self._vmm_hybrid_active or count <= 0:
            return 0
        prot = {self._to_vmm_chunk_id(p) for p in (protected_pages or ())}
        victims: list[tuple[int, int]] = []
        for vslot in range(len(self._vram_slot_owner) - 1, -1, -1):
            c = self._vram_slot_owner[vslot]
            if c >= 0 and c not in prot:
                victims.append((vslot, c))
                if len(victims) >= count:
                    break
        if not victims:
            return 0
        ext = load_zip_kv_ext()
        src_t = torch.tensor([v[0] for v in victims], dtype=torch.int32, device=self._device)
        dst_t = torch.tensor([v[1] for v in victims], dtype=torch.int32, device=self._device)
        ext.zipkv4_migrate_vram_pages(
            self.k_zip_pool, self.v_zip_pool,
            self.host_k_zip_pool, self.host_v_zip_pool,
            src_t, dst_t, self._vmm_blks_per_page,
        )
        updates: list[tuple[int, int]] = []
        for vslot, c in victims:
            self._vram_slot_owner[vslot] = -1
            self._page_vram_slot_cpu[c] = -1
            heapq.heappush(self._vram_free_slots, vslot)
            self._vram_used_count = max(0, self._vram_used_count - 1)
            self._host_used_pages.add(c)
            updates.append((c, -1))
        self._sync_page_vram_slots_gpu(updates)
        return len(victims)

    def shrink_vram_to_pages(self, target_pages: int, *, protected_pages: set[int] | None = None) -> int:
        if not self._vmm_hybrid_active or self._vmm_pool is None:
            return 0
        slab_bytes = int(self._vmm_pool.slab_bytes)
        new_s = max(1, math.ceil((max(1, int(target_pages)) * self._vmm_page_bytes) / slab_bytes))
        old_s = self._vmm_mapped_slabs_per_layer
        if new_s >= old_s:
            return 0
        old_cap = self.vram_kv_capacity_pages
        new_cap = (new_s * slab_bytes) // self._vmm_page_bytes
        if new_cap >= old_cap:
            return 0

        prot = {self._to_vmm_chunk_id(p) for p in (protected_pages or ())}
        tail_hot: list[tuple[int, int]] = []
        tail_cold: list[tuple[int, int]] = []
        for vslot in range(new_cap, old_cap):
            c = self._vram_slot_owner[vslot]
            if c < 0:
                continue
            if c in prot:
                tail_hot.append((vslot, c))
            else:
                tail_cold.append((vslot, c))

        low_free: list[int] = [s for s in range(new_cap) if self._vram_slot_owner[s] < 0]
        demote_list: list[tuple[int, int]] = list(tail_cold)
        if len(tail_hot) > len(low_free):
            for s in range(new_cap - 1, -1, -1):
                c = self._vram_slot_owner[s]
                if c >= 0 and c not in prot:
                    demote_list.append((s, c))
                    low_free.append(s)
                    if len(low_free) >= len(tail_hot):
                        break

        compact_pairs: list[tuple[int, int, int]] = []
        low_free.sort()
        for idx, (src_vs, c) in enumerate(tail_hot):
            if idx < len(low_free):
                compact_pairs.append((src_vs, low_free[idx], c))
            else:
                demote_list.append((src_vs, c))

        ext = load_zip_kv_ext()
        updates: list[tuple[int, int]] = []
        if demote_list:
            src_d = torch.tensor([v[0] for v in demote_list], dtype=torch.int32, device=self._device)
            dst_d = torch.tensor([v[1] for v in demote_list], dtype=torch.int32, device=self._device)
            ext.zipkv4_migrate_vram_pages(
                self.k_zip_pool, self.v_zip_pool,
                self.host_k_zip_pool, self.host_v_zip_pool,
                src_d, dst_d, self._vmm_blks_per_page,
            )
            for vslot, c in demote_list:
                self._vram_slot_owner[vslot] = -1
                self._page_vram_slot_cpu[c] = -1
                self._vram_used_count = max(0, self._vram_used_count - 1)
                self._host_used_pages.add(c)
                updates.append((c, -1))
        if compact_pairs:
            src_c = torch.tensor([c[0] for c in compact_pairs], dtype=torch.int32, device=self._device)
            dst_c = torch.tensor([c[1] for c in compact_pairs], dtype=torch.int32, device=self._device)
            ext.zipkv4_migrate_vram_pages(
                self.k_zip_pool, self.v_zip_pool,
                self.k_zip_pool, self.v_zip_pool,
                src_c, dst_c, self._vmm_blks_per_page,
            )
            for src_vs, dst_vs, c in compact_pairs:
                self._vram_slot_owner[src_vs] = -1
                self._vram_slot_owner[dst_vs] = c
                self._page_vram_slot_cpu[c] = dst_vs
                updates.append((c, dst_vs))
        if updates:
            self._sync_page_vram_slots_gpu(updates)

        torch.cuda.synchronize(self._device)
        L = self._num_storage_layers
        self._vmm_pool.unmap_strided_layers("kv.k_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_pool.unmap_strided_layers("kv.v_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_mapped_slabs_per_layer = new_s
        self._vram_slot_owner = self._vram_slot_owner[:new_cap]
        self._vram_free_slots = [s for s, owner in enumerate(self._vram_slot_owner) if owner < 0]
        heapq.heapify(self._vram_free_slots)
        return old_cap - new_cap


@dataclass
class ZipGQACaptureData(BaseCaptureData):
    req_slots: torch.Tensor = None  # type: ignore[assignment]


@dataclass
class ZipGQAMetadata(BaseAttnMetadata):
    cu_seqlens_q_gpu: torch.Tensor
    seq_lens_gpu: torch.Tensor
    req_slots_gpu: torch.Tensor
    seqlens_q_list: list[int]
    seqlens_k_list: list[int]
    cached_lens_list: list[int]
    table_idxs_list: list[int]
    is_decode: bool
    rows_per_req: int

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class ZipGQAAttnBackend(BaseAttnBackend):
    """CUDA-Graph-capturable Lossless ZipKV4 Dense GQA Attention Backend."""

    _supports_verify_cuda_graph: bool = True

    def __init__(self, config: ModelConfig) -> None:
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        self.config = config
        self.kvcache: ZipMHAKVCache = get_global_ctx().kv_cache  # type: ignore[assignment]
        self.device = self.kvcache.device
        tp_size = get_tp_info().size
        self.qo_head_local = div_even(config.num_qo_heads, tp_size)
        self.kv_head_local = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        self.head_dim = config.head_dim
        self._ext = load_zip_kv_ext()

        # Compact FlashInfer workspace strictly for Tensor-Core chunked prefill
        self.float_workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer, kv_layout="NHD", backend="fa2"
        )
        self.last_event = torch.cuda.Event()
        self.last_event.record()

        # Reusable split-KV decode scratch (sized lazily up to max batch)
        self._partial_out: torch.Tensor | None = None
        self._partial_lse: torch.Tensor | None = None

        # Reusable 1-layer prefill linear BF16 scratch (freed after prefill!)
        self._lin_k: torch.Tensor | None = None
        self._lin_v: torch.Tensor | None = None

        # Layer-First single-layer transient BF16 KV state
        self._lf_active_dense: int = -1
        self._lf_k: torch.Tensor | None = None
        self._lf_v: torch.Tensor | None = None

        # Speculative verify static rollback & staging buffers (pre-allocated in init_capture_graph)
        self._vsnap_tk: torch.Tensor | None = None
        self._vsnap_tv: torch.Tensor | None = None
        self._vsnap_tl: torch.Tensor | None = None
        self._vsnap_ov_cnt: torch.Tensor | None = None
        self._vsave_k: torch.Tensor | None = None
        self._vsave_v: torch.Tensor | None = None
        self._vsave_loc: torch.Tensor | None = None
        self._verify_out: torch.Tensor | None = None
        self._verify_out_r: torch.Tensor | None = None
        self._v_kr: torch.Tensor | None = None
        self._v_vr: torch.Tensor | None = None
        self._v_lr: torch.Tensor | None = None
        self._v_qr: torch.Tensor | None = None
        self._v_slen_r: torch.Tensor | None = None
        self._v_rslots_i64: torch.Tensor | None = None
        self._v_commit_rslot_t: torch.Tensor | None = None
        self._v_cap_b: int = 0
        self._v_cap_k: int = 0
        self._last_verify_K: int = 0
        self._last_verify_rslots: list[int] = []

        # CUDA Graph state
        self.capture: ZipGQACaptureData | None = None
        self._cu_seqlens_q_by_rpr: dict[int, torch.Tensor] = {}
        self.capture_bs: List[int] = []
        self.max_graph_bs: int = 0
        self.capture_rows_per_req: int = 1

    def _ensure_verify_buffers(self, B: int, K: int) -> None:
        kv = self.kvcache
        L_tot = kv._num_storage_layers
        nkv = self.kv_head_local
        if (
            self._vsnap_tk is not None
            and self._vsnap_tk.shape[0] == L_tot
            and self._v_cap_b >= B
            and self._v_cap_k >= K
        ):
            return
        b_cap = max(int(B), self._v_cap_b, 4)
        k_cap = max(int(K), self._v_cap_k, 4)
        dev = self.device
        self._v_cap_b = b_cap
        self._v_cap_k = k_cap
        self._vsnap_tk = torch.empty((L_tot, b_cap, 4, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._vsnap_tv = torch.empty((L_tot, b_cap, 4, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._vsnap_tl = torch.empty((L_tot, b_cap), dtype=torch.int32, device=dev)
        self._vsnap_ov_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._vsave_k = torch.empty((L_tot, b_cap, k_cap, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._vsave_v = torch.empty((L_tot, b_cap, k_cap, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._vsave_loc = torch.empty((L_tot, b_cap, k_cap), dtype=torch.int32, device=dev)
        self._verify_out = torch.empty((b_cap * k_cap, self.qo_head_local, self.head_dim), dtype=torch.bfloat16, device=dev)
        self._verify_out_r = torch.empty((b_cap, self.qo_head_local, self.head_dim), dtype=torch.bfloat16, device=dev)
        self._v_kr = torch.empty((b_cap, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._v_vr = torch.empty((b_cap, nkv, 256), dtype=torch.bfloat16, device=dev)
        self._v_lr = torch.empty((b_cap,), dtype=torch.int32, device=dev)
        self._v_qr = torch.empty((b_cap, self.qo_head_local, self.head_dim), dtype=torch.bfloat16, device=dev)
        self._v_slen_r = torch.empty((b_cap,), dtype=torch.int32, device=dev)
        self._v_rslots_i64 = torch.empty((b_cap,), dtype=torch.int64, device=dev)
        self._v_commit_rslot_t = torch.zeros((1,), dtype=torch.int32, device=dev)

    def _ensure_split_scratch(self, B: int, nsplits: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_o = B * nsplits * self.qo_head_local * self.head_dim
        need_l = B * nsplits * self.qo_head_local
        if self._partial_out is None or self._partial_out.numel() < need_o:
            self._partial_out = torch.empty(need_o, dtype=torch.float32, device=self.device)
            self._partial_lse = torch.empty(need_l, dtype=torch.float32, device=self.device)
        pout = self._partial_out[:need_o].view(B, nsplits, self.qo_head_local, self.head_dim)
        plse = self._partial_lse[:need_l].view(B, nsplits, self.qo_head_local)
        return pout, plse

    def _splits_for_bs(self, B: int) -> int:
        # Target >= 128 CTAs across (2 KV heads * nsplits * B) without excess merge cost
        if B >= 8:
            return 16
        if B >= 4:
            return 32
        return 64

    def begin_layer_first_gqa(self, layer_id: int, total_tokens: int) -> None:
        dense = self.kvcache.dense_slot(layer_id)
        self._lf_active_dense = dense
        nkv = self.kv_head_local
        if self._lf_k is None or self._lf_k.shape[0] < total_tokens:
            self._lf_k = None
            self._lf_v = None
            torch.cuda.empty_cache()
            self._lf_k = torch.empty((total_tokens, 1, nkv, 256), dtype=torch.bfloat16, device=self.device)
            self._lf_v = torch.empty((total_tokens, 1, nkv, 256), dtype=torch.bfloat16, device=self.device)

    def end_layer_first_gqa(self, layer_id: int) -> None:
        del layer_id
        self._lf_active_dense = -1
        if not torch.cuda.is_current_stream_capturing():
            self.kvcache.check_overflow_bounds()

    def free_layer_first_gqa(self) -> None:
        self._lf_active_dense = -1
        self._lf_k = None
        self._lf_v = None
        self._lin_k = None
        self._lin_v = None
        gc.collect()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    def _encode_scattered_or_unaligned(
        self,
        dense: int,
        rslot: int,
        loc_ri: torch.Tensor,
        k_ri: torch.Tensor,
        v_ri: torch.Tensor,
        *,
        is_final_for_req: bool,
    ) -> None:
        """Encode arbitrary (possibly scattered or unaligned) locations by coalescing maximal
        4-token-aligned contiguous spans into `_encode_contiguous_span` and appending only short
        misaligned/scattered runs via `zipkv4_append_decode_batched`."""
        ql = int(loc_ri.numel())
        if ql == 0:
            return
        locs_cpu = loc_ri.to("cpu").tolist()
        ext = load_zip_kv_ext()
        kv = self.kvcache
        rslot_t = torch.tensor([rslot], dtype=torch.int32, device=self.device)
        i = 0
        while i < ql:
            # Find maximal contiguous run starting at i
            run_end = i + 1
            while run_end < ql and locs_cpu[run_end] == locs_cpu[run_end - 1] + 1:
                run_end += 1
            run_len = run_end - i
            sloc = int(locs_cpu[i])
            if sloc % 4 == 0 and run_len >= 4:
                aligned_len = (run_len // 4) * 4
                is_fin_span = is_final_for_req and (i + aligned_len == ql)
                self._encode_contiguous_span(
                    dense, rslot, sloc, k_ri[i : i + aligned_len], v_ri[i : i + aligned_len], is_final_for_req=is_fin_span
                )
                i += aligned_len
                continue
            # Append individual misaligned/scattered tokens until next 4-aligned contiguous run
            step_end = i + 1
            while step_end < run_end and (int(locs_cpu[step_end]) % 4 != 0 or (run_end - step_end) < 4):
                step_end += 1
            hk, hv, pvs, shift = kv.hybrid_args(dense)
            for j in range(i, step_end):
                ext.zipkv4_append_decode_batched(
                    k_ri[j : j + 1], v_ri[j : j + 1],
                    loc_ri[j : j + 1], rslot_t,
                    kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                    hk, hv, pvs, shift,
                )
            i = step_end

    def _encode_contiguous_span(
        self, dense: int, rslot: int, start_loc: int, k_3d: torch.Tensor, v_3d: torch.Tensor, is_final_for_req: bool
    ) -> None:
        """Encode a 4-token-aligned contiguous chunk [T, nkv, 256] into ZipMHAKVCache."""
        kv = self.kvcache
        ext = self._ext
        nkv = self.kv_head_local
        T = int(k_3d.shape[0])
        assert start_loc % 4 == 0, f"ZipKV-GQA prefill expects 4-token aligned start_loc, got {start_loc}"
        n_full = T // 4
        rem = T - n_full * 4
        start_blk = start_loc // 4
        hk, hv, pvs, shift = kv.hybrid_args(dense)
        if n_full > 0:
            kb = k_3d[: n_full * 4].view(n_full, 4, nkv, 256).transpose(1, 2).contiguous().view(n_full * nkv, 1024)
            vb = v_3d[: n_full * 4].view(n_full, 4, nkv, 256).transpose(1, 2).contiguous().view(n_full * nkv, 1024)
            if kv.tier in ("host_zip", "vmm_hybrid"):
                if kv._stage_k_zip is None or kv._stage_k_zip.shape[0] < n_full * nkv:
                    kv._stage_k_zip = torch.empty((n_full * nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                    kv._stage_v_zip = torch.empty((n_full * nkv, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                sk = kv._stage_k_zip[: n_full * nkv]
                sv = kv._stage_v_zip[: n_full * nkv]
                ext.zipkv4_encode(kb, sk, kv.k_ov_buf[dense], kv.k_ov_cnt[dense])
                ext.zipkv4_encode(vb, sv, kv.v_ov_buf[dense], kv.v_ov_cnt[dense])
                sk_v = sk.view(n_full, nkv, ZIPKV4_STRIDE)
                sv_v = sv.view(n_full, nkv, ZIPKV4_STRIDE)
                if kv._vmm_hybrid_active:
                    dst_blks = torch.arange(start_blk, start_blk + n_full, dtype=torch.int32, device=self.device)
                    ext.zipkv4_scatter_pages_hybrid(
                        sk_v, sv_v, dst_blks,
                        kv.k_zip_pool[dense], kv.v_zip_pool[dense], hk, hv, pvs, shift,
                    )
                else:
                    kv.k_zip_pool[dense, start_blk : start_blk + n_full].copy_(sk_v, non_blocking=True)
                    kv.v_zip_pool[dense, start_blk : start_blk + n_full].copy_(sv_v, non_blocking=True)
            else:
                ext.zipkv4_encode(
                    kb, kv.k_zip_pool[dense, start_blk : start_blk + n_full].view(n_full * nkv, ZIPKV4_STRIDE),
                    kv.k_ov_buf[dense], kv.k_ov_cnt[dense],
                )
                ext.zipkv4_encode(
                    vb, kv.v_zip_pool[dense, start_blk : start_blk + n_full].view(n_full * nkv, ZIPKV4_STRIDE),
                    kv.v_ov_buf[dense], kv.v_ov_cnt[dense],
                )
        if is_final_for_req:
            if rem > 0:
                kv.tail_k[dense, rslot, :rem].copy_(k_3d[n_full * 4 :])
                kv.tail_v[dense, rslot, :rem].copy_(v_3d[n_full * 4 :])
                kv.tail_len[dense, rslot].fill_(rem)
            else:
                kv.tail_len[dense, rslot].zero_()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        if attn_spec is not None:
            raise ValueError("ZipGQAAttnBackend does not use per-call AttentionSpec.")
        md = batch.attn_metadata
        assert isinstance(md, ZipGQAMetadata)
        kv = self.kvcache
        ext = self._ext
        nkv = self.kv_head_local
        dense = kv.dense_slot(layer_id)
        hk, hv, pvs, shift = kv.hybrid_args(dense)
        page_table = get_global_ctx().page_table

        # --- Fast Path 1: Batched / Single-Token Decode (Eager & CUDA Graph!) ---
        if md.is_decode and md.rows_per_req == 1:
            B = int(q.shape[0])
            q_3d = q.view(B, self.qo_head_local, self.head_dim)
            k_3d = k.view(B, nkv, 256).contiguous()
            v_3d = v.view(B, nkv, 256).contiguous()
            ext.zipkv4_append_decode_batched(
                k_3d, v_3d, batch.out_loc[:B], md.req_slots_gpu[:B],
                kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                hk, hv, pvs, shift,
            )
            nsplits = self._splits_for_bs(B)
            pout, plse = self._ensure_split_scratch(B, nsplits)
            out = torch.empty((B, self.qo_head_local, self.head_dim), dtype=q.dtype, device=self.device)
            ext.zip_gqa_paged_decode_batched(
                q_3d, page_table, md.req_slots_gpu[:B], md.seq_lens_gpu[:B],
                kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                kv.tail_k[dense], kv.tail_v[dense],
                pout, plse, out, nsplits,
                hk, hv, pvs, shift,
            )
            return out if q.dim() == 3 else out.view(B, -1)

        # --- Fast Path 2: Speculative Multi-Row Verify (rows_per_req = K > 1, 100% CUDA-Graph safe!) ---
        if (md.is_decode and md.rows_per_req > 1) or getattr(batch, "phase", None) == "verify":
            K = md.rows_per_req if md.rows_per_req > 1 else int(q.shape[0])
            B = int(q.shape[0]) // K
            self._ensure_verify_buffers(B, K)
            if dense == 0:
                self._vsnap_ov_cnt.copy_(kv._shared_ov_cnt)
            if not torch.cuda.is_current_stream_capturing():
                self._last_verify_K = K
                self._last_verify_rslots = list(md.table_idxs_list[:B])
            q_4d = q.view(B, K, self.qo_head_local, self.head_dim)
            k_4d = k.view(B, K, nkv, 256)
            v_4d = v.view(B, K, nkv, 256)
            locs_2d = batch.out_loc[: B * K].view(B, K)
            rslots = md.req_slots_gpu[:B]

            # Batched device-side pre-verify snapshot (0 dynamic allocs, 0 Python loops!)
            rslots_i64 = self._v_rslots_i64[:B]
            rslots_i64.copy_(rslots)
            torch.index_select(kv.tail_k[dense], 0, rslots_i64, out=self._vsnap_tk[dense, :B])
            torch.index_select(kv.tail_v[dense], 0, rslots_i64, out=self._vsnap_tv[dense, :B])
            torch.index_select(kv.tail_len[dense], 0, rslots_i64, out=self._vsnap_tl[dense, :B])
            self._vsave_k[dense, :B, :K].copy_(k_4d)
            self._vsave_v[dense, :B, :K].copy_(v_4d)
            self._vsave_loc[dense, :B, :K].copy_(locs_2d)

            nsplits = self._splits_for_bs(B)
            pout, plse = self._ensure_split_scratch(B, nsplits)
            out_4d = self._verify_out[: B * K].view(B, K, self.qo_head_local, self.head_dim)
            out_r = self._verify_out_r[:B]
            kr = self._v_kr[:B]
            vr = self._v_vr[:B]
            lr = self._v_lr[:B]
            qr = self._v_qr[:B]
            slen_r = self._v_slen_r[:B]
            for r in range(K):
                kr.copy_(k_4d[:, r])
                vr.copy_(v_4d[:, r])
                lr.copy_(locs_2d[:, r])
                qr.copy_(q_4d[:, r])
                torch.sub(md.seq_lens_gpu[:B], K - 1 - r, out=slen_r)
                ext.zipkv4_append_decode_batched(
                    kr, vr, lr, rslots,
                    kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                    hk, hv, pvs, shift,
                )
                ext.zip_gqa_paged_decode_batched(
                    qr, page_table, rslots, slen_r,
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.tail_k[dense], kv.tail_v[dense],
                    pout, plse, out_r, nsplits,
                    hk, hv, pvs, shift,
                )
                out_4d[:, r].copy_(out_r)
            return out_4d.view(B * K, self.qo_head_local, self.head_dim) if q.dim() == 3 else out_4d.view(B * K, -1)

        # --- Fast Path 3: Layer-First & Chunked Prefill via FlashInfer Tensor-Core FA2 ---
        T = int(q.shape[0])
        k_3d = k.view(T, nkv, 256).contiguous()
        v_3d = v.view(T, nkv, 256).contiguous()
        q_3d = q.view(T, self.qo_head_local, self.head_dim)
        B_pf = len(md.seqlens_q_list)

        if self._lf_active_dense == dense and self._lf_k is not None and self._lf_v is not None and B_pf == 1:
            rslot = md.table_idxs_list[0]
            c0 = md.cached_lens_list[0]
            c1 = md.seqlens_k_list[0]
            start_loc = int(batch.out_loc[0].item())
            # Store directly into transient 1-layer BF16 slab and encode chunk into ZipMHAKVCache
            self._lf_k[c0:c1, 0].copy_(k_3d)
            self._lf_v[c0:c1, 0].copy_(v_3d)
            is_last_chunk = (c1 >= int(batch.reqs[0].prompt_len))
            ov_prev = (
                kv._shared_ov_cnt.clone()
                if (not torch.cuda.is_current_stream_capturing() and getattr(kv, "_shared_ov_cnt", None) is not None)
                else None
            )
            self._encode_contiguous_span(dense, rslot, start_loc, k_3d, v_3d, is_final_for_req=is_last_chunk)
            if ov_prev is not None:
                used = int(kv._shared_ov_cnt.item())
                if used > int(kv._global_max_ov):
                    try:
                        kv.expand_overflow_pools(need_slots=used)
                    except Exception as exc:
                        kv._shared_ov_cnt.copy_(ov_prev)
                        raise KVOverflowError(
                            f"ZipMHAKVCache overflow slab expansion failed during layer-first prefill "
                            f"(used={used} > cap={kv._global_max_ov}): {exc}"
                        ) from exc
                    kv._shared_ov_cnt.copy_(ov_prev)
                    self._encode_contiguous_span(dense, rslot, start_loc, k_3d, v_3d, is_final_for_req=is_last_chunk)
                kv.check_overflow_bounds()
            CPU_I32 = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
            qo_ind = torch.tensor([0, c1 - c0], **CPU_I32)
            kv_ind = torch.tensor([0, c1], **CPU_I32)
            inds = torch.arange(c1, dtype=torch.int32, device=self.device)
            ones = torch.ones((1,), **CPU_I32)
            sl_cpu = torch.tensor([c1], **CPU_I32)
            self.last_event.synchronize()
            self.prefill_wrapper.plan(
                qo_indptr=qo_ind, paged_kv_indptr=kv_ind, paged_kv_indices=inds,
                paged_kv_last_page_len=ones, num_qo_heads=self.qo_head_local,
                num_kv_heads=self.kv_head_local, head_dim_qk=self.head_dim,
                page_size=1, pos_encoding_mode="NONE", seq_lens=sl_cpu,
                q_data_type=q.dtype, kv_data_type=q.dtype, non_blocking=True, causal=True,
            )
            self.last_event.record()
            out = self.prefill_wrapper.run(q=q_3d, paged_kv_cache=(self._lf_k[:c1], self._lf_v[:c1]))
            return out if q.dim() == 3 else out.view(T, -1)

        # General single/multi-request prefill (chunk 0 no-prefix fast path or prefix-decode path)
        if not torch.cuda.is_current_stream_capturing() and dense == 0:
            kv.ensure_overflow_headroom(max(256, T // 2 + 64))
        all_fresh = all(cl == 0 for cl in md.cached_lens_list)
        if all_fresh:
            q_off = 0
            for ri in range(B_pf):
                ql = md.seqlens_q_list[ri]
                rslot = md.table_idxs_list[ri]
                loc_ri = batch.out_loc[q_off : q_off + ql]
                sloc = int(loc_ri[0].item())
                is_contig = (ql <= 1) or bool(((loc_ri[1:] - loc_ri[:-1]) == 1).all().item())
                is_fin = (md.seqlens_k_list[ri] >= int(batch.padded_reqs[ri].prompt_len))
                if is_contig and sloc % 4 == 0:
                    self._encode_contiguous_span(dense, rslot, sloc, k_3d[q_off : q_off + ql], v_3d[q_off : q_off + ql], is_final_for_req=is_fin)
                else:
                    self._encode_scattered_or_unaligned(dense, rslot, loc_ri, k_3d[q_off : q_off + ql], v_3d[q_off : q_off + ql], is_final_for_req=is_fin)
                q_off += ql
            if not torch.cuda.is_current_stream_capturing() and dense == kv._num_storage_layers - 1:
                kv.check_overflow_bounds()
            CPU_I32 = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
            qo_ind = torch.tensor([0] + md.seqlens_q_list, **CPU_I32).cumsum_(0)
            inds = torch.arange(T, dtype=torch.int32, device=self.device)
            ones = torch.ones((B_pf,), **CPU_I32)
            sl_cpu = torch.tensor(md.seqlens_k_list, **CPU_I32)
            self.last_event.synchronize()
            self.prefill_wrapper.plan(
                qo_indptr=qo_ind, paged_kv_indptr=qo_ind, paged_kv_indices=inds,
                paged_kv_last_page_len=ones, num_qo_heads=self.qo_head_local,
                num_kv_heads=self.kv_head_local, head_dim_qk=self.head_dim,
                page_size=1, pos_encoding_mode="NONE", seq_lens=sl_cpu,
                q_data_type=q.dtype, kv_data_type=q.dtype, non_blocking=True, causal=True,
            )
            self.last_event.record()
            out = self.prefill_wrapper.run(
                q=q_3d, paged_kv_cache=(k_3d.view(T, 1, nkv, 256), v_3d.view(T, 1, nkv, 256))
            )
            return out if q.dim() == 3 else out.view(T, -1)

        tot_k = sum(md.seqlens_k_list)
        if self._lin_k is None or self._lin_k.shape[0] < tot_k:
            self._lin_k = None
            self._lin_v = None
            self._lin_k = torch.empty((tot_k, 1, nkv, 256), dtype=torch.bfloat16, device=self.device)
            self._lin_v = torch.empty((tot_k, 1, nkv, 256), dtype=torch.bfloat16, device=self.device)

        q_off = 0
        k_off = 0
        for ri in range(B_pf):
            ql = md.seqlens_q_list[ri]
            kl = md.seqlens_k_list[ri]
            cl = md.cached_lens_list[ri]
            rslot = md.table_idxs_list[ri]
            if cl > 0:
                ext.zipkv4_decode_req_linear(
                    page_table[rslot], cl,
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.tail_k[dense, rslot], kv.tail_v[dense, rslot],
                    self._lin_k[k_off : k_off + cl, 0], self._lin_v[k_off : k_off + cl, 0],
                    hk, hv, pvs, shift,
                )
            self._lin_k[k_off + cl : k_off + kl, 0].copy_(k_3d[q_off : q_off + ql])
            self._lin_v[k_off + cl : k_off + kl, 0].copy_(v_3d[q_off : q_off + ql])
            loc_ri = batch.out_loc[q_off : q_off + ql]
            sloc = int(loc_ri[0].item())
            is_contig = (ql <= 1) or bool(((loc_ri[1:] - loc_ri[:-1]) == 1).all().item())
            is_fin = (kl >= int(batch.padded_reqs[ri].prompt_len))
            if is_contig and sloc % 4 == 0:
                self._encode_contiguous_span(dense, rslot, sloc, k_3d[q_off : q_off + ql], v_3d[q_off : q_off + ql], is_final_for_req=is_fin)
            else:
                self._encode_scattered_or_unaligned(dense, rslot, loc_ri, k_3d[q_off : q_off + ql], v_3d[q_off : q_off + ql], is_final_for_req=is_fin)
            q_off += ql
            k_off += kl

        if not torch.cuda.is_current_stream_capturing() and dense == kv._num_storage_layers - 1:
            kv.check_overflow_bounds()

        CPU_I32 = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
        qo_ind = torch.tensor([0] + md.seqlens_q_list, **CPU_I32).cumsum_(0)
        kv_ind = torch.tensor([0] + md.seqlens_k_list, **CPU_I32).cumsum_(0)
        inds = torch.arange(tot_k, dtype=torch.int32, device=self.device)
        ones = torch.ones((B_pf,), **CPU_I32)
        sl_cpu = torch.tensor(md.seqlens_k_list, **CPU_I32)
        self.last_event.synchronize()
        self.prefill_wrapper.plan(
            qo_indptr=qo_ind, paged_kv_indptr=kv_ind, paged_kv_indices=inds,
            paged_kv_last_page_len=ones, num_qo_heads=self.qo_head_local,
            num_kv_heads=self.kv_head_local, head_dim_qk=self.head_dim,
            page_size=1, pos_encoding_mode="NONE", seq_lens=sl_cpu,
            q_data_type=q.dtype, kv_data_type=q.dtype, non_blocking=True, causal=True,
        )
        self.last_event.record()
        out = self.prefill_wrapper.run(q=q_3d, paged_kv_cache=(self._lin_k[:tot_k], self._lin_v[:tot_k]))
        if all(md.seqlens_k_list[i] >= int(batch.padded_reqs[i].prompt_len) for i in range(B_pf)):
            # Prefill finished -> check overflow guard & release transient 1-layer scratch!
            if not torch.cuda.is_current_stream_capturing() and dense == kv._num_storage_layers - 1:
                kv.check_overflow_bounds()
            self._lin_k = None
            self._lin_v = None
        return out if q.dim() == 3 else out.view(T, -1)

    def commit_verify(self, reqs, counts) -> None:
        K = self._last_verify_K
        if K <= 0 or not counts:
            return
        self._last_verify_K = 0
        snap_rslots = list(self._last_verify_rslots) if self._last_verify_rslots else [int(r.table_idx) for r in reqs]
        self._last_verify_rslots = []
        if len(counts) == len(snap_rslots) and all(int(c) >= K for c in counts):
            if not torch.cuda.is_current_stream_capturing():
                self.kvcache.check_overflow_bounds()
            return
        kv = self.kvcache
        ext = self._ext
        L_tot = kv._num_storage_layers
        # Rewind shared overflow slab counter and restore ALL snapshotted slots (incl. padded dummies)
        if getattr(self, "_vsnap_ov_cnt", None) is not None and not getattr(self, "_skip_ov_rewind", False):
            kv._shared_ov_cnt.copy_(self._vsnap_ov_cnt)
        for dense in range(L_tot):
            for bi, snap_rs in enumerate(snap_rslots):
                kv.tail_k[dense, snap_rs].copy_(self._vsnap_tk[dense, bi])
                kv.tail_v[dense, snap_rs].copy_(self._vsnap_tv[dense, bi])
                kv.tail_len[dense, snap_rs : snap_rs + 1].copy_(self._vsnap_tl[dense, bi : bi + 1])
        rslot_t = self._v_commit_rslot_t
        if rslot_t is None:
            rslot_t = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self._v_commit_rslot_t = rslot_t
        for bi, (req, cnt) in enumerate(zip(reqs, counts)):
            n = max(0, min(int(cnt), K))
            rslot = int(req.table_idx)
            rslot_t.fill_(rslot)
            for dense in range(L_tot):
                hk_d, hv_d, pvs_d, shift_d = kv.hybrid_args(dense)
                for r in range(n):
                    ext.zipkv4_append_decode_batched(
                        self._vsave_k[dense, bi, r : r + 1],
                        self._vsave_v[dense, bi, r : r + 1],
                        self._vsave_loc[dense, bi, r : r + 1],
                        rslot_t,
                        kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                        kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                        kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                        kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                        hk_d, hv_d, pvs_d, shift_d,
                    )
        if not torch.cuda.is_current_stream_capturing():
            kv.check_overflow_bounds()

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        bs = len(reqs)
        seqlens_q = [int(r.extend_len) for r in reqs]
        seqlens_k = [int(r.device_len) for r in reqs]
        cached_lens = [int(r.cached_len) for r in reqs]
        table_idxs = [int(r.table_idx) for r in reqs]
        rpr = int(getattr(batch, "rows_per_req", None) or 1)
        is_dec = bool(batch.is_decode) or (not batch.is_prefill and max(seqlens_q) == rpr)

        cu_q_gpu = torch.tensor([0] + seqlens_q, dtype=torch.int32, device=self.device).cumsum_(0)
        sl_gpu = torch.tensor(seqlens_k, dtype=torch.int32, device=self.device)
        if getattr(batch, "active_table_idx", None) is not None and batch.active_table_idx.numel() >= bs:
            rs_gpu = batch.active_table_idx[:bs].to(torch.int32).contiguous()
        else:
            rs_gpu = torch.tensor(table_idxs, dtype=torch.int32, device=self.device)

        batch.attn_metadata = ZipGQAMetadata(
            cu_seqlens_q_gpu=cu_q_gpu,
            seq_lens_gpu=sl_gpu,
            req_slots_gpu=rs_gpu,
            seqlens_q_list=seqlens_q,
            seqlens_k_list=seqlens_k,
            cached_lens_list=cached_lens,
            table_idxs_list=table_idxs,
            is_decode=is_dec,
            rows_per_req=rpr,
        )

    def reset_capture(self) -> None:
        super().reset_capture()
        self._cu_seqlens_q_by_rpr = {}
        self.capture_bs = []
        self.max_graph_bs = 0

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        max_bs = max(bs_list)
        rpr = max(1, int(rows_per_req))
        if self.capture is None or max_bs > self.max_graph_bs:
            eff_max_bs = max(max_bs, self.max_graph_bs)
            cap = ZipGQACaptureData.create(eff_max_bs, max_seq_len, self.device, rows_per_req=rpr)
            cap.req_slots = torch.zeros(eff_max_bs, dtype=torch.int32, device=self.device)
            self.capture = cap
            self.max_graph_bs = eff_max_bs
        if rpr not in self._cu_seqlens_q_by_rpr or self._cu_seqlens_q_by_rpr[rpr].numel() < self.max_graph_bs + 1:
            self._cu_seqlens_q_by_rpr[rpr] = torch.arange(
                0, (self.max_graph_bs + 1) * rpr, rpr, dtype=torch.int32, device=self.device
            )
        self.capture_bs = sorted(set(self.capture_bs) | set(bs_list))
        self.capture_rows_per_req = rpr
        # Pre-allocate split & verify static scratch so graph capture allocates zero workspace lazily
        self._ensure_split_scratch(self.max_graph_bs, self._splits_for_bs(1))
        if rpr > 1:
            self._ensure_verify_buffers(self.max_graph_bs, rpr)

    def prepare_for_capture(self, batch: Batch) -> None:
        bs = batch.size
        assert self.capture is not None and bs in self.capture_bs
        rpr = int(getattr(batch, "rows_per_req", None) or self.capture_rows_per_req)
        dummy_rslot = int(batch.padded_reqs[0].table_idx) if getattr(batch, "padded_reqs", None) else 0
        self.capture.seq_lens[:bs].fill_(max(rpr, 4))
        self.capture.req_slots[:bs].fill_(dummy_rslot)
        cu_q = self._cu_seqlens_q_by_rpr.get(rpr, self.capture.cu_seqlens_q)[: bs + 1]
        batch.attn_metadata = ZipGQAMetadata(
            cu_seqlens_q_gpu=cu_q,
            seq_lens_gpu=self.capture.seq_lens[:bs],
            req_slots_gpu=self.capture.req_slots[:bs],
            seqlens_q_list=[rpr] * bs,
            seqlens_k_list=[max(rpr, 4)] * bs,
            cached_lens_list=[max(rpr, 4) - rpr] * bs,
            table_idxs_list=[dummy_rslot] * bs,
            is_decode=True,
            rows_per_req=rpr,
        )

    def prepare_for_replay(self, batch: Batch) -> None:
        assert self.capture is not None
        md = batch.attn_metadata
        bs = batch.padded_size
        assert isinstance(md, ZipGQAMetadata) and bs in self.capture_bs
        rpr = int(getattr(batch, "rows_per_req", None) or md.rows_per_req or 1)
        self.capture.seq_lens[:bs].copy_(md.seq_lens_gpu[:bs])
        self.capture.req_slots[:bs].copy_(md.req_slots_gpu[:bs])
        cu_q = self._cu_seqlens_q_by_rpr.get(rpr, self.capture.cu_seqlens_q)[: bs + 1]
        md.cu_seqlens_q_gpu = cu_q
        md.seq_lens_gpu = self.capture.seq_lens[:bs]
        md.req_slots_gpu = self.capture.req_slots[:bs]
        if getattr(batch, "phase", None) == "verify" or rpr > 1:
            self._last_verify_K = rpr
            self._last_verify_rslots = [int(r.table_idx) for r in batch.padded_reqs[:bs]]
