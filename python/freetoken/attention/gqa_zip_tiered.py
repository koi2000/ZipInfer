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
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Sequence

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
    return os.getenv("FREETOKEN_Q36_ZIP_KV", "").strip().lower()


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
) -> str:
    m = zip_gqa_kv_mode()
    if m == "host_zip":
        return "host_zip"
    if m == "vram_zip":
        return "vram_zip"
    env_thresh = os.getenv("FREETOKEN_Q36_ZIP_KV_HOST_THRESH", "").strip()
    if env_thresh:
        return "host_zip" if num_tokens > int(env_thresh) else "vram_zip"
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
        assert local_kv_heads == 2 and head_dim == 256 and dtype == torch.bfloat16, (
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
        self._alloc(num_pages * page_size, planned_tier=self._planned_tier)

    def _alloc(self, total_tokens: int, *, planned_tier: str | None = None) -> None:
        L = self._num_storage_layers
        dev = self._device
        if planned_tier in ("vram_zip", "host_zip"):
            self.tier = planned_tier
        else:
            self.tier = resolve_gqa_zip_tier(
                total_tokens, self._moe_strategy, num_gqa_layers=L,
                batch_size=self._batch_size, verify_width=self._verify_width, draft_gib=self._draft_gib,
            )
        num_blks = max(64, (total_tokens + 15) // 4 + 64)
        # Cross-layer pooled VRAM overflow slab: (L * num_blks) // 2 slots across 4*L*num_blks K+V blocks
        # = 12.5% pooled K+V capacity (2.16x headroom over <5.8% mean; 256 B/tok/layer, net 1.164x VRAM).
        global_max_ov = max(16384, (L * num_blks) // 2)
        self._global_max_ov = global_max_ov

        if self.tier == "host_zip":
            self.k_zip_pool = alloc_pinned_tensor(L, num_blks, 2, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.v_zip_pool = alloc_pinned_tensor(L, num_blks, 2, ZIPKV4_STRIDE, dtype=torch.uint8)
            self.k_zip_pool[:, :16].zero_()
            self.v_zip_pool[:, :16].zero_()
            self._stage_k_zip = torch.zeros((2048, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self._stage_v_zip = torch.zeros((2048, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
        else:
            # Zero header bytes (or whole pool) so dummy CUDA-graph capture blocks have is_raw=0!
            self.k_zip_pool = torch.zeros((L, num_blks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self.v_zip_pool = torch.zeros((L, num_blks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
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
        self.tail_k = torch.zeros((L, R, 4, 2, 256), dtype=torch.bfloat16, device=dev)
        self.tail_v = torch.zeros((L, R, 4, 2, 256), dtype=torch.bfloat16, device=dev)
        self.tail_len = torch.zeros((L, R), dtype=torch.int32, device=dev)
        self._num_blks = num_blks
        kv_gib = (
            (self.k_zip_pool.nbytes + self.v_zip_pool.nbytes) / (1024.0 ** 3)
            if self.tier != "host_zip"
            else 0.0
        )
        ov_gib = self._shared_ov_buf.nbytes / (1024.0 ** 3)
        logger.info_rank0(
            f"ZipMHAKVCache [{self.tier}]: num_blks={num_blks} ({total_tokens} tok) | "
            f"GPU KV={kv_gib:.3f} GiB | OV slab={ov_gib:.3f} GiB ({global_max_ov} slots)"
        )

    def _free_pools(self) -> None:
        for attr in (
            "k_zip_pool", "v_zip_pool", "_stage_k_zip", "_stage_v_zip",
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
            except Exception as exc:
                logger.warning_rank0(
                    f"ZipMHAKVCache proactive overflow expansion failed at {used}/{cap}: {exc}"
                )
                raise KVOverflowError(
                    f"ZipMHAKVCache overflow slab reached 80% ({used}/{cap}) and expansion failed: {exc}"
                ) from exc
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
        """Monotonic version + live overflow slab pointer & capacity for CUDA-graph validity checks."""
        buf = getattr(self, "_shared_ov_buf", None)
        return (
            int(getattr(self, "_overflow_generation", 0)),
            int(buf.data_ptr()) if buf is not None else 0,
            int(getattr(self, "_global_max_ov", 0)),
        )

    def expand_overflow_pools(self, *, min_factor: int = 2, need_slots: int = 0) -> None:
        """Grow pooled VRAM overflow slab while preserving all committed entries 0..old_cap-1 bit-for-bit."""
        if getattr(self, "_shared_ov_buf", None) is None:
            return
        L = self._num_storage_layers
        old_cap = int(self._global_max_ov)
        cur_used = int(self._shared_ov_cnt.item()) if getattr(self, "_shared_ov_cnt", None) is not None else 0
        new_cap = max(old_cap * int(min_factor), max(cur_used, int(need_slots)) + 4096)
        new_buf = torch.zeros((new_cap, 1024), dtype=torch.uint16, device=self._device)
        keep = min(old_cap, int(self._shared_ov_buf.shape[0]))
        if keep > 0:
            new_buf[:keep].copy_(self._shared_ov_buf[:keep])
        changed = False
        try:
            self._shared_ov_buf = new_buf
            self._global_max_ov = new_cap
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
        )
        self._planned_tier = planned_tier
        self.rebuild(num_pages + 1, planned_tier=planned_tier)

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        specs = [s for s in config.model_config.kv_cache_group_specs() if not s.is_swa and s.num_layers > 0]
        n_layers = sum(s.num_layers for s in specs)
        res_toks = int(getattr(config, "kv_reserve_tokens", 8192))
        strat = str(getattr(config, "moe_strategy", ""))
        batch_size = max(1, int(getattr(config, "max_running_req", 1)))
        verify_width = max(1, 1 + int(getattr(config, "speculative_num_steps", 0) or 0))
        draft_gib = 1.6 if getattr(config, "speculative_draft_model_path", None) else 0.0
        tier = resolve_gqa_zip_tier(
            res_toks, strat, num_gqa_layers=n_layers,
            batch_size=batch_size, verify_width=verify_width, draft_gib=draft_gib,
        )
        cls._last_planned_tier = tier
        cls._last_planned_res_tokens = res_toks
        cls._last_planned_batch_size = batch_size
        cls._last_planned_verify_width = verify_width
        cls._last_planned_draft_gib = draft_gib
        ps = int(config.page_size)
        if tier == "host_zip":
            # Only pooled outlier overflow + tail scratch live in GPU VRAM!
            per_tok = n_layers * 272
            fixed = 48 * 1024 * 1024
        else:
            # 1488 B/tok/layer (ZipKV4) + 256 B/tok/layer (cross-layer pooled overflow) + 16 B pad = 1760 B/tok/layer
            per_tok = n_layers * 1760
            fixed = 40 * 1024 * 1024
        return per_tok * ps, fixed, ps, 0

    def unit_bytes(self) -> tuple[int, int]:
        L = self._num_storage_layers
        if self.tier == "host_zip":
            return L * 272, 48 * 1024 * 1024
        return L * 1760, 40 * 1024 * 1024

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

    # Multi-token speculative verify uses Python commit_verify() rollback metadata; execute verify eagerly.
    _supports_verify_cuda_graph: bool = False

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

        # Speculative verify rollback buffers (lazy)
        self._vsnap_tk: torch.Tensor | None = None
        self._vsnap_tv: torch.Tensor | None = None
        self._vsnap_tl: torch.Tensor | None = None
        self._vsave_k: torch.Tensor | None = None
        self._vsave_v: torch.Tensor | None = None
        self._vsave_loc: torch.Tensor | None = None
        self._last_verify_K: int = 0

        # CUDA Graph state
        self.capture: ZipGQACaptureData | None = None
        self.capture_bs: List[int] = []
        self.max_graph_bs: int = 0
        self.capture_rows_per_req: int = 1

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
        if self._lf_k is None or self._lf_k.shape[0] < total_tokens:
            self._lf_k = None
            self._lf_v = None
            torch.cuda.empty_cache()
            self._lf_k = torch.empty((total_tokens, 1, 2, 256), dtype=torch.bfloat16, device=self.device)
            self._lf_v = torch.empty((total_tokens, 1, 2, 256), dtype=torch.bfloat16, device=self.device)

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
            for j in range(i, step_end):
                ext.zipkv4_append_decode_batched(
                    k_ri[j : j + 1], v_ri[j : j + 1],
                    loc_ri[j : j + 1], rslot_t,
                    kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                )
            i = step_end

    def _encode_contiguous_span(
        self, dense: int, rslot: int, start_loc: int, k_3d: torch.Tensor, v_3d: torch.Tensor, is_final_for_req: bool
    ) -> None:
        """Encode a 4-token-aligned contiguous chunk [T, 2, 256] into ZipMHAKVCache."""
        kv = self.kvcache
        ext = self._ext
        T = int(k_3d.shape[0])
        assert start_loc % 4 == 0, f"ZipKV-GQA prefill expects 4-token aligned start_loc, got {start_loc}"
        n_full = T // 4
        rem = T - n_full * 4
        start_blk = start_loc // 4
        if n_full > 0:
            kb = k_3d[: n_full * 4].view(n_full, 4, 2, 256).transpose(1, 2).contiguous().view(n_full * 2, 1024)
            vb = v_3d[: n_full * 4].view(n_full, 4, 2, 256).transpose(1, 2).contiguous().view(n_full * 2, 1024)
            if kv.tier == "host_zip":
                if kv._stage_k_zip is None or kv._stage_k_zip.shape[0] < n_full * 2:
                    kv._stage_k_zip = torch.empty((n_full * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                    kv._stage_v_zip = torch.empty((n_full * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                sk = kv._stage_k_zip[: n_full * 2]
                sv = kv._stage_v_zip[: n_full * 2]
                ext.zipkv4_encode(kb, sk, kv.k_ov_buf[dense], kv.k_ov_cnt[dense])
                ext.zipkv4_encode(vb, sv, kv.v_ov_buf[dense], kv.v_ov_cnt[dense])
                kv.k_zip_pool[dense, start_blk : start_blk + n_full].copy_(sk.view(n_full, 2, ZIPKV4_STRIDE), non_blocking=True)
                kv.v_zip_pool[dense, start_blk : start_blk + n_full].copy_(sv.view(n_full, 2, ZIPKV4_STRIDE), non_blocking=True)
            else:
                ext.zipkv4_encode(
                    kb, kv.k_zip_pool[dense, start_blk : start_blk + n_full].view(n_full * 2, ZIPKV4_STRIDE),
                    kv.k_ov_buf[dense], kv.k_ov_cnt[dense],
                )
                ext.zipkv4_encode(
                    vb, kv.v_zip_pool[dense, start_blk : start_blk + n_full].view(n_full * 2, ZIPKV4_STRIDE),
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
        dense = kv.dense_slot(layer_id)
        page_table = get_global_ctx().page_table

        # --- Fast Path 1: Batched / Single-Token Decode (Eager & CUDA Graph!) ---
        if md.is_decode and md.rows_per_req == 1:
            B = int(q.shape[0])
            q_3d = q.view(B, self.qo_head_local, self.head_dim)
            k_3d = k.view(B, 2, 256).contiguous()
            v_3d = v.view(B, 2, 256).contiguous()
            ext.zipkv4_append_decode_batched(
                k_3d, v_3d, batch.out_loc[:B], md.req_slots_gpu[:B],
                kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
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
            )
            return out if q.dim() == 3 else out.view(B, -1)

        # --- Fast Path 2: Speculative Multi-Row Verify (rows_per_req = K > 1, CUDA-Graph safe!) ---
        if (md.is_decode and md.rows_per_req > 1) or getattr(batch, "phase", None) == "verify":
            K = md.rows_per_req if md.rows_per_req > 1 else int(q.shape[0])
            B = int(q.shape[0]) // K
            L_tot = kv._num_storage_layers
            if self._vsnap_tk is None or self._vsave_k is None or self._vsave_k.shape[2] < K or self._vsave_k.shape[1] < B:
                self._vsnap_tk = torch.empty((L_tot, B, 4, 2, 256), dtype=torch.bfloat16, device=self.device)
                self._vsnap_tv = torch.empty((L_tot, B, 4, 2, 256), dtype=torch.bfloat16, device=self.device)
                self._vsnap_tl = torch.empty((L_tot, B), dtype=torch.int32, device=self.device)
                self._vsnap_ov_cnt = torch.zeros((1,), dtype=torch.int32, device=self.device)
                self._vsave_k = torch.empty((L_tot, B, K, 2, 256), dtype=torch.bfloat16, device=self.device)
                self._vsave_v = torch.empty((L_tot, B, K, 2, 256), dtype=torch.bfloat16, device=self.device)
                self._vsave_loc = torch.empty((L_tot, B, K), dtype=torch.int32, device=self.device)
            if dense == 0:
                self._vsnap_ov_cnt.copy_(kv._shared_ov_cnt)
            self._last_verify_K = K
            q_4d = q.view(B, K, self.qo_head_local, self.head_dim)
            k_4d = k.view(B, K, 2, 256).contiguous()
            v_4d = v.view(B, K, 2, 256).contiguous()
            locs_2d = batch.out_loc[: B * K].view(B, K)
            rslots = md.req_slots_gpu[:B]

            # Snapshot pre-verify open tails & save K candidate KV rows for partial-rejection rollback
            for bi in range(B):
                rs = rslots[bi]
                self._vsnap_tk[dense, bi].copy_(kv.tail_k[dense].index_select(0, rs.view(1)).squeeze(0))
                self._vsnap_tv[dense, bi].copy_(kv.tail_v[dense].index_select(0, rs.view(1)).squeeze(0))
                self._vsnap_tl[dense, bi : bi + 1].copy_(kv.tail_len[dense].index_select(0, rs.view(1)))
            self._vsave_k[dense, :B, :K].copy_(k_4d)
            self._vsave_v[dense, :B, :K].copy_(v_4d)
            self._vsave_loc[dense, :B, :K].copy_(locs_2d)

            nsplits = self._splits_for_bs(B)
            pout, plse = self._ensure_split_scratch(B, nsplits)
            out_4d = torch.empty((B, K, self.qo_head_local, self.head_dim), dtype=q.dtype, device=self.device)
            for r in range(K):
                kr = k_4d[:, r].contiguous()
                vr = v_4d[:, r].contiguous()
                lr = locs_2d[:, r].contiguous()
                qr = q_4d[:, r].contiguous()
                slen_r = md.seq_lens_gpu[:B] - (K - 1 - r)
                ext.zipkv4_append_decode_batched(
                    kr, vr, lr, rslots,
                    kv.tail_k[dense], kv.tail_v[dense], kv.tail_len[dense],
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.k_ov_cnt[dense], kv.v_ov_cnt[dense],
                )
                ext.zip_gqa_paged_decode_batched(
                    qr, page_table, rslots, slen_r,
                    kv.k_zip_pool[dense], kv.v_zip_pool[dense],
                    kv.k_ov_buf[dense], kv.v_ov_buf[dense],
                    kv.tail_k[dense], kv.tail_v[dense],
                    pout, plse, out_4d[:, r], nsplits,
                )
            return out_4d.view(B * K, self.qo_head_local, self.head_dim) if q.dim() == 3 else out_4d.view(B * K, -1)

        # --- Fast Path 3: Layer-First & Chunked Prefill via FlashInfer Tensor-Core FA2 ---
        T = int(q.shape[0])
        k_3d = k.view(T, 2, 256).contiguous()
        v_3d = v.view(T, 2, 256).contiguous()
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
                q=q_3d, paged_kv_cache=(k_3d.view(T, 1, 2, 256), v_3d.view(T, 1, 2, 256))
            )
            return out if q.dim() == 3 else out.view(T, -1)

        tot_k = sum(md.seqlens_k_list)
        if self._lin_k is None or self._lin_k.shape[0] < tot_k:
            self._lin_k = None
            self._lin_v = None
            self._lin_k = torch.empty((tot_k, 1, 2, 256), dtype=torch.bfloat16, device=self.device)
            self._lin_v = torch.empty((tot_k, 1, 2, 256), dtype=torch.bfloat16, device=self.device)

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
        if all(int(c) >= K for c in counts):
            if not torch.cuda.is_current_stream_capturing():
                self.kvcache.check_overflow_bounds()
            return
        kv = self.kvcache
        ext = self._ext
        L_tot = kv._num_storage_layers
        # Rewind shared overflow slab counter and replay all requests' accepted prefixes (exact for B>=1!)
        if getattr(self, "_vsnap_ov_cnt", None) is not None and not getattr(self, "_skip_ov_rewind", False):
            kv._shared_ov_cnt.copy_(self._vsnap_ov_cnt)
        for bi, (req, cnt) in enumerate(zip(reqs, counts)):
            n = min(int(cnt), K)
            rslot = int(req.table_idx)
            rslot_t = torch.tensor([rslot], dtype=torch.int32, device=self.device)
            for dense in range(L_tot):
                kv.tail_k[dense, rslot].copy_(self._vsnap_tk[dense, bi])
                kv.tail_v[dense, rslot].copy_(self._vsnap_tv[dense, bi])
                kv.tail_len[dense, rslot : rslot + 1].copy_(self._vsnap_tl[dense, bi : bi + 1])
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

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        cap = ZipGQACaptureData.create(max_bs, max_seq_len, self.device, rows_per_req=rows_per_req)
        cap.req_slots = torch.arange(max_bs, dtype=torch.int32, device=self.device)
        self.capture = cap
        self.capture_bs = sorted(bs_list)
        self.max_graph_bs = max_bs
        self.capture_rows_per_req = rows_per_req
        # Pre-allocate split scratch for max_bs so graph capture allocates zero workspace lazily
        self._ensure_split_scratch(max_bs, self._splits_for_bs(1))

    def prepare_for_capture(self, batch: Batch) -> None:
        bs = batch.size
        assert self.capture is not None and bs in self.capture_bs
        rpr = self.capture_rows_per_req
        self.capture.seq_lens[:bs].fill_(max(rpr, 4))
        self.capture.req_slots[:bs].copy_(torch.arange(bs, dtype=torch.int32, device=self.device))
        batch.attn_metadata = ZipGQAMetadata(
            cu_seqlens_q_gpu=self.capture.cu_seqlens_q[: bs + 1],
            seq_lens_gpu=self.capture.seq_lens[:bs],
            req_slots_gpu=self.capture.req_slots[:bs],
            seqlens_q_list=[rpr] * bs,
            seqlens_k_list=[max(rpr, 4)] * bs,
            cached_lens_list=[max(rpr, 4) - rpr] * bs,
            table_idxs_list=list(range(bs)),
            is_decode=True,
            rows_per_req=rpr,
        )

    def prepare_for_replay(self, batch: Batch) -> None:
        if getattr(batch, "phase", None) == "verify" or int(getattr(batch, "rows_per_req", 1) or 1) > 1:
            raise RuntimeError(
                "ZipGQAAttnBackend does not support CUDA graph replay for phase='verify'; "
                "execute verify eagerly so commit_verify() rollback metadata stays exact."
            )
        assert self.capture is not None
        md = batch.attn_metadata
        bs = batch.padded_size
        assert isinstance(md, ZipGQAMetadata) and bs in self.capture_bs
        self.capture.seq_lens[:bs].copy_(md.seq_lens_gpu[:bs])
        self.capture.req_slots[:bs].copy_(md.req_slots_gpu[:bs])
        md.cu_seqlens_q_gpu = self.capture.cu_seqlens_q[: bs + 1]
        md.seq_lens_gpu = self.capture.seq_lens[:bs]
        md.req_slots_gpu = self.capture.req_slots[:bs]
