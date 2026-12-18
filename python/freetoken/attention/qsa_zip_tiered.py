"""Lossless BF16 ZipKV4 + ZipIdx + Tiered VRAM/Pinned-Host Sparse GQA Backend for Qwen3.8-Flash-Next.

Opt-in via ``FREETOKEN_Q38_ZIP_KV``:
  - ``""`` / ``"off"`` (default): vanilla FreeToken raw BF16 QSA KV cache.
  - ``"vram_zip"``: 100% lossless ``ZipKV4`` (1.376x) + ``ZipIdx`` (1.376x) resident in GPU VRAM.
  - ``"host_zip"``: 100% lossless ``ZipKV4`` in Pinned Host RAM (0.00 GiB GPU VRAM!) + GPU-resident ``ZipIdx``
                    (ONLY 558 B/tok -> 557 MiB at 1M context = **44.5x GPU KV reduction**!).
  - ``"auto"`` (Context-Adaptive Tiering): ``vram_zip`` for ``<= 64K``, ``host_zip`` for ``>= 128K`` (128K..1M)!

ZERO QUANTIZATION: 100% bit-exact BF16 roundtrip for every token (via overflow fallback).
"""
from __future__ import annotations

import gc
import heapq
import math
import os
from pathlib import Path
from typing import List, Sequence

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.kvcache.base import BaseKVCachePool
from freetoken.kvcache.format import NONE, KVFormat
from freetoken.utils import init_logger

from .qsa_sparse import QSASparseAttnBackend, QSASparseMetadata

logger = init_logger(__name__)

_EXT = None
ZIPKV4_STRIDE = 1488   # 4 tokens x 256 bf16 (2048 B) -> 1488 B (1.376x lossless)
ZIPIDX_STRIDE = 2976   # 16 index keys x 128 bf16 (4096 B) -> 2976 B (1.376x lossless)
_ROPE_POS_BYTES = 12   # 3 x int32 per token (for mRoPE models)


def zip_kv_mode() -> str:
    from freetoken.zip_config import kv_tier_setting
    return kv_tier_setting("FREETOKEN_Q38_ZIP_KV")


def zip_kv_enabled() -> bool:
    return zip_kv_mode() in ("auto", "vram_zip", "host_zip", "raw_host")


def _is_unquantized_bf16_model(mcfg) -> bool:
    """Return True iff `mcfg` represents an unquantized BF16 checkpoint (including NoQuantConfig)."""
    eq = str(getattr(mcfg, "expert_quant", "") or "").strip().lower()
    if eq and eq != "none":
        return False
    q = getattr(mcfg, "quant", None)
    if q is not None:
        q_name = type(q).__name__
        q_kind = getattr(q, "kind", None)
        q_kind_name = str(getattr(q_kind, "name", q_kind or "")).upper()
        if q_name != "NoQuantConfig" and q_kind_name != "NONE":
            return False
    qc = getattr(mcfg, "quant_config", None)
    if qc is not None:
        qc_name = type(qc).__name__
        if qc_name != "NoQuantConfig":
            return False
    return True


def resolve_zip_kv_tier_with_audit(
    num_tokens: int,
    moe_strategy: str = "",
    *,
    num_attn_layers: int = 12,
    batch_size: int = 1,
    is_bf16: bool = False,
    verify_width: int = 1,
    draft_gib: float = 0.0,
    cpu_threads: int | None = None,
) -> tuple[str, dict]:
    """Resolve active ZipQSA KV residency tier and return a complete provenance audit dict."""
    from freetoken.zip_planner import (
        TierHardware,
        default_spec_for_qsa,
        empirical_lru_hit_rate,
        expected_unique_experts,
        per_miss_latencies_us,
        predict_slot_capacity,
        solve_kv_tier,
    )

    m = zip_kv_mode()
    env_thresh_raw = os.getenv("FREETOKEN_Q38_ZIP_KV_HOST_THRESH", "").strip()
    env_thresh_val = int(env_thresh_raw) if env_thresh_raw else None
    strat = str(moe_strategy or "hybrid")
    eff_threads = 0 if strat == "offload" else int(40 if cpu_threads is None else cpu_threads)
    spec = default_spec_for_qsa(num_attn_layers=num_attn_layers, is_bf16=is_bf16)
    hw = TierHardware(cpu_threads=eff_threads)
    b = max(1, int(batch_size))
    vw = max(1, int(verify_width))
    ctx_per_req = max(1, int(num_tokens) // b)
    s_acc = predict_slot_capacity(
        hw, spec, ctx_len=ctx_per_req, kv_tier="vram_zip", batch_size=b, draft_gib=float(draft_gib)
    )
    s_host = predict_slot_capacity(
        hw, spec, ctx_len=ctx_per_req, kv_tier="host_zip", batch_size=b, draft_gib=float(draft_gib)
    )
    planner_tier = solve_kv_tier(
        hw, spec, ctx_len=ctx_per_req, moe_strategy=strat,
        batch_size=b, verify_width=vw, draft_gib=float(draft_gib),
    )

    # Record explicit decision branch & modeled decode cost terms matching solve_kv_tier
    tot_e = spec.num_layers * spec.num_experts
    h_acc = empirical_lru_hit_rate(s_acc, tot_e)
    h_host = empirical_lru_hit_rate(s_host, tot_e)
    m_eff = max(1, b * vw)
    u_bar = expected_unique_experts(m_eff, spec.topk, spec.num_experts, same_sequence=(vw > 1 and b == 1))
    _, t_link_us, t_host_us = per_miss_latencies_us(hw, spec.expert_slot_mib)
    if strat == "hybrid" and math.isfinite(t_host_us):
        t_miss_us = (t_link_us * t_host_us) / max(t_link_us + t_host_us, 1e-6)
    else:
        t_miss_us = t_link_us
    delta_moe_us = spec.num_layers * u_bar * max(0.0, h_host - h_acc) * t_miss_us
    delta_attn_us = spec.num_attn_layers * max(0.0, spec.attn_host_us - spec.attn_acc_us) * m_eff
    if s_acc < spec.min_slots:
        planner_branch = "slot_target_crossing"
    elif spec.is_sparse_qsa and delta_moe_us > delta_attn_us:
        planner_branch = "modeled_decode_cost_advantage"
    else:
        planner_branch = "stay_vram_zip"

    if m in ("raw_host", "host_zip", "vram_zip"):
        selected = m
        decision_source = f"explicit_env_{m}"
        decision_branch = decision_source
    elif env_thresh_val is not None:
        selected = "host_zip" if num_tokens > env_thresh_val else "vram_zip"
        decision_source = "env_host_thresh_override"
        decision_branch = decision_source
    else:
        selected = planner_tier
        decision_source = "zip_planner.solve_kv_tier"
        decision_branch = planner_branch

    audit = {
        "env_zip_kv_mode": m,
        "env_zip_kv_host_thresh": env_thresh_val,
        "decision_source": decision_source,
        "decision_branch": decision_branch,
        "planner_inputs": {
            "num_attn_layers": int(num_attn_layers),
            "is_bf16": bool(is_bf16),
            "moe_strategy": strat,
            "cpu_threads": int(eff_threads),
            "batch_size": int(b),
            "target_tokens": int(num_tokens),
            "ctx_per_req": int(ctx_per_req),
            "verify_width": int(vw),
            "draft_gib": float(draft_gib),
            "vram_usable_gib": float(hw.vram_usable_gib),
            "dense_comp_gib": float(spec.dense_comp_gib),
            "expert_slot_mib": float(spec.expert_slot_mib),
            "kv_1m_comp_gib": float(spec.kv_1m_comp_gib),
            "idx_1m_comp_gib": float(spec.idx_1m_comp_gib),
            "fixed_rt_gib": float(spec.fixed_rt_gib),
            "state_per_req_gib": float(spec.state_per_req_gib),
        },
        "min_slots_target": int(spec.min_slots),
        "forecast_slots_vram": int(s_acc),
        "forecast_slots_host": int(s_host),
        "delta_moe_us": round(float(delta_moe_us), 2),
        "delta_attn_us": round(float(delta_attn_us), 2),
        "planner_selected_tier": str(planner_tier),
        "resolved_tier": str(selected),
    }
    return selected, audit


def resolve_zip_kv_tier(
    num_tokens: int,
    moe_strategy: str = "",
    *,
    num_attn_layers: int = 12,
    batch_size: int = 1,
    is_bf16: bool = False,
    verify_width: int = 1,
    draft_gib: float = 0.0,
    cpu_threads: int | None = None,
) -> str:
    tier, _ = resolve_zip_kv_tier_with_audit(
        num_tokens,
        moe_strategy,
        num_attn_layers=num_attn_layers,
        batch_size=batch_size,
        is_bf16=is_bf16,
        verify_width=verify_width,
        draft_gib=draft_gib,
        cpu_threads=cpu_threads,
    )
    return tier


def load_zip_kv_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from freetoken.kernel._jit import load_cuda_ext

    pkg_root = Path(__file__).resolve().parents[1]
    csrc = pkg_root / "kernel/csrc/zipmega/zip_kv_qsa.cu"
    _EXT = load_cuda_ext(
        name="zip_kv_qsa_v3_ext",
        sources=[csrc],
        build_subdir="zip_kv_qsa_sm{sm}_v3",
        device=device,
        fast_math=True,
        lineinfo=False,
    )
    return _EXT


class KVOverflowError(RuntimeError):
    """Raised when a compressed KV or sparse-index overflow slab saturates before commit."""


class ZipQSAKVCache(BaseKVCachePool):
    """Drop-in lossless compressed QSA KV pool supporting ``vram_zip`` and ``host_zip`` tiers."""

    kv_formats = frozenset({"none"})

    @classmethod
    def ring_capacity_for(cls, index_ratio: int, num_speculative_tokens: int = 0) -> int:
        return index_ratio * math.ceil((index_ratio + num_speculative_tokens) / index_ratio)

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        ring_capacity: int | None = None,
        layer_ids: Sequence[int] | None = None,
        mrope: bool = False,
        kv_format: KVFormat = NONE,
    ) -> None:
        assert page_size == 64 and index_ratio == 4 and head_dim == 256 and num_kv_heads == 2
        assert dtype == torch.bfloat16
        self._num_kv_heads = num_kv_heads
        self._num_model_layers = num_layers
        self._head_dim = head_dim
        self._page_size = page_size
        self._dtype = dtype
        self._device = device
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_ratio = index_ratio
        self._num_req_slots = num_req_slots
        self._ring_capacity = ring_capacity or self.ring_capacity_for(index_ratio)
        self._mrope = mrope
        self._kv_format = kv_format
        self._layer_ids = tuple(layer_ids) if layer_ids is not None else tuple(range(num_index_layers))
        self._layer_to_slot = {lid: i for i, lid in enumerate(self._layer_ids)}
        self._num_pages = num_pages
        self._tier = "vram_zip"
        self._max_kv_ov = 256
        self._max_idx_ov = 64
        self._mb_ov_slabs: list[dict] | None = None
        self._active_mb_ov: int = 0
        self._overflow_generation = 0
        # Unified CUDA VMM Per-Page Hybrid (vram_zip <-> host_zip) state (disabled until attach_vmm_pool)
        self._vmm_pool = None
        self._vmm_hybrid_active: bool = False
        self._vmm_k_reg = None
        self._vmm_v_reg = None
        self._vmm_layer_va_slabs: int = 0
        self._vmm_mapped_slabs_per_layer: int = 0
        self._vmm_page_bytes: int = (page_size // index_ratio) * 2 * ZIPKV4_STRIDE
        self.host_k_zip_pool: torch.Tensor | None = None
        self.host_v_zip_pool: torch.Tensor | None = None
        self.page_vram_slot: torch.Tensor | None = None
        self._page_vram_slot_cpu: list[int] = []
        self._vram_slot_owner: list[int] = []
        self._vram_free_slots: list[int] = []
        self._vram_used_count: int = 0
        self._host_used_pages: set[int] = set()
        self._alloc_pools(num_pages)

    def _free_pools(self) -> None:
        if getattr(self, "_vmm_hybrid_active", False) and self._vmm_pool is not None:
            L = self._num_index_layers
            if self._vmm_mapped_slabs_per_layer > 0:
                try:
                    if self._device.type == "cuda":
                        torch.cuda.synchronize(self._device)
                    self._vmm_pool.unmap_strided_layers(
                        "kv.k_zip", L, self._vmm_layer_va_slabs, self._vmm_mapped_slabs_per_layer, 0
                    )
                    self._vmm_pool.unmap_strided_layers(
                        "kv.v_zip", L, self._vmm_layer_va_slabs, self._vmm_mapped_slabs_per_layer, 0
                    )
                except Exception:
                    pass
                self._vmm_mapped_slabs_per_layer = 0
            for rname in ("kv.k_zip", "kv.v_zip"):
                reg = self._vmm_pool.regions.pop(rname, None)
                if reg is not None:
                    freed = reg.close()
                    self._vmm_pool._return_handles(freed)
            self._vmm_k_reg = None
            self._vmm_v_reg = None
            self._vmm_hybrid_active = False
        for attr in (
            "k_zip_pool", "v_zip_pool", "host_k_zip_pool", "host_v_zip_pool", "page_vram_slot",
            "k_ov_buf", "v_ov_buf", "k_ov_cnt", "v_ov_cnt",
            "k_raw_pool", "v_raw_pool", "idx_raw_pool",
            "zip_idx_pool", "idx_ov_buf", "idx_ov_cnt", "_mb_ov_slabs",
            "open_page_raw", "tail_k", "tail_v", "tail_len",
            "_pending_ring", "_rope_positions",
            "_stage_k_zip", "_stage_v_zip", "_prefill_idx_scratch",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

    @classmethod
    def host_page_cap(cls, tier: str, target_tokens: int, page_size: int) -> int | None:
        """Upper bound on usable host-tier pages to prevent oversized unused pinned allocations."""
        if tier in ("host_zip", "raw_host") and target_tokens > 0:
            target_pages = math.ceil(target_tokens / page_size)
            return max(target_pages + 64, 4096)
        return None

    @classmethod
    def clamp_num_pages(cls, num_pages: int, *, tier: str, target_tokens: int, page_size: int) -> int:
        cap = cls.host_page_cap(tier, target_tokens, page_size)
        return min(int(num_pages), cap) if cap is not None else int(num_pages)

    @classmethod
    def solve_num_pages(cls, config, available_memory: int) -> int:
        """Largest usable page count fitting available_memory, with host-tier cap resolved pre-admission."""
        from freetoken.utils import mem_GB

        cache_per_page, fixed_cache_size, page_size, _ = cls.kv_cost(config)
        tier = getattr(cls, "_last_tier", "vram_zip")
        target_tokens = int(getattr(cls, "_last_target_tokens", 0) or 0)
        num_pages = config.num_page_override
        if num_pages is None:
            num_pages = (available_memory - fixed_cache_size) // cache_per_page
        num_pages = cls.clamp_num_pages(
            num_pages, tier=tier, target_tokens=target_tokens, page_size=page_size
        )
        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        real_kv_size = num_pages * cache_per_page + fixed_cache_size
        logger.info(
            f"Allocating {num_pages * config.page_size} tokens for KV cache, "
            f"K + V = {mem_GB(real_kv_size)}"
        )
        return num_pages

    def _alloc_pools(self, num_pages: int) -> None:
        # Honor the exact tier planned by kv_cost() (avoid flipping to host_zip when
        # moe_cache_size hits 100% and resolve_moe_cache_auto dumps leftover VRAM into num_pages).
        planned_tier = getattr(type(self), "_last_tier", None)
        planned_toks = int(getattr(type(self), "_last_target_tokens", 0) or 0)
        self._tier = planned_tier or resolve_zip_kv_tier(
            num_pages * self._page_size, getattr(type(self), "_last_moe_strategy", "")
        )
        num_pages = self.clamp_num_pages(
            num_pages, tier=self._tier, target_tokens=planned_toks, page_size=self._page_size
        )
        self._num_pages = num_pages
        phys_pages = num_pages + 1  # +1 dummy page!
        phys_blocks = phys_pages * (self._page_size // self._index_ratio)  # 16 blocks/page
        num_tokens = phys_pages * self._page_size
        L = self._num_index_layers
        dev = self._device

        # Main K/V pools: raw_host (uncompressed ablation), host_zip, or vram_zip
        self.k_raw_pool = None
        self.v_raw_pool = None
        self.idx_raw_pool = None
        if self._tier == "raw_host":
            self.k_raw_pool = torch.zeros((L, phys_blocks, 2, 4, 256), dtype=self._dtype, pin_memory=True)
            self.v_raw_pool = torch.zeros((L, phys_blocks, 2, 4, 256), dtype=self._dtype, pin_memory=True)
            self.idx_raw_pool = torch.zeros((L, phys_pages, 16, 1, self._index_head_dim), dtype=self._dtype, device=dev)
            self.k_zip_pool = None
            self.v_zip_pool = None
            self.zip_idx_pool = None
            self._stage_k_zip = None
            self._stage_v_zip = None
            self.k_ov_buf = None
            self.v_ov_buf = None
            self.k_ov_cnt = None
            self.v_ov_cnt = None
            self.idx_ov_buf = None
            self.idx_ov_cnt = None
        else:
            if self._tier == "host_zip":
                self.k_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, pin_memory=True)
                self.v_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, pin_memory=True)
                # 23.25 MB GPU staging for 4096-token chunked prefill AND verify unique-block PCIe gather (<= 4096 blocks)
                self._stage_k_zip = torch.empty((8192, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
                self._stage_v_zip = torch.empty((8192, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            else:
                self.k_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
                self.v_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
                self._stage_k_zip = None
                self._stage_v_zip = None

            # Overflow fallback buffers in Pinned Host RAM (0.00 GiB GPU VRAM; generous upfront headroom
            # prevents spurious slab reallocation from invalidating captured decode CUDA graphs, while
            # capping initial slabs avoids >10 GiB unused pinned host RAM at 1M context since outliers
            # are <0.5% and expand_overflow_pools() grows dynamically if ever needed).
            self._max_kv_ov = min(max(8192, phys_blocks), 32768)
            self._max_idx_ov = min(max(2048, phys_pages), 8192)
            self._safe_kv_headroom = int(self._max_kv_ov * 0.75)
            self._safe_idx_headroom = int(self._max_idx_ov * 0.75)
            self.k_ov_buf = torch.empty((L, self._max_kv_ov, 1024), dtype=torch.uint16, pin_memory=True)
            self.v_ov_buf = torch.empty((L, self._max_kv_ov, 1024), dtype=torch.uint16, pin_memory=True)
            self.k_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=dev)
            self.v_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=dev)

            # GPU-resident ZipIdx slab (ONLY 557 MiB at 1M context!)
            self.zip_idx_pool = torch.zeros((L, phys_pages, ZIPIDX_STRIDE), dtype=torch.uint8, device=dev)
            self.idx_ov_buf = torch.empty((L, self._max_idx_ov, 2048), dtype=torch.uint16, pin_memory=True)
            self.idx_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=dev)

        # Tiny per-request GPU buffers (open 0..15 index keys of trailing page + open 0..3 KV tail + pending ring)
        self.open_page_raw = torch.zeros((L, self._num_req_slots, 16, self._index_head_dim), dtype=self._dtype, device=dev)
        self.tail_k = torch.zeros((L, self._num_req_slots, 4, 2, 256), dtype=self._dtype, device=dev)
        self.tail_v = torch.zeros((L, self._num_req_slots, 4, 2, 256), dtype=self._dtype, device=dev)
        self.tail_len = torch.zeros((L, self._num_req_slots), dtype=torch.int32, device=dev)
        self._pending_ring = torch.zeros(
            (self._num_req_slots, L, self._ring_capacity, self._index_head_dim), dtype=self._dtype, device=dev
        )
        # mRoPE positions (only 12 MB at 1M!)
        self._rope_positions = (
            torch.zeros((num_tokens, 3), dtype=torch.int32, device=dev) if self._mrope else None
        )
        self._cmp_scratch_base = num_pages * self._page_size // self._index_ratio

        gpu_kv_gib = self.unit_bytes()[0] * (num_pages * self._page_size) / 2**30
        if self._tier == "raw_host":
            host_kv_gib = 2 * self.k_raw_pool.nbytes / 2**30
        elif self._tier == "host_zip":
            host_kv_gib = 2 * self.k_zip_pool.nbytes / 2**30
        else:
            host_kv_gib = 0.0
        logger.info_rank0(
            f"ZipQSAKVCache [{self._tier}]: num_pages={num_pages} ({num_pages * self._page_size} tok) | "
            f"GPU KV={gpu_kv_gib:.3f} GiB | Pinned-Host KV={host_kv_gib:.3f} GiB"
        )

    def enable_microbatch_overflow_isolation(self, num_mb: int = 2) -> None:
        """Partition QSA K/V and ZipIdx overflow slabs into private disjoint per-microbatch slabs."""
        num_mb = max(1, int(num_mb))
        if num_mb == 1 or self.k_ov_buf is None:
            self._mb_ov_slabs = None
            return
        L = self._num_index_layers
        dev = self._device
        cap_kv = max(512, int(self._max_kv_ov) // num_mb)
        cap_idx = max(256, int(self._max_idx_ov) // num_mb)
        self.k_ov_buf = None
        self.v_ov_buf = None
        self.idx_ov_buf = None
        self._mb_ov_slabs = [
            {
                "k_ov_buf": torch.empty((L, cap_kv, 1024), dtype=torch.uint16, pin_memory=True),
                "v_ov_buf": torch.empty((L, cap_kv, 1024), dtype=torch.uint16, pin_memory=True),
                "idx_ov_buf": torch.empty((L, cap_idx, 2048), dtype=torch.uint16, pin_memory=True),
                "k_ov_cnt": torch.zeros((L, 1), dtype=torch.int32, device=dev),
                "v_ov_cnt": torch.zeros((L, 1), dtype=torch.int32, device=dev),
                "idx_ov_cnt": torch.zeros((L, 1), dtype=torch.int32, device=dev),
                "max_kv": cap_kv,
                "max_idx": cap_idx,
            }
            for _ in range(num_mb)
        ]
        self.bind_microbatch_overflow(0)

    def bind_microbatch_overflow(self, mb: int) -> None:
        """Bind QSA K/V and ZipIdx overflow pointers to microbatch `mb`'s private slab."""
        if self._mb_ov_slabs is None:
            return
        idx = int(mb) % len(self._mb_ov_slabs)
        self._active_mb_ov = idx
        sl = self._mb_ov_slabs[idx]
        self.k_ov_buf = sl["k_ov_buf"]
        self.v_ov_buf = sl["v_ov_buf"]
        self.idx_ov_buf = sl["idx_ov_buf"]
        self.k_ov_cnt = sl["k_ov_cnt"]
        self.v_ov_cnt = sl["v_ov_cnt"]
        self.idx_ov_cnt = sl["idx_ov_cnt"]
        self._max_kv_ov = sl["max_kv"]
        self._max_idx_ov = sl["max_idx"]

    def reset_overflow_and_tails(self) -> None:
        if getattr(self, "_mb_ov_slabs", None) is not None:
            for sl in self._mb_ov_slabs:
                sl["k_ov_cnt"].zero_()
                sl["v_ov_cnt"].zero_()
                sl["idx_ov_cnt"].zero_()
                if self.tier == "vram_zip":
                    sl["k_ov_buf"].zero_()
                    sl["v_ov_buf"].zero_()
                    sl["idx_ov_buf"].zero_()
        elif self.k_ov_cnt is not None:
            self.k_ov_cnt.zero_()
            self.v_ov_cnt.zero_()
            self.idx_ov_cnt.zero_()
            if self.tier == "vram_zip":
                if self.k_ov_buf is not None:
                    self.k_ov_buf.zero_()
                if self.v_ov_buf is not None:
                    self.v_ov_buf.zero_()
                if self.idx_ov_buf is not None:
                    self.idx_ov_buf.zero_()
        self.tail_len.zero_()
        self.tail_k.zero_()
        self.tail_v.zero_()
        self.open_page_raw.zero_()
        self._pending_ring.zero_()
        if self.k_ov_buf is not None:
            self._safe_kv_headroom = int(self.k_ov_buf.shape[1] * 0.75)
        if self.idx_ov_buf is not None:
            self._safe_idx_headroom = int(self.idx_ov_buf.shape[1] * 0.75)
        if getattr(self, "zip_idx_pool", None) is not None and self.zip_idx_pool.is_cuda:
            self.zip_idx_pool.zero_()
        if getattr(self, "_rope_positions", None) is not None:
            self._rope_positions.zero_()
        if getattr(self, "_vmm_hybrid_active", False):
            # Only zero currently mapped slabs per layer (NEVER touch unmapped tail VA!)
            if getattr(self, "k_zip_pool", None) is not None and self._vmm_mapped_slabs_per_layer > 0:
                mapped_blks = (self._vmm_mapped_slabs_per_layer * self._vmm_pool.slab_bytes) // (2 * ZIPKV4_STRIDE)
                if mapped_blks > 0:
                    for l in range(self._num_index_layers):
                        self.k_zip_pool[l, :mapped_blks].zero_()
                        self.v_zip_pool[l, :mapped_blks].zero_()
        elif self.tier == "vram_zip":
            if getattr(self, "k_zip_pool", None) is not None and self.k_zip_pool.is_cuda:
                self.k_zip_pool.zero_()
            if getattr(self, "v_zip_pool", None) is not None and self.v_zip_pool.is_cuda:
                self.v_zip_pool.zero_()

    def clear_req_slot(self, rslot: int) -> None:
        """Clear per-request open tail, open index page, and pending ring for a finished/freed table slot."""
        if 0 <= rslot < self._num_req_slots:
            self.tail_len[:, rslot].zero_()
            self.open_page_raw[:, rslot].zero_()
            self._pending_ring[rslot].zero_()

    def ensure_overflow_headroom(self, *, need_kv_extra: int = 256, need_idx_extra: int = 64) -> None:
        """Proactively grow pinned-host overflow slabs before an encode burst so long-running servers never saturate."""
        if self.k_ov_cnt is None or torch.cuda.is_current_stream_capturing():
            return
        k_used = int(self.k_ov_cnt.max().item())
        v_used = int(self.v_ov_cnt.max().item())
        i_used = int(self.idx_ov_cnt.max().item())
        kv_cap = int(self.k_ov_buf.shape[1])
        idx_cap = int(self.idx_ov_buf.shape[1])
        need_kv = max(k_used, v_used) + int(need_kv_extra)
        need_idx = i_used + int(need_idx_extra)
        if need_kv >= int(kv_cap * 0.85) or need_idx >= int(idx_cap * 0.85):
            self.expand_overflow_pools(
                need_kv=max(0, need_kv) if need_kv >= int(kv_cap * 0.85) else 0,
                need_idx=max(0, need_idx) if need_idx >= int(idx_cap * 0.85) else 0,
            )

    def has_safe_decode_headroom(self, batch_tokens: int) -> bool:
        """O(1) host-side conservative upper-bound check: skips per-token GPU snapshot & `.item()` sync
        whenever mathematical worst-case decode overflow cannot reach 75% slab capacity."""
        if self.k_ov_buf is None:
            return True
        worst_kv = max(1, int(batch_tokens)) * 2
        worst_idx = max(1, int(batch_tokens))
        kv_rem = int(getattr(self, "_safe_kv_headroom", 0))
        idx_rem = int(getattr(self, "_safe_idx_headroom", 0))
        if kv_rem > worst_kv and idx_rem > worst_idx:
            self._safe_kv_headroom = kv_rem - worst_kv
            self._safe_idx_headroom = idx_rem - worst_idx
            return True
        return False

    def check_overflow_bounds(self) -> tuple[int, int, int]:
        """Host-side guard verifying QSA K/V and ZipIdx overflow slabs did not saturate (auto-expands at 80%)."""
        if self.k_ov_cnt is None:
            return 0, 0, 0
        k_used = int(self.k_ov_cnt.max().item())
        v_used = int(self.v_ov_cnt.max().item())
        i_used = int(self.idx_ov_cnt.max().item())
        kv_cap = int(self.k_ov_buf.shape[1])
        idx_cap = int(self.idx_ov_buf.shape[1])
        if k_used >= kv_cap or v_used >= kv_cap or i_used >= idx_cap:
            raise KVOverflowError(
                f"ZipQSAKVCache overflow slab saturated (k={k_used}/{kv_cap}, v={v_used}/{kv_cap}, idx={i_used}/{idx_cap})"
            )
        if not torch.cuda.is_current_stream_capturing() and (
            max(k_used, v_used) >= int(kv_cap * 0.80) or i_used >= int(idx_cap * 0.80)
        ):
            self.expand_overflow_pools(
                need_kv=(max(k_used, v_used) + 1024) if max(k_used, v_used) >= int(kv_cap * 0.80) else 0,
                need_idx=(i_used + 512) if i_used >= int(idx_cap * 0.80) else 0,
            )
            kv_cap = int(self.k_ov_buf.shape[1])
            idx_cap = int(self.idx_ov_buf.shape[1])
        self._safe_kv_headroom = max(0, int(kv_cap * 0.75) - max(k_used, v_used))
        self._safe_idx_headroom = max(0, int(idx_cap * 0.75) - i_used)
        return k_used, v_used, i_used

    def snapshot_step_state(self, req_slots: Sequence[int]) -> dict:
        """Device-side pre-step snapshot of overflow counters and per-request uncommitted tails/rings."""
        uniq = sorted({int(s) for s in req_slots if 0 <= int(s) < self._num_req_slots})
        snap: dict = {
            "slots": uniq,
            "k_ov_cnt": self.k_ov_cnt.clone() if self.k_ov_cnt is not None else None,
            "v_ov_cnt": self.v_ov_cnt.clone() if self.v_ov_cnt is not None else None,
            "idx_ov_cnt": self.idx_ov_cnt.clone() if self.idx_ov_cnt is not None else None,
        }
        if uniq:
            idx = torch.tensor(uniq, dtype=torch.long, device=self._device)
            snap["idx"] = idx
            snap["tail_k"] = self.tail_k.index_select(1, idx).clone()
            snap["tail_v"] = self.tail_v.index_select(1, idx).clone()
            snap["tail_len"] = self.tail_len.index_select(1, idx).clone()
            snap["open_page_raw"] = self.open_page_raw.index_select(1, idx).clone()
            snap["pending_ring"] = self._pending_ring.index_select(0, idx).clone()
        return snap

    def restore_step_state(self, snap: dict) -> None:
        """Restore pre-step overflow counters and active-request tails/rings without disturbing sibling requests."""
        if not snap:
            return
        if snap.get("k_ov_cnt") is not None and self.k_ov_cnt is not None:
            self.k_ov_cnt.copy_(snap["k_ov_cnt"])
            self.v_ov_cnt.copy_(snap["v_ov_cnt"])
            self.idx_ov_cnt.copy_(snap["idx_ov_cnt"])
        if snap.get("slots"):
            idx = snap["idx"]
            self.tail_k.index_copy_(1, idx, snap["tail_k"])
            self.tail_v.index_copy_(1, idx, snap["tail_v"])
            self.tail_len.index_copy_(1, idx, snap["tail_len"])
            self.open_page_raw.index_copy_(1, idx, snap["open_page_raw"])
            self._pending_ring.index_copy_(0, idx, snap["pending_ring"])

    def overflow_state_version(self) -> tuple[int, int, int, int, int, int]:
        """Monotonic version + live overflow slab pointers & capacities for CUDA-graph validity checks."""
        return (
            int(getattr(self, "_overflow_generation", 0)),
            int(self.k_ov_buf.data_ptr()) if self.k_ov_buf is not None else 0,
            int(self.v_ov_buf.data_ptr()) if self.v_ov_buf is not None else 0,
            int(self.idx_ov_buf.data_ptr()) if self.idx_ov_buf is not None else 0,
            int(getattr(self, "_max_kv_ov", 0)),
            int(getattr(self, "_max_idx_ov", 0)),
        )

    def expand_overflow_pools(self, *, min_factor: int = 2, need_kv: int = 0, need_idx: int = 0) -> None:
        """Grow pinned-host K/V and/or ZipIdx overflow slabs while preserving all committed entries bit-for-bit."""
        if self.k_ov_buf is None:
            return
        L = self._num_index_layers
        k_need = max(int(self.k_ov_cnt.max().item()), int(need_kv))
        v_need = max(int(self.v_ov_cnt.max().item()), int(need_kv))
        i_need = max(int(self.idx_ov_cnt.max().item()), int(need_idx))
        old_kv = int(self.k_ov_buf.shape[1])
        old_idx = int(self.idx_ov_buf.shape[1])
        changed = False
        try:
            if k_need > old_kv or v_need > old_kv or need_kv > 0:
                new_kv = max(old_kv * int(min_factor), max(k_need, v_need) + 1024)
                new_k = torch.empty((L, new_kv, 1024), dtype=torch.uint16, pin_memory=True)
                new_v = torch.empty((L, new_kv, 1024), dtype=torch.uint16, pin_memory=True)
                if old_kv > 0:
                    new_k[:, :old_kv].copy_(self.k_ov_buf)
                    new_v[:, :old_kv].copy_(self.v_ov_buf)
                self.k_ov_buf = new_k
                self.v_ov_buf = new_v
                self._max_kv_ov = new_kv
                changed = True
            if i_need > old_idx or need_idx > 0:
                new_idx = max(old_idx * int(min_factor), i_need + 512)
                new_i = torch.empty((L, new_idx, 2048), dtype=torch.uint16, pin_memory=True)
                if old_idx > 0:
                    new_i[:, :old_idx].copy_(self.idx_ov_buf)
                self.idx_ov_buf = new_i
                self._max_idx_ov = new_idx
                changed = True
        finally:
            if changed:
                if getattr(self, "_mb_ov_slabs", None) is not None:
                    active_idx = self._active_mb_ov
                    for mb_i, sl in enumerate(self._mb_ov_slabs):
                        if mb_i == active_idx:
                            sl["k_ov_buf"] = self.k_ov_buf
                            sl["v_ov_buf"] = self.v_ov_buf
                            sl["idx_ov_buf"] = self.idx_ov_buf
                            sl["max_kv"] = self._max_kv_ov
                            sl["max_idx"] = self._max_idx_ov
                        else:
                            # Keep sibling microbatch slabs synced to at least the new capacity
                            if sl["max_kv"] < self._max_kv_ov:
                                nk = torch.empty((L, self._max_kv_ov, 1024), dtype=torch.uint16, pin_memory=True)
                                nv = torch.empty((L, self._max_kv_ov, 1024), dtype=torch.uint16, pin_memory=True)
                                if sl["max_kv"] > 0:
                                    nk[:, : sl["max_kv"]].copy_(sl["k_ov_buf"])
                                    nv[:, : sl["max_kv"]].copy_(sl["v_ov_buf"])
                                sl["k_ov_buf"], sl["v_ov_buf"], sl["max_kv"] = nk, nv, self._max_kv_ov
                            if sl["max_idx"] < self._max_idx_ov:
                                ni = torch.empty((L, self._max_idx_ov, 2048), dtype=torch.uint16, pin_memory=True)
                                if sl["max_idx"] > 0:
                                    ni[:, : sl["max_idx"]].copy_(sl["idx_ov_buf"])
                                sl["idx_ov_buf"], sl["max_idx"] = ni, self._max_idx_ov
                self._overflow_generation += 1
                self._safe_kv_headroom = max(0, int(self._max_kv_ov * 0.75) - max(k_need, v_need))
                self._safe_idx_headroom = max(0, int(self._max_idx_ov * 0.75) - i_need)
                logger.warning_rank0(
                    f"ZipQSAKVCache expanded overflow slabs to kv={self._max_kv_ov}, idx={self._max_idx_ov} "
                    f"(gen={self._overflow_generation})"
                )

    def validate_rebuild(
        self, config, *, num_pages: int | None, target_moe: int, per_expert_bytes: int,
        baseline_free: int, weights_bytes: int, current_num_pages: int,
        extra_fixed_bytes: int = 0, extra_page_bytes: int = 0, extra_note: str = "", **targets,
    ) -> None:
        """Price the exact post-cap page count that rebuild_from_config will actually allocate."""
        _, _, page_size, _ = type(self).kv_cost(config)
        eff_pages = num_pages
        if eff_pages is not None:
            eff_pages = type(self).clamp_num_pages(
                eff_pages,
                tier=getattr(type(self), "_last_tier", "vram_zip"),
                target_tokens=int(getattr(type(self), "_last_target_tokens", 0) or 0),
                page_size=page_size,
            )
        super().validate_rebuild(
            config, num_pages=eff_pages, target_moe=target_moe, per_expert_bytes=per_expert_bytes,
            baseline_free=baseline_free, weights_bytes=weights_bytes, current_num_pages=current_num_pages,
            extra_fixed_bytes=extra_fixed_bytes, extra_page_bytes=extra_page_bytes, extra_note=extra_note, **targets,
        )

    def rebuild_from_config(self, config, num_pages: int, *, num_swa_pages: int | None = None) -> None:
        del num_swa_pages
        # Refresh tier & kv_reserve_tokens from config so direct rebuilds never read stale class state.
        type(self).kv_cost(config)
        self._free_pools()
        self._alloc_pools(num_pages)

    @property
    def allocated_num_pages(self) -> int:
        """Exact usable page count backed by the live KV/ZipIdx pools (excluding the +1 dummy page)."""
        return int(self._num_pages)

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        """Exact GPU VRAM bytes per 64-token page for ZipQSAKVCache under the active tier."""
        from freetoken.attention import AttnType

        num_req_slots = config.max_running_req + 1
        page_size = config.page_size
        target_tokens = max(int(getattr(config, "kv_reserve_tokens", 4096)), page_size)
        n_qsa = sum(s.num_layers for s in config.model_config.kv_cache_group_specs() if not s.is_swa)
        cls._last_moe_strategy = getattr(config, "moe_strategy", "")
        batch_size = max(1, int(getattr(config, "max_running_req", 1)))
        mcfg = config.model_config
        is_bf16 = _is_unquantized_bf16_model(mcfg)
        verify_width = max(1, 1 + int(getattr(config, "speculative_num_steps", 0) or 0))
        draft_gib = 1.6 if getattr(config, "speculative_draft_model_path", None) else 0.0
        cpu_threads = int(getattr(config, "moe_cpu_threads", 0) or 0) if cls._last_moe_strategy != "offload" else 0
        if cls._last_moe_strategy != "offload" and cpu_threads <= 0:
            cpu_threads = 40
        tier, planner_audit = resolve_zip_kv_tier_with_audit(
            target_tokens, cls._last_moe_strategy, num_attn_layers=n_qsa or 12,
            batch_size=batch_size, is_bf16=is_bf16, verify_width=verify_width,
            draft_gib=draft_gib, cpu_threads=cpu_threads,
        )
        cls._last_tier = tier
        cls._last_target_tokens = target_tokens
        cls._last_planner_audit = planner_audit
        per_page = 0
        fixed = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            L = spec.num_layers
            if tier == "vram_zip":
                # 16 blocks/page x 2 (K,V) x 2 heads x 1488 B + ZipIdx (2976 B)
                per_page += L * (16 * 2 * 2 * ZIPKV4_STRIDE + ZIPIDX_STRIDE)
            elif tier == "raw_host":
                # raw_host: uncompressed BF16 KV in pinned host RAM -> GPU pays raw BF16 Idx (16*128*2 = 4096 B/page/layer)
                per_page += L * 4096
            else:
                # host_zip: main ZipKV4 lives in pinned host RAM -> GPU pays ONLY ZipIdx (2976 B/page/layer!)
                per_page += L * ZIPIDX_STRIDE
            if spec.attn_type is AttnType.QSA:
                # Overflow buffers + staging + pending rings + open-page/tail (~24 MiB fixed!)
                fixed += L * (256 * 2048 * 2 + 64 * 4096) + (24 << 20 if tier in ("host_zip", "raw_host") else 8 << 20)
                if config.model_config.model_is_mrope:
                    per_page += _ROPE_POS_BYTES * page_size
        return per_page, fixed, page_size, 0

    def unit_bytes(self) -> tuple[int, int]:
        L = self._num_index_layers
        if self._tier == "vram_zip":
            per_page = L * (16 * 2 * 2 * ZIPKV4_STRIDE + ZIPIDX_STRIDE)
        elif self._tier == "raw_host":
            per_page = L * 4096
        else:
            per_page = L * ZIPIDX_STRIDE
        per_tok = per_page // self._page_size + (_ROPE_POS_BYTES if self._mrope else 0)
        return per_tok, 0

    def pending_ring(self, slot: int) -> torch.Tensor:
        return self._pending_ring[:, slot]

    @property
    def rope_positions(self) -> torch.Tensor:
        assert self._rope_positions is not None
        return self._rope_positions

    @property
    def cmp_scratch_base(self) -> int:
        return self._cmp_scratch_base

    @property
    def index_ratio(self) -> int:
        return self._index_ratio

    @property
    def index_head_dim(self) -> int:
        return self._index_head_dim

    @property
    def ring_capacity(self) -> int:
        return self._ring_capacity

    @property
    def num_req_slots(self) -> int:
        return self._num_req_slots

    @property
    def tier(self) -> str:
        return self._tier

    @property
    def kv_format(self) -> KVFormat:
        return self._kv_format

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_model_layers

    # Unused raw-pool abstract methods (never called by ZipQSASparseAttnBackend)
    def k_cache(self, index: int) -> torch.Tensor:
        return self.k_zip_pool[self._layer_to_slot[index]]

    def v_cache(self, index: int) -> torch.Tensor:
        return self.v_zip_pool[self._layer_to_slot[index]]

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        pass  # handled inside ZipQSASparseAttnBackend with ZipKV4 compression!

    # ----- Unified CUDA VMM Per-Page Hybrid (vram_zip <-> host_zip) Elastic Pool API -----
    def hybrid_args(self, slot: int) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self._vmm_hybrid_active:
            return self.host_k_zip_pool[slot], self.host_v_zip_pool[slot], self.page_vram_slot
        return None, None, None

    @property
    def vram_pages_per_quantum(self) -> int:
        if not self._vmm_hybrid_active or self._vmm_pool is None:
            return 0
        return max(1, int(self._vmm_pool.slab_bytes // self._vmm_page_bytes))

    @property
    def vram_slabs_per_quantum(self) -> int:
        return 2 * self._num_index_layers

    @property
    def vram_kv_capacity_pages(self) -> int:
        if not self._vmm_hybrid_active or self._vmm_pool is None:
            return int(self._num_pages) if self._tier == "vram_zip" else 0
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

    def get_page_vram_slot(self, phys_page: int) -> int:
        if not self._vmm_hybrid_active:
            return -1
        p = int(phys_page)
        if 0 <= p < len(self._page_vram_slot_cpu):
            return self._page_vram_slot_cpu[p]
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
    ) -> None:
        """Upgrade this ZipQSAKVCache into a Per-Page Hybrid VMM (vram_zip <-> host_zip) pool.

        Reserves fixed strided VA regions ``kv.k_zip`` and ``kv.v_zip`` (per-layer base pointers
        NEVER change -> 0 CUDA Graph recaptures!) and backs cold/overflow pages in Pinned Host RAM.
        """
        if self._tier == "raw_host" or self._vmm_hybrid_active:
            return
        L = self._num_index_layers
        dev = self._device
        phys_pages = self._num_pages + 1
        blks_per_page = self._page_size // self._index_ratio
        phys_blocks = phys_pages * blks_per_page
        slab_bytes = int(vmm_pool.slab_bytes)
        page_bytes = blks_per_page * 2 * ZIPKV4_STRIDE  # 47,616 B per layer per K or V
        self._vmm_page_bytes = page_bytes

        # 1. Reuse existing Pinned Host pool (zero reallocation!) or create one if started as vram_zip
        if self._tier == "host_zip" and self.k_zip_pool is not None and not self.k_zip_pool.is_cuda:
            self.host_k_zip_pool = self.k_zip_pool
            self.host_v_zip_pool = self.v_zip_pool
        else:
            self.k_zip_pool = None
            self.v_zip_pool = None
            gc.collect()
            torch.cuda.empty_cache()
            self.host_k_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, pin_memory=True)
            self.host_v_zip_pool = torch.zeros((L, phys_blocks, 2, ZIPKV4_STRIDE), dtype=torch.uint8, pin_memory=True)

        if self._stage_k_zip is None:
            self._stage_k_zip = torch.empty((8192, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)
            self._stage_v_zip = torch.empty((8192, ZIPKV4_STRIDE), dtype=torch.uint8, device=dev)

        # 2. Reserve fixed per-layer strided VA regions in UnifiedVMMPool
        max_pool_q = max(1, vmm_pool.total_slabs // (2 * L))
        if max_vram_pages is not None:
            cap_pages = min(phys_pages, max(1, int(max_vram_pages)))
            layer_va_slabs = max(1, min(max_pool_q, math.ceil((cap_pages * page_bytes) / slab_bytes)))
        else:
            need_all_slabs = math.ceil((phys_pages * page_bytes) / slab_bytes)
            layer_va_slabs = max(1, min(max_pool_q, need_all_slabs))

        init_q = max(1, min(int(initial_vram_quanta), layer_va_slabs, vmm_pool.free_slabs // (2 * L)))
        k_reg = vmm_pool.reserve_region("kv.k_zip", L * layer_va_slabs * slab_bytes)
        v_reg = vmm_pool.reserve_region("kv.v_zip", L * layer_va_slabs * slab_bytes)
        vmm_pool.map_strided_layers("kv.k_zip", L, layer_va_slabs, 0, init_q)
        vmm_pool.map_strided_layers("kv.v_zip", L, layer_va_slabs, 0, init_q)

        layer_stride_b = layer_va_slabs * slab_bytes
        max_vram_blks = layer_stride_b // (2 * ZIPKV4_STRIDE)
        self.k_zip_pool = k_reg.tensor_u8().as_strided(
            (L, max_vram_blks, 2, ZIPKV4_STRIDE),
            (layer_stride_b, 2 * ZIPKV4_STRIDE, ZIPKV4_STRIDE, 1),
        )
        self.v_zip_pool = v_reg.tensor_u8().as_strided(
            (L, max_vram_blks, 2, ZIPKV4_STRIDE),
            (layer_stride_b, 2 * ZIPKV4_STRIDE, ZIPKV4_STRIDE, 1),
        )

        # Zero ONLY initially mapped prefix per layer (never touch unmapped tail VA!)
        init_blks = (init_q * slab_bytes) // (2 * ZIPKV4_STRIDE)
        for l in range(L):
            self.k_zip_pool[l, :init_blks].zero_()
            self.v_zip_pool[l, :init_blks].zero_()

        self._vmm_pool = vmm_pool
        self._vmm_k_reg = k_reg
        self._vmm_v_reg = v_reg
        self._vmm_layer_va_slabs = layer_va_slabs
        self._vmm_mapped_slabs_per_layer = init_q
        self._vmm_hybrid_active = True
        self._tier = "vmm_hybrid"

        init_cap = self.vram_kv_capacity_pages
        self.page_vram_slot = torch.full((phys_pages,), -1, dtype=torch.int32, device=dev)
        self._page_vram_slot_cpu = [-1] * phys_pages
        self._vram_slot_owner = [-1] * init_cap
        self._vram_free_slots = list(range(init_cap))
        heapq.heapify(self._vram_free_slots)
        self._vram_used_count = 0
        self._host_used_pages = set()
        logger.info_rank0(
            f"ZipQSAKVCache [vmm_hybrid]: init_vram={init_cap}p ({init_cap * self._page_size} tok, "
            f"{init_q * 2 * L * slab_bytes / 2**20:.0f} MiB), max_va={layer_va_slabs * self.vram_pages_per_quantum}p, "
            f"host_backing={self._num_pages}p ({self._num_pages * self._page_size} tok)"
        )

    def bind_pages_to_vram_or_host(self, pages: Sequence[int]) -> tuple[int, int]:
        """Assign each newly allocated physical page to a low VRAM slot (if free) or Host RAM (-1)."""
        if not self._vmm_hybrid_active:
            return 0, 0
        updates: list[tuple[int, int]] = []
        n_vram = 0
        n_host = 0
        n_tot = len(self._page_vram_slot_cpu)
        for raw_p in pages:
            p = int(raw_p)
            if p < 0 or p >= n_tot:
                continue
            if self._page_vram_slot_cpu[p] >= 0:
                continue
            if self._vram_free_slots:
                vslot = heapq.heappop(self._vram_free_slots)
                self._page_vram_slot_cpu[p] = vslot
                self._vram_slot_owner[vslot] = p
                self._vram_used_count += 1
                self._host_used_pages.discard(p)
                updates.append((p, vslot))
                n_vram += 1
            else:
                self._host_used_pages.add(p)
                n_host += 1
        if updates:
            self._sync_page_vram_slots_gpu(updates)
        return n_vram, n_host

    def unbind_freed_pages(self, pages: Sequence[int]) -> int:
        """Release VRAM slot ownership for freed physical pages (0 bytes copied)."""
        if not self._vmm_hybrid_active:
            return 0
        updates: list[tuple[int, int]] = []
        n_tot = len(self._page_vram_slot_cpu)
        freed = 0
        for raw_p in pages:
            p = int(raw_p)
            if p < 0 or p >= n_tot:
                continue
            self._host_used_pages.discard(p)
            vslot = self._page_vram_slot_cpu[p]
            if vslot >= 0:
                self._page_vram_slot_cpu[p] = -1
                if vslot < len(self._vram_slot_owner):
                    self._vram_slot_owner[vslot] = -1
                    heapq.heappush(self._vram_free_slots, vslot)
                self._vram_used_count = max(0, self._vram_used_count - 1)
                updates.append((p, -1))
                freed += 1
        if updates:
            self._sync_page_vram_slots_gpu(updates)
        return freed

    def grow_vram_quanta(self, quanta: int) -> int:
        """Map ``quanta`` additional slabs/layer into fixed-VA ``kv.k_zip`` & ``kv.v_zip``."""
        if not self._vmm_hybrid_active or quanta <= 0:
            return 0
        old_s = self._vmm_mapped_slabs_per_layer
        new_s = min(self._vmm_layer_va_slabs, old_s + int(quanta))
        if new_s <= old_s:
            return 0
        L = self._num_index_layers
        old_cap = self.vram_kv_capacity_pages
        self._vmm_pool.map_strided_layers("kv.k_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_pool.map_strided_layers("kv.v_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        # Zero newly mapped slabs (may be recycled from MoE weight banks): prevents stale non-zero
        # bytes on partial-page trailing blocks from decoding as bogus ZipKV4 overflow indices!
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
        """Demote up to ``count`` highest-slot cold (non-protected) VRAM pages to Pinned Host RAM."""
        if not self._vmm_hybrid_active or count <= 0:
            return 0
        prot = protected_pages or set()
        victims: list[tuple[int, int]] = []  # (vslot, phys_page)
        for vslot in range(len(self._vram_slot_owner) - 1, -1, -1):
            p = self._vram_slot_owner[vslot]
            if p >= 0 and p not in prot:
                victims.append((vslot, p))
                if len(victims) >= count:
                    break
        if not victims:
            return 0
        ext = load_zip_kv_ext()
        blks_per_page = self._page_size // self._index_ratio
        src_t = torch.tensor([v[0] for v in victims], dtype=torch.int32, device=self._device)
        dst_t = torch.tensor([v[1] for v in victims], dtype=torch.int32, device=self._device)
        ext.zipkv4_migrate_vram_pages(
            self.k_zip_pool, self.v_zip_pool,
            self.host_k_zip_pool, self.host_v_zip_pool,
            src_t, dst_t, blks_per_page,
        )
        updates: list[tuple[int, int]] = []
        for vslot, p in victims:
            self._vram_slot_owner[vslot] = -1
            self._page_vram_slot_cpu[p] = -1
            heapq.heappush(self._vram_free_slots, vslot)
            self._vram_used_count = max(0, self._vram_used_count - 1)
            self._host_used_pages.add(p)
            updates.append((p, -1))
        self._sync_page_vram_slots_gpu(updates)
        return len(victims)

    def shrink_vram_to_pages(self, target_pages: int, *, protected_pages: set[int] | None = None) -> int:
        """Compact active tail pages D2D, demote cold tail pages D2H, and unmap freed tail slabs."""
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

        prot = protected_pages or set()
        tail_hot: list[tuple[int, int]] = []
        tail_cold: list[tuple[int, int]] = []
        for vslot in range(new_cap, old_cap):
            p = self._vram_slot_owner[vslot]
            if p < 0:
                continue
            if p in prot:
                tail_hot.append((vslot, p))
            else:
                tail_cold.append((vslot, p))

        low_free: list[int] = [s for s in range(new_cap) if self._vram_slot_owner[s] < 0]
        demote_list: list[tuple[int, int]] = list(tail_cold)

        # If hot tail pages exceed free low slots, demote cold low slots first so hot pages stay in VRAM
        if len(tail_hot) > len(low_free):
            need_low = len(tail_hot) - len(low_free)
            for s in range(new_cap - 1, -1, -1):
                p = self._vram_slot_owner[s]
                if p >= 0 and p not in prot:
                    demote_list.append((s, p))
                    low_free.append(s)
                    if len(low_free) >= len(tail_hot):
                        break

        # If target_pages < total protected pages, overflow excess tail_hot safely to Host RAM
        compact_pairs: list[tuple[int, int, int]] = []  # (src_vslot, dst_vslot, phys_page)
        low_free.sort()
        for idx, (src_vs, p) in enumerate(tail_hot):
            if idx < len(low_free):
                compact_pairs.append((src_vs, low_free[idx], p))
            else:
                demote_list.append((src_vs, p))

        ext = load_zip_kv_ext()
        blks_per_page = self._page_size // self._index_ratio
        updates: list[tuple[int, int]] = []

        # Step 1: D2H demote cold/overflow pages to Host RAM in 1 kernel launch
        if demote_list:
            src_d = torch.tensor([v[0] for v in demote_list], dtype=torch.int32, device=self._device)
            dst_d = torch.tensor([v[1] for v in demote_list], dtype=torch.int32, device=self._device)
            ext.zipkv4_migrate_vram_pages(
                self.k_zip_pool, self.v_zip_pool,
                self.host_k_zip_pool, self.host_v_zip_pool,
                src_d, dst_d, blks_per_page,
            )
            for vslot, p in demote_list:
                self._vram_slot_owner[vslot] = -1
                self._page_vram_slot_cpu[p] = -1
                self._vram_used_count = max(0, self._vram_used_count - 1)
                self._host_used_pages.add(p)
                updates.append((p, -1))

        # Step 2: D2D compact active hot tail pages into disjoint low slots [0, new_cap) in 1 launch
        if compact_pairs:
            src_c = torch.tensor([c[0] for c in compact_pairs], dtype=torch.int32, device=self._device)
            dst_c = torch.tensor([c[1] for c in compact_pairs], dtype=torch.int32, device=self._device)
            ext.zipkv4_migrate_vram_pages(
                self.k_zip_pool, self.v_zip_pool,
                self.k_zip_pool, self.v_zip_pool,
                src_c, dst_c, blks_per_page,
            )
            for src_vs, dst_vs, p in compact_pairs:
                self._vram_slot_owner[src_vs] = -1
                self._vram_slot_owner[dst_vs] = p
                self._page_vram_slot_cpu[p] = dst_vs
                updates.append((p, dst_vs))

        if updates:
            self._sync_page_vram_slots_gpu(updates)

        # Step 3: Synchronize before unmapping physical VMM slabs so no kernel still touches tail VA
        torch.cuda.synchronize(self._device)
        L = self._num_index_layers
        self._vmm_pool.unmap_strided_layers("kv.k_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_pool.unmap_strided_layers("kv.v_zip", L, self._vmm_layer_va_slabs, old_s, new_s)
        self._vmm_mapped_slabs_per_layer = new_s
        self._vram_slot_owner = self._vram_slot_owner[:new_cap]
        self._vram_free_slots = [s for s, owner in enumerate(self._vram_slot_owner) if owner < 0]
        heapq.heapify(self._vram_free_slots)
        return old_cap - new_cap


class ZipQSASparseAttnBackend(QSASparseAttnBackend):
    """QSA Sparse Attention Backend operating natively on lossless ``ZipKV4`` + ``ZipIdx`` (VRAM or Pinned Host)."""

    _supports_verify_cuda_graph: bool = True

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        from .qsa_sparse import _LOGITS_WORKSPACE_BYTES

        rpr = max(1, int(rows_per_req))
        prev_bs = max(self.capture_bs) if self.capture_bs else 0
        self.capture_bs = sorted(set(self.capture_bs) | set(bs_list))
        self._capture_rows_per_req = rpr
        max_bs = max(self.capture_bs)
        rows = max_bs * rpr
        width = get_global_ctx().page_table.shape[1]
        pages = -(-width // self.page_size)
        columns = pages * self.cmp_page_size
        chunk = max(1, min(rows, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1)))
        topk_scratch = self._topk_scratch_width(columns)

        def _ensure_buf(name: str, shape: tuple[int, ...], dtype: torch.dtype, zero: bool = False) -> None:
            cur = self._graph.get(name)
            if cur is not None and cur.dtype == dtype and len(cur.shape) == len(shape):
                if all(cur.shape[d] >= shape[d] for d in range(len(shape))) and cur.shape[1:] == shape[1:]:
                    return
            self._graph[name] = (
                torch.zeros(shape, dtype=dtype, device=self.device)
                if zero
                else torch.empty(shape, dtype=dtype, device=self.device)
            )

        _ensure_buf("block_table", (max_bs, pages), torch.int32, zero=True)
        _ensure_buf("kvlen", (max_bs,), torch.int32, zero=True)
        _ensure_buf("table_idx", (max_bs,), torch.int32, zero=True)
        _ensure_buf("logits", (chunk, columns), torch.float32)
        _ensure_buf("visible", (rows,), torch.int32)
        _ensure_buf("blocks", (rows, self.block_topk), torch.int32)
        _ensure_buf("indices", (rows, self.select_width), torch.int32)
        _ensure_buf("pooled", (rows, self.index_head_dim), self.dtype)
        _ensure_buf("first_pos", (rows,), torch.int32)
        _ensure_buf("q_index", (rows, self.index_heads, self.index_head_dim), self.dtype)
        if topk_scratch:
            _ensure_buf("topk_scratch", (max(chunk, rpr, max_bs), topk_scratch), torch.int32)

        # Static decode scratch for B>=1 batched decode & MTP ChainGraphs
        _ensure_buf("cmp_dec_b", (max_bs, self.index_head_dim), self.dtype)
        _ensure_buf("logits_b", (max_bs, columns), torch.float32)
        _ensure_buf("visible_b", (max_bs,), torch.int32)
        _ensure_buf("blocks_b", (max_bs, self.block_topk), torch.int32)
        _ensure_buf("dec_out_b", (max_bs, self.num_qo_heads, 256), self.dtype)

        # Static verify scratch (per-request Ki rows, reused across B requests)
        v_rows = max(rpr, 16)
        _ensure_buf("logits_v", (v_rows, columns), torch.float32)
        _ensure_buf("visible_v", (v_rows,), torch.int32)
        _ensure_buf("blocks_v", (v_rows, self.block_topk), torch.int32)

        # Per-rows_per_req immutable routing tables so spec_adaptive_k multi-runner never clobbers!
        t2r_cur, cu_cur = self._graph_rpr.get(rpr, (None, None))
        if t2r_cur is None or t2r_cur.numel() < rows or max_bs > prev_bs:
            t2r = torch.arange(max_bs, dtype=torch.int32, device=self.device).repeat_interleave(rpr)
            cu = torch.arange(max_bs + 1, dtype=torch.int32, device=self.device) * rpr
            self._graph_rpr[rpr] = (t2r, cu)
        self._graph["token_to_req"], self._graph["cu_seqlens"] = self._graph_rpr[rpr]

        # Ensure split-K decode scratch covers max_bs without lazy alloc inside graph
        need_splits = max(128, max_bs * min(64, max(4, 128 // max(1, max_bs))))
        if self._partial_out.shape[0] < need_splits:
            self._partial_out = torch.empty((need_splits, self.num_qo_heads, 256), dtype=torch.float32, device=self.device)
            self._partial_lse = torch.empty((need_splits, self.num_qo_heads), dtype=torch.float32, device=self.device)

        # Pre-allocate ALL verify rollback & staging buffers before CUDA Graph capture
        if rpr > 1:
            self._ensure_verify_buffers(rows, max_bs)

    def _stage_decode(
        self, md: QSASparseMetadata, bs: int, table_idx: torch.Tensor, *, rows_per_req: int | None = None
    ) -> None:
        rpr = int(rows_per_req if rows_per_req is not None else self._capture_rows_per_req)
        self._graph["block_table"][:bs].copy_(
            self._block_base_view().index_select(0, table_idx) // self.page_size
        )
        self._graph["kvlen"][:bs].copy_(md.kv_len_cpu.to(self.device, non_blocking=True))
        self._graph["table_idx"][:bs].copy_(table_idx)
        md.block_table = self._graph["block_table"][:bs]
        md.seq_lens = self._graph["kvlen"][:bs]
        md.ring_slots = self._graph["table_idx"][:bs]
        t2r, cu = self._graph_rpr.get(rpr, (self._graph["token_to_req"], self._graph["cu_seqlens"]))
        md.token_to_req = t2r[: bs * rpr]
        md.cu_seqlens = cu[: bs + 1]

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        bs = batch.size
        rpr = int(getattr(batch, "rows_per_req", None) or self._capture_rows_per_req)
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(md, bs, dummy, rows_per_req=rpr)

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        assert batch.active_table_idx is not None, "graph batch is missing its page-table rows"
        bs = batch.padded_size
        rpr = int(getattr(batch, "rows_per_req", None) or 1)
        self._stage_decode(md, bs, batch.active_table_idx.to(torch.int64), rows_per_req=rpr)
        if getattr(batch, "phase", None) == "verify" or rpr > 1:
            padded_reqs = getattr(batch, "padded_reqs", None) or getattr(batch, "reqs", None) or []
            self._last_verify_T = bs * rpr
            self._last_verify_spans = [
                (bi * rpr, (bi + 1) * rpr, int(padded_reqs[bi].table_idx) if bi < len(padded_reqs) else bi)
                for bi in range(bs)
            ]

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph_rpr = {}
        self.capture_bs = []

    def __init__(self, config) -> None:
        args = config.qwen4_args
        assert args is not None
        self.head_dim = config.head_dim
        self.num_qo_heads = int(config.num_qo_heads)
        self.index_heads = args.index_n_heads
        self.token_topk = args.index_budget
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, ZipQSAKVCache), (
            f"ZipQSASparseAttnBackend requires ZipQSAKVCache, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.dtype = self.kvcache.dtype
        self.index_head_dim = self.kvcache.index_head_dim
        self.ratio = self.kvcache.index_ratio
        self.ring_capacity = self.kvcache.ring_capacity
        self.page_size = get_global_ctx().page_size
        self.cmp_page_size = self.page_size // self.ratio
        self.block_topk = self.token_topk // self.ratio
        self.select_width = self.token_topk + self.ratio - 1

        group = self._qsa_group(config)
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self.rotary_config = group.rotary_config
        self._index_cos_sin: torch.Tensor | None = None
        self._section_table: torch.Tensor | None = None
        if group.rotary_config.mrope_section is not None:
            from freetoken.layers.rotary import build_section_table
            self._section_table = build_section_table(
                tuple(group.rotary_config.mrope_section), group.rotary_config.mrope_layout
            ).to(self.device)

        from .qsa_sparse import _resolve_block_topk
        self._block_topk_kernel = _resolve_block_topk()
        self._ext = load_zip_kv_ext()
        if self._block_topk_kernel is not None and hasattr(self._ext, "zip_qsa_block_topk"):
            logger.info_rank0("qsa_sparse block top-k: cuda zip_qsa_block_topk (256-bin warp-aggregated, exact)")
        self._graph: dict[str, torch.Tensor] = {}
        self._graph_rpr: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.capture_bs: List[int] = []
        self._capture_rows_per_req = 1
        # Reusable decode Flash-Decoding split buffers (128 splits = 256 CTAs = 2 CTAs/SM -> 2x occupancy & PCIe MLP!)
        self._partial_out = torch.empty((128, self.num_qo_heads, 256), dtype=torch.float32, device=self.device)
        self._partial_lse = torch.empty((128, self.num_qo_heads), dtype=torch.float32, device=self.device)
        self._dec_out = torch.empty((self.num_qo_heads, 256), dtype=self.dtype, device=self.device)
        self._dec_cmp_tmp = torch.empty((2, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._dec_cmp_dest0 = torch.zeros((1,), dtype=torch.int32, device=self.device)

    def _avail_vram_bytes(self) -> int:
        """Total reusable GPU VRAM = CUDA driver free + PyTorch allocator cached-free.

        Under ``expandable_segments:True``, ``torch.cuda.mem_get_info()[0]`` can report near-zero
        driver-free VRAM while PyTorch still holds gigabytes of reusable cached blocks; counting
        both prevents false-alarm window halving and ``empty_cache()`` sync storms.
        """
        free_drv = int(torch.cuda.mem_get_info(self.device)[0])
        free_cached = max(
            0,
            int(torch.cuda.memory_reserved(self.device)) - int(torch.cuda.memory_allocated(self.device)),
        )
        return free_drv + free_cached

    def _top_blocks(
        self,
        logits: torch.Tensor,
        visible: torch.Tensor,
        blocks: torch.Tensor,
    ) -> None:
        """Exact CUDA 256-bin warp-aggregated block top-k (12-20x faster than Triton for <=128K ctx)."""
        if (
            self._block_topk_kernel is not None
            and hasattr(self._ext, "zip_qsa_block_topk")
            and logits.is_cuda
            and logits.dtype == torch.float32
            and int(logits.shape[1]) <= 32768
        ):
            self._ext.zip_qsa_block_topk(logits.contiguous(), visible.contiguous(), blocks)
            return
        super()._top_blocks(logits, visible, blocks)

    # ----- Decode fast path (100% CUDA-graph safe, zero host sync!) -----
    def _decode_step(
        self,
        q: torch.Tensor,            # [24, 256]
        k: torch.Tensor,            # [2, 256]
        v: torch.Tensor,            # [2, 256]
        q_idx_normed: torch.Tensor, # [4, 128] (post-norm + post-rope!)
        k_idx_raw: torch.Tensor,    # [1, 128] (pre-norm, pre-rope)
        gate: torch.Tensor | None,  # [24, 256] or None
        k_norm_weight: torch.Tensor,
        eps: float,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        from freetoken.kernel.triton.qsa import qsa_compress_groups, qsa_index_norm_rope, qsa_store_rows

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        kv = self.kvcache
        ext = self._ext

        if md.block_table is None:
            self._snapshot_decode(md, batch)
        if slot == 0 or md.cmp_rows is None:
            self._plan_index_writes(md, batch)

        capturing = torch.cuda.is_current_stream_capturing()
        rslot = 0 if capturing else (int(batch.padded_reqs[0].table_idx) if getattr(batch, "padded_reqs", None) else 0)

        if kv.tier == "raw_host":
            from freetoken.kernel.triton.qsa import qsa_mqa_paged
            ext.raw_qsa_append_decode(
                k.view(2, 256), v.view(2, 256), batch.out_loc[:1],
                kv.tail_k[slot, rslot], kv.tail_v[slot, rslot], kv.tail_len[slot, rslot : rslot + 1],
                kv.k_raw_pool[slot], kv.v_raw_pool[slot],
            )
            ring = kv.pending_ring(slot)
            pooled = self._scratch("pooled", 1, self.index_head_dim, dtype=self.dtype)
            first = self._scratch("first_pos", 1, dtype=torch.int32)
            qsa_compress_groups(
                k_idx_raw.view(1, self.index_head_dim), ring,
                md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
                self.ratio, pooled, first,
            )
            if md.k_rope_cache is None:
                rope_pos, rope_cache = first, self._index_rope_cache()
            else:
                rope_pos, rope_cache = md.rope_rows, md.k_rope_cache
            qsa_index_norm_rope(
                pooled, rope_pos, rope_cache, k_norm_weight, eps,
                self._dec_cmp_tmp, dest_rows=self._dec_cmp_dest0,
            )
            qsa_store_rows(ring, md.ring_rows, k_idx_raw.view(1, self.index_head_dim))
            ext.raw_idx_append_decode(self._dec_cmp_tmp[0], batch.out_loc[:1], kv.idx_raw_pool[slot])
            columns = md.block_table.shape[1] * self.cmp_page_size
            logits = self._scratch("logits", 1, columns, dtype=torch.float32)
            visible = self._scratch("visible", 1, dtype=torch.int32)
            blocks = self._scratch("blocks", 1, self.block_topk, dtype=torch.int32)
            qsa_mqa_paged(
                q_idx_normed.view(1, self.index_heads, self.index_head_dim),
                kv.idx_raw_pool[slot], md.block_table[:1],
                md.token_to_req[:1], md.positions[:1], md.seq_lens[:1],
                self.ratio, logits, visible,
            )
            self._top_blocks(logits, visible, blocks)
            ext.raw_qsa_sparse_attend(
                q.view(self.num_qo_heads, 256), blocks[0], md.block_table[0],
                kv.k_raw_pool[slot], kv.v_raw_pool[slot],
                self._partial_out, self._partial_lse, self._dec_out,
                gate.view(self.num_qo_heads, 256) if gate is not None else None,
                kv.tail_k[slot, rslot, :3], kv.tail_v[slot, rslot, :3], kv.tail_len[slot, rslot : rslot + 1],
            )
            return self._dec_out.view(1, self.num_qo_heads, 256)

        # 1. Single-token ZipKV4 append + auto-encode on (out_loc % 4 == 3), device-indexed by md.ring_slots[:1]
        hk, hv, pvs = kv.hybrid_args(slot)
        rslots = md.ring_slots[:1]
        ext.zipkv4_append_decode_batched(
            k.view(1, 2, 256), v.view(1, 2, 256), batch.out_loc[:1], rslots,
            kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
            kv.k_zip_pool[slot], kv.v_zip_pool[slot],
            kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
            hk, hv, pvs, 4,
        )

        # 2. Update pending ring + compress closing 4-token index group + auto-close 64-tok ZipIdx page!
        ring = kv.pending_ring(slot)
        pooled = self._scratch("pooled", 1, self.index_head_dim, dtype=self.dtype)
        first = self._scratch("first_pos", 1, dtype=torch.int32)
        qsa_compress_groups(
            k_idx_raw.view(1, self.index_head_dim), ring,
            md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
            self.ratio, pooled, first,
        )
        if md.k_rope_cache is None:
            rope_pos, rope_cache = first, self._index_rope_cache()
        else:
            rope_pos, rope_cache = md.rope_rows, md.k_rope_cache
        qsa_index_norm_rope(
            pooled, rope_pos, rope_cache, k_norm_weight, eps,
            self._dec_cmp_tmp, dest_rows=self._dec_cmp_dest0,
        )
        qsa_store_rows(ring, md.ring_rows, k_idx_raw.view(1, self.index_head_dim))
        ext.zipidx_append_and_close_decode_batched(
            self._dec_cmp_tmp[:1], batch.out_loc[:1], rslots,
            kv.open_page_raw[slot], kv.zip_idx_pool[slot],
            kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
        )

        # 3. Fused Register-Resident ZipIdx QSA Block Score + Top-512 (device-indexed by md.ring_slots[:1])
        columns = md.block_table.shape[1] * self.cmp_page_size
        logits = self._scratch("logits", 1, columns, dtype=torch.float32)
        visible = self._scratch("visible", 1, dtype=torch.int32)
        blocks = self._scratch("blocks", 1, self.block_topk, dtype=torch.int32)
        ext.zip_qsa_mqa_score_batched(
            q_idx_normed.view(1, self.index_heads, self.index_head_dim),
            kv.zip_idx_pool[slot], kv.idx_ov_buf[slot],
            md.block_table[:1], md.seq_lens[:1], rslots,
            logits, visible, 1, kv.open_page_raw[slot],
        )
        self._top_blocks(logits, visible, blocks)

        # 4. Fused Tiered VRAM/Pinned-Host ZipKV4 Sparse GQA Attend (+ inline * sigmoid(gate)!)
        nsplits = min(128, int(self._partial_out.shape[0]))
        ext.zip_qsa_sparse_attend_batched(
            q.view(1, self.num_qo_heads, 256), blocks, md.block_table[:1], rslots,
            kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
            self._partial_out[:nsplits].view(1, nsplits, self.num_qo_heads, 256),
            self._partial_lse[:nsplits].view(1, nsplits, self.num_qo_heads),
            self._dec_out.view(1, self.num_qo_heads, 256),
            gate.view(1, self.num_qo_heads, 256) if gate is not None else None,
            kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
            hk, hv, pvs, 4,
        )
        return self._dec_out.view(1, self.num_qo_heads, 256)

    # ----- Speculative Verify path (B_req >= 1, arbitrary nonzero table_idx, CUDA-graph safe + exact rollback!) -----
    def _ensure_verify_buffers(self, T: int, B: int = 1) -> None:
        L = len(self._idx_slot)
        t_cap = max(T, getattr(self, "_v_cap", 0), 16)
        b_cap = max(B, getattr(self, "_v_bcap", 0), 4)
        # Always check current kvcache._stage_k_zip size (since rebuild_runtime_cache replaces self.kvcache!)
        # Union verify supports Ki <= 16 (total <= 16 * 512 = 8192 unique blocks -> 16384 1-head rows!)
        need_stage_rows = min(16384, max(8192, min(t_cap, 16) * self.block_topk * 2))
        if self.kvcache.tier in ("host_zip", "vmm_hybrid") and (
            self.kvcache._stage_k_zip is None or self.kvcache._stage_k_zip.shape[0] < need_stage_rows
        ):
            self.kvcache._stage_k_zip = torch.empty((need_stage_rows, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
            self.kvcache._stage_v_zip = torch.empty((need_stage_rows, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
        if (
            getattr(self, "_v_cap", 0) >= T
            and getattr(self, "_v_bcap", 0) >= B
            and getattr(self, "_v_rslots_i64", None) is not None
            and getattr(self, "_v_unique_qmask", None) is not None
            and getattr(self, "_v_batched_u_cnt", None) is not None
        ):
            return
        self._v_cap = t_cap
        self._v_bcap = b_cap
        self._vsnap_tail_k = torch.zeros((L, b_cap, 4, 2, 256), dtype=self.dtype, device=self.device)
        self._vsnap_tail_v = torch.zeros((L, b_cap, 4, 2, 256), dtype=self.dtype, device=self.device)
        self._vsnap_tail_len = torch.zeros((L, b_cap), dtype=torch.int32, device=self.device)
        self._vsnap_open = torch.zeros((L, b_cap, 16, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._vsnap_ring = torch.zeros((L, b_cap, self.ring_capacity, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._vsnap_k_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=self.device)
        self._vsnap_v_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=self.device)
        self._vsnap_idx_ov_cnt = torch.zeros((L, 1), dtype=torch.int32, device=self.device)
        self._vsave_k = torch.zeros((L, t_cap, 2, 256), dtype=self.dtype, device=self.device)
        self._vsave_v = torch.zeros((L, t_cap, 2, 256), dtype=self.dtype, device=self.device)
        self._vsave_cmp = torch.zeros((L, t_cap, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._vsave_idx_k = torch.zeros((L, t_cap, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._vsave_pos = torch.zeros((L, t_cap), dtype=torch.int32, device=self.device)
        self._vsave_loc = torch.zeros((L, t_cap), dtype=torch.int32, device=self.device)
        self._verify_out = torch.empty((t_cap, self.num_qo_heads, 256), dtype=self.dtype, device=self.device)
        self._verify_cmp_tmp = torch.empty((t_cap, self.index_head_dim), dtype=self.dtype, device=self.device)
        self._v_tail_k_all = torch.empty((t_cap, 3, 2, 256), dtype=self.dtype, device=self.device)
        self._v_tail_v_all = torch.empty((t_cap, 3, 2, 256), dtype=self.dtype, device=self.device)
        self._v_tail_len_all = torch.empty((t_cap,), dtype=torch.int32, device=self.device)
        v_partial_rows = max(t_cap * 32, 512)
        self._v_partial_out = torch.empty((v_partial_rows, self.num_qo_heads, 256), dtype=torch.float32, device=self.device)
        self._v_partial_lse = torch.empty((v_partial_rows, self.num_qo_heads), dtype=torch.float32, device=self.device)
        self._v_blocks_remap = torch.empty((t_cap, self.block_topk), dtype=torch.int32, device=self.device)
        self._v_unique_phys = torch.empty((t_cap * self.block_topk,), dtype=torch.int32, device=self.device)
        self._v_unique_qmask = torch.empty((t_cap * self.block_topk,), dtype=torch.uint16, device=self.device)
        self._v_u_cnt = torch.zeros((1,), dtype=torch.int32, device=self.device)
        max_u_per_req = 16 * self.block_topk
        self._v_batched_u_phys = torch.empty((b_cap, max_u_per_req), dtype=torch.int32, device=self.device)
        self._v_batched_u_qmask = torch.empty((b_cap, max_u_per_req), dtype=torch.uint16, device=self.device)
        self._v_batched_u_cnt = torch.zeros((b_cap,), dtype=torch.int32, device=self.device)
        self._v_rslots_i64 = torch.zeros((b_cap,), dtype=torch.int64, device=self.device)
        self._v_seq_lens_all = torch.zeros((t_cap,), dtype=torch.int32, device=self.device)
        if not hasattr(self, "_last_verify_T"):
            self._last_verify_T = 0
        if not hasattr(self, "_last_verify_spans"):
            self._last_verify_spans: list[tuple[int, int, int]] = []

    def _verify_step(
        self,
        q: torch.Tensor,     # [T, 24, 256]
        k: torch.Tensor,     # [T, 2*256] or [T, 2, 256]
        v: torch.Tensor,     # [T, 2*256] or [T, 2, 256]
        index,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        from freetoken.kernel.triton.qsa import qsa_compress_groups, qsa_index_norm_rope, qsa_store_rows

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        kv = self.kvcache
        ext = self._ext
        hk, hv, pvs = kv.hybrid_args(slot)
        T = int(q.shape[0])
        capturing = torch.cuda.is_current_stream_capturing()

        if md.block_table is None:
            self._snapshot_decode(md, batch)
        if slot == 0 or md.cmp_rows is None:
            self._plan_index_writes(md, batch)

        padded_reqs = getattr(batch, "padded_reqs", None) or getattr(batch, "reqs", None) or []
        B = len(padded_reqs) if padded_reqs else max(1, int(md.seq_lens.shape[0]))
        rpr = int(getattr(batch, "rows_per_req", 0) or 0)
        spans: list[tuple[int, int, int]] = []
        if rpr > 0 and B * rpr == T:
            for bi in range(B):
                rslot = bi if capturing else (int(padded_reqs[bi].table_idx) if bi < len(padded_reqs) else bi)
                spans.append((bi * rpr, (bi + 1) * rpr, rslot))
        elif padded_reqs and sum(int(r.extend_len) for r in padded_reqs) == T:
            off = 0
            for bi, req in enumerate(padded_reqs):
                ki = int(req.extend_len)
                rslot = bi if capturing else int(req.table_idx)
                spans.append((off, off + ki, rslot))
                off += ki
        else:
            cu = md.cu_seqlens.tolist() if not capturing else [bi * (T // B) for bi in range(B + 1)]
            for bi in range(B):
                rslot = bi if capturing else (int(padded_reqs[bi].table_idx) if bi < len(padded_reqs) else bi)
                spans.append((int(cu[bi]), int(cu[bi + 1]), rslot))

        self._ensure_verify_buffers(T, B)

        # 1. Batched device-side rollback snapshot via md.ring_slots (0 Python rslot, 0 dynamic allocs!)
        ring = kv.pending_ring(slot)
        self._vsnap_k_ov_cnt[slot].copy_(kv.k_ov_cnt[slot])
        self._vsnap_v_ov_cnt[slot].copy_(kv.v_ov_cnt[slot])
        self._vsnap_idx_ov_cnt[slot].copy_(kv.idx_ov_cnt[slot])
        rslots_i64 = self._v_rslots_i64[:B]
        rslots_i64.copy_(md.ring_slots[:B])
        torch.index_select(kv.tail_k[slot], 0, rslots_i64, out=self._vsnap_tail_k[slot, :B])
        torch.index_select(kv.tail_v[slot], 0, rslots_i64, out=self._vsnap_tail_v[slot, :B])
        torch.index_select(kv.tail_len[slot], 0, rslots_i64, out=self._vsnap_tail_len[slot, :B])
        torch.index_select(kv.open_page_raw[slot], 0, rslots_i64, out=self._vsnap_open[slot, :B])
        torch.index_select(ring, 0, rslots_i64, out=self._vsnap_ring[slot, :B])

        # 2. Compute indexer Q + pooled K for all T verify rows across all B requests (matches qsa_sparse.py 100%)
        q_idx = self._scratch("q_index", T, self.index_heads, self.index_head_dim, dtype=self.dtype)
        if md.q_rope_cache is None:
            rq_pos, rq_cache = md.positions, self._index_rope_cache()
        else:
            rq_pos, rq_cache = md.rope_rows, md.q_rope_cache
        qsa_index_norm_rope(
            index.q.view(-1, self.index_head_dim), rq_pos, rq_cache,
            index.q_norm_weight, index.eps, q_idx.view(-1, self.index_head_dim), heads=self.index_heads,
        )

        pooled = self._scratch("pooled", T, self.index_head_dim, dtype=self.dtype)
        first = self._scratch("first_pos", T, dtype=torch.int32)
        qsa_compress_groups(
            index.k.view(T, self.index_head_dim), ring,
            md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
            self.ratio, pooled, first,
        )
        if md.k_rope_cache is None:
            rk_pos, rk_cache = first, self._index_rope_cache()
        else:
            rk_pos, rk_cache = md.rope_rows, md.k_rope_cache
        cmp_all = self._verify_cmp_tmp[:T]
        qsa_index_norm_rope(pooled, rk_pos, rk_cache, index.k_norm_weight, index.eps, cmp_all)
        qsa_store_rows(ring, md.ring_rows, index.k.view(T, self.index_head_dim))

        # 3. Save T rows for exact per-request replay on partial rejection (commit_verify)
        q_3d = q.view(T, self.num_qo_heads, 256)
        k_3d = k.view(T, 2, 256)
        v_3d = v.view(T, 2, 256)
        self._vsave_k[slot, :T].copy_(k_3d)
        self._vsave_v[slot, :T].copy_(v_3d)
        self._vsave_cmp[slot, :T].copy_(cmp_all)
        self._vsave_idx_k[slot, :T].copy_(index.k.view(T, self.index_head_dim))
        self._vsave_pos[slot, :T].copy_(md.positions[:T])
        self._vsave_loc[slot, :T].copy_(batch.out_loc[:T])
        if not capturing:
            self._last_verify_T = T
            self._last_verify_spans = spans

        # 4. Device-indexed causal ZipKV4/ZipIdx append + score + sparse attend (100% CUDA-Graph safe!)
        from freetoken.models.qwen4_exp.zip_mega_q38 import verify_opt_enabled
        columns = md.block_table.shape[1] * self.cmp_page_size
        seq_lens_all = self._v_seq_lens_all[:T]
        torch.add(md.positions[:T], 1, out=seq_lens_all)
        use_vopt = verify_opt_enabled()
        hk, hv, pvs = kv.hybrid_args(slot)

        first_ki = (spans[0][1] - spans[0][0]) if spans else 0
        can_batch_union = (
            use_vopt
            and len(spans) > 1
            and 2 <= first_ki <= 16
            and all((r1 - r0) == first_ki and r0 == bi * first_ki for bi, (r0, r1, _) in enumerate(spans))
            and not (kv.tier in ("host_zip", "vmm_hybrid") and first_ki > 8)
            and hasattr(ext, "zip_qsa_sparse_attend_union_batched")
        )

        for bi, (t0, t1, _) in enumerate(spans):
            Ki = t1 - t0
            if Ki <= 0:
                continue
            bt_bi = md.block_table[bi]
            rslot_bi = md.ring_slots[bi : bi + 1]
            q_idx_bi = q_idx[t0:t1]
            q_bi = q_3d[t0:t1]
            seq_bi = seq_lens_all[t0:t1]

            if use_vopt and 2 <= Ki <= 16:
                logits_k = self._scratch("logits_v", Ki, columns, dtype=torch.float32)
                visible_k = self._scratch("visible_v", Ki, dtype=torch.int32)
                blocks_k = self._scratch("blocks_v", Ki, self.block_topk, dtype=torch.int32)
                ext.zip_qsa_mqa_score_multi_closed(
                    q_idx_bi, kv.zip_idx_pool[slot], kv.idx_ov_buf[slot],
                    bt_bi, seq_bi, logits_k,
                )
                tk_dst = self._v_tail_k_all[t0:t1] if can_batch_union else self._v_tail_k_all[:Ki]
                tv_dst = self._v_tail_v_all[t0:t1] if can_batch_union else self._v_tail_v_all[:Ki]
                tl_dst = self._v_tail_len_all[t0:t1] if can_batch_union else self._v_tail_len_all[:Ki]
                for r in range(Ki):
                    t = t0 + r
                    loc_t = batch.out_loc[t : t + 1]
                    ext.zipkv4_append_decode_batched(
                        k_3d[t : t + 1], v_3d[t : t + 1], loc_t, rslot_bi,
                        kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                        kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
                        hk, hv, pvs, 4,
                    )
                    ext.zipidx_append_and_close_decode_batched(
                        cmp_all[t : t + 1], loc_t, rslot_bi,
                        kv.open_page_raw[slot], kv.zip_idx_pool[slot],
                        kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                    )
                    ext.zip_qsa_mqa_score_tail_and_snap_rslot(
                        q_idx_bi, kv.zip_idx_pool[slot], kv.idx_ov_buf[slot],
                        bt_bi, seq_bi, r,
                        logits_k[r], visible_k, rslot_bi,
                        kv.open_page_raw[slot],
                        kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                        tk_dst, tv_dst, tl_dst,
                    )
                self._top_blocks(logits_k, visible_k, blocks_k)
                # Conservative Exact Union-TopK Query Blocking (100% lossless, deterministic, CUDA-graph safe!):
                # Deduplicates [Ki, block_topk] -> unique physical blocks u_phys[U] + 16-bit membership mask u_qmask[U].
                if can_batch_union:
                    ext.zip_qsa_dedup_verify_union(
                        blocks_k, bt_bi,
                        self._v_batched_u_phys[bi], self._v_batched_u_qmask[bi], self._v_batched_u_cnt[bi : bi + 1],
                    )
                else:
                    ext.zip_qsa_dedup_verify_union(
                        blocks_k, bt_bi,
                        self._v_unique_phys, self._v_unique_qmask, self._v_u_cnt,
                    )
                    if kv.tier in ("host_zip", "vmm_hybrid") and Ki > 8:
                        # For Ki in 9..16 (2 Q-groups), stage unique blocks ONCE over PCIe into VRAM before cp.async attend
                        ext.zip_qsa_stage_unique_kv(
                            self._v_unique_phys, self._v_u_cnt,
                            hk if kv._vmm_hybrid_active else kv.k_zip_pool[slot],
                            hv if kv._vmm_hybrid_active else kv.v_zip_pool[slot],
                            kv._stage_k_zip, kv._stage_v_zip,
                            kv.k_zip_pool[slot] if kv._vmm_hybrid_active else None,
                            kv.v_zip_pool[slot] if kv._vmm_hybrid_active else None,
                            pvs, 4,
                        )
                        ext.zip_qsa_sparse_attend_union_multi(
                            q_bi, None, self._v_unique_qmask, self._v_u_cnt,
                            kv._stage_k_zip.view(-1, 2, ZIPKV4_STRIDE),
                            kv._stage_v_zip.view(-1, 2, ZIPKV4_STRIDE),
                            kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                            tk_dst, tv_dst, tl_dst,
                            self._v_partial_out, self._v_partial_lse, self._verify_out[t0:t1],
                        )
                    else:
                        ext.zip_qsa_sparse_attend_union_multi(
                            q_bi, self._v_unique_phys, self._v_unique_qmask, self._v_u_cnt,
                            kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                            kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                            tk_dst, tv_dst, tl_dst,
                            self._v_partial_out, self._v_partial_lse, self._verify_out[t0:t1],
                            hk, hv, pvs, 4,
                        )
            else:
                logits_1 = self._scratch("logits", 1, columns, dtype=torch.float32)
                visible_1 = self._scratch("visible", 1, dtype=torch.int32)
                blocks_1 = self._scratch("blocks", 1, self.block_topk, dtype=torch.int32)
                bt_1 = md.block_table[bi : bi + 1]
                pout_1 = self._partial_out[:64].view(1, 64, self.num_qo_heads, 256)
                plse_1 = self._partial_lse[:64].view(1, 64, self.num_qo_heads)
                for t in range(t0, t1):
                    loc_t = batch.out_loc[t : t + 1]
                    ext.zipkv4_append_decode_batched(
                        k_3d[t : t + 1], v_3d[t : t + 1], loc_t, rslot_bi,
                        kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                        kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
                        hk, hv, pvs, 4,
                    )
                    ext.zipidx_append_and_close_decode_batched(
                        cmp_all[t : t + 1], loc_t, rslot_bi,
                        kv.open_page_raw[slot], kv.zip_idx_pool[slot],
                        kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                    )
                    ext.zip_qsa_mqa_score_batched(
                        q_idx[t : t + 1], kv.zip_idx_pool[slot], kv.idx_ov_buf[slot],
                        bt_1, seq_lens_all[t : t + 1], rslot_bi,
                        logits_1, visible_1, 1, kv.open_page_raw[slot],
                    )
                    self._top_blocks(logits_1, visible_1, blocks_1)
                    ext.zip_qsa_sparse_attend_batched(
                        q_3d[t : t + 1], blocks_1, bt_1, rslot_bi,
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        pout_1, plse_1, self._verify_out[t : t + 1], None,
                        kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                        hk, hv, pvs, 4,
                    )
        if can_batch_union:
            B_u = len(spans)
            T_u = B_u * first_ki
            ext.zip_qsa_sparse_attend_union_batched(
                q_3d[:T_u].view(B_u, first_ki, self.num_qo_heads, 256),
                self._v_batched_u_phys[:B_u],
                self._v_batched_u_qmask[:B_u],
                self._v_batched_u_cnt[:B_u],
                kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                self._v_tail_k_all[:T_u].view(B_u, first_ki, 3, 2, 256),
                self._v_tail_v_all[:T_u].view(B_u, first_ki, 3, 2, 256),
                self._v_tail_len_all[:T_u].view(B_u, first_ki),
                self._v_partial_out, self._v_partial_lse,
                self._verify_out[:T_u].view(B_u, first_ki, self.num_qo_heads, 256),
                hk, hv, pvs, 4,
            )
        return self._verify_out[:T]

    def commit_verify(self, reqs, counts) -> None:
        """Exact per-request rollback & accepted-prefix replay of ZipKV4/ZipIdx for arbitrary B_req >= 1."""
        T = getattr(self, "_last_verify_T", 0)
        spans = list(getattr(self, "_last_verify_spans", []))
        if T <= 0 or not counts or not spans:
            return
        self._last_verify_T = 0
        kv = self.kvcache
        ext = self._ext
        L = len(self._idx_slot)

        all_full = (len(counts) == len(spans)) and all(
            int(c) >= (r1 - r0) for c, (r0, r1, _) in zip(counts, spans)
        )
        if all_full:
            if not torch.cuda.is_current_stream_capturing() and not kv.has_safe_decode_headroom(T):
                kv.check_overflow_bounds()
            return

        # Fast path: fused multi-layer CUDA rollback + accepted-prefix replay (2 launches across all L layers!).
        if (
            hasattr(ext, "zip_qsa_commit_verify_multilayer")
            and len(spans) <= 64
            and kv.k_zip_pool is not None
            and self.index_head_dim == 128
        ):
            snap_rslots = [int(s[2]) for s in spans]
            replay_r0s: list[int] = []
            replay_ns: list[int] = []
            replay_rslots: list[int] = []
            for bi, (req, cnt) in enumerate(zip(reqs, counts)):
                if bi >= len(spans):
                    break
                r0, r1, snap_rslot = spans[bi]
                rslot = int(req.table_idx) if req is not None else int(snap_rslot)
                n = max(0, min(int(cnt), r1 - r0))
                replay_r0s.append(int(r0))
                replay_ns.append(int(n))
                replay_rslots.append(int(rslot))
            hk_all = kv.host_k_zip_pool if kv._vmm_hybrid_active else None
            hv_all = kv.host_v_zip_pool if kv._vmm_hybrid_active else None
            pvs_all = kv.page_vram_slot if kv._vmm_hybrid_active else None
            ext.zip_qsa_commit_verify_multilayer(
                snap_rslots, replay_r0s, replay_ns, replay_rslots,
                kv.k_ov_cnt, kv.v_ov_cnt, kv.idx_ov_cnt,
                self._vsnap_k_ov_cnt, self._vsnap_v_ov_cnt, self._vsnap_idx_ov_cnt,
                kv.tail_k, kv.tail_v, kv.tail_len,
                kv.open_page_raw, kv._pending_ring,
                self._vsnap_tail_k, self._vsnap_tail_v, self._vsnap_tail_len,
                self._vsnap_open, self._vsnap_ring,
                self._vsave_k, self._vsave_v, self._vsave_cmp,
                self._vsave_idx_k, self._vsave_pos, self._vsave_loc,
                kv.k_zip_pool, kv.v_zip_pool,
                kv.k_ov_buf, kv.v_ov_buf,
                kv.zip_idx_pool, kv.idx_ov_buf,
                hk_all, hv_all, pvs_all, 4,
            )
            if not torch.cuda.is_current_stream_capturing() and not kv.has_safe_decode_headroom(T):
                kv.check_overflow_bounds()
            return

        for slot in range(L):
            # Rewind shared layer overflow counters and restore ALL snapshotted requests (incl. padded dummies)
            ring = kv.pending_ring(slot)
            kv.k_ov_cnt[slot].copy_(self._vsnap_k_ov_cnt[slot])
            kv.v_ov_cnt[slot].copy_(self._vsnap_v_ov_cnt[slot])
            kv.idx_ov_cnt[slot].copy_(self._vsnap_idx_ov_cnt[slot])
            for bi, (_, _, snap_rslot) in enumerate(spans):
                kv.tail_k[slot, snap_rslot].copy_(self._vsnap_tail_k[slot, bi])
                kv.tail_v[slot, snap_rslot].copy_(self._vsnap_tail_v[slot, bi])
                kv.tail_len[slot, snap_rslot : snap_rslot + 1].copy_(self._vsnap_tail_len[slot, bi : bi + 1])
                kv.open_page_raw[slot, snap_rslot].copy_(self._vsnap_open[slot, bi])
                ring[snap_rslot].copy_(self._vsnap_ring[slot, bi])

            # Replay ONLY each real request's accepted prefix counts[bi] into its own table_idx slot
            hk, hv, pvs = kv.hybrid_args(slot)
            for bi, (req, cnt) in enumerate(zip(reqs, counts)):
                if bi >= len(spans):
                    break
                r0, r1, snap_rslot = spans[bi]
                rslot = int(req.table_idx) if req is not None else snap_rslot
                n = max(0, min(int(cnt), r1 - r0))
                for t in range(r0, r0 + n):
                    loc_t = self._vsave_loc[slot, t : t + 1]
                    ext.zipkv4_append_decode(
                        self._vsave_k[slot, t], self._vsave_v[slot, t], loc_t,
                        kv.tail_k[slot, rslot], kv.tail_v[slot, rslot], kv.tail_len[slot, rslot : rslot + 1],
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                        kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
                        hk, hv, pvs, 4,
                    )
                    ext.zipidx_append_and_close_decode(
                        self._vsave_cmp[slot, t], loc_t,
                        kv.open_page_raw[slot, rslot], kv.zip_idx_pool[slot],
                        kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                    )
                if n > 0:
                    t_s = max(r0, r0 + n - self.ring_capacity)
                    ring_idx = self._vsave_pos[slot, t_s : r0 + n].to(torch.int64) % self.ring_capacity
                    ring[rslot].index_copy_(0, ring_idx, self._vsave_idx_k[slot, t_s : r0 + n])
        if not torch.cuda.is_current_stream_capturing() and not kv.has_safe_decode_headroom(T):
            kv.check_overflow_bounds()

    def begin_layer_first_qsa(self, layer_id: int, total_tokens: int) -> None:
        """Single-Layer Transient VRAM KV & Index Materialization for Layer-First Prefill.

        Because Layer-First visits QSA layers one at a time, we only need 1/12 of total KV
        (<=2.00 GiB raw BF16 + 32 MiB cmp keys even at 1M tokens!) in transient GPU VRAM
        while all C chunks of this QSA layer execute, eliminating 100% of host-KV PCIe
        reads and ZipIdx decodes during prefill!
        """
        slot = self._idx_slot.get(layer_id, -1)
        if slot < 0:
            return
        self._lf_active_slot = slot
        num_p = (total_tokens + 63) // 64
        # Reusable transient raw compressed-key slab (only 32 MiB at 1M!)
        cmp_buf = getattr(self, "_lf_cmp_raw", None)
        if cmp_buf is None or cmp_buf.shape[0] < num_p:
            self._lf_cmp_raw = torch.zeros((num_p, 16, 1, self.index_head_dim), dtype=self.dtype, device=self.device)
        # Reusable transient single-layer K/V slab (3-tier: Raw 2.00 GiB -> Lossless ZipKV4 1.45 GiB -> Host fallback)
        raw_k = getattr(self, "_lf_raw_k", None)
        zip_k = getattr(self, "_lf_zip_k", None)
        has_raw = raw_k is not None and raw_k.shape[0] >= num_p
        has_zip = zip_k is not None and zip_k.shape[0] >= num_p * 16
        if not has_raw and not has_zip:
            self._lf_raw_k = None
            self._lf_raw_v = None
            self._lf_zip_k = None
            self._lf_zip_v = None
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            raw_guard_bytes = 525 << 20  # >=525 MiB free after 2.00 GiB raw SL-VRAM guarantees zero OOM!
            zip_guard_bytes = 640 << 20  # ZipKV4 SL-VRAM (1.45 GiB at 1M) reserves headroom for batched decode scratch
            need_raw = num_p * 64 * 2 * 256 * 2 * 2  # K + V BF16 (2.00 GiB at 1M)
            need_zip = num_p * 16 * 2 * ZIPKV4_STRIDE * 2  # K + V lossless ZipKV4 (1.45 GiB at 1M)
            free_b, _ = torch.cuda.mem_get_info(self.device)
            if free_b >= need_raw + raw_guard_bytes:
                self._lf_raw_k = torch.empty((num_p, 64, 2, 256), dtype=self.dtype, device=self.device)
                self._lf_raw_v = torch.empty((num_p, 64, 2, 256), dtype=self.dtype, device=self.device)
                logger.info_rank0(
                    f"Single-Layer Transient VRAM KV [raw] active: {num_p} pages ({need_raw / 2**30:.2f} GiB) "
                    f"for Layer-First QSA prefill (free after={(free_b - need_raw)/2**30:.2f} GiB)"
                )
            elif self.kvcache.tier in ("host_zip", "vmm_hybrid") and free_b >= need_zip + zip_guard_bytes:
                self._lf_zip_k = torch.empty((num_p * 16, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                self._lf_zip_v = torch.empty((num_p * 16, 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                logger.info_rank0(
                    f"Single-Layer Transient VRAM KV [zipkv4] active: {num_p} pages ({need_zip / 2**30:.2f} GiB, "
                    f"1.376x lossless) for Layer-First QSA prefill (free after={(free_b - need_zip)/2**30:.2f} GiB)"
                )

    def end_layer_first_qsa(self, layer_id: int) -> None:
        del layer_id
        self._lf_active_slot = -1
        if not torch.cuda.is_current_stream_capturing():
            self.kvcache.check_overflow_bounds()

    def free_layer_first_qsa(self) -> None:
        self._lf_active_slot = -1
        for attr in ("_lf_raw_k", "_lf_raw_v", "_lf_zip_k", "_lf_zip_v", "_lf_cmp_raw"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    def qsa_forward_zip_megakernel(
        self,
        q: torch.Tensor,        # [24, 256] post-norm+rope
        k: torch.Tensor,        # [2, 256] post-norm+rope
        v: torch.Tensor,        # [2, 256]
        idx_q: torch.Tensor,    # [4, 128] post-norm+rope!
        idx_k: torch.Tensor,    # [128] raw
        gate: torch.Tensor,     # [24, 256] raw gate
        k_norm_weight: torch.Tensor,
        eps: float,
        layer_id: int,
        batch: Batch,
    ) -> tuple[torch.Tensor, bool]:
        out = self._decode_step(q, k, v, idx_q, idx_k, gate, k_norm_weight, eps, layer_id, batch)
        return out, True  # already_gated=True!

    def qsa_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        from freetoken.kernel.triton.qsa import (
            qsa_compress_groups,
            qsa_index_norm_rope,
            qsa_mqa_paged,
            qsa_store_rows,
        )

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        kv = self.kvcache
        ext = self._ext
        T = q.shape[0]

        if T == 1 and md.is_decode and kv.tier == "raw_host":
            if md.block_table is None:
                self._snapshot_decode(md, batch)
            if slot == 0 or md.cmp_rows is None:
                self._plan_index_writes(md, batch)
            q_idx = self._scratch("q_index", 1, self.index_heads, self.index_head_dim, dtype=self.dtype)
            if md.q_rope_cache is None:
                rp, rc = md.positions, self._index_rope_cache()
            else:
                rp, rc = md.rope_rows, md.q_rope_cache
            qsa_index_norm_rope(
                index.q.view(-1, self.index_head_dim), rp, rc,
                index.q_norm_weight, index.eps, q_idx.view(-1, self.index_head_dim), heads=self.index_heads,
            )
            return self._decode_step(
                q.view(self.num_qo_heads, 256), k.view(2, 256), v.view(2, 256),
                q_idx.view(4, 128), index.k.view(1, 128), None,
                index.k_norm_weight, index.eps, layer_id, batch,
            )

        if md.is_decode and T >= 1:
            if md.block_table is None:
                self._snapshot_decode(md, batch)
            if slot == 0 or md.cmp_rows is None:
                self._plan_index_writes(md, batch)
            q_idx = self._scratch("q_index", T, self.index_heads, self.index_head_dim, dtype=self.dtype)
            if md.q_rope_cache is None:
                rp, rc = md.positions, self._index_rope_cache()
            else:
                rp, rc = md.rope_rows, md.q_rope_cache
            qsa_index_norm_rope(
                index.q.view(-1, self.index_head_dim), rp, rc,
                index.q_norm_weight, index.eps, q_idx.view(-1, self.index_head_dim), heads=self.index_heads,
            )
            ring = kv.pending_ring(slot)
            pooled = self._scratch("pooled", T, self.index_head_dim, dtype=self.dtype)
            first = self._scratch("first_pos", T, dtype=torch.int32)
            cmp_B = self._scratch("cmp_dec_b", T, self.index_head_dim, dtype=self.dtype)
            qsa_compress_groups(
                index.k.view(T, self.index_head_dim), ring,
                md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
                self.ratio, pooled, first,
            )
            if md.k_rope_cache is None:
                rk_pos, rk_cache = first, self._index_rope_cache()
            else:
                rk_pos, rk_cache = md.rope_rows, md.k_rope_cache
            qsa_index_norm_rope(pooled, rk_pos, rk_cache, index.k_norm_weight, index.eps, cmp_B)
            qsa_store_rows(ring, md.ring_rows, index.k.view(T, self.index_head_dim))

            columns = md.block_table.shape[1] * self.cmp_page_size
            logits_b = self._scratch("logits_b", T, columns, dtype=torch.float32)
            visible_b = self._scratch("visible_b", T, dtype=torch.int32)
            blocks_b = self._scratch("blocks_b", T, self.block_topk, dtype=torch.int32)
            out_b = self._scratch("dec_out_b", T, self.num_qo_heads, 256, dtype=self.dtype)
            q_3d = q.view(T, self.num_qo_heads, 256).contiguous()
            k_3d = k.view(T, 2, 256).contiguous()
            v_3d = v.view(T, 2, 256).contiguous()
            rslots = md.ring_slots[:T]

            hk, hv, pvs = kv.hybrid_args(slot)
            ext.zipkv4_append_decode_batched(
                k_3d, v_3d, batch.out_loc[:T], rslots,
                kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
                hk, hv, pvs, 4,
            )
            ext.zipidx_append_and_close_decode_batched(
                cmp_B, batch.out_loc[:T], rslots,
                kv.open_page_raw[slot], kv.zip_idx_pool[slot],
                kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
            )
            ext.zip_qsa_mqa_score_batched(
                q_idx, kv.zip_idx_pool[slot], kv.idx_ov_buf[slot],
                md.block_table[:T], md.seq_lens[:T], rslots,
                logits_b, visible_b, 1, kv.open_page_raw[slot],
            )
            self._top_blocks(logits_b, visible_b, blocks_b)
            nsplits = min(64, max(4, 128 // T))
            if T * nsplits <= self._partial_out.shape[0]:
                pout_b = self._partial_out[: T * nsplits].view(T, nsplits, self.num_qo_heads, 256)
                plse_b = self._partial_lse[: T * nsplits].view(T, nsplits, self.num_qo_heads)
            else:
                pout_b = torch.empty((T, nsplits, self.num_qo_heads, 256), dtype=torch.float32, device=self.device)
                plse_b = torch.empty((T, nsplits, self.num_qo_heads), dtype=torch.float32, device=self.device)
            ext.zip_qsa_sparse_attend_batched(
                q_3d, blocks_b, md.block_table[:T], rslots,
                kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                pout_b, plse_b, out_b, None,
                kv.tail_k[slot], kv.tail_v[slot], kv.tail_len[slot],
                hk, hv, pvs, 4,
            )
            return out_b.view(T, -1) if q.dim() == 2 else out_b

        if getattr(batch, "phase", None) == "verify":
            return self._verify_step(q, k, v, index, layer_id, batch)

        # ----- Prefill / Extend path (T >= 1, supports up to 1M context, RadixCache & concurrent multi-req!) -----
        if slot == 0 or md.cmp_rows is None:
            self._plan_index_writes(md, batch)

        out_loc = batch.out_loc
        reqs_pf = list(getattr(batch, "reqs", []) or [])
        n_reqs_pf = len(reqs_pf) if reqs_pf else int(md.seq_lens.shape[0])
        start_loc = int(out_loc[0].item())
        is_contig_aligned = (
            n_reqs_pf == 1
            and (start_loc % 64 == 0)
            and (T <= 1 or bool(((out_loc[1:] - out_loc[:-1]) == 1).all().item()))
        )
        if not is_contig_aligned:
            return self._prefill_general(q, k, v, index, layer_id, slot, md, batch)

        # Single-request contiguous page-aligned fast path (exact for 4K..1M & Layer-First prefill!)
        kv.ensure_overflow_headroom(need_kv_extra=max(256, (T // 2) + 64), need_idx_extra=max(64, (T // 64) + 16))
        chunk_start_pos = int(md.positions[0].item())

        k_3d = k.view(T, 2, 256).contiguous()
        v_3d = v.view(T, 2, 256).contiguous()
        n_full_blks = T // 4
        rem_toks = T - n_full_blks * 4
        start_blk = start_loc // 4
        cur_p0 = start_loc // 64
        cur_lp0 = chunk_start_pos // 64
        cur_np = (T + 63) // 64
        lf_active = (getattr(self, "_lf_active_slot", -1) == slot)
        lf_raw_k = getattr(self, "_lf_raw_k", None) if lf_active else None
        lf_raw_v = getattr(self, "_lf_raw_v", None) if lf_active else None
        lf_zip_k = getattr(self, "_lf_zip_k", None) if lf_active else None
        lf_zip_v = getattr(self, "_lf_zip_v", None) if lf_active else None
        lf_cmp_raw = getattr(self, "_lf_cmp_raw", None) if lf_active else None

        # 1. Encode full 4-token blocks via ZipKV4 (or raw D2H copy in raw_host ablation)
        hk, hv, pvs = kv.hybrid_args(slot)
        if n_full_blks > 0:
            k_blk_in = k_3d[: n_full_blks * 4].view(n_full_blks, 4, 2, 256).transpose(1, 2).contiguous().view(n_full_blks * 2, 1024)
            v_blk_in = v_3d[: n_full_blks * 4].view(n_full_blks, 4, 2, 256).transpose(1, 2).contiguous().view(n_full_blks * 2, 1024)
            if kv.tier == "raw_host":
                kv.k_raw_pool[slot, start_blk : start_blk + n_full_blks].copy_(
                    k_blk_in.view(n_full_blks, 2, 4, 256), non_blocking=True
                )
                kv.v_raw_pool[slot, start_blk : start_blk + n_full_blks].copy_(
                    v_blk_in.view(n_full_blks, 2, 4, 256), non_blocking=True
                )
            elif kv.tier in ("host_zip", "vmm_hybrid"):
                if kv._stage_k_zip.shape[0] < n_full_blks * 2:
                    kv._stage_k_zip = torch.empty((n_full_blks * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                    kv._stage_v_zip = torch.empty((n_full_blks * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                sk = kv._stage_k_zip[: n_full_blks * 2]
                sv = kv._stage_v_zip[: n_full_blks * 2]
                k_ov_prev = kv.k_ov_cnt[slot].clone() if lf_active else None
                v_ov_prev = kv.v_ov_cnt[slot].clone() if lf_active else None
                ext.zipkv4_encode(k_blk_in, sk, kv.k_ov_buf[slot], kv.k_ov_cnt[slot])
                ext.zipkv4_encode(v_blk_in, sv, kv.v_ov_buf[slot], kv.v_ov_cnt[slot])
                if lf_active and (
                    int(kv.k_ov_cnt[slot].item()) > int(kv.k_ov_buf.shape[1])
                    or int(kv.v_ov_cnt[slot].item()) > int(kv.v_ov_buf.shape[1])
                ):
                    kv.expand_overflow_pools()
                    kv.k_ov_cnt[slot].copy_(k_ov_prev)
                    kv.v_ov_cnt[slot].copy_(v_ov_prev)
                    ext.zipkv4_encode(k_blk_in, sk, kv.k_ov_buf[slot], kv.k_ov_cnt[slot])
                    ext.zipkv4_encode(v_blk_in, sv, kv.v_ov_buf[slot], kv.v_ov_cnt[slot])
                sk_v = sk.view(n_full_blks, 2, ZIPKV4_STRIDE)
                sv_v = sv.view(n_full_blks, 2, ZIPKV4_STRIDE)
                if lf_zip_k is not None:
                    # Single-Layer Transient Compressed ZipKV4 VRAM (D2D, 0 extra encode, 1.45 GiB at 1M!)
                    lf_zip_k[cur_lp0 * 16 : cur_lp0 * 16 + n_full_blks].copy_(sk_v)
                    lf_zip_v[cur_lp0 * 16 : cur_lp0 * 16 + n_full_blks].copy_(sv_v)
                if kv._vmm_hybrid_active:
                    dst_blks = torch.arange(start_blk, start_blk + n_full_blks, dtype=torch.int32, device=self.device)
                    ext.zipkv4_scatter_pages_hybrid(
                        sk_v, sv_v, dst_blks,
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], hk, hv, pvs, 4,
                    )
                else:
                    kv.k_zip_pool[slot, start_blk : start_blk + n_full_blks].copy_(sk_v, non_blocking=True)
                    kv.v_zip_pool[slot, start_blk : start_blk + n_full_blks].copy_(sv_v, non_blocking=True)
            else:
                k_ov_prev = kv.k_ov_cnt[slot].clone() if lf_active else None
                v_ov_prev = kv.v_ov_cnt[slot].clone() if lf_active else None
                ext.zipkv4_encode(
                    k_blk_in, kv.k_zip_pool[slot, start_blk : start_blk + n_full_blks].view(n_full_blks * 2, ZIPKV4_STRIDE),
                    kv.k_ov_buf[slot], kv.k_ov_cnt[slot],
                )
                ext.zipkv4_encode(
                    v_blk_in, kv.v_zip_pool[slot, start_blk : start_blk + n_full_blks].view(n_full_blks * 2, ZIPKV4_STRIDE),
                    kv.v_ov_buf[slot], kv.v_ov_cnt[slot],
                )
                if lf_active and (
                    int(kv.k_ov_cnt[slot].item()) > int(kv.k_ov_buf.shape[1])
                    or int(kv.v_ov_cnt[slot].item()) > int(kv.v_ov_buf.shape[1])
                ):
                    kv.expand_overflow_pools()
                    kv.k_ov_cnt[slot].copy_(k_ov_prev)
                    kv.v_ov_cnt[slot].copy_(v_ov_prev)
                    ext.zipkv4_encode(
                        k_blk_in, kv.k_zip_pool[slot, start_blk : start_blk + n_full_blks].view(n_full_blks * 2, ZIPKV4_STRIDE),
                        kv.k_ov_buf[slot], kv.k_ov_cnt[slot],
                    )
                    ext.zipkv4_encode(
                        v_blk_in, kv.v_zip_pool[slot, start_blk : start_blk + n_full_blks].view(n_full_blks * 2, ZIPKV4_STRIDE),
                        kv.v_ov_buf[slot], kv.v_ov_cnt[slot],
                    )

        rslot = int(batch.reqs[0].table_idx) if getattr(batch, "reqs", None) else 0
        if rem_toks > 0:
            kv.tail_k[slot, rslot, :rem_toks].copy_(k_3d[n_full_blks * 4 :])
            kv.tail_v[slot, rslot, :rem_toks].copy_(v_3d[n_full_blks * 4 :])
            kv.tail_len[slot, rslot].fill_(rem_toks)
        else:
            kv.tail_len[slot, rslot].zero_()

        # Populate single-layer transient VRAM raw K/V if active (0.01 ms D2D!)
        if lf_raw_k is not None:
            if T % 64 == 0:
                lf_raw_k[cur_lp0 : cur_lp0 + cur_np].copy_(k_3d.view(cur_np, 64, 2, 256))
                lf_raw_v[cur_lp0 : cur_lp0 + cur_np].copy_(v_3d.view(cur_np, 64, 2, 256))
            else:
                lf_raw_k[cur_lp0 : cur_lp0 + cur_np].view(-1, 2, 256)[:T].copy_(k_3d)
                lf_raw_v[cur_lp0 : cur_lp0 + cur_np].view(-1, 2, 256)[:T].copy_(v_3d)

        # 2. Compress Index keys for this chunk -> encode full 64-tok pages into GPU ZipIdx + update open_page_raw!
        ring = kv.pending_ring(slot)
        pooled = torch.empty((T, self.index_head_dim), dtype=self.dtype, device=self.device)
        first = torch.empty((T,), dtype=torch.int32, device=self.device)
        qsa_compress_groups(
            index.k, ring, md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
            self.ratio, pooled, first,
        )
        if md.k_rope_cache is None:
            rk_pos, rk_cache = first, self._index_rope_cache()
        else:
            rk_pos, rk_cache = md.rope_rows, md.k_rope_cache
        # Only rows closing a 4-token group (out_loc % 4 == 3) are valid compressed keys
        closing_idx = (out_loc % 4 == 3).nonzero().view(-1)
        if closing_idx.numel() > 0:
            cmp_closed = torch.empty((closing_idx.numel(), self.index_head_dim), dtype=self.dtype, device=self.device)
            qsa_index_norm_rope(
                pooled.index_select(0, closing_idx),
                rk_pos.index_select(0, closing_idx),
                rk_cache, index.k_norm_weight, index.eps, cmp_closed,
            )
            # Pack into full 64-token pages (16 keys/page) -> ZipIdx!
            first_blk_in_page = start_blk % 16
            assert first_blk_in_page == 0, f"Prefill chunk must be page-aligned (start_blk={start_blk})"
            n_full_pages = closing_idx.numel() // 16
            rem_keys = closing_idx.numel() - n_full_pages * 16
            start_page = start_loc // 64
            if n_full_pages > 0:
                if lf_cmp_raw is not None:
                    lf_cmp_raw[cur_lp0 : cur_lp0 + n_full_pages, :, 0, :].copy_(
                        cmp_closed[: n_full_pages * 16].view(n_full_pages, 16, self.index_head_dim)
                    )
                if kv.tier == "raw_host":
                    kv.idx_raw_pool[slot, start_page : start_page + n_full_pages, :, 0, :].copy_(
                        cmp_closed[: n_full_pages * 16].view(n_full_pages, 16, self.index_head_dim)
                    )
                else:
                    i_ov_prev = kv.idx_ov_cnt[slot].clone() if lf_active else None
                    ext.zipidx_encode(
                        cmp_closed[: n_full_pages * 16].view(n_full_pages, 2048),
                        kv.zip_idx_pool[slot, start_page : start_page + n_full_pages],
                        kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                    )
                    if lf_active and int(kv.idx_ov_cnt[slot].item()) > int(kv.idx_ov_buf.shape[1]):
                        kv.expand_overflow_pools()
                        kv.idx_ov_cnt[slot].copy_(i_ov_prev)
                        ext.zipidx_encode(
                            cmp_closed[: n_full_pages * 16].view(n_full_pages, 2048),
                            kv.zip_idx_pool[slot, start_page : start_page + n_full_pages],
                            kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                        )
            if rem_keys > 0:
                if lf_cmp_raw is not None:
                    lf_cmp_raw[cur_lp0 + n_full_pages, :rem_keys, 0, :].copy_(cmp_closed[n_full_pages * 16 :])
                if kv.tier == "raw_host":
                    kv.idx_raw_pool[slot, start_page + n_full_pages, :rem_keys, 0, :].copy_(cmp_closed[n_full_pages * 16 :])
                else:
                    kv.open_page_raw[slot, rslot, :rem_keys].copy_(cmp_closed[n_full_pages * 16 :])
        qsa_store_rows(ring, md.ring_rows, index.k)

        # 3. Prefill Scoring (zero-decode via _lf_cmp_raw in Layer-First, else transient ZipIdx decode!)
        from freetoken.kernel.triton.qsa import (
            expand_qsa_block_indices,
            qsa_sparse_paged_attention,
            qsa_sparse_paged_attention_qb4,
        )

        q_index = torch.empty((T, self.index_heads, self.index_head_dim), dtype=self.dtype, device=self.device)
        if md.q_rope_cache is None:
            rq_pos, rq_cache = md.positions, self._index_rope_cache()
        else:
            rq_pos, rq_cache = md.rope_rows, md.q_rope_cache
        qsa_index_norm_rope(
            index.q.view(-1, self.index_head_dim), rq_pos, rq_cache,
            index.q_norm_weight, index.eps, q_index.view(-1, self.index_head_dim), heads=self.index_heads,
        )

        total_seq = int(md.seq_lens[0].item())
        vis_blocks_max = total_seq // 4
        full_pages = vis_blocks_max // 16
        rem_vis_keys = vis_blocks_max - full_pages * 16
        alloc_pages = max(full_pages + (1 if rem_vis_keys > 0 else 0), 1)

        if lf_cmp_raw is not None:
            cmp_pages_raw = lf_cmp_raw[:alloc_pages]
        elif kv.tier == "raw_host":
            cmp_pages_raw = kv.idx_raw_pool[slot].index_select(0, md.block_table[0, :alloc_pages].to(torch.int64))
        else:
            cmp_pages_raw = torch.zeros((alloc_pages, 16, 1, self.index_head_dim), dtype=self.dtype, device=self.device)
            if full_pages > 0:
                ext.zipidx_decode_pages(
                    kv.zip_idx_pool[slot], kv.idx_ov_buf[slot], md.block_table[0, :full_pages],
                    cmp_pages_raw[:full_pages].view(full_pages, 2048), full_pages,
                )
            if rem_vis_keys > 0:
                cmp_pages_raw[full_pages, :rem_vis_keys, 0].copy_(kv.open_page_raw[slot, rslot, :rem_vis_keys])

        # Fixed-width page table across ALL chunks & ALL contexts (4K..1M) AND power-of-2 columns
        # so BOTH qsa_mqa_paged AND qsa_block_topk AND qsa_sparse_paged_attention compile ONCE!
        bt_width = max(16512, int(md.block_table.shape[1]))
        local_bt = getattr(self, "_prefill_local_bt", None)
        if local_bt is None or local_bt.shape[1] != bt_width:
            local_bt = torch.arange(bt_width, dtype=torch.int32, device=self.device).unsqueeze(0)
            self._prefill_local_bt = local_bt
        raw_cols = max(alloc_pages * 16, 1024)
        columns = 1 << (raw_cols - 1).bit_length()  # power-of-2 -> <= 9 topk plans ever!
        indices_all: torch.Tensor | None = None
        qb_blocks = self._select_prefill_indices(
            q_index, cmp_pages_raw, local_bt, md, alloc_pages, columns, None, allow_qb4=True,
        )
        if qb_blocks is None:
            indices_all = torch.empty((T, self.select_width), dtype=torch.int32, device=self.device)
            self._select_prefill_indices(
                q_index, cmp_pages_raw, local_bt, md, alloc_pages, columns, indices_all, allow_qb4=False,
            )
        if lf_cmp_raw is None:
            del cmp_pages_raw

        if not lf_active and not torch.cuda.is_current_stream_capturing() and slot == len(self._idx_slot) - 1:
            kv.check_overflow_bounds()
        # 4. Sparse GQA Prefill Attend:
        #    - Fast Path 1 (Layer-First Single-Layer Transient VRAM KV): ZERO decode, ZERO host PCIe!
        #    - Fast Path 2 (Chunk 0): ZERO decode, uses current chunk raw k_3d/v_3d directly!
        #    - Fallback (Chunk-first or ultra-tight VRAM): chunk-deduplicated zipkv4_decode_pages!
        out = torch.empty_like(q)
        if lf_raw_k is not None:
            if qb_blocks is not None:
                qsa_sparse_paged_attention_qb4(
                    q, lf_raw_k[: cur_lp0 + cur_np], lf_raw_v[: cur_lp0 + cur_np],
                    qb_blocks, md.positions, local_bt[0], total_seq, out,
                )
            else:
                qsa_sparse_paged_attention(
                    q, lf_raw_k[: cur_lp0 + cur_np], lf_raw_v[: cur_lp0 + cur_np],
                    indices_all, local_bt, md.token_to_req, out, kv_format=NONE,
                )
            return out

        if T % 64 == 0:
            cur_k_pages = k_3d.view(cur_np, 64, 2, 256)
            cur_v_pages = v_3d.view(cur_np, 64, 2, 256)
        else:
            pad_t = cur_np * 64 - T
            cur_k_pages = torch.cat([k_3d, torch.zeros((pad_t, 2, 256), dtype=self.dtype, device=self.device)], dim=0).view(cur_np, 64, 2, 256)
            cur_v_pages = torch.cat([v_3d, torch.zeros((pad_t, 2, 256), dtype=self.dtype, device=self.device)], dim=0).view(cur_np, 64, 2, 256)

        cur_lp0 = chunk_start_pos // 64
        if cur_lp0 == 0:
            if qb_blocks is not None:
                qsa_sparse_paged_attention_qb4(
                    q, cur_k_pages, cur_v_pages, qb_blocks, md.positions, local_bt[0], total_seq, out,
                )
            else:
                qsa_sparse_paged_attention(
                    q, cur_k_pages, cur_v_pages, indices_all, local_bt, md.token_to_req, out, kv_format=NONE,
                )
            return out

        free_now = self._avail_vram_bytes()
        # Each page of tmp_k + tmp_v = 64*2*256*2*2 = 128 KiB; leave 320 MiB workspace headroom!
        dyn_cap = max(128, min(4096, int(max(0, free_now - (320 << 20)) // (128 << 10))))
        max_uniq_pages = dyn_cap if lf_zip_k is not None else min(dyn_cap, 2048)

        # Single-pass fast path: when the whole sequence fits in tmp_k/tmp_v (up to 128K ctx!),
        # decode past pages ONCE instead of re-decoding the same pages every 512 query tokens!
        tot_seq_pages = cur_lp0 + cur_np
        if lf_zip_k is None and (chunk_start_pos % 64 == 0) and tot_seq_pages <= max_uniq_pages:
            tmp_k = torch.empty((tot_seq_pages, 64, 2, 256), dtype=self.dtype, device=self.device)
            tmp_v = torch.empty((tot_seq_pages, 64, 2, 256), dtype=self.dtype, device=self.device)
            if cur_lp0 > 0:
                if kv.tier == "raw_host":
                    phys_cpu = md.block_table[0, :cur_lp0].to("cpu", dtype=torch.int64)
                    k_raw_pages = kv.k_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu)
                    v_raw_pages = kv.v_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu)
                    tmp_k[:cur_lp0].copy_(k_raw_pages.transpose(2, 3).reshape(cur_lp0, 64, 2, 256))
                    tmp_v[:cur_lp0].copy_(v_raw_pages.transpose(2, 3).reshape(cur_lp0, 64, 2, 256))
                else:
                    phys_past = md.block_table[0, :cur_lp0].to(torch.int32).contiguous()
                    ext.zipkv4_decode_pages(
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        phys_past, tmp_k[:cur_lp0], tmp_v[:cur_lp0], hk, hv, pvs, 4,
                    )
            tmp_k[cur_lp0:].copy_(cur_k_pages)
            tmp_v[cur_lp0:].copy_(cur_v_pages)
            if qb_blocks is not None:
                qsa_sparse_paged_attention_qb4(
                    q, tmp_k, tmp_v, qb_blocks, md.positions, local_bt[0], total_seq, out,
                )
            else:
                qsa_sparse_paged_attention(
                    q, tmp_k, tmp_v, indices_all, local_bt, md.token_to_req, out, kv_format=NONE,
                )
            del tmp_k, tmp_v
            return out

        if indices_all is None:
            indices_all = self._expand_qb4_blocks(qb_blocks, md.positions, md.seq_lens[:1], md.token_to_req)

        compact_bt = getattr(self, "_prefill_compact_bt", None)
        if compact_bt is None or compact_bt.shape[1] != bt_width:
            compact_bt = torch.zeros((1, bt_width), dtype=torch.int32, device=self.device)
            self._prefill_compact_bt = compact_bt
        s = 0
        q_step = 512
        while s < T:
            e = min(s + q_step, T)
            sub_idx = indices_all[s:e]
            valid_toks = sub_idx[sub_idx >= 0]
            if valid_toks.numel() == 0:
                out[s:e].zero_()
                s = e
                continue
            uniq_lp = torch.unique(valid_toks >> 6)
            if uniq_lp.numel() > max_uniq_pages and (e - s) > 16:
                q_step = max(16, (e - s) // 2)
                continue
            past_lp = uniq_lp[uniq_lp < cur_lp0]
            cur_lp = uniq_lp[uniq_lp >= cur_lp0]
            u_past = int(past_lp.numel())
            u_cur = int(cur_lp.numel())
            u_tot = u_past + u_cur
            tmp_k = torch.empty((u_tot, 64, 2, 256), dtype=self.dtype, device=self.device)
            tmp_v = torch.empty((u_tot, 64, 2, 256), dtype=self.dtype, device=self.device)
            if u_past > 0:
                if lf_zip_k is not None:
                    # Fast Path 1b (Layer-First Single-Layer Transient Compressed ZipKV4 VRAM):
                    # 1,052 GB/s HBM decode, ZERO Host PCIe reads!
                    ext.zipkv4_decode_pages(
                        lf_zip_k, lf_zip_v, kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        past_lp.to(torch.int32).contiguous(), tmp_k[:u_past], tmp_v[:u_past],
                    )
                elif kv.tier == "raw_host":
                    # Raw-Host gather fallback when the single-layer GPU KV slab did not fit:
                    # gather past uncompressed BF16 pages from pinned host RAM directly into tmp_k/tmp_v.
                    phys_cpu = md.block_table[0].index_select(0, past_lp.to(torch.int64)).to("cpu", dtype=torch.int64)
                    k_raw_pages = kv.k_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu)
                    v_raw_pages = kv.v_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu)
                    tmp_k[:u_past].copy_(k_raw_pages.transpose(2, 3).reshape(u_past, 64, 2, 256))
                    tmp_v[:u_past].copy_(v_raw_pages.transpose(2, 3).reshape(u_past, 64, 2, 256))
                else:
                    phys_past = md.block_table[0].index_select(0, past_lp.to(torch.int64)).to(torch.int32).contiguous()
                    ext.zipkv4_decode_pages(
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        phys_past, tmp_k[:u_past], tmp_v[:u_past], hk, hv, pvs, 4,
                    )
                compact_bt[0].index_copy_(0, past_lp.to(torch.int64), torch.arange(u_past, dtype=torch.int32, device=self.device))
            if u_cur > 0:
                rel_cur = (cur_lp - cur_lp0).to(torch.int64)
                tmp_k[u_past:].copy_(cur_k_pages.index_select(0, rel_cur))
                tmp_v[u_past:].copy_(cur_v_pages.index_select(0, rel_cur))
                compact_bt[0].index_copy_(0, cur_lp.to(torch.int64), torch.arange(u_past, u_tot, dtype=torch.int32, device=self.device))
            qsa_sparse_paged_attention(
                q[s:e], tmp_k, tmp_v, sub_idx, compact_bt, md.token_to_req[s:e], out[s:e], kv_format=NONE,
            )
            del tmp_k, tmp_v
            s = e
            if u_tot <= max_uniq_pages // 2:
                q_step = min(512, q_step * 2)
        return out

    def _prefill_general(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index,
        layer_id: int,
        slot: int,
        md: QSASparseMetadata,
        batch: Batch,
    ) -> torch.Tensor:
        """Production multi-request / scattered-page / unaligned-prefix QSA ZipKV prefill path.

        Handles live Agent HTTP servers with RadixCache eviction (non-contiguous physical pages),
        concurrent prefill batches (B_pf >= 1), partial prefix hits (any start_loc), and mRoPE VLMs.
        """
        from types import SimpleNamespace
        from freetoken.kernel.triton.qsa import (
            qsa_compress_groups,
            qsa_index_norm_rope,
            qsa_sparse_paged_attention,
            qsa_sparse_paged_attention_qb4,
            qsa_store_rows,
        )

        kv = self.kvcache
        ext = self._ext
        hk, hv, pvs = kv.hybrid_args(slot)
        T = int(q.shape[0])
        out_loc = batch.out_loc
        k_3d = k.view(T, 2, 256).contiguous()
        v_3d = v.view(T, 2, 256).contiguous()
        kv.ensure_overflow_headroom(need_kv_extra=max(256, (T // 2) + 64), need_idx_extra=max(64, (T // 64) + 16))

        # 1. Batch-wide QSA index key compression & query index projection (natively supports B_pf >= 1)
        ring = kv.pending_ring(slot)
        pooled = torch.empty((T, self.index_head_dim), dtype=self.dtype, device=self.device)
        first = torch.empty((T,), dtype=torch.int32, device=self.device)
        qsa_compress_groups(
            index.k, ring, md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions,
            self.ratio, pooled, first,
        )
        if md.k_rope_cache is None:
            rk_pos, rk_cache = first, self._index_rope_cache()
        else:
            rk_pos, rk_cache = md.rope_rows, md.k_rope_cache

        q_index = torch.empty((T, self.index_heads, self.index_head_dim), dtype=self.dtype, device=self.device)
        if md.q_rope_cache is None:
            rq_pos, rq_cache = md.positions, self._index_rope_cache()
        else:
            rq_pos, rq_cache = md.rope_rows, md.q_rope_cache
        qsa_index_norm_rope(
            index.q.view(-1, self.index_head_dim), rq_pos, rq_cache,
            index.q_norm_weight, index.eps, q_index.view(-1, self.index_head_dim), heads=self.index_heads,
        )

        reqs = list(getattr(batch, "reqs", []) or [])
        B_pf = len(reqs) if reqs else int(md.seq_lens.shape[0])
        cu_cpu = md.cu_seqlens.tolist()
        out = torch.empty_like(q)
        bt_width = max(16512, int(md.block_table.shape[1]))
        local_bt = getattr(self, "_prefill_local_bt", None)
        if local_bt is None or local_bt.shape[1] != bt_width:
            local_bt = torch.arange(bt_width, dtype=torch.int32, device=self.device).unsqueeze(0)
            self._prefill_local_bt = local_bt
        compact_bt = getattr(self, "_prefill_compact_bt", None)
        if compact_bt is None or compact_bt.shape[1] != bt_width:
            compact_bt = torch.zeros((1, bt_width), dtype=torch.int32, device=self.device)
            self._prefill_compact_bt = compact_bt

        for ri in range(B_pf):
            s0, s1 = int(cu_cpu[ri]), int(cu_cpu[ri + 1])
            ql = s1 - s0
            if ql <= 0:
                continue
            rslot = int(reqs[ri].table_idx) if ri < len(reqs) else ri
            loc_r = out_loc[s0:s1]
            pos_r = md.positions[s0:s1]
            k_r = k_3d[s0:s1]
            v_r = v_3d[s0:s1]
            loc_list = loc_r.tolist()

            # 2a. Store K/V safely across arbitrary scattered pages & alignments
            # Read tail_len ONCE before loop (eliminates per-token GPU->CPU .item() syncs on Agent delta prefill!)
            cur_tail = int(kv.tail_len[slot, rslot].item()) if kv.tier != "raw_host" else 0
            i = 0
            while i < ql:
                # Batch contiguous 4-aligned runs whenever tail is empty
                if loc_list[i] % 4 == 0 and cur_tail == 0:
                    j = i + 1
                    while j < ql and loc_list[j] == loc_list[j - 1] + 1:
                        j += 1
                    n_full = (j - i) // 4
                    if n_full > 0:
                        span = n_full * 4
                        sblk = loc_list[i] // 4
                        kb = k_r[i : i + span].view(n_full, 4, 2, 256).transpose(1, 2).contiguous().view(n_full * 2, 1024)
                        vb = v_r[i : i + span].view(n_full, 4, 2, 256).transpose(1, 2).contiguous().view(n_full * 2, 1024)
                        if kv.tier == "raw_host":
                            kv.k_raw_pool[slot, sblk : sblk + n_full].copy_(kb.view(n_full, 2, 4, 256), non_blocking=True)
                            kv.v_raw_pool[slot, sblk : sblk + n_full].copy_(vb.view(n_full, 2, 4, 256), non_blocking=True)
                        elif kv.tier in ("host_zip", "vmm_hybrid"):
                            if kv._stage_k_zip.shape[0] < n_full * 2:
                                kv._stage_k_zip = torch.empty((n_full * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                                kv._stage_v_zip = torch.empty((n_full * 2, ZIPKV4_STRIDE), dtype=torch.uint8, device=self.device)
                            sk = kv._stage_k_zip[: n_full * 2]
                            sv = kv._stage_v_zip[: n_full * 2]
                            ext.zipkv4_encode(kb, sk, kv.k_ov_buf[slot], kv.k_ov_cnt[slot])
                            ext.zipkv4_encode(vb, sv, kv.v_ov_buf[slot], kv.v_ov_cnt[slot])
                            sk_v = sk.view(n_full, 2, ZIPKV4_STRIDE)
                            sv_v = sv.view(n_full, 2, ZIPKV4_STRIDE)
                            if kv._vmm_hybrid_active:
                                dst_blks = torch.arange(sblk, sblk + n_full, dtype=torch.int32, device=self.device)
                                ext.zipkv4_scatter_pages_hybrid(
                                    sk_v, sv_v, dst_blks,
                                    kv.k_zip_pool[slot], kv.v_zip_pool[slot], hk, hv, pvs, 4,
                                )
                            else:
                                kv.k_zip_pool[slot, sblk : sblk + n_full].copy_(sk_v, non_blocking=True)
                                kv.v_zip_pool[slot, sblk : sblk + n_full].copy_(sv_v, non_blocking=True)
                        else:
                            ext.zipkv4_encode(
                                kb, kv.k_zip_pool[slot, sblk : sblk + n_full].view(n_full * 2, ZIPKV4_STRIDE),
                                kv.k_ov_buf[slot], kv.k_ov_cnt[slot],
                            )
                            ext.zipkv4_encode(
                                vb, kv.v_zip_pool[slot, sblk : sblk + n_full].view(n_full * 2, ZIPKV4_STRIDE),
                                kv.v_ov_buf[slot], kv.v_ov_cnt[slot],
                            )
                        i += span
                        continue
                # Fallback per-token append for <=3 unaligned leading/trailing tokens
                if kv.tier == "raw_host":
                    l_t = loc_list[i]
                    kv.k_raw_pool[slot, l_t // 4, :, l_t % 4, :].copy_(k_r[i])
                    kv.v_raw_pool[slot, l_t // 4, :, l_t % 4, :].copy_(v_r[i])
                else:
                    ext.zipkv4_append_decode(
                        k_r[i], v_r[i], loc_r[i : i + 1],
                        kv.tail_k[slot, rslot], kv.tail_v[slot, rslot], kv.tail_len[slot, rslot : rslot + 1],
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot],
                        kv.k_ov_buf[slot], kv.v_ov_buf[slot], kv.k_ov_cnt[slot], kv.v_ov_cnt[slot],
                        hk, hv, pvs, 4,
                    )
                    cur_tail = 0 if (loc_list[i] % 4 == 3) else ((loc_list[i] % 4) + 1)
                i += 1

            # 2b. Store compressed index keys safely per exact physical page
            closing_r = (loc_r % 4 == 3).nonzero().view(-1)
            if closing_r.numel() > 0:
                n_cl = int(closing_r.numel())
                cmp_r = torch.empty((n_cl, self.index_head_dim), dtype=self.dtype, device=self.device)
                qsa_index_norm_rope(
                    pooled[s0:s1].index_select(0, closing_r),
                    rk_pos[s0:s1].index_select(0, closing_r),
                    rk_cache, index.k_norm_weight, index.eps, cmp_r,
                )
                loc_c = loc_r.index_select(0, closing_r)
                loc_c_list = loc_c.tolist()
                ci = 0
                while ci < n_cl:
                    if ci + 16 <= n_cl and (loc_c_list[ci] % 64 == 3) and (loc_c_list[ci + 15] == loc_c_list[ci] + 60):
                        pid = loc_c_list[ci] // 64
                        if kv.tier == "raw_host":
                            kv.idx_raw_pool[slot, pid, :, 0, :].copy_(cmp_r[ci : ci + 16])
                        else:
                            ext.zipidx_encode(
                                cmp_r[ci : ci + 16].contiguous().view(1, 2048),
                                kv.zip_idx_pool[slot, pid : pid + 1],
                                kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                            )
                        ci += 16
                    else:
                        if kv.tier == "raw_host":
                            pid = loc_c_list[ci] // 64
                            sub = (loc_c_list[ci] % 64) // 4
                            kv.idx_raw_pool[slot, pid, sub, 0, :].copy_(cmp_r[ci])
                        else:
                            ext.zipidx_append_and_close_decode(
                                cmp_r[ci], loc_c[ci : ci + 1],
                                kv.open_page_raw[slot, rslot], kv.zip_idx_pool[slot],
                                kv.idx_ov_buf[slot], kv.idx_ov_cnt[slot],
                            )
                        ci += 1

            # 3. Score & attend request ri cleanly against its own block_table[ri]
            total_seq_r = int(md.seq_lens[ri].item())
            vis_blocks_max = total_seq_r // 4
            full_pages = vis_blocks_max // 16
            rem_vis_keys = vis_blocks_max - full_pages * 16
            alloc_pages = max(full_pages + (1 if rem_vis_keys > 0 else 0), 1)

            if kv.tier == "raw_host":
                cmp_pages_raw = kv.idx_raw_pool[slot].index_select(0, md.block_table[ri, :alloc_pages].to(torch.int64))
            else:
                cmp_pages_raw = torch.zeros((alloc_pages, 16, 1, self.index_head_dim), dtype=self.dtype, device=self.device)
                if full_pages > 0:
                    ext.zipidx_decode_pages(
                        kv.zip_idx_pool[slot], kv.idx_ov_buf[slot], md.block_table[ri, :full_pages],
                        cmp_pages_raw[:full_pages].view(full_pages, 2048), full_pages,
                    )
                if rem_vis_keys > 0:
                    cmp_pages_raw[full_pages, :rem_vis_keys, 0].copy_(kv.open_page_raw[slot, rslot, :rem_vis_keys])

            raw_cols = max(alloc_pages * 16, 1024)
            columns = 1 << (raw_cols - 1).bit_length()
            t2r_zero = torch.zeros((ql,), dtype=torch.int32, device=self.device)
            md_r = SimpleNamespace(token_to_req=t2r_zero, positions=pos_r, seq_lens=md.seq_lens[ri : ri + 1])
            indices_r: torch.Tensor | None = None
            qb_blocks_r = self._select_prefill_indices(
                q_index[s0:s1], cmp_pages_raw, local_bt, md_r, alloc_pages, columns, None, allow_qb4=True,
            )
            if qb_blocks_r is None:
                indices_r = torch.empty((ql, self.select_width), dtype=torch.int32, device=self.device)
                self._select_prefill_indices(
                    q_index[s0:s1], cmp_pages_raw, local_bt, md_r, alloc_pages, columns, indices_r, allow_qb4=False,
                )
            del cmp_pages_raw

            # Dynamically bound unique decoded pages per window to available free VRAM (128 KiB per page for K+V).
            # Include PyTorch allocator cached-free bytes so expandable_segments never triggers false-alarm halving!
            free_now = self._avail_vram_bytes()
            max_u_pages = max(128, min(8192, int((free_now * 0.65) // (128 * 1024))))
            cur_lp_all = (pos_r >> 6).to(torch.int64)
            cur_off_all = (pos_r & 63).to(torch.int64)
            total_kv_pages = max(1, (total_seq_r + 63) // 64)

            # Fast single-pass request decode (covers all Agent contexts <=128K in ONE zipkv4_decode_pages + ONE
            # qsa_sparse_paged_attention[_qb4] call, eliminating per-window torch.unique, .item() syncs, and 16x re-decodes!)
            if total_kv_pages <= max_u_pages:
                tmp_k = torch.empty((total_kv_pages, 64, 2, 256), dtype=self.dtype, device=self.device)
                tmp_v = torch.empty((total_kv_pages, 64, 2, 256), dtype=self.dtype, device=self.device)
                phys_pages = md.block_table[ri, :total_kv_pages].to(torch.int32).contiguous()
                if kv.tier == "raw_host":
                    phys_cpu = phys_pages.to("cpu", dtype=torch.int64)
                    tmp_k.copy_(
                        kv.k_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu).transpose(2, 3).reshape(total_kv_pages, 64, 2, 256)
                    )
                    tmp_v.copy_(
                        kv.v_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu).transpose(2, 3).reshape(total_kv_pages, 64, 2, 256)
                    )
                else:
                    ext.zipkv4_decode_pages(
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        phys_pages, tmp_k, tmp_v, hk, hv, pvs, 4,
                    )
                # Overlay current chunk raw tokens directly so open <4-token tails are 100% bit-exact (zero sync!)
                tmp_k[cur_lp_all, cur_off_all] = k_r
                tmp_v[cur_lp_all, cur_off_all] = v_r
                if qb_blocks_r is not None:
                    qsa_sparse_paged_attention_qb4(
                        q[s0:s1], tmp_k, tmp_v, qb_blocks_r, pos_r, local_bt[0], total_seq_r, out[s0:s1],
                    )
                else:
                    qsa_sparse_paged_attention(
                        q[s0:s1], tmp_k, tmp_v, indices_r, local_bt, t2r_zero, out[s0:s1], kv_format=NONE,
                    )
                del tmp_k, tmp_v
                continue

            if indices_r is None:
                indices_r = self._expand_qb4_blocks(qb_blocks_r, pos_r, md.seq_lens[ri : ri + 1], t2r_zero)

            q_step = min(ql, 2048)
            qs = 0
            while qs < ql:
                qe = min(qs + q_step, ql)
                sub_idx = indices_r[qs:qe]
                valid_toks = sub_idx[sub_idx >= 0]
                if valid_toks.numel() == 0:
                    out[s0 + qs : s0 + qe].zero_()
                    qs = qe
                    continue
                uniq_lp = torch.unique(valid_toks >> 6)
                u_tot = int(uniq_lp.numel())
                if u_tot > max_u_pages:
                    if (qe - qs) > 1:
                        q_step = max(1, (qe - qs) // 2)
                        continue
                    free_now = self._avail_vram_bytes()
                    need_bytes = u_tot * 128 * 1024
                    if need_bytes > int(free_now * 0.85):
                        torch.cuda.empty_cache()
                        free_now = self._avail_vram_bytes()
                    if need_bytes > int(free_now * 0.85):
                        raise RuntimeError(
                            f"ZipQSA general prefill single-token unique pages ({u_tot}, "
                            f"{need_bytes / (1 << 20):.1f} MiB) exceeds available free VRAM "
                            f"({free_now / (1 << 20):.1f} MiB)."
                        )
                tmp_k = torch.empty((u_tot, 64, 2, 256), dtype=self.dtype, device=self.device)
                tmp_v = torch.empty((u_tot, 64, 2, 256), dtype=self.dtype, device=self.device)
                phys_pages = md.block_table[ri].index_select(0, uniq_lp.to(torch.int64)).to(torch.int32).contiguous()
                if kv.tier == "raw_host":
                    phys_cpu = phys_pages.to("cpu", dtype=torch.int64)
                    tmp_k.copy_(kv.k_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu).transpose(2, 3).reshape(u_tot, 64, 2, 256))
                    tmp_v.copy_(kv.v_raw_pool[slot].view(-1, 16, 2, 4, 256).index_select(0, phys_cpu).transpose(2, 3).reshape(u_tot, 64, 2, 256))
                else:
                    ext.zipkv4_decode_pages(
                        kv.k_zip_pool[slot], kv.v_zip_pool[slot], kv.k_ov_buf[slot], kv.v_ov_buf[slot],
                        phys_pages, tmp_k, tmp_v, hk, hv, pvs, 4,
                    )
                compact_bt[0].fill_(-1)
                compact_bt[0].index_copy_(0, uniq_lp.to(torch.int64), torch.arange(u_tot, dtype=torch.int32, device=self.device))
                # Overlay current chunk raw tokens so open <4-token tails are 100% bit-exact in tmp_k/tmp_v
                mapped_cur = compact_bt[0].index_select(0, cur_lp_all)
                cur_in_win = mapped_cur >= 0
                if bool(cur_in_win.any().item()):
                    dst_p = mapped_cur[cur_in_win].to(torch.int64)
                    dst_o = cur_off_all[cur_in_win]
                    tmp_k[dst_p, dst_o] = k_r[cur_in_win]
                    tmp_v[dst_p, dst_o] = v_r[cur_in_win]
                qsa_sparse_paged_attention(
                    q[s0 + qs : s0 + qe], tmp_k, tmp_v, sub_idx, compact_bt, t2r_zero[qs:qe], out[s0 + qs : s0 + qe], kv_format=NONE,
                )
                del tmp_k, tmp_v
                qs = qe
                if u_tot <= max_u_pages // 2:
                    q_step = min(ql, 2048, q_step * 2)

        qsa_store_rows(ring, md.ring_rows, index.k)
        if not torch.cuda.is_current_stream_capturing() and slot == len(self._idx_slot) - 1:
            kv.check_overflow_bounds()
        return out

    def _expand_qb4_blocks(
        self,
        qb_blocks: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        token_to_req: torch.Tensor,
    ) -> torch.Tensor:
        from freetoken.kernel.triton.qsa import expand_qsa_block_indices

        T = int(positions.shape[0])
        indices_all = torch.empty((T, self.select_width), dtype=torch.int32, device=self.device)
        vis_tok = torch.minimum(
            torch.div(positions + 1, self.ratio, rounding_mode="trunc"),
            torch.div(seq_lens[0], self.ratio, rounding_mode="trunc"),
        )
        bk_exp = qb_blocks.repeat_interleave(4, dim=0)[:T]
        bk_exp = torch.where(bk_exp < vis_tok.unsqueeze(1), bk_exp, -1)
        expand_qsa_block_indices(
            bk_exp, positions, seq_lens[:1], token_to_req,
            self.ratio, self.token_topk, indices_all,
        )
        return indices_all

    def _select_prefill_indices(
        self,
        q_index: torch.Tensor,
        cmp_pages_raw: torch.Tensor,
        local_bt: torch.Tensor,
        md,
        alloc_pages: int,
        columns: int,
        indices_all: torch.Tensor | None,
        *,
        allow_qb4: bool = False,
    ) -> torch.Tensor | None:
        """Select prefill sparse indices:
        - <=128K (alloc_pages <= 2048): SM89 mma.sync.m16n8k16 + ldmatrix.m8n8.x4 head-permuted
          intra-thread MQA kernel (Slide 9 Q_Block=4 under ZIPINFER_MODE=auto for T>=32 with exact
          per-query causal masking; exact per-token qblock_size=1 under ZIPINFER_MODE=deterministic).
          When ``allow_qb4=True`` and ``indices_all is None``, returns ``qb_blocks [(T+3)//4, block_topk]``
          directly for ``qsa_sparse_paged_attention_qb4`` (skipping 4x index expansion!).
        - >128K (up to 1M): 2-stage exact PageMax pruner.
        """
        from freetoken.kernel.triton.qsa import expand_qsa_block_indices, qsa_mqa_paged
        from freetoken.kernel.triton.qsa.tc_pagemax import qsa_tc_pagemax_enabled, qsa_tc_pagemax_select_blocks
        from freetoken.zip_config import zipinfer_active, zipinfer_deterministic

        T = int(q_index.shape[0])
        if T <= 0:
            return None

        fast_a_eligible = (
            hasattr(self._ext, "zip_qsa_mqa_prefill_tc")
            and self.index_heads == 4
            and self.index_head_dim == 128
            and int(md.seq_lens.shape[0]) == 1
            and alloc_pages <= 2048
        )
        use_qblock4 = fast_a_eligible and zipinfer_active() and (not zipinfer_deterministic()) and (T >= 32)
        if indices_all is None:
            if not (allow_qb4 and use_qblock4):
                return None

        # Fast Path A: SM89 ldmatrix head-permuted intra-thread MQA TC kernel (<= 128K context)
        if fast_a_eligible:
            qb = 4 if use_qblock4 else 1
            k_flat = cmp_pages_raw.contiguous().view(-1, 128)
            q_c = q_index.contiguous()
            pos_c = md.positions.contiguous()
            seq_c = md.seq_lens[:1].contiguous()
            t2r_c = md.token_to_req.contiguous()
            max_out_rows = max(1, (64 << 20) // max(columns * 4, 1))
            rows_per_chunk = max_out_rows * qb
            first_m = min(T, rows_per_chunk)
            first_out_r = (first_m + qb - 1) // qb
            logits_buf = torch.empty((first_out_r, columns), dtype=torch.float32, device=self.device)
            vis_buf = torch.empty((first_out_r,), dtype=torch.int32, device=self.device)
            blk_buf = torch.empty((first_out_r, self.block_topk), dtype=torch.int32, device=self.device)
            qb_blocks_all = (
                torch.empty(((T + 3) // 4, self.block_topk), dtype=torch.int32, device=self.device)
                if (qb == 4 and indices_all is None)
                else None
            )
            for s in range(0, T, rows_per_chunk):
                e = min(s + rows_per_chunk, T)
                m = e - s
                out_r = (m + qb - 1) // qb
                lg = logits_buf[:out_r]
                vs = vis_buf[:out_r]
                bk = blk_buf[:out_r]
                self._ext.zip_qsa_mqa_prefill_tc(
                    q_c[s:e], k_flat, pos_c[s:e], seq_c,
                    lg, vs, qb, self.ratio,
                )
                self._top_blocks(lg, vs, bk)
                if qb_blocks_all is not None:
                    qb_blocks_all[s // 4 : s // 4 + out_r].copy_(bk)
                elif qb == 4:
                    # Broadcast Q-block TopK blocks to each query and enforce EXACT per-query causal mask!
                    vis_tok = torch.minimum(
                        torch.div(pos_c[s:e] + 1, self.ratio, rounding_mode="trunc"),
                        torch.div(seq_c[0], self.ratio, rounding_mode="trunc"),
                    )
                    bk_exp = bk.repeat_interleave(4, dim=0)[:m]
                    bk_exp = torch.where(bk_exp < vis_tok.unsqueeze(1), bk_exp, -1)
                    expand_qsa_block_indices(
                        bk_exp, pos_c[s:e], seq_c, t2r_c[s:e],
                        self.ratio, self.token_topk, indices_all[s:e],
                    )
                else:
                    expand_qsa_block_indices(
                        bk, pos_c[s:e], seq_c, t2r_c[s:e],
                        self.ratio, self.token_topk, indices_all[s:e],
                    )
            return qb_blocks_all if indices_all is None else True

        # Fast Path B: 2-stage exact PageMax for >128K..1M contexts (keeps scratch O(1) <= 64 MiB)
        if (
            qsa_tc_pagemax_enabled()
            and self.has_ordered_topk_selector
            and self.index_heads == 4
            and self.index_head_dim == 128
            and self.block_topk == 512
            and T >= 16
            and int(md.seq_lens.shape[0]) == 1
        ):
            blocks_all = torch.empty((T, self.block_topk), dtype=torch.int32, device=self.device)
            qsa_tc_pagemax_select_blocks(
                q_index, cmp_pages_raw, local_bt,
                md.token_to_req, md.positions, md.seq_lens,
                self.ratio, self.block_topk, self._top_blocks,
                alloc_pages, blocks_all,
            )
            expand_qsa_block_indices(
                blocks_all, md.positions, md.seq_lens, md.token_to_req,
                self.ratio, self.token_topk, indices_all,
            )
            del blocks_all
            return True

        rows_per_chunk = max(1, (32 << 20) // max(columns * 4, 1))
        for s in range(0, T, rows_per_chunk):
            e = min(s + rows_per_chunk, T)
            logits = torch.empty((e - s, columns), dtype=torch.float32, device=self.device)
            visible = torch.empty((e - s,), dtype=torch.int32, device=self.device)
            blocks = torch.empty((e - s, self.block_topk), dtype=torch.int32, device=self.device)
            qsa_mqa_paged(
                q_index[s:e], cmp_pages_raw, local_bt,
                md.token_to_req[s:e], md.positions[s:e], md.seq_lens,
                self.ratio, logits, visible,
            )
            self._top_blocks(logits, visible, blocks)
            expand_qsa_block_indices(
                blocks, md.positions[s:e], md.seq_lens, md.token_to_req[s:e],
                self.ratio, self.token_topk, indices_all[s:e],
            )
        return False
