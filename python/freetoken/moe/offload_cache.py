from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator

import torch
from flashlib.kernels.slot_cache import N_STATS, Stat

# Fuse the per-bank expert copies into a single multi-bank launch (one per copy_missing
# instead of one per bank). Set FREETOKEN_FUSED_COPY=0 to force the legacy per-bank path
# (kept for A/B profiling). Falls back to per-bank automatically if a bank's row bytes or
# base address are not 16-byte aligned.
_FUSED_COPY = os.getenv("FREETOKEN_FUSED_COPY", "1").strip().lower() not in {"0", "false", "no", "off"}


def _zipfloat_requested() -> bool:
    """Whether the compressed-H2D research path is opted in (read live so tests can set it)."""
    return os.getenv("FREETOKEN_ZIPFLOAT_H2D", "").strip().lower() in {"1", "true", "yes", "on"}


# cudaMemcpyBatchAsync silently degrades to a SYNCHRONOUS copy when a batch mixes
# large entries with sub-~256KB entries on registered host memory (H100 + CUDA 13.0,
# empirically bisected: a single 5-22KB entry beside one large entry blocks the
# calling thread for the full transfer; >=253KB entries never do). A synchronous
# call still moves bytes at full PCIe rate but stalls the host, which un-hides the
# GEMM under the copy in transition-zone workloads (gpt-oss 2048tok: -22% e2e).
# Banks whose rows are smaller than this ship as ONE whole-layer entry (their
# whole layer is tiny) and are excluded from the hit gather, so every per-run
# entry the batch sees is >= this size.
_SMALL_BANK_FEAT_BYTES = 256 * 1024

from freetoken.kernel.fast_index_copy import default_blocks_per_bank
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.moe.offload_kernels import HybridRoutes

logger = init_logger(__name__)

# quant_format -> bank names, in registration order: the single place a format's bank
# layout is declared. The cache machinery (copy_missing, the prefill double buffers,
# bank_views) iterates banks in this order, the layers' kernel dispatch unpacks views
# in this order, and set_bank_sources validates against it.
_BANK_SCHEMAS: dict[str, tuple[str, ...]] = {
    # dense bf16 expert weights
    "bf16": ("gate_up", "down"),
    # DeepSeek-V3-style 128x128 block-fp8 experts (Qwen3.5-FP8): fp8-e4m3 weights +
    # bf16 per-block weight_scale_inv. gate_up [L*E, 2I, H] fp8 + gate_up_scale
    # [L*E, 2I//128, H//128] bf16; down [L*E, H, I] fp8 + down_scale [L*E, H//128, I//128].
    # Half the host/cache footprint of bf16; the grouped GEMM (kernel/triton/fp8_blockscale_moe)
    # reads the routed fp8 rows directly and dequantizes in the K-loop (no bf16 materialization).
    "fp8_block": ("gate_up", "gate_up_scale", "down", "down_scale"),
    # GGUF experts in their own ggml type per layer: gate_up [L*E, 2I, row_bytes] (gate rows, then up rows), down [L*E, H, row_bytes]; a whole-layer float layer loads and runs bf16
    "gguf": ("gate_up", "down"),
    # GGUF experts whose NVFP4 tensors carry per-expert scales: global [L*E, 4] fp32 (gate, up, down, 1) weight_scale_2
    "gguf_scaled": ("gate_up", "down", "global"),
    # gpt-oss GGUF files: the same layouts plus the per-expert bias rows gate_up_bias [L*E, 2I]
    # and down_bias [L*E, H] bf16, which follow each expert through the slot cache like its weights
    "gguf_bias": ("gate_up", "down", "gate_up_bias", "down_bias"),
    "gguf_scaled_bias": ("gate_up", "down", "global", "gate_up_bias", "down_bias"),
    # native ModelOpt rows for the Triton inline-dequant kernels: packed e2m1 codes +
    # fp8-e4m3 per-16 block scales + per-output-row fp32 globals (w1/w3 carry distinct
    # globals, and folding them into the e4m3 block scales would underflow)
    "nvfp4": (
        "gate_up_packed",
        "gate_up_scale",
        "gate_up_global",
        "down_packed",
        "down_scale",
        "down_global",
    ),
    # pre-tiled layouts for the borrowed kernels; the globals are folded into the
    # block scales at repack time and collapse to [L*E] GPU-resident alpha vectors
    # (set_alphas), so they are not banks
    "nvfp4_marlin": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    "nvfp4_b12x": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # gpt-oss mxfp4, transposed split-K layout (N innermost): per-expert blocks_t
    # [K//2, N] (uint8), scales_t [K//32, N] (uint8 e8m0), bias [N]. No folded alphas
    # (scales are a bank); split-K GEMV decode + transposed _t grouped prefill.
    "mxfp4_triton": (
        "gate_up_blocks",
        "gate_up_scales",
        "gate_up_bias",
        "down_blocks",
        "down_scales",
        "down_bias",
    ),
    # DeepSeek-V4 FP4: packed e2m1 codes + e8m0 per-32 block scales, no global scale
    # (4 banks). Read by DeepSeek-V4's own DS-FP4 grouped GEMV kernels via pool_bank_views().
    "ds_fp4": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
}

# lives in kernel/aot_models.py: the AOT row table shares it and must stay importable in the torch-only kernel-cache build env, which cannot import freetoken.moe
from freetoken.kernel.aot_models import fp8_block_scale_pad


# bytes per (expert, layer) as f(hidden, moe_intermediate), from the bank shapes above; keep in sync with _BANK_SCHEMAS
# keyed by the config-time format tag (expert_quant / moe_weight_format), not quant_format: "mxfp4" sizes the mxfp4_triton banks, "nvfp4" also covers its repacked variants
_BANK_BYTES_PER_EXPERT = {
    "bf16": lambda H, I: 3 * I * H * 2,
    "fp8_block": lambda H, I: 3 * I * H + (
        (2 * I // 128) * fp8_block_scale_pad(2 * I // 128, H // 128)
        + (H // 128) * fp8_block_scale_pad(H // 128, I // 128)
    ) * 2,
    "nvfp4": lambda H, I: 2 * I * (H // 2 + H // 16 + 4) + H * (I // 2 + I // 16 + 4),
    "mxfp4": lambda H, I: 2 * I * (H // 2 + H // 32 + 2) + H * (I // 2 + I // 32 + 2),
    "ds_fp4": lambda H, I: 2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32),
}

# vLLM's marlin grouped-GEMM hands the full [cache_size] slot cache as its expert
# dimension; moe_align_block_size requires round_up(experts, 32) < 1024, i.e. <= 992.
MARLIN_MAX_CACHE_SIZE = 992


def placeholder_bank(num_experts: int) -> torch.Tensor:
    """The source of a bank whose role a layer's expert kernel does not read (experts of several formats): zero bytes per row."""
    return torch.empty((num_experts, 0), dtype=torch.uint8)


def bank_layouts(sources: dict[str, list[torch.Tensor]], layer_tags: list | None = None) -> list[tuple]:
    """Each layer's layout key: its quant tag and every bank's (dtype, row shape). A slot pool holds layers of one key."""
    num_layers = len(next(iter(sources.values())))
    tags = layer_tags if layer_tags is not None else [None] * num_layers
    assert len(tags) == num_layers, (len(tags), num_layers)
    return [(tags[l], tuple((t[l].dtype, tuple(t[l].shape[1:])) for t in sources.values())) for l in range(num_layers)]


@dataclass
class OffloadMoeCache:
    num_layers: int
    num_experts: int
    cache_size: int
    device: torch.device
    cache_policy: str = "lru"
    prefill_overlap: bool = False
    # Prefill hit/miss split: experts already resident in the slot cache (slots
    # >= 2 * num_experts) are gathered device-side into the double buffer instead
    # of re-crossing PCIe; only the misses are H2D'd (one CUDA/HIP batch memcpy of
    # coalesced runs). Requires prefill_overlap, cache_size > 2 * num_experts and
    # the fused copy plan; silently falls back to the full-layer copy otherwise.
    prefill_hit_d2d: bool = False
    # "bf16" (default, dense expert weights) or one of the NVFP4 bank layouts:
    # "nvfp4" (native ModelOpt rows, FreeToken Triton kernels), "nvfp4_marlin"
    # (Marlin-tiled, vLLM W4A16 GEMM, sm_80-99) or "nvfp4_b12x" (flashinfer SM12x
    # W4A16); or "mxfp4_triton" (gpt-oss transposed split-K GEMV decode + _t grouped
    # prefill). The format names its bank layout (_BANK_SCHEMAS) and which kernels
    # may read the banks; the cache machinery itself is layout-agnostic.
    quant_format: str = "bf16"
    # Decode mode + bank layout; per-layer CPU routing is cpu_layer_ids. "gpu":
    # GPU-tiled banks, all decode on GPU (stream misses over PCIe into the slot
    # cache, GEMM on GPU). "cpu": native (CPU-readable) banks + a CPU executor;
    # decode computes experts on the CPU (the slot cache only backs the prefill
    # double buffer). "hybrid": native banks + a CPU executor + a full slot cache;
    # each layer fetches a capped subset of its misses over PCIe (``hybrid_max_fetch``
    # / ``hybrid_fetch_fraction`` below; the GPU computes those plus the hits) and the
    # CPU absorbs the overflow misses, then the partials merge. The CPU executor is
    # attached (set_cpu_executor) for cpu/hybrid, set whenever >=1 layer decodes on the CPU.
    decode_target: str = "gpu"
    # hybrid only: max experts fetched over PCIe per (layer, decode step); the rest
    # of that step's misses are computed on the CPU. 0 -> never fetch (CPU does every
    # miss, the GPU cache stays cold); large -> behaves like pure offload.
    hybrid_max_fetch: int = 1
    # hybrid only, one per MoE layer: when > 0, replaces the fixed cap with a per-step fraction -- fetch
    # ~fraction * misses experts over PCIe (rounded to whichever integer balances the
    # overlap best), the CPU computes the rest. The engine sets it to the benched
    # pcie_bw / cpu_bw ratio so the PCIe fetch and the CPU overflow GEMV take equal
    # time (perfect overlap): fetched : cpu = pcie : cpu - pcie.
    hybrid_fetch_fraction: list[float] | None = None
    # hybrid only, optional batch-scaled fetch fraction for B >= 4 / verify (where multi-token weight reuse shifts CPU BW).
    hybrid_fetch_fraction_b4: list[float] | None = None
    # hybrid only: optional hard per-layer ceiling on fetched misses per step (anti-thrash cap
    # for low-residency pools where high-batch fractional fetch would flush the LRU cache every few steps).
    hybrid_fetch_cap: int | None = None
    # hybrid only: dynamic small-miss PCIe-only gating thresholds (device-side inside _ensure_experts_hybrid_kernel).
    # When num_missing <= thresh, fetch 100% over PCIe (cpu_misses == 0 -> zero CPU sync + full GPU LRU warming).
    hybrid_pcie_only_thresh_b1: int = 0
    hybrid_pcie_only_thresh_b4: int = 0
    hybrid_pcie_only_thresh_lo: int = 0
    # Very-high-residency (>=42% live VMM slots) GPU-shadow free PCIe fetches on B >= 2.
    hybrid_shadow_fetch_b2: int = 0
    # Startup-calibrated (pcie_gbs, cpu_b1_gbs, cpu_b4_gbs) shared between decode gating & sparse prefill cost model.
    hybrid_calibrated_bw: dict[str, float] | None = None
    # bank layout from the expert kernel (a BankSpec per role); when given it replaces the _BANK_SCHEMAS lookup and the slot cap comes from max_slots
    layout: dict | None = None
    max_slots: int | None = None
    # Per-layer kernel layouts for experts of several formats (replaces ``layout``). The banks are the union of their roles;
    # a layer whose kernel reads no such role carries a zero-byte [num_experts, 0] uint8 placeholder (see placeholder_bank).
    layer_layouts: list[dict] | None = None
    # Each layer belongs to one pool: a contiguous slot range with its own LRU scope; pool p owns slots [sum(pool_sizes[:p]), +pool_sizes[p]). Slot ids in slot_for_id are local to the pool. None = one pool for all layers.
    pool_of_layer: list[int] | None = None
    pool_sizes: list[int] | None = None
    # Optional CUDA VMM unified physical pool (Phase 2 dynamic KV <-> MoE buffer pool).
    vmm_pool: object | None = None
    min_moe_slots: int = 0

    def __post_init__(self) -> None:
        self.shared_overlap = os.getenv("FREETOKEN_SHARED_OVERLAP", "").strip().lower() in {"1", "true", "yes", "on"}
        # Research opt-in (requires shared_overlap): split the decode H2D by bank group,
        # copy the gate_up banks first and signal them, then copy the down banks. The
        # routed GEMM's gate_up stage runs while the down banks are still in flight, so
        # one GEMV stage hides under the copy instead of only the shared expert. Exact:
        # the same kernels and bytes, only the copy/compute order changes.
        self.bank_split_decode = os.getenv("FREETOKEN_HYBRID_BANK_SPLIT", "").strip().lower() in {"1", "true", "yes", "on"}
        # Research opt-in: per-4-route fused decode MoE (2 kernels per group) with the
        # single ensure plan split into two side-stream copies so group 0 computes
        # under group 1's H2D. bf16 + top-8 + silu only; the layer checks the rest.
        self.fused_group_moe = os.getenv("FREETOKEN_FUSED_GROUP_MOE", "").strip().lower() in {"1", "true", "yes", "on"}
        # Research opt-in: instead of the fixed 4+4 column split, walk every column
        # but the busiest-miss one first and leave that one column as the last group.
        # Same total H2D bytes and launches; shortens the exposed tail GEMV.
        self.fused_group_trailer = os.getenv("FREETOKEN_FUSED_GROUP_TRAILER", "").strip().lower() in {"1", "true", "yes", "on"}
        # Research opt-in: fuse the trailer row's H2D into the trailer route's own
        # GEMV kernels (read the row zero-copy from host, write the slot in pass), so
        # the row's copy no longer has a GEMV tail after it. Implies the trailer
        # schedule; needs the fused multi-bank copy descriptor for the host pointers.
        self.fused_group_copy_gemv = os.getenv("FREETOKEN_FUSED_GROUP_COPY_GEMV", "").strip().lower() in {"1", "true", "yes", "on"}
        if self.fused_group_copy_gemv:
            self.fused_group_trailer = True
        if self.fused_group_trailer:
            self.fused_group_moe = True
        # Measurement only: accumulate per-column/per-group miss counts from the
        # split kernel into device buffers, exposed through the telemetry snapshot.
        self.fused_group_stats = os.getenv("FREETOKEN_FUSED_GROUP_STATS", "").strip().lower() in {"1", "true", "yes", "on"}
        # Measurement control: pin the trailer column instead of picking the busiest
        # one, to isolate what the dynamic choice is worth. -1 = dynamic (shipped).
        self.fused_group_last_col = int(os.getenv("FREETOKEN_FUSED_GROUP_LAST_COL", "-1"))
        # Measurement knob: FREETOKEN_FUSED_GROUP_NOSPLIT=1 keeps the fused kernels but
        # copies the whole plan before either group, isolating fusion from overlap.
        self.fused_group_split = os.getenv("FREETOKEN_FUSED_GROUP_NOSPLIT", "").strip().lower() not in {"1", "true", "yes", "on"}
        policy_ids = {"lru": 0}
        assert self.cache_policy in policy_ids
        assert self.decode_target in ("gpu", "cpu", "hybrid"), self.decode_target
        if self.layer_layouts is not None:
            assert self.layout is None, "pass layout or layer_layouts, not both"
            assert len(self.layer_layouts) == self.num_layers, (len(self.layer_layouts), self.num_layers)
            if any(spec.resident for layout in self.layer_layouts for spec in layout.values()):
                raise ValueError("experts of several formats cannot use a kernel with GPU-resident alphas (marlin, b12x)")
        elif self.layout is None:
            assert self.quant_format in _BANK_SCHEMAS, f"unknown quant_format {self.quant_format!r}"
        if self.pool_sizes is None:
            self.pool_of_layer = [0] * self.num_layers
            self.pool_sizes = [self.cache_size]
        self.pool_of_layer = list(self.pool_of_layer)
        self.pool_sizes = list(self.pool_sizes)
        assert len(self.pool_of_layer) == self.num_layers, (len(self.pool_of_layer), self.num_layers)
        assert sorted(set(self.pool_of_layer)) == list(range(len(self.pool_sizes))), self.pool_of_layer
        assert sum(self.pool_sizes) == self.cache_size and min(self.pool_sizes) > 0, (self.pool_sizes, self.cache_size)
        # Attached by the engine for decode_target == "cpu" (CpuMoeExecutor); None
        # for the GPU decode path.
        self.cpu_executor = None
        # MoE layer ids whose decode runs on the CPU executor; the rest use the GPU
        # offload/PCIe path. Set by the engine after construction (empty = all-GPU,
        # all layers = the plain --moe-strategy cpu case).
        self.cpu_layer_ids: frozenset = frozenset()
        # hybrid: locked (unpinned) layers that keep slots of their own pools and fetch part of their misses through locked_fetch's pinned staging
        self.locked_hybrid: frozenset = frozenset()
        self.locked_fetch = None  # moe.locked_fetch.LockedLayerFetch, set by the engine with locked_hybrid
        # Bank row layouts, set by set_bank_sources: layouts[g][k] is (dtype, row shape) of bank k (layouts of two quant tags may be equal), layer_layout[l] is layer l's g.
        # With one (dtype, row shape) per bank a bank cache is typed [cache_size, *row]; with several, or with pads, it is a byte segment each pool views with its own layout.
        self.layouts: list[tuple[tuple[torch.dtype, tuple[int, ...]], ...]] = []
        self.layer_layout: list[int] = [0] * self.num_layers
        # _pad_bytes[g][k]: zeroed bytes after the last row of every pool and staging buffer of layout g in bank k, for kernels that read past it (16-aligned)
        self._pad_bytes: list[list[int]] = []
        self._raw_banks = False
        # num_experts floor + nvfp4_marlin slot cap, shared with the runtime-rebuild path.
        self.validate_rebuild(self.cache_size, self.pool_sizes)
        assert not self.prefill_overlap or self.cache_size >= 2 * self.num_experts, (
            "Prefill overlap borrows two full expert-layer buffers from the unified MoE "
            "cache, so cache_size must be at least 2 * num_experts "
            "(raise moe_cache_size or disable moe_prefill_overlap)"
        )
        self.cache_policy_id = policy_ids[self.cache_policy]
        # Profile-guided static hot set (env FREETOKEN_MOE_PIN_PROFILE): a [num_layers,
        # num_experts] int32 slot map, -1 when the expert is not pinned. place_pins copies
        # the rows into the reserved slots once; ensure_experts keeps the slots' usage
        # sentinel alive so the LRU never evicts them.
        self.pin_slot_for_id: torch.Tensor | None = None
        self._pin_ids: torch.Tensor | None = None
        self._pin_slots: torch.Tensor | None = None
        self._pin_slots_global: torch.Tensor | None = None
        self._pin_layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._pin_value: torch.Tensor | None = None
        self.pin_transient: list[int] = []
        self._pin_profile: str | None = None
        self._pin_rows = 0
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Reverse map, in the flat id space flashlib's slot_cache works in:
        # id == layer_id * num_experts + expert, so one array replaces the (layer,
        # expert) pair and evicting a slot needs no decode.
        self.id_of_slot = torch.full(
            (self.cache_size,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=self.device)
        # Dynamic active upper bound for CUDA VMM elastic shrink/grow (0 CUDA Graph recapture!)
        self._max_slots_capacity: int = int(self.cache_size)
        self._active_slots: int = int(self.cache_size)
        self.active_slots_gpu = torch.tensor([self.cache_size], dtype=torch.int32, device=self.device)
        floor_min = 2 * self.num_experts if self.prefill_overlap else self.num_experts
        self.min_moe_slots = min(self._max_slots_capacity, max(floor_min, int(self.min_moe_slots)))
        self._vmm_bank_regions: dict[str, object] = {}
        self._vmm_bank_mapped_slabs: dict[str, int] = {}
        self._vmm_bank_row_bytes: dict[str, int] = {}
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        self.active_mask = torch.zeros((self.num_experts,), dtype=torch.int32, device=self.device)
        # lru_ensure validates these against plan = min(batch * top_k, cache_size), so num_experts elements would under-size them
        plan_slots = max(self.num_experts, self.cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Secondary copy-plan buffers for M3-c dual-microbatch Ping-Pong (plan_slot=1, zero race with plan_slot=0).
        self._pp_evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._pp_src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._pp_num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Dedicated double-buffered plan buffers for M3-b speculative lookahead prefetch (disjoint from evict_slots).
        pref_cap = max(64, self.num_experts)
        self._pref_evict_slots = [
            torch.empty((pref_cap,), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self._pref_src_indices = [
            torch.empty((pref_cap,), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self._pref_num_indices = [
            torch.zeros((1,), dtype=torch.int64, device=self.device) for _ in range(2)
        ]
        self.pref_stats = torch.zeros((3,), dtype=torch.int64, device=self.device)
        # Opt-in CUDA-event exposed-pcieW profiler (None by default -> zero overhead).
        self._pciew_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None
        # hybrid only: full missing count BEFORE the per-step fetch cap (num_indices holds
        # the capped count that copy_missing actually fetches). The difference is what the
        # CPU computes this step. Written by the hybrid ensure kernel.
        self.num_missing_full = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: per-(layer, expert) last-active decode step (LRU on the expert), -1
        # if never active. The hybrid ensure kernel reads it to pick which capped misses to
        # fetch (most-recently active first) and bumps it for every active expert.
        self.expert_recency = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        # hybrid TinyLFU-BIP: compact age-decayed per-(layer, expert) frequency counter
        # used under multi-token verify/batch (T>=4) to prevent cyclic LRU thrashing.
        self._expert_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=self.device
        )
        # Host source banks (one [num_experts, ...] tensor per layer, so layers can
        # carry independent host attributes -- see layer_residency) and their GPU
        # slot caches, keyed by the format's bank schema (attached by
        # set_bank_sources). The GPU slot cache stays one unified pool per bank.
        if self.layer_layouts is not None:
            self.bank_schema = tuple(dict.fromkeys(
                role for layout in self.layer_layouts for role, spec in layout.items() if not spec.resident
            ))
        elif self.layout is not None:
            self.bank_schema = tuple(role for role, spec in self.layout.items() if not spec.resident)
        else:
            self.bank_schema = _BANK_SCHEMAS[self.quant_format]
        self.bank_sources: dict[str, list[torch.Tensor]] = {}
        self.bank_caches: dict[str, torch.Tensor] = {}
        # per-layer host residency: the GPU movement paths require "pinned"; LOCKED/PAGEABLE layers decode on the CPU executor (locked_hybrid ones also from their slots) and prefill via copy_missing's pageable branch
        # _unpinned_layers is the derived id set the hot paths test against
        self.layer_residency: list[str] = []
        self._unpinned_layers: frozenset = frozenset()
        # marlin/b12x per-expert global scales ([L*E], GPU resident, see set_alphas).
        self.gate_up_alpha: torch.Tensor | None = None
        self.down_alpha: torch.Tensor | None = None
        # Opt-in decode miss-rate instrumentation. Accumulated on-device (no per-step host
        # sync); read via ``decode_miss_stats``. Graph-safe: the ``+=`` is captured into the
        # decode graph and re-executes with each replay's REAL routing (record_decode_stats
        # must be enabled before capture — see engine graph setup). The only graph artifact
        # is a one-off warm-up increment at capture time (<0.1% over a session).
        self.collect_stats = False
        # [num_layers, N_STATS] -- ensure_experts passes lru_stats[layer_id] straight to
        # the kernel, which accumulates in the same launch. The stat_* tensors below are
        # the hybrid path's: views of one buffer its kernel accumulates into the same way.
        self.lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )
        # (missing, fetched, active, calls), then the same per layer
        stat_buf = torch.zeros(4 * (self.num_layers + 1), dtype=torch.int64, device=self.device)
        self.hybrid_stats = (stat_buf[:4], stat_buf[4:])
        # hybrid only: stat_fetched counts the experts actually fetched over PCIe (<= stat_missing).
        # The CPU computes stat_missing - stat_fetched of them.
        self.stat_missing, self.stat_fetched, self.stat_active, self.stat_calls = stat_buf[:4].unbind()
        # Per-layer counterparts of the scalars above (indexed by MoE-layer id). Same
        # device-side accumulation (graph-safe: layer_id is a static index per graph node),
        # so one req's per-layer miss rate is readable via decode_miss_stats_per_layer().
        per_layer = stat_buf[4:].view(self.num_layers, 4)
        self.stat_missing_layer, self.stat_fetched_layer = per_layer[:, 0], per_layer[:, 1]
        self.stat_active_layer, self.stat_steps_layer = per_layer[:, 2], per_layer[:, 3]
        # Opt-in decode routing histogram (per layer, per expert) for cache-skew
        # analysis. Accumulated in ``ensure_experts`` from the raw expert ids before the
        # kernel rewrites them to slots. Only accurate with CUDA graphs disabled (the
        # captured graph would not re-run this host-side scatter on replay).
        self.collect_decode_freq = False
        # Research-only eager trace: one (layer, raw expert ids) entry per layer-step.
        self.collect_route_sequence = False
        self.route_sequence: list[tuple[int, torch.Tensor]] = []
        # decode-token ids aligned with route_sequence when collecting a dataset
        self.route_tokens: list[tuple[int, torch.Tensor]] = []
        self.decode_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int64, device=self.device
        )
        # (per-layer sources, cache) per bank, in schema order. Every piece of cache
        # machinery that moves bank bytes (copy_missing, the prefill double buffers,
        # the pool and staging views) iterates this list, so the slot cache is bank-count agnostic.
        self.banks: list[tuple[list[torch.Tensor], torch.Tensor]] = []
        # Fused multi-bank copy descriptor (built by set_bank_sources/_build_copy_plan).
        # Source pointers are per layer (_copy_src_ptrs[layer_id] -> [num_banks] device
        # tensor); dst pointers are per pool and row bytes per layout.
        self._copy_fused_ok = False
        self._copy_blocks_per_bank = 2
        self._copy_dst_ptrs: torch.Tensor | None = None
        self._copy_dst_ptrs_pool: list[torch.Tensor] | None = None
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] | None = None
        # gate_up/down bank-group slices of the descriptor, for the bank-split overlap.
        self._copy_bank_split_ok = False
        self._copy_dst_ptrs_pool_gu: list[torch.Tensor] | None = None
        self._copy_dst_ptrs_pool_dn: list[torch.Tensor] | None = None
        self._copy_src_ptrs_gu: list[torch.Tensor] | None = None
        self._copy_src_ptrs_dn: list[torch.Tensor] | None = None
        self._copy_feat_bytes_gu: list[torch.Tensor] | None = None
        self._copy_feat_bytes_dn: list[torch.Tensor] | None = None
        # ZipFloat compressed-H2D state (set by _init_zipfloat, None while default-off).
        self.zipfloat = None
        self._zf_decode_stream: torch.cuda.Stream | None = None
        self._zf_stats: torch.Tensor | None = None
        self._zf_stage: list[dict[str, torch.Tensor] | None] = [None, None]
        self._zf_stage_rows = [0, 0]
        # The layer whose misses ensure_experts/materialize_layer staged last; consumed
        # by copy_missing to pick the per-layer source (part of the same pending-copy
        # state as evict_slots/src_indices/num_indices).
        # _pending_whole_layer records WHICH staged it: the pageable branch is only sound after materialize_layer
        self._pending_src_layer: int | None = None
        self._pending_src_layer_pp: int | None = None
        self._pending_whole_layer = False
        self._pending_fetch_cap: int | None = None  # the last hybrid ensure's cap on its fetch count
        # The two prefill staging buffers are the first 2 * _stage_bytes[k] bytes of every bank, on top of the first pools.
        # _stage_views[g][b] are buffer b's per-bank [num_experts, ...] views for layout g; _inval[b] are the global slots it overwrites.
        self._stage_bytes: list[int] = []
        self._stage_views: list[list[tuple[torch.Tensor, ...] | None]] = []
        # _stage_tails[g][b]: the pad after buffer b's rows in layout g
        self._stage_tails: list[list[list[torch.Tensor]]] = []
        self._inval: list[slice | torch.Tensor] = []
        self.prefill_copy_stream: torch.cuda.Stream | None = None
        self.prefill_begin_event: torch.cuda.Event | None = None
        self.prefill_ready_events: list[torch.cuda.Event] = []
        self.prefill_release_events: list[torch.cuda.Event] = []
        self._prefill_buffer_layer: list[int | None] = [None, None]
        self._prefill_buffer_released: list[bool] = [True, True]
        self._prefill_buffer_has_release_event: list[bool] = [False, False]
        # hit-D2D split state: pinned begin-of-chunk snapshot of slot_for_id (the
        # classification input; frozen for the chunk -- no decode runs inside one,
        # and buffer invalidation only clears slots under the staging buffers, which classify as
        # miss regardless), the lazily resolved batch-memcpy entry point (False =
        # unavailable), and row counters for cache reports.
        self._prefill_slot_snapshot: torch.Tensor | None = None
        self._prefill_snapshot_np = None
        self._prefill_hit_d2d_active = False
        self._hit_d2d_fallback_logged = False
        self._batch_memcpy = None
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_active_experts = 0
        self.prefill_active_hit_experts = 0
        self.prefill_active_cpu_experts = 0
        self.prefill_active_gpu_miss_experts = 0
        self._explicit_copy_stream: torch.cuda.Stream | None = None
        self._slice_pools()

    def _pool_layout(self, pool: int) -> int:
        return self.layer_layout[self.pool_of_layer.index(pool)]

    def _bank_rows(self, k: int, layout: int, offset: int, nrows: int) -> torch.Tensor:
        """``nrows`` rows of bank ``k`` in ``layout``, starting ``offset`` bytes into the bank cache."""
        cache = self.banks[k][1]
        row = self._row_bytes[layout][k]
        if not self._raw_banks:
            first = offset // row
            return cache if first == 0 and nrows == cache.shape[0] else cache[first : first + nrows]
        dtype, shape = self.layouts[layout][k]
        return cache[offset : offset + nrows * row].view(dtype).view(nrows, *shape)

    def _bank_bytes(self, k: int, pool_sizes: list[int]) -> int:
        """Bytes of raw bank ``k``: each pool's slots and pad, plus the largest pad, so two staging buffers fit wherever two layers of slots do."""
        layouts = [self._pool_layout(p) for p in range(len(pool_sizes))]
        slots = sum(s * self._row_bytes[g][k] + self._pad_bytes[g][k] for g, s in zip(layouts, pool_sizes))
        return slots + max(pads[k] for pads in self._pad_bytes)

    def _stage_fits(self, buffers: int) -> bool:
        return all(c.numel() * c.element_size() >= buffers * s for (_, c), s in zip(self.banks, self._stage_bytes))

    def _slice_pools(self) -> None:
        E = self.num_experts
        bases = [0]
        for size in self.pool_sizes[:-1]:
            bases.append(bases[-1] + size)
        self.pool_bases = bases
        spans = list(zip(bases, self.pool_sizes))

        def cut(t: torch.Tensor, b: int, s: int) -> torch.Tensor:
            return t if s == t.shape[0] else t[b : b + s]

        self._pool_id_of_slot = [cut(self.id_of_slot, b, s) for b, s in spans]
        self._pool_usage = [cut(self.usage, b, s) for b, s in spans]
        # rows[k][p]: bytes of one slot of pool p in bank k; before the banks exist, one unit per slot with a stage of E
        if self.banks:
            rows = [[self._row_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            pads = [[self._pad_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            stage = self._stage_bytes
        else:
            rows, pads, stage = [[1] * len(spans)], [[0] * len(spans)], [E]
        offsets = []
        for row, pad in zip(rows, pads):
            offsets.append([0])
            for s, r, d in zip(self.pool_sizes[:-1], row, pad):
                offsets[-1].append(offsets[-1][-1] + s * r + d)
        self._pool_offsets = offsets
        # local slots below this index overlap the prefill staging area in some bank; a pool's zero-byte rows (a role its kernel does not read) overlap nothing
        self._pool_stable_from = [
            max((min(max(-(-(2 * stage[k] - offsets[k][p]) // rows[k][p]), 0), s) for k in range(len(rows)) if rows[k][p]), default=0)
            for p, s in enumerate(self.pool_sizes)
        ]
        self._inval = []
        for b in range(2):
            mask = torch.zeros(self.cache_size, dtype=torch.bool)
            for k in range(len(rows)):
                lo, hi = b * stage[k], (b + 1) * stage[k]
                for p, (base, s) in enumerate(spans):
                    if not rows[k][p]:
                        continue
                    first = max((lo - offsets[k][p]) // rows[k][p], 0)
                    end = min(-(-(hi - offsets[k][p]) // rows[k][p]), s)
                    mask[base + first : base + max(first, end)] = True
            idx = mask.nonzero().flatten()
            if idx.numel() == 0 or int(idx[-1] - idx[0]) + 1 == idx.numel():
                self._inval.append(slice(int(idx[0]), int(idx[-1]) + 1) if idx.numel() else slice(0, 0))
            else:
                self._inval.append(idx.to(self.device))
        self._stage_dirty = [False, False]
        if not self.banks:
            self._pool_bank_views, self._stage_views, self._stage_tails = [], [], []
            return
        self._pool_bank_views = [
            tuple(self._bank_rows(k, self._pool_layout(p), offsets[k][p], s) for k in range(len(self.banks)))
            for p, s in enumerate(self.pool_sizes)
        ]
        self._stage_views = [
            [
                tuple(self._bank_rows(k, g, b * stage[k], E) for k in range(len(self.banks))) if self._stage_fits(b + 1) else None
                for b in range(2)
            ]
            for g in range(len(self.layouts))
        ]
        self._stage_tails = [
            [[self.banks[k][1][b * stage[k] + E * row[k] :][: pad[k]] for k in range(len(self.banks)) if pad[k] and self._stage_fits(b + 1)] for b in range(2)]
            for row, pad in zip(self._row_bytes, self._pad_bytes)
        ]

    def stage_views(self, layer_id: int, buffer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank ``[num_experts, ...]`` views of prefill staging buffer ``buffer_id`` in ``layer_id``'s layout; row == expert id."""
        views = self._stage_views[self.layer_layout[layer_id]][buffer_id]
        assert views is not None, f"the slot cache is too small for staging buffer {buffer_id}"
        return views

    def pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(id_of_slot, usage)`` views of the pool that serves ``layer_id``."""
        p = self.pool_of_layer[layer_id]
        return self._pool_id_of_slot[p], self._pool_usage[p]

    def pool_slots(self, layer_id: int) -> int:
        return self.pool_sizes[self.pool_of_layer[layer_id]]

    def pool_bank_views(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank slot views of the pool that serves ``layer_id``, indexed by its local slot ids."""
        assert self.banks, "set_bank_sources must register the banks first"
        return self._pool_bank_views[self.pool_of_layer[layer_id]]

    def set_bank_sources(
        self,
        sources: dict[str, list[torch.Tensor]],
        layer_residency: list[str] | None = None,
        layer_tags: list | None = None,
        row_tail_bytes: dict[str, list[int]] | None = None,
    ) -> None:
        """Attach the host (CPU pinned) expert source banks and allocate a GPU slot
        cache per bank, following the format's bank schema.

        Every bank is a list of ``num_layers`` tensors, one ``[num_experts, ...]``
        per layer (independent allocations, so each layer can carry its own host
        attributes); each slot cache mirrors the bank's row shape and dtype as one
        unified GPU pool. The row layouts are produced by the weight loaders /
        repackers (see ``_BANK_SCHEMAS`` and :mod:`freetoken.layers.quantization.moe.nvfp4`)
        -- the cache machinery is layout-agnostic and just moves rows.

        ``layer_residency`` labels each layer with a ``HostResidency`` value (default: all pinned).
        Non-pinned (LOCKED/PAGEABLE) layers have no device address: they must be in ``cpu_layer_ids`` (set BEFORE this call) and the copy plan skips their rows. Prefill moves them with ``copy_missing``'s whole-layer pageable branch, so prefill overlap is incompatible with them; ``locked_hybrid`` layers also fetch decode misses through ``locked_fetch``.

        ``layer_tags`` names each layer's quant (see :func:`bank_layouts`); layers of different tags never share a pool.

        ``row_tail_bytes`` gives, per bank and layer, how many bytes past the last row the kernel reads; every pool and staging buffer is then followed by that many zero bytes.
        """
        from freetoken.moe.legacy_format import canonical_role
        from freetoken.moe.host_banks import HostResidency

        # loaders and FTW files may still name the banks the old way (gate_up_packed, ...)
        by_role = {canonical_role(name): per_layer for name, per_layer in sources.items()}
        if set(by_role) != {canonical_role(n) for n in self.bank_schema}:
            raise AssertionError(
                f"banks {sorted(sources)} do not match the {self.quant_format!r} schema {self.bank_schema}"
            )
        sources = {name: by_role[canonical_role(name)] for name in self.bank_schema}
        residency = layer_residency or [HostResidency.PINNED.value] * self.num_layers
        assert len(residency) == self.num_layers, (len(residency), self.num_layers)
        unpinned = frozenset(
            i for i, r in enumerate(residency) if r != HostResidency.PINNED.value
        )
        if unpinned:
            if not unpinned <= self.cpu_layer_ids:
                raise ValueError(
                    f"non-pinned layers {sorted(unpinned - self.cpu_layer_ids)} are not in "
                    f"cpu_layer_ids: a layer without a device address can only decode on "
                    f"the CPU executor (set cache.cpu_layer_ids before set_bank_sources)"
                )
            if self.prefill_overlap:
                raise ValueError(
                    "prefill overlap DMAs from registered banks; it must be disabled "
                    "when any layer is LOCKED/PAGEABLE (the engine does this)"
                )
        self._unpinned_layers = unpinned
        self.layer_residency = list(residency)
        for name in self.bank_schema:
            per_layer = sources[name]
            assert len(per_layer) == self.num_layers, (name, len(per_layer))
            for layer_id, source in enumerate(per_layer):
                assert source.is_contiguous(), f"bank {name!r} layer {layer_id} must be contiguous"
                assert source.size(0) == self.num_experts, (name, layer_id, source.shape)
                spec = self.layout[name] if self.layout is not None else None
                if self.layer_layouts is not None:
                    spec = self.layer_layouts[layer_id].get(name)
                    if spec is None and source.numel() != 0:
                        raise ValueError(f"layer {layer_id}'s expert kernel reads no {name!r} bank, so it takes a zero-byte placeholder")
                if spec is not None:
                    if tuple(source.shape[1:]) != tuple(spec.shape) or source.dtype != spec.dtype:
                        raise ValueError(
                            f"bank {name!r} rows are {tuple(source.shape[1:])} {source.dtype} but the expert kernel's layout "
                            f"wants {tuple(spec.shape)} {spec.dtype}; the banks were packed for another kernel"
                        )
            self.bank_sources[name] = list(per_layer)
        keys = bank_layouts(sources, layer_tags)
        unique = list(dict.fromkeys(keys))
        self.layouts = [banks for _, banks in unique]
        self.layer_layout = [unique.index(key) for key in keys]
        for p in range(len(self.pool_sizes)):
            mixed = {self.layer_layout[l] for l, q in enumerate(self.pool_of_layer) if q == p}
            assert len(mixed) == 1, f"slot pool {p} holds layers of {len(mixed)} layouts; a pool needs one"
        self._pad_bytes = [[0] * len(self.bank_schema) for _ in self.layouts]
        if row_tail_bytes is not None:
            tails = {canonical_role(name): per_layer for name, per_layer in row_tail_bytes.items()}
            for k, name in enumerate(self.bank_schema):
                for layer_id, tail in enumerate(tails[canonical_role(name)]):
                    g = self.layer_layout[layer_id]
                    self._pad_bytes[g][k] = max(self._pad_bytes[g][k], -(-tail // 16) * 16)
        self._raw_banks = len(set(self.layouts)) > 1 or any(map(any, self._pad_bytes))
        self._row_bytes = [[math.prod(shape) * dtype.itemsize for dtype, shape in layout] for layout in self.layouts]
        if self._raw_banks:
            # every pool view and staging buffer starts on a row boundary of its own layout
            assert all(r % 16 == 0 for rows in self._row_bytes for r in rows), self._row_bytes
        self._stage_bytes = [
            self.num_experts * max(rows[k] for rows in self._row_bytes) + max(pads[k] for pads in self._pad_bytes)
            for k in range(len(self.bank_schema))
        ]
        self._alloc_banks()
        if not self._stage_fits(1):
            raise ValueError(f"MoE cache of {self.cache_size} slots cannot stage one whole layer of experts")
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning("Disabling MoE prefill overlap: the slot cache cannot hold two whole layers of experts")
            self.prefill_overlap = False
        self._slice_pools()
        self._build_copy_plan()
        self._init_zipfloat()
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def _alloc_banks(self) -> None:
        if (
            self.vmm_pool is not None
            and self.device.type == "cuda"
            and not self._raw_banks
            and len(self.pool_sizes) == 1
        ):
            pool = self.vmm_pool
            sb = int(pool.slab_bytes)
            row_bytes_list = [int(self._row_bytes[0][k]) for k in range(len(self.bank_schema))]
            # Determine the largest initial active_slots <= cache_size that fits in pool.free_slabs
            def _slabs_for_slots(n_slots: int) -> list[int]:
                return [max(1, math.ceil(n_slots * rb / sb)) if rb > 0 else 0 for rb in row_bytes_list]

            init_slots = self._max_slots_capacity
            while init_slots > self.min_moe_slots and sum(_slabs_for_slots(init_slots)) > pool.free_slabs:
                init_slots -= 1
            if sum(_slabs_for_slots(init_slots)) > pool.free_slabs:
                # Fit within whatever free slabs exist (never fail silently)
                while init_slots > 1 and sum(_slabs_for_slots(init_slots)) > pool.free_slabs:
                    init_slots -= 1
            init_slabs = _slabs_for_slots(init_slots)
            self._active_slots = init_slots
            self.active_slots_gpu.fill_(init_slots)
            if init_slots < self._max_slots_capacity:
                self.usage[init_slots:].fill_(9223372036854775807)

            self._vmm_bank_regions = {}
            self._vmm_bank_mapped_slabs = {}
            self._vmm_bank_row_bytes = {}
            for k, name in enumerate(self.bank_schema):
                dtype, shape = self.layouts[0][k]
                rb = row_bytes_list[k]
                max_b = self._max_slots_capacity * rb
                if rb == 0:
                    self.bank_caches[name] = torch.zeros((self._max_slots_capacity, *shape), dtype=dtype, device=self.device)
                    continue
                reg = pool.reserve_region(f"moe.{name}", max_b)
                pool.map_region_tail(f"moe.{name}", 0, init_slabs[k])
                raw_u8 = reg.tensor_u8()
                # Zero ONLY the physically mapped prefix (never touch unmapped tail VA!)
                raw_u8[: init_slabs[k] * sb].zero_()
                self.bank_caches[name] = raw_u8[:max_b].view(dtype).view(self._max_slots_capacity, *shape)
                self._vmm_bank_regions[name] = reg
                self._vmm_bank_mapped_slabs[name] = init_slabs[k]
                self._vmm_bank_row_bytes[name] = rb
            self.banks = [(self.bank_sources[n], self.bank_caches[n]) for n in self.bank_schema]
            logger.info_rank0(
                f"OffloadMoeCache VMM-backed: active_slots={self._active_slots}/{self._max_slots_capacity} "
                f"(min_moe_slots={self.min_moe_slots}, mapped={sum(init_slabs) * sb / 2**30:.2f} GiB)"
            )
            return

        for k, name in enumerate(self.bank_schema):
            if self._raw_banks:
                self.bank_caches[name] = torch.zeros(self._bank_bytes(k, self.pool_sizes), dtype=torch.uint8, device=self.device)
            else:
                dtype, shape = self.layouts[0][k]
                self.bank_caches[name] = torch.zeros((self.cache_size, *shape), dtype=dtype, device=self.device)
        self.banks = [(self.bank_sources[n], self.bank_caches[n]) for n in self.bank_schema]

    @property
    def active_slots(self) -> int:
        return int(self._active_slots)

    def can_shrink_slots(self) -> bool:
        return bool(self.vmm_pool is not None and self._vmm_bank_regions and self._active_slots > self.min_moe_slots)

    def _vmm_slabs_needed_for_slots(self, n_slots: int) -> dict[str, int]:
        sb = int(self.vmm_pool.slab_bytes)
        return {
            name: (max(1, math.ceil(n_slots * rb / sb)) if rb > 0 else 0)
            for name, rb in self._vmm_bank_row_bytes.items()
        }

    def shrink_slots(self, new_active_slots: int) -> int:
        """Evict tail slots ``[new_active, old_active)`` while preserving hot ``[0, new_active)`` experts,
        unmap 2 MiB tail slabs back to ``UnifiedVMMPool``, and update ``active_slots_gpu`` (0 Graph recapture!).

        Returns the number of 2 MiB physical slabs freed back to ``vmm_pool``.
        """
        if self.vmm_pool is None or not self._vmm_bank_regions:
            return 0
        old_active = self._active_slots
        target = max(self.min_moe_slots, min(int(new_active_slots), old_active))
        if target >= old_active:
            return 0
        # 1. Fence all in-flight MoE GEMMs / async copies before mutating slot maps or unmapping VA!
        torch.cuda.synchronize(self.device)
        # 2. Evict ONLY tail [target, old_active); preserve hot experts in [0, target) untouched!
        tail_ids = self.id_of_slot[target:old_active]
        valid_tail = tail_ids[tail_ids >= 0].long()
        if valid_tail.numel() > 0:
            self.slot_for_id.view(-1)[valid_tail] = -1
        self.id_of_slot[target:old_active].fill_(-1)
        self.usage[target:old_active].fill_(9223372036854775807)
        self.active_slots_gpu.fill_(target)
        # 3. Ensure metadata writes are globally visible BEFORE cuMemUnmap!
        torch.cuda.synchronize(self.device)
        # 4. Unmap tail 2 MiB slabs across every bank back to UnifiedVMMPool
        need_map = self._vmm_slabs_needed_for_slots(target)
        freed_total = 0
        for name, need_s in need_map.items():
            cur_s = self._vmm_bank_mapped_slabs[name]
            if need_s < cur_s:
                freed_total += self.vmm_pool.unmap_region_tail(f"moe.{name}", need_s, cur_s - need_s)
                self._vmm_bank_mapped_slabs[name] = need_s
        self._active_slots = target
        return freed_total

    def shrink_for_slabs(self, need_slabs: int) -> int:
        """Shrink active MoE slots down (bounded by ``min_moe_slots``) to release >= ``need_slabs`` slabs."""
        if need_slabs <= 0 or not self.can_shrink_slots():
            return 0
        cur_tot = sum(self._vmm_bank_mapped_slabs.values())
        # Binary search largest target in [min_moe_slots, _active_slots] releasing >= need_slabs
        lo, hi = self.min_moe_slots, self._active_slots
        best = self.min_moe_slots
        while lo <= hi:
            mid = (lo + hi) // 2
            mid_slabs = sum(self._vmm_slabs_needed_for_slots(mid).values())
            if cur_tot - mid_slabs >= need_slabs:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return self.shrink_slots(best)

    def grow_slots(self, new_active_slots: int) -> int:
        """Map 2 MiB slabs from ``UnifiedVMMPool`` into tail VA and enable ``[old, new)`` slots (0 Graph recapture!).

        Returns the number of additional MoE slots activated.
        """
        if self.vmm_pool is None or not self._vmm_bank_regions:
            return 0
        old_active = self._active_slots
        target = min(self._max_slots_capacity, max(int(new_active_slots), old_active))
        if target <= old_active:
            return 0
        # Clamp target to fit currently available free slabs in vmm_pool
        cur_map = self._vmm_bank_mapped_slabs
        avail = self.vmm_pool.free_slabs
        lo, hi = old_active, target
        best = old_active
        while lo <= hi:
            mid = (lo + hi) // 2
            req_map = self._vmm_slabs_needed_for_slots(mid)
            add_s = sum(max(0, req_map[n] - cur_map[n]) for n in req_map)
            if add_s <= avail:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best <= old_active:
            return 0
        req_map = self._vmm_slabs_needed_for_slots(best)
        sb = int(self.vmm_pool.slab_bytes)
        for name, target_s in req_map.items():
            cur_s = cur_map[name]
            if target_s > cur_s:
                self.vmm_pool.map_region_tail(f"moe.{name}", cur_s, target_s - cur_s)
                reg = self.vmm_pool.regions[f"moe.{name}"]
                reg.tensor_u8()[cur_s * sb : target_s * sb].zero_()
                cur_map[name] = target_s
        self.id_of_slot[old_active:best].fill_(-1)
        self.usage[old_active:best].fill_(0)
        self.active_slots_gpu.fill_(best)
        torch.cuda.synchronize(self.device)
        self._active_slots = best
        return best - old_active

    def grow_slots_from_vmm(self) -> int:
        """Grow active MoE slots as far as ``UnifiedVMMPool.free_slabs`` permits (up to ``_max_slots_capacity``)."""
        return self.grow_slots(self._max_slots_capacity)

    def _build_copy_plan(self) -> None:
        self._build_fused_copy_plan()
        if self._copy_fused_ok or self.device.type != "cuda" or not self.banks:
            return
        for k, name in enumerate(self.bank_schema):
            for rows in self._row_bytes:
                if rows[k] % 128:
                    raise RuntimeError(
                        f"MoE bank {name!r} rows are {rows[k]} bytes (not a multiple of 128): "
                        f"only the fused multi-bank copy can move them, but it is disabled"
                    )

    def _build_fused_copy_plan(self) -> None:
        """Precompute the fused multi-bank copy descriptor (base addrs + per-row bytes).

        Built once here (and on :meth:`rebuild`, which reallocates the slot caches);
        the addresses are fixed for the cache's lifetime so the descriptor tensors are
        CUDA-graph safe. Disabled (-> per-bank fallback) if any bank's row bytes or base
        address is not 16-byte aligned, or via FREETOKEN_FUSED_COPY=0.
        """
        self._copy_fused_ok = False
        self._copy_dst_ptrs = None
        self._copy_dst_ptrs_pool = None
        self._copy_src_ptrs = None
        self._copy_feat_bytes = None
        self._copy_dst_ptrs_host: list[int] = []
        self._copy_src_ptrs_host: list[list[int]] = []
        self._gather_bank_ids: list[list[int]] = []
        self._gather_feat_bytes: list[torch.Tensor | None] = []
        self._gather_stage_ptrs: list[list[torch.Tensor] | None] = []
        self._gather_pool_ptrs: list[torch.Tensor | None] = []
        if not _FUSED_COPY or self.device.type != "cuda" or not self.banks:
            return
        from freetoken.kernel.pinned import device_ptr

        aligned = [self._stage_bytes] + self._row_bytes + self._pool_offsets
        if any(n % 16 for ns in aligned for n in ns) or any(c.data_ptr() % 16 for _, c in self.banks):
            return  # leave fused disabled; copy_missing uses the per-bank path
        dst_ptrs = [cache.data_ptr() for _, cache in self.banks]
        layer_src_ptrs = [[] for _ in range(self.num_layers)]
        for per_layer, _ in self.banks:
            for layer_id, source in enumerate(per_layer):
                if layer_id in self._unpinned_layers:
                    # unregistered layer: no device alias exists, and the row is never consumed (CPU decode; pageable prefill)
                    # a 0 placeholder keeps the descriptor shape
                    layer_src_ptrs[layer_id].append(0)
                    continue
                if source.numel() == 0:
                    layer_src_ptrs[layer_id].append(0)  # placeholder bank: zero bytes per row, never dereferenced
                    continue
                # The kernel dereferences these on the GPU, so store each host bank's
                # device alias (== data_ptr() under UVA identity; differs on
                # Windows/WDDM).
                src_dev = device_ptr(source)
                if src_dev % 16 != 0:
                    return
                layer_src_ptrs[layer_id].append(src_dev)

        def ptrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        self._copy_dst_ptrs = ptrs(dst_ptrs)
        self._copy_dst_ptrs_pool = [
            self._copy_dst_ptrs if all(o[p] == 0 for o in self._pool_offsets)
            else ptrs([d + o[p] for d, o in zip(dst_ptrs, self._pool_offsets)])
            for p in range(len(self.pool_sizes))
        ]
        self._copy_src_ptrs = [ptrs(values) for values in layer_src_ptrs]
        self._copy_feat_bytes = [ptrs(rows) for rows in self._row_bytes]
        self._copy_dst_ptrs_host = dst_ptrs
        self._copy_src_ptrs_host = layer_src_ptrs
        # hit-D2D gather serves only the big banks; small banks are whole-layer
        # H2D entries (see _SMALL_BANK_FEAT_BYTES), so their rows never need D2D.
        # The gather copies cache rows of the layer's pool into its staging buffer, row == expert id.
        self._gather_bank_ids = [[k for k, r in enumerate(rows) if r >= _SMALL_BANK_FEAT_BYTES] for rows in self._row_bytes]
        for g, ids in enumerate(self._gather_bank_ids):
            self._gather_feat_bytes.append(ptrs([self._row_bytes[g][k] for k in ids]) if ids else None)
            self._gather_stage_ptrs.append(
                [ptrs([dst_ptrs[k] + b * self._stage_bytes[k] for k in ids]) for b in range(2)] if ids else None
            )
        for p in range(len(self.pool_sizes)):
            ids = self._gather_bank_ids[self._pool_layout(p)]
            self._gather_pool_ptrs.append(ptrs([dst_ptrs[k] + self._pool_offsets[k][p] for k in ids]) if ids else None)
        # Full-bank D2D descriptors (every bank with r > 0, including scale banks) used to seed
        # empty LRU pool slots from staging buffer 0 during hybrid prefill (1 TB/s VRAM D2D).
        self._seed_bank_ids = [[k for k, r in enumerate(rows) if r > 0] for rows in self._row_bytes]
        self._seed_feat_bytes = [
            ptrs([self._row_bytes[g][k] for k in ids]) if ids else None
            for g, ids in enumerate(self._seed_bank_ids)
        ]
        self._seed_stage0_ptrs = [
            ptrs([dst_ptrs[k] for k in ids]) if ids else None
            for g, ids in enumerate(self._seed_bank_ids)
        ]
        self._seed_pool_ptrs = [
            ptrs([dst_ptrs[k] + self._pool_offsets[k][p] for k in self._seed_bank_ids[self._pool_layout(p)]])
            if self._seed_bank_ids[self._pool_layout(p)]
            else None
            for p in range(len(self.pool_sizes))
        ]
        self._copy_blocks_per_bank = default_blocks_per_bank(self.device)
        self._copy_fused_ok = True
        # Bank-group slices for the bank-split overlap: gate_up family first, down family
        # second. Built here so the capture bakes pointers to stable tensors.
        gu = [k for k, name in enumerate(self.bank_schema) if name.startswith("gate_up")]
        dn = [k for k, name in enumerate(self.bank_schema) if not name.startswith("gate_up")]
        self._copy_bank_split_ok = bool(gu and dn)
        if self._copy_bank_split_ok:
            self._copy_dst_ptrs_pool_gu = [t[gu].contiguous() for t in self._copy_dst_ptrs_pool]
            self._copy_dst_ptrs_pool_dn = [t[dn].contiguous() for t in self._copy_dst_ptrs_pool]
            self._copy_src_ptrs_gu = [t[gu].contiguous() for t in self._copy_src_ptrs]
            self._copy_src_ptrs_dn = [t[dn].contiguous() for t in self._copy_src_ptrs]
            self._copy_feat_bytes_gu = [t[gu].contiguous() for t in self._copy_feat_bytes]
            self._copy_feat_bytes_dn = [t[dn].contiguous() for t in self._copy_feat_bytes]

    # ------------------------------------------------------------------
    # ZipFloat compressed H2D (research opt-in, FREETOKEN_ZIPFLOAT_H2D=1)
    # ------------------------------------------------------------------

    def _init_zipfloat(self) -> None:
        """Build/load the compressed host expert banks and the staged-copy descriptors.

        Default off. Every condition the path cannot serve logs once and leaves
        ``self.zipfloat = None``: the raw H2D path then stays exactly as it is today.
        The BF16 host banks always stay resident -- prefill still streams whole layers
        from them; only decode misses use the compressed representation.
        """
        self.zipfloat = None
        self._zf_stage = [None, None]
        self._zf_stage_rows = [0, 0]
        self._zf_stage_ptrs = None
        self._zf_stage_idx = None
        self._zf_src_ptrs: list[torch.Tensor] = []
        self._zf_feat: list[torch.Tensor] = []
        self._zf_layout: dict[str, list[dict]] = {}
        self._zf_comp_row: list[int] = []
        self._zf_raw_row: list[int] = []
        self._zf_decode_stream: torch.cuda.Stream | None = None
        self._zf_stats: torch.Tensor | None = None

        def off(reason: str) -> None:
            logger.warning(f"ZipFloat H2D requested but unavailable ({reason}); using raw H2D")

        if not _zipfloat_requested():
            return
        if self.device.type != "cuda" or not self.banks:
            return off("no CUDA device or no banks")
        if self.decode_target != "gpu" or self.cpu_layer_ids or self.locked_hybrid:
            return off("decode is not all-GPU")
        if not self.fused_group_moe:
            return off("FREETOKEN_FUSED_GROUP_MOE is not enabled (the decode copy is the fused route-group path)")
        if not self._copy_fused_ok or self._raw_banks:
            return off("the fused multi-bank copy descriptor is unavailable")
        if tuple(self.bank_schema) != ("gate_up", "down"):
            return off(f"bank schema {self.bank_schema} is not (gate_up, down)")
        if any(t.dtype != torch.bfloat16 for per_layer in self.bank_sources.values() for t in per_layer):
            return off("not every expert bank is BF16")
        from freetoken.kernel.pinned import device_ptr
        from freetoken.moe.zipfloat import ZFHostBanks

        sig = "-".join(
            f"{name}{'x'.join(str(d) for d in self.bank_sources[name][0].shape[1:])}"
            for name in self.bank_schema
        )
        tag = f"{self.quant_format}_L{self.num_layers}E{self.num_experts}_{sig}"
        try:
            zf = ZFHostBanks.build_or_load(self.bank_sources, self.bank_schema, tag, self.device)
            if zf is None:
                return off("unsupported expert-bank shape")
            zf.verify(device=self.device)
        except Exception as exc:  # noqa: BLE001 -- any build/load gap must not break serving
            logger.warning(f"ZipFloat H2D disabled: compressed bank build/load failed: {exc}")
            return
        self.zipfloat = zf
        for layer in range(self.num_layers):
            self._zf_src_ptrs.append(
                torch.tensor(
                    [device_ptr(zf.banks[name][layer].host.tensor) for name in self.bank_schema],
                    dtype=torch.int64,
                    device=self.device,
                )
            )
            self._zf_feat.append(
                torch.tensor(
                    [zf.banks[name][layer].stride for name in self.bank_schema],
                    dtype=torch.int64,
                    device=self.device,
                )
            )
            self._zf_comp_row.append(sum(zf.banks[name][layer].stride for name in self.bank_schema))
            self._zf_raw_row.append(sum(self._row_bytes[self.layer_layout[layer]]))
        for name, per_layer in zf.banks.items():
            self._zf_layout[name] = [bl.layout for bl in per_layer]
        self._zf_decode_stream = torch.cuda.Stream(device=self.device)
        if os.getenv("FREETOKEN_ZIPFLOAT_STATS", "").strip().lower() in {"1", "true", "yes", "on"}:
            self._zf_stats = torch.zeros(3, dtype=torch.int64, device=self.device)
        # Pre-size the compressed staging to the plan capacity. Graph capture cannot
        # allocate, and the capture path below passes the full plan so dst/src indices
        # match without reading the device-side count.
        self._ensure_zf_stage(min(self.src_indices.numel(), 64), 1, min(self.src_indices.numel(), 64))
        logger.info(
            "ZipFloat H2D enabled: decode misses copy compressed rows and decode them into the "
            "slot cache on a side stream; prefill stays raw"
        )

    def _ensure_zf_stage(self, rows0: int, rows1: int, plan: int) -> None:
        """Allocate the per-group fixed-stride staging buffers (sized to this schedule's caps).

        Two buffers so group 0 can decode while group 1 copies. Rows are only allocated
        for the route-group caps (7+1 at bs=1), which is the whole extra VRAM this path
        needs: ~35 MiB, not a second copy of a whole layer of experts.
        """
        cap0, cap1 = max(int(rows0), 1), max(int(rows1), 1)
        if cap0 + cap1 < 8:
            cap0 = 8 - cap1
        idx_len = max(plan, cap0, cap1)
        have = self._zf_stage[0]
        if have is not None and cap0 <= self._zf_stage_rows[0] and cap1 <= self._zf_stage_rows[1] and idx_len <= self._zf_stage_idx.numel():
            return
        if have is not None:
            logger.warning(
                f"ZipFloat H2D: growing staging {self._zf_stage_rows} -> {(cap0, cap1)} rows; "
                "this must happen before CUDA-graph capture"
            )
        self._zf_stage_rows = [cap0, cap1]
        self._zf_stage = [
            {
                name: torch.empty((cap, self.zipfloat.stride[name]), dtype=torch.uint8, device=self.device)
                for name in self.bank_schema
            }
            for cap in (cap0, cap1)
        ]
        self._zf_stage_ptrs = [
            torch.tensor(
                [self._zf_stage[b][name].data_ptr() for name in self.bank_schema],
                dtype=torch.int64,
                device=self.device,
            )
            for b in range(2)
        ]
        self._zf_stage_idx = torch.arange(idx_len, dtype=torch.int32, device=self.device)

    def _zf_copy_group(self, layer_id: int, dst_slots: torch.Tensor, src_rows: torch.Tensor,
                       num: torch.Tensor, buffer_id: int, rows: int | None = None) -> None:
        """Copy the pending plan's compressed rows into staging ``buffer_id`` (one launch).

        ``rows`` is the actual host-side plan length in the eager fallback; the plan
        buffers are allocated at the schedule's maximum capacity, so the tensor must be
        sliced to the same L as the staging index or the launcher's TensorMatcher fails.
        """
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        dst_idx = self._zf_stage_idx
        if rows is not None:
            src_rows = src_rows[:rows]
            dst_idx = dst_idx[:rows]
        fast_index_copy_multi_jit(
            self._zf_stage_ptrs[buffer_id],
            self._zf_src_ptrs[layer_id],
            self._zf_feat[layer_id],
            dst_idx,
            src_rows,
            num,
            blocks_per_bank=self._copy_blocks_per_bank,
        )

    def _zf_decode_group(self, layer_id: int, dst_slots: torch.Tensor, num: torch.Tensor,
                         rows: int, buffer_id: int) -> None:
        """Decode staged rows into their cache slots (one launch per bank, device-side count)."""
        from freetoken.moe.zipfloat import zf_kernel as zk

        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        for k, name in enumerate(self.bank_schema):
            bl = self.zipfloat.banks[name][layer_id]
            cache = self.banks[k][1]
            base = self._pool_offsets[k][pool] // 2  # int16 elements
            dst = cache.view(torch.int16).reshape(-1)[base:]
            stage = self._zf_stage[buffer_id][name].reshape(-1)
            zk.zf_decode_plan(
                stage,
                dst,
                dst_slots,
                num,
                self._zf_layout[name][layer_id],
                row_stride=bl.stride,
                dst_row_bytes=self._row_bytes[layout][k],
                rows=rows,
            )

    def _zf_record(self, num: torch.Tensor, layer_id: int) -> None:
        """Accumulate compressed rows/bytes into the opt-in stats buffer (graph-safe)."""
        if self._zf_stats is None:
            return
        self._zf_stats[0:1].add_(num)
        self._zf_stats[1:2].add_(num * self._zf_comp_row[layer_id])
        self._zf_stats[2:3].add_(num * self._zf_raw_row[layer_id])

    def validate_rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Pure geometry validation of a rebuild target (no GPU side effects).

        Raises ``ValueError`` if ``cache_size`` is below the ``num_experts`` floor or
        a pool is above the expert kernel's slot cap, or the bank byte segments cannot stage one layer. Called by :meth:`rebuild` and by the engine's
        pre-teardown check, so an invalid target rejects with the old cache intact
        (no destructive free first).
        """
        if cache_size < self.num_experts:
            raise ValueError(f"cache_size {cache_size} < num_experts {self.num_experts}")
        # decode kernels see one pool's slots, so the cap applies per pool
        largest = cache_size if pool_sizes is None else max(pool_sizes)
        what = f"moe_cache_size={cache_size}" if largest == cache_size else f"a MoE slot pool of {largest} slots"
        if self.max_slots is not None and largest > self.max_slots:
            raise ValueError(
                f"{what} exceeds the expert kernel's slot limit of {self.max_slots}; "
                f"pass --moe-cache-size {self.max_slots} or less, or let the default kernel serve the experts"
            )
        if self.layout is None and self.quant_format == "nvfp4_marlin" and largest > MARLIN_MAX_CACHE_SIZE:
            raise ValueError(
                f"{what} exceeds the marlin backend's slot limit of "
                f"{MARLIN_MAX_CACHE_SIZE} (vLLM moe_align_block_size caps padded experts at "
                "1024); reduce moe_cache_size or force --quant-backend moe.nvfp4=triton"
            )
        if self._raw_banks and pool_sizes is not None:
            for k, stage in enumerate(self._stage_bytes):
                if self._bank_bytes(k, pool_sizes) < stage:
                    raise ValueError(f"moe_cache_size={cache_size} cannot stage one whole layer of experts")

    def rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Resize the GPU slot cache + bookkeeping to ``cache_size`` IN PLACE.

        Keeps the CPU/pinned ``bank_sources`` and the GPU-resident alphas; never
        reloads banks. Tears down prefill-overlap buffers first (their views alias
        the old ``bank_caches``), frees the old GPU tensors, then reallocates. Slots
        cold-start after rebuild. Object identity is preserved so attached layers and
        ``Engine.moe_offload_cache`` stay valid.
        """
        assert self.bank_sources, "set_bank_sources must run before rebuild"
        sizes = [cache_size] if pool_sizes is None else list(pool_sizes)
        assert len(sizes) == len(self.pool_sizes) and sum(sizes) == cache_size and min(sizes) > 0, (sizes, cache_size)
        self.validate_rebuild(cache_size, sizes)
        # 1. Tear down prefill-overlap (its buffer views alias the old bank_caches).
        self.prefill_copy_stream = None
        self.prefill_begin_event = None
        self.prefill_ready_events = []
        self.prefill_release_events = []
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # 2. Drop old GPU tensors (free-before-alloc).
        if self.vmm_pool is not None and self._vmm_bank_regions:
            for name in list(self._vmm_bank_regions.keys()):
                reg = self.vmm_pool.regions.pop(f"moe.{name}", None)
                if reg is not None:
                    self.vmm_pool._return_handles(reg.close())
            self._vmm_bank_regions.clear()
            self._vmm_bank_mapped_slabs.clear()
            self.vmm_pool = None
        self.banks = []
        self.bank_caches = {}
        self._pool_bank_views = []
        self._stage_views = []
        self._stage_tails = []
        self.cache_size = cache_size
        self._max_slots_capacity = cache_size
        self._active_slots = cache_size
        self.active_slots_gpu.fill_(cache_size)
        self.pool_sizes = sizes
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        # 3. Reallocate the slot cache from the retained host sources.
        self._alloc_banks()
        # 4. Reallocate cache_size-shaped bookkeeping; reset the slot map (cold start).
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full((cache_size,), -1, dtype=torch.int32, device=self.device)
        self.usage = torch.zeros((cache_size,), dtype=torch.int64, device=self.device)
        self._slice_pools()
        self._build_copy_plan()  # slot caches were reallocated -> refresh fused-copy addrs
        self._init_zipfloat()  # cache pointers moved; graphs are re-captured after a rebuild
        plan_slots = max(self.num_experts, cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.step.zero_()
        self.active_mask.zero_()
        self.num_indices.zero_()
        self._pp_evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._pp_src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._pp_num_indices.zero_()
        for buf in self._pref_num_indices:
            buf.zero_()
        self.pref_stats.zero_()
        self.num_missing_full.zero_()
        self.expert_recency.fill_(-1)
        self._expert_freq.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        # a rebuild is a cold start for the cache; carrying pre-rebuild hit/miss counts over would skew every post-rebuild stats report
        self.lru_stats.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()
        self.decode_freq.zero_()
        self.route_sequence = []
        self.route_tokens = []
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_active_experts = 0
        self.prefill_active_hit_experts = 0
        self.prefill_active_cpu_experts = 0
        self.prefill_active_gpu_miss_experts = 0
        self._hit_d2d_fallback_logged = False  # geometry changed; re-log if still unusable
        # 5. Re-evaluate prefill overlap against the new size.
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning(
                f"Disabling MoE prefill overlap on rebuild: cache_size {cache_size} "
                f"cannot hold two whole layers of experts (2*num_experts {2 * self.num_experts} slots of one layout)."
            )
            self.prefill_overlap = False
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()
        # 6. The hot set was cut for the old geometry; re-place it for the new pool sizes
        # (the engine re-captures the decode graphs after a rebuild).
        if self._pin_profile is not None:
            self.configure_pins(self._pin_profile, self._pin_rows)
            self.place_pins()

    def set_alphas(
        self, gate_up_alpha: torch.Tensor | None, down_alpha: torch.Tensor | None
    ) -> None:
        """Attach the marlin/b12x per-expert global scales (``[L*E]``, GPU resident).

        These are kernel-preprocessed scalars, far too small to bother offloading;
        the forward path looks them up per slot with :meth:`alphas_for_slots` /
        :meth:`alphas_for_layer` (pure device-side lookups, CUDA-graph safe).
        ``(None, None)`` is a no-op so callers can pass a format's (possibly
        absent) alphas through unconditionally.
        """
        if gate_up_alpha is None and down_alpha is None:
            return
        assert gate_up_alpha is not None and down_alpha is not None
        total = self.num_layers * self.num_experts
        assert gate_up_alpha.shape == down_alpha.shape == (total,)
        self.gate_up_alpha = gate_up_alpha.to(self.device)
        self.down_alpha = down_alpha.to(self.device)

    def set_cpu_executor(self, executor) -> None:
        """Attach the CPU MoE executor (``decode_target`` in {"cpu", "hybrid"}).

        The executor owns the persistent worker pool, the pinned activation/result
        IO buffers, and the ``cudaLaunchHostFunc`` submit/sync plumbing. It reads
        experts straight from this cache's host ``bank_sources`` (no extra copy).
        """
        assert self.decode_target in ("cpu", "hybrid"), (
            "set_cpu_executor requires decode_target in {'cpu','hybrid'}"
        )
        self.cpu_executor = executor

    def is_cpu_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id`` decodes on the CPU executor (vs the GPU offload path)."""
        return layer_id in self.cpu_layer_ids and layer_id not in self.locked_hybrid

    def is_unpinned_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id``'s host banks have no device address (LOCKED/PAGEABLE): the GPU slot-gather paths cannot serve it.
        ``copy_missing`` takes the whole-layer pageable branch, which presumes materialize's position == expert id; a locked_hybrid layer's decode fetches go through ``locked_fetch`` instead."""
        return layer_id in self._unpinned_layers

    def alphas_for_slots(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-slot global scales for a decode call, or ``None`` when the format
        keeps no GPU-resident alphas (bf16 / triton-nvfp4). Slots of other layers
        yield garbage values, but only slots routed to -- and those belong to
        ``layer_id`` -- are ever read by the grouped GEMM."""
        if self.gate_up_alpha is None:
            return None
        id_of_slot, _ = self.pool_state(layer_id)
        idx = layer_id * self.num_experts + (
            id_of_slot.clamp(min=0).long() % self.num_experts
        )
        return self.gate_up_alpha[idx], self.down_alpha[idx]

    def alphas_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Global scales for a full-layer prefill (overlap or materialize), where
        position == expert id (contiguous slices, no gather); ``None`` when the
        format keeps no GPU-resident alphas."""
        if self.gate_up_alpha is None:
            return None
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        return self.gate_up_alpha[lo:hi], self.down_alpha[lo:hi]

    def _init_prefill_overlap_buffers(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # the double buffers are the staging views (_slice_pools), on top of the first pools' slots
        if self.device.type == "cuda":
            self.prefill_copy_stream = torch.cuda.Stream(device=self.device)
            self.prefill_ready_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_release_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_begin_event = torch.cuda.Event()
        if self.prefill_hit_d2d and self.device.type == "cuda":
            self._prefill_slot_snapshot = torch.empty(
                (self.num_layers, self.num_experts), dtype=torch.int32, pin_memory=True
            )
            self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
            self._prefill_hit_dst = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_src = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)

    def _invalidate_prefill_buffer(self, buffer_id: int, layer_id: int) -> None:
        """Take buffer ``buffer_id``'s slots for staging ``layer_id``."""
        slots = self._inval[buffer_id]
        if self.device.type == "cuda":
            from freetoken.moe.offload_kernels import invalidate_prefill_slots

            invalidate_prefill_slots(self, slots)
        else:
            old_ids = self.id_of_slot[slots]
            self.slot_for_id.view(-1)[old_ids[old_ids >= 0].long()] = -1
            self.id_of_slot[slots] = -1
            # usage=0 makes these slots the oldest, so the argmin(usage) victim selection in
            # ensure_experts evicts them first.
            self.usage[slots] = 0
        self._stage_dirty[buffer_id] = True
        # the pad may hold rows of a wider layout or of a pool
        for tail in self._stage_tails[self.layer_layout[layer_id]][buffer_id]:
            tail.zero_()

    def begin_prefill(self) -> None:
        if not self.prefill_overlap:
            return
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        if self.prefill_copy_stream is not None:
            # Fence this prefill's copy-stream work behind everything already enqueued
            # on the compute stream. The release/ready events only order against the
            # *previous prefill*; under overlap scheduling a new prefill can be enqueued
            # while the preceding decode batch is still running, and that decode may
            # have loaded experts into the slots the buffers borrow -- without this
            # fence the first prefetch would stomp bytes a running GEMM is reading.
            self.prefill_begin_event.record(torch.cuda.current_stream(self.device))
            self.prefill_copy_stream.wait_event(self.prefill_begin_event)
        self._prefill_hit_d2d_active = self.prefill_hit_d2d and self._hit_d2d_usable()
        if self._prefill_hit_d2d_active:
            # The copy stream is fenced behind the previous decode, so the snapshot
            # observes its final slot map; one host sync per chunk, then per-layer
            # classification is pure host math.
            with torch.cuda.stream(self.prefill_copy_stream):
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=True)
            self.prefill_copy_stream.synchronize()

    def prefetch_prefill_layer(self, layer_id: int) -> None:
        if not self.prefill_overlap or layer_id >= self.num_layers:
            return
        if layer_id < 0:
            raise ValueError(f"Invalid prefill layer id: {layer_id}")

        assert self.banks and self._stage_views

        buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] == layer_id:
            return
        if self._prefill_buffer_layer[buffer_id] is not None:
            assert self._prefill_buffer_released[buffer_id], (
                "Prefill overlap buffer is being reused before release"
            )

        def copy() -> None:
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            self.prefill_total_rows += self.num_experts
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, buffer_id)):
                view.copy_(per_layer[layer_id], non_blocking=True)

        if self._prefill_hit_d2d_active:
            self._prefetch_split(layer_id, buffer_id)
        elif self.prefill_copy_stream is None:
            copy()
        else:
            with torch.cuda.stream(self.prefill_copy_stream):
                if self._prefill_buffer_has_release_event[buffer_id]:
                    self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
                copy()
                self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

        self._prefill_buffer_layer[buffer_id] = layer_id
        self._prefill_buffer_released[buffer_id] = False

    def _hit_d2d_usable(self) -> bool:
        """Whether the hit-D2D split can serve this prefill; logs the first fallback.

        The flag is an auto-fallback optional: any unusable condition must degrade
        to the legacy full-layer copy AND say so once in the server log, so a
        configuration that silently runs the legacy path is visible.
        """
        from freetoken.kernel.fast_index_copy import _skip_fast_index_copy_enabled

        if self._prefill_slot_snapshot is None or self.prefill_copy_stream is None:
            reason = "prefill overlap buffers are not initialized for this device"
        elif _skip_fast_index_copy_enabled():
            reason = "FREETOKEN_SKIP_FAST_INDEX_COPY is set (the hit gather would be a no-op)"
        elif not self._copy_fused_ok:
            reason = "the fused copy plan is unavailable (bank alignment or FREETOKEN_FUSED_COPY=0)"
        elif all(stable >= s for stable, s in zip(self._pool_stable_from, self.pool_sizes)):
            reason = (
                f"cache_size {self.cache_size} leaves no hit region "
                f"(every slot lies under the prefill staging buffers of {2 * self.num_experts} experts)"
            )
        elif not self._resolve_batch_memcpy():
            reason = "batch memcpy is unavailable"  # resolve logged the specifics
        else:
            return True
        if not self._hit_d2d_fallback_logged:
            logger.warning(
                f"MoE prefill hit-D2D requested but unavailable ({reason}); "
                "falling back to full-layer copies"
            )
            self._hit_d2d_fallback_logged = True
        return False

    def _resolve_batch_memcpy(self) -> bool:
        if self._batch_memcpy is None:
            try:
                from freetoken.kernel.batch_memcpy import load_batch_memcpy

                self._batch_memcpy = load_batch_memcpy()
            except Exception as exc:  # noqa: BLE001 -- any build/runtime gap => legacy path
                logger.warning(f"MoE prefill hit-D2D disabled ({exc}); using full-layer copies")
                self._batch_memcpy = False
        return self._batch_memcpy is not False

    def _prefetch_split(self, layer_id: int, buffer_id: int) -> None:
        """Hit/miss-split prefetch of one expert layer into the double buffer.

        Resident experts are gathered cache -> buffer on the CURRENT stream, fully
        device-side: a one-launch compaction reads the LIVE slot_for_id row into
        fixed-shape gather indices (no host round trip), then fast_index_copy_multi
        moves the rows. Serializing the gather before this layer's GEMMs costs its
        plain duration instead of nondeterministic SM contention. Misses cross
        PCIe as ONE batch memcpy of coalesced expert-id runs on the copy
        stream, under the existing release/ready event discipline; its host-built
        run list comes from the begin-of-chunk snapshot because the batch API
        takes HOST pointer arrays. Live-vs-snapshot cannot disagree: the only
        chunk-internal writer (buffer invalidation) rewrites slots already below
        the pool's staging threshold, and those slots (and -1) are misses on both sides
        -- the buffers own those slots, so their bytes are volatile within the
        chunk. Hit and miss row sets are disjoint, so the streams need no
        ordering against each other.
        """
        import numpy as np

        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
        from freetoken.moe.offload_kernels import prefill_hit_compact

        E = self.num_experts
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        snap = self._prefill_snapshot_np[layer_id]
        hit_mask = (snap >= self._pool_stable_from[pool]) & (snap < self._active_slots)
        self.prefill_hit_rows += int(hit_mask.sum())
        self.prefill_total_rows += E
        if self._gather_feat_bytes[layout] is not None:
            prefill_hit_compact(self, layer_id)
            # blocks_per_bank=64 vs the PCIe-tuned default of 8: HBM D2D needs the
            # wider grid (~22 GB/s per 1024-thread block on H100).
            fast_index_copy_multi_jit(
                self._gather_stage_ptrs[layout][buffer_id],
                self._gather_pool_ptrs[pool],
                self._gather_feat_bytes[layout],
                self._prefill_hit_dst,
                self._prefill_hit_src,
                self._prefill_hit_num,
                blocks_per_bank=64,
            )
        miss = np.nonzero(~hit_mask)[0]
        with torch.cuda.stream(self.prefill_copy_stream):
            if self._prefill_buffer_has_release_event[buffer_id]:
                self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            if miss.size:
                run_starts = np.concatenate(([0], np.nonzero(np.diff(miss) != 1)[0] + 1))
                starts = miss[run_starts]
                lengths = np.diff(np.concatenate((run_starts, [miss.size])))
            dst, src, nbytes = [], [], []
            for b, feat in enumerate(self._row_bytes[layout]):
                stage = self._copy_dst_ptrs_host[b] + buffer_id * self._stage_bytes[b]
                if feat == 0:
                    continue
                if feat < _SMALL_BANK_FEAT_BYTES:
                    # Whole layer as one entry, EVEN with zero misses: it keeps every
                    # batch entry above the driver's async floor and covers the hit
                    # rows the gather skips for these banks.
                    dst.append(stage)
                    src.append(self._copy_src_ptrs_host[layer_id][b])
                    nbytes.append(E * feat)
                elif miss.size:
                    dst.extend(stage + starts * feat)
                    src.extend(self._copy_src_ptrs_host[layer_id][b] + starts * feat)
                    nbytes.extend(lengths * feat)
            if dst:
                self._batch_memcpy(
                    torch.tensor(dst, dtype=torch.int64),
                    torch.tensor(src, dtype=torch.int64),
                    torch.tensor(nbytes, dtype=torch.int64),
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

    def materialize_active_prefill_layer(
        self, layer_id: int, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, ...] | None:
        """Agent Delta-Prefill Active-Only + Hit-D2D Sparse Layer Staging (buffer 0 only).

        For short-to-medium Agent delta prefills (e.g. T = 17..256 on E=256 or T = 17..512
        on E=512), 15%-75% of experts receive zero tokens. Instead of blindly streaming all
        E experts over 24 GB/s PCIe, this copies ONLY the unique active experts in ``topk_ids``:
          - Cache-resident active experts (slot >= stable_from) are gathered VRAM->VRAM at ~1 TB/s
            via ``fast_index_copy_multi_jit``.
          - Uncached active experts are coalesced into contiguous runs and transferred in ONE
            ``cudaMemcpyBatchAsync`` call on the current stream.
          - Inactive experts transfer 0 bytes (never read by grouped MoE kernels).
          - Uses ONLY buffer 0 (preserving buffer 1's slots for warm Agent decode!).

        Returns staged bank views for buffer 0, or ``None`` to fall back to standard prefill.
        """
        if (
            self.device.type != "cuda"
            or not self.prefill_overlap
            or not self._stage_views
            or layer_id in self._unpinned_layers
            or not self._copy_fused_ok
            or not self._resolve_batch_memcpy()
        ):
            return None

        import numpy as np
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        E = self.num_experts
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]

        # Lazy-init hit-D2D snapshot tensors & take one clean beginning-of-chunk snapshot on layer 0
        if layer_id == 0:
            self.begin_prefill()
            if self.prefill_copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.prefill_copy_stream)
            self._prefill_hit_d2d_active = bool(self.prefill_hit_d2d) and self._hit_d2d_usable()
            if self._prefill_hit_d2d_active:
                if self._prefill_slot_snapshot is None:
                    self._prefill_slot_snapshot = torch.empty(
                        (self.num_layers, E), dtype=torch.int32, pin_memory=True
                    )
                    self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
                    self._prefill_hit_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
                    self._prefill_hit_src = torch.empty((E,), dtype=torch.int32, device=self.device)
                    self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)
                if getattr(self, "_prefill_hit_dst_cpu", None) is None:
                    self._prefill_hit_dst_cpu = torch.empty((E,), dtype=torch.int32, pin_memory=True)
                    self._prefill_hit_src_cpu = torch.empty((E,), dtype=torch.int32, pin_memory=True)
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=False)

        if self._prefill_buffer_has_release_event[0] and self.prefill_release_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_release_events[0])
        active_np = torch.unique(topk_ids.reshape(-1)).to("cpu", non_blocking=False).numpy()
        active_np = active_np[(active_np >= 0) & (active_np < E)]
        self._invalidate_prefill_buffer(0, layer_id)
        self._prefill_buffer_layer[0] = layer_id
        self._prefill_buffer_released[0] = False
        self._prefill_buffer_has_release_event[0] = False
        self._active_prefill_buf0_layer = layer_id
        if active_np.size == 0:
            return self.stage_views(layer_id, 0)

        hits_np = np.empty((0,), dtype=np.int32)
        if self._prefill_hit_d2d_active and self._gather_feat_bytes[layout] is not None:
            snap = self._prefill_snapshot_np[layer_id]
            stable = self._pool_stable_from[pool]
            slots_act = snap[active_np]
            hit_mask = (slots_act >= stable) & (slots_act < self._active_slots)
            hits_np = active_np[hit_mask]
            misses_np = active_np[~hit_mask]
            if hits_np.size:
                nh = int(hits_np.size)
                prev_ev = getattr(self, "_prefill_hit_h2d_ev", None)
                if prev_ev is not None and not prev_ev.query():
                    prev_ev.synchronize()
                self._prefill_hit_dst_cpu[:nh].copy_(torch.from_numpy(hits_np.astype(np.int32, copy=False)))
                self._prefill_hit_src_cpu[:nh].copy_(torch.from_numpy(slots_act[hit_mask].astype(np.int32, copy=False)))
                self._prefill_hit_dst[:nh].copy_(self._prefill_hit_dst_cpu[:nh], non_blocking=True)
                self._prefill_hit_src[:nh].copy_(self._prefill_hit_src_cpu[:nh], non_blocking=True)
                if prev_ev is None:
                    prev_ev = torch.cuda.Event()
                    self._prefill_hit_h2d_ev = prev_ev
                prev_ev.record(torch.cuda.current_stream(self.device))
                self._prefill_hit_num.fill_(nh)
                fast_index_copy_multi_jit(
                    self._gather_stage_ptrs[layout][0],
                    self._gather_pool_ptrs[pool],
                    self._gather_feat_bytes[layout],
                    self._prefill_hit_dst,
                    self._prefill_hit_src,
                    self._prefill_hit_num,
                    blocks_per_bank=64,
                )
        else:
            misses_np = active_np

        self.prefill_hit_rows += int(hits_np.size)
        self.prefill_total_rows += int(active_np.size)
        self.prefill_active_experts += int(active_np.size)
        self.prefill_active_hit_experts += int(hits_np.size)
        self.prefill_active_gpu_miss_experts += int(misses_np.size)

        if misses_np.size:
            run_starts = np.concatenate(([0], np.nonzero(np.diff(misses_np) != 1)[0] + 1))
            starts = misses_np[run_starts].astype(np.int64, copy=False)
            lengths = np.diff(np.concatenate((run_starts, [misses_np.size]))).astype(np.int64, copy=False)
        dst, src, nbytes = [], [], []
        for b, feat in enumerate(self._row_bytes[layout]):
            stage = self._copy_dst_ptrs_host[b]  # buffer_id == 0
            if feat == 0:
                continue
            if feat < _SMALL_BANK_FEAT_BYTES:
                dst.append(stage)
                src.append(self._copy_src_ptrs_host[layer_id][b])
                nbytes.append(E * feat)
            elif misses_np.size:
                dst.extend(stage + starts * feat)
                src.extend(self._copy_src_ptrs_host[layer_id][b] + starts * feat)
                nbytes.extend(lengths * feat)
        if dst:
            self._batch_memcpy_safe(dst, src, nbytes)
        return self.stage_views(layer_id, 0)

    def _batch_memcpy_safe(self, dst: list[int], src: list[int], nbytes: list[int]) -> None:
        """Invoke ``_batch_memcpy`` guaranteeing a non-NULL explicit CUDA stream even when
        the caller is on the legacy default stream (stream_handle == 0)."""
        cur_stream = torch.cuda.current_stream(self.device)
        if cur_stream.cuda_stream != 0:
            self._batch_memcpy(
                torch.tensor(dst, dtype=torch.int64),
                torch.tensor(src, dtype=torch.int64),
                torch.tensor(nbytes, dtype=torch.int64),
                cur_stream.cuda_stream,
            )
            return
        copy_stream = self.prefill_copy_stream
        if copy_stream is None:
            if self._explicit_copy_stream is None:
                self._explicit_copy_stream = torch.cuda.Stream(device=self.device)
            copy_stream = self._explicit_copy_stream
        if getattr(self, "_active_pf_start_ev", None) is None:
            self._active_pf_start_ev = torch.cuda.Event()
            self._active_pf_h2d_ev = torch.cuda.Event()
        self._active_pf_start_ev.record(cur_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(self._active_pf_start_ev)
            self._batch_memcpy(
                torch.tensor(dst, dtype=torch.int64),
                torch.tensor(src, dtype=torch.int64),
                torch.tensor(nbytes, dtype=torch.int64),
                copy_stream.cuda_stream,
            )
            self._active_pf_h2d_ev.record(copy_stream)
        cur_stream.wait_event(self._active_pf_h2d_ev)

    def plan_and_materialize_hybrid_active_prefill_layer(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, Any] | None:
        """Heavy-Tail Hybrid GPU/CPU Split for Sparse Agent Delta Prefill (ZipBF16 MoE).

        Exploits the Zipfian token-count asymmetry in Agent multi-turn delta prefills
        (T = 17..640):
          - GPU-resident active hits (slot >= stable) stay on GPU via 1 TB/s VRAM D2D.
          - Uncached active misses are sorted by per-expert token count c[e] ascending.
          - Light tail misses (1..16 tokens) are routed to the 63-core AVX2 ZipBF16 CPU
            executor (reads each compressed expert ONCE from Host DDR at ~120 GB/s),
            overlapping 100% concurrently with GPU PCIe H2D + Tensor Core GEMM on the
            heavy miss experts!
          - Pareto-optimal greedy makespan split minimizes max(T_gpu_pcie, T_cpu_avx2).

        Returns ``(stage_views_buf0, gpu_topk_ids, cpu_pending)`` or ``None`` to fall back.
        """
        executor = self.cpu_executor
        T = int(hidden_states.shape[0])
        if (
            executor is None
            or self.decode_target != "hybrid"
            or T > int(executor.max_tokens)
            or self.device.type != "cuda"
            or not self.prefill_overlap
            or not self._stage_views
            or layer_id in self._unpinned_layers
            or not self._copy_fused_ok
            or not self._resolve_batch_memcpy()
        ):
            return None

        import numpy as np
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        E = self.num_experts
        topk = int(topk_ids.shape[1])
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]

        # Begin-of-chunk snapshot on layer 0 (identical discipline to materialize_active_prefill_layer)
        if layer_id == 0:
            self.begin_prefill()
            if self.prefill_copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.prefill_copy_stream)
            if getattr(self, "_active_pf_start_ev", None) is None:
                self._active_pf_start_ev = torch.cuda.Event()
                self._active_pf_h2d_ev = torch.cuda.Event()
            self._prefill_hit_d2d_active = bool(self.prefill_hit_d2d) and self._hit_d2d_usable()
            if self._prefill_hit_d2d_active:
                if self._prefill_slot_snapshot is None:
                    self._prefill_slot_snapshot = torch.empty(
                        (self.num_layers, E), dtype=torch.int32, pin_memory=True
                    )
                    self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
                    self._prefill_hit_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
                    self._prefill_hit_src = torch.empty((E,), dtype=torch.int32, device=self.device)
                    self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)
                if getattr(self, "_prefill_hit_dst_cpu", None) is None:
                    self._prefill_hit_dst_cpu = torch.empty((E,), dtype=torch.int32, pin_memory=True)
                    self._prefill_hit_src_cpu = torch.empty((E,), dtype=torch.int32, pin_memory=True)
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=False)
            # Cold-start empty-slot discovery (once per prefill chunk, 0 work once cache is full):
            # discover unused [stable, _active_slots) slots so hybrid prefill can seed the hottest
            # GPU-fetched experts directly from staging buffer 0 via 1 TB/s VRAM D2D (0 PCIe cost!).
            self._pf_seed_free_slots = None
            self._pf_seed_cursor = 0
            if (
                self._prefill_hit_d2d_active
                and len(self.pool_sizes) == 1
                and getattr(self, "_seed_pool_ptrs", None)
                and self._seed_pool_ptrs[0] is not None
                and os.getenv("FREETOKEN_HYBRID_PREFILL_SEED", "1").strip().lower() not in ("0", "false", "off")
            ):
                stable0 = int(self._pool_stable_from[0])
                eff_act = int(self._active_slots)
                if eff_act > stable0:
                    id_tail = self.id_of_slot[stable0:eff_act].to("cpu", non_blocking=False).numpy()
                    free_rel = np.nonzero(id_tail < 0)[0]
                    if free_rel.size >= self.num_layers:
                        self._pf_seed_free_slots = (free_rel + stable0).astype(np.int32, copy=False)

        if self._prefill_buffer_has_release_event[0] and self.prefill_release_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_release_events[0])
        # Persistent pinned host buffer for routing IDs -> eliminates 40-48 pageable D2H allocs/turn!
        ids_cap = getattr(self, "_hyb_ids_pin_cap", 0)
        if ids_cap < T or getattr(self, "_hyb_ids_pin_topk", 0) != topk or getattr(self, "_hyb_ids_pin_dtype", None) != topk_ids.dtype:
            cap_p = max(T, int(executor.max_tokens))
            self._hyb_ids_pin = torch.empty((cap_p, topk), dtype=topk_ids.dtype, pin_memory=True)
            self._hyb_ids_pin_cap = cap_p
            self._hyb_ids_pin_topk = topk
            self._hyb_ids_pin_dtype = topk_ids.dtype
        ids_pin = self._hyb_ids_pin[:T]
        ids_pin.copy_(topk_ids, non_blocking=False)
        ids_np = ids_pin.numpy()
        flat_np = ids_np.reshape(-1)
        valid_flat = flat_np[(flat_np >= 0) & (flat_np < E)]
        if valid_flat.size == 0:
            self._invalidate_prefill_buffer(0, layer_id)
            self._prefill_buffer_layer[0] = layer_id
            self._prefill_buffer_released[0] = False
            self._prefill_buffer_has_release_event[0] = False
            self._active_prefill_buf0_layer = layer_id
            return self.stage_views(layer_id, 0), topk_ids, None

        counts = np.bincount(valid_flat, minlength=E)
        active_np = np.nonzero(counts > 0)[0]

        hits_np = np.empty((0,), dtype=np.int32)
        hit_slots_np = np.empty((0,), dtype=np.int32)
        if self._prefill_hit_d2d_active and self._gather_feat_bytes[layout] is not None:
            snap = self._prefill_snapshot_np[layer_id]
            stable = self._pool_stable_from[pool]
            slots_act = snap[active_np]
            hit_mask = (slots_act >= stable) & (slots_act < self._active_slots)
            hits_np = active_np[hit_mask]
            hit_slots_np = slots_act[hit_mask]
            misses_np = active_np[~hit_mask]
        else:
            misses_np = active_np

        # Pareto-optimal heavy-tail split of uncached active misses between GPU PCIe and CPU executor.
        # Cost model in PCIe-expert units (1.0 = 1 expert over async PCIe):
        #   - cpu_moe deduplicates up to kMaxMultiTokens=16 tokens per expert weight read
        #   - n_grp = ceil(c_e / 16) full weight reads + register-reused per-token FMA/MAC delta
        # Uses startup-calibrated (pcie_gbs, cpu_b4_gbs) so non-AVX / low-core CPUs never overload
        # and slow down below offload prefill_overlap!
        cpu_misses_np = np.empty((0,), dtype=np.int64)
        gpu_misses_np = misses_np
        t_gpu_final = float(misses_np.size) + 4.0
        t_cpu_final = 0.0
        if misses_np.size > 0:
            cal = getattr(self, "hybrid_calibrated_bw", None)
            exec_isa = str(getattr(executor, "isa", "") or "").lower()
            is_noavx = bool(exec_isa) and ("avx" not in exec_isa)
            if isinstance(cal, dict) and cal.get("pcie_gbs", 0.0) > 0.0 and cal.get("cpu_b4_gbs", 0.0) > 0.0:
                pcie_bw = float(cal["pcie_gbs"])
                # Real calibrated cost of 1 unique expert (at ~4-token reuse) on CPU vs 1 PCIe transfer.
                cpu_bw = float(cal["cpu_b4_gbs"])
                base_cpu_cost = max(0.22, min(2.50, pcie_bw / max(cpu_bw, 1.0)))
                # Per-extra-token MAC delta scales inversely with SIMD width (non-AVX lacks 256-bit FMA).
                tok_slope = 0.115 if is_noavx else 0.075
                per_tok_cost = max(0.016, base_cpu_cost * tok_slope)
            elif self.quant_format == "fp8_block" and not is_noavx:
                base_cpu_cost = 0.24
                per_tok_cost = 0.018
            else:
                hff = getattr(self, "hybrid_fetch_fraction_b4", None) or getattr(self, "hybrid_fetch_fraction", None)
                if hff is not None and layer_id < len(hff) and float(hff[layer_id]) > 0.0:
                    f_ratio = float(hff[layer_id])
                else:
                    f_ratio = 0.42 if is_noavx else 0.26
                if is_noavx:
                    f_ratio = min(max(f_ratio, 0.12), 0.72)
                    # Invert f = pcie / (pcie + cpu) -> pcie / cpu = f / (1 - f)
                    base_cpu_cost = max(0.22, min(2.50, f_ratio / max(1.0 - f_ratio, 0.15)))
                    per_tok_cost = max(0.018, base_cpu_cost * 0.115)
                else:
                    # Preserve HEAD AVX2 heavy-tail prefill split calibration (keeps 1K TTFT ~595ms).
                    f_ratio = min(max(f_ratio, 0.12), 0.65)
                    base_cpu_cost = min(0.24, 0.33 * (f_ratio / max(1.0 - f_ratio, 0.10)))
                    per_tok_cost = 0.020
            miss_counts = counts[misses_np]
            order = np.argsort(miss_counts, kind="stable")
            sorted_m = misses_np[order]
            sorted_c = miss_counts[order]
            # Account for GPU Hit-D2D + grouped GEMM compute (~4.0 PCIe-expert equivalents)
            t_gpu = float(misses_np.size) + 4.0
            t_cpu = 0.0
            n_cpu = 0
            max_tok_per_cpu_exp = 32 if is_noavx else 64
            for idx_m in range(int(sorted_m.size)):
                c_e = int(sorted_c[idx_m])
                if c_e > max_tok_per_cpu_exp:
                    break
                n_grp = (c_e + 15) // 16
                dc = float(n_grp) * base_cpu_cost + per_tok_cost * float(c_e - n_grp)
                if max(t_gpu - 1.0, t_cpu + dc) < max(t_gpu, t_cpu):
                    t_gpu -= 1.0
                    t_cpu += dc
                    n_cpu += 1
                else:
                    break
            t_gpu_final = t_gpu
            t_cpu_final = t_cpu
            if n_cpu > 0:
                cpu_misses_np = sorted_m[:n_cpu]
                gpu_misses_np = np.sort(sorted_m[n_cpu:])

        # Self-protecting makespan gate: if buffer-0 synchronous 3-Way split does not clearly
        # beat double-buffered full-layer prefill_overlap (which hides GPU GEMM behind next-layer
        # H2D), bail BEFORE invalidating buffer 0 so TTFT is NEVER slower than offload!
        full_layer_miss_est = float(E - int(hits_np.size))
        if (
            max(t_gpu_final, t_cpu_final) >= 0.88 * max(full_layer_miss_est, 1.0)
            and (active_np.size >= int(0.70 * E) or t_cpu_final >= 0.85 * max(full_layer_miss_est, 1.0))
        ):
            return None

        self._invalidate_prefill_buffer(0, layer_id)
        self._prefill_buffer_layer[0] = layer_id
        self._prefill_buffer_released[0] = False
        self._prefill_buffer_has_release_event[0] = False
        self._active_prefill_buf0_layer = layer_id

        # Record accounting (separate active-expert counters alongside backward-compatible row totals)
        self.prefill_hit_rows += int(hits_np.size)
        self.prefill_total_rows += int(active_np.size)
        self.prefill_active_experts += int(active_np.size)
        self.prefill_active_hit_experts += int(hits_np.size)
        self.prefill_active_cpu_experts += int(cpu_misses_np.size)
        self.prefill_active_gpu_miss_experts += int(gpu_misses_np.size)

        # Build masked CPU/GPU routing tables + fire CPU AVX2 worker pool IMMEDIATELY before GPU copies!
        pending = None
        gpu_ids_out = topk_ids
        if cpu_misses_np.size > 0:
            buf_cap = getattr(self, "_hyb_pf_cap", 0)
            if buf_cap < T or getattr(self, "_hyb_pf_topk", 0) != topk:
                cap = max(T, int(executor.max_tokens))
                self._hyb_pf_cap = cap
                self._hyb_pf_topk = topk
                self._hyb_pf_cpu_ids_h = torch.empty((cap, topk), dtype=torch.int32, pin_memory=True)
                self._hyb_pf_gpu_ids_h = torch.empty((cap, topk), dtype=torch.int32, pin_memory=True)
                self._hyb_pf_cpu_ids_d = torch.empty((cap, topk), dtype=torch.int32, device=self.device)
                self._hyb_pf_gpu_ids_d = torch.empty((cap, topk), dtype=torch.int32, device=self.device)

            prev_hyb_ev = getattr(self, "_hyb_ids_h2d_ev", None)
            if prev_hyb_ev is not None and not prev_hyb_ev.query():
                prev_hyb_ev.synchronize()

            is_cpu_lut = np.zeros((E,), dtype=np.bool_)
            is_cpu_lut[cpu_misses_np] = True
            valid_2d = (ids_np >= 0) & (ids_np < E)
            is_cpu_2d = np.zeros_like(valid_2d)
            is_cpu_2d[valid_2d] = is_cpu_lut[ids_np[valid_2d]]

            cpu_h = self._hyb_pf_cpu_ids_h[:T]
            gpu_h = self._hyb_pf_gpu_ids_h[:T]
            np.copyto(cpu_h.numpy(), np.where(is_cpu_2d, ids_np, -1).astype(np.int32, copy=False))
            np.copyto(gpu_h.numpy(), np.where(is_cpu_2d, -1, ids_np).astype(np.int32, copy=False))
            cpu_d = self._hyb_pf_cpu_ids_d[:T]
            gpu_d = self._hyb_pf_gpu_ids_d[:T]
            cpu_d.copy_(cpu_h, non_blocking=True)
            gpu_d.copy_(gpu_h, non_blocking=True)
            if prev_hyb_ev is None:
                prev_hyb_ev = torch.cuda.Event()
                self._hyb_ids_h2d_ev = prev_hyb_ev
            prev_hyb_ev.record(torch.cuda.current_stream(self.device))
            gpu_ids_out = gpu_d

            # 1. Wake 63-core AVX2 CPU executor FIRST so Host DDR compute runs 100% under GPU PCIe H2D!
            pending = executor.decode_submit(layer_id, hidden_states, topk_weights, cpu_d)

        # 2. Kick off PCIe Miss-H2D on prefill_copy_stream FIRST so PCIe H2D, 1 TB/s HBM Hit-D2D,
        # and 63-core CPU AVX2 compute execute 3-way concurrently (disjoint expert rows in buffer 0)!
        if gpu_misses_np.size > 0:
            run_starts = np.concatenate(([0], np.nonzero(np.diff(gpu_misses_np) != 1)[0] + 1))
            starts = gpu_misses_np[run_starts].astype(np.int64, copy=False)
            lengths = np.diff(np.concatenate((run_starts, [gpu_misses_np.size]))).astype(np.int64, copy=False)
        dst, src, nbytes = [], [], []
        for b, feat in enumerate(self._row_bytes[layout]):
            stage = self._copy_dst_ptrs_host[b]  # buffer_id == 0
            if feat == 0:
                continue
            if feat < _SMALL_BANK_FEAT_BYTES:
                dst.append(stage)
                src.append(self._copy_src_ptrs_host[layer_id][b])
                nbytes.append(E * feat)
            elif gpu_misses_np.size > 0:
                dst.extend(stage + starts * feat)
                src.extend(self._copy_src_ptrs_host[layer_id][b] + starts * feat)
                nbytes.extend(lengths * feat)
        cur_stream = torch.cuda.current_stream(self.device)
        use_async_h2d = bool(dst and self.prefill_copy_stream is not None and hits_np.size > 0)
        if dst:
            if use_async_h2d:
                self._active_pf_start_ev.record(cur_stream)
                with torch.cuda.stream(self.prefill_copy_stream):
                    self.prefill_copy_stream.wait_event(self._active_pf_start_ev)
                    self._batch_memcpy(
                        torch.tensor(dst, dtype=torch.int64),
                        torch.tensor(src, dtype=torch.int64),
                        torch.tensor(nbytes, dtype=torch.int64),
                        self.prefill_copy_stream.cuda_stream,
                    )
                    self._active_pf_h2d_ev.record(self.prefill_copy_stream)
            else:
                self._batch_memcpy_safe(dst, src, nbytes)

        # 3. Gather VRAM-resident active hits via 1 TB/s D2D concurrently with PCIe H2D & CPU AVX2
        if hits_np.size > 0:
            nh = int(hits_np.size)
            prev_ev = getattr(self, "_prefill_hit_h2d_ev", None)
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()
            self._prefill_hit_dst_cpu[:nh].copy_(torch.from_numpy(hits_np.astype(np.int32, copy=False)))
            self._prefill_hit_src_cpu[:nh].copy_(torch.from_numpy(hit_slots_np.astype(np.int32, copy=False)))
            self._prefill_hit_dst[:nh].copy_(self._prefill_hit_dst_cpu[:nh], non_blocking=True)
            self._prefill_hit_src[:nh].copy_(self._prefill_hit_src_cpu[:nh], non_blocking=True)
            if prev_ev is None:
                prev_ev = torch.cuda.Event()
                self._prefill_hit_h2d_ev = prev_ev
            prev_ev.record(cur_stream)
            self._prefill_hit_num.fill_(nh)
            fast_index_copy_multi_jit(
                self._gather_stage_ptrs[layout][0],
                self._gather_pool_ptrs[pool],
                self._gather_feat_bytes[layout],
                self._prefill_hit_dst,
                self._prefill_hit_src,
                self._prefill_hit_num,
                blocks_per_bank=64,
            )

        if use_async_h2d:
            cur_stream.wait_event(self._active_pf_h2d_ev)

        # 4. Cold-cache VRAM D2D seeding (1 TB/s, zero PCIe traffic, zero eviction):
        #    When empty GPU LRU slots exist in [stable, _active_slots), copy this layer's hottest
        #    uncached gpu_misses directly from staging buffer 0 into its fair share of empty slots.
        #    Eliminates the hybrid cold-start hit-rate penalty (e.g. 29% -> ~90% on decode step 0!).
        free_slots_arr = getattr(self, "_pf_seed_free_slots", None)
        if (
            free_slots_arr is not None
            and gpu_misses_np.size > 0
            and pool == 0
            and layer_id not in self.locked_hybrid
            and self._seed_feat_bytes[layout] is not None
        ):
            rem_free = int(free_slots_arr.size) - int(self._pf_seed_cursor)
            rem_layers = max(1, self.num_layers - layer_id)
            quota = rem_free // rem_layers
            if quota > 0:
                snap_l = self._prefill_snapshot_np[layer_id]
                # Only seed strictly uncached experts (slot < 0 in snapshot) to preserve 1-to-1 bijection!
                cand = gpu_misses_np[snap_l[gpu_misses_np] < 0]
                if cand.size > 0:
                    if cand.size > quota:
                        top_idx = np.argsort(-counts[cand], kind="stable")[:quota]
                        cand = cand[top_idx]
                    n_seed = int(cand.size)
                    dst_np = free_slots_arr[self._pf_seed_cursor : self._pf_seed_cursor + n_seed]
                    self._pf_seed_cursor += n_seed
                    if getattr(self, "_pf_seed_dst_d", None) is None:
                        self._pf_seed_dst_d = torch.empty((E,), dtype=torch.int32, device=self.device)
                        self._pf_seed_src_d = torch.empty((E,), dtype=torch.int32, device=self.device)
                        self._pf_seed_num_d = torch.zeros((1,), dtype=torch.int64, device=self.device)
                    dst_d = self._pf_seed_dst_d[:n_seed]
                    src_d = self._pf_seed_src_d[:n_seed]
                    dst_d.copy_(torch.from_numpy(dst_np), non_blocking=False)
                    src_d.copy_(torch.from_numpy(cand.astype(np.int32, copy=False)), non_blocking=False)
                    self._pf_seed_num_d.fill_(n_seed)
                    fast_index_copy_multi_jit(
                        self._seed_pool_ptrs[0],
                        self._seed_stage0_ptrs[layout],
                        self._seed_feat_bytes[layout],
                        dst_d,
                        src_d,
                        self._pf_seed_num_d,
                        blocks_per_bank=64,
                    )
                    dst_l = dst_d.long()
                    src_l = src_d.long()
                    self.slot_for_id[layer_id].index_copy_(0, src_l, dst_d)
                    self.id_of_slot.index_copy_(0, dst_l, src_d + int(layer_id * E))
                    self.usage.index_fill_(0, dst_l, 1)

        return self.stage_views(layer_id, 0), gpu_ids_out, pending

    def wait_prefill_layer(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Full-layer ``[num_experts, ...]`` bank views for ``layer_id``, one per
        registered bank in registration order: bf16 ``(gate_up, down)``; nvfp4
        marlin/b12x ``(gate_up_packed, gate_up_scale, down_packed, down_scale)``;
        nvfp4 native adds the two global banks after each scale bank."""
        assert self.prefill_overlap
        assert self._stage_views
        self.prefetch_prefill_layer(layer_id)
        buffer_id = layer_id % 2
        assert self._prefill_buffer_layer[buffer_id] == layer_id
        if self.prefill_ready_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_ready_events[buffer_id])
        return self.stage_views(layer_id, buffer_id)

    def release_prefill_layer(self, layer_id: int) -> None:
        if layer_id == self.num_layers - 1:
            # the staged slots were invalidated and nothing registers them within the forward, so their bytes are free to clear
            for b in range(2):
                if self._stage_dirty[b]:
                    # staged rows left there may be shifted or of another quant, and kernels still read them: MMQ past a slot's last row, weight-0 routes on slot 0
                    for (_, cache), stage in zip(self.banks, self._stage_bytes):
                        cache.view(-1).view(torch.uint8)[b * stage : (b + 1) * stage].zero_()
                    self._stage_dirty[b] = False
        if not self.prefill_overlap:
            return
        if getattr(self, "_active_prefill_buf0_layer", None) == layer_id:
            buffer_id = 0
            self._active_prefill_buf0_layer = None
        else:
            buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] != layer_id:
            return
        if self.prefill_release_events:
            self.prefill_release_events[buffer_id].record(torch.cuda.current_stream(self.device))
            self._prefill_buffer_has_release_event[buffer_id] = True
        self._prefill_buffer_released[buffer_id] = True

    def _capture_route_token(self, layer_id: int) -> None:
        """Research dataset hook: record the decode input token aligned with a route row."""
        try:
            from freetoken.core import get_global_ctx
            batch = get_global_ctx().batch
            if getattr(batch, "phase", None) != "decode":
                return
            tok = batch.input_ids.detach().reshape(-1)[: batch.size].cpu()
            self.route_tokens.append((layer_id, tok))
        except Exception:
            pass

    def ensure_experts(self, layer_id: int, expert_ids: torch.Tensor, *, plan_slot: int = 0) -> None:
        from freetoken.moe.offload_kernels import ensure_experts

        if self.collect_decode_freq:
            # ``expert_ids`` still holds raw expert ids here (the kernel rewrites them to
            # slot ids in place), so snapshot the routing histogram before that happens.
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        if self.collect_route_sequence:
            self.route_sequence.append((layer_id, expert_ids.detach().reshape(-1).cpu()))
            self._capture_route_token(layer_id)
        if plan_slot == 0:
            self._pending_src_layer = layer_id
            self._pending_whole_layer = False
        else:
            self._pending_src_layer_pp = layer_id
        if self.pin_slot_for_id is not None and layer_id == 0 and plan_slot == 0:
            # The LRU kernel stamps a hit slot with the current step, so a pinned slot hit
            # in this decode step loses its unmovable sentinel. Restoring it here (once per
            # step, before the first ensure) keeps every pin newer than the transient pool:
            # the transient slots churn every ~cache/step misses, while pins hit this step
            # are at most one step old.
            self.usage[self._pin_slots_global] = self._pin_value
        ensure_experts(self, layer_id, expert_ids, plan_slot=plan_slot)

    def prefetch_experts_capped(
        self, layer_id: int, pred_ids: torch.Tensor, max_fetch: int, *, plan_slot: int = 0
    ) -> None:
        """Speculative capped-fetch LRU prefetch into dedicated prefetch plan buffers (0 lru_stats impact)."""
        if max_fetch <= 0:
            self._pref_num_indices[int(plan_slot) & 1].zero_()
            return
        from freetoken.moe.offload_kernels import prefetch_experts_capped

        prefetch_experts_capped(self, layer_id, pred_ids, max_fetch, plan_slot=plan_slot)

    def copy_prefetch_async(self, layer_id: int, *, plan_slot: int = 0):
        """Kick off speculative prefetch H2D on ``_decode_copy_stream`` from dedicated prefetch plan buffers."""
        if getattr(self, "_decode_copy_stream", None) is None:
            self._decode_copy_stream = torch.cuda.Stream(device=self.device)
        if (
            self.zipfloat is not None
            or layer_id in self._unpinned_layers
            or layer_id in self.locked_hybrid
        ):
            return None
        slot_idx = int(plan_slot) & 1
        dst = self._pref_evict_slots[slot_idx]
        src = self._pref_src_indices[slot_idx]
        num = self._pref_num_indices[slot_idx]
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._decode_copy_stream):
            self._decode_copy_stream.wait_event(ready)
            self.copy_plan(layer_id, dst, src, num)
            done = torch.cuda.Event()
            done.record(self._decode_copy_stream)
        return done

    def configure_pins(self, profile_path: str, rows: int = 0) -> int:
        """Reserve the profile's hottest experts in slots the LRU never evicts.

        ``profile_path`` holds ``{"expert_counts": [[num_experts] * num_layers]}`` (a route
        trace, see documents). The hottest ``rows`` (layer, expert) pairs are placed in the
        pool's stable region -- the slots the prefill double buffer never borrows -- and
        their slots get the int64-max usage sentinel the LRU scan treats as unmovable.
        Each pool also keeps a transient share for its misses (a layer's ensure only scans
        its own pool). Configure before CUDA graph capture (the per-step usage restore is
        captured into the graph) and ``place_pins`` after it. Returns the pinned count."""
        data = json.loads(open(profile_path).read())
        counts = torch.tensor(data["expert_counts"], dtype=torch.float64)
        if tuple(counts.shape) != (self.num_layers, self.num_experts):
            raise ValueError(
                f"pin profile {profile_path} has {tuple(counts.shape)} counts; this model "
                f"needs ({self.num_layers}, {self.num_experts})"
            )
        # Slot ids in ``slot_for_id`` and in a pool's copy descriptor are pool-local;
        # the bank/usage tensors are the concatenated pools. Every pool needs its own
        # transient LRU region -- a layer's ensure only scans its own pool -- so each pool
        # keeps a share of the transient budget (the first pool's share is at least its
        # prefill staging region, which prefill clobbers anyway).
        n_pools = len(self.pool_sizes)
        mass = [0.0] * n_pools
        for layer in range(self.num_layers):
            mass[self.pool_of_layer[layer]] += float(counts[layer].sum())
        total_mass = sum(mass) or 1.0
        budget = max(1024, int(0.10 * self.cache_size))
        transient = []
        for p in range(n_pools):
            share = budget * mass[p] / total_mass
            t = max(self._pool_stable_from[p], 1, int(round(share)))
            transient.append(min(t, self.pool_sizes[p] - 1))
        capacity = [ps - t for ps, t in zip(self.pool_sizes, transient)]
        want = min(rows if rows > 0 else sum(capacity), sum(capacity))
        flat = counts.flatten()
        order = torch.argsort(flat, descending=True)[: want * 2]  # zeros/tails never make the cut
        next_slot = list(transient)
        pin_ids: list[int] = []
        pin_slots: list[int] = []
        pin_slots_global: list[int] = []
        per_layer: dict[int, tuple[list[int], list[int]]] = {}
        for idx in order.tolist():
            if len(pin_ids) >= want:
                break
            layer, expert = divmod(idx, self.num_experts)
            pool = self.pool_of_layer[layer]
            if next_slot[pool] >= transient[pool] + capacity[pool]:
                continue
            flat_id = layer * self.num_experts + expert
            slot = next_slot[pool]
            next_slot[pool] += 1
            pin_ids.append(flat_id)
            pin_slots.append(slot)
            pin_slots_global.append(self.pool_bases[pool] + slot)
            exps, slots = per_layer.setdefault(layer, ([], []))
            exps.append(expert)
            slots.append(slot)
        n = len(pin_ids)
        if n == 0:
            raise ValueError(f"pin profile {profile_path} placed no experts (capacity {sum(capacity)})")
        pin = torch.full((self.num_layers * self.num_experts,), -1, dtype=torch.int32)
        pin[torch.tensor(pin_ids, dtype=torch.long)] = torch.tensor(pin_slots, dtype=torch.int32)
        self.pin_slot_for_id = pin.to(self.device)
        self._pin_profile = str(profile_path)
        self._pin_rows = int(rows)
        self._pin_ids = torch.tensor(pin_ids, dtype=torch.long, device=self.device)
        self._pin_slots = torch.tensor(pin_slots, dtype=torch.long, device=self.device)
        self._pin_slots_global = torch.tensor(pin_slots_global, dtype=torch.long, device=self.device)
        self._pin_value = torch.full((n,), 9223372036854775807, dtype=torch.int64, device=self.device)
        self.pin_transient = list(transient)
        self._pin_layers = []
        for layer in range(self.num_layers):
            exps, slots = per_layer.get(layer, ([], []))
            self._pin_layers.append((
                torch.tensor(exps, dtype=torch.int32, device=self.device),
                torch.tensor(slots, dtype=torch.int32, device=self.device),
                torch.tensor([len(exps)], dtype=torch.int64, device=self.device),
            ))
        logger.info_rank0(
            f"MoE pin profile: {n} experts ({n / self.num_layers:.1f}/layer) across "
            f"{len(self.pool_sizes)} pools; transient budget {transient} "
            f"({sum(transient)} slots), {sum(capacity) - n} stable slots left free"
        )
        return n

    def place_pins(self) -> None:
        """Copy the configured pinned rows into their reserved slots and map them resident.

        One H2D pass over the pin set (the rows are already in the host banks); call after
        CUDA graph capture, whose dummy forwards reset the slot map."""
        if self.pin_slot_for_id is None:
            return
        self.reset()
        # Raw banks, not the compressed copy: ZipFloat keeps the BF16 host banks resident
        # for prefill, and a pinned slot is read by the normal decode GEMM.
        for layer, (exps, slots, num) in enumerate(self._pin_layers):
            if num.item():
                self.copy_plan(layer, slots, exps, num)
        torch.cuda.synchronize(self.device)
        self.slot_for_id.view(-1)[self._pin_ids] = self._pin_slots.to(torch.int32)
        self.id_of_slot[self._pin_slots_global] = self._pin_ids.to(torch.int32)
        self.usage[self._pin_slots_global] = self._pin_value
        torch.cuda.synchronize(self.device)
        logger.info_rank0(f"MoE pin placement: {self._pin_ids.numel()} rows resident")

    def ensure_experts_hybrid(
        self, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor, clamp: bool = False
    ) -> HybridRoutes:
        """Capped-fetch LRU for the hybrid backend.

        Like :meth:`ensure_experts` but assigns slots to (and schedules copies for) at
        most ``hybrid_max_fetch`` -- or ``~hybrid_fetch_fraction * misses`` when the
        fraction is set -- of this step's missing experts; the overflow misses are
        left non-resident and ``expert_ids`` is rewritten to their cache slot (hit or
        freshly fetched) or ``-1`` (overflow -> compute on the CPU). ``num_indices`` holds
        the capped fetch count (for ``copy_missing``); ``num_missing_full`` the pre-cap
        miss count (for stats). All device-side / fixed-shape, so it is CUDA-graph safe.
        Returns the routes split between GPU and CPU (:class:`freetoken.moe.offload_kernels.HybridRoutes`)."""
        from freetoken.moe.offload_kernels import ensure_experts_hybrid

        if self.collect_decode_freq:
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        if self.collect_route_sequence:
            self.route_sequence.append((layer_id, expert_ids.detach().reshape(-1).cpu()))
            self._capture_route_token(layer_id)
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        bs = int(expert_ids.shape[0]) if expert_ids.ndim >= 2 else 1
        frac_table = (
            self.hybrid_fetch_fraction_b4
            if (bs >= 4 and self.hybrid_fetch_fraction_b4 is not None)
            else self.hybrid_fetch_fraction
        )
        fraction = frac_table[layer_id] if frac_table is not None else 0.0
        max_fetch, cap = self.hybrid_max_fetch, self.hybrid_fetch_cap
        pcie_gate = 0
        pcie_gate_lo = 0
        shadow_f = 0
        if layer_id in self.locked_hybrid:
            # a locked layer fetches through the staging, so at most its rows per step
            (max_fetch, fraction), cap = self.locked_fetch.plan[layer_id], self.locked_fetch.max_fetch
        elif fraction > 0.0:
            pcie_gate = self.hybrid_pcie_only_thresh_b1 if bs <= 2 else self.hybrid_pcie_only_thresh_b4
            pcie_gate_lo = self.hybrid_pcie_only_thresh_lo
            if bs >= 2:
                shadow_f = self.hybrid_shadow_fetch_b2
        self._pending_fetch_cap = cap
        return ensure_experts_hybrid(
            self,
            layer_id,
            expert_ids,
            weights,
            max_fetch,
            fraction,
            clamp,
            cap,
            pcie_only_thresh=pcie_gate,
            pcie_only_thresh_lo=pcie_gate_lo,
            shadow_fetch=shadow_f,
        )

    def materialize_layer(self, layer_id: int) -> None:
        from freetoken.moe.offload_kernels import materialize_layer

        self._pending_src_layer = layer_id
        self._pending_whole_layer = True
        materialize_layer(self, layer_id)

    def reset(self) -> None:
        from freetoken.moe.offload_kernels import reset_cache

        reset_cache(self)
        # Per-expert recency is not cache_size-shaped, so reset_cache leaves it alone; wipe
        # it here so a new sequence starts with cold hybrid fetch priorities.
        self.expert_recency.fill_(-1)
        self._expert_freq.zero_()

    def reset_decode_stats(self) -> None:
        self.lru_stats.zero_()
        self.pref_stats.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()

    def reset_stats(self) -> None:
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.prefill_active_experts = 0
        self.prefill_active_hit_experts = 0
        self.prefill_active_cpu_experts = 0
        self.prefill_active_gpu_miss_experts = 0
        self.reset_decode_stats()

    def record_decode_stats(self, layer_id: int) -> None:
        """No-op: ``ensure_experts`` accumulates into ``lru_stats`` inside its own launch.

        Kept so the hybrid and non-hybrid call sites stay symmetric. The previous version
        was eight torch ops per layer per step, all captured into the decode graph.
        """

    def decode_miss_stats(self) -> dict:
        if self.decode_target == "hybrid":
            active = int(self.stat_active.item())
            missing = int(self.stat_missing.item())
            calls = int(self.stat_calls.item())
            fetched = int(self.stat_fetched.item())
        else:
            active, missing, calls = (int(x) for x in self.lru_stats.sum(0))
            # Non-hybrid offload fetches every miss over PCIe (zero CPU expert compute).
            fetched = missing
        pref_miss, pref_fetched, pref_calls = (int(x) for x in self.pref_stats.tolist())
        return {
            "layer_calls": calls,
            "active_per_layer": (active / calls) if calls else 0.0,
            "missing_per_layer": (missing / calls) if calls else 0.0,
            "miss_rate": (missing / active) if active else 0.0,
            # hybrid: how the misses split between PCIe fetch (GPU) and CPU compute.
            "fetched_per_layer": (fetched / calls) if calls else 0.0,
            "cpu_per_layer": ((missing - fetched) / calls) if calls else 0.0,
            "fetch_rate": (fetched / missing) if missing else 0.0,
            # M3-b lookahead prefetch telemetry (kept strictly separate from lru_stats).
            "pref_calls": pref_calls,
            "pref_missing_per_layer": (pref_miss / pref_calls) if pref_calls else 0.0,
            "pref_fetched_per_layer": (pref_fetched / pref_calls) if pref_calls else 0.0,
            # prefill hit-D2D split: expert rows served from cache (D2D) vs total prefetched
            # (full-layer prefetch counts E experts/layer; sparse active-prefill counts active experts
            # and also publishes the explicit active-expert GPU-hit / GPU-miss / CPU breakdown).
            "prefill_hit_rows": self.prefill_hit_rows,
            "prefill_rows": self.prefill_total_rows,
            "prefill_active_experts": self.prefill_active_experts,
            "prefill_active_hit_experts": self.prefill_active_hit_experts,
            "prefill_active_cpu_experts": self.prefill_active_cpu_experts,
            "prefill_active_gpu_miss_experts": self.prefill_active_gpu_miss_experts,
        }

    def decode_route_totals(self) -> dict:
        """Exact integer decode route totals across all layers since the last ``reset_stats()``.

        Uses the cache's canonical column layout:
        - hybrid: ``(stat_active, stat_missing, stat_calls)``
        - non-hybrid (graph-safe ``lru_stats`` ``[N_layers, 3]``):
          col 0 = ``active_routes``, col 1 = ``misses``, col 2 = ``calls``.
        Guarantees ``0 <= misses <= active_routes`` and ``hits + misses == active_routes``.
        """
        if self.decode_target == "hybrid":
            active = int(self.stat_active.item())
            misses = int(self.stat_missing.item())
            calls = int(self.stat_calls.item())
            source = "device_hybrid_route_counters"
        else:
            col_sums = self.lru_stats.detach().sum(dim=0).cpu().tolist()
            active = int(col_sums[0])
            misses = int(col_sums[1])
            calls = int(col_sums[2])
            source = "device_graph_safe_lru_stats"
        if misses < 0 or misses > active:
            raise AssertionError(f"Invalid decode route counters: misses={misses} outside [0, active={active}]")
        hits = active - misses
        assert hits + misses == active
        return {
            "source": source,
            "calls": calls,
            "total_unique_routes": active,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / active, 6) if active > 0 else 0.0,
        }

    def decode_stats_line(self) -> str | None:
        """Decode stats since the last call by layer group (pinned, locked with slots, CPU-only), as one log line; zeroes the counters."""
        if self.decode_target == "hybrid":
            cols = self.lru_stats.t()
            # Combine Hybrid stats (stat_*_layer) + pure-GPU 0T fast-path stats (lru_stats) so
            # hit%/miss/fetch/cpu remain accurate across live 0T <-> Hybrid graph transitions.
            rows = torch.stack(
                [
                    self.stat_steps_layer + cols[Stat.CALLS],
                    self.stat_active_layer + cols[Stat.ACTIVE],
                    self.stat_missing_layer + cols[Stat.MISS],
                    self.stat_fetched_layer + cols[Stat.MISS],
                ],
                1,
            ).tolist()
        else:
            # offload copies every miss
            cols = self.lru_stats.t()
            rows = torch.stack([cols[Stat.CALLS], cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.MISS]], 1).tolist()
        self.reset_decode_stats()
        groups = (("pinned", [l for l in range(self.num_layers) if l not in self.cpu_layer_ids]), ("locked", sorted(self.locked_hybrid)))
        parts = []
        for name, layers in groups:
            steps, active, missing, fetched = (sum(rows[l][k] for l in layers) for k in range(4))
            if steps and active:
                parts.append(
                    f"{name} {_layers(len(layers))}: hit {1 - missing / active:.1%}, per layer-step "
                    f"miss {missing / steps:.2f} fetch {fetched / steps:.2f} cpu {(missing - fetched) / steps:.2f}"
                )
        cpu_only = self.cpu_layer_ids - self.locked_hybrid
        if cpu_only:
            parts.append(f"cpu-only {_layers(len(cpu_only))}")
        if self._zf_stats is not None:
            n_rows, comp_bytes, raw_bytes = (int(v) for v in self._zf_stats.tolist())
            self._zf_stats.zero_()
            if n_rows:
                parts.append(
                    f"zf h2d {n_rows} rows, {comp_bytes / 2**20:.1f} MiB compressed "
                    f"({raw_bytes / 2**20:.1f} MiB raw, {raw_bytes / comp_bytes:.3f}x)"
                )
        return "MoE decode, " + "; ".join(parts) if parts else None

    def decode_miss_stats_per_layer(self) -> dict:
        """Per-MoE-layer realized decode stats for one (reset_stats-delimited) window.

        Requires ``collect_stats`` and the call sites passing ``layer_id``. Returns python
        lists indexed by MoE-layer id: missing/active experts per step and the realized
        miss_rate (missing/active) -- i.e. how cacheable each layer's routing actually was
        under the running LRU. Reads device tensors once (no per-step host sync)."""
        if self.decode_target == "hybrid":
            steps = self.stat_steps_layer.tolist()
            missing = self.stat_missing_layer.tolist()
            active = self.stat_active_layer.tolist()
        else:
            cols = self.lru_stats.t().tolist()
            active, missing, steps = cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.CALLS]
        fetched = self.stat_fetched_layer.tolist()
        per_layer = []
        for L in range(self.num_layers):
            s, m, a, f = steps[L], missing[L], active[L], fetched[L]
            per_layer.append({
                "layer": L,
                "pool": self.pool_of_layer[L],
                "pool_slots": self.pool_slots(L),
                "steps": s,
                "active_per_step": (a / s) if s else 0.0,
                "missing_per_step": (m / s) if s else 0.0,
                "miss_rate": (m / a) if a else 0.0,
                "fetched_per_step": (f / s) if s else 0.0,
            })
        return {"per_layer": per_layer}

    def decode_routing_stats(self) -> dict:
        """Per-layer decode routing concentration, for cache-skew analysis.

        Uses the histogram from ``collect_decode_freq``. The ``oracle_hit`` is the best a
        per-layer LRU holding ``cache_size/num_layers`` slots could achieve on the observed
        (stationary) routing distribution -- i.e. an upper bound on hit rate that depends
        purely on how skewed routing is, independent of any LRU/LFU dynamics.
        """
        freq = self.decode_freq.float()
        total = freq.sum(dim=1)
        valid = total > 0
        if int(valid.sum()) == 0:
            return {}
        slots_per_layer = self.cache_size / self.num_layers
        C = max(1, int(round(slots_per_layer)))
        sorted_f, _ = torch.sort(freq, dim=1, descending=True)
        oracle_hit = (sorted_f[:, :C].sum(dim=1)[valid] / total[valid]).mean().item()
        ws = (freq > 0).sum(dim=1).float()
        cdf = torch.cumsum(sorted_f, dim=1) / total.clamp(min=1).unsqueeze(1)
        cover90 = ((cdf < 0.9).sum(dim=1).float() + 1)[valid]
        p = freq / total.clamp(min=1).unsqueeze(1)
        ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)[valid]
        norm_ent = (ent / torch.log(torch.tensor(float(self.num_experts)))).mean().item()
        return {
            "slots_per_layer": slots_per_layer,
            "working_set_mean": ws[valid].mean().item(),
            "working_set_max": int(ws[valid].max().item()),
            "experts_for_90pct": cover90.mean().item(),
            "oracle_hit_at_slots": oracle_hit,
            "norm_entropy": norm_ent,
        }

    def _copy_missing_banks(self, layer_id: int, gate_up: bool, *, plan_slot: int = 0) -> None:
        """Copy this layer's pending miss rows for one bank group on the current stream."""
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        if gate_up:
            dst, src, feat = self._copy_dst_ptrs_pool_gu[pool], self._copy_src_ptrs_gu[layer_id], self._copy_feat_bytes_gu[layout]
        else:
            dst, src, feat = self._copy_dst_ptrs_pool_dn[pool], self._copy_src_ptrs_dn[layer_id], self._copy_feat_bytes_dn[layout]
        if plan_slot == 0:
            evict_slots, src_indices, num_indices = self.evict_slots, self.src_indices, self.num_indices
        else:
            evict_slots, src_indices, num_indices = self._pp_evict_slots, self._pp_src_indices, self._pp_num_indices
        fast_index_copy_multi_jit(
            dst, src, feat,
            evict_slots, src_indices, num_indices,
            blocks_per_bank=self._copy_blocks_per_bank,
        )

    def copy_missing_async(self, bank_split: bool = False):
        """Start the pending expert H2D on a side stream; return its completion event.

        The caller runs independent compute (the shared expert) on the main stream and
        waits on the event before the routed GEMM. Only valid for GPU decode.

        With ``bank_split`` (and the split descriptors available) the copy is issued in
        two launches: the gate_up banks first, then the down banks, each with its own
        event. Returns ``(gate_up_event, down_event)``; the caller runs the gate_up GEMM
        between the two events. Falls back to one event when the layer's copy is not a
        plain per-slot fetch (whole-layer/unpinned/locked) or the descriptor is absent.
        """
        if not os.getenv("FREETOKEN_SHARED_OVERLAP", "").strip().lower() in {"1", "true", "yes", "on"}:
            self.copy_missing()
            return None
        if getattr(self, "_decode_copy_stream", None) is None:
            self._decode_copy_stream = torch.cuda.Stream(device=self.device)
        layer_id = self._pending_src_layer
        split = (
            bank_split
            and self.zipfloat is None
            and getattr(self, "bank_split_decode", False)
            and getattr(self, "_copy_bank_split_ok", False)
            and getattr(self, "_copy_fused_ok", False)
            and not self._pending_whole_layer
            and layer_id is not None
            and layer_id not in self._unpinned_layers
            and layer_id not in self.locked_hybrid
        )
        # ensure_experts' plan kernel has been enqueued on the main stream; the copy
        # stream must not read its plan until that launch is ordered.
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._decode_copy_stream):
            self._decode_copy_stream.wait_event(ready)
            if split:
                self._copy_missing_banks(layer_id, gate_up=True)
                gate_up_done = torch.cuda.Event()
                gate_up_done.record(self._decode_copy_stream)
                self._copy_missing_banks(layer_id, gate_up=False)
                down_done = torch.cuda.Event()
                down_done.record(self._decode_copy_stream)
                return gate_up_done, down_done
            self.copy_missing()
            done = torch.cuda.Event()
            done.record(self._decode_copy_stream)
        return done

    def copy_missing_async_q38(self, bank_split: bool = True, *, plan_slot: int = 0):
        """Always-on async side-stream copy for Q38 Decode H2D Overlap (CUDA-Graph safe!).

        Starts gate_up H2D -> E_gu -> down H2D -> E_dn on ``_decode_copy_stream`` so Main Stream
        can run Shared Expert + GPU Cache Hits in parallel with PCIe H2D.
        ``plan_slot=1`` reads the secondary Ping-Pong plan buffers without racing ``plan_slot=0``.
        """
        if getattr(self, "_decode_copy_stream", None) is None:
            self._decode_copy_stream = torch.cuda.Stream(device=self.device)
        layer_id = self._pending_src_layer if plan_slot == 0 else self._pending_src_layer_pp
        split = (
            bank_split
            and self.zipfloat is None
            and getattr(self, "_copy_bank_split_ok", False)
            and getattr(self, "_copy_fused_ok", False)
            and (plan_slot != 0 or not self._pending_whole_layer)
            and layer_id is not None
            and layer_id not in self._unpinned_layers
            and layer_id not in self.locked_hybrid
        )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._decode_copy_stream):
            self._decode_copy_stream.wait_event(ready)
            if split:
                self._copy_missing_banks(layer_id, gate_up=True, plan_slot=plan_slot)
                gate_up_done = torch.cuda.Event()
                gate_up_done.record(self._decode_copy_stream)
                self._copy_missing_banks(layer_id, gate_up=False, plan_slot=plan_slot)
                down_done = torch.cuda.Event()
                down_done.record(self._decode_copy_stream)
                return gate_up_done, down_done
            if plan_slot == 0:
                self.copy_missing()
            else:
                assert layer_id is not None
                self.copy_plan(layer_id, self._pp_evict_slots, self._pp_src_indices, self._pp_num_indices)
            done = torch.cuda.Event()
            done.record(self._decode_copy_stream)
        return done

    def _decode_stream(self) -> torch.cuda.Stream:
        stream = getattr(self, "_decode_copy_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self._decode_copy_stream = stream
        return stream

    def _group_plan_buffers(self, plan: int):
        """Fixed-shape split-plan scratch, reallocated only when the route count changes."""
        if getattr(self, "_group_plan_size", 0) != plan:
            self._group_plan_size = plan
            self._group_dst0 = torch.empty(plan, dtype=torch.int32, device=self.device)
            self._group_src0 = torch.empty(plan, dtype=torch.int32, device=self.device)
            self._group_dst1 = torch.empty(plan, dtype=torch.int32, device=self.device)
            self._group_src1 = torch.empty(plan, dtype=torch.int32, device=self.device)
            self._group_num0 = torch.zeros((1,), dtype=torch.int64, device=self.device)
            self._group_num1 = torch.zeros((1,), dtype=torch.int64, device=self.device)
            self.fused_group_trailer_slot = torch.zeros((1,), dtype=torch.int32, device=self.device)
        return (
            self._group_dst0, self._group_src0, self._group_num0,
            self._group_dst1, self._group_src1, self._group_num1,
        )

    def _fused_group_stat_buffer(self, topk: int) -> torch.Tensor:
        """Per-layer int64[topk + 3]: column miss counts, group0/group1 misses, calls."""
        buf = getattr(self, "_fg_stat_buf", None)
        if buf is None or buf.shape != (self.num_layers, topk + 3):
            buf = torch.zeros((self.num_layers, topk + 3), dtype=torch.int64, device=self.device)
            self._fg_stat_buf = buf
        return buf

    def fused_group_statistics(self) -> dict | None:
        """Cumulative split-kernel counters (research measurement; see FREETOKEN_FUSED_GROUP_STATS)."""
        buf = getattr(self, "_fg_stat_buf", None)
        if buf is None:
            return None
        topk = buf.shape[1] - 3
        rows = buf.tolist()
        cols = [sum(row[r] for row in rows) for r in range(topk)]
        g0 = sum(row[topk] for row in rows)
        g1 = sum(row[topk + 1] for row in rows)
        calls = sum(row[topk + 2] for row in rows)
        return {
            "calls": calls,
            "layers": len(rows),
            "column_misses": cols,
            "group0_misses": g0,
            "group1_misses": g1,
            "per_layer": [
                {"layer": i, "column_misses": row[:topk], "group0": row[topk], "group1": row[topk + 1]}
                for i, row in enumerate(rows)
            ],
        }

    def copy_plan(self, layer_id: int, dst: torch.Tensor, src: torch.Tensor, num: torch.Tensor) -> None:
        """Copy one compacted (dst slot, src row, count) plan for every bank of ``layer_id``."""
        assert self.banks, "set_bank_sources must register the banks first"
        if self._copy_fused_ok:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            fast_index_copy_multi_jit(
                self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                dst,
                src,
                num,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            return
        from freetoken.kernel import fast_index_copy_jit

        for (per_layer, _), cache in zip(self.banks, self.pool_bank_views(layer_id)):
            if cache.numel() == 0:
                continue
            fast_index_copy_jit(cache, dst, per_layer[layer_id], src, num)

    def _group_perm_buffers(self, m: int, topk: int):
        """Permuted top-k ids/weights for the dynamic-trailer GGUF schedule.

        Grow-only: one cache can be captured into several graphs (plain decode rows and
        verify rows), and a later replay must never write past the buffer.
        """
        buf = getattr(self, "_group_perm_ids", None)
        if buf is None or buf.shape[1] != topk or buf.shape[0] < m:
            self._group_perm_ids = torch.empty((m, topk), dtype=torch.int32, device=self.device)
            self._group_perm_w = torch.empty((m, topk), dtype=torch.float32, device=self.device)
        return self._group_perm_ids, self._group_perm_w

    def _split_group_plan(self, layer_id: int, topk_ids: torch.Tensor, topk: int,
                          trailer: bool, dst0, src0, num0, dst1, src1, num1,
                          topk_weights: torch.Tensor | None = None) -> None:
        """Partition this layer's ensure plan into the two route groups (on the current stream).

        With ``topk_weights`` this is the GGUF decode schedule: the busiest column's rows
        copy last, the ids/weights are permuted in the same kernel so group 0 computes every
        other column, and a miss shared by both groups is copied in group 0 only so group 0
        never reads a slot group 1 is still writing."""
        from freetoken.kernel.triton.fused_group_moe import split_copy_plan, trailer_copy_plan

        self._group_perm_active = trailer and topk_weights is not None
        if trailer:
            stats = self._fused_group_stat_buffer(topk)[layer_id] if self.fused_group_stats else None
            perm_ids = perm_w = None
            if topk_weights is not None:
                perm_ids, perm_w = self._group_perm_buffers(topk_ids.shape[0], topk)
            trailer_copy_plan(
                self.evict_slots, self.src_indices, self.num_indices, topk_ids,
                dst0, src0, num0, dst1, src1, num1,
                self.fused_group_trailer_slot,
                topk=topk, stats=stats, force_trailer=self.fused_group_last_col,
                weights=topk_weights, perm_ids=perm_ids, perm_w=perm_w,
                duplicate=topk_weights is not None,
            )
        else:
            split_copy_plan(
                self.evict_slots, self.src_indices, self.num_indices, topk_ids,
                dst0, src0, num0, dst1, src1, num1,
                group_start=0, group_size=4, topk=topk,
            )

    def _begin_zipfloat_group_copies(self, layer_id: int, topk_ids: torch.Tensor, topk: int, m: int,
                                     trailer: bool, stream, ready, dst0, src0, num0, dst1, src1, num1):
        """Compressed variant of :meth:`begin_group_copies` (FREETOKEN_ZIPFLOAT_H2D=1).

        Group 0's compressed rows copy first, group 1's follow on the copy stream. A
        separate decode stream waits for each copy event, decodes the staged rows into
        their cache slots and signals ``event0``/``event1``; the returned events mean
        "slots are final", so ``decode_groups`` is unchanged. Group 0's decode therefore
        runs while group 1's compressed copy is still in flight (the copy||decode
        overlap); the decoder-stream event recorded first orders this layer's copies
        after the previous layer's decodes, keeping the staging buffers safe.
        """
        decoder = self._zf_decode_stream
        assert decoder is not None
        plan = topk_ids.numel()
        if not self.fused_group_split:
            g0, g1 = plan, 0
        elif trailer:
            g0, g1 = m * (topk - 1), m  # trailer column: one row per batch row
        else:
            g0 = m * 4
            g1 = plan - g0
        self._ensure_zf_stage(g0, g1, plan)
        # The copy stream is already part of the CUDA-graph capture (it waited on
        # ``ready``); the decode stream joins it by waiting on a copy-stream event.
        # Recording that ordering event on the decoder stream before the fork would be
        # "uncaptured work in another stream" during graph capture.
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            fork = torch.cuda.Event()
            fork.record(stream)
        with torch.cuda.stream(decoder):
            # Joins the capture, and (because it is enqueued after the previous layer's
            # decodes on this stream) orders this layer's staging copies after them, so
            # a fast copy stream cannot overwrite a row still being decoded.
            decoder.wait_event(fork)
            dec_ready = torch.cuda.Event()
            dec_ready.record(decoder)
        with torch.cuda.stream(stream):
            stream.wait_event(dec_ready)
            if not self.fused_group_split:
                self._zf_copy_group(layer_id, self.evict_slots, self.src_indices, self.num_indices, 0)
                ev_copy0 = torch.cuda.Event()
                ev_copy0.record(stream)
                ev_copy1 = torch.cuda.Event()
                ev_copy1.record(stream)
            else:
                self._split_group_plan(layer_id, topk_ids, topk, trailer, dst0, src0, num0, dst1, src1, num1)
                self._zf_copy_group(layer_id, dst0, src0, num0, 0, rows=plan)
                ev_copy0 = torch.cuda.Event()
                ev_copy0.record(stream)
                self._zf_copy_group(layer_id, dst1, src1, num1, 1, rows=plan)
                ev_copy1 = torch.cuda.Event()
                ev_copy1.record(stream)
        with torch.cuda.stream(decoder):
            decoder.wait_event(ev_copy0)
            if not self.fused_group_split:
                self._zf_decode_group(layer_id, self.evict_slots, self.num_indices, g0, 0)
                self._zf_record(self.num_indices, layer_id)
                event0 = torch.cuda.Event()
                event0.record(decoder)
                event1 = torch.cuda.Event()
                event1.record(decoder)
                return event0, event1
            self._zf_decode_group(layer_id, dst0, num0, g0, 0)
            self._zf_record(num0, layer_id)
            event0 = torch.cuda.Event()
            event0.record(decoder)
            decoder.wait_event(ev_copy1)
            self._zf_decode_group(layer_id, dst1, num1, g1, 1)
            self._zf_record(num1, layer_id)
            event1 = torch.cuda.Event()
            event1.record(decoder)
        return event0, event1

    def begin_group_copies(self, layer_id: int, topk_ids: torch.Tensor,
                           topk_weights: torch.Tensor | None = None):
        """Split this layer's single ensure plan in two and start both H2D copies.

        Route group 0 is copied first and signalled by event 0; the group-1 rows
        follow on the same side stream and signal event 1. The main stream can run
        group 0's kernels after event 0 while group 1 still copies.
        Returns ``(event0, event1)``.

        With ``FREETOKEN_FUSED_GROUP_COPY_GEMV`` the group-1 (trailer) rows are not
        copied here: the trailer route's own kernels move them, so event 1 carries
        nothing and the caller takes the fused path.
        """
        _, topk = topk_ids.shape
        m = topk_ids.shape[0]
        dst0, src0, num0, dst1, src1, num1 = self._group_plan_buffers(topk_ids.numel())
        self._group_perm_active = False
        self.copy_gemv_active = bool(
            self.zipfloat is None
            and getattr(self, "fused_group_trailer_active", False)
            and self.fused_group_copy_gemv
            and getattr(self, "_copy_fused_ok", False)
            and self.fused_group_split
            and topk_ids.shape[0] == 1
        )
        stream = self._decode_stream()
        # ensure_experts' plan kernel is enqueued on the main stream; the split kernel
        # must not read its output until that launch is ordered.
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        trailer = getattr(self, "fused_group_trailer_active", self.fused_group_trailer)
        if self.zipfloat is not None:
            return self._begin_zipfloat_group_copies(
                layer_id, topk_ids, topk, m, trailer, stream, ready, dst0, src0, num0, dst1, src1, num1
            )
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            if not self.fused_group_split:
                # fusion-only control: all 8 routes land before either group computes
                self.copy_plan(layer_id, self.evict_slots, self.src_indices, self.num_indices)
                event0 = torch.cuda.Event()
                event0.record(stream)
                event1 = torch.cuda.Event()
                event1.record(stream)
                return event0, event1
            self._split_group_plan(layer_id, topk_ids, topk, trailer, dst0, src0, num0, dst1, src1, num1,
                                   topk_weights=topk_weights)
            self.copy_plan(layer_id, dst0, src0, num0)
            event0 = torch.cuda.Event()
            event0.record(stream)
            if not self.copy_gemv_active:
                self.copy_plan(layer_id, dst1, src1, num1)
            event1 = torch.cuda.Event()
            event1.record(stream)
        return event0, event1

    def copy_stream(self) -> torch.cuda.Stream:
        """The side stream that carries the group-1 H2D (and the trailer copy+GEMV)."""
        return self._decode_stream()

    def copy_gemv_plan(self, layer_id: int):
        """Host banks + trailer-row plan for the fused trailer copy+GEMV kernels.

        Returns ``(host gate_up bank, host down bank, src_row[1], num_miss[1])``: the
        trailer column's single miss at bs=1, or ``num_miss == 0`` when the whole
        layer hits (the kernels then read the slot and copy nothing).
        """
        assert self._copy_fused_ok, "the copy+GEMV trailer path needs the fused copy descriptor"
        gate_up = self.bank_schema.index("gate_up")
        down = self.bank_schema.index("down")
        return (
            self.banks[gate_up][0][layer_id],
            self.banks[down][0][layer_id],
            self._group_src1,
            self._group_num1,
        )

    def enable_pciew_profile(self, enabled: bool = True) -> None:
        """Enable/disable eager CUDA-event exposed-PCIe-wait profiling (off by default, 0 overhead)."""
        self._pciew_events = [] if enabled else None

    def consume_pciew_ms(self) -> float:
        """Synchronize and sum recorded exposed-PCIe-wait spans in milliseconds, then clear."""
        evs = self._pciew_events
        if not evs:
            return 0.0
        torch.cuda.synchronize(self.device)
        total = sum(a.elapsed_time(b) for a, b in evs)
        evs.clear()
        return float(total)

    def wait_copy_done(self, event) -> None:
        if event is not None:
            cur = torch.cuda.current_stream(self.device)
            evs = self._pciew_events
            if evs is not None and not torch.cuda.is_current_stream_capturing():
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record(cur)
                cur.wait_event(event)
                t1.record(cur)
                evs.append((t0, t1))
            else:
                cur.wait_event(event)

    def copy_missing(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        layer_id = self._pending_src_layer
        assert layer_id is not None, "no staged misses (ensure_experts/materialize_layer first)"
        if layer_id in self._unpinned_layers:
            if not self._pending_whole_layer:
                if layer_id in self.locked_hybrid:
                    self.locked_fetch.copy(self, layer_id)
                    return
                raise RuntimeError(
                    f"layer {layer_id} is unpinned: its only copy is the whole-layer "
                    f"pageable materialize (position == expert id); ensure_experts's "
                    f"LRU slot remap cannot be honored without a device alias"
                )
            # the only copy a non-pinned layer ever needs is the non-overlap prefill materialize, which schedules the whole layer into staging buffer 0 with position == expert id -- a plain synchronous pageable H2D copy
            # never CUDA-graph captured: prefill is not captured, and decode of an unpinned layer routes to the CPU executor or, locked_hybrid, to the staged fetch above
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, 0)):
                view.copy_(per_layer[layer_id])
            return
        # materialize stages rows of staging buffer 0; ensure stages slots local to the layer's pool
        whole = self._pending_whole_layer
        if self.zipfloat is not None and not whole:
            # Eager fallback / capture-safe path. During graph capture the host cannot
            # read the miss count, so pass the plan-capacity tensors and let the
            # launcher's device-side ``num`` stop the copy; staging is pre-sized to the
            # capacity above, so no allocation happens inside capture.
            if torch.cuda.is_current_stream_capturing():
                plan = min(self.src_indices.numel(), self._zf_stage_rows[0])
                self._zf_copy_group(layer_id, self.evict_slots, self.src_indices, self.num_indices, 0, rows=plan)
                self._zf_decode_group(layer_id, self.evict_slots, self.num_indices, plan, 0)
                self._zf_record(self.num_indices, layer_id)
            else:
                n = int(self.num_indices.item())
                if n:
                    self._ensure_zf_stage(n, 1, n)
                    self._zf_copy_group(layer_id, self.evict_slots, self.src_indices, self.num_indices, 0, rows=n)
                    self._zf_decode_group(layer_id, self.evict_slots, self.num_indices, n, 0)
                    self._zf_record(self.num_indices, layer_id)
            return
        if self._copy_fused_ok:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            # One launch copies the missing rows for every bank (instead of one launch per
            # bank). evict_slots/src_indices/num_indices are shared across banks;
            # src_indices holds layer-local expert rows, resolved against this layer's
            # source pointers (layer_id is a static int per captured graph node).
            fast_index_copy_multi_jit(
                self._copy_dst_ptrs if whole else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                self.evict_slots,
                self.src_indices,
                self.num_indices,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            return

        from freetoken.kernel import fast_index_copy_jit

        views = self.stage_views(layer_id, 0) if whole else self.pool_bank_views(layer_id)
        for (per_layer, _), cache in zip(self.banks, views):
            if cache.numel() == 0:
                continue
            fast_index_copy_jit(
                cache,
                self.evict_slots,
                per_layer[layer_id],
                self.src_indices,
                self.num_indices,
            )


def _layers(n: int) -> str:
    return f"{n} layer" if n == 1 else f"{n} layers"


def iter_offload_moe_layers(model) -> Iterator:
    from freetoken.layers import OffloadMoELayer, iter_moe_layers

    return (layer for layer in iter_moe_layers(model) if isinstance(layer, OffloadMoELayer))


def attach_offload_moe_cache(model, cache: OffloadMoeCache) -> list:
    layers = list(iter_offload_moe_layers(model))
    for layer in layers:
        layer.offload_cache = cache
    return layers
