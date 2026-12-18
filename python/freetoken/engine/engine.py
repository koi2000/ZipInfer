from __future__ import annotations

from dataclasses import replace

import collections
import contextlib
import errno
import gc
import math
import os
from datetime import timedelta
from typing import Any, Dict, Iterable, NamedTuple, Tuple

import torch
from freetoken.attention import AttnType, attention_backend_info, create_attention_backend
from freetoken.attention.linear import LinearAttnBackend, gdn_slot
from freetoken.core import Batch, Context, Req, set_global_ctx
from freetoken.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from freetoken.gpu_select import gpu_identity
from freetoken.checkpoint.ftw import ftw_tensor_names, is_ftw_checkpoint
from freetoken.layers import OffloadMoELayer, ParallelLMHead, VocabParallelEmbedding, iter_moe_layers, iter_ops, set_rope_device
from freetoken.layers.quantization import LayerKind, QuantBackend, QuantKind, finalize_quant, set_quant_backend
from freetoken.layers.quantization.names import name_set
from freetoken.moe.offload_cache import iter_offload_moe_layers
from freetoken.mm.config import ENCODER_SECTIONS
from freetoken.models import create_model, load_weight
from freetoken.models.dense_swap import attach_dense_swap, layer_id_of_key, parse_stage_ids, stage_spec_from_env, staged_layer_keys
from freetoken.models.weight import ftw_lacks_vision
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.expert_banks import attach_resident_banks, load_expert_banks, pin_probe_enabled
from freetoken.moe.host_banks import PinFailed
from freetoken.moe.locked_fetch import attach_locked_fetch, check_locked_fetch_config, locked_pool_tags, settle_banks, staging_reserve
from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache, bank_layouts
from freetoken.moe.pool_policy import group_layers, make_pools, pool_of_layer, resolve_profile, split_slots
from freetoken.utils import align_ceil, init_logger, is_sm90_family, is_sm100_family, mem_GB, torch_dtype

from .config import EngineConfig
from .graph import GraphRunner, _determine_cuda_graph_bs, get_free_memory
from .sample import BatchSamplingArgs, Sampler
from .spec_protocol import SpecRuntime
from freetoken.kvcache import create_kv_pool, resolve_pool_class
from freetoken.kvcache.format import NONE, KVFormat
from freetoken.kvcache.base import CacheRebuildRejected
from freetoken.kvcache.cache_status import _supports_swa_ratio
from freetoken.kvcache.linear_state_pool import (
    _linear_pool_min_slots, _linear_pool_num_slots, state_pool_bytes,
)

logger = init_logger(__name__)

def _disable_unsafe_cpu_moe_graphs(config: EngineConfig, executor, dtype, tp_cpu_group) -> None:
    safe = torch.tensor([executor.graph_capture_safe(dtype)], dtype=torch.int32)
    if config.tp_info.size > 1:
        torch.distributed.all_reduce(safe, op=torch.distributed.ReduceOp.MIN, group=tp_cpu_group)
    if not safe.item():
        logger.warning_rank0("CPU MoE IO/handshake is not graph-safe on every TP rank for this dtype; disabling decode graphs")
        # Clear explicit sizes too; GraphRunner gives them priority over max_bs, including on rebuild.
        object.__setattr__(config, "cuda_graph_bs", [])
        object.__setattr__(config, "cuda_graph_max_bs", 0)


def _clamp_decode_batch_to_pools(config: EngineConfig, pool_sizes: list[int]) -> None:
    """Clamp the decode batch so every GPU-decoded layer's routed experts fit in its pool."""
    num_experts = config.model_config.num_experts
    small = [s for s in pool_sizes if s < num_experts]
    if not small:
        return
    # a decode step routes every row of every request, decode_rows_per_req rows each
    limit = min(small) // (config.model_config.num_experts_per_tok * config.decode_rows_per_req)
    if config.max_running_req > limit:
        logger.warning_rank0(
            f"the smallest MoE slot pool has {min(small)} slots; lowering max_running_req "
            f"{config.max_running_req} -> {limit} so a decode step fits in it"
        )
        object.__setattr__(config, "max_running_req", limit)
    if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > limit:
        object.__setattr__(config, "cuda_graph_max_bs", limit)
    if config.cuda_graph_bs is not None:
        object.__setattr__(config, "cuda_graph_bs", [bs for bs in config.cuda_graph_bs if bs <= limit])


def _require_offload_cache_size(cache_size: int, num_experts: int) -> None:
    """The offload MoE cache needs at least one slot per expert per layer. A too-small size
    (e.g. a bare offload run with moe_cache_size unset and auto disabled) must fail loudly."""
    if cache_size < num_experts:
        raise ValueError(
            f"moe_cache_size={cache_size} is too small: need at least num_experts={num_experts} "
            f"slots. Pass --moe-cache-size/--moe-cache-rate, or use --moe-cache-auto "
            f"(the default for offload/hybrid backends when no cache-sizing flag is given; "
            f"--moe-strategy cpu always sizes its own fixed two-layer buffer and ignores "
            f"cache-sizing flags)."
        )


def _flashinfer_available() -> bool:
    from freetoken.kernel.backend import is_flashinfer_installed

    return is_flashinfer_installed()


def _sgl_flash_attn_available() -> bool:
    from freetoken.kernel.backend import is_rocm

    if is_rocm():
        return False
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache  # noqa: F401
    except Exception as exc:
        detail = next((line.strip() for line in str(exc).splitlines() if line.strip()), "")
        logger.warning_rank0(
            "sgl_kernel.flash_attn is unavailable; auto attention backend falls back to fi "
            f"({type(exc).__name__}: {detail})"
        )
        return False
    return True


def _startup_kv_budget(memory_ratio: float, init_free_memory: int, new_free_memory: int) -> int:
    """Bytes available to the KV pool at startup: ratio-scaled pre-load free memory minus
    what the resident model consumed. Kept as a pure function so the composition with the
    pool families' ``solve_num_pages`` stays CPU-testable."""
    return int(memory_ratio * init_free_memory) - (init_free_memory - new_free_memory)


def _page_table_width(max_seq_len: int, page_size: int) -> int:
    """Column count for the page table. ``_write_page_table`` writes WHOLE trailing pages, so the
    highest column touched is ``align_ceil(max_seq_len, page_size) - 1`` -- which the 32-alignment
    alone does not cover once page_size > 32 (an unaligned --max-seq-len-override on DSV4's P=128
    or trtllm's forced 64 would index past the row)."""
    return align_ceil(align_ceil(max_seq_len, page_size), 32)


def _seq_limits(config, num_tokens: int) -> tuple[int, int]:
    """(longest request, page-table width). A decode step may widen a request by decode_rows_per_req - 1 provisional rows past its length, so requests get that much less and the table still covers the widened tail."""
    limit = min(config.max_seq_len, num_tokens)
    return limit - (config.decode_rows_per_req - 1), _page_table_width(limit, config.page_size)


def _available_host_ram_bytes() -> int:
    """Return currently available host RAM in bytes (Linux /proc/meminfo MemAvailable)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 64 * (1024 ** 3)


def _plan_vmm_virtual_kv_pages(
    *,
    max_seq_len: int,
    page_size: int,
    explicit_num_pages: int | None,
    is_qsa: bool,
    n_kv_layers: int,
    n_draft_kv_layers: int,
    num_kv_heads: int,
    is_mrope: bool,
    max_running_req: int,
    avail_host_bytes: int,
    vram_avail_for_pool_and_meta: int,
    min_vmm_vram_bytes: int,
) -> int:
    """Resolve virtual KV page capacity under Unified CUDA VMM (default = full model native context).

    Physical GPU KV slabs are dynamically pooled with MoE experts via ``UnifiedVMMPool`` (no static
    KV-vs-MoE VRAM carve!), while Pinned Host RAM backs the full virtual context length. Bounded only by:
      1. Explicit ``--num-pages`` / ``--num-tokens`` override when provided;
      2. Available Host RAM (55% of post-model ``MemAvailable`` minus 4 GiB OS margin);
      3. GPU fixed per-page metadata (``ZipIdx`` + ``mRoPE`` + ``page_table``) leaving
         ``>= min_vmm_vram_bytes`` for ``UnifiedVMMPool`` (MoE floor + initial KV quanta).
    """
    ps = max(1, int(page_size))
    if explicit_num_pages is not None and int(explicit_num_pages) > 1:
        return int(explicit_num_pages)

    native_pages = max(2, math.ceil(max(ps, int(max_seq_len)) / ps))
    l_tgt = max(1, int(n_kv_layers))
    l_draft = max(0, int(n_draft_kv_layers))
    l_tot = l_tgt + l_draft

    # 1. Host RAM bound (Pinned Host ZipKV4 backing + capped initial overflow slabs)
    if is_qsa:
        # 16 blocks/page x 2 (K,V) x 2 heads x 1488 B = 95,232 B/layer/page
        host_per_page = l_tot * 16 * 2 * 2 * 1488
        # Capped initial overflow slabs: 32768 kv blocks x 2 x 2048 B + 8192 idx pages x 4096 B
        host_ov_fixed = l_tot * (32768 * 2 * 2048 + 8192 * 4096)
    else:
        nkv = max(2, int(num_kv_heads))
        # 2 (K,V) x nkv x (1488 / 4) B/tok/layer = 744 * nkv B/tok/layer
        host_per_page = l_tot * nkv * 744 * ps
        host_ov_fixed = 0
    host_kv_budget = max(0, int((max(0, int(avail_host_bytes)) - (4 << 30)) * 0.55))
    if host_kv_budget > host_ov_fixed:
        max_pages_host = max(2, (host_kv_budget - host_ov_fixed) // max(1, host_per_page))
    else:
        max_pages_host = max(2, math.ceil(2048 / ps))

    # 2. GPU fixed per-page metadata bound (ZipIdx + mRoPE + page_table)
    page_table_per_page = (max(1, int(max_running_req)) + 1) * 4 * ps
    if is_qsa:
        zip_idx_per_page = l_tot * 2976
        mrope_per_page = ((1 + (1 if l_draft > 0 else 0)) * 12 * ps) if is_mrope else 0
        gpu_meta_per_page = zip_idx_per_page + mrope_per_page + page_table_per_page
    else:
        gpu_meta_per_page = page_table_per_page
    headroom_for_meta = max(64 << 20, int(vram_avail_for_pool_and_meta) - int(min_vmm_vram_bytes))
    max_pages_gpu = max(2, headroom_for_meta // max(1, gpu_meta_per_page))

    return max(2, min(native_pages, max_pages_host, max_pages_gpu))


def _required_attn_types(model_config) -> frozenset[AttnType]:
    """Backend-driving attention types of this model, from the group-spec walk
    (single source shared with the pool factory and the KV cost model). getattr
    fallbacks: duck-typed test configs may not implement the spec walk; for those,
    dsv4_args marks DSV4 (the real config declares a DSV4 attention group)."""
    specs_fn = getattr(model_config, "kv_cache_group_specs", None)
    if specs_fn is None:
        if getattr(model_config, "dsv4_args", None) is not None:
            return frozenset({AttnType.DSV4})
        return frozenset({AttnType.FULL})
    types = frozenset(
        spec.attn_type for spec in specs_fn() if spec.attn_type.backend_driven
    )
    return types or frozenset({AttnType.FULL})


def _backend_parts_serve(name: str, required: frozenset[AttnType], kv_format: KVFormat = NONE) -> bool:
    return all(
        required <= attention_backend_info(part).supported_types and kv_format.name in attention_backend_info(part).kv_formats
        for part in name.split(",")
    )


def _backend_requirements_met(name: str) -> bool:
    # flashinfer first across ALL parts: the sgl probe logs a "falls back to fi" warning,
    # which would mislead when the candidate is about to fail on flashinfer anyway.
    infos = [attention_backend_info(part) for part in name.split(",")]
    if any(i.requires_flashinfer for i in infos) and not _flashinfer_available():
        return False
    if any(i.requires_sgl_kernel for i in infos) and not _sgl_flash_attn_available():
        return False
    if any(i.requires_sm100 for i in infos) and not is_sm100_family():
        return False
    return True


def _resolve_auto_attention_backend(required: frozenset[AttnType], kv_format: KVFormat = NONE) -> str:
    """First candidate (in per-type priority order) whose arch condition holds,
    whose packages are installed, and whose every comma part serves ALL required
    types. Reproduces the historical hardware tree for FULL-only models:
    sm_100 -> trtllm, sm_90+sgl_kernel -> "fa,fi", flashinfer -> fi, else triton."""
    candidates: list[tuple[str, bool]] = []
    if AttnType.DSV4 in required:
        candidates.append(("dsv4_sparse", True))
    if AttnType.DSV41 in required:
        candidates.append(("dsv41_sparse", True))
    if required & {AttnType.MLA, AttnType.DSA}:
        candidates.append(("dsa", True))
    if AttnType.BSA in required:
        candidates.append(("m3_sparse", True))
    if AttnType.QSA in required:
        candidates.append(("qsa_sparse", True))
    if AttnType.SWA in required:
        candidates.append(("triton", True))
    if AttnType.FULL in required:
        candidates += [
            ("trtllm", is_sm100_family()),
            ("fa,fi", is_sm90_family()),
            ("fi", True),
            ("triton", True),
        ]
    for name, arch_ok in candidates:
        if not arch_ok:
            continue
        if not _backend_parts_serve(name, required, kv_format):
            continue
        if not _backend_requirements_met(name):
            continue
        return name
    raise RuntimeError(
        "No attention backend can serve attention types "
        f"{sorted(t.value for t in required)} with KV format {kv_format.name} on this machine."
    )


def _spec_runner():
    from freetoken.engine.spec_protocol import SPEC_RUNNER
    from freetoken.models.register import _load_attr

    return _load_attr(*SPEC_RUNNER.split(":"))


def _adjust_spec_config(config, override, windowed_kv: bool) -> None:
    """Resolve k and the method's own limits, then check what every speculative method needs of the target."""
    runner = _spec_runner()
    runner.adjust_config(config, override)
    override("spec_slot_states", runner.slot_states(config))
    if windowed_kv:
        raise ValueError(
            "speculative decoding does not support targets with sliding-window or DSV4 window-tier KV yet: "
            "their window frees would release slots a verify step still reads"
        )
    # at config time: the state pool that holds the handlers is built only after the weights load
    if unverified := [s.name for s in config.model_config.slot_states if s.verify is None]:
        raise ValueError(f"speculative decoding does not support per-request state {unverified} yet: it declares no verify handler")
    parts = [p.strip() for p in config.attention_backend.split(",")]
    graph = attention_backend_info(parts[-1]).uniform_extend_graph
    if graph == "host_plan" and len(parts) == 2 and attention_backend_info(parts[0]).uniform_extend_graph == "device":
        # verify steps run on the decode part; a prefill part that captures on device serves them better
        logger.info_rank0(f"speculative decoding: attention backend {config.attention_backend} -> {parts[0]}")
        override("attention_backend", parts[0])
    elif graph == "none":
        raise ValueError(
            f"speculative decoding needs a decode attention backend that captures multi-row graphs "
            f"(fa, triton or fi), got {config.attention_backend!r}"
        )


def _validate_kv_format(config, model_config) -> None:
    kv_format = getattr(config, "kv_format", NONE)
    if not kv_format.quantized:
        return
    pool_cls = resolve_pool_class(model_config)
    if kv_format.name not in pool_cls.kv_formats:
        raise ValueError(f"--kv-cache-dtype {kv_format.name}: {pool_cls.__name__} only stores {sorted(pool_cls.kv_formats)}")
    if config.dtype != torch.bfloat16:
        raise ValueError(f"--kv-cache-dtype {kv_format.name} needs --dtype bfloat16, got {config.dtype}")
    if config.tp_info.size != 1:
        raise ValueError(f"--kv-cache-dtype {kv_format.name} does not support tensor parallelism yet")


def _validate_attention_backend_choice(config, override, required: frozenset[AttnType]) -> None:
    """Config-time type x backend capability check for the resolved (or explicit)
    backend string: every comma part must serve every required type and have its
    packages/arch available. Replaces the per-model gates; in particular this is
    where a DSV4 or MLA checkpoint rejects a generic backend before weights load,
    and where a generic model rejects dsa/dsv4_sparse."""
    from freetoken.attention import validate_attn_backend
    from freetoken.kernel.backend import is_rocm

    # Name membership first (ArgumentTypeError listing the supported names): the CLI already
    # ran this, but the programmatic EngineConfig path reaches here unvalidated and would
    # otherwise die on a bare KeyError from the info lookup below.
    validate_attn_backend(config.attention_backend, allow_auto=False)

    model_config = config.model_config
    backend_parts = [p.strip() for p in config.attention_backend.split(",")]
    for part in backend_parts:
        info = attention_backend_info(part)
        missing = required - info.supported_types
        if missing:
            valid = [
                name
                for name in (
                    "fa", "fi", "trtllm", "triton", "dsa", "dsv4_sparse", "m3_sparse",
                    "qsa_sparse",
                )
                if required <= attention_backend_info(name).supported_types
            ]
            missing_names = "/".join(sorted(t.value for t in missing))
            raise ValueError(
                f"{getattr(model_config, 'model_type', 'model')} uses {missing_names} "
                f"attention, which backend {part!r} does not support; valid backends: "
                f"{', '.join(valid)} (or auto), got {config.attention_backend!r}."
            )
        kv_format = getattr(config, "kv_format", NONE)
        if kv_format.name not in info.kv_formats:
            raise ValueError(
                f"--kv-cache-dtype {kv_format.name}: backend {part!r} cannot read that format, "
                f"got {config.attention_backend!r}."
            )
        if AttnType.SWA in required and not info.consumes_attn_spec:
            # SWA models drive window/sinks/sm_scale through the per-call AttentionSpec;
            # a backend that drops it would attend with the wrong window silently.
            raise ValueError(
                f"backend {part!r} does not consume the per-call AttentionSpec that "
                f"SWA models require, got {config.attention_backend!r}."
            )

    # An explicitly-selected backend may require a package that isn't installed. Auto
    # never resolves to one of these when its package is missing, so this only fires for
    # explicit --attention-backend choices.
    for part in backend_parts:
        info = attention_backend_info(part)
        if info.requires_flashinfer and not _flashinfer_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only FlashInfer kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires flashinfer, which is "
                "not installed. Install it with `pip install 'freetoken[fi]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sgl_kernel and not _sgl_flash_attn_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only sgl_kernel kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires sgl_kernel, which is "
                "not installed. Install it with `pip install 'freetoken[sgl]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sm100 and not is_sm100_family():
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires a compute capability "
                "10.x GPU: flashinfer's trtllm-gen kernels ship sm_100a/103a cubins only. "
                "Use --attention-backend fi (or triton) instead."
            )

    if required & {AttnType.MLA, AttnType.DSA}:
        # Plain MLA/DSA runs on page_size 1; the kpool indexer layout needs 64.
        _kpool_ratio = max(
            (s.index_ratio for s in model_config.kv_cache_group_specs() if s.mla),
            default=1,
        )
        want_page = 64 if _kpool_ratio > 1 else 1
        if config.page_size != want_page:
            logger.warning_rank0(
                f"Page size {config.page_size} is auto-adjusted to {want_page} "
                f"for latent-KV attention."
            )
            override("page_size", want_page)

    for part in backend_parts:
        info = attention_backend_info(part)
        if info.page_sizes is not None and config.page_size not in info.page_sizes:
            override("page_size", info.page_sizes[-1])
            logger.warning_rank0(
                f"Page size is overridden to {info.page_sizes[-1]} for the {part} backend"
            )


def _dense_stage_layer_ids(config: EngineConfig) -> tuple[int, ...]:
    """Layer ids selected by FREETOKEN_DENSE_STAGE_LAYERS, or () when the opt-in is off."""
    spec = stage_spec_from_env()
    if spec is None:
        return ()
    model_config = config.model_config
    if model_config.is_moe:
        raise ValueError(
            f"FREETOKEN_DENSE_STAGE_LAYERS={spec} is for dense models; this is a MoE model, use "
            "--moe-strategy offload/hybrid for its experts"
        )
    if config.speculative_algorithm is not None:
        from freetoken.models.dense_swap import zipmp_swap_enabled
        if not (zipmp_swap_enabled() and int(getattr(config, "cuda_graph_max_bs", 0) or 0) == 0):
            raise ValueError(
                f"FREETOKEN_DENSE_STAGE_LAYERS={spec} cannot run with speculative decoding: the draft "
                "needs a CUDA graph of the target's decode step and staged layers move weights per forward"
            )
    return parse_stage_ids(spec, model_config.num_layers)


def _host_embedding_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the tables --embed-weights host keeps in pinned host RAM."""
    if config.embed_weights != "host":
        return frozenset()
    # a tied LM head reads its whole table every step, so that table stays on the GPU
    tied = {id(op.tied_embedding) for op in iter_ops(model) if isinstance(op, ParallelLMHead) and op.tied_embedding is not None}
    tables = {
        id(op.weight) for op in iter_ops(model) if type(op) is VocabParallelEmbedding and id(op) not in tied and not op.quant_method.online
    }
    keys = frozenset(key for key, t in model.state_dict().items() if id(t) in tables)
    if not keys and tied:
        raise ValueError(
            "--embed-weights host: this model's embedding table is tied to its LM head, which reads the whole table "
            "every step; serve it with --embed-weights gpu"
        )
    if not keys:
        raise ValueError(
            f"--embed-weights host: {type(model).__name__} has no plain embedding table to move (an --online-quant "
            "table stays on the GPU); serve it with --embed-weights gpu"
        )
    return keys


def _online_quant_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the bf16 weights an online quant method converts in finalize; they load to host RAM so the GPU holds one of them at a time."""
    if not config.online_quant:
        return frozenset()
    to_checkpoint = config.model_config.quant.name_map.to_checkpoint
    ops = [op for op in iter_ops(model) if getattr(op, "quant_method", None) is not None and op.quant_method.online]
    names = [name for op in ops for name in to_checkpoint(op.prefix)]
    missed = [p for p in config.online_quant_modules if not any(map(name_set((p,)), names))]
    if missed:
        example = to_checkpoint(next(op.prefix for op in iter_ops(model) if getattr(op, "prefix", "")))[0]
        raise ValueError(
            f"--online-quant-modules: no layer --online-quant {config.online_quant} converts matches {', '.join(missed)}; "
            f"give the checkpoint's module names, e.g. {example!r}"
        )
    if not ops:
        raise ValueError(
            f"--online-quant {config.online_quant}: {config.model_path} has no layer it converts; the checkpoint quantizes "
            "its Linear layers and tables, or they must stay as stored"
        )
    weights = {id(op.weight) for op in ops}
    return frozenset(key for key, t in model.state_dict().items() if id(t) in weights)


def _pinned_copy(key: str, t: torch.Tensor) -> torch.Tensor:
    from freetoken.kernel.pinned import alloc_pinned_tensor

    try:
        host = alloc_pinned_tensor(*t.shape, dtype=t.dtype)
    except RuntimeError as exc:
        raise PinFailed(
            f"cudaHostAlloc refused {t.nbytes / 2**20:.0f} MiB for {key} (--embed-weights host); "
            "free host RAM or serve with --embed-weights gpu"
        ) from exc
    host.copy_(t)
    return host


def _make_dummy_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
    swap_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    for key, param in model_state.items():
        # dense layer swap: generate staged weights on the host, never on the device
        target_device = torch.device("cpu") if key in swap_keys else device
        if param.dtype in fp8_dtypes:
            # torch.randn is not implemented for fp8; fill via a uint8 view with small
            # codes (avoid NaN/inf fp8 encodings). Lets dummy-weight startup work for
            # block-fp8 models (the dense fp8 linears are fp8 regardless of moe_strategy).
            t = torch.empty(param.shape, dtype=param.dtype, device=target_device)
            t.view(torch.uint8).random_(0, 16)
            state_dict[key] = t
        elif param.dtype.is_floating_point or param.dtype.is_complex:
            state_dict[key] = torch.randn(param.shape, dtype=param.dtype, device=target_device)
        elif param.dtype == torch.uint8 and key.endswith("weight_scale_inv"):
            # MXFP8 e8m0 exponent codes: 127 encodes scale 1.0; zeros would collapse
            # every scale to 2^-127 and zero the model. Scoped BY NAME: other uint8
            # buffers are packed payloads whose bytes mean something else entirely
            # (GGUF blocks embed fp16 scales -- 0x7F7F is fp16 NaN), so they
            # keep the benign all-zeros fill below.
            state_dict[key] = torch.full(param.shape, 127, dtype=param.dtype, device=target_device)
        else:
            state_dict[key] = torch.zeros(param.shape, dtype=param.dtype, device=target_device)
        if key in host_keys:
            state_dict[key] = _pinned_copy(key, state_dict[key])
        elif key in staged_keys:
            state_dict[key] = state_dict[key].cpu()
    return state_dict


class WeightLoadError(RuntimeError):
    """The checkpoint itself could not be read. Resource and config failures keep their own type."""


def _is_resource_failure(exc: Exception) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError, PinFailed)):
        return True
    # an anonymous mmap that does not fit raises ENOMEM, not MemoryError
    if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
        return True
    # torch has no type for a failed CPU allocation
    return isinstance(exc, RuntimeError) and "DefaultCPUAllocator" in str(exc)


@contextlib.contextmanager
def _weight_load_context():
    """Wrap a checkpoint read so the startup failure reason (log and /health) starts with WeightLoadError."""
    try:
        yield
    except Exception as exc:
        if _is_resource_failure(exc):
            raise
        raise WeightLoadError(f"{type(exc).__name__}: {exc}") from exc


def _materialize_loaded_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    device: torch.device,
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
    swap_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    staged_layer = None
    for key, weight in weights:
        expected = model_state.get(key)
        if expected is None:
            # NOTE: the quant scheme may declare no input_scale for a layer whose FTW still stores one
            if key.endswith(".input_scale"):
                continue
            state_dict[key] = weight.to(device=device)
        elif key in host_keys:
            state_dict[key] = _pinned_copy(key, weight.to(dtype=expected.dtype))
        elif key in staged_keys or key in swap_keys:
            # online-quant weights and dense layer-swap layers stay on the host; the swapper pins
            # the swap keys into one blob per layer after load_state_dict
            state_dict[key] = weight.to(device="cpu", dtype=expected.dtype)
            if key in swap_keys and device.type == "cuda":
                # A reader without cpu_keys support hands these over on the GPU and the transient
                # block stays cached after the host copy. Release it per staged layer so the late
                # 2.37 GiB lm_head still finds a contiguous run next to the resident layers.
                layer_id = layer_id_of_key(key)
                if layer_id != staged_layer:
                    staged_layer = layer_id
                    torch.cuda.empty_cache()
        else:
            state_dict[key] = weight.to(device=device, dtype=expected.dtype)
    return state_dict


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))
        _ensure_expandable_segments()  # before the first CUDA allocation below

        from freetoken.gpu_select import bind_assigned_gpu

        self.device = bind_assigned_gpu(config.tp_info.rank)
        _adjust_config(config)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.config = config  # retained for runtime cache rebuild (rebuild_runtime_cache)
        # KV pool family fixed at construction from the model config: its classmethods own the
        # page-token geometry and cost arithmetic the engine needs BEFORE the pool exists
        # (num_pages sizing, --moe-cache-auto); the instance owns rebuild/validation after.
        self._pool_cls = resolve_pool_class(config.model_config)
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        free_min, free_max = self._sync_get_memory()
        init_free_memory = free_max  # startup KV sizing keeps cross-rank MAX (unchanged)
        self._baseline_free = free_min  # rebuild baseline: cross-rank MIN, deterministic across ranks
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        # Opt-in dense layer swap (FREETOKEN_DENSE_STAGE_LAYERS) or ZipInfer auto-staging when a
        # dense BF16 model exceeds single-GPU VRAM (zero manual env vars required!).
        self._dense_stage_layer_ids = _dense_stage_layer_ids(config)
        self._dense_swapper = None
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        if not self._dense_stage_layer_ids and not config.model_config.is_moe:
            from freetoken.zip_config import dense_swap_zip_enabled, zipinfer_active

            if zipinfer_active() and dense_swap_zip_enabled():
                from freetoken.models.dense_swap import layer_id_of_key

                mstate_meta = self.model.state_dict()
                layer_bytes: dict[int, int] = {}
                non_layer_bytes = 0
                for k, t in mstate_meta.items():
                    lid = layer_id_of_key(k)
                    nb = int(t.numel() * t.element_size())
                    if lid is not None:
                        layer_bytes[lid] = layer_bytes.get(lid, 0) + nb
                    else:
                        non_layer_bytes += nb
                total_comp = int((sum(layer_bytes.values()) + non_layer_bytes) * 0.72)
                usable_budget = int(init_free_memory * config.memory_ratio)
                spec_reserve = 0
                if config.speculative_algorithm is not None:
                    sr = _spec_runner()
                    spec_reserve += sr.weight_bytes(config)
                    spec_fixed, _ = sr.budget(config)
                    spec_reserve += spec_fixed
                    if getattr(config, "spec_slot_states", ()):
                        n_slots = _linear_pool_num_slots(config)
                        for s in config.spec_slot_states:
                            el = (s.dtype or config.dtype).itemsize
                            spec_reserve += max(1, len(s.layer_ids)) * n_slots * math.prod(s.shape) * el
                # Leave room for KV cache (~2.2 GiB), double-buffered swap scratch (~1.1 GiB), runtime (~1.5 GiB),
                # plus speculative draft weights and runtime buffers (e.g. DFlash2 27B draft = 3.68 GiB + ring/window).
                target_resident = max(0, usable_budget - int(4.8 * (1 << 30)) - spec_reserve)
                if total_comp > target_resident and layer_bytes:
                    # Keep non-layer weights (lm_head/embed) + as many leading layers as fit in VRAM
                    acc = int(non_layer_bytes * 0.72)
                    staged: list[int] = []
                    for lid in sorted(layer_bytes.keys()):
                        l_comp = int(layer_bytes[lid] * 0.72)
                        if acc + l_comp <= target_resident:
                            acc += l_comp
                        else:
                            staged.append(lid)
                    if staged:
                        self._dense_stage_layer_ids = tuple(staged)
                        logger.info_rank0(
                            f"ZipInfer auto dense-swap: staging {len(staged)}/{len(layer_bytes)} trailing layers "
                            f"({staged[0]}..{staged[-1]}) in compressed pinned host RAM to fit {mem_GB(usable_budget)} VRAM budget"
                        )
        self._load_weights(config)
        if config.active_encoders:
            from freetoken.models.blocks import SupportsMultimodal

            if not isinstance(self.model, SupportsMultimodal):
                raise TypeError(
                    f"{type(self.model).__name__} has encoders registered but lacks the SupportsMultimodal hooks; "
                    "run with --text-model-only"
                )
            # before the residency snapshot, so streamed blocks are not charged as resident weights
            self.model.place_encoder_weights(config.mm.encoder_weights)
        # Unified ZipInfer auto-attach (ZERO manual env vars in ZIPINFER_MODE=auto; clean OFF in ZIPINFER_MODE=off)
        from freetoken.zip_config import dense_zip_enabled, model_zip_family, zipinfer_active

        zip_fam = model_zip_family(self.model, config) if zipinfer_active() else "off"
        if (
            zip_fam == "qwen4"
            and dense_zip_enabled("qwen4")
            and self.dtype == torch.bfloat16
            and int(config.model_config.hidden_size) in (2048, 2560)
        ):
            from freetoken.models.qwen4_exp.zip_mega_q38 import attach_q38_zip_mega

            attach_q38_zip_mega(self.model, config, self.device)
        elif zip_fam == "qwen36" and dense_zip_enabled("qwen36") and self.dtype == torch.bfloat16:
            from freetoken.models.qwen3_5_moe.zip_mega_q36 import attach_q36_zip_dense

            attach_q36_zip_dense(self.model, config, self.device)
        if zipinfer_active() and dense_zip_enabled("generic_dense"):
            from freetoken.kernel.zipmp import attach_resident_dense_zipfloat

            n_p, r_b, c_b = attach_resident_dense_zipfloat(self.model, self.device)
            if n_p > 0:
                logger.info_rank0(
                    f"ZipInfer OS-ZipFloat resident compression: {n_p} linears "
                    f"({r_b / 2**30:.2f} -> {c_b / 2**30:.2f} GiB, freed {(r_b - c_b) / 2**30:.2f} GiB VRAM!)"
                )
        # draft weights load after target ZipFloat compression (avoiding peak VRAM overlap with
        # target encoding / lm_head CertLOD spike) and before any pool is sized, so every
        # free-memory read below counts them
        self.spec: SpecRuntime | None = _spec_runner()(config, self) if config.speculative_algorithm is not None else None
        _lm_root = getattr(self.model, "language_model", self.model)
        self._lm_head_op = getattr(_lm_root, "lm_head", None)
        self._lm_head_certlod = getattr(self._lm_head_op, "_certlod_zf", None)
        if self._lm_head_certlod is not None:
            logger.info_rank0(
                f"ZipInfer CertLOD-ZipFloat LM-Head active: V={self._lm_head_certlod.V}, K={self._lm_head_certlod.K} "
                f"(P0 index={self._lm_head_certlod.index_bytes / 2**20:.1f} MiB, exact Top-1 greedy/MTP fast path!)"
            )
        post_weights_free = self._sync_get_memory()[0]
        self._weights_bytes = self._baseline_free - post_weights_free
        # Pool-budget baseline for the desktop cache sliders: free VRAM after the weights are
        # resident but before ANY runtime cache pool (MoE expert cache below, KV pages, GDN
        # state) is allocated. This is the stable "if all free VRAM went to one pool" budget —
        # unlike a query-time mem_get_info it doesn't drift with allocator caching, CUDA
        # graphs, or other processes. Cross-rank MIN, deterministic across ranks.
        self._post_weights_free = post_weights_free
        if self._dense_swapper is not None:
            scratch = self._dense_swapper.allocate_device(self.device)
            logger.info_rank0(
                f"Dense layer swap: one {scratch / 2**20:.0f} MiB GPU scratch buffer for "
                f"{len(self._dense_stage_layer_ids)} staged layers "
                f"(not counted in resident weights: {self._weights_bytes / 2**30:.2f} GiB)"
            )
        self.moe_offload_cache = None
        self.cpu_moe_executor = None
        self.vmm_pool = None
        self.vmm_controller = None
        # Host-side auxiliary stores (--embed-weights host tables, qwen4_exp's pinned PLE table): after the weights so a
        # load failure is not masked, before the MoE offload cache so the bank residency
        # planning sees the pin quota the table already spent.
        host_embeds = [
            op for op in iter_ops(self.model)
            if type(op) is VocabParallelEmbedding and not op.quant_method.online and not op.weight.is_cuda
        ]
        self._host_tables_bytes = sum(op.weight.nbytes for op in host_embeds)
        if host_embeds:
            logger.info_rank0(f"Embedding tables in pinned host RAM (--embed-weights host): {mem_GB(self._host_tables_bytes)}")
        if hasattr(self.model, "load_host_tables"):
            with _weight_load_context():
                self._host_tables_bytes += int(self.model.load_host_tables(config) or 0)
        if is_offload_moe_strategy(config.moe_strategy):
            self._init_offload_moe_cache(config)
        if hasattr(self.model, "prepare_for_runtime"):
            self.model.prepare_for_runtime()
        self.encoder_cache = None
        self.mm_processor = None
        if config.active_encoders:
            from freetoken.mm.encoder_cache import DEFAULT_HOST_LRU_BYTES, EncoderCache
            from freetoken.mm.processor import get_mm_processor

            self.mm_processor = get_mm_processor(config.model_path, config.mm)
            lru_bytes = DEFAULT_HOST_LRU_BYTES if config.mm.embed_cache_device == "cpu" else 0
            self.encoder_cache = EncoderCache(
                storage=config.mm.embed_cache_device,
                max_lru_bytes=lru_bytes,
            )
            logger.info_rank0(
                f"Multimodal enabled: {type(self.mm_processor).__name__}, encoders "
                f"{[e.kind for e in config.active_encoders]} on {config.mm.encoder_weights}, serving {sorted(config.served_modalities)}"
            )
            self._warmup_encoders()
        elif any(getattr(config.hf_config, key, None) is not None for key in ENCODER_SECTIONS):
            logger.info_rank0(
                "Multimodal disabled: --text-model-only"
                if config.mm.text_model_only
                else "Multimodal disabled: --mm-disable"
                if config.mm.disabled_encoders
                else "Multimodal disabled: no encoder registered for this architecture"
            )

        # ======================= KV cache initialization ========================
        new_free = self._sync_get_memory()[1]
        # The engine measures the budget and settles the sibling GDN state pool's bytes
        # off it; the KV pool family owns every geometry-specific formula behind the rest.
        if self.vmm_pool is not None:
            # In Unified VMM mode, virtual KV capacity is sized for full native context length
            # (bounded only by explicit override / Host RAM / GPU ZipIdx metadata) while physical
            # GPU KV slabs are dynamically pooled with MoE experts via UnifiedVMMPool (no static
            # KV-vs-MoE VRAM carve!). Configure host_zip backing BEFORE create_kv_pool so
            # _alloc_pools allocates Pinned Host backing directly with zero GPU spike.
            from freetoken.attention.gqa_zip_tiered import ZipMHAKVCache
            from freetoken.attention.qsa_zip_tiered import ZipQSAKVCache

            vmm_pages = int(getattr(self, "_vmm_target_pages", 0) or config.num_page_override or 0)
            if vmm_pages <= 1:
                vmm_pages = max(2, math.ceil(config.max_seq_len / max(1, config.page_size)))
            self.num_pages = vmm_pages
            if self._pool_cls is ZipQSAKVCache:
                ZipQSAKVCache._last_tier = "host_zip"
                ZipQSAKVCache._last_target_tokens = vmm_pages * config.page_size
            elif self._pool_cls is ZipMHAKVCache:
                ZipMHAKVCache._last_planned_tier = "host_zip"
                ZipMHAKVCache._last_planned_res_tokens = vmm_pages * config.page_size
            logger.info_rank0(
                f"UnifiedVMM virtual KV capacity: {self.num_pages} pages "
                f"({self.num_pages * config.page_size:,} tokens, model max_seq_len={config.max_seq_len:,})"
            )
        else:
            available_memory = _startup_kv_budget(config.memory_ratio, init_free_memory, new_free)
            available_memory -= state_pool_bytes(config)
            if self.spec is not None:
                # the pool solves pages from its own cost; hand it the share its pages get next to the draft's
                spec_fixed, draft_page = self._spec_budget(config)
                page_bytes, fixed_bytes = self._pool_cls.kv_cost(config)[:2]
                available_memory = fixed_bytes + (available_memory - spec_fixed - fixed_bytes) * page_bytes // (page_bytes + draft_page)
            self.num_pages = self._pool_cls.solve_num_pages(config, available_memory)
        self.ctx.kv_cache = self.kv_cache = create_kv_pool(
            config, self.num_pages, device=self.device, dtype=self.dtype
        )
        alloc_pages = getattr(self.kv_cache, "allocated_num_pages", None)
        if alloc_pages is not None:
            self.num_pages = int(alloc_pages)
        if self.vmm_pool is not None and hasattr(self.kv_cache, "attach_vmm_pool"):
            from freetoken.engine.unified_vmm_pool import UnifiedVMMController

            init_q = int(getattr(self, "_vmm_init_kv_quanta", 2))
            self.kv_cache.attach_vmm_pool(self.vmm_pool, initial_vram_quanta=init_q)
            self.vmm_controller = UnifiedVMMController(
                self.vmm_pool,
                self.moe_offload_cache,
                self.kv_cache,
                min_vram_quanta=init_q,
            )
            # Reclaim any extra unmapped slabs into MoE if KV needed fewer than reserved
            if self.moe_offload_cache is not None and self.vmm_pool.free_slabs > 0:
                self.moe_offload_cache.grow_slots_from_vmm()
        num_tokens = self.num_pages * config.page_size

        # ======================= Linear (GatedDeltaNet) state initialization ========================
        linear_group = config.model_config.linear_attention_group()
        if linear_group is not None:
            from freetoken.kvcache.linear_state_pool import LinearStatePool

            self.linear_state_pool = LinearStatePool(
                group=linear_group,
                num_slots=_linear_pool_num_slots(config),
                dtype=self.dtype,
                device=self.device,
                tp_size=config.tp_info.size,
                slot_states=config.slot_states,
            )
            self.ctx.linear_state_pool = self.linear_state_pool
            # Optional ZipL2 hardware L2 persistence window (FREETOKEN_ZIP_L2_PERSIST=1):
            # pins hot GDN recurrent states against cold MoE/layer-swap streaming (Tier-0 0-bit exact).
            try:
                from freetoken.kernel.zip_l2 import attach_gdn_l2_persistence, zip_l2_persist_enabled

                if zip_l2_persist_enabled():
                    l2_info = attach_gdn_l2_persistence(self.linear_state_pool, self.stream)
                    if l2_info.get("active"):
                        logger.info_rank0(
                            f"ZipL2 hardware L2 prefix window configured on GDN states: "
                            f"{l2_info['pinned_mib']:.1f} / {l2_info['tensor_mib']:.1f} MiB "
                            f"({l2_info['window_coverage_pct']:.2f}% prefix in {l2_info['l2_mib']:.0f} MiB L2, "
                            f"config_hit_ratio={l2_info['config_hit_ratio']:.2f}, missProp=NORMAL)"
                        )
            except Exception as _l2_exc:
                logger.debug_rank0(f"ZipL2 persistence skipped: {_l2_exc}")
        else:
            self.linear_state_pool = None

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        # Pools routed by the shared table but deriving reads through their own mappings (DSV4)
        # re-point here (and again on any table realloc). The graph-input snapshot that reads
        # through them belongs to the attention backend, built later in init_capture_graph.
        self.kv_cache.attach_page_table(self.page_table)

        # ======================= Attention backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        self.linear_backend = LinearAttnBackend(self.device, self.linear_state_pool) if self.linear_state_pool is not None else None

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        # padded rows replay this request, so it carries one token per decode row
        self.dummy_req = Req(
            input_ids=torch.zeros(config.decode_rows_per_req, dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # padded/dummy rows index the GDN padding slot (0) so gather/scatter hits scratch.
        # Naive GDN keys state by table_idx, where slot 0 is a live request and the dummy's own row is the scratch.
        if self.linear_state_pool is not None and config.cache_type == "hybrid_radix":
            self.dummy_req.linear_slot_idx = self.linear_state_pool.padding_slot
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page

        # ======================= Verify state initialization ========================
        if config.decode_rows_per_req > 1 and self.linear_state_pool is not None:
            self.linear_state_pool.attach_verify_scratch(config.max_running_req, config.decode_rows_per_req)
        if self.spec is not None:
            self.spec.attach(self)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        # Research: profile-guided MoE hot set (FREETOKEN_MOE_PIN_PROFILE). The maps are
        # configured before capture (its per-step usage restore is captured into the
        # decode graph) and the rows are placed after it, since capture resets the slot
        # map with its dummy forwards.
        pin_profile = os.environ.get("FREETOKEN_MOE_PIN_PROFILE")
        if pin_profile and self.moe_offload_cache is not None:
            self.moe_offload_cache.configure_pins(
                pin_profile, int(os.environ.get("FREETOKEN_MOE_PIN_ROWS", "0"))
            )
        self.graph_runner = self._make_graph_runner(config.cuda_graph_bs, init_free_memory, aligned_max_seq_len)
        if config.attention_backend.split(",")[0] == "triton":
            # Prefill runs on the first comma part; warm its autotune cache.
            self._warmup_prefill()
        if pin_profile and self.moe_offload_cache is not None:
            self.moe_offload_cache.place_pins()

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weights(self, config: EngineConfig) -> None:
        if config.active_encoders and not config.use_dummy_weight and ftw_lacks_vision(config.model_path):
            raise ValueError(
                f"{config.model_path} holds no vision encoder tensors: it was converted by a build before this "
                "family served images. Reconvert it with `ft checkpoint`, add the encoder in place with "
                "scripts/ftw_hotfix.py (docs/ftw-hotfix.md), or start with --text-model-only"
            )
        resident = [layer for layer in iter_moe_layers(self.model) if not isinstance(layer, OffloadMoELayer)]
        if resident and not config.use_dummy_weight and is_ftw_checkpoint(config.model_path) and not ftw_tensor_names(config.model_path, "experts_bank"):
            raise ValueError(f"{config.model_path} keeps its routed experts as dense weights (an older `ft checkpoint --moe-backend fused`); reconvert it with `ft checkpoint`")
        host_keys = _host_embedding_keys(self.model, config)
        staged_keys = _online_quant_keys(self.model, config)
        swap_keys = staged_layer_keys(self.model.state_dict(), self._dense_stage_layer_ids)
        stream_zf_keys: frozenset[str] = frozenset()
        from freetoken.zip_config import dense_stream_load_enabled

        _explicit_stream = os.environ.get("FREETOKEN_ZIPMP_STREAM_LOAD", "").strip().lower() in {"1", "true", "yes", "on"}
        _auto_stream = (
            not config.model_config.is_moe
            and dense_stream_load_enabled()
            and bool(self._dense_stage_layer_ids)
        )
        if _explicit_stream or _auto_stream:
            _mm_prefixes = (
                "visual.", "vision_tower.", "vision_model.", "audio_tower.",
                "audio_model.", "aligner.", "merger.", "mm_projector.", "multi_modal_projector.",
            )
            mstate = self.model.state_dict()
            # Embedding tables (VocabParallelEmbedding) are NOT patched by attach_resident_dense_zipfloat;
            # never stage them into unpinned CPU RAM or CUDA indexing (cudaHostGetDevicePointer) will crash!
            embed_ids = {
                id(op.weight)
                for op in iter_ops(self.model)
                if type(op) is VocabParallelEmbedding and getattr(op, "weight", None) is not None
            }
            embed_keys = frozenset(k for k, t in mstate.items() if id(t) in embed_ids)
            stream_zf_keys = frozenset(
                k for k, t in mstate.items()
                if k not in host_keys
                and k not in swap_keys
                and k not in staged_keys
                and k not in embed_keys
                and not k.startswith(_mm_prefixes)
                and t.dtype == torch.bfloat16
                and t.ndim == 2
                and t.shape[0] >= 512
                and t.shape[1] >= 512
                and (t.shape[1] % 128 == 0)
            )
            if stream_zf_keys:
                staged_keys = staged_keys | stream_zf_keys
                logger.info_rank0(
                    f"ZipInfer streaming compressed residency: staging {len(stream_zf_keys)} resident BF16 linears on CPU for zero-peak ZipFloat load"
                )
        if config.online_quant:
            logger.info_rank0(f"--online-quant {config.online_quant}: converting {len(staged_keys)} weights at load")
        with _weight_load_context():
            self.model.load_state_dict(self._load_weight_state_dict(config, host_keys, staged_keys, swap_keys))
        if config.speculative_algorithm is not None:
            _spec_runner().prepare_target(config, self.model)
        finalize_quant(self.model)
        if self._dense_stage_layer_ids:
            with _weight_load_context():
                self._dense_swapper = attach_dense_swap(self.model, self._dense_stage_layer_ids)
            # The copies are per-forward host work: a captured decode graph would replay the
            # weights copied at capture time. Requirement: no graph while any layer is staged.
            object.__setattr__(config, "cuda_graph_bs", [])
            object.__setattr__(config, "cuda_graph_max_bs", 0)
            logger.info_rank0(
                "Dense layer swap: layers "
                f"{list(self._dense_stage_layer_ids)} stay in pinned host RAM "
                f"({self._dense_swapper.staged_bytes / 2**30:.2f} GiB); CUDA graphs disabled"
            )
        if resident:
            self._load_resident_experts(config, resident)
        if self._dense_swapper is not None:
            torch.cuda.empty_cache()

    def _load_weight_state_dict(
        self,
        config: EngineConfig,
        host_keys: frozenset[str],
        staged_keys: frozenset[str],
        swap_keys: frozenset[str] = frozenset(),
    ) -> Dict[str, torch.Tensor]:
        model_state = self.model.state_dict()
        if config.use_dummy_weight:
            return _make_dummy_weight_state_dict(
                model_state, device=self.device, host_keys=host_keys, staged_keys=staged_keys, swap_keys=swap_keys
            )
        # _materialize casts each loaded tensor to its model-param dtype (model_state), so
        # models declaring per-tensor dtypes (e.g. DSV4's mixed fp8/fp32/bf16) are preserved;
        # MoE models exclude routed experts (they load as expert banks, not dense weights).
        return _materialize_loaded_weight_state_dict(
            model_state,
            load_weight(
                config.model_path,
                self.device,
                include_moe_experts=not getattr(config.model_config, "is_moe", False),
                include_vision=bool(config.active_encoders),
                # host-resident tables and staged layers read on the CPU: no transient VRAM while
                # the resident layers already fill the card
                cpu_keys=host_keys | swap_keys | staged_keys,
            ),
            device=self.device,
            host_keys=host_keys,
            staged_keys=staged_keys,
            swap_keys=swap_keys,
        )

    def _load_resident_experts(self, config: EngineConfig, layers) -> None:
        with _weight_load_context():
            banks = load_expert_banks(
                config.model_path,
                config.model_config,
                method=layers[0].quant_method,
                device=self.device,
                dummy=config.use_dummy_weight,
                parallel={"serial": False, "parallel": True}.get(config.expert_load, None),
                resident=True,
                layer_methods=[layer.quant_method for layer in sorted(layers, key=lambda layer: layer.layer_id)],
            )
        attach_resident_banks(layers, banks)

    @torch.inference_mode()
    def _warmup_encoders(self) -> None:
        for item in self.mm_processor.dummy_items(self.dtype, self.device):
            if item.modality in self.config.served_modalities:
                self.model.encode(item)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _run_mm_encoder(self, batch: Batch) -> None:
        """Encode the chunk's cache-miss items and gather its embedding rows into batch.mm_embeds, right before the LM forward."""
        cache = self.encoder_cache
        jobs = batch.mm_encoder_jobs or ()
        # a job whose rows are not gathered this chunk would be encoded and freed unread
        planned = {row[1] for row in batch.mm_gather_plan}
        orphans = [item.hash for item in jobs if item.hash not in planned]
        assert not orphans, f"encoder jobs without gather rows: {orphans}"
        from freetoken.zip_config import zipinfer_deterministic

        def _validate_emb_rows(it, emb_t: torch.Tensor) -> None:
            if it.offsets and int(emb_t.shape[0]) != int(it.num_tokens):
                raise RuntimeError(
                    f"encoder row mismatch for item {it.hash}: "
                    f"got {int(emb_t.shape[0])}, expected {int(it.num_tokens)}"
                )

        allow_batch = (not zipinfer_deterministic()) and hasattr(self.model, "encode_batch")
        to_encode_images = []
        try:
            for item in jobs:
                if cache.has(item.hash):
                    item.feature = None
                    item.precomputed_embeddings = None
                    continue
                if item.precomputed_embeddings is not None:
                    emb = item.precomputed_embeddings.to(self.device, non_blocking=True)
                    _validate_emb_rows(item, emb)
                    cache.put(item.hash, emb)
                    item.feature = None
                    item.precomputed_embeddings = None
                elif item.modality == "image" and allow_batch:
                    to_encode_images.append(item)
                else:
                    emb = self.model.encode(item)
                    _validate_emb_rows(item, emb)
                    cache.put(item.hash, emb)
                    item.feature = None
                    item.precomputed_embeddings = None
            if to_encode_images:
                # Deduplicate identical image hashes within the same chunk before batch encoding.
                uniq_items = []
                seen_hashes: set[int] = set()
                for it in to_encode_images:
                    if it.hash not in seen_hashes and not cache.has(it.hash):
                        seen_hashes.add(it.hash)
                        uniq_items.append(it)
                if len(uniq_items) > 1:
                    embs = self.model.encode_batch(uniq_items)
                    if len(embs) != len(uniq_items):
                        raise RuntimeError(
                            f"encode_batch returned {len(embs)} embeddings for {len(uniq_items)} items"
                        )
                    for it, emb in zip(uniq_items, embs):
                        _validate_emb_rows(it, emb)
                        cache.put(it.hash, emb)
                elif len(uniq_items) == 1:
                    emb0 = self.model.encode(uniq_items[0])
                    _validate_emb_rows(uniq_items[0], emb0)
                    cache.put(uniq_items[0].hash, emb0)
                for it in to_encode_images:
                    it.feature = None
                    it.precomputed_embeddings = None
            parts = []
            for uid, item_hash, lo, hi, _, _ in batch.mm_gather_plan:
                parts.append(cache.get_slice(item_hash, lo, hi, self.device))
                cache.consume(item_hash, uid, hi - lo)
            if parts:
                batch.mm_embeds = torch.cat([p.to(self.dtype) for p in parts], dim=0)
        except Exception:
            by_uid: dict[int, list[int]] = {}
            for uid, item_hash, _, _, _, _ in batch.mm_gather_plan:
                by_uid.setdefault(uid, []).append(item_hash)
            for uid, hashes in by_uid.items():
                cache.release(uid, hashes)
            raise

    def _resolve_auto_moe_cache_size(self, config: EngineConfig, banks, method=None, max_slots=None) -> tuple[int, int, bool]:
        """Resolve --moe-cache-auto into (moe_cache_size, num_pages, prefill_overlap).

        Pure glue over the Phase-1 budget policy; isolated here so it is unit-testable
        without a GPU. Reused by the Phase-2 runtime rebuild.
        """
        from freetoken.engine.cache_budget import expert_bytes_per_slot, resolve_moe_cache_auto

        cache_per_page, fixed_cache_size, page_tokens, min_reserve = self._pool_cls.kv_cost(config)
        # Under Unified CUDA VMM, KV pools start in host_zip backing + 2 initial VMM quanta and
        # dynamically borrow physical 2 MiB slabs from MoE as context grows — never reserve full
        # static vram_zip pages against the startup MoE+KV arithmetic budget!
        from freetoken.zip_config import unified_vmm_enabled
        if unified_vmm_enabled() and self._pool_cls.__name__ in ("ZipQSAKVCache", "ZipMHAKVCache"):
            if self._pool_cls.__name__ == "ZipQSAKVCache":
                from freetoken.attention.qsa_zip_tiered import ZIPIDX_STRIDE, _ROPE_POS_BYTES
                n_qsa_l = sum(s.num_layers for s in config.model_config.kv_cache_group_specs() if not s.is_swa)
                cache_per_page = n_qsa_l * ZIPIDX_STRIDE + (
                    _ROPE_POS_BYTES * page_tokens if config.model_config.model_is_mrope else 0
                )
                fixed_cache_size = max(fixed_cache_size, n_qsa_l * 4 * (2 << 20) + (32 << 20))
            else:
                specs = [s for s in config.model_config.kv_cache_group_specs() if not s.is_swa and s.num_layers > 0]
                n_gqa_l = sum(s.num_layers for s in specs)
                nkv = int(getattr(config.model_config, "num_kv_heads", 2) or 2)
                head_scale = max(1, nkv // 2)
                cache_per_page = n_gqa_l * 272 * head_scale * page_tokens
                fixed_cache_size = max(fixed_cache_size, n_gqa_l * 4 * (2 << 20) + (48 << 20) * head_scale)
        fixed_cache_size += state_pool_bytes(config)  # sibling GDN state pool, engine-summed
        spec_fixed, draft_page = self._spec_budget(config)
        fixed_cache_size += spec_fixed
        cache_per_page += draft_page
        # The compressed-H2D opt-in adds decode staging + graph nodes on top of the
        # documented footprint. Reserve that VRAM in the plan, or the launch-batch
        # activation tail (e.g. GDN's 34 MiB) OOMs on a card filled to the ratio.
        if os.getenv("FREETOKEN_ZIPFLOAT_H2D", "").strip().lower() in {"1", "true", "yes", "on"}:
            reserve = int(os.getenv("FREETOKEN_ZIPFLOAT_RESERVE_MB", "96")) << 20
            fixed_cache_size += reserve
            logger.info_rank0(
                f"ZipFloat H2D: reserving {reserve / 2**20:.0f} MiB of the cache budget for "
                f"compressed-H2D staging"
            )
        num_experts = config.model_config.num_experts
        total_experts = config.model_config.num_moe_layers * num_experts
        size, pages, ov = resolve_moe_cache_auto(
            baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes,
            memory_ratio=config.memory_ratio,
            cache_per_page=cache_per_page,
            fixed_cache_size=fixed_cache_size,
            per_expert_bytes=expert_bytes_per_slot(banks.sources),
            num_experts=num_experts,
            total_experts=total_experts,
            prefill_overlap=config.moe_prefill_overlap,
            kv_reserve_tokens=max(config.kv_reserve_tokens, min_reserve),
            page_size=page_tokens,
            max_slots=max_slots if max_slots is not None or method is None else method.slot_limit(),
        )
        if hasattr(self._pool_cls, "clamp_num_pages"):
            pages = self._pool_cls.clamp_num_pages(
                pages,
                tier=getattr(self._pool_cls, "_last_tier", "vram_zip"),
                target_tokens=int(getattr(self._pool_cls, "_last_target_tokens", 0) or 0),
                page_size=page_tokens,
            )
        return size, pages, ov

    def _init_offload_moe_cache(self, config: EngineConfig) -> OffloadMoeCache:
        from freetoken.moe.expert_banks import is_mixed

        method = shared_offload_method(self.model)
        num_moe_layers = config.model_config.num_moe_layers
        # experts of several formats: one method per MoE layer, one slot pool per format
        layer_methods = offload_layer_methods(self.model)
        if not is_mixed(layer_methods):
            layer_methods = None
        elif config.moe_strategy == "cpu" or config.moe_cpu_layers:
            raise ValueError(
                "this model's experts come in several formats, which are served from per-format GPU slot pools; "
                "they do not combine with --moe-strategy cpu or --moe-cpu-layers (use offload or hybrid)"
            )
        # Fast path: an FTW checkpoint loads its repacked banks directly.
        # Slow path: load_expert_banks auto-picks parallel vs serial baseline by
        # expert-tensor granularity. Both pin-after-fill.
        # --expert-load: serial/parallel force the read; auto (None) lets load_expert_banks
        # pick (parallel for scattered experts, with a low-RAM fallback to serial).
        expert_parallel = {"serial": False, "parallel": True}.get(config.expert_load, None)
        check_locked_fetch_config(config)
        # --moe-cpu-layers auto without a manual pin budget: load unpinned, then pin layers until the driver refuses (settle_banks)
        # a model the CPU executor cannot serve takes the estimate path, which rejects it before the load when layers must lock
        probe = pin_probe_enabled(config, mixed_formats=layer_methods is not None) and _cpu_moe_executor_viable(config.model_config)
        if probe:
            from freetoken.moe.host_banks import HostResidency

            requested_residency = [HostResidency.DEFERRED.value] * num_moe_layers
            cpu_layer_ids, decode_target, split_residency = frozenset(), None, False
        else:
            reserved = self._host_tables_bytes + staging_reserve(config, lambda: _bank_bytes(config, method, layer_methods))
            cpu_layer_ids = _resolve_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
            _check_pin_budget(config, reserved=reserved, method=method, layer_methods=layer_methods)
            decode_target, split_residency = self._residency_split(config, cpu_layer_ids, method, capped=_pin_budget_bytes(reserved) is not None)
            requested_residency = None
            if split_residency:
                from freetoken.moe.host_banks import HostResidency

                requested_residency = [
                    HostResidency.LOCKED.value if i in cpu_layer_ids
                    else HostResidency.PINNED.value
                    for i in range(config.model_config.num_moe_layers)
                ]
        # read before the expert load, so a bad profile fails in seconds
        expert_counts = resolve_profile(
            config.moe_cache_split, config.model_path,
            config.model_config.num_moe_layers, config.model_config.num_experts,
        )
        zip_bf16_blob_active = False
        zip_bf16_raw_cpu = None
        is_bf16_moe = (method is not None and method.kind is QuantKind.NONE and layer_methods is None)
        if is_bf16_moe:
            from freetoken.moe.zip_bf16_moe_q38 import (
                build_or_load_zip_bf16_banks_direct,
                is_zip_bf16_moe_compatible,
                zip_bf16_moe_enabled,
            )
            if zip_bf16_moe_enabled() and is_zip_bf16_moe_compatible(
                config.model_path,
                config.model_config.hidden_size,
                config.model_config.moe_intermediate_size,
            ):
                # P2-A3: Unified ZipFloat-Primary BF16 MoE — BOTH GPU & CPU AVX2 read the exact same
                # pinned 2-blob banks (0 double weights, 0 disk mmap page faults, +40% GPU slots!)
                banks, zip_bf16_raw_cpu = build_or_load_zip_bf16_banks_direct(
                    config.model_path,
                    num_moe_layers,
                    config.model_config.num_experts,
                    self.device,
                    keep_raw_for_cpu=False,
                    hidden_size=config.model_config.hidden_size,
                    inter_size=config.model_config.moe_intermediate_size,
                )
                probed, staging = frozenset(), None
                zip_bf16_blob_active = True
        if not zip_bf16_blob_active:
            try:
                with _weight_load_context():
                    banks = load_expert_banks(
                        config.model_path,
                        config.model_config,
                        method=method,
                        device=self.device,
                        dummy=config.use_dummy_weight,
                        parallel=expert_parallel,
                        layer_residency=requested_residency,
                        layer_methods=layer_methods,
                    )
            except PinFailed as exc:
                raise RuntimeError(f"{exc}; {_pin_hint(self._host_tables_bytes)}") from exc
            banks, probed, staging = settle_banks(config, banks, probe=probe, has_locked=split_residency)
        if probe:
            cpu_layer_ids = probed
            decode_target, split_residency = self._residency_split(config, cpu_layer_ids, method, capped=True)
        from freetoken.engine.cache_budget import expert_bytes_per_slot, layer_slot_bytes

        self._moe_layer_slot_bytes = layer_slot_bytes(banks.sources)
        # hybrid: locked layers keep GPU slots of their own pools and fetch part of their misses through the pinned staging (moe/locked_fetch.py)
        locked_fetch = staging is not None
        layer_tags = locked_pool_tags(banks.layer_tags, cpu_layer_ids, num_moe_layers) if locked_fetch else banks.layer_tags
        self._moe_pool_groups = group_layers(config.moe_cache_scope, bank_layouts(banks.sources, layer_tags), self._moe_layer_slot_bytes)
        if locked_fetch:
            # a locked refill costs a staged copy: place the locked pools after the pinned ones, which hold the prefill staging when they are big enough
            self._moe_pool_groups.sort(key=lambda layers: layers[0] in cpu_layer_ids)
        if len(self._moe_pool_groups) > 1 and cpu_layer_ids and not locked_fetch:
            raise ValueError(
                "several MoE slot pools (--moe-cache-scope per-layer, or experts in several quant formats) need every MoE "
                "layer to decode from the GPU slot cache; they combine with --moe-cpu-layers only for locked layers under "
                "--moe-strategy hybrid unless --moe-locked-fetch is 0"
            )
        self._moe_expert_counts = expert_counts if len(self._moe_pool_groups) > 1 else None
        if len(self._moe_pool_groups) == 1 and config.moe_cache_split != "equal":
            logger.warning_rank0(
                f"--moe-cache-split {config.moe_cache_split} is ignored: all MoE layers share one slot pool "
                f"(--moe-cache-scope per-layer gives each layer its own)"
            )
        self._moe_slot_limit = _slot_limit(layer_methods) if layer_methods is not None else (method.slot_limit() if method is not None else None)
        # with GPU decode, a pool below num_experts slots bounds the batch; the startup split keeps room for one request's decode step
        pools = self._moe_pools(config.decode_rows_per_req if decode_target == "gpu" else 1)
        size_cap = sum(p.max_num_slots for p in pools)
        explicit_num_page_override = config.num_page_override
        auto_sized_moe = bool(config.moe_cache_auto)
        if config.moe_cache_auto:
            size, pages, overlap = self._resolve_auto_moe_cache_size(config, banks, method, max_slots=size_cap)
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            if config.num_page_override is None:
                # Honor the plan's KV half too: MoE slots and KV pages were solved
                # against ONE budget (ratio x baseline - weights), so both must come
                # from it. Re-solving pages later from a fresh free-memory reading
                # double-counts everything allocated since the weights measurement
                # (this expert cache, the CPU-executor GPU buffers, allocator
                # slack) and goes negative whenever the expert fill is exact --
                # a greedy fill leaves no headroom for the measurement delta.
                object.__setattr__(config, "num_page_override", pages)
            logger.info_rank0(
                f"--moe-cache-auto resolved moe_cache_size={size} "
                f"num_pages={pages} (prefill_overlap={overlap})"
            )
        elif config.moe_cache_mem is not None:
            per_slot = expert_bytes_per_slot(banks.sources)
            size = min(config.moe_cache_mem // per_slot, size_cap)
            # per_slot is a mean over layers, so with pools of different slot sizes the split can exceed the budget: shrink until it fits
            while size > 0 and self._moe_pool_bytes(split_slots(size, pools, self._moe_expert_counts)) > config.moe_cache_mem:
                size -= 1
            overlap = config.moe_prefill_overlap and size >= 2 * config.model_config.num_experts
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            logger.info_rank0(
                f"--moe-cache-mem {mem_GB(config.moe_cache_mem)} resolved moe_cache_size={size} "
                f"({per_slot / 2**20:.2f} MiB per slot, prefill_overlap={overlap})"
            )
        _require_offload_cache_size(config.moe_cache_size, config.model_config.num_experts)
        pool_sizes = split_slots(config.moe_cache_size, pools, self._moe_expert_counts)
        if len(pools) > 1:
            logger.info_rank0(
                f"MoE slot pools: {config.moe_cache_scope}, {len(pools)} pools of {min(pool_sizes)}-{max(pool_sizes)} "
                f"slots ({config.moe_cache_split})"
            )
            if decode_target == "gpu":
                _clamp_decode_batch_to_pools(config, pool_sizes)
        layout = layer_layouts = max_slots = None
        if layer_methods is not None:
            _check_layer_formats(banks, layer_methods)
            layer_layouts = None if zip_bf16_blob_active else [m.layout() for m in layer_methods]
            max_slots = self._moe_slot_limit
        elif method is not None:
            if banks.layer_formats is not None:
                raise ValueError(
                    f"expert banks hold experts of several formats ({sorted(set(banks.layer_formats))}) but the model "
                    f"binds {method.kind} / {method.kernel.name} on every MoE layer; reconvert the checkpoint"
                )
            if banks.kind is not None and (banks.kind, banks.kernel) != (method.kind, method.kernel.name):
                raise ValueError(
                    f"expert banks were packed for {banks.kind} / {banks.kernel} but the model "
                    f"binds {method.kind} / {method.kernel.name}; reconvert or select that kernel"
                )
            # GGUF layers and ZipFloat-Primary BF16 2-blob banks read their exact row layout off banks.sources
            layout = None if (method.kind is QuantKind.GGUF or zip_bf16_blob_active) else method.layout()
            max_slots = method.slot_limit()
        from freetoken.zip_config import moe_prefill_hit_d2d_enabled, unified_vmm_enabled

        vmm_pool_arg = None
        min_moe_slots_arg = 0
        if (
            unified_vmm_enabled()
            and self.device.type == "cuda"
            and len(pool_sizes) == 1
            and config.moe_cache_scope == "unified"
            and layer_methods is None
        ):
            from freetoken.attention.gqa_zip_tiered import ZipMHAKVCache
            from freetoken.attention.qsa_zip_tiered import ZipQSAKVCache
            from freetoken.engine.unified_vmm_pool import UnifiedVMMPool, vmm_granularity, vmm_supported

            dev_idx = int(self.device.index if self.device.index is not None else torch.cuda.current_device())
            is_vmm_kv = self._pool_cls in (ZipQSAKVCache, ZipMHAKVCache)
            planned_kv_tier = (
                getattr(ZipQSAKVCache, "_last_tier", "vram_zip")
                if self._pool_cls is ZipQSAKVCache
                else getattr(ZipMHAKVCache, "_last_planned_tier", "vram_zip")
            )
            if is_vmm_kv and planned_kv_tier != "raw_host" and vmm_supported(dev_idx):
                try:
                    slab_b = vmm_granularity(dev_idx)
                    # Determine exact per-slot row bytes for each MoE bank (from layer 0 bank_sources)
                    row_bytes_list: list[int] = []
                    for _bname, _bsrc in banks.sources.items():
                        if isinstance(_bsrc, (list, tuple)) and len(_bsrc) > 0:
                            t0 = _bsrc[0]
                            if isinstance(t0, torch.Tensor) and t0.ndim >= 1 and t0.shape[0] > 0:
                                row_bytes_list.append(int(t0.nbytes // int(t0.shape[0])))
                    kv_specs = [s for s in config.model_config.kv_cache_group_specs() if not s.is_swa and s.num_layers > 0]
                    n_kv_layers = sum(s.num_layers for s in kv_specs)
                    init_kv_quanta = 2
                    kv_init_slabs = init_kv_quanta * 2 * n_kv_layers
                    if self._pool_cls is ZipMHAKVCache:
                        # Reserve initial VMM overflow slabs (~32 MiB = 16 slabs) for fixed-VA _shared_ov_buf
                        kv_init_slabs += 16

                    def _slots_slabs(n_s: int) -> int:
                        return sum(max(1, math.ceil(n_s * rb / slab_b)) for rb in row_bytes_list if rb > 0)

                    num_e = int(config.model_config.num_experts)
                    tot_e = int(config.model_config.num_moe_layers) * num_e
                    min_floor_req = 2 * num_e if config.moe_prefill_overlap else num_e
                    min_vmm_vram_bytes = (_slots_slabs(min_floor_req) + kv_init_slabs) * slab_b

                    # Resolve virtual KV capacity targeting full native model context length
                    # (bounded only by explicit --num-pages/--num-tokens, Host RAM, & GPU ZipIdx/page_table).
                    avail_host_bytes = _available_host_ram_bytes()
                    pin_cap = _pin_budget_bytes(self._host_tables_bytes)
                    if pin_cap is not None:
                        avail_host_bytes = min(avail_host_bytes, pin_cap)
                    n_draft_kv_layers = 0
                    if self.spec is not None and getattr(self.spec, "proposer", None) is not None:
                        draft_m = getattr(self.spec.proposer, "draft", None)
                        if draft_m is not None and hasattr(draft_m, "draft_config"):
                            from freetoken.spec.mtp.proposer import with_resident_moe

                            try:
                                dspecs = draft_m.draft_config(with_resident_moe(config.model_config)).kv_cache_group_specs()
                                n_draft_kv_layers = sum(s.num_layers for s in dspecs if not s.is_swa)
                            except Exception:
                                n_draft_kv_layers = 1

                    # Keep full (1 - memory_ratio) activation/prefill/graph headroom + post-init pools
                    # (ZipIdx, mRoPE, page_table, GDN state, draft KV) outside UnifiedVMMPool without double-counting!
                    runtime_headroom = max(int((1.0 - float(config.memory_ratio)) * self._baseline_free), 1024 << 20)
                    # Offload 0T (decode_target=="gpu") captures secondary M3-c Ping-Pong CUDA graphs
                    # (pingpong_bs=[4,8], ~40-60 MiB graph nodes); reserve +128 MiB so 80B multi-seq
                    # B=8 prefill stays OOM-free on 24 GiB GPUs.
                    graph_extra = (128 << 20) if decode_target == "gpu" else 0
                    base_fixed_post = state_pool_bytes(config) + (96 << 20) + graph_extra
                    sf, dp = self._spec_budget(config) if self.spec is not None else (0, 0)
                    base_fixed_post += sf
                    torch.cuda.empty_cache()
                    free_drv_now = int(torch.cuda.mem_get_info(self.device)[0])
                    vram_avail_for_pool_and_meta = max(0, free_drv_now - base_fixed_post - runtime_headroom)
                    vmm_target_pages = _plan_vmm_virtual_kv_pages(
                        max_seq_len=int(config.max_seq_len),
                        page_size=int(config.page_size),
                        explicit_num_pages=explicit_num_page_override,
                        is_qsa=(self._pool_cls is ZipQSAKVCache),
                        n_kv_layers=n_kv_layers,
                        n_draft_kv_layers=n_draft_kv_layers,
                        num_kv_heads=int(getattr(config.model_config, "num_kv_heads", 2) or 2),
                        is_mrope=bool(config.model_config.model_is_mrope),
                        max_running_req=int(config.max_running_req),
                        avail_host_bytes=avail_host_bytes,
                        vram_avail_for_pool_and_meta=vram_avail_for_pool_and_meta,
                        min_vmm_vram_bytes=min_vmm_vram_bytes,
                    )

                    fixed_post_bytes = base_fixed_post
                    pt_width = _page_table_width(
                        min(int(config.max_seq_len), vmm_target_pages * int(config.page_size)),
                        int(config.page_size),
                    )
                    fixed_post_bytes += (int(config.max_running_req) + 1) * pt_width * 4
                    if self._pool_cls is ZipQSAKVCache:
                        from freetoken.attention.qsa_zip_tiered import ZIPIDX_STRIDE, _ROPE_POS_BYTES

                        fixed_post_bytes += (vmm_target_pages + 2) * n_kv_layers * ZIPIDX_STRIDE
                        if config.model_config.model_is_mrope:
                            fixed_post_bytes += (vmm_target_pages + 2) * int(config.page_size) * _ROPE_POS_BYTES
                    if self.spec is not None:
                        fixed_post_bytes += (vmm_target_pages + 2) * dp

                    # Under --moe-cache-auto, let UnifiedVMMPool claim ALL safe free VRAM beyond
                    # fixed_post_bytes + runtime_headroom (zero static KV-vs-MoE carve!).
                    moe_cap_slots = size_cap if auto_sized_moe else min(size_cap, config.moe_cache_size)
                    want_slabs = _slots_slabs(moe_cap_slots) + kv_init_slabs
                    vmm_pool = UnifiedVMMPool(
                        want_slabs * slab_b,
                        self.device,
                        safety_free_bytes=fixed_post_bytes + runtime_headroom,
                    )
                    # Register immediately so any exception below reliably releases physical VMM slabs.
                    self.vmm_pool = vmm_pool
                    avail_moe_slabs = vmm_pool.total_slabs - kv_init_slabs

                    # Largest moe_init_slots <= moe_cap_slots that fits in avail_moe_slabs
                    lo_s, hi_s = min_floor_req, moe_cap_slots
                    if hi_s >= min_floor_req and _slots_slabs(min_floor_req) <= avail_moe_slabs:
                        best_s = min_floor_req
                        while lo_s <= hi_s:
                            mid = (lo_s + hi_s) // 2
                            if _slots_slabs(mid) <= avail_moe_slabs:
                                best_s = mid
                                lo_s = mid + 1
                            else:
                                hi_s = mid - 1
                        moe_init_slots = best_s
                        min_moe_slots_arg = min(
                            moe_init_slots,
                            max(min_floor_req, min(moe_init_slots // 2, tot_e // 5)),
                        )
                        object.__setattr__(config, "moe_cache_size", moe_init_slots)
                        if explicit_num_page_override is None:
                            object.__setattr__(config, "num_page_override", vmm_target_pages)
                        self._vmm_target_pages = vmm_target_pages
                        pool_sizes = [moe_init_slots]
                        self._vmm_init_kv_quanta = init_kv_quanta
                        vmm_pool_arg = vmm_pool
                        logger.info_rank0(
                            f"UnifiedVMM enabled: pool={vmm_pool.total_bytes / 2**30:.2f} GiB "
                            f"({vmm_pool.total_slabs} slabs), moe_init={moe_init_slots} slots "
                            f"(min_moe_slots={min_moe_slots_arg}), init_kv_quanta={init_kv_quanta}, "
                            f"virtual_kv={vmm_target_pages} pages ({vmm_target_pages * config.page_size:,} tok)"
                        )
                    else:
                        vmm_pool.close()
                        self.vmm_pool = None
                        logger.warning_rank0("UnifiedVMM skipped: insufficient VMM slabs for min_moe_slots floor; falling back to static allocation")
                except Exception as _vmm_exc:
                    if self.vmm_pool is not None:
                        self.vmm_pool.close()
                        self.vmm_pool = None
                    logger.warning_rank0(f"UnifiedVMM init failed ({_vmm_exc!r}); falling back to static allocation")

        cache = OffloadMoeCache(
            # Models with leading dense layers (GLM-4) only have experts on the MoE
            # layers; num_moe_layers == num_layers when first_k_dense_replace == 0.
            num_layers=config.model_config.num_moe_layers,
            num_experts=config.model_config.num_experts,
            cache_size=config.moe_cache_size,
            device=self.device,
            cache_policy=config.moe_cache_policy,
            prefill_overlap=config.moe_prefill_overlap,
            prefill_hit_d2d=bool(config.moe_prefill_hit_d2d or moe_prefill_hit_d2d_enabled()),
            quant_format=banks.quant_format,
            decode_target=decode_target,
            hybrid_max_fetch=config.moe_hybrid_max_fetch,
            layout=layout,
            layer_layouts=layer_layouts,
            max_slots=max_slots,
            pool_of_layer=pool_of_layer(pools, config.model_config.num_moe_layers),
            pool_sizes=pool_sizes,
            vmm_pool=vmm_pool_arg,
            min_moe_slots=min_moe_slots_arg,
        )
        # before set_bank_sources: the residency validation and the copy plan's skip of non-pinned layers key on the CPU-layer set
        cache.cpu_layer_ids = cpu_layer_ids
        if locked_fetch:
            cache.locked_hybrid = cpu_layer_ids
        cache.set_bank_sources(banks.sources, layer_residency=banks.layer_residency, layer_tags=layer_tags, row_tail_bytes=banks.row_tail_bytes)
        cache.set_alphas(banks.gate_up_alpha, banks.down_alpha)
        if zip_bf16_blob_active:
            cache._zip_bf16_blob_mode = True
            cache._zip_bf16_raw_cpu = zip_bf16_raw_cpu
            cache._zip_bf16_shape = (
                int(config.model_config.hidden_size),
                int(config.model_config.moe_intermediate_size),
            )
        # Must be set before CUDA graph capture so the (device-side) accumulation ops are
        # captured and re-run on every decode replay.
        from freetoken.zip_config import zipinfer_active

        cache.collect_stats = bool(
            config.moe_collect_stats
            or (self.vmm_pool is not None and getattr(config, "enable_timings_report", False))
            or (cache.decode_target == "gpu" and zipinfer_active())
        )
        if getattr(config, "moe_collect_routes", False):
            cache.collect_decode_freq = True
        if os.environ.get("FREETOKEN_MOE_ROUTE_TRACE") == "1":
            cache.collect_route_sequence = True
        layers = attach_offload_moe_cache(self.model, cache)
        assert len(layers) == config.model_config.num_moe_layers
        if cache.decode_target in ("cpu", "hybrid"):
            if zip_bf16_blob_active and zip_bf16_raw_cpu is not None:
                orig_sources = cache.bank_sources
                cache.bank_sources = zip_bf16_raw_cpu
                try:
                    self._init_cpu_moe_executor(config, cache, layers)
                finally:
                    cache.bank_sources = orig_sources
            else:
                self._init_cpu_moe_executor(config, cache, layers)
        if decode_target == "hybrid":
            self._resolve_hybrid_fetch(config, cache)
        if locked_fetch:
            attach_locked_fetch(cache, config, staging, self._profile_layer_rows)
        self.moe_offload_cache = cache
        return cache

    def _residency_split(self, config: EngineConfig, cpu_layer_ids, method, *, capped: bool):
        """(decode_target, split_residency) for a CPU-layer set; turns prefill overlap off when some layers stay unpinned."""
        # the kernels were picked for model_config.decode_target; --moe-cpu-layers auto may still find that every bank fits the pin budget
        decode_target = config.model_config.decode_target
        if decode_target == "cpu" and not cpu_layer_ids:
            decode_target = "gpu"
        # split residency: where pinning is quota-capped (_pin_budget_bytes), pin only the GPU layers' banks and mlock the CPU layers'
        # uncapped hosts keep every bank pinned (CPU decode reads them the same; overlap prefill stays on)
        # not applied to plain --moe-strategy cpu; all-locked under a cap = --moe-strategy offload --moe-cpu-layers 1.0
        split_residency = (
            bool(cpu_layer_ids)
            and config.moe_strategy in ("offload", "hybrid")
            and capped
        )
        if config.moe_strategy == "cpu" and not split_residency:
            # cpu mode pins every bank for the prefill double buffer; over the pin cap that dies in cudaHostRegister, so lock everything instead
            from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

            budget = _pin_budget_bytes(self._host_tables_bytes)
            bank_bytes = None
            if budget is not None:
                bank_bytes = ftw_bank_bytes(config.model_path) or bank_bytes_estimate(config.model_config, method)
            if bank_bytes and bank_bytes > budget:
                split_residency = True
                logger.info_rank0(
                    f"--moe-strategy cpu: banks {bank_bytes / 2**30:.2f} GiB exceed the "
                    f"pin budget; OS-locking all layers instead of pinning"
                )
        if split_residency and config.moe_prefill_overlap:
            # locked (unregistered) layers cannot feed the async pinned H2D double buffer; their prefill is a synchronous pageable copy via materialize
            logger.info_rank0(
                "--moe-cpu-layers split residency: disabling MoE prefill overlap "
                "(locked layers prefill via synchronous pageable copies)"
            )
            object.__setattr__(config, "moe_prefill_overlap", False)
        return decode_target, split_residency

    def _moe_pool_bytes(self, pool_sizes: list[int]) -> int:
        return sum(s * self._moe_layer_slot_bytes[g[0]] for g, s in zip(self._moe_pool_groups, pool_sizes))

    def _moe_pools(self, batch: int) -> list:
        """The slot pools, each with room for the routed experts of ``batch`` decode tokens."""
        model_config = self.config.model_config
        num_experts = model_config.num_experts
        min_num_slots = min(num_experts, model_config.num_experts_per_tok * batch)
        return make_pools(self._moe_pool_groups, num_experts, min_num_slots, self._moe_slot_limit)

    @staticmethod
    def _probe_pcie_h2d_gbs(device: torch.device | None) -> float:
        """~3 ms pinned-to-device 16 MiB copy micro-probe to measure real host->GPU PCIe H2D GB/s."""
        if device is None or device.type != "cuda" or not torch.cuda.is_available():
            return 24.5
        try:
            nbytes = 16 * 1024 * 1024
            src = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            dst = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            dst.copy_(src, non_blocking=True)
            torch.cuda.synchronize(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            iters = 4
            ev0.record()
            for _ in range(iters):
                dst.copy_(src, non_blocking=True)
            ev1.record()
            torch.cuda.synchronize(device)
            ms = max(0.05, float(ev0.elapsed_time(ev1)) / iters)
            gbs = (nbytes / 1e9) / (ms / 1000.0)
            return round(min(max(gbs, 4.0), 120.0), 2)
        except Exception:
            return 24.5

    def _resolve_hybrid_fetch(self, config: EngineConfig, cache) -> None:
        """Resolve --moe-hybrid-max-fetch -1 (auto) into a hardware-calibrated fetch split and
        small-miss PCIe-only gating policy (guaranteeing >= 1.0x pure-GPU offload across all
        batch sizes, ISAs, thread counts, and live VMM residency regimes).

        Perfect overlap balances PCIe H2D and CPU overflow GEMV at:
            f*(B) = pcie_ov / (pcie_ov + cpu_ov(B))
        where both bandwidths are measured once at startup (~20 ms micro-calibration on layer 0)
        or read from a matching `ft bench bw` profile. Small-miss layers (`misses <= gate`) fetch
        100% over PCIe (`cpu_misses == 0`) to eliminate CPU wakeup/sync bubbles and keep the GPU
        LRU cache fully warmed on high-residency workloads.
        """
        if config.moe_hybrid_max_fetch >= 0:
            return  # explicit fixed cap
        from freetoken.moe.bench_profile import fetch_fraction

        cache.hybrid_max_fetch = 1
        from freetoken.models.qwen4_exp.zip_mega_q38 import verify_opt_enabled
        env_frac = os.getenv("FREETOKEN_Q38_HYBRID_FRAC", "").strip()
        executor = getattr(self, "cpu_moe_executor", None)
        exec_isa = str(getattr(executor, "isa", "") or "").lower()
        is_noavx_cpu = bool(exec_isa) and ("avx" not in exec_isa) and any(
            t in exec_isa for t in ("scalar", "sse2", "sse42")
        )

        # 1. Cross-layer cold-DRAM startup micro-calibration (>340 MiB working set >> 256 MiB L3):
        #    Enabled by default across ALL ISAs (AVX2/AVX-512 and SSE2/SSE4.2) because sweeping
        #    disjoint experts across all layers eliminates L3 inflation and measures true DRAM BW.
        #    Override via FREETOKEN_HYBRID_AUTO_CAL=1/0.
        env_cal = os.getenv("FREETOKEN_HYBRID_AUTO_CAL", "").strip().lower()
        want_auto_cal = env_cal not in ("0", "false", "off") if env_cal else True
        total_experts = max(1, int(cache.num_layers) * int(cache.num_experts))
        active_slots_init = int(getattr(cache, "_active_slots", sum(getattr(cache, "pool_sizes", []) or [])))
        residency_f = float(active_slots_init) / float(total_experts) if active_slots_init > 0 else 0.0

        cal_bw: dict[str, float] | None = None
        cal_frac_b1: float | None = None
        cal_frac_b4: float | None = None
        if (
            verify_opt_enabled()
            and not env_frac
            and executor is not None
            and hasattr(executor, "calibrate_bandwidth")
            and want_auto_cal
        ):
            try:
                pcie_gbs = self._probe_pcie_h2d_gbs(getattr(self, "device", None))
                cpu_cal = executor.calibrate_bandwidth(layer_id=0)
                cpu_b1 = max(1.0, float(cpu_cal["cpu_b1_gbs"]))
                cpu_b4 = max(1.0, float(cpu_cal["cpu_b4_gbs"]))
                # Effective GPU-side miss throughput against CPU: accounts for scattered multi-bank
                # H2D (~80% of contiguous probe) PLUS serial GPU miss_gemm after H2D (while CPU
                # overlaps with both H2D and miss_gemm, especially at B >= 4).
                pcie_ov_b1 = 0.80 * pcie_gbs
                pcie_ov_b4 = 0.72 * pcie_gbs
                cal_frac_b1 = min(0.70, max(0.15, pcie_ov_b1 / (pcie_ov_b1 + 0.90 * cpu_b1)))
                cal_frac_b4 = min(0.65, max(0.15, pcie_ov_b4 / (pcie_ov_b4 + 0.90 * cpu_b4)))
                # M1-b high-residency GPU LRU refill floor: keep hot-slot refill healthy so high-residency
                # models (>=42% e.g. Qwen4-FP8; 28-42% e.g. Qwen4-BF16) don't lose 5-10pp LRU hit rate.
                # On 28-42% ZipBF16, 0.26 sits cleanly between 1/4 (0.25) and 2/7 (0.286): m=1..2 stay on
                # fast AVX2 CPU, m=3..6 fetch 1 (avoiding 2-fetch PCIe stall at m=6 during MTP/B=4!).
                if residency_f >= 0.42:
                    cal_frac_b1 = max(cal_frac_b1, 0.30)
                    cal_frac_b4 = max(cal_frac_b4, 0.30)
                elif residency_f >= 0.28:
                    cal_frac_b1 = max(cal_frac_b1, 0.26)
                    cal_frac_b4 = max(cal_frac_b4, 0.26)
                cal_bw = {
                    "pcie_gbs": pcie_gbs,
                    "expert_bytes": float(cpu_cal.get("expert_bytes", 0.0)),
                    "cpu_b1_gbs": cpu_b1,
                    "cpu_b4_gbs": cpu_b4,
                    "cpu_b1_ms_per_exp": float(cpu_cal["cpu_b1_ms_per_exp"]),
                    "cpu_b4_ms_per_exp": float(cpu_cal["cpu_b4_ms_per_exp"]),
                }
                cache.hybrid_calibrated_bw = cal_bw
            except Exception as exc:
                logger.warning_rank0(f"hybrid startup micro-calibration skipped ({exc}); using analytical fallback")

        auto_frac: float | None = None
        auto_frac_b4: float | None = None
        if env_frac:
            auto_frac = float(env_frac)
            auto_frac_b4 = auto_frac
        elif cal_frac_b1 is not None and cal_frac_b4 is not None:
            auto_frac = cal_frac_b1
            auto_frac_b4 = cal_frac_b4
        elif verify_opt_enabled():
            # Analytical fallback (e.g. unit tests without live executor banks)
            if is_noavx_cpu:
                if "scalar" in exec_isa and "sse" not in exec_isa:
                    auto_frac = 0.32 if cache.quant_format == "fp8_block" else 0.36
                else:
                    auto_frac = 0.24 if cache.quant_format == "fp8_block" else 0.30
            else:
                auto_frac = 0.16 if cache.quant_format == "fp8_block" else 0.26
            auto_frac_b4 = auto_frac

        # 2. M1-b decoupled small-miss PCIe-only gating ("never slower than Final A 0T" on no-AVX,
        #    and high-residency LRU protection without ZipBF16 B=1 gate_b1=2 regression on AVX2):
        env_gate = os.getenv("FREETOKEN_HYBRID_PCIE_GATE", "").strip()
        if env_gate:
            parts = [int(x.strip()) for x in env_gate.split(",") if x.strip()]
            g_b1 = parts[0]
            g_b4 = parts[1] if len(parts) > 1 else g_b1
            g_lo = parts[2] if len(parts) > 2 else min(1, g_b1)
        elif verify_opt_enabled() and not env_frac and is_noavx_cpu:
            if cal_bw is not None:
                r1 = cal_bw["cpu_b1_gbs"] / max(cal_bw["pcie_gbs"], 1.0)
                r4 = cal_bw["cpu_b4_gbs"] / max(cal_bw["pcie_gbs"], 1.0)
                # Weak no-AVX CPUs (r < 1.0) gate small misses to 100% PCIe (+ M3-b Lookahead),
                # guaranteeing >= 1.00x Final A (0T) with zero CPU wakeup bubble on small misses,
                # while seamlessly engaging CPU + PCIe overlap on multi-miss / B>=4 / 32K+ / Q3.8.
                g_b1 = 4 if r1 < 0.65 else (3 if r1 < 0.95 else (2 if r1 < 1.35 else 1))
                g_b4 = 3 if r4 < 0.65 else (2 if r4 < 1.00 else 1)
                g_lo = 2 if r1 < 0.85 else 1
            else:
                g_b1, g_b4, g_lo = 2, 1, 1
        elif verify_opt_enabled() and not env_frac:
            # Strong AVX2 / AVX-512 CPUs (1-expert CPU GEMV ~45-90us << 140-230us PCIe+miss GEMM):
            # Never force small misses onto 26 GB/s PCIe instead of 95-112 GB/s AVX2 CPU (forcing
            # gate_b4=2 on Qwen4-FP8 regressed B=4 by -7.3% and B=8 by -7.5% vs HEAD!).
            # GPU LRU health is already protected cleanly by the cold-DRAM refill floor above
            # (>=30% for f>=0.42, >=26% for 0.28<=f<0.42).
            g_b1, g_b4, g_lo = 0, 0, 0
        else:
            g_b1 = g_b4 = g_lo = 0
        cache.hybrid_pcie_only_thresh_b1 = int(max(0, g_b1))
        cache.hybrid_pcie_only_thresh_b4 = int(max(0, g_b4))
        cache.hybrid_pcie_only_thresh_lo = int(max(0, g_lo))
        cache.hybrid_shadow_fetch_b2 = 0
        # Enable zero-sync lru_stats accumulation whenever Hybrid may use the shared-pool 0T fast-path graph
        # (high-residency >=42% or mid-residency >=28% on no-AVX CPUs), so GraphRunner can gate live misses.
        if verify_opt_enabled() and hasattr(cache, "collect_stats"):
            if residency_f >= 0.42 or (residency_f >= 0.28 and is_noavx_cpu):
                cache.collect_stats = True

        # 3. Dwell-time anti-thrash fetch cap for low-residency offload (<25% of experts resident in VRAM):
        #    - Fast CPU (f*_b4 <= 0.30, e.g. 60T / AVX2): slots_per_layer // 9 (>=9-step cache dwell).
        #    - Slower CPU (f*_b4 > 0.30, e.g. 8T-16T non-AVX): slots_per_layer // 6 so PCIe helps absorb
        #      high-batch misses without stalling behind CPU while still preserving >=6-step dwell time.
        env_cap = os.getenv("FREETOKEN_HYBRID_FETCH_CAP", "").strip()
        if env_cap:
            cap_val = int(env_cap)
            cache.hybrid_fetch_cap = cap_val if cap_val > 0 else None
        elif verify_opt_enabled() and cache.num_layers > 0:
            active_slots = int(getattr(cache, "_active_slots", sum(getattr(cache, "pool_sizes", []) or [])))
            slots_per_layer = active_slots / float(cache.num_layers)
            if active_slots > 0 and slots_per_layer < 0.25 * cache.num_experts:
                dwell_div = 6 if (auto_frac_b4 is not None and auto_frac_b4 > 0.30) else 9
                cache.hybrid_fetch_cap = max(2, int(slots_per_layer // dwell_div))
            else:
                cache.hybrid_fetch_cap = None
        else:
            cache.hybrid_fetch_cap = None

        cap_suffix = f" (fetch_cap={cache.hybrid_fetch_cap}/layer)" if cache.hybrid_fetch_cap is not None else ""
        gate_suffix = (
            f" pcie_gate=(b1:{cache.hybrid_pcie_only_thresh_b1},b4:{cache.hybrid_pcie_only_thresh_b4},lo:{cache.hybrid_pcie_only_thresh_lo})"
            if (cache.hybrid_pcie_only_thresh_b1 or cache.hybrid_pcie_only_thresh_b4 or cache.hybrid_pcie_only_thresh_lo)
            else ""
        )
        cal_suffix = (
            f" [cal: pcie={cal_bw['pcie_gbs']:.1f}, cpu_b1={cal_bw['cpu_b1_gbs']:.1f}, cpu_b4={cal_bw['cpu_b4_gbs']:.1f} GB/s]"
            if cal_bw is not None
            else ""
        )

        layer_rows = self._profile_layer_rows()
        if layer_rows is None:
            if auto_frac is not None and auto_frac > 0.0:
                cache.hybrid_fetch_fraction = [
                    0.0 if l in cache.locked_hybrid else auto_frac for l in range(cache.num_layers)
                ]
                f4_val = auto_frac_b4 if auto_frac_b4 is not None else auto_frac
                cache.hybrid_fetch_fraction_b4 = [
                    0.0 if l in cache.locked_hybrid else f4_val for l in range(cache.num_layers)
                ]
                logger.info_rank0(
                    f"--moe-hybrid-max-fetch auto: fetch_frac=(b1:{auto_frac:.1%}, b4:{f4_val:.1%}){cap_suffix}{gate_suffix}{cal_suffix} "
                    f"across {cache.num_layers} MoE layers"
                )
                return
            logger.warning_rank0("--moe-hybrid-max-fetch auto: the MoE layers bind no expert method to look up in the `ft bench bw` profile; using a fixed fetch cap of 1")
            return
        keys, labels, rows = layer_rows
        fractions = [fetch_fraction(rows.get(key)) for key in keys]
        fractions_b4 = list(fractions)
        if auto_frac is not None and auto_frac > 0.0:
            f4_val = auto_frac_b4 if auto_frac_b4 is not None else auto_frac
            if env_frac:
                fractions = [auto_frac for _ in fractions]
                fractions_b4 = [f4_val for _ in fractions]
            elif cal_bw is not None:
                # Prefer live startup micro-calibration over stale or different-ISA benchbw rows.
                fractions = [auto_frac for _ in fractions]
                fractions_b4 = [f4_val for _ in fractions]
            elif cache.quant_format == "fp8_block":
                # Guard against uncontended `ft bench bw` rows exceeding the contended fp8_block optimum;
                # on non-AVX CPUs allow higher measured ratios up to 0.38 so PCIe isn't artificially throttled.
                cap_frac = 0.38 if is_noavx_cpu else auto_frac
                fractions = [min(f, cap_frac) if f is not None else auto_frac for f in fractions]
                fractions_b4 = [min(f, cap_frac) if f is not None else f4_val for f in fractions_b4]
            else:
                fractions = [f if f is not None else auto_frac for f in fractions]
                fractions_b4 = [f if f is not None else f4_val for f in fractions_b4]
        cache.hybrid_fetch_fraction = [f or 0.0 for f in fractions]
        cache.hybrid_fetch_fraction_b4 = [f or 0.0 for f in fractions_b4]
        # locked layers fetch the fetch_plan share instead; their own log line lists it
        groups = collections.Counter((labels[l], fractions[l]) for l in range(len(keys)) if l not in cache.locked_hybrid)
        fetched = [f"{f:.1%} on {n} {label} layers" for (label, f), n in groups.items() if f is not None]
        if fetched:
            logger.info_rank0(
                "--moe-hybrid-max-fetch auto: each decode step fetches this share of a layer's expert misses over PCIe "
                f"(benched/calibrated PCIe/CPU bandwidth ratio){cap_suffix}{gate_suffix}{cal_suffix} "
                f"and computes the rest on the CPU: {'; '.join(fetched)}"
            )
        if missing := sorted({label for label, f in groups if f is None}):
            capped = sum(n for (_, f), n in groups.items() if f is None)
            logger.warning_rank0(
                f"--moe-hybrid-max-fetch auto: no `ft bench bw` row for {capped} MoE layers ({', '.join(missing)}) at "
                f"{executor.num_threads} CPU threads; using a fixed fetch cap of 1 there. `ft bench bw --model <checkpoint>` benches each layer kind"
            )
        if cal_bw is None:
            benched_isas = {(rows.get(key) or {}).get("cpu_moe_isa") for key, f in zip(keys, fractions) if f is not None} - {None}
            if other := sorted(benched_isas - set(executor.isa.split(","))):
                logger.warning_rank0(
                    f"--moe-hybrid-max-fetch auto: some `ft bench bw` rows were benched on CPU kernels {other}, but this executor runs "
                    f"{executor.isa}; using them anyway"
                )

    def _profile_layer_rows(self):
        """(row key, label) of each MoE layer's kind in the `ft bench bw` profile, and the profile's rows; None without expert methods."""
        from freetoken.moe.bench_profile import layer_kind_key, load_layer_kinds
        from freetoken.moe.cpu_executor import _format_label

        methods = offload_layer_methods(self.model)
        if methods is None:
            return None
        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        rows = load_layer_kinds(gpu_name=gpu_name, gpu_uuid=gpu_uuid) or {}
        keys, labels = [], []
        for m in methods:
            fmt, opts = m.cpu_spec()
            c = m.cfg
            keys.append(layer_kind_key(fmt, opts, c.hidden, c.local_intermediate, c.top_k, self.cpu_moe_executor.num_threads))
            labels.append(f"{_format_label(fmt, tuple(sorted(opts.items())))} {c.hidden}x{c.local_intermediate}")
        return keys, labels, rows

    def _init_cpu_moe_executor(self, config: EngineConfig, cache, layers) -> None:
        """Build the persistent CPU MoE executor (decode-time expert compute).

        Must run before CUDA graph capture: the worker pool has to be live for the
        eager warmup forward, and the pinned IO block must be stable for the captured
        nodes.
        """
        from freetoken.moe.cpu_executor import CpuMoeExecutor

        sample = layers[0]
        required = ("top_k", "activation", "apply_router_weight_on_input")
        if not all(hasattr(sample, attr) for attr in required):
            raise NotImplementedError(
                "CPU MoE backend is not yet supported for this model architecture "
                f"(MoE layer {type(sample).__name__} is missing {required})."
            )
        # Decode batches never exceed max_running_req, but CUDA-graph padding can
        # round a batch up to the largest captured size; cover both.
        max_tokens = max(config.max_running_req, config.cuda_graph_max_bs or 0, *(config.cuda_graph_bs or []), 1)
        max_tokens *= config.decode_rows_per_req
        from freetoken.zip_config import moe_agent_sparse_prefill_enabled

        if config.moe_strategy == "hybrid" and moe_agent_sparse_prefill_enabled():
            # Size pinned CPU MoE IO for Heavy-Tail Hybrid GPU/CPU Prefill (<=4096 tok)
            max_tokens = max(max_tokens, 4096)
        # Match GraphRunner's explicit-size precedence, including an empty list.
        if config.cuda_graph_bs is not None:
            graph_enabled = bool(config.cuda_graph_bs)
        else:
            graph_enabled = config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > 0
        by_id = sorted(layers, key=lambda layer: layer.layer_id)
        if getattr(cache, "_zip_bf16_blob_mode", False):
            zH, zI = getattr(cache, "_zip_bf16_shape", (2560, 640))
            layer_formats = [("zip_bf16_blob", {"H": zH, "I": zI}) for _ in by_id]
        else:
            layer_formats = [layer.quant_method.cpu_spec() for layer in by_id]
        executor = CpuMoeExecutor(
            cache,
            top_k=sample.top_k,
            activation=sample.activation,
            apply_router_weight_on_input=sample.apply_router_weight_on_input,
            num_threads=config.moe_cpu_threads,
            max_tokens=max_tokens,
            device=self.device,
            activation_dtype=self.dtype,
            graph_enabled=graph_enabled,
            swiglu_alpha=float(sample.alpha),
            swiglu_limit=sample.limit,
            layer_formats=layer_formats,
        )
        cache.set_cpu_executor(executor)
        self.cpu_moe_executor = executor
        if graph_enabled:
            _disable_unsafe_cpu_moe_graphs(config, executor, self.dtype, self.tp_cpu_group)

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def _target_moe_and_expert_bytes(self, moe_cache_size: int | None, pool_sizes: list[int] | None) -> tuple[int, int]:
        cache = self.moe_offload_cache
        if cache is None:
            return moe_cache_size or 0, 0
        if moe_cache_size is None:
            target_moe = cache.cache_size
            nbytes = sum(c.numel() * c.element_size() for _, c in cache.banks)
        else:
            target_moe = moe_cache_size
            nbytes = self._moe_pool_bytes(pool_sizes)
        # pools of several bank layouts have different slot sizes; round up so target * bytes covers them
        return target_moe, -(-nbytes // target_moe)

    def _resize_kv_pool(self, config, num_pages: int, num_swa_pages: int | None) -> None:
        # IN-PLACE, identity-preserving: the CacheManager's swa_pool reference, ctx.kv_cache and
        # the model's per-access pool property all keep pointing at THIS pool, which frees its old
        # buffers before allocating the new ones. mark_for_rebind re-binds per-bind scratch on the
        # next forward (graph re-capture); the prefix tree + page bookkeeping reset is the
        # scheduler's generic cache_manager.rebuild.
        if self.kv_cache.needs_rebind_on_rebuild:
            self.model.mark_for_rebind()
        self.kv_cache.rebuild_from_config(config, num_pages, num_swa_pages=num_swa_pages)
        alloc_pages = getattr(self.kv_cache, "allocated_num_pages", None)
        self.num_pages = int(alloc_pages) if alloc_pages is not None else int(num_pages)

    def _refresh_seq_state(self, config) -> None:
        num_tokens = self.num_pages * config.page_size
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        if aligned_max_seq_len != self.page_table.shape[1]:
            # max_seq_len changed (e.g. KV grew past the startup token budget); the page table
            # columns must track it or new requests would index out of bounds. The scheduler
            # re-points its managers to engine.page_table on a num_pages rebuild.
            self.ctx.page_table = self.page_table = torch.zeros(
                (config.max_running_req + 1, aligned_max_seq_len),
                dtype=torch.int32,
                device=self.device,
            )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)
        self.kv_cache.attach_page_table(self.page_table)

    @torch.inference_mode()
    def rebuild_runtime_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        num_pages: int | None = None,
        num_mamba_slots: int | None = None,
        num_swa_pages: int | None = None,
    ) -> None:
        """Idle-only in-place resize of the MoE slot cache, KV page pool, GDN (mamba) state pool,
        and/or the window pool (num_swa_pages: an absolute pinned window), followed by CUDA-graph
        re-capture. Does NOT reload weights or host expert banks. The caller (scheduler) must
        guarantee no in-flight prefill/decode.
        """
        config = self.config
        if (moe_cache_size is None and num_pages is None and num_mamba_slots is None
                and num_swa_pages is None):
            return

        # 0a. Geometry prevalidation BEFORE any destructive free. An invalid target (moe
        #     slots on a model with no offload cache, moe below num_experts / above the
        #     marlin cap, non-positive pages, or too few GDN slots to run) must reject
        #     recoverably with the old cache intact -- NOT after teardown, which would
        #     leave the server unable to serve. These checks are model-agnostic.
        if moe_cache_size is not None:
            if self.moe_offload_cache is None:
                raise CacheRebuildRejected(
                    "moe_cache_size requested but this model has no MoE offload cache"
                )
            try:
                # a rebuild does not lower max_running_req again, so with GPU decode every pool must hold a full batch; hybrid caps its fetches instead
                batch = config.max_running_req * config.decode_rows_per_req if self.moe_offload_cache.decode_target == "gpu" else 1
                moe_pool_sizes = split_slots(moe_cache_size, self._moe_pools(batch), self._moe_expert_counts)
                self.moe_offload_cache.validate_rebuild(moe_cache_size, moe_pool_sizes)
            except ValueError as e:
                raise CacheRebuildRejected(str(e)) from e
        if num_pages is not None and num_pages <= 0:
            raise CacheRebuildRejected(f"num_pages must be positive, got {num_pages}")
        if num_mamba_slots is not None:
            if self.linear_state_pool is None:
                raise CacheRebuildRejected(
                    "num_mamba_slots requested but this model has no GDN state pool"
                )
            # num_mamba_slots is the USABLE slot count (what the user sets and the status bar
            # shows); the pool also reserves a padding sink (slot 0), so the physical pool is
            # num_mamba_slots + 1. _linear_pool_min_slots is the physical floor -> usable - 1.
            min_usable = _linear_pool_min_slots(config) - 1
            if num_mamba_slots < min_usable:
                raise CacheRebuildRejected(
                    f"num_mamba_slots {num_mamba_slots} is below the minimum {min_usable} "
                    f"(non-evictable working set for max_running_req={config.max_running_req}) "
                    f"needed to run; admission would deadlock"
                )
        if num_swa_pages is not None:
            # An absolute window pin for the radix-SWA window pool (Gemma) or the DSV4 window tier;
            # meaningless for dense/MHA models and the naive SWA path (concurrency x window).
            if not _supports_swa_ratio(config):
                raise CacheRebuildRejected(
                    "num_swa_pages requested but this model has no window pool "
                    "(needs DSV4 or a sliding-window model with --cache-type radix)"
                )
            if num_swa_pages <= 0:
                raise CacheRebuildRejected(
                    f"num_swa_pages must be positive, got {num_swa_pages}"
                )

        # 0b. Pool-family budget fit-check BEFORE any destructive free: an unfit geometry
        #     must reject (recoverable) so the old caches stay intact and serving continues,
        #     rather than freeing and then OOMing into permanent failure. The engine supplies
        #     the memory account; the pool answers whether its target geometry fits.
        target_moe, per_expert_bytes = self._target_moe_and_expert_bytes(
            moe_cache_size, moe_pool_sizes if moe_cache_size is not None else None
        )
        # Price the sibling GDN state pool at ITS target (physical slots = usable + padding
        # sink) and hand the bytes in -- the KV pool only budgets its own tiers.
        target_mamba = (
            num_mamba_slots + 1
            if num_mamba_slots is not None
            else (self.linear_state_pool.num_slots if self.linear_state_pool is not None else None)
        )
        spec_fixed, draft_page = self._spec_budget(config)
        self.kv_cache.validate_rebuild(
            config, num_pages=num_pages,
            num_swa_pages=num_swa_pages, target_moe=target_moe,
            per_expert_bytes=per_expert_bytes, baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes, current_num_pages=self.num_pages,
            extra_fixed_bytes=(state_pool_bytes(config, target_mamba) if target_mamba is not None else 0) + spec_fixed,
            extra_page_bytes=draft_page,
            extra_note=(
                f", mamba={target_mamba - 1} slots" if target_mamba is not None else ""
            ),
        )

        torch.cuda.synchronize(self.device)
        # Preserve the CUDA-graph batch-size set resolved at startup. The auto heuristic keys
        # off free memory, which is far smaller now that the caches are resident (post-cache
        # free << startup pre-load free), so re-deriving it here would silently drop large
        # batch sizes after the first rebuild. Reusing the already-resolved list keeps the
        # captured coverage identical (the fit-check above guarantees the graph headroom fits).
        prior_graph_bs = self.graph_runner.graph_bs_list
        # Point of no return for the scheduler's rollback logic: from here the live graphs and
        # pools start being freed. A failure BEFORE this flag flips leaves the engine serving
        # untouched (no rollback needed); after it, only a rebuild restores service.
        self.rebuild_teardown_started = True
        # 1. Tear down CUDA graphs + backend capture scratch (free-before-alloc).
        self.attn_backend.reset_capture()
        if self.linear_backend is not None:
            self.linear_backend.reset_capture()
        for r in getattr(self, "graph_runners", {}).values():
            r.destroy_cuda_graphs()
        self.graph_runner.destroy_cuda_graphs()
        if self.spec is not None:
            # the draft KV is keyed by the target's slots, so it can stay only when the target KV pool does
            self.spec.detach(keep_kv=num_pages is None and num_swa_pages is None)
        # 2. Resize caches in place (each frees its old GPU tensors before allocating).
        # Pin the new window first (validated above) so any KV-pool rebuild below sizes the window
        # to it (_dsv4_pool_sizes / _swa_paged_num_tokens read config.swa_num_pages_override).
        # frozen EngineConfig — mutate in place like the moe_cache_size path; `config.x = y` raises
        # FrozenInstanceError, which here aborts the rebuild after the CUDA graphs are gone (→ 503).
        if num_swa_pages is not None:
            object.__setattr__(config, "swa_num_pages_override", num_swa_pages)
        if moe_cache_size is not None:
            assert self.moe_offload_cache is not None, "no MoE offload cache to resize"
            self.moe_offload_cache.rebuild(moe_cache_size, moe_pool_sizes)
        if num_pages is not None:
            # sets self.num_pages (rebuilds KV + window)
            self._resize_kv_pool(config, num_pages, num_swa_pages)
        elif num_swa_pages is not None:
            # Window-only change: no page-count change, but re-derive the window pool at the new
            # pin against the CURRENT page count. This re-allocs the same-size full pool and
            # the resized window, both inside the pool's own rebuild_from_config.
            self._resize_kv_pool(config, self.num_pages, num_swa_pages)
        if num_mamba_slots is not None:
            # Reallocate the GDN state pool (frees old tensors first). Must sit between graph
            # teardown and re-capture so the recaptured graphs bind the new state tensors.
            # +1 for the reserved padding sink: num_mamba_slots is the usable count.
            self.linear_state_pool.rebuild(num_mamba_slots + 1)
        # 3. Refresh max_seq_len (+ generic page table) for the new token budget.
        self._refresh_seq_state(config)
        aligned_max_seq_len = self.page_table.shape[1]
        # 4. Re-capture CUDA graphs against the new tensors (reset_capture above re-armed
        #    the backend; _sync_get_memory empties the cache so freed memory is reclaimed).
        gc.collect()
        free_min = self._sync_get_memory()[0]
        if self.spec is not None:
            self.spec.attach(self)
        # reuse the startup-resolved bs set (see above)
        self.graph_runner = self._make_graph_runner(prior_graph_bs, free_min, aligned_max_seq_len)
        if getattr(self, "vmm_controller", None) is not None:
            self.vmm_controller._graph_recapture_count += 1

    def _make_graph_runner(self, cuda_graph_bs, free_memory: int, max_seq_len: int) -> GraphRunner:
        """The target's graphs: the decode family, or with speculative decoding the verify family in its place."""
        config = self.config
        rows = config.decode_rows_per_req
        split_lm = self._lm_head_certlod is not None
        out_dt = self.dtype if split_lm else torch.float32
        verify: dict[str, Any] = {}

        def _decode_hook(batch: Batch) -> None:
            if split_lm:
                batch._return_hidden_only = True

        def _verify_hook(batch: Batch) -> None:
            self._prepare_verify_batch(batch)
            if split_lm:
                batch._return_hidden_only = True

        if rows > 1:
            # every decode step is a verify; the verify scratch has max_running_req rows
            cuda_graph_bs = [
                bs for bs in _determine_cuda_graph_bs(cuda_graph_bs, config.cuda_graph_max_bs, free_memory)
                if bs <= config.max_running_req
            ]
            verify = dict(rows_per_req=rows, phase="verify", batch_hook=_verify_hook)
        elif split_lm:
            verify = dict(batch_hook=_decode_hook)
        runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            forward=self.model.forward,
            attn_backend=self.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=max_seq_len,
            dummy_req=self.dummy_req,
            moe_offload_cache=self.moe_offload_cache,
            mrope=config.model_config.model_is_mrope,
            out_dtype=out_dt,
            linear_backend=self.linear_backend,
            **verify,
        )
        if self.spec is not None:
            self.spec.capture_graphs(runner.graph_bs_list, runner.graph_pool)
        self.graph_runners = {rows: runner}
        if self.spec is not None and getattr(self.spec, "adaptive", False) and rows > 2:
            alt_rows_list = [5] if rows > 5 else list(range(2, rows))
            for alt_rows in alt_rows_list:
                try:
                    alt_dummy = replace(self.dummy_req, input_ids=torch.zeros(alt_rows, dtype=torch.int32))
                    alt = GraphRunner(
                        stream=self.stream, device=self.device, forward=self.model.forward,
                        attn_backend=self.attn_backend, cuda_graph_bs=runner.graph_bs_list,
                        cuda_graph_max_bs=runner.max_graph_bs, free_memory=get_free_memory(self.device),
                        max_seq_len=max_seq_len, dummy_req=alt_dummy,
                        moe_offload_cache=self.moe_offload_cache,
                        mrope=config.model_config.model_is_mrope, out_dtype=out_dt,
                        linear_backend=self.linear_backend, rows_per_req=alt_rows, phase="verify",
                        batch_hook=_verify_hook, pool=runner.graph_pool,
                    )
                    self.graph_runners[alt_rows] = alt
                    logger.info_rank0(f"SpecOffload: captured alternate verify graph rows={alt_rows}")
                except Exception as exc:
                    logger.warning_rank0(f"SpecOffload: alternate verify graph rows={alt_rows} failed: {exc!r}")
        return runner

    def graph_runner_for(self, batch: Batch) -> GraphRunner:
        """The verify graph whose row width matches this batch, or the primary runner."""
        runners = getattr(self, "graph_runners", None)
        if runners:
            found = runners.get(batch.rows_per_req)
            if found is not None:
                return found
        return self.graph_runner

    def _prepare_verify_batch(self, batch: Batch) -> None:
        batch.features = self.spec.feature_sink(batch)

    def commit_verify(self, reqs, counts, out: torch.Tensor) -> None:
        """Commit each verified request's first ``counts`` tokens (row i of ``out`` is reqs[i]) to the target's per-request state."""
        if self.linear_state_pool is not None and self.linear_state_pool.verify_scratch is not None:
            self.linear_state_pool.commit_verify([gdn_slot(r) for r in reqs], counts)
        if hasattr(self.attn_backend, "commit_verify"):
            self.attn_backend.commit_verify(reqs, counts)
        if self.spec is not None and hasattr(self.spec, "commit_verify"):
            self.spec.commit_verify(reqs, counts)
        for req, n, tokens in zip(reqs, counts, out):
            if req.output_token_counts is not None:
                req.output_token_counts.scatter_add_(0, tokens[:n], req.output_token_counts.new_ones(n))

    def _spec_budget(self, config) -> tuple[int, int]:
        """(fixed bytes, draft KV bytes per page) speculative decoding adds next to the KV pool."""
        if getattr(self, "spec", None) is None:
            return 0, 0
        fixed, per_token = self.spec.budget(config)
        return fixed, per_token * config.page_size

    def _forward_model_output(
        self,
        batch: Batch,
        *,
        check_overflow: bool = True,
        auto_recover: bool = True,
        return_hidden_only: bool = False,
    ) -> torch.Tensor:
        kv_cache = getattr(self, "kv_cache", None)
        kv_chk = getattr(kv_cache, "check_overflow_bounds", None) if check_overflow else None
        capturing = torch.cuda.is_current_stream_capturing()
        guard_active = (kv_chk is not None) and (not capturing)
        rows_per_req = max(1, int(getattr(batch, "rows_per_req", 1) or 1))
        if (
            guard_active
            and (batch.is_decode or getattr(batch, "phase", None) == "verify")
            and hasattr(kv_cache, "has_safe_decode_headroom")
            and kv_cache.has_safe_decode_headroom(batch.size * rows_per_req)
        ):
            # Conservative host-side upper bound guarantees overflow is mathematically impossible
            # on this decode/verify step -> zero GPU state snapshot allocs and zero `.item()` stream syncs!
            guard_active = False

        runner = self.graph_runner_for(batch)
        if hasattr(runner, "is_overflow_stale") and runner.is_overflow_stale():
            runner.invalidate_for_overflow()
            self._kv_graph_stale = True
        use_graph = runner.can_use_cuda_graph(batch)
        if use_graph and getattr(self, "_kv_graph_stale", False):
            if hasattr(runner, "invalidate_for_overflow"):
                runner.invalidate_for_overflow()
            use_graph = False
        if use_graph and batch.phase == "verify" and not getattr(getattr(self, "attn_backend", None), "_supports_verify_cuda_graph", True):
            use_graph = False

        kv_snap = None
        lin_snap = None
        if guard_active and hasattr(kv_cache, "snapshot_step_state"):
            active_reqs = list(getattr(batch, "padded_reqs", None) or getattr(batch, "reqs", None) or [])
            req_slots = [int(r.table_idx) for r in active_reqs]
            kv_snap = kv_cache.snapshot_step_state(req_slots)
            lin_pool = getattr(self, "linear_state_pool", None)
            if lin_pool is not None and hasattr(lin_pool, "snapshot_slots"):
                lin_slots = [gdn_slot(r) for r in active_reqs]
                lin_snap = lin_pool.snapshot_slots(lin_slots)

        from freetoken.attention.qsa_zip_tiered import KVOverflowError

        prev_ret_h = getattr(batch, "_return_hidden_only", False)
        batch._return_hidden_only = return_hidden_only
        try:
            with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, use_graph):
                out = runner.replay(batch) if use_graph else self.model.forward()
            if guard_active:
                kv_chk()
        except KVOverflowError:
            def _restore_both() -> None:
                if kv_snap is not None and hasattr(kv_cache, "restore_step_state"):
                    kv_cache.restore_step_state(kv_snap)
                if lin_snap is not None and getattr(self, "linear_state_pool", None) is not None:
                    self.linear_state_pool.restore_slots(lin_snap)

            if not auto_recover or not hasattr(kv_cache, "expand_overflow_pools"):
                _restore_both()
                raise
            # Expand FIRST while ov_cnt still reflects exact saturated demand, preserving 0..old_cap-1 bit-exact!
            try:
                kv_cache.expand_overflow_pools()
            except BaseException:
                _restore_both()
                raise
            _restore_both()
            self._kv_graph_stale = True
            if hasattr(runner, "invalidate_for_overflow"):
                runner.invalidate_for_overflow()
            if hasattr(self, "graph_runner") and self.graph_runner is not None and hasattr(self.graph_runner, "invalidate_for_overflow"):
                self.graph_runner.invalidate_for_overflow()
            self._overflow_recoveries = int(getattr(self, "_overflow_recoveries", 0)) + 1
            try:
                with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, False):
                    out = self.model.forward()
                kv_chk()
            except BaseException:
                _restore_both()
                raise
        finally:
            batch._return_hidden_only = prev_ret_h

        if self.cpu_moe_executor is not None:
            # One pinned read: surfaces a fired flag-handshake watchdog (dead coordinator
            # -> stale expert outputs) as a loud error instead of silent corruption.
            self.cpu_moe_executor.raise_if_unhealthy()
        return out

    def forward_hidden(
        self,
        batch: Batch,
        *,
        check_overflow: bool = True,
        auto_recover: bool = True,
    ) -> torch.Tensor:
        """Execute backbone (graphed or eager) and return pre-LM-Head hidden states `[B_rows, H]`."""
        return self._forward_model_output(
            batch, check_overflow=check_overflow, auto_recover=auto_recover, return_hidden_only=True
        )

    def forward_logits(
        self,
        batch: Batch,
        *,
        check_overflow: bool = True,
        auto_recover: bool = True,
    ) -> torch.Tensor:
        """The batch's logits from its captured graph, or eagerly when none fits."""
        if self._lm_head_certlod is not None and self._lm_head_op is not None:
            hidden = self._forward_model_output(
                batch, check_overflow=check_overflow, auto_recover=auto_recover, return_hidden_only=True
            )
            return self._lm_head_op.logits(hidden)
        return self._forward_model_output(
            batch, check_overflow=check_overflow, auto_recover=auto_recover, return_hidden_only=False
        )

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        if batch.mm_gather_plan:
            self._run_mm_encoder(batch)
        spec_prefill = self.spec is not None and batch.is_prefill
        if spec_prefill:
            batch.features = self.spec.feature_sink(batch)
        # Pre-commit overflow guard (+ atomic rollback/expand/replay) executes BEFORE advancing
        # req.complete_one(), sampling tokens, or feeding spec.on_prefill.
        use_certlod_greedy = (
            self._lm_head_certlod is not None
            and args.temperatures is None
            and not args.penalties
            and 1 <= batch.size <= 16
        )
        if use_certlod_greedy:
            hidden = self.forward_hidden(batch)
            for req in batch.reqs:
                req.complete_one()
            next_tokens_gpu = self._lm_head_certlod.argmax_exact_gpu(hidden[: batch.size]).to(torch.int32)
        else:
            logits = self.forward_logits(batch)
            for req in batch.reqs:
                req.complete_one()
            batch_logits = logits[: batch.size]
            next_tokens_gpu = self.sampler.sample(batch_logits, args).to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        if spec_prefill:
            # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
            self.spec.on_prefill(batch, next_tokens_gpu)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    @torch.inference_mode()
    def _warmup_prefill(self) -> None:
        """Compile the Triton prefill path before the first real request.

        Decode CUDA graph capture warms the decode path, but the first prefill
        can still pay Triton/cublas setup costs. Use the dummy request row and
        restore it afterwards so padded decode graph replay keeps using the
        dedicated dummy KV slot.
        """
        if self.max_seq_len < 2:
            return

        warmup_lens = [min(80, self.max_seq_len)]
        if self.max_seq_len >= 128:
            warmup_lens.append(128)
        warmup_lens = sorted({length for length in warmup_lens if length >= 2})
        if not warmup_lens:
            return

        dummy_row = self.page_table[self.dummy_req.table_idx]
        dummy_slot = int(dummy_row[0].item())
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record(self.stream)
        try:
            for length in warmup_lens:
                dummy_row[:length] = torch.arange(
                    length, dtype=torch.int32, device=self.device
                )
                warm_req = Req(
                    input_ids=torch.zeros(length, dtype=torch.int32, device="cpu"),
                    table_idx=self.dummy_req.table_idx,
                    cached_len=0,
                    output_len=1,
                    uid=-1,
                    sampling_params=None,  # type: ignore[arg-type]
                    cache_handle=None,  # type: ignore[arg-type]
                )
                batch = Batch(reqs=[warm_req], phase="prefill")
                batch.padded_reqs = batch.reqs
                batch.input_ids = torch.zeros(length, dtype=torch.int32, device=self.device)
                batch.positions = torch.arange(length, dtype=torch.int32, device=self.device)
                if self.config.model_config.model_is_mrope:
                    batch.mrope_positions = (
                        batch.positions.unsqueeze(0).expand(3, -1).contiguous()
                    )
                batch.out_loc = dummy_row[:length]
                self.attn_backend.prepare_metadata(batch)
                with self.ctx.forward_batch(batch):
                    self.model.forward()
        finally:
            dummy_row.fill_(dummy_slot)
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()
        ended.record(self.stream)
        torch.cuda.synchronize(self.device)
        logger.info_rank0(
            f"Prefill warmup complete for lengths {warmup_lens} "
            f"in {started.elapsed_time(ended) / 1000.0:.3f} s"
        )

    def vmm_pool_status(self, *, include_moe_hit_rate: bool = False) -> dict | None:
        """Return live Unified CUDA VMM pool telemetry (or None when static allocation is active)."""
        ctrl = getattr(self, "vmm_controller", None)
        if ctrl is None:
            return None
        st = ctrl.status()
        moe = getattr(self, "moe_offload_cache", None)
        if include_moe_hit_rate and moe is not None and getattr(moe, "collect_stats", False):
            try:
                if moe.decode_target == "hybrid":
                    active = int(moe.stat_active_layer.sum().item())
                    missing = int(moe.stat_missing_layer.sum().item())
                else:
                    from freetoken.moe.offload_cache import Stat

                    active = int(moe.lru_stats[:, Stat.ACTIVE].sum().item())
                    missing = int(moe.lru_stats[:, Stat.MISS].sum().item())
                if active > 0:
                    st["moe_hit_rate"] = round(max(0.0, 1.0 - missing / active), 4)
                    st["moe_stat_active"] = active
                    st["moe_stat_missing"] = missing
            except Exception:
                pass
        return st

    def shutdown(self) -> None:
        for r in getattr(self, "graph_runners", {}).values():
            r.destroy_cuda_graphs()
        self.graph_runner.destroy_cuda_graphs()
        if getattr(self, "vmm_pool", None) is not None:
            self.vmm_pool.close()
            self.vmm_pool = None
            self.vmm_controller = None
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _profile_gpu(index: "int | None" = None) -> Tuple[str | None, str | None]:
    """(name, uuid) of visible device ``index`` (default: the current, i.e. bound, device); (None, None) without CUDA."""
    if not torch.cuda.is_available():
        return None, None
    ident = gpu_identity(torch.cuda.current_device() if index is None else index)
    return ident["name"], ident["uuid"]


def _is_unified_memory_gpu(index: "int | None" = None) -> bool:
    """True when the GPU has no separate device memory (cudaDevAttrIntegrated): host
    banks and the GPU slot cache are the same DRAM, so the offload family's pinned
    staging + slot gather are DRAM-to-DRAM copies with no PCIe link to hide behind.

    The attribute is reliable on true-UMA parts (Jetson, GB10/DGX Spark) but not on
    C2C-linked discrete-HBM parts (GH200 reports integrated=0 despite coherent CPU
    memory), and it has only been verified on GB10 so far --
    FREETOKEN_UNIFIED_MEMORY=0/1 overrides the probe where the attribute lies."""
    env = os.environ.get("FREETOKEN_UNIFIED_MEMORY")
    if env is not None:
        return env.strip().lower() not in {"0", "false", "no", "off"}
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.cuda.current_device() if index is None else index
        return bool(torch.cuda.get_device_properties(dev).is_integrated)
    except Exception:
        return False


_RESIDENT_EXPERT_QUANTS = ("none", "fp8_block", "nvfp4", "gguf")


def _fused_resident_ok(model_config) -> bool:
    """Whether the resident ('fused') MoE path can hold this model's experts; DeepSeek-V4 experts stay offload."""
    if getattr(model_config, "expert_quant", "none") not in _RESIDENT_EXPERT_QUANTS:
        return False
    return getattr(model_config, "moe_weight_format", None) in (None, "bf16", "mxfp4")


def _ensure_expandable_segments() -> None:
    """Default the CUDA allocator to expandable segments.

    The motivating case is the offload prefill, which repeatedly dequantizes
    variable-sized NVFP4 expert blocks to BF16 (a different size per layer as the
    active-expert count varies). Under that alloc/free churn the default caching
    allocator fragments badly -- reserved memory can balloon far past the actual peak
    allocation (observed ~78GiB reserved for a <30GiB working set).
    ``expandable_segments`` lets freed regions of any size be reused, keeping
    reserved ~= allocated, so it is applied to every run, not just offload ones.

    Env vars are parsed once at import and ignored if set afterwards, so we apply the
    setting via the runtime API instead. Must run before the first CUDA allocation (the
    caller guarantees CUDA is not yet initialized). Any user-provided allocator config
    is respected and left untouched.
    """
    if os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return
    try:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    except Exception as exc:  # pragma: no cover - depends on torch build
        logger.info_rank0(f"Could not enable expandable_segments ({exc}); continuing")
        return
    logger.info_rank0("Enabled expandable_segments (override via PYTORCH_ALLOC_CONF)")


def _resolve_cache_type(has_linear_attention: bool, requested: str) -> str:
    # Hybrid GDN models default to the HybridRadixCache (snapshots GDN state at chunk
    # boundaries -> cross-request prefix reuse). An explicit ``--cache-type naive`` opts out
    # to the old no-reuse path (debugging / parity baseline / lower GDN-state memory).
    if has_linear_attention:
        return "naive" if requested == "naive" else "hybrid_radix"
    return requested


def _adjust_dsv41_config(config: EngineConfig, override) -> None:
    """DeepSeek-V4.1 config reconciliation, the DSV4 policy with the replay knob: sync the
    runtime into ``dsv41_args``, page_size = the window page P, radix -> swa_radix, decode graph
    batches <= max_running_req. Unlike DSV4 the prefill chunk keeps ``max_extend_tokens`` (whole
    window pages): at a 1M ceiling the window pool alone would admit ~40K-token chunks whose
    activations (64 x 512 latent queries per token) do not fit next to the expert cache."""
    model_config = config.model_config
    args = model_config.dsv41_args
    args.max_seq_len = config.max_seq_len
    args.max_batch_size = config.max_running_req + 1  # +1 dummy
    args.swa_decoder_replay = config.swa_decoder_replay
    P = args.window_size
    override("page_size", P)
    logger.info_rank0(
        f"DSV41 KV pages are {P}-token window pages; page_size set to {P}; SWA decoder replay: {args.swa_decoder_replay}"
        + ("" if args.swa_decoder_replay == "exact" else f" (prefix hits stop {P} tokens before the prompt end)")
    )
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    current = getattr(config, "max_extend_tokens", None)  # a SchedulerConfig field
    if current is not None and (extend := max(P, current // P * P)) != current:
        override("max_extend_tokens", extend)
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds max_running_req {mr}; clamping (larger decode batches never occur).")
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            logger.warning_rank0(f"dropping cuda_graph_bs entries above max_running_req {mr}: {[bs for bs in config.cuda_graph_bs if bs > mr]}")
            override("cuda_graph_bs", kept)


def _adjust_dsv4_config(config: EngineConfig, override) -> None:
    """DSV4 engine-config reconciliation at config-resolution time (before the pool exists).
    Syncs the resolved runtime config into the opaque ``dsv4_args`` payload, sets
    page_size to the window page P, forces single-chunk prefill, and clamps cuda_graph_bs/max_bs to
    the DSV4 decode batch size.
    """
    model_config = config.model_config
    model_config.dsv4_args.max_seq_len = config.max_seq_len
    model_config.dsv4_args.max_batch_size = config.max_running_req + 1  # +1 dummy
    # config.swa_full_tokens_ratio is the DSV4 window/full ratio directly (default sizing);
    # a runtime rebuild pins an absolute window via swa_num_pages_override instead.
    # DSV4's KV page IS the P-token window page (window == radix reuse granularity == lcm of
    # the compress ratios), so max_num_tokens = num_pages * page_size holds like every model.
    P = model_config.dsv4_args.window_size
    override("page_size", P)
    logger.info_rank0(f"DSV4 KV pages are {P}-token window pages; page_size set to {P}")
    # The generic CacheManager materializes DSV4 'radix' as the shared SWARadixCache (is_swa);
    # 'naive' stays naive with the pool's swa currency riding swa_paged.
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    # 'radix' (SWARadixCache on the full-loc currency, carry-aware re-prefill) is the default and is
    # honored, as is an explicit 'naive'. Don't let max_extend_tokens force a second chunk within
    # one prompt (the pool's prefill_chunk_budget still chunks prompts larger than the window
    # pool); prefill batches ragged (bs>=1), each segment resuming from its own cached_len.
    if getattr(config, "max_extend_tokens", 0) < config.max_seq_len:
        override("max_extend_tokens", config.max_seq_len)

    # DSV4 decode batches at most max_running_req rows; its full-loc snapshot is sized to that,
    # so a graph bs above it would exceed the backend's captured snapshot rows. Clamp any
    # oversized explicit list / max_bs here (before GraphRunner ever sees it).
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(
            f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds DSV4 max_running_req {mr}; "
            "clamping to max_running_req (larger decode batches never occur)."
        )
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            dropped = [bs for bs in config.cuda_graph_bs if bs > mr]
            logger.warning_rank0(
                f"dropping cuda_graph_bs entries {dropped} above DSV4 max_running_req {mr} "
                "(larger decode batches never occur)."
            )
            override("cuda_graph_bs", kept)


def _parse_cpu_layers_spec(spec: str, num_moe_layers: int) -> frozenset[int]:
    """Parse ``--moe-cpu-layers``: an explicit MoE-layer id list (``"3,7,11"``), a count
    (``"8"`` -> 8 layers evenly strided across depth), or a fraction (``"0.5"``). Ids are
    indices into the MoE layers, ``[0, num_moe_layers)``."""
    s = spec.strip()
    if not s:
        return frozenset()
    if "," in s:
        ids = {int(x) for x in s.split(",") if x.strip()}
        for i in ids:
            if not 0 <= i < num_moe_layers:
                raise ValueError(
                    f"--moe-cpu-layers id {i} out of range [0, {num_moe_layers})"
                )
        return frozenset(ids)
    if "." in s:
        frac = float(s)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"--moe-cpu-layers fraction {frac} must be in [0, 1]")
        k = round(frac * num_moe_layers)
    else:
        k = int(s)
        if not 0 <= k <= num_moe_layers:
            raise ValueError(f"--moe-cpu-layers count {k} must be in [0, {num_moe_layers}]")
    # k layers spread evenly across depth (frozenset dedups any rounding collisions;
    # k == 0 yields an empty range, hence an empty set).
    return frozenset(round(i * num_moe_layers / k) for i in range(k))


def _resolve_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """MoE layer ids whose decode runs on the CPU executor.

    ``--moe-strategy cpu`` -> every layer. ``--moe-strategy offload`` + ``--moe-cpu-layers``
    -> the parsed subset, or the pin-budget pick for ``auto`` (the rest stay on the GPU offload/PCIe path). Otherwise none.
    """
    if config.moe_strategy == "cpu":
        return frozenset(range(num_moe_layers))
    spec = config.moe_cpu_layers
    if not spec or not is_offload_moe_strategy(config.moe_strategy):
        return frozenset()
    if spec.strip() == "auto":
        return _auto_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
    return _parse_cpu_layers_spec(spec, num_moe_layers)


def _decode_target(config: EngineConfig) -> str:
    """Where routed experts decode, from the flags alone: hybrid co-compute, the CPU executor for some or all layers, or the GPU slot cache."""
    if config.moe_strategy == "hybrid":
        return "hybrid"
    if config.moe_strategy == "cpu" or (config.moe_cpu_layers and is_offload_moe_strategy(config.moe_strategy)):
        return "cpu"
    return "gpu"


# expert activations the CPU MoE executor supports (csrc ActKind)
_CPU_MOE_ACTS = (
    "silu", "swish", "gelu", "gelu_tanh", "gelu_pytorch_tanh", "swigluoai",
    "swiglu_clamp",
)


def _cpu_moe_executor_viable(model_config) -> bool:
    """Whether an automatic CPU-decode decision may target the CPU MoE executor.

    A default boot must degrade to GPU offload instead of crashing in CpuMoeExecutor after the whole load; explicit cpu/hybrid/--moe-cpu-layers picks still fail loudly."""
    from freetoken.moe.cpu_executor import compiled_extension_supports

    try:
        from freetoken.kernel import _cpu_moe
    except ImportError:
        return False
    act = getattr(model_config, "hidden_act", "silu")
    moe_wfmt = getattr(model_config, "moe_weight_format", None)
    if act not in _CPU_MOE_ACTS and moe_wfmt != "mxfp4":
        return False
    if moe_wfmt != "mxfp4" and not compiled_extension_supports(act):
        return False
    expert_quant = getattr(model_config, "expert_quant", "none")
    fmt = expert_quant if expert_quant != "none" else (moe_wfmt or "bf16")
    if fmt == "gguf":
        from freetoken.kernel import ggml_cpu

        return fmt in _cpu_moe.weight_formats() and ggml_cpu.select() is not None
    return fmt == "mxfp4" or fmt in _cpu_moe.weight_formats()


def _pin_budget_bytes(reserved: int = 0) -> int | None:
    """Bytes this process can still safely cudaHostRegister, or None when the platform does not cap pinning (plain Linux).

    WSL's WDDM-backed CUDA caps pinning near half of RAM, shared across processes -- budget 40%. FREETOKEN_PIN_BUDGET_GB overrides anywhere. ``reserved`` subtracts host bytes already pinned outside the expert banks (qwen4_exp's PLE table)."""
    if env := os.environ.get("FREETOKEN_PIN_BUDGET_GB"):
        cap = int(float(env) * 2**30)
    elif not hasattr(os, "uname") or "microsoft" not in os.uname().release.lower():  # WSL kernel tag
        return None
    else:
        cap = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") * 0.4)
    return max(0, cap - reserved)


def _bank_bytes(config: EngineConfig, method=None, layer_methods=None) -> int | None:
    from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

    return ftw_bank_bytes(config.model_path) or bank_bytes_estimate(config.model_config, method, layer_methods)


def _pin_hint(reserved: int) -> str:
    if _pin_budget_bytes(reserved) is None:
        return "the expert banks need more page-locked host RAM than this host has; free host RAM or serve a smaller model"
    return (
        "pass --moe-cpu-layers auto to lock the layers over the pin budget for CPU decode, "
        "or --moe-cpu-layers <count|fraction|ids> to choose them yourself"
    )


def _check_pin_budget(config: EngineConfig, *, reserved: int, method=None, layer_methods=None) -> None:
    """Stop a plain offload boot whose banks exceed a known pin budget before any bank is read."""
    if config.moe_cpu_layers or config.moe_strategy not in ("offload", "hybrid"):
        return
    budget = _pin_budget_bytes(reserved)
    bank_bytes = _bank_bytes(config, method, layer_methods) if budget is not None else None
    if bank_bytes and bank_bytes > budget:
        raise ValueError(
            f"expert banks need {bank_bytes / 2**30:.1f} GiB of pinned host RAM but the pin budget is "
            f"{budget / 2**30:.1f} GiB (WSL caps CUDA pinning; FREETOKEN_PIN_BUDGET_GB overrides); {_pin_hint(reserved)}"
        )


def _auto_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """Pick CPU (locked) MoE layers for ``--moe-cpu-layers auto``: none while the banks fit the pin budget.

    Locks just enough head+tail layers: per-layer decode miss rates are U-shaped, so the ends are the cheapest to move off the slot cache."""
    bank_bytes = _bank_bytes(config, method)
    if not bank_bytes:
        return frozenset()
    budget = _pin_budget_bytes(reserved)
    if budget is None or bank_bytes <= budget:
        return frozenset()
    if not _cpu_moe_executor_viable(config.model_config):
        raise ValueError(
            f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB exceed the "
            f"pin budget {budget / 2**30:.2f} GiB, but the CPU MoE executor cannot "
            f"serve this model (see --moe-strategy cpu requirements)"
        )
    n = min(num_moe_layers, math.ceil(num_moe_layers * (1 - budget / bank_bytes)))
    head = (n + 1) // 2
    ids = frozenset(range(head)) | frozenset(range(num_moe_layers - (n - head), num_moe_layers))
    logger.info_rank0(
        f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB > pin budget "
        f"{budget / 2**30:.2f} GiB; locking {n} head+tail MoE layers for CPU decode "
        f"({sorted(ids)})"
    )
    return ids


# MoE-only knobs and the value each resolves to on a dense model. moe_strategy is handled
# separately (its dense value is 'fused', but 'auto' resolves there without a warning).
_DENSE_MOE_SETTINGS = {
    "moe_cache_size": 0,
    "moe_cache_rate": None,
    "moe_cache_auto": False,
    "moe_cache_mem": None,
    "moe_cache_scope": "unified",
    "moe_cache_split": "equal",
    "moe_cpu_layers": None,
    "moe_cpu_threads": 0,
    "moe_hybrid_max_fetch": -1,
    "moe_locked_fetch": -1.0,
    "moe_locked_max_fetch": 8,
    "moe_prefill_overlap": True,
    "moe_prefill_hit_d2d": False,
    "expert_load": "auto",
}


def _adjust_ftw_quant_backend(model_path: str, quant_backend: QuantBackend) -> QuantBackend:
    """--quant-backend with an FTW checkpoint's packed expert kernel filled in where the flag leaves that table automatic.

    An entry that names another kernel is refused here, before any bank is read."""
    from freetoken.checkpoint.ftw import ftw_quant_format
    from freetoken.moe.legacy_format import kind_kernel_for

    with _weight_load_context():
        fmt = ftw_quant_format(model_path) if model_path else None
    if fmt is None:
        return quant_backend
    try:
        kind, kernel = kind_kernel_for(fmt)
    except KeyError:
        return quant_backend
    requested = quant_backend.select(LayerKind.MOE, kind)
    if requested == kernel:
        return quant_backend
    if requested != "auto":
        raise ValueError(
            f"the FTW checkpoint's expert banks were packed for {kind} / {kernel} but --quant-backend asks for "
            f"{requested}; drop the entry, or reconvert with ft checkpoint --quant-backend moe.{kind}={requested}"
        )
    return QuantBackend(quant_backend.items + (((LayerKind.MOE, kind), kernel),))


def offload_layer_methods(model) -> list | None:
    """The expert method of each offload MoE layer of ``model``, by MoE-layer id; None for models whose MoE layers carry none (GGUF)."""
    layers = [l for l in iter_offload_moe_layers(model) if getattr(l, "quant_method", None) is not None]
    if not layers:
        return None
    layers.sort(key=lambda layer: layer.layer_id)
    assert [layer.layer_id for layer in layers] == list(range(len(layers))), [layer.layer_id for layer in layers]
    return [layer.quant_method for layer in layers]


def shared_offload_method(model):
    """The expert method the offload MoE layers of ``model`` use, or None for models whose MoE layers carry none (GGUF).

    With experts of several formats (a checkpoint that keeps some layers unquantized) this is the format of the most
    layers; the cache then takes every layer's method (``offload_layer_methods``) and keeps one slot pool per format."""
    from freetoken.moe.expert_banks import method_groups

    methods = offload_layer_methods(model)
    if methods is None:
        return None
    groups = method_groups(methods)
    found = ", ".join(f"{m.kind} via {m.kernel.name}" + (f" on {len(ids)} layers" if len(groups) > 1 else "") for m, ids in groups)
    logger.info_rank0(f"MoE experts: {found}")
    return groups[0][0]


def _slot_limit(layer_methods) -> int | None:
    """The tightest slot cap of the layers' expert kernels (a pool never mixes kernels, but the limit is checked per pool against the largest)."""
    limits = [limit for limit in (m.slot_limit() for m in layer_methods) if limit is not None]
    return min(limits) if limits else None


def _check_layer_formats(banks, layer_methods) -> None:
    from freetoken.moe.legacy_format import legacy_format_for

    want = [legacy_format_for(m.kind, m.kernel.name) for m in layer_methods]
    have = banks.layer_formats or [banks.quant_format] * len(want)
    bad = [layer for layer, (w, h) in enumerate(zip(want, have)) if w != h]
    if bad:
        raise ValueError(
            f"expert banks of MoE layers {bad[:8]} were packed as {[have[l] for l in bad[:8]]} but the model binds "
            f"{[want[l] for l in bad[:8]]}; reconvert the checkpoint or select those kernels"
        )


def _meta_model(config: EngineConfig, decode_target: str):
    from freetoken.models import create_model
    from freetoken.utils.torch_utils import torch_dtype

    set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))
    object.__setattr__(config.model_config, "moe_strategy", config.moe_strategy)
    object.__setattr__(config.model_config, "decode_target", decode_target)
    with torch.device("meta"), torch_dtype(config.dtype):
        return create_model(config.model_config)


def offload_expert_methods(config: EngineConfig) -> tuple:
    """``(method, layer_methods)`` of ``config``'s model, from a meta-device build: the most common expert method and,
    for experts of several formats, one per MoE layer (else None).

    For tools that load expert banks without an engine (the FTW converter); they pack for GPU decode."""
    from freetoken.moe.expert_banks import is_mixed

    model = _meta_model(config, "gpu")
    layer_methods = offload_layer_methods(model)
    return shared_offload_method(model), (layer_methods if is_mixed(layer_methods) else None)


def meta_offload_layer_methods(config: EngineConfig, decode_target: str) -> list | None:
    """The expert method of each offload MoE layer of ``config``'s model, from a meta-device build for ``decode_target``; see ``offload_layer_methods``."""
    return offload_layer_methods(_meta_model(config, decode_target))


def offload_expert_method(config: EngineConfig):
    """The (most common) offload expert method of ``config``'s model; see ``offload_expert_methods``."""
    return offload_expert_methods(config)[0]


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    model_config = config.model_config
    if getattr(config, "spec_adaptive_k", False) and config.speculative_algorithm is None:
        raise ValueError("--spec-adaptive-k needs an explicit --speculative-algorithm")
    if getattr(config, "spec_offload", False) and config.speculative_algorithm is None:
        quant = str(getattr(model_config, "expert_quant", "none"))
        is_moe = bool(getattr(model_config, "is_moe", False))
        if is_moe and quant in ("nvfp4", "mxfp4"):
            override("speculative_algorithm", "mtp")
            override("speculative_num_steps", 8)
            logger.info_rank0("SpecOffload: NVFP4/MXFP4 MoE -> MTP k=8")
        elif not is_moe:
            override("speculative_algorithm", "mtp")
            override("speculative_num_steps", 4)
            logger.info_rank0("SpecOffload: dense -> MTP k=4")
        else:
            logger.warning_rank0(
                "SpecOffload: BF16/other expert format is not enabled (measured slower than "
                "plain offload); keeping speculative decoding off."
            )
    # Research-only telemetry switches. They are environment-gated so the default serving
    # path and the CLI surface stay unchanged; route histograms cannot be graph-captured
    # (the existing host scatter runs only in eager decode), so that mode disables graphs.
    if os.environ.get("FREETOKEN_MOE_TELEMETRY") == "1":
        override("moe_telemetry", True)
        override("moe_collect_stats", True)
    if os.environ.get("FREETOKEN_MOE_COLLECT_ROUTES") == "1":
        override("moe_collect_routes", True)
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)
    if getattr(config, "exact_batch_size", 0):
        n = int(config.exact_batch_size)
        if n < 1:
            raise ValueError("--exact-batch-size must be >= 1")
        override("max_running_req", n)
        override("cuda_graph_bs", [n])
        override("cuda_graph_max_bs", n)
        logger.info_rank0(f"Exact-batch-size mode: decode graph width forced to {n}")
        logger.warning_rank0(
            "--exact-batch-size makes shapes invariant but is not a general exactness "
            "guarantee: AIME-25 B=4 still diverges while code/math B<=4 passed. "
            "Validate every prompt set with --require-exact."
        )
    if getattr(config, "exact_concurrency", False):
        from freetoken.resource.capacity import exact_concurrency_recipe
        recipe = exact_concurrency_recipe(
            model_config=model_config,
            max_seq_len=int(config.max_seq_len),
            concurrency=int(config.max_running_req),
        )
        for name, value in recipe.items():
            override(name, value)
        logger.info_rank0(
            "Exact concurrency recipe: "
            + ", ".join(f"{k}={v!r}" for k, v in sorted(recipe.items()))
        )
        logger.warning_rank0(
            "--exact-concurrency is validated only on the measured prompt sets; "
            "prompts with different router near-ties can still diverge. Gate every run "
            "with concurrency_bench.py --require-exact."
        )
        quant = str(getattr(model_config, "expert_quant", "none"))
        if int(config.max_seq_len) > 8704 and (
            quant in ("nvfp4", "mxfp4") or int(config.max_running_req) > 2
        ):
            logger.warning_rank0(
                "--exact-concurrency has no validated 16K recipe for this model/batch; "
                "the overrides are the closest measured configuration, not an exact guarantee"
            )
    if getattr(config, "router_batch_invariant", False):
        os.environ["FREETOKEN_ROUTER_BATCH_INVARIANT"] = "1"
    if getattr(config, "capacity_autotune", False):
        from freetoken.resource.capacity import choose_capacity
        mc = model_config
        if (getattr(mc, "num_experts", 0) == 256 and getattr(mc, "num_layers", 0) == 40
                and getattr(mc, "model_type", "") in ("qwen3_5_moe", "qwen3_5_moe_text")):
            choice = choose_capacity(
                int(config.max_seq_len), concurrency=int(config.max_running_req)
            )
            override("memory_ratio", choice.memory_ratio)
            override("embed_weights", choice.embed_weights)
            logger.info_rank0(f"Capacity autotune: {choice.reason}")
        elif (getattr(mc, "num_experts", 0) == 512 and getattr(mc, "num_layers", 0) == 48
              and getattr(mc, "model_type", "") in ("qwen4_exp", "qwen4_exp_text")):
            # Measured on Qwen3.8-Flash-Next IQ2_XS, 4090 24 GiB, 4K decode:
            # 0.89 -> 153.8 tok/s, 0.88/0.90 -> 153.4/152.6, 0.85 -> 147.5.
            # Keep the 16K cell on the caller's value until it is measured.
            if int(config.max_seq_len) <= 8704:
                override("memory_ratio", 0.89)
                override("embed_weights", "host")
                logger.info_rank0(
                    "Capacity autotune: qwen4_exp 4K, concurrency="
                    f"{config.max_running_req}: ratio 0.89, embedding table in pinned host RAM"
                )
            else:
                logger.warning_rank0(
                    "--capacity-autotune has a measured qwen4_exp table only for 4K "
                    "(max_seq_len <= 8704); keeping the requested values"
                )
        else:
            logger.warning_rank0(
                "--capacity-autotune currently has a measured table only for the BF16 "
                "Qwen3.6-35B-A3B 24 GiB configuration; keeping the requested values"
            )
    if os.environ.get("FREETOKEN_MOE_ROUTE_TRACE") == "1":
        override("moe_telemetry", True)
        override("moe_collect_stats", True)
        override("moe_collect_routes", True)
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)
    single_stream_only = getattr(model_config, "single_stream_only", False)
    is_dsv4 = getattr(model_config, "dsv4_args", None) is not None
    is_dsv41 = getattr(model_config, "dsv41_args", None) is not None
    has_swa_attention = getattr(model_config, "has_swa_attention", False)
    has_linear_attention = getattr(model_config, "has_linear_attention", False)
    is_moe = getattr(model_config, "is_moe", False)
    expert_quant = getattr(model_config, "expert_quant", "none")

    if not is_moe:
        # A dense model has no routed experts: the MoE knobs are inert, and the offload family
        # is worse than inert -- engine init would build an expert cache for a model that has
        # none and abort startup (weights already resident) on an unrelated expert-source
        # error. Drop them at this one choke point, which the CLI and the programmatic
        # LLM(...) path both pass through. 'auto'/'fused' is the silent dense resolution;
        # anything else was asked for explicitly, so report what is being ignored.
        dropped = [
            f"{name}={getattr(config, name)!r}"
            for name, dense_value in _DENSE_MOE_SETTINGS.items()
            if getattr(config, name, dense_value) != dense_value
        ]
        if config.moe_strategy not in ("auto", "fused"):
            dropped.insert(0, f"moe_strategy={config.moe_strategy!r}")
        override("moe_strategy", "fused")
        for name, dense_value in _DENSE_MOE_SETTINGS.items():
            override(name, dense_value)
        if dropped:
            logger.warning_rank0(
                f"{getattr(model_config, 'model_type', 'model')} is a dense model (no routed "
                f"experts); ignoring MoE settings: {', '.join(dropped)}"
            )

    if single_stream_only:
        # The model runs one sequence at a time: it collapses the batch to one row and the
        # decode CUDA graph is captured at bs=1. Force the runtime knobs so the KV pool, page
        # table and graph capture all stay bs=1.
        if config.max_running_req != 1:
            override("max_running_req", 1)
        if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs >= 1:
            override("cuda_graph_bs", [1])
            override("cuda_graph_max_bs", 1)

    if config.cuda_graph_max_bs is None:
        override("cuda_graph_max_bs", config.max_running_req)

    if is_dsv4:
        _adjust_dsv4_config(config, override)
    if is_dsv41:
        _adjust_dsv41_config(config, override)

    if has_swa_attention:
        # Both SWA cache paths use the global-paged swa pool (page_size==1 only for now).
        if config.page_size != 1:
            raise ValueError(
                f"SWA models currently support only page_size=1, got {config.page_size}."
            )
        # naive keeps cache_type='naive' (NaivePrefixCache, no reuse) on the paged pool (==
        # sglang SWAChunkCache); radix materializes as swa_radix (SWARadixCache, cross-request
        # reuse == sglang SWARadixCache). Both allocate from the same swa pool + free out-of-window.
        if getattr(config, "cache_type", "radix") != "naive":
            if not 0.0 < config.swa_full_tokens_ratio <= 1.0:
                raise ValueError(
                    f"swa_full_tokens_ratio must be in (0, 1], got {config.swa_full_tokens_ratio}"
                )
            override("cache_type", "swa_radix")

    if has_linear_attention:
        override(
            "cache_type",
            _resolve_cache_type(True, getattr(config, "cache_type", "radix")),
        )

    # Type x backend capability matrix: resolve auto from the per-type priority
    # lists, then validate whatever is now selected (explicit or auto) -- every
    # comma part must serve every required type, with packages/arch available.
    required_attn_types = _required_attn_types(model_config)
    _dtype = getattr(config, "dtype", None)  # duck-typed test configs omit it
    if (
        required_attn_types & {AttnType.BSA, AttnType.QSA}
        and _dtype is not None
        and _dtype.itemsize != 2
    ):
        # Reject at config time: the BSA/QSA pool's own assert only fires after the
        # model is resident (and not at all under `python -O`).
        raise ValueError(
            f"--dtype {config.dtype}: block-sparse attention serves 16-bit "
            "compute only (the index slab budgets 2 bytes/token); use bfloat16 "
            "or float16."
        )
    if _dtype == torch.float16 and "mxfp8" in (
        getattr(model_config, "attn_quant", "none"),
        getattr(model_config, "dense_quant", "none"),
    ):
        # The MXFP8 GEMV folds the pow2-descaled fp8 weight into the activation
        # dtype; fp16's narrow exponent can overflow/flush what bf16 represents
        # exactly, and the combination was never numerically validated.
        raise ValueError(
            "--dtype float16 with MXFP8 resident weights is unsupported (the "
            "W8A16 fold is only validated exact in bfloat16); use bfloat16."
        )
    if _dtype == torch.float16 and getattr(getattr(model_config, "quant", None), "weight_scales", False):
        # GGUF NVFP4 results are stored in the activation dtype before weight_scale_2 (~1e-4) multiplies them, which overflows fp16.
        raise ValueError("--dtype float16 with NVFP4 GGUF weight scales is unsupported (the unscaled results overflow float16); use bfloat16.")
    _validate_kv_format(config, model_config)
    if config.attention_backend == "auto":
        override(
            "attention_backend",
            _resolve_auto_attention_backend(required_attn_types, getattr(config, "kv_format", NONE)),
        )
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
    _validate_attention_backend_choice(config, override, required_attn_types)
    if getattr(config, "speculative_algorithm", None) is not None:
        _adjust_spec_config(config, override, is_dsv4 or is_dsv41 or has_swa_attention)

    if config.moe_cache_rate is not None:
        total_experts = config.model_config.num_moe_layers * config.model_config.num_experts
        override("moe_cache_size", math.ceil(total_experts * config.moe_cache_rate))

    # The CPU MoE executor supports the silu/gelu family plus the clamped
    # swigluoai (csrc ActKind; "gpt_oss_swiglu" rides inside the mxfp4 kernel and
    # swigluoai the generic GEMV epilogue). A model with any other expert
    # activation cannot decode on the CPU: reject an explicit cpu/hybrid pick at
    # config time.
    # hidden_act (the dense activation) stands proxy for the expert activation --
    # true for every in-tree model. mxfp4 experts pass regardless: their act runs
    # inside the mxfp4 kernel, not the generic epilogue.
    _cpu_moe_act_ok = getattr(model_config, "hidden_act", "silu") in _CPU_MOE_ACTS or (
        getattr(model_config, "moe_weight_format", None) == "mxfp4"
    )
    if (
        is_moe
        and not _cpu_moe_act_ok
        and (config.moe_strategy in ("cpu", "hybrid") or config.moe_cpu_layers)
    ):
        asked = (
            f"--moe-cpu-layers={config.moe_cpu_layers!r}"
            if config.moe_strategy not in ("cpu", "hybrid")
            else f"--moe-strategy {config.moe_strategy!r}"
        )
        raise ValueError(
            f"{asked}: the CPU MoE executor does not support this model's expert "
            f"activation {getattr(model_config, 'hidden_act', None)!r}; drop the flag "
            "and let every layer decode on the GPU offload path instead."
        )

    if is_moe and config.moe_strategy == "auto":
        # A MoE model always defaults to the offload family: experts stream from pinned host
        # banks into an auto-sized GPU slot cache, which is the only default that serves a model
        # bigger than the GPU. The resident 'fused' path (every expert format but
        # DeepSeek-V4's) is still reachable, but only when asked for explicitly
        # -- auto never picks it, because nothing here knows whether the experts would fit in
        # HBM and a wrong guess is a weight-load OOM rather than a slower-but-working run.
        default_backend = "offload"
        # Unified memory (GB10/DGX Spark, Jetson): there is no host/device boundary, so
        # the offload family stages and gathers between two names for the same DRAM (on
        # GB10 this added a measured ~130 s stall to every request, #369). Resident
        # experts are the safe default here, not the risky one: the model and its banks
        # page from the same pool, so the "wrong guess = weight-load OOM" rationale above
        # does not apply. Only formats the resident path
        # can actually hold take this branch; the rest stay on offload as before.
        unified_memory = _is_unified_memory_gpu()
        if unified_memory and _fused_resident_ok(model_config):
            default_backend = "fused"
            logger.info_rank0(
                "Unified-memory GPU detected; auto-selecting 'fused' MoE strategy "
                "(resident experts) instead of offload"
            )
            # the cache sizing flags get their own warning in the 'fused' block below
            inert = [flag for flag, on in (
                (f"--moe-cpu-layers={config.moe_cpu_layers}", config.moe_cpu_layers),
                ("--moe-prefill-hit-d2d", config.moe_prefill_hit_d2d),
                ("--disable-moe-prefill-overlap", not config.moe_prefill_overlap),
            ) if on]
            if inert:
                logger.warning_rank0(
                    f"Unified-memory GPU serves MoE experts resident; ignoring {', '.join(inert)} "
                    "(use --moe-strategy offload to keep the offload flags)"
                )
                override("moe_cpu_layers", None)
        override("moe_strategy", default_backend)
        logger.info_rank0(f"Auto-selected MoE strategy: {config.moe_strategy}")

        if (
            is_offload_moe_strategy(config.moe_strategy)
            and config.moe_cache_size <= 0
            and config.moe_cache_rate is None
            and config.moe_cache_mem is None
            and not getattr(config, "moe_cache_auto", False)
        ):
            # args.py's "no sizing flag -> default --moe-cache-auto" only fires when the
            # backend is already offload-family at *parse* time. A bare `ft serve <FTW MoE
            # checkpoint>` (no --moe-strategy, no cache flags) still has moe_strategy=="auto" at
            # parse time -- the auto -> offload/cpu/hybrid resolution above is the first point
            # the concrete backend is known, so mirror the same default here: no sizing flag
            # was given, so let the scheduler resolve the cache size from free VRAM instead of
            # failing the _require_offload_cache_size guard with size=0.
            override("moe_cache_auto", True)
            logger.info_rank0(
                "No MoE cache sizing flag given; defaulting to --moe-cache-auto for "
                f"auto-selected strategy {config.moe_strategy!r}"
            )

    if (
        is_moe
        and config.moe_strategy == "offload"
        and _is_unified_memory_gpu()
        and _fused_resident_ok(model_config)
    ):
        # An explicit offload pick is honored, but on unified memory the user is paying
        # for copies between two names for the same DRAM; say so once at config time.
        logger.warning_rank0(
            "--moe-strategy offload on a unified-memory GPU: expert 'streaming' copies "
            "DRAM to DRAM (there is no PCIe link to overlap it with). If the model fits, "
            "--moe-strategy fused avoids the slot-cache machinery entirely."
        )

    if is_moe and config.moe_strategy == "fused":
        # An explicit 'fused' keeps the experts resident, so there is no slot cache to size. The
        # sizing flags no longer redirect the backend, so ignore them here and say so -- the
        # geometry the user asked for is what runs. Report the flag actually passed: --moe-cache-
        # rate was already folded into moe_cache_size above, and the sizing flags are mutually exclusive.
        if config.moe_cache_rate:
            inert = f"--moe-cache-rate={config.moe_cache_rate}"
        elif config.moe_cache_size:
            inert = f"--moe-cache-size={config.moe_cache_size}"
        elif config.moe_cache_mem is not None:
            inert = f"--moe-cache-mem={config.moe_cache_mem}"
        elif getattr(config, "moe_cache_auto", False):
            inert = "--moe-cache-auto"
        else:
            inert = None
        if inert:
            logger.warning_rank0(
                f"MoE backend 'fused' keeps its experts resident; ignoring {inert} "
                "(use --moe-strategy offload to serve experts from a slot cache)"
            )
            override("moe_cache_size", 0)
            override("moe_cache_rate", None)
            override("moe_cache_mem", None)
            override("moe_cache_auto", False)

    if is_moe and config.moe_strategy == "cpu":
        # CPU-compute decode keeps experts in host RAM and computes them on the CPU;
        # the GPU only holds the two-layer prefill double buffer. So the slot cache is
        # fixed at exactly two expert layers (prefill overlap requires >= 2*num_experts)
        # and --moe-cache-size / --moe-cache-auto / --moe-cache-rate do not apply.
        num_experts = config.model_config.num_experts
        if getattr(config, "moe_cache_auto", False):
            override("moe_cache_auto", False)
        override("moe_cache_mem", None)
        override("moe_cache_size", 2 * num_experts)
        override("moe_prefill_overlap", True)
        logger.info_rank0(
            f"MoE backend 'cpu': decode computes experts on CPU; GPU keeps a "
            f"two-layer prefill buffer (moe_cache_size={2 * num_experts})"
        )

    if (
        is_moe
        and expert_quant not in _RESIDENT_EXPERT_QUANTS
        and not is_offload_moe_strategy(config.moe_strategy)
    ):
        raise ValueError(
            f"{expert_quant} experts require --moe-strategy offload or cpu, "
            f"got {config.moe_strategy!r}"
        )

    if is_moe and config.moe_cpu_layers and config.moe_strategy not in ("offload", "hybrid"):
        # the layer split needs the offload host banks + slot cache; 'cpu' already runs every layer on CPU, 'fused' keeps experts resident on the GPU (no host banks)
        raise ValueError(
            "--moe-cpu-layers requires --moe-strategy offload or hybrid (got "
            f"{config.moe_strategy!r}); use --moe-strategy cpu to run all layers on CPU"
        )

    if is_moe and config.moe_cpu_layers and config.moe_cpu_layers.strip() != "auto":
        if not _parse_cpu_layers_spec(config.moe_cpu_layers, model_config.num_moe_layers):
            override("moe_cpu_layers", None)

    if is_moe:
        object.__setattr__(model_config, "moe_strategy", config.moe_strategy)
        object.__setattr__(model_config, "decode_target", _decode_target(config))

    if getattr(config, "embed_weights", "gpu") == "auto":
        from freetoken.zip_config import zipinfer_active

        if (
            zipinfer_active()
            and is_moe
            and is_offload_moe_strategy(config.moe_strategy)
            and not _is_unified_memory_gpu()
            and not getattr(model_config, "tie_word_embeddings", False)
            and getattr(config, "online_quant", None) is None
            and not getattr(config, "use_dummy_weight", False)
        ):
            override("embed_weights", "host")
            logger.info_rank0(
                "ZipInfer auto-selected --embed-weights host (untied MoE offload -> +~1 GiB VRAM for GPU expert slots)"
            )
        else:
            override("embed_weights", "gpu")

    # Must stay LAST: page_size is only final here (_adjust_dsv4_config sets P=128, the
    # TRTLLM block sets 64). Also covers the programmatic LLM(...) path that bypasses parse_args.
    if config.num_token_override is not None:
        if config.num_page_override is not None:
            raise ValueError("--num-tokens and --num-pages are mutually exclusive")
        if config.num_token_override % config.page_size != 0:
            raise ValueError(
                f"--num-tokens {config.num_token_override} is not a multiple of the resolved "
                f"page size {config.page_size}; nearest valid values: "
                f"{config.num_token_override // config.page_size * config.page_size} or "
                f"{(config.num_token_override // config.page_size + 1) * config.page_size}"
            )
        override("num_page_override", config.num_token_override // config.page_size)

    # The rope cos/sin table covers rotary_config.table_positions, and neither rope kernel
    # bounds-checks the position it gathers with -- a longer ceiling reads past the table.
    # DSV4 is exempt: it sizes its own table from the resolved max_seq_len (_adjust_dsv4_config).
    rotary = getattr(model_config, "rotary_config", None)
    seq_override = getattr(config, "max_seq_len_override", None)
    if seq_override is not None and rotary is not None and not (is_dsv4 or is_dsv41):
        if seq_override > rotary.table_positions:
            raise ValueError(
                f"--max-seq-len-override {seq_override} exceeds the model's "
                f"rope table ({rotary.table_positions} positions). Serving past it would read "
                "out of bounds; extend the rope with --hf-overrides (YaRN rope_parameters) instead."
            )

    # The startup ServerArgs dump is the *requested* config, printed in the frontend process
    # before any of the resolution above ran -- so "moe_strategy='auto'" is all it can say. This
    # is the one line that reports what actually runs, for every path (explicit backends never
    # hit an "Auto-selected ..." log at all).
    resolved = [
        f"attention_backend={config.attention_backend!r}",
        f"cache_type={getattr(config, 'cache_type', 'radix')!r}",
        f"page_size={config.page_size}",
    ]
    if is_moe:
        resolved.insert(0, f"moe_strategy={config.moe_strategy!r}")
    logger.info_rank0(f"Resolved config: {', '.join(resolved)}")
