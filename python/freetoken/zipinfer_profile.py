"""ZipInfer Hardware-Aware Auto-Compatibility & Serving Profile Resolver.

Automatically adapts ZipInfer's unified single-GPU lossless stack across:
  - GPU VRAM tiers: 12 GiB (RTX 4070), 16 GiB (RTX 4080/4070 TiS), 24 GiB (RTX 4090), 32+ GiB.
  - Host RAM budgets: 32 GiB, 64 GiB, 128 GiB, 256+ GiB (auto-enabling Disk PLE, compressed-only
    offload vs. zero-buffer AVX2 hybrid MoE, and KV tier spillover to avoid OS OOM).
  - Context lengths (4K .. 1M) & concurrencies (B = 1 .. 16).
  - GPU architectures: consumer SM86/SM89/SM120 (2x HMMA.F16.F16 via ZipScale-FP16) vs.
    datacenter SM80/SM90 (OS-ZipFloat + ZipMP-4Pipe + ZipKV + SM-rebalanced Green Contexts).

Zero GPU required to solve profiles; integrates directly with ``freetoken.zip_planner``.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from freetoken.zip_planner import (
    PlannerModelSpec,
    TierHardware,
    default_spec_for_gqa,
    default_spec_for_qsa,
    predict_slot_capacity,
    resolve_prefetch_k_from_spec,
    solve_kv_tier,
)


@dataclass(frozen=True)
class HostHardware:
    vram_gib: float = 24.0
    host_ram_gib: float = 128.0
    sm_count: int = 128
    compute_capability: tuple[int, int] = (8, 9)
    cpu_cores: int = 32
    cpu_isa: str = "avx2"
    pcie_gbs: float = 24.5
    mem_ratio: float = 0.85

    @property
    def usable_vram_gib(self) -> float:
        return self.vram_gib * self.mem_ratio

    @property
    def has_2x_fp16_tc(self) -> bool:
        """Consumer Ada (SM89), Ampere (SM86), and Blackwell consumer (SM120) have 2x HMMA.F16.F16."""
        return self.compute_capability in ((8, 6), (8, 9), (12, 0))


@dataclass(frozen=True)
class ModelSummary:
    name: str
    is_moe: bool
    num_layers: int
    num_attn_layers: int
    num_experts: int
    topk: int
    hidden_size: int
    intermediate_size: int
    dtype: str  # "bf16" | "fp8"
    raw_weights_gib: float
    ple_gib: float = 0.0
    is_sparse_qsa: bool = False
    has_vision: bool = False
    has_gdn: bool = False
    is_qwen_hybrid_moe: bool = False
    max_position_embeddings: int = 131072


@dataclass
class ZipInferPlan:
    model: ModelSummary
    hardware: HostHardware
    target_ctx: int
    concurrency: int
    env: dict[str, str]
    cli_flags: list[str]
    kv_tier: str
    moe_strategy: str
    resident_dense_layers: int | None
    staged_dense_layers: int | None
    predicted_moe_slots: int | None
    prefetch_k: int
    green_pd_split: tuple[int, int] | None
    spec_recommended: bool
    spec_reason: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.name,
            "vram_gib": self.hardware.vram_gib,
            "usable_vram_gib": round(self.hardware.usable_vram_gib, 2),
            "host_ram_gib": self.hardware.host_ram_gib,
            "cpu_cores": self.hardware.cpu_cores,
            "cpu_isa": self.hardware.cpu_isa,
            "target_ctx": self.target_ctx,
            "concurrency": self.concurrency,
            "kv_tier": self.kv_tier,
            "moe_strategy": self.moe_strategy,
            "resident_dense_layers": self.resident_dense_layers,
            "staged_dense_layers": self.staged_dense_layers,
            "predicted_moe_slots": self.predicted_moe_slots,
            "prefetch_k": self.prefetch_k,
            "green_pd_split": list(self.green_pd_split) if self.green_pd_split else None,
            "spec_recommended": self.spec_recommended,
            "spec_reason": self.spec_reason,
            "env": self.env,
            "cli_flags": self.cli_flags,
            "warnings": self.warnings,
        }


def detect_host_ram_gib() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        return round((pages * psize) / (1024.0 ** 3), 1)
    except Exception:
        return 64.0


def detect_cpu_isa() -> str:
    """Detect best supported x86-64 CPU MoE SIMD tier from /proc/cpuinfo (pure Python, zero GPU).

    Honors ``FREETOKEN_CPU_MOE_SCALAR`` and ``FREETOKEN_CPU_MOE_ISA`` downward caps to match
    ``csrc/cpu_moe/common.h:pick_isa()``.
    """
    tiers = ("scalar", "sse2", "sse42", "avx2", "avx512f", "avx512bf16")
    best = "scalar"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].strip().split())
                    if "sse2" in flags:
                        best = "sse2"
                    if best == "sse2" and {"ssse3", "sse4_1", "sse4_2"}.issubset(flags):
                        best = "sse42"
                    if {"avx2", "fma"}.issubset(flags):
                        best = "avx2"
                    if best == "avx2" and "avx512f" in flags:
                        best = "avx512f"
                    if best == "avx512f" and "avx512_bf16" in flags:
                        best = "avx512bf16"
                    break
    except OSError:
        best = "sse2"
    if os.getenv("FREETOKEN_CPU_MOE_SCALAR"):
        return "scalar"
    cap = (os.getenv("FREETOKEN_CPU_MOE_ISA") or "").strip().lower()
    if cap == "sse4.2":
        cap = "sse42"
    elif cap == "avx512":
        cap = "avx512f"
    if cap in tiers and tiers.index(cap) < tiers.index(best):
        return cap
    return best


def detect_physical_cpu_cores() -> int:
    """Return physical CPU core count (excluding SMT hyperthreads) on Linux, falling back cleanly."""
    try:
        pairs: set[tuple[str, str]] = set()
        base = Path("/sys/devices/system/cpu")
        for cpu_dir in base.glob("cpu[0-9]*"):
            pkg_p = cpu_dir / "topology" / "physical_package_id"
            core_p = cpu_dir / "topology" / "core_id"
            if pkg_p.is_file() and core_p.is_file():
                pairs.add((pkg_p.read_text().strip(), core_p.read_text().strip()))
        if pairs:
            return len(pairs)
    except Exception:
        pass
    return max(1, (os.cpu_count() or 16) // 2)


def infer_model_summary_from_config(model_path: str | Path) -> ModelSummary:
    """Inspect a HuggingFace checkpoint's config.json (pure CPU, no weight reads)."""
    mp = Path(model_path)
    cfg_path = mp / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found under {mp}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)

    arch = (cfg.get("architectures") or [""])[0]
    num_layers = int(tcfg.get("num_hidden_layers", 32))
    hidden = int(tcfg.get("hidden_size", 4096))
    inter = int(tcfg.get("intermediate_size", hidden * 4))
    num_experts = int(tcfg.get("num_experts", tcfg.get("num_local_experts", 0)))
    topk = int(tcfg.get("num_experts_per_tok", 0))
    is_moe = num_experts > 1

    quant_cfg = cfg.get("quantization_config") or tcfg.get("quantization_config") or {}
    qmethod = str(quant_cfg.get("quant_method", "")).lower()
    dtype = "fp8" if ("fp8" in qmethod or "fp8" in mp.name.lower()) else "bf16"
    bpe = 1.0 if dtype == "fp8" else 2.0

    # Attention layer types (hybrid GDN + QSA/GQA vs pure attention)
    layer_types = tcfg.get("layer_types") or []
    if layer_types:
        num_attn_layers = sum(1 for lt in layer_types if "linear" not in str(lt).lower() and "gdn" not in str(lt).lower())
        has_gdn = num_attn_layers < num_layers
    else:
        num_attn_layers = num_layers
        has_gdn = ("qwen3_5" in arch.lower()) or ("qwen4" in arch.lower())
    is_sparse_qsa = ("qwen4" in arch.lower()) or ("qsa" in json.dumps(tcfg).lower()) or ("flash-next" in mp.name.lower())
    has_vision = bool(cfg.get("vision_config") or cfg.get("vision_n_layers"))
    is_qwen_hybrid_moe = is_moe and (
        is_sparse_qsa
        or ("qwen3_5" in arch.lower())
        or ("qwen3.6" in mp.name.lower())
        or ("qwen3.5" in mp.name.lower())
    )

    # Estimate raw weight & PLE footprint cleanly from architecture dimensions
    vocab_size = int(tcfg.get("vocab_size", 248320))
    ple_gib = 0.0
    if is_moe:
        moe_inter = int(tcfg.get("moe_intermediate_size", 512))
        expert_params = num_layers * num_experts * 3 * hidden * moe_inter
        dense_params = num_layers * (6 * hidden * hidden) + vocab_size * hidden * 2
        raw_gib = (expert_params + dense_params) * bpe / (1024.0 ** 3)
        if "qwen4" in arch.lower() or "qwen4" in mp.name.lower() or "flash-next" in mp.name.lower():
            ple_dim = int(tcfg.get("ple_dim", tcfg.get("per_layer_embed_dim", 0)))
            if ple_dim > 0:
                ple_gib = (num_layers * vocab_size * ple_dim * bpe) / (1024.0 ** 3)
            elif num_experts >= 512:
                ple_gib = 95.4 if dtype == "bf16" else 47.8
            elif is_sparse_qsa:
                ple_gib = 38.2 if dtype == "bf16" else 19.1
    else:
        layer_params = 4 * hidden * hidden + 3 * hidden * inter
        raw_gib = (num_layers * layer_params + vocab_size * hidden * 2) * bpe / (1024.0 ** 3)

    max_pos = int(tcfg.get("max_position_embeddings", cfg.get("max_position_embeddings", 131072)) or 131072)

    return ModelSummary(
        name=mp.name,
        is_moe=is_moe,
        num_layers=num_layers,
        num_attn_layers=max(1, num_attn_layers),
        num_experts=num_experts,
        topk=topk,
        hidden_size=hidden,
        intermediate_size=inter,
        dtype=dtype,
        raw_weights_gib=round(raw_gib, 2),
        ple_gib=round(ple_gib, 2),
        is_sparse_qsa=is_sparse_qsa,
        has_vision=has_vision,
        has_gdn=has_gdn,
        is_qwen_hybrid_moe=is_qwen_hybrid_moe,
        max_position_embeddings=max_pos,
    )


def _select_green_pd_split(sm_count: int, is_moe: bool, concurrency: int) -> tuple[int, int]:
    """Compute SM-rebalanced Green Context (S_P, S_D) avoiding the 32-SM compressed-decode ALU cliff.

    CUDA Green Contexts require SM counts to align cleanly to architecture granularity (8 SMs on SM89).
    """
    gran = 8
    if sm_count < 48:
        sp = (sm_count // 2 // gran) * gran
        return max(gran, sp), max(gran, sm_count - max(gran, sp))
    if is_moe or concurrency >= 4:
        # 50:50 split (e.g. 64:64 on 128-SM RTX 4090) avoids the ALU cliff under multi-user / MoE decode
        sd = max(48, ((sm_count // 2) // gran) * gran)
        sd = min(sd, ((sm_count - gran) // gran) * gran)
        sp = ((sm_count - sd) // gran) * gran
        return max(gran, sp), sd
    # Interactive dense B=1..2: 62.5:37.5 split (80:48 on 128-SM RTX 4090) keeps >=48 decode SMs
    sd = max(48, int(round(sm_count * 0.375 / gran)) * gran)
    sd = min(sd, ((sm_count - gran) // gran) * gran)
    sp = ((sm_count - sd) // gran) * gran
    return max(gran, sp), sd


def _build_moe_planner_spec(m: ModelSummary) -> PlannerModelSpec:
    is_bf16 = m.dtype == "bf16"
    if m.is_sparse_qsa:
        return default_spec_for_qsa(m.num_attn_layers, is_bf16=is_bf16)
    return default_spec_for_gqa(m.num_attn_layers)


def resolve_zipinfer_plan(
    model: ModelSummary,
    hw: HostHardware,
    *,
    target_ctx: int | None = None,
    concurrency: int = 1,
    enable_green_pd: bool = False,
    enable_spec: bool = False,
    cache_dir: str = "~/.cache/freetoken/zf_bf16_cache",
    cache_type: str = "radix",
    multimodal: bool = True,
    mm_encoder_weights: str = "auto",
    deterministic: bool = False,
    enable_l2_persist: bool = False,
    kv_tier_override: str | None = None,
) -> ZipInferPlan:
    """Resolve optimal single-GPU ZipInfer runtime settings for ANY VRAM/RAM/context/concurrency envelope."""
    resolved_ctx = (
        int(target_ctx)
        if (target_ctx is not None and int(target_ctx) > 0)
        else int(model.max_position_embeddings)
    )
    env: dict[str, str] = {}
    cli_flags: list[str] = [
        "--memory-ratio", f"{hw.mem_ratio:.2f}",
        "--cache-type", cache_type,
        "--enable-cache-report",
        "--enable-timings-report",
    ]
    warnings: list[str] = []

    # 0. Multimodal encoder placement: host-streamed on <=24 GiB cards keeps ~0 GiB persistent VRAM
    # while preserving full Vision/Audio input capability; GPU-resident on >=32 GiB cards.
    if not multimodal:
        cli_flags.append("--text-model-only")
    elif model.has_vision:
        enc_dev = mm_encoder_weights if mm_encoder_weights in ("host", "gpu") else ("host" if hw.vram_gib <= 24.5 else "gpu")
        cli_flags.extend(["--mm-encoder-weights", enc_dev, "--mm-embed-cache-device", "cpu"])

    # 0b. ZipL2 hardware L2 persistence window for hybrid GDN models (30L/36L/48L recurrent states)
    if enable_l2_persist and (model.has_gdn or model.is_sparse_qsa) and hw.compute_capability >= (8, 0):
        env["FREETOKEN_ZIP_L2_PERSIST"] = "1"

    # 1. Unified single-knob ZipInfer mode (auto-selects all proven kernels for this GPU & model!)
    env["ZIPINFER_MODE"] = "deterministic" if deterministic else "auto"
    if deterministic:
        cli_flags.append("--router-batch-invariant")
    elif model.dtype == "bf16" and not hw.has_2x_fp16_tc:
        warnings.append(
            f"Compute capability SM{hw.compute_capability[0]}{hw.compute_capability[1]} lacks 2x HMMA.F16.F16; "
            "ZipInfer auto-routes prefill to ZipMP-4Pipe while keeping 30% OS-ZipFloat VRAM/PCIe savings."
        )

    green_split = _select_green_pd_split(hw.sm_count, model.is_moe, concurrency) if enable_green_pd else None
    if green_split is not None:
        env["ZIPINFER_GREEN_PD"] = f"{green_split[0]}:{green_split[1]}"

    # 2A. Dense Model Plan (Streaming Compressed Residency + Dynamic Layer-Swap)
    if not model.is_moe:
        comp_factor = 0.715 if model.dtype == "bf16" else 1.0  # 11.47 / 16 bits
        comp_total_gib = model.raw_weights_gib * comp_factor
        embed_head_gib = min(2.75, max(1.2, model.raw_weights_gib * 0.055))
        per_layer_comp_gib = max(0.05, (comp_total_gib - embed_head_gib) / max(1, model.num_layers))

        kv_gib_per_1k = 0.064 * (max(1, model.num_attn_layers) / 16.0)
        kv_gib = max(0.6, (concurrency * resolved_ctx / 1024.0) * kv_gib_per_1k + 0.35)
        draft_gib = 1.4 if enable_spec else 0.0
        rt_gib = 1.75
        swap_scratch_gib = 1.05 if comp_total_gib > hw.usable_vram_gib * 0.75 else 0.0
        avail_for_layers = max(0.0, hw.usable_vram_gib - embed_head_gib - swap_scratch_gib - kv_gib - draft_gib - rt_gib)
        resident_layers = min(model.num_layers, max(0, int(math.floor(avail_for_layers / per_layer_comp_gib))))
        staged_layers = model.num_layers - resident_layers

        if staged_layers > 0:
            env["FREETOKEN_DENSE_STAGE_LAYERS"] = f"last:{staged_layers}"
            cli_flags.extend(["--embed-weights", "host"])
            host_need_gib = staged_layers * per_layer_comp_gib + 4.0
            if host_need_gib > hw.host_ram_gib * 0.82:
                warnings.append(
                    f"Tight host RAM ({hw.host_ram_gib:.0f} GiB vs ~{host_need_gib:.1f} GiB compressed staged layers); "
                    "keep swap/NVMe backing available and cap concurrency."
                )

        spec_rec = True
        spec_reason = "Dense layer-swap amortizes PCIe sweeps across accepted tokens across all concurrencies (B=1..8)."
        dense_kv_tier = "auto" if model.dtype == "bf16" else "off"
        return ZipInferPlan(
            model=model,
            hardware=hw,
            target_ctx=resolved_ctx,
            concurrency=concurrency,
            env=env,
            cli_flags=cli_flags,
            kv_tier=dense_kv_tier,
            moe_strategy="none",
            resident_dense_layers=resident_layers,
            staged_dense_layers=staged_layers,
            predicted_moe_slots=None,
            prefetch_k=0,
            green_pd_split=green_split,
            spec_recommended=spec_rec,
            spec_reason=spec_reason,
            warnings=warnings,
        )

    # 2B. MoE Model Plan (Unified CUDA VMM Pool by default; static tiering only when explicitly requested or non-VMM)
    spec = _build_moe_planner_spec(model)
    comp_ratio = 1.39 if model.dtype == "bf16" else 1.14
    vit_host_gib = 0.85 if (multimodal and model.has_vision and hw.vram_gib <= 24.5) else 0.0
    vit_vram_gib = 0.14 if (multimodal and model.has_vision and hw.vram_gib <= 24.5) else (0.95 if (multimodal and model.has_vision) else 0.0)
    comp_host_gib = model.raw_weights_gib / comp_ratio + vit_host_gib

    # Host RAM + CPU ISA/core gating:
    # - Hybrid CPU MoE needs RAM headroom (+24 GiB) and enough SIMD throughput to help PCIe.
    # - With SSE2/SSE4.2 SIMD + device-side small-miss PCIe gating, >=8 physical cores safely
    #   matches or beats pure-GPU offload (>=1.0x everywhere, 1.4x-6.5x on high-miss workloads).
    # - Pure scalar (no SIMD) needs >=24 cores; fewer cores or tight RAM fall back to 0T offload.
    # - Deterministic mode stays on pure-GPU offload to avoid dynamic LRU CPU/GPU rounding drift.
    isa_norm = (hw.cpu_isa or "avx2").strip().lower()
    is_scalar_only = ("scalar" in isa_norm) and ("sse" not in isa_norm) and ("avx" not in isa_norm)
    min_hybrid_cores = 24 if is_scalar_only else 8
    hybrid_ram_ok = (hw.host_ram_gib >= comp_host_gib + 24.0) and (hw.cpu_cores >= min_hybrid_cores)
    moe_strategy = "offload" if deterministic else ("hybrid" if hybrid_ram_ok else "offload")
    if moe_strategy == "hybrid":
        # ISA-aware auto worker count matching cpu_executor.resolve_threads_and_affinity(0):
        # - No-AVX (SSE2/SSE4.2, ALU-bound): use up to N_phys - reserve for max 128-bit SIMD ALU throughput.
        # - AVX2/AVX-512 on many-core (>=48C): CCD-spread 40T on 64C saturates DRAM BW while freeing
        #   headroom cores for CUDA driver, flag coordinator, and PLE disk pread pool.
        is_noavx_plan = ("avx" not in isa_norm) and any(t in isa_norm for t in ("scalar", "sse2", "sse42"))
        reserve = 2 if hw.cpu_cores <= 10 else (3 if hw.cpu_cores <= 16 else 4)
        if (not is_noavx_plan) and hw.cpu_cores >= 48:
            cpu_threads = min(hw.cpu_cores - reserve, max(32, (hw.cpu_cores * 5) // 8))
        else:
            cpu_threads = max(6, hw.cpu_cores - reserve)
    else:
        cpu_threads = 0
    if deterministic:
        warnings.append(
            "Deterministic dense-TC mode enabled (--deterministic): sets ZIPINFER_MODE=deterministic "
            "(ZipDet 0-ULP dense TC linear GEMMs + --router-batch-invariant + pure-GPU MoE offload + "
            "per-image ViT encode + ZipMP MoE disabled; note: LRU-cached offloaded MoEs can still "
            "exhibit 1-ULP BF16 accumulation drift while active experts warm into GPU cache)."
        )
    elif not hybrid_ram_ok:
        warnings.append(
            f"Constrained host RAM/CPU ({hw.host_ram_gib:.0f} GiB RAM, {hw.cpu_cores} cores, isa={isa_norm} vs "
            f"~{comp_host_gib:.1f} GiB compressed MoE): selecting compressed-only 0T offload + Disk PLE."
        )

    tier_hw = TierHardware(
        vram_usable_gib=max(4.0, hw.usable_vram_gib - vit_vram_gib),
        pcie_gbs=hw.pcie_gbs,
        cpu_threads=cpu_threads,
    )
    draft_gib = 1.2 if enable_spec else 0.0
    explicit_kv = (kv_tier_override or "").strip().lower()
    use_unified_vmm = (
        explicit_kv in ("", "auto", "vmm_hybrid")
        and hw.compute_capability >= (8, 0)
        and (model.is_sparse_qsa or model.is_qwen_hybrid_moe)
    )

    if use_unified_vmm:
        # Unified CUDA VMM pools ALL free GPU VRAM as dynamic 2 MiB slabs across MoE experts & KV pages
        # (zero static KV-vs-MoE carving, zero ZIPINFER_KV_TIER override, full native context backing in Pinned Host RAM!).
        ov_host_fixed_gib = 1.6 if model.is_sparse_qsa else 0.0
        kv_host_need_gib = spec.kv_1m_comp_gib * (resolved_ctx / 1_048_576.0) + ov_host_fixed_gib
        ram_for_kv_gib = max(0.5, (hw.host_ram_gib - comp_host_gib - 8.0) * 0.55)
        eff_ctx = resolved_ctx
        if kv_host_need_gib > ram_for_kv_gib and resolved_ctx > 16384:
            usable_host_kv = max(0.25, ram_for_kv_gib - ov_host_fixed_gib)
            est_ctx = int((usable_host_kv / max(spec.kv_1m_comp_gib, 1e-6)) * 1_048_576.0)
            eff_ctx = max(8192, min(resolved_ctx, (est_ctx // 4096) * 4096))
            warnings.append(
                f"Host RAM ({hw.host_ram_gib:.0f} GiB vs ~{comp_host_gib:.1f} GiB compressed MoE) caps "
                f"UnifiedVMM pinned host KV backing to ~{eff_ctx:,} tokens (model native {resolved_ctx:,})."
            )
        kv_tier = "vmm_hybrid"
        init_kv_vram_gib = (2 * 2 * model.num_attn_layers * 2.0) / 1024.0 + (0.03 if model.is_sparse_qsa else 0.064)
        idx_vram_gib = spec.idx_1m_comp_gib * (eff_ctx / 1_048_576.0)
        rem_vram_gib = (
            tier_hw.vram_usable_gib
            - spec.fixed_rt_gib
            - draft_gib
            - concurrency * spec.state_per_req_gib
            - spec.dense_comp_gib
            - idx_vram_gib
            - init_kv_vram_gib
        )
        pred_slots = max(0, int(rem_vram_gib / (spec.expert_slot_mib / 1024.0)))
        if pred_slots < 512:
            warnings.append(
                f"Tight VRAM ({hw.vram_gib:.0f} GiB -> ~{pred_slots} initial MoE slots at B={concurrency}); "
                "UnifiedVMM will protect min_moe_slots and spill cold KV pages to Pinned Host RAM."
            )
        prefetch_k, _, _ = resolve_prefetch_k_from_spec(
            tier_hw,
            spec,
            ctx_len=min(eff_ctx, 32768),
            moe_strategy=moe_strategy,
            kv_tier="vram_zip",
            verify_width=(4 if enable_spec else 1),
            batch_size=concurrency,
        )
        plan_ctx = eff_ctx
    else:
        plan_ctx = resolved_ctx
        if explicit_kv in ("vram_zip", "host_zip", "raw_host", "off"):
            kv_tier = explicit_kv
        else:
            kv_tier = solve_kv_tier(
                tier_hw,
                spec,
                ctx_len=plan_ctx,
                moe_strategy=moe_strategy,
                batch_size=concurrency,
                verify_width=(4 if enable_spec else 1),
                draft_gib=draft_gib,
            )
        pred_slots = predict_slot_capacity(
            tier_hw, spec, ctx_len=plan_ctx, kv_tier=kv_tier, batch_size=concurrency, draft_gib=draft_gib
        )
        if explicit_kv == "" and pred_slots < 512:
            warnings.append(
                f"Very tight VRAM ({hw.vram_gib:.0f} GiB -> ~{pred_slots} MoE slots at ctx={plan_ctx}, B={concurrency}); "
                "forcing host_zip KV tier to preserve GPU expert cache slots."
            )
            kv_tier = "host_zip"
            pred_slots = predict_slot_capacity(
                tier_hw, spec, ctx_len=plan_ctx, kv_tier=kv_tier, batch_size=concurrency, draft_gib=draft_gib
            )
        prefetch_k, _, _ = resolve_prefetch_k_from_spec(
            tier_hw,
            spec,
            ctx_len=plan_ctx,
            moe_strategy=moe_strategy,
            kv_tier=kv_tier,
            verify_width=(4 if enable_spec else 1),
            batch_size=concurrency,
        )

    if model.dtype == "bf16":
        if model.is_sparse_qsa or model.is_qwen_hybrid_moe or model.hidden_size in (2048, 2560):
            cache_val = cache_dir if cache_dir.strip().lower() in ("memory", "none", "off", "ram") else os.path.expanduser(cache_dir)
            if cache_val != os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"):
                env["ZIPINFER_CACHE_DIR"] = cache_val
        else:
            env["FREETOKEN_ZIPFLOAT_H2D"] = "1"
    if not use_unified_vmm and kv_tier and kv_tier != "auto":
        env["ZIPINFER_KV_TIER"] = kv_tier

    cli_flags.extend([
        "--moe-strategy", moe_strategy,
        "--moe-cache-auto",
        "--embed-weights", "host",
    ])
    if not use_unified_vmm:
        kv_reserve = max(4096, min(1_048_576, concurrency * plan_ctx + concurrency * 512))
        cli_flags.extend(["--kv-reserve-tokens", str(kv_reserve)])
    if model.ple_gib > 0:
        cli_flags.extend(["--ple-backend", "disk"])
    if moe_strategy == "hybrid":
        cli_flags.extend(["--moe-cpu-threads", str(cpu_threads)])

    # Concurrency-gated speculation rule from frontier 256E/512E MoE evaluation
    spec_rec = concurrency <= 2
    spec_reason = (
        "Recommended at B<=2 (1.6x-2.2x decode speedup)."
        if spec_rec
        else "Gate OFF at B>=4 on 256E/512E offloaded MoE to prevent multi-token expert-cache thrashing."
    )

    return ZipInferPlan(
        model=model,
        hardware=hw,
        target_ctx=plan_ctx,
        concurrency=concurrency,
        env=env,
        cli_flags=cli_flags,
        kv_tier=kv_tier,
        moe_strategy=moe_strategy,
        resident_dense_layers=None,
        staged_dense_layers=None,
        predicted_moe_slots=pred_slots,
        prefetch_k=prefetch_k,
        green_pd_split=green_split,
        spec_recommended=spec_rec,
        spec_reason=spec_reason,
        warnings=warnings,
    )
