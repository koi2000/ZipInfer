"""ZipInfer Unified Runtime Configuration — Single Source of Truth.

Eliminates sprawling per-kernel environment variables. By default (``ZIPINFER_MODE=auto``),
ZipInfer automatically activates every proven, hardware-matched lossless kernel for the
loaded model and GPU architecture with ZERO manual flags required:

  - ``ZIPINFER_MODE=auto`` (default):
      Full single-GPU lossless stack auto-matched to model + GPU:
        * OS-ZipFloat 11.47 b/w dense & MoE 2-blob compression + register-fused GEMV/TC
        * ZipScale-FP16 (SM86/SM89/SM120 330T HMMA.F16.F16) Dense + Grouped MoE Prefill
          (or ZipMP-4Pipe on datacenter SM80/SM90)
        * ZipKV4 tiered VRAM / Pinned-Host KV cache (QSA & GQA with num_kv_heads in {2,4,8})
        * Zero-Buffer AVX2 Hybrid MoE + bandwidth-matched PCIe/CPU fetch split
        * Zip-TC16 multi-token deduplicated MoE & Dense Small-M Tensor Core kernels
        * Single-Copy CertLOD-ZipFloat 248K-vocab exact Top-1 LM-Head pruning
        * Bimodal GDN-Horizon Tensor-Core parallel-chunk GDN prefill
        * Exact algebraic ZipFold RMSNorm weight folding (where applicable)
        * Layer-First Prefill + ZipAct + SuperBatch on long cold prompts
  - ``ZIPINFER_MODE=deterministic``:
      0-ULP batch-invariant INT8 TC (ZipDet) + batch-invariant router + pure-GPU MoE offload
      + OS-ZipFloat + ZipKV4.
  - ``ZIPINFER_MODE=off``:
      Pure upstream FreeToken baseline (all ZipInfer kernels disabled for clean A/B benchmarking).

Optional power-user knobs (all auto-resolved when unset):
  - ``ZIPINFER_CACHE_DIR`` : MoE 2-blob cache path or ``memory`` for 0 B disk footprint
  - ``ZIPINFER_KV_TIER``   : ``auto`` (default) | ``vram_zip`` | ``host_zip`` | ``off``
  - ``ZIPINFER_GREEN_PD``  : ``off`` (default) | ``auto`` | ``<S_P>:<S_D>`` (CUDA 13 Green Context PD)

Legacy ``FREETOKEN_*`` environment variables remain honored as explicit per-kernel ablation
overrides when set in ``os.environ``, without ever being required in normal operation.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off", "none", "disabled"})
_VALID_TOP_MODES = frozenset({"auto", "deterministic", "off"})


def _parse_override(env_name: str) -> bool | None:
    """Return explicit True/False if a legacy override env var is set, else None."""
    raw = os.environ.get(env_name)
    if raw is None or raw.strip() == "":
        return None
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    return None


def zipinfer_mode() -> str:
    """Resolve top-level mode: 'auto' (default), 'deterministic', or 'off'."""
    raw = os.environ.get("ZIPINFER_MODE", "").strip().lower()
    if raw in ("off", "0", "false", "no", "baseline", "disabled"):
        return "off"
    if raw in ("deterministic", "det", "zipdet"):
        return "deterministic"
    if raw in ("auto", "on", "1", "true", "yes", "full", ""):
        # Honor legacy FREETOKEN_ZIPMP_MODE=zipdet if explicitly set without ZIPINFER_MODE
        if os.environ.get("FREETOKEN_ZIPMP_MODE", "").strip().lower() == "zipdet":
            return "deterministic"
        return "auto"
    raise ValueError(
        f"Unsupported ZIPINFER_MODE={raw!r} (expected one of: {', '.join(sorted(_VALID_TOP_MODES))})"
    )


def zipinfer_active() -> bool:
    return zipinfer_mode() != "off"


def zipinfer_deterministic() -> bool:
    return zipinfer_mode() == "deterministic"


@lru_cache(maxsize=8)
def _gpu_has_2x_fp16_tc_idx(device_index: int) -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        cc = torch.cuda.get_device_capability(device_index)
        return cc in ((8, 6), (8, 9), (12, 0))
    except Exception:
        return False


def gpu_has_2x_fp16_tc(device_index: int | None = None) -> bool:
    """Return True on consumer Ada/Ampere/Blackwell GPUs with 2x HMMA.F16.F16 (SM86/SM89/SM120)."""
    if device_index is None:
        try:
            import torch

            device_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        except Exception:
            device_index = 0
    return _gpu_has_2x_fp16_tc_idx(int(device_index))


def compute_prefill_mode(device_index: int | None = None) -> str:
    """Resolve active compressed-linear compute kernel mode."""
    raw_top = os.environ.get("ZIPINFER_MODE", "").strip().lower()
    mode = zipinfer_mode()
    # Explicit ZIPINFER_MODE=off or deterministic always wins over any inherited FREETOKEN_ZIPMP_MODE.
    if raw_top and mode == "off":
        return "bf16"
    if raw_top and mode == "deterministic":
        return "zipdet"
    explicit = os.environ.get("FREETOKEN_ZIPMP_MODE", "").strip().lower()
    if explicit:
        return explicit
    if mode == "off":
        return "bf16"
    if mode == "deterministic":
        return "zipdet"
    return "zipscale" if gpu_has_2x_fp16_tc(device_index) else "dualspw_g256"


def compute_prefill_enabled() -> bool:
    ov = _parse_override("FREETOKEN_ZIPMP")
    if ov is not None:
        return ov
    return zipinfer_active()


def moe_zip_blob_enabled() -> bool:
    ov = _parse_override("FREETOKEN_Q38_ZIP_BF16_MOE")
    if ov is not None:
        return ov
    return zipinfer_active()


def moe_prefill_accel_enabled() -> bool:
    ov = _parse_override("FREETOKEN_ZIPMP_MOE")
    if ov is not None:
        return ov
    if not zipinfer_active() or zipinfer_deterministic():
        return False
    return True


def moe_superbatch_enabled_cfg() -> bool:
    ov = _parse_override("FREETOKEN_ZIPMP_MOE_SUPERBATCH")
    if ov is not None:
        return ov
    return zipinfer_active() and not zipinfer_deterministic()


def dense_zip_enabled(family: str = "any") -> bool:
    """Check whether OS-ZipFloat dense weight compression is enabled for the given model family."""
    if family == "qwen4":
        ov = _parse_override("FREETOKEN_Q38_ZIP_MEGA")
        if ov is not None:
            return ov
        ov2 = _parse_override("FREETOKEN_Q38_ZIP_DENSE")
        if ov2 is not None:
            return ov2
    elif family == "qwen36":
        ov = _parse_override("FREETOKEN_Q36_ZIP_DENSE")
        if ov is not None:
            return ov
    elif family == "generic_dense":
        ov = _parse_override("FREETOKEN_ZIPMP_DENSE_ZF")
        if ov is not None:
            return ov
        ov2 = _parse_override("FREETOKEN_ZIPMP_SWAP")
        if ov2 is not None:
            return ov2
    return zipinfer_active()


def dense_swap_zip_enabled() -> bool:
    ov = _parse_override("FREETOKEN_ZIPMP_SWAP")
    if ov is not None:
        return ov
    return zipinfer_active()


def dense_stream_load_enabled() -> bool:
    ov = _parse_override("FREETOKEN_ZIPMP_STREAM_LOAD")
    if ov is not None:
        return ov
    return zipinfer_active()


def kv_tier_setting(legacy_env: str) -> str:
    """Resolve KV compression tier: 'auto', 'vram_zip', 'host_zip', or '' (off)."""
    legacy = os.environ.get(legacy_env, "").strip().lower()
    if legacy:
        return "" if legacy in _FALSE else legacy
    top = os.environ.get("ZIPINFER_KV_TIER", "").strip().lower()
    if top:
        return "" if top in _FALSE else top
    return "auto" if zipinfer_active() else ""


def unified_vmm_enabled() -> bool:
    """Enable CUDA VMM Unified Dynamic KV+MoE Buffer Pool under ZIPINFER_MODE=auto/deterministic.

    Automatically stays off when an explicit static KV tier (``vram_zip``/``host_zip``/``raw_host``/``off``)
    is requested via ``ZIPINFER_KV_TIER`` or legacy ``FREETOKEN_Q38_ZIP_KV`` / ``FREETOKEN_Q36_ZIP_KV``,
    allowing clean A/B comparisons without introducing any extra environment variable.
    """
    if not zipinfer_active():
        return False
    for key in ("ZIPINFER_KV_TIER", "FREETOKEN_Q38_ZIP_KV", "FREETOKEN_Q36_ZIP_KV"):
        val = os.environ.get(key, "").strip().lower()
        if val and val != "auto":
            return False
    return True


def decode_overlap_enabled_cfg() -> bool:
    ov = _parse_override("FREETOKEN_Q38_DECODE_OVERLAP")
    if ov is not None:
        return ov
    return zipinfer_active()


def verify_opt_enabled_cfg() -> bool:
    ov = _parse_override("FREETOKEN_Q38_VERIFY_OPT")
    if ov is not None:
        return ov
    return zipinfer_active()


def tc_pagemax_enabled_cfg() -> bool:
    ov = _parse_override("FREETOKEN_Q38_TC_PAGEMAX")
    if ov is not None:
        return ov
    return zipinfer_active()


def layer_first_enabled_cfg(family: str = "qwen4") -> bool:
    env_name = "FREETOKEN_Q36_LAYER_FIRST" if family == "qwen36" else "FREETOKEN_Q38_LAYER_FIRST_PREFILL"
    ov = _parse_override(env_name)
    if ov is not None:
        return ov
    return zipinfer_active()


def zip_act_enabled_cfg() -> bool:
    ov = _parse_override("FREETOKEN_Q38_ZIP_ACT")
    if ov is not None:
        return ov
    return zipinfer_active()


def certlod_lmhead_enabled() -> bool:
    """Single-copy CertLOD-ZipFloat exact Top-1 248K-vocab LM-Head pruning."""
    ov = _parse_override("ZIPINFER_CERTLOD")
    if ov is not None:
        return ov
    return zipinfer_active()


def gdn_horizon_enabled() -> bool:
    """Bimodal SM89 Tensor-Core GDN-Horizon parallel-chunk prefill."""
    ov = _parse_override("ZIPINFER_GDN_HORIZON")
    if ov is not None:
        return ov
    return zipinfer_active() and not zipinfer_deterministic()


def zipfold_enabled() -> bool:
    """Exact algebraic RMSNorm weight folding into OS-ZipFloat linear projections."""
    ov = _parse_override("ZIPINFER_ZIPFOLD")
    if ov is not None:
        return ov
    return zipinfer_active()


def zipfp8_pcie_enabled() -> bool:
    """Link-only ZipFP8-Pair5 PCIe compression for FP8 offloaded weights."""
    ov = _parse_override("ZIPINFER_FP8_LINK")
    if ov is not None:
        return ov
    return zipinfer_active()


def zip_tc_gemm_enabled_cfg() -> bool:
    """Register-fused Small-M Tensor Core ZipFloat GEMM (default ON under ZipInfer)."""
    ov = _parse_override("FREETOKEN_Q38_ZIP_TC_GEMM")
    if ov is not None:
        return ov
    return zipinfer_active()


def tc16_moe_enabled_cfg() -> bool:
    """Deduplicated multi-token TC16 MoE expert kernel (default ON under ZipInfer)."""
    ov = _parse_override("FREETOKEN_Q38_TC16_MOE")
    if ov is not None:
        return ov
    return zipinfer_active()


def zip_l2_persist_enabled_cfg() -> bool:
    """Hardware L2 cache persistence window for GDN states (opt-in until A/B proven)."""
    ov = _parse_override("FREETOKEN_ZIP_L2_PERSIST")
    if ov is not None:
        return ov
    return False


def moe_prefill_hit_d2d_enabled() -> bool:
    """Serve cache-resident MoE experts via 1000 GB/s VRAM D2D instead of re-streaming over PCIe."""
    ov = _parse_override("ZIPINFER_MOE_HIT_D2D")
    if ov is not None:
        return ov
    return zipinfer_active()


def moe_agent_sparse_prefill_enabled() -> bool:
    """Agent-aware 2-tier sparse MoE delta prefill (cache-preserving T<=16 + active-only T<=E)."""
    ov = _parse_override("ZIPINFER_AGENT_SPARSE_PREFILL")
    if ov is not None:
        return ov
    return zipinfer_active() and not zipinfer_deterministic()


def zipscale_fp8_enabled(device_index: int | None = None) -> bool:
    """Power-of-2 exponent-anchored FP8-acc-FP16 (660T on consumer SM89/SM120) under ZIPINFER_MODE=auto."""
    return zipinfer_active() and not zipinfer_deterministic() and gpu_has_2x_fp16_tc(device_index)


def zip_cache_dir() -> str:
    raw = os.environ.get("ZIPINFER_CACHE_DIR", "").strip()
    if raw:
        return raw
    legacy = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", "").strip()
    if legacy:
        return legacy
    return os.path.join(os.path.expanduser("~"), ".cache", "freetoken", "zf_bf16_cache")


def green_pd_spec() -> str:
    raw = os.environ.get("ZIPINFER_GREEN_PD", "").strip().lower()
    if raw:
        return "" if raw in _FALSE else raw
    legacy = os.environ.get("FREETOKEN_ZIPMP_GREEN_PD", "").strip().lower()
    if legacy:
        return "" if legacy in _FALSE else legacy
    return ""


def model_zip_family(model: Any, config: Any) -> str:
    """Classify a loaded FreeToken model into its unified ZipInfer dense-compression family."""
    mcfg = getattr(config, "model_config", config)
    mtype = str(getattr(mcfg, "model_type", "") or "").lower()
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", None)
    if mtype in ("qwen4_exp", "qwen3_next", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text") or (
        inner is not None and hasattr(inner, "hyper_connection_mixer")
    ):
        return "qwen4"
    num_experts = int(getattr(mcfg, "num_experts", 0) or 0)
    if num_experts > 1 and (mtype in ("qwen3_5_moe", "qwen3_5_moe_text") or "qwen3_5" in type(lm).__name__.lower()):
        return "qwen36"
    return "generic_dense"


__all__ = [
    "certlod_lmhead_enabled",
    "compute_prefill_enabled",
    "compute_prefill_mode",
    "decode_overlap_enabled_cfg",
    "dense_stream_load_enabled",
    "dense_swap_zip_enabled",
    "dense_zip_enabled",
    "gdn_horizon_enabled",
    "gpu_has_2x_fp16_tc",
    "green_pd_spec",
    "kv_tier_setting",
    "layer_first_enabled_cfg",
    "model_zip_family",
    "moe_agent_sparse_prefill_enabled",
    "moe_prefill_accel_enabled",
    "moe_prefill_hit_d2d_enabled",
    "moe_superbatch_enabled_cfg",
    "moe_zip_blob_enabled",
    "tc16_moe_enabled_cfg",
    "tc_pagemax_enabled_cfg",
    "unified_vmm_enabled",
    "verify_opt_enabled_cfg",
    "zip_act_enabled_cfg",
    "zip_cache_dir",
    "zip_l2_persist_enabled_cfg",
    "zip_tc_gemm_enabled_cfg",
    "zipscale_fp8_enabled",
    "zipfold_enabled",
    "zipfp8_pcie_enabled",
    "zipinfer_active",
    "zipinfer_deterministic",
    "zipinfer_mode",
]
