"""Pure-CPU unit tests for ZipInfer low-VRAM (12/16/24 GiB) & constrained-RAM (32/64/128 GiB)
compatibility planner (0 GPU required)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from freetoken.zipinfer_profile import HostHardware, ModelSummary, resolve_zipinfer_plan  # noqa: E402


def _q27_dense() -> ModelSummary:
    return ModelSummary(
        name="Qwen3.8-27B", is_moe=False, num_layers=64, num_attn_layers=16,
        num_experts=0, topk=0, hidden_size=5120, intermediate_size=17408,
        dtype="bf16", raw_weights_gib=52.0,
    )


def _q4_moe() -> ModelSummary:
    return ModelSummary(
        name="Qwen4-35B-A3B", is_moe=True, num_layers=40, num_attn_layers=10,
        num_experts=256, topk=8, hidden_size=2048, intermediate_size=512,
        dtype="bf16", raw_weights_gib=65.2, ple_gib=38.2, is_sparse_qsa=True,
    )


def _q38_flash() -> ModelSummary:
    return ModelSummary(
        name="Qwen3.8-Flash-Next", is_moe=True, num_layers=48, num_attn_layers=12,
        num_experts=512, topk=10, hidden_size=2560, intermediate_size=640,
        dtype="bf16", raw_weights_gib=225.0, ple_gib=95.4, is_sparse_qsa=True,
    )


def test_dense_vram_scaling_12_16_24():
    m = _q27_dense()
    p24 = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=128), target_ctx=4096, concurrency=1, enable_green_pd=True)
    p16 = resolve_zipinfer_plan(m, HostHardware(vram_gib=16, host_ram_gib=64, sm_count=76), target_ctx=16384, concurrency=2)
    p12 = resolve_zipinfer_plan(m, HostHardware(vram_gib=12, host_ram_gib=32, sm_count=46), target_ctx=4096, concurrency=1)

    assert p24.env["FREETOKEN_ZIPMP_MODE"] == "zipscale"
    assert p24.env["FREETOKEN_ZIPMP_STREAM_LOAD"] == "1"
    assert p24.green_pd_split == (80, 48)
    assert p24.resident_dense_layers > p16.resident_dense_layers > p12.resident_dense_layers >= 4
    assert p12.warnings, "32 GiB host RAM with 52 GiB dense should emit tight-RAM notice"


def test_moe_low_vram_and_constrained_ram_and_1m_context():
    m = _q4_moe()
    # 24 GiB + 256 GiB RAM at 4K -> hybrid + vram_zip
    p_4k = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), target_ctx=4096, concurrency=1)
    assert p_4k.moe_strategy == "hybrid"
    assert p_4k.kv_tier == "vram_zip"
    assert p_4k.spec_recommended is True

    # 24 GiB at 1M context -> auto host_zip + Layer-First + TC PageMax + ZipAct
    p_1m = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), target_ctx=1048576, concurrency=1)
    assert p_1m.kv_tier == "host_zip"
    assert p_1m.env["FREETOKEN_Q38_LAYER_FIRST_PREFILL"] == "1"
    assert p_1m.env["FREETOKEN_Q38_TC_PAGEMAX"] == "1"
    assert p_1m.env["FREETOKEN_Q38_ZIP_ACT"] == "1"

    # Low VRAM 16 GiB + constrained 64 GiB RAM + B=8 -> auto compressed offload + host_zip + gate spec OFF
    p_low = resolve_zipinfer_plan(m, HostHardware(vram_gib=16, host_ram_gib=64, sm_count=76, cpu_cores=16), target_ctx=65536, concurrency=8, enable_green_pd=True)
    assert p_low.moe_strategy == "offload"
    assert p_low.kv_tier == "host_zip"
    assert p_low.spec_recommended is False
    assert p_low.green_pd_split is not None and p_low.green_pd_split[1] >= 48


def test_datacenter_gpu_fallback():
    m = _q38_flash()
    p_h100 = resolve_zipinfer_plan(m, HostHardware(vram_gib=80, host_ram_gib=512, sm_count=132, compute_capability=(9, 0)), target_ctx=65536, concurrency=4)
    assert p_h100.env["FREETOKEN_ZIPMP_MODE"] == "dualspw_g256"
    assert p_h100.env["FREETOKEN_Q38_ZIP_BF16_MOE"] == "1"


if __name__ == "__main__":
    test_dense_vram_scaling_12_16_24()
    test_moe_low_vram_and_constrained_ram_and_1m_context()
    test_datacenter_gpu_fallback()
    print("[PASS] All ZipInfer hardware auto-compatibility & low-VRAM/RAM tests passed!")
