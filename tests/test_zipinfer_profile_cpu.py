"""Pure-CPU unit tests for ZipInfer low-VRAM (12/16/24 GiB), constrained-RAM (32/64/128 GiB),
multimodal, agent radix cache, ZipL2, ByteWeave H2D, and deterministic mode planner (0 GPU required)."""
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
        dtype="bf16", raw_weights_gib=52.0, has_vision=True, has_gdn=True,
    )


def _q4_moe() -> ModelSummary:
    return ModelSummary(
        name="Qwen4-35B-A3B", is_moe=True, num_layers=40, num_attn_layers=10,
        num_experts=256, topk=8, hidden_size=2048, intermediate_size=512,
        dtype="bf16", raw_weights_gib=65.2, ple_gib=38.2, is_sparse_qsa=True,
        has_vision=True, has_gdn=True, is_qwen_hybrid_moe=True,
    )


def _q38_flash() -> ModelSummary:
    return ModelSummary(
        name="Qwen3.8-Flash-Next", is_moe=True, num_layers=48, num_attn_layers=12,
        num_experts=512, topk=10, hidden_size=2560, intermediate_size=640,
        dtype="bf16", raw_weights_gib=225.0, ple_gib=95.4, is_sparse_qsa=True,
        has_vision=True, has_gdn=True, is_qwen_hybrid_moe=True,
    )


def _generic_bf16_moe() -> ModelSummary:
    return ModelSummary(
        name="Generic-MoE-128E", is_moe=True, num_layers=32, num_attn_layers=32,
        num_experts=128, topk=8, hidden_size=4096, intermediate_size=1024,
        dtype="bf16", raw_weights_gib=96.0, is_sparse_qsa=False,
        has_vision=False, has_gdn=False, is_qwen_hybrid_moe=False,
    )


def test_dense_vram_scaling_12_16_24():
    m = _q27_dense()
    p24 = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=128), target_ctx=4096, concurrency=1, enable_green_pd=True)
    p16 = resolve_zipinfer_plan(m, HostHardware(vram_gib=16, host_ram_gib=64, sm_count=76), target_ctx=16384, concurrency=2)
    p12 = resolve_zipinfer_plan(m, HostHardware(vram_gib=12, host_ram_gib=32, sm_count=46), target_ctx=4096, concurrency=1)

    assert p24.env["FREETOKEN_ZIPMP_MODE"] == "zipscale"
    assert p24.env["FREETOKEN_ZIPMP_STREAM_LOAD"] == "1"
    assert "FREETOKEN_ZIP_L2_PERSIST" not in p24.env  # opt-in only!
    p24_l2 = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=128), target_ctx=4096, concurrency=1, enable_l2_persist=True)
    assert p24_l2.env["FREETOKEN_ZIP_L2_PERSIST"] == "1"
    assert "--memory-ratio" in p24.cli_flags
    assert "--mm-encoder-weights" in p24.cli_flags
    assert "--text-model-only" not in p24.cli_flags
    assert p24.green_pd_split == (80, 48)
    assert p24.resident_dense_layers > p16.resident_dense_layers > p12.resident_dense_layers >= 4
    assert p12.warnings, "32 GiB host RAM with 52 GiB dense should emit tight-RAM notice"


def test_moe_low_vram_and_constrained_ram_and_1m_context():
    m = _q4_moe()
    p_4k = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), target_ctx=4096, concurrency=1)
    assert p_4k.moe_strategy == "hybrid"
    assert p_4k.kv_tier == "vram_zip"
    assert p_4k.spec_recommended is True
    assert "FREETOKEN_ZIP_L2_PERSIST" not in p_4k.env
    assert "--moe-cache-auto" in p_4k.cli_flags
    assert "--ple-backend" in p_4k.cli_flags

    p_1m = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), target_ctx=1048576, concurrency=1)
    assert p_1m.kv_tier == "host_zip"
    assert p_1m.env["FREETOKEN_Q38_LAYER_FIRST_PREFILL"] == "1"
    assert p_1m.env["FREETOKEN_Q38_TC_PAGEMAX"] == "1"
    assert p_1m.env["FREETOKEN_Q38_ZIP_ACT"] == "1"

    p_low = resolve_zipinfer_plan(m, HostHardware(vram_gib=16, host_ram_gib=64, sm_count=76, cpu_cores=16), target_ctx=65536, concurrency=8, enable_green_pd=True)
    assert p_low.moe_strategy == "offload"
    assert p_low.kv_tier == "host_zip"
    assert p_low.spec_recommended is False
    assert p_low.green_pd_split is not None and p_low.green_pd_split[1] >= 48


def test_datacenter_deterministic_and_byteweave_generic():
    m = _q38_flash()
    p_h100 = resolve_zipinfer_plan(m, HostHardware(vram_gib=80, host_ram_gib=512, sm_count=132, compute_capability=(9, 0)), target_ctx=65536, concurrency=4, cache_dir="memory")
    assert p_h100.env["FREETOKEN_ZIPMP_MODE"] == "dualspw_g256"
    assert p_h100.env["FREETOKEN_Q38_ZIP_BF16_MOE"] == "1"
    assert p_h100.env["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] == "memory"

    p_det = resolve_zipinfer_plan(_q4_moe(), HostHardware(vram_gib=24, host_ram_gib=128), deterministic=True, multimodal=False)
    assert p_det.env["FREETOKEN_ZIPMP_MODE"] == "zipdet"
    assert p_det.env["FREETOKEN_ZIPMP_MOE"] == "0"
    assert p_det.moe_strategy == "offload"
    assert "--router-batch-invariant" in p_det.cli_flags
    assert "--text-model-only" in p_det.cli_flags

    p_gen = resolve_zipinfer_plan(_generic_bf16_moe(), HostHardware(vram_gib=24, host_ram_gib=128))
    assert p_gen.env["FREETOKEN_ZIPFLOAT_H2D"] == "1"


def test_launcher_dry_run_redacts_api_key_and_respects_flags():
    import json
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "vision_config": {"depth": 24},
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "torch_dtype": "bfloat16",
                "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)],
                "qsa_num_heads": 16,
            },
        }
        (Path(td) / "config.json").write_text(json.dumps(cfg))
        out = subprocess.check_output(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "zipinfer_launch.py"),
                "--model", td,
                "--vram-gib", "24",
                "--host-ram-gib", "128",
                "--api-key", "super-secret-token-12345",
                "--deterministic",
                "--dry-run",
                "--json",
            ],
            text=True,
        )
        assert "super-secret-token-12345" not in out, "API key leaked in --dry-run JSON!"
        data = json.loads(out)
        assert "***" in data["cmd"]
        assert data["env"]["FREETOKEN_ZIPMP_MODE"] == "zipdet"
        assert data["env"]["FREETOKEN_ZIPMP_MOE"] == "0"
        assert "FREETOKEN_ZIP_L2_PERSIST" not in data["env"]


def test_launcher_build_launch_env_overrides_stale_env_and_trust_default():
    import importlib.util
    import os
    from freetoken.utils.hf import _trust_remote_code

    prev = os.environ.pop("FREETOKEN_TRUST_REMOTE_CODE", None)
    try:
        assert _trust_remote_code() is False, "FREETOKEN_TRUST_REMOTE_CODE must default to False"
    finally:
        if prev is not None:
            os.environ["FREETOKEN_TRUST_REMOTE_CODE"] = prev

    spec = importlib.util.spec_from_file_location("zipinfer_launch_mod", str(REPO_ROOT / "scripts" / "zipinfer_launch.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    stale_env = {
        "FREETOKEN_ZIP_L2_PERSIST": "1",
        "FREETOKEN_ZIPMP_MOE": "1",
        "FREETOKEN_ZIPMP_MOE_SUPERBATCH": "1",
        "FREETOKEN_ZIPMP_MODE": "zipscale",
        "FREETOKEN_Q38_ZIP_DENSE": "0",
    }
    p_det = resolve_zipinfer_plan(
        _q4_moe(),
        HostHardware(vram_gib=24, host_ram_gib=128, sm_count=128, compute_capability=(8, 9), cpu_cores=48),
        deterministic=True,
        enable_l2_persist=False,
    )
    out_env = mod.build_launch_env(
        stale_env,
        p_det.env,
        gpu=1,
        enable_l2=False,
        no_l2_persist=True,
        deterministic=True,
    )
    assert out_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert out_env["FREETOKEN_ZIP_L2_PERSIST"] == "0", out_env["FREETOKEN_ZIP_L2_PERSIST"]
    assert out_env["FREETOKEN_ZIPMP"] == "1"
    assert out_env["FREETOKEN_ZIPMP_MODE"] == "zipdet"
    assert out_env["FREETOKEN_ZIPMP_MOE"] == "0"
    assert out_env["FREETOKEN_Q38_ZIP_DENSE"] == "1"
    assert "FREETOKEN_ZIPMP_MOE_SUPERBATCH" not in out_env


if __name__ == "__main__":
    test_dense_vram_scaling_12_16_24()
    test_moe_low_vram_and_constrained_ram_and_1m_context()
    test_datacenter_deterministic_and_byteweave_generic()
    test_launcher_dry_run_redacts_api_key_and_respects_flags()
    test_launcher_build_launch_env_overrides_stale_env_and_trust_default()
    print("[PASS] All ZipInfer hardware auto-compatibility, multimodal, agent, redaction, env-precedence & trust tests passed!")
