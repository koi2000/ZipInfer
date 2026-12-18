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
        max_position_embeddings=1_048_576,
    )


def _q38_flash() -> ModelSummary:
    return ModelSummary(
        name="Qwen3.8-Flash-Next", is_moe=True, num_layers=48, num_attn_layers=12,
        num_experts=512, topk=10, hidden_size=2560, intermediate_size=640,
        dtype="bf16", raw_weights_gib=225.0, ple_gib=95.4, is_sparse_qsa=True,
        has_vision=True, has_gdn=True, is_qwen_hybrid_moe=True,
        max_position_embeddings=262_144,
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

    assert p24.env["ZIPINFER_MODE"] == "auto"
    assert p24.env["ZIPINFER_GREEN_PD"] == "80:48"
    assert len(p24.env) <= 4, f"Too many env vars emitted: {p24.env}"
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
    # Default plan (target_ctx=None): Unified CUDA VMM active, full 1M native context, zero static KV carve!
    p_default = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), concurrency=1)
    assert p_default.moe_strategy == "hybrid"
    assert p_default.kv_tier == "vmm_hybrid"
    assert p_default.target_ctx == 1_048_576
    assert p_default.env["ZIPINFER_MODE"] == "auto"
    assert "ZIPINFER_KV_TIER" not in p_default.env, f"Must not force static ZIPINFER_KV_TIER under UnifiedVMM: {p_default.env}"
    assert "--kv-reserve-tokens" not in p_default.cli_flags
    assert len(p_default.env) <= 2, f"Expected minimal env vars, got {p_default.env}"
    assert p_default.spec_recommended is True
    assert "FREETOKEN_ZIP_L2_PERSIST" not in p_default.env
    assert "--moe-cache-auto" in p_default.cli_flags
    assert "--ple-backend" in p_default.cli_flags

    # Qwen3.8-Flash-Next default unlocks full 262K native context under UnifiedVMM
    p_q38 = resolve_zipinfer_plan(_q38_flash(), HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64), concurrency=2)
    assert p_q38.kv_tier == "vmm_hybrid"
    assert p_q38.target_ctx == 262_144
    assert "ZIPINFER_KV_TIER" not in p_q38.env

    # Constrained 64 GiB RAM + 16 GiB VRAM: switches MoE to 0T offload and caps UnifiedVMM host KV safely below RAM OOM
    p_low = resolve_zipinfer_plan(m, HostHardware(vram_gib=16, host_ram_gib=64, sm_count=76, cpu_cores=16), concurrency=8, enable_green_pd=True)
    assert p_low.moe_strategy == "offload"
    assert p_low.kv_tier == "vmm_hybrid"
    assert p_low.target_ctx < 1_048_576
    assert any("Host RAM" in w for w in p_low.warnings)
    assert p_low.spec_recommended is False
    assert p_low.green_pd_split is not None and p_low.green_pd_split[1] >= 48

    # Explicit static A/B override still emits ZIPINFER_KV_TIER + --kv-reserve-tokens cleanly
    p_static_vram = resolve_zipinfer_plan(
        m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64),
        target_ctx=4096, concurrency=1, kv_tier_override="vram_zip",
    )
    assert p_static_vram.kv_tier == "vram_zip"
    assert p_static_vram.env["ZIPINFER_KV_TIER"] == "vram_zip"
    assert "--kv-reserve-tokens" in p_static_vram.cli_flags

    p_static_host = resolve_zipinfer_plan(
        m, HostHardware(vram_gib=24, host_ram_gib=256, cpu_cores=64),
        target_ctx=1048576, concurrency=1, kv_tier_override="host_zip",
    )
    assert p_static_host.kv_tier == "host_zip"
    assert p_static_host.env["ZIPINFER_KV_TIER"] == "host_zip"


def test_datacenter_deterministic_and_byteweave_generic():
    m = _q38_flash()
    p_h100 = resolve_zipinfer_plan(m, HostHardware(vram_gib=80, host_ram_gib=512, sm_count=132, compute_capability=(9, 0)), target_ctx=65536, concurrency=4, cache_dir="memory")
    assert p_h100.env["ZIPINFER_MODE"] == "auto"
    assert p_h100.env["ZIPINFER_CACHE_DIR"] == "memory"
    assert any("ZipMP-4Pipe" in w for w in p_h100.warnings)

    p_det = resolve_zipinfer_plan(_q4_moe(), HostHardware(vram_gib=24, host_ram_gib=128), deterministic=True, multimodal=False)
    assert p_det.env["ZIPINFER_MODE"] == "deterministic"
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
        assert data["env"]["ZIPINFER_MODE"] == "deterministic"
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
    assert out_env["ZIPINFER_MODE"] == "deterministic"
    for scrubbed in ("FREETOKEN_ZIPMP_MODE", "FREETOKEN_ZIPMP_MOE", "FREETOKEN_Q38_ZIP_DENSE", "FREETOKEN_ZIPMP_MOE_SUPERBATCH"):
        assert scrubbed not in out_env, f"Stale legacy env var {scrubbed} was not scrubbed!"


def test_embed_weights_auto_resolution_cpu():
    """Verify U5: embed_weights='auto' resolves to 'host' for untied MoE offload under ZIPINFER_MODE=auto
    and stays 'gpu' under ZIPINFER_MODE=off, tied embeddings, dense models, or explicit override."""
    import os
    from types import SimpleNamespace
    from freetoken.engine.engine import _adjust_config

    def _make_cfg(*, embed_weights="auto", is_moe=True, moe_strategy="hybrid", tied=False):
        mc = SimpleNamespace(
            model_type="qwen4_moe",
            is_moe=is_moe,
            num_layers=40,
            num_moe_layers=40 if is_moe else 0,
            num_experts=256 if is_moe else 0,
            num_experts_per_tok=8 if is_moe else 0,
            expert_quant="none",
            tie_word_embeddings=tied,
            single_stream_only=False,
            dsv4_args=None,
            dsv41_args=None,
            has_swa_attention=False,
            has_linear_attention=False,
            hidden_act="silu",
            rotary_config=None,
        )
        return SimpleNamespace(
            model_config=mc,
            embed_weights=embed_weights,
            moe_strategy=moe_strategy,
            attention_backend="triton",
            page_size=1,
            max_running_req=4,
            max_seq_len=4096,
            cuda_graph_max_bs=4,
            cuda_graph_bs=None,
            moe_cache_size=0,
            moe_cache_rate=None,
            moe_cache_mem=None,
            moe_cache_auto=True,
            moe_cpu_layers=None,
            moe_prefill_hit_d2d=False,
            moe_prefill_overlap=True,
            online_quant=None,
            use_dummy_weight=False,
            num_token_override=None,
            num_page_override=None,
            speculative_algorithm=None,
            cache_type="radix",
        )

    prev = os.environ.get("ZIPINFER_MODE")
    try:
        os.environ["ZIPINFER_MODE"] = "auto"
        c_auto = _make_cfg(embed_weights="auto", is_moe=True, moe_strategy="hybrid", tied=False)
        _adjust_config(c_auto)
        assert c_auto.embed_weights == "host", f"Expected host under auto, got {c_auto.embed_weights}"

        c_tied = _make_cfg(embed_weights="auto", is_moe=True, moe_strategy="hybrid", tied=True)
        _adjust_config(c_tied)
        assert c_tied.embed_weights == "gpu"

        c_dense = _make_cfg(embed_weights="auto", is_moe=False, moe_strategy="auto", tied=False)
        _adjust_config(c_dense)
        assert c_dense.embed_weights == "gpu"

        c_explicit = _make_cfg(embed_weights="gpu", is_moe=True, moe_strategy="hybrid", tied=False)
        _adjust_config(c_explicit)
        assert c_explicit.embed_weights == "gpu"

        os.environ["ZIPINFER_MODE"] = "off"
        c_off = _make_cfg(embed_weights="auto", is_moe=True, moe_strategy="hybrid", tied=False)
        _adjust_config(c_off)
        assert c_off.embed_weights == "gpu", f"Expected gpu under off, got {c_off.embed_weights}"
    finally:
        if prev is None:
            os.environ.pop("ZIPINFER_MODE", None)
        else:
            os.environ["ZIPINFER_MODE"] = prev


def test_zipscale_fp8_mode_gate_cpu():
    """Verify ZipScale-FP8 is strictly gated under ZIPINFER_MODE (off/deterministic -> False, 0 new env vars)."""
    import os
    from freetoken.zip_config import zipscale_fp8_enabled

    prev = os.environ.get("ZIPINFER_MODE")
    try:
        os.environ["ZIPINFER_MODE"] = "off"
        assert zipscale_fp8_enabled() is False
        os.environ["ZIPINFER_MODE"] = "deterministic"
        assert zipscale_fp8_enabled() is False
    finally:
        if prev is None:
            os.environ.pop("ZIPINFER_MODE", None)
        else:
            os.environ["ZIPINFER_MODE"] = prev


def test_nonavx_cpu_isa_auto_policy():
    """Verify automatic CPU ISA/core hybrid-vs-offload selection on non-AVX hosts."""
    import os
    from freetoken.zipinfer_profile import detect_cpu_isa

    m = _q4_moe()
    # 8-core SSE4.2/SSE2 with ample RAM: enables hybrid with dedicated coordinator/main core headroom
    p_sse42_8 = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=128, cpu_cores=8, cpu_isa="sse42"))
    assert p_sse42_8.moe_strategy == "hybrid"
    assert "--moe-cpu-threads" in p_sse42_8.cli_flags
    assert p_sse42_8.to_dict()["cpu_isa"] == "sse42"

    # 8-core pure scalar (no SIMD): falls back safely to 0T pure-GPU offload
    p_scalar_8 = resolve_zipinfer_plan(m, HostHardware(vram_gib=24, host_ram_gib=128, cpu_cores=8, cpu_isa="scalar"))
    assert p_scalar_8.moe_strategy == "offload"

    # Downward cap via FREETOKEN_CPU_MOE_ISA is respected by detect_cpu_isa()
    prev = os.environ.get("FREETOKEN_CPU_MOE_ISA")
    try:
        os.environ["FREETOKEN_CPU_MOE_ISA"] = "sse2"
        assert detect_cpu_isa() in ("scalar", "sse2")
    finally:
        if prev is None:
            os.environ.pop("FREETOKEN_CPU_MOE_ISA", None)
        else:
            os.environ["FREETOKEN_CPU_MOE_ISA"] = prev


if __name__ == "__main__":
    test_dense_vram_scaling_12_16_24()
    test_moe_low_vram_and_constrained_ram_and_1m_context()
    test_datacenter_deterministic_and_byteweave_generic()
    test_launcher_dry_run_redacts_api_key_and_respects_flags()
    test_launcher_build_launch_env_overrides_stale_env_and_trust_default()
    test_embed_weights_auto_resolution_cpu()
    test_zipscale_fp8_mode_gate_cpu()
    test_nonavx_cpu_isa_auto_policy()
    print("[PASS] All ZipInfer hardware auto-compatibility, multimodal, agent, redaction, env-precedence & trust tests passed!")
