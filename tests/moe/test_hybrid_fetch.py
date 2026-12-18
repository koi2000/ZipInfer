"""Hybrid decode's bandwidth-matched fetch split.

Covers the profile reader of --moe-hybrid-max-fetch auto, which turns the `ft bench bw`
row of each MoE layer kind into a fetch fraction.
"""

import json
import os

import pytest

from freetoken.moe.bench_profile import PROFILE_VERSION, default_profile_path, fetch_fraction, layer_kind_key, load_layer_kinds, locked_fetch_fraction


def test_layer_kind_rows_give_fetch_fractions(tmp_path):
    bf16 = layer_kind_key("bf16", {}, 2048, 768, 8, 12)
    gguf = layer_kind_key("gguf", {"gate_up_type": 12, "down_type": 14}, 2048, 768, 8, 12)
    assert gguf == "gguf[down_type=14,gate_up_type=12]:2048x768:top8:t12"
    prof = {
        "version": PROFILE_VERSION,
        "gpu": {"name": "FAKE GPU"},
        "layer_kinds": {
            bf16: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0},
            # overlapped (contended) pair wins over the standalone numbers when present
            gguf: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0, "cpu_moe_overlap_gbs": 90.0, "pcie_gather_overlap_gbs": 30.0},
        },
    }
    path = tmp_path / "benchbw.json"
    path.write_text(json.dumps(prof))
    rows = load_layer_kinds(path=str(path))
    # standalone fallback: full-contention assumption -> pcie / cpu
    assert fetch_fraction(rows[bf16]) == pytest.approx(0.4)
    # overlapped pair preferred: pcie_ov / (pcie_ov + cpu_ov)
    assert fetch_fraction(rows[gguf]) == pytest.approx(0.25)
    # a locked layer's fetch adds a memcpy at the CPU MoE rate before the gather: p / (2p + c), from the same pair
    assert locked_fetch_fraction(rows[bf16]) == pytest.approx(40 / 180)
    assert locked_fetch_fraction(rows[gguf]) == pytest.approx(30 / 150)
    # another thread count is another kind
    assert layer_kind_key("bf16", {}, 2048, 768, 8, 6) not in rows
    # a profile from different hardware is ignored
    assert load_layer_kinds(gpu_name="OTHER", path=str(path)) is None
    # so is one of another version
    path.write_text(json.dumps({**prof, "version": PROFILE_VERSION - 1}))
    assert load_layer_kinds(path=str(path)) is None


def test_profile_lookup_prefers_the_gpu_uuid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("FREETOKEN_BENCHBW_PATH", raising=False)
    uuid = "GPU-2f3a9b1c-0000-1111-2222-333344445555"

    def write(path, name, row):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"version": PROFILE_VERSION, "gpu": {"name": name}, "layer_kinds": {"k": row}}, f)

    # legacy single file only: used when the name matches, ignored otherwise
    write(default_profile_path(), "FAKE GPU", "legacy")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "legacy"}
    assert load_layer_kinds(gpu_name="OTHER", gpu_uuid=uuid) is None
    # this card's own file wins over the legacy one
    write(default_profile_path(uuid), "FAKE GPU", "card")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "card"}


def test_resolve_hybrid_fetch_dwell_cap_and_env_overrides(monkeypatch):
    from types import SimpleNamespace
    from freetoken.engine.engine import Engine

    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    monkeypatch.delenv("FREETOKEN_Q38_HYBRID_FRAC", raising=False)
    monkeypatch.delenv("FREETOKEN_HYBRID_FETCH_CAP", raising=False)

    def _run(quant_format: str, num_layers: int, num_experts: int, active_slots: int, bench_frac: float | None = None, isa: str = "avx2"):
        cache = SimpleNamespace(
            quant_format=quant_format,
            num_layers=num_layers,
            num_experts=num_experts,
            _active_slots=active_slots,
            pool_sizes=[active_slots],
            locked_hybrid=set(),
            hybrid_max_fetch=1,
            hybrid_fetch_fraction=None,
            hybrid_fetch_cap=None,
        )
        cfg = SimpleNamespace(moe_hybrid_max_fetch=-1)
        eng = object.__new__(Engine)
        eng.cpu_moe_executor = SimpleNamespace(num_threads=63, isa=isa)
        if bench_frac is None:
            eng._profile_layer_rows = lambda: None
        else:
            rows = {"k": {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": bench_frac * 100.0}}
            eng._profile_layer_rows = lambda: (["k"] * num_layers, ["lbl"] * num_layers, rows)
        eng._resolve_hybrid_fetch(cfg, cache)
        return cache

    # Low-residency fp8_block (Qwen3.8-FP8: 1808 slots / 48L = 37.7 slots/L < 25% of 512) -> cap=4, bench row capped to 0.16
    c_q38 = _run("fp8_block", 48, 512, 1808, bench_frac=0.41)
    assert c_q38.hybrid_fetch_cap == 4
    assert c_q38.hybrid_fetch_fraction[0] == pytest.approx(0.16)

    # Non-AVX CPU (sse42/sse2/scalar) gets higher fallback fetch fraction and is not clamped to AVX2's 0.16
    c_noavx_fp8 = _run("fp8_block", 48, 512, 1808, bench_frac=0.30, isa="sse42")
    assert c_noavx_fp8.hybrid_fetch_fraction[0] == pytest.approx(0.30)
    c_noavx_fallback = _run("fp8_block", 48, 512, 1808, bench_frac=None, isa="sse2")
    assert c_noavx_fallback.hybrid_fetch_fraction[0] == pytest.approx(0.24)
    c_noavx_scalar = _run("bf16", 40, 256, 3120, bench_frac=None, isa="scalar_zipbf16")
    assert c_noavx_scalar.hybrid_fetch_fraction[0] == pytest.approx(0.36)

    # Higher-residency bf16 (Qwen4-35B-A3B: 3120 slots / 40L = 78.0 slots/L >= 25% of 256) -> uncapped, frac=0.26
    c_q4 = _run("bf16", 40, 256, 3120, bench_frac=None)
    assert c_q4.hybrid_fetch_cap is None
    assert c_q4.hybrid_fetch_fraction[0] == pytest.approx(0.26)

    # Env overrides: FREETOKEN_HYBRID_FETCH_CAP=0 disables cap; FREETOKEN_Q38_HYBRID_FRAC overrides bench row
    monkeypatch.setenv("FREETOKEN_HYBRID_FETCH_CAP", "0")
    monkeypatch.setenv("FREETOKEN_Q38_HYBRID_FRAC", "0.10")
    c_ovr = _run("fp8_block", 48, 512, 1808, bench_frac=0.41)
    assert c_ovr.hybrid_fetch_cap is None
    assert c_ovr.hybrid_fetch_fraction[0] == pytest.approx(0.10)


def test_resolve_hybrid_fetch_calibrated_nonavx_gating(monkeypatch):
    from types import SimpleNamespace
    from freetoken.engine.engine import Engine

    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    monkeypatch.delenv("FREETOKEN_Q38_HYBRID_FRAC", raising=False)
    monkeypatch.delenv("FREETOKEN_HYBRID_FETCH_CAP", raising=False)
    monkeypatch.delenv("FREETOKEN_HYBRID_PCIE_GATE", raising=False)
    monkeypatch.delenv("FREETOKEN_HYBRID_AUTO_CAL", raising=False)

    def _run_cal(cpu_b1: float, cpu_b4: float, pcie: float, num_layers: int, num_experts: int, slots: int, isa: str):
        cache = SimpleNamespace(
            quant_format="fp8_block",
            num_layers=num_layers,
            num_experts=num_experts,
            _active_slots=slots,
            pool_sizes=[slots],
            locked_hybrid=set(),
            hybrid_max_fetch=1,
            hybrid_fetch_fraction=None,
            hybrid_fetch_fraction_b4=None,
            hybrid_fetch_cap=None,
            hybrid_pcie_only_thresh_b1=0,
            hybrid_pcie_only_thresh_b4=0,
            hybrid_pcie_only_thresh_lo=0,
            hybrid_shadow_fetch_b2=0,
            hybrid_calibrated_bw=None,
        )
        cfg = SimpleNamespace(moe_hybrid_max_fetch=-1)
        eng = object.__new__(Engine)
        eng.device = None
        eng._probe_pcie_h2d_gbs = lambda _dev: pcie
        eng._profile_layer_rows = lambda: None
        eng.cpu_moe_executor = SimpleNamespace(
            num_threads=16,
            isa=isa,
            calibrate_bandwidth=lambda layer_id=0: {
                "expert_bytes": 3.0e6,
                "cpu_b1_gbs": cpu_b1,
                "cpu_b4_gbs": cpu_b4,
                "cpu_b1_ms_per_exp": 0.1,
                "cpu_b4_ms_per_exp": 0.08,
            },
        )
        eng._resolve_hybrid_fetch(cfg, cache)
        return cache

    # 8T SSE4.2 (cpu ~ 22 GB/s vs pcie 24.5 GB/s, r1=0.90): f* ~ 0.50, protective small-miss gate + relaxed 512E cap (slots//6)
    c8 = _run_cal(22.0, 26.0, 24.5, 48, 512, 2417, "sse42")
    assert 0.45 <= c8.hybrid_fetch_fraction[0] <= 0.56
    assert 0.40 <= c8.hybrid_fetch_fraction_b4[0] <= 0.52
    assert c8.hybrid_pcie_only_thresh_b1 == 3
    assert c8.hybrid_pcie_only_thresh_b4 == 1
    assert c8.hybrid_pcie_only_thresh_lo == 1
    assert c8.hybrid_fetch_cap == int((2417 / 48.0) // 6)  # 8 (relaxed from 5 so PCIe helps 8T!)

    # 60T SSE4.2 (cpu ~ 58 GB/s vs pcie 24.5 GB/s, r1=2.37): f* ~ 0.27, 1-expert GPU-shadow gate (1/1/1), standard 512E dwell cap
    c60 = _run_cal(58.0, 66.0, 24.5, 48, 512, 2417, "sse42")
    assert 0.24 <= c60.hybrid_fetch_fraction[0] <= 0.32
    assert c60.hybrid_pcie_only_thresh_b1 == 1
    assert c60.hybrid_pcie_only_thresh_b4 == 1
    assert c60.hybrid_pcie_only_thresh_lo == 1
    assert c60.hybrid_fetch_cap == int((2417 / 48.0) // 9)  # 5 (preserves >=9-step dwell time!)
