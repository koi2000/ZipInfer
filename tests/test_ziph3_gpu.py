"""Single-GPU SM89 kernel numerical parity, plugin hook & CLI tests for MiniMax-H3 (ZipTC-H3).

Runnable under BOTH ``pytest`` and ``python tests/test_ziph3_gpu.py`` (~10-15 s on RTX 4090).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO_ROOT / "python" / "freetoken" / "diffusion" / "minimax_h3"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / (bf.norm() + 1e-12))


@pytest.fixture(scope="module")
def dev() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; MiniMax-H3 GPU kernel tests require an SM89 GPU")
    return torch.device("cuda:0")


def test_h3_cli_dry_run() -> None:
    import os

    cases = [
        ("auto", "1", "0", "mp_zipscale_ultrafid", "v3_bk128"),
        ("ultrafid", "1", "0", "mp_zipscale_ultrafid", "v3_bk128"),
        ("zipscale", "1", "0", "zipscale_all", "v3_bk128"),
        ("zipmp", "1", "0", "zipmp_dualspw", "v3_bk128"),
        ("fast", "0,1", "1", "mp_zipscale_ultrafid", "v3_bk128"),
        ("rdt", "0,1", "1", "perrow_l0guard", "v3_bk128"),
        ("turbo", "1", "0", "mp_zipscale_int4", "v5_int4_full"),
        ("turbo_max", "0,1", "1", "mp_zipscale_int4_all4", "v5_int4_full"),
        ("exact_shm", "0,1", "0", "off", "off"),
        ("off", "1", None, None, None),
    ]
    for mode, gpus, expect_ring, expect_gemm, expect_attn in cases:
        out = subprocess.check_output(
            [sys.executable, str(REPO_ROOT / "scripts" / "zipinfer_h3.py"), "--mode", mode, "--gpus", gpus, "--dry-run"],
            text=True,
        )
        d = json.loads(out)
        assert d["mode"] == mode
        if expect_ring is not None:
            assert d["env"]["ZIPH3_RING_V3"] == expect_ring
            assert d["env"]["ZIPH3_GEMM"] == expect_gemm
            assert d["env"]["ZIPH3_ATTN"] == expect_attn
        else:
            assert "ZIPH3_GEMM" not in d["env"]
    # Verify 50-NFE Goldilocks SCM-15 schedule matches verified REPORT_MINIMAX_H3.md bins
    out50 = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "zipinfer_h3.py"), "--mode", "auto", "--steps", "50", "--gpus", "0,1", "--dry-run"],
        text=True,
    )
    d50 = json.loads(out50)
    assert d50["env"]["SGLANG_CACHE_DIT_WARMUP"] == "17"
    assert d50["env"]["SGLANG_CACHE_DIT_SCM_COMPUTE_BINS"] == "17,1,1,1,1,1,1,1,1,1,1,1,1,1,1,4"
    # Verify --attn exact override keeps FA2 exact even in zipscale mode
    out_ex = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "zipinfer_h3.py"), "--mode", "zipscale", "--attn", "exact", "--gpus", "1", "--dry-run"],
        text=True,
    )
    assert json.loads(out_ex)["env"]["ZIPH3_ATTN"] == "off"
    # Inherited global ZIPINFER_MODE=deterministic must NOT crash zipinfer_h3.py (maps cleanly to exact BF16 'off')
    env_det = os.environ.copy()
    env_det["ZIPINFER_MODE"] = "deterministic"
    out_det = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "zipinfer_h3.py"), "--gpus", "1", "--dry-run"],
        env=env_det,
        text=True,
    )
    d_det = json.loads(out_det)
    assert d_det["mode"] == "off" and "ZIPH3_GEMM" not in d_det["env"]


def test_ziph3_plugin_gemm_cfg_geometry_guard() -> None:
    import ziph3_plugin

    # Standard MiniMax-H3 dimensions (K divisible by 128) select bk=128 for qkv/fc2
    assert ziph3_plugin._select_gemm_cfg("perrow_ultrafid", "blocks.1.qkv_proj", 16128, 5376) == (128, 64)
    assert ziph3_plugin._select_gemm_cfg("perrow_ultrafid", "blocks.1.fc1", 28672, 5376) == (0, 0)
    # Multi-precision modes
    assert ziph3_plugin._select_gemm_cfg("zipscale_all", "blocks.0.fc1", 28672, 5376) == (-16, 0)
    assert ziph3_plugin._select_gemm_cfg("zipmp_dualspw", "blocks.0.fc2", 5376, 14336) == (-12, 0)
    assert ziph3_plugin._select_gemm_cfg("zipmp_g256", "blocks.0.fc2", 5376, 14336) == (-12, 256)
    assert ziph3_plugin._select_gemm_cfg("mp_zipscale_ultrafid", "blocks.0.fc1", 28672, 5376) == (-16, 0)
    assert ziph3_plugin._select_gemm_cfg("mp_zipscale_ultrafid", "blocks.1.fc1", 28672, 5376) == (0, 0)
    assert ziph3_plugin._select_gemm_cfg("mp_zipscale_int4", "blocks.0.qkv_proj", 21504, 5376) == (-16, 0)
    assert ziph3_plugin._select_gemm_cfg("mp_zipscale_int4", "blocks.1.qkv_proj", 21504, 5376) == (-4, 0)
    assert ziph3_plugin._select_gemm_cfg("mp_zipscale_int4", "blocks.1.fc2", 5376, 14336) == (128, 64)
    # Non-128-multiple K (e.g. K=576, K%64==0 but K%128!=0) MUST never emit bk=128 or -12 or -4
    for m in (
        "perrow_ultrafid", "perrow_hybrid", "perrow_hybrid_topk64", "perrow_qkv_fc2_bk128",
        "perrow_l0guard", "perrow_qkv_fc2_bk128_auto", "perrow_qkv_fc2_bk128_plain",
        "perrow_qkv_plain_fc2_topk32", "perrow_qkv_fc2_bk128_topk32",
        "perrow_qkv_plain_fc2_topk64", "perrow_qkv_fc2_bk128_fc1plain",
        "perrow_fc1_only", "perrow_hybrid_topk128",
        "mp_zipscale_ultrafid", "mp_zipmp_ultrafid", "mp_zipscale_int4", "mp_zipscale_int4_all4",
    ):
        for lname in ("blocks.1.qkv_proj", "blocks.1.out_proj", "blocks.1.fc1", "blocks.1.fc2"):
            cfg = ziph3_plugin._select_gemm_cfg(m, lname, 1024, 576)
            assert cfg is None or cfg[0] not in (128, -12, -4), f"mode={m} layer={lname} invalid cfg for K=576: {cfg}"


def test_perrow_int8_gemm_and_swiglu(dev: torch.device) -> None:
    from ziph3_bk128 import get_arena, get_re, prepare_weight_ziptc
    from ziph3_perrow import get_perrow_mod, perrow_fused_swiglu_linear, perrow_linear

    mod = get_perrow_mod()
    torch.manual_seed(0)
    M, K, N = 512, 5376, 5376
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    x[:, :16] *= 20.0  # realistic channel outliers
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    qw, sw = mod.prepare_weight_perrow(w)
    ref = F.linear(x, w)

    out_plain = perrow_linear(x, qw.view(torch.bfloat16), sw.view(torch.bfloat16), None, N, K, kp=0)
    out_tk64 = perrow_linear(x, qw.view(torch.bfloat16), sw.view(torch.bfloat16), None, N, K, kp=64)
    err_plain, err_tk64 = rel_l2(out_plain, ref), rel_l2(out_tk64, ref)
    assert err_tk64 < 0.015 and err_tk64 < err_plain, f"Plain={err_plain:.4f}, TopK64={err_tk64:.4f}"

    K_mlp = 14336
    gate_up = torch.randn(M, 2 * K_mlp, device=dev, dtype=torch.bfloat16) * 0.5
    w2 = torch.randn(N, K_mlp, device=dev, dtype=torch.bfloat16) * 0.05
    qw2, sw2 = mod.prepare_weight_perrow(w2)
    h_ref = F.silu(gate_up[:, :K_mlp].float()) * gate_up[:, K_mlp:].float()
    ref2 = F.linear(h_ref.to(torch.bfloat16), w2)
    out_sw = perrow_fused_swiglu_linear(gate_up, qw2.view(torch.bfloat16), sw2.view(torch.bfloat16), N, K_mlp, kp=64)
    err_sw = rel_l2(out_sw, ref2)
    assert err_sw < 0.035, f"Fused SwiGLU Rel-L2 too high: {err_sw:.4f}"

    re_mod = get_re()
    qw_bk, sw_bk = prepare_weight_ziptc(w, bk=128)
    ws_bk = get_arena(dev).slice_ws(M, N, K, 128, 64)
    out_bk = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    re_mod.real_gemm_topk_compact_into(x, qw_bk, sw_bk, ws_bk, out_bk, 128, 64, False, -1, -1)
    err_bk = rel_l2(out_bk, ref)
    assert err_bk < 0.015, f"Bk128-TopK64 Rel-L2 too high: {err_bk:.4f}"


def test_single_gpu_v3_direct_nhd_attention_and_plugin_hook(dev: torch.device) -> None:
    import ziph3_plugin
    from ziph3_ring_attn import single_gpu_attn_v3_nhd

    torch.manual_seed(1)
    T, H, D = 1024, 24, 128
    # Strided [T, H, 128] view simulating qkv.split (zero-copy Direct-NHD!)
    qkv = torch.randn(T, 3 * H, D, device=dev, dtype=torch.bfloat16) * 0.4
    q, k, v = qkv[:, :H], qkv[:, H : 2 * H], qkv[:, 2 * H :]
    out = single_gpu_attn_v3_nhd(q, k, v, bkq=128, smooth_k=True)
    ref = F.scaled_dot_product_attention(
        q.permute(1, 0, 2).unsqueeze(0),
        k.permute(1, 0, 2).unsqueeze(0),
        v.permute(1, 0, 2).unsqueeze(0),
        is_causal=False,
    )[0].permute(1, 0, 2)
    err = rel_l2(out, ref)
    assert err < 0.025, f"Single-GPU V3+++ Direct-NHD Attention Rel-L2 too high: {err:.4f}"

    # Verify ziph3_plugin._install_attn_hook intercepts _minimax_h3_attention_core_impl
    # and routes single-GPU varlen calls through single_gpu_attn_v3_nhd (incrementing v3_calls).
    fallback_called = {"n": 0}

    def fake_orig(attention, q_in, k_in, v_in, **kwargs):
        fallback_called["n"] += 1
        return torch.zeros_like(q_in)

    import os
    mock_mod = SimpleNamespace(_minimax_h3_attention_core_impl=fake_orig)
    prev_v3 = ziph3_plugin._ATTN_STATS["v3_calls"]
    ziph3_plugin._STEP_STATE["step_idx"] = 0
    old_ring = os.environ.pop("ZIPH3_RING_V3", None)
    try:
        ziph3_plugin._install_attn_hook("v3_bk128", anchor_steps=0, m=mock_mod)
    finally:
        if old_ring is not None:
            os.environ["ZIPH3_RING_V3"] = old_ring
    attn_stub = SimpleNamespace(num_heads=H, head_dim=D)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    hooked_out = mock_mod._minimax_h3_attention_core_impl(
        attn_stub, q, k, v, cu_seqlens=cu, cu_seqlens_host=[0, T], max_seqlen=T, ring_active=False
    )
    assert fallback_called["n"] == 0, "Hook unexpectedly fell back to original attention!"
    assert ziph3_plugin._ATTN_STATS["v3_calls"] == prev_v3 + 1
    assert rel_l2(hooked_out, ref) < 0.025


def test_dit_fused_and_shm_compile(dev: torch.device) -> None:
    from ziph3_dit_fused import get_dit_fused_mod
    from ziph3_int4 import get_int4_gemm_mod
    from zippipe_shm import get_shm_ring_mod

    df = get_dit_fused_mod()
    get_int4_gemm_mod()
    get_shm_ring_mod()

    torch.manual_seed(2)
    M, K = 256, 5376
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    norm_w = torch.ones(K, device=dev, dtype=torch.bfloat16)
    shift = torch.randn(2, K, device=dev, dtype=torch.bfloat16) * 0.1
    scale = torch.randn(2, K, device=dev, dtype=torch.bfloat16) * 0.1
    indices = torch.randint(0, 2, (M,), device=dev, dtype=torch.int64)
    h_out = torch.empty_like(x)
    df.fused_rmsnorm_adaln_into(x, norm_w, shift, scale, indices, 1e-6, h_out, None)

    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref = ((xf * rms * norm_w.float()) * (1.0 + scale[indices].float()) + shift[indices].float()).to(torch.bfloat16)
    err = rel_l2(h_out, ref)
    assert err < 0.01, f"Fused RMSNorm+AdaLN Rel-L2 too high: {err:.4f}"


def test_multiprecision_zipscale_zipmp_and_v5_single_gpu(dev: torch.device) -> None:
    import os
    import ziph3_plugin
    from ziph3_mp_gemm import (
        prepare_weight_zipmp,
        prepare_weight_zipscale,
        zipmp_chunked_linear,
        zipscale_chunked_linear,
    )
    from ziph3_ring_attn_v5 import single_gpu_attn_v5_nhd

    torch.manual_seed(7)
    M, K, N = 512, 5376, 5376
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    x[:, :16] *= 20.0
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    ref = F.linear(x, w)

    # 1. ZipScale-FP16 zero-copy BF16 view roundtrip (0-bit mantissa loss!)
    w_f16, e_w = prepare_weight_zipscale(w)
    y_zs = zipscale_chunked_linear(x, w_f16.view(torch.bfloat16), e_w.view(torch.bfloat16), None, N, K, m_chunk=256)
    err_zs = rel_l2(y_zs, ref)
    assert err_zs < 0.005, f"ZipScale-FP16 Rel-L2 too high: {err_zs:.5f}"

    # 2. ZipMP 4-Pipe (INT8 + 2x 2:4 SpINT4 + 2% BF16 peel) zero-copy BF16 view roundtrip
    w_hi8, w_lo4_sp, w_lo4_meta, w_top4_sp, w_top4_meta, sW = prepare_weight_zipmp(w, group_size=0)
    y_mp = zipmp_chunked_linear(
        x,
        w_hi8.view(torch.bfloat16),
        w_lo4_sp.view(torch.bfloat16),
        w_lo4_meta.view(torch.bfloat16),
        w_top4_sp.view(torch.bfloat16),
        w_top4_meta.view(torch.bfloat16),
        sW.view(torch.bfloat16),
        None,
        N,
        K,
        group_size=0,
        peel_frac=0.02,
        m_chunk=256,
    )
    err_mp = rel_l2(y_mp, ref)
    assert err_mp < 0.015, f"ZipMP dualspw Rel-L2 too high: {err_mp:.5f}"

    # 3. Single-GPU V5-Full (U4xS4) & V5-H (INT4+INT8) + T=0 guard + plugin hook routing
    T, H, D = 1024, 24, 128
    # Realistic DiT attention: non-uniform softmax + per-head channel structure (avoids 1/sqrt(T) zero-output cancellation)
    q = (torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) * 0.8 + 0.3).contiguous()
    k = (torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) * 0.8 + 0.3).contiguous()
    v = (torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) * 0.4 + torch.randn(1, H, D, device=dev, dtype=torch.bfloat16)).contiguous()
    ref_a = F.scaled_dot_product_attention(
        q.permute(1, 0, 2).unsqueeze(0),
        k.permute(1, 0, 2).unsqueeze(0),
        v.permute(1, 0, 2).unsqueeze(0),
        is_causal=False,
    )[0].permute(1, 0, 2)
    out_v5f = single_gpu_attn_v5_nhd(q, k, v, full_u4=True, smooth_k=True, smooth_v=True)
    out_v5h = single_gpu_attn_v5_nhd(q, k, v, full_u4=False, smooth_k=True, smooth_v=False)
    assert rel_l2(out_v5f, ref_a) < 0.03, f"V5-Full Rel-L2 too high: {rel_l2(out_v5f, ref_a):.4f}"
    assert rel_l2(out_v5h, ref_a) < 0.025, f"V5-H Rel-L2 too high: {rel_l2(out_v5h, ref_a):.4f}"
    empty_q = torch.empty((0, H, D), device=dev, dtype=torch.bfloat16)
    assert single_gpu_attn_v5_nhd(empty_q, empty_q, empty_q).shape == (0, H, D)

    # Verify plugin single-GPU V5 routing respects anchor & guard_last
    mock_mod = SimpleNamespace(_minimax_h3_attention_core_impl=lambda *a, **kw: torch.zeros_like(a[1]))
    old_env = {k: os.environ.get(k) for k in ("ZIPH3_RING_V3", "ZIPH3_V5_ANCHOR", "ZIPH3_V5_GUARD_LAST")}
    try:
        os.environ["ZIPH3_RING_V3"] = "0"
        os.environ["ZIPH3_V5_ANCHOR"] = "4"
        os.environ["ZIPH3_V5_GUARD_LAST"] = "5"
        ziph3_plugin._install_attn_hook("v5_int4_full", anchor_steps=0, m=mock_mod)
        attn_stub = SimpleNamespace(num_heads=H, head_dim=D)
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)

        prev_v3, prev_v5 = ziph3_plugin._ATTN_STATS["v3_calls"], ziph3_plugin._ATTN_STATS["v5_calls"]
        # Step 1 < anchor 4 -> must route to V3+++ INT8
        ziph3_plugin._STEP_STATE["step_idx"] = 1
        ziph3_plugin._STEP_STATE["layer_idx"] = 10
        mock_mod._minimax_h3_attention_core_impl(attn_stub, q, k, v, cu_seqlens=cu, cu_seqlens_host=[0, T], max_seqlen=T, ring_active=False)
        assert ziph3_plugin._ATTN_STATS["v3_calls"] == prev_v3 + 1
        assert ziph3_plugin._ATTN_STATS["v5_calls"] == prev_v5

        # Step 5 >= anchor 4, layer 10 < 45 -> must route to single-GPU V5-Full
        ziph3_plugin._STEP_STATE["step_idx"] = 5
        ziph3_plugin._STEP_STATE["layer_idx"] = 10
        mock_mod._minimax_h3_attention_core_impl(attn_stub, q, k, v, cu_seqlens=cu, cu_seqlens_host=[0, T], max_seqlen=T, ring_active=False)
        assert ziph3_plugin._ATTN_STATS["v5_calls"] == prev_v5 + 1

        # Step 5, layer 47 >= 45 -> guarded last-5 layer -> must route to V3+++ INT8
        ziph3_plugin._STEP_STATE["layer_idx"] = 47
        mock_mod._minimax_h3_attention_core_impl(attn_stub, q, k, v, cu_seqlens=cu, cu_seqlens_host=[0, T], max_seqlen=T, ring_active=False)
        assert ziph3_plugin._ATTN_STATS["v3_calls"] == prev_v3 + 2
        assert ziph3_plugin._ATTN_STATS["v5_calls"] == prev_v5 + 1
    finally:
        for k, v_old in old_env.items():
            if v_old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v_old


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
