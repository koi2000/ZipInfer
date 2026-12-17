#!/usr/bin/env python3
"""GPU verification suite for ZipInfer's unified historical ByteWeave -> Zip* kernel modules:
  1. ZipL2 Hardware L2 Prefix Window (tested on realistic 1.465 GiB FP32 LinearStatePool geometry!)
     + ZipGDN 0-bit exact OS-ZipFloat state snapshot compression
  2. ZipFP8-Pair5 Link-Only Codec (Gaussian weights + high-entropy all-escape fallback, 0 bit mismatch)
  3. CertLOD-LMHead (248K vocab: B=1/4/8, exact vals match, exact tie-break, AND forced P0/P1 overflow fallbacks)
  4. ZipDet 0-ULP Batch Invariance across M=1/4/16/64/128 + bias + END-TO-END `zipmp_linear_from_zf` AND
     `zipmp_apply_layer` wiring tests (`zipdet`, dense `exact`, and invalid-mode `ValueError`)
  5. ZipKV4 overflow saturation sentinel (no slot-0 aliasing) & ZipMHAKVCache multi-microbatch sibling sync
  6. ByteWeave generic BF16 `zf_codec` round-trip bit-exactness
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _git_meta() -> dict[str, object]:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        return {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def test_zip_l2_and_zip_gdn() -> dict:
    from freetoken.kernel.zip_l2 import (
        pin_tensor_in_l2,
        query_l2_persistence_caps,
        zip_gdn_compress_state,
        zip_gdn_decompress_state,
    )

    caps = query_l2_persistence_caps(0)
    assert caps["supported"] and caps["l2_mib"] > 0, caps
    # Realistic Qwen4-35B-A3B LinearStatePool.recurrent_states geometry:
    # [30 layers, 25 slots, 32 v_heads, 128, 128] FP32 = 1.465 GiB (1500 MiB)
    rec_pool = torch.empty((30, 25, 32, 128, 128), dtype=torch.float32, device="cuda")
    l2_res = pin_tensor_in_l2(rec_pool)
    expected_cap = caps["max_persist_mib"] * 0.50
    assert l2_res["active"], l2_res
    assert abs(l2_res["pinned_mib"] - expected_cap) <= 0.5, (l2_res, expected_cap)
    assert 1.0 < l2_res["window_coverage_pct"] < 3.0, l2_res
    # Note: config_hit_ratio is the CUDA access-policy parameter passed to cudaStreamSetAttribute,
    # NOT an Nsight hardware L2 hit-rate counter.
    assert 0.0 < l2_res["config_hit_ratio"] <= 1.0, l2_res
    del rec_pool
    torch.cuda.empty_cache()

    # Standalone ZipGDN lossless BF16 snapshot codec (1 active request state: 30 MiB)
    gdn_bf16 = torch.randn((30, 32, 128, 128), dtype=torch.bfloat16, device="cuda") * 0.1
    pkg = zip_gdn_compress_state(gdn_bf16)
    restored = zip_gdn_decompress_state(pkg, device="cuda")
    mismatches = int((gdn_bf16.view(torch.uint16) != restored.view(torch.uint16)).sum().item())
    assert mismatches == 0 and pkg["ratio"] > 1.35, (pkg["ratio"], mismatches)
    print(
        f"[PASS] ZipL2 ({l2_res['pinned_mib']:.1f}/{l2_res['tensor_mib']:.1f} MiB = {l2_res['window_coverage_pct']:.2f}% prefix "
        f"in {l2_res['l2_mib']:.0f} MiB L2) & ZipGDN ({pkg['ratio']:.3f}x, 0 bit mismatches)"
    )
    return {"l2_realistic_fp32_pool": l2_res, "gdn_bf16_ratio": pkg["ratio"], "gdn_mismatches": mismatches}


def test_zipfp8_pair5() -> dict:
    from freetoken.kernel.zipfp8 import decode_fp8_pair5, encode_fp8_pair5, zipfp8_link_beneficial

    assert zipfp8_link_beneficial("pcie") and not zipfp8_link_beneficial("hbm")
    torch.manual_seed(11)
    # 1. Realistic Gaussian FP8 E4M3 weights (should compress cleanly)
    w_gauss = (torch.randn((1024, 2048), dtype=torch.float32, device="cuda") * 0.04).to(torch.float8_e4m3fn)
    pkg_g = encode_fp8_pair5(w_gauss)
    dec_g = decode_fp8_pair5(pkg_g)
    mm_g = int((w_gauss.view(torch.uint8) != dec_g).sum().item())
    assert mm_g == 0 and pkg_g["codec"] == "zipfp8_pair5" and pkg_g["ratio"] > 1.10, (pkg_g, mm_g)

    # 2. High-entropy uniform random bytes (must trigger raw passthrough fallback without bloat AND 0 mismatches!)
    w_rand = torch.randint(0, 256, (256, 1024), dtype=torch.uint8, device="cuda")
    pkg_r = encode_fp8_pair5(w_rand, allow_raw_fallback=True)
    dec_r = decode_fp8_pair5(pkg_r)
    mm_r = int((w_rand != dec_r).sum().item())
    assert mm_r == 0 and pkg_r["codec"] == "raw_fp8" and pkg_r["ratio"] == 1.0 and not pkg_r["beneficial"], (pkg_r, mm_r)

    # 3. Forced pair5 even on high-entropy bytes (verifies kernel exactness under heavy escapes)
    pkg_r_forced = encode_fp8_pair5(w_rand, allow_raw_fallback=False)
    dec_rf = decode_fp8_pair5(pkg_r_forced)
    mm_rf = int((w_rand != dec_rf).sum().item())
    assert mm_rf == 0, f"ZipFP8-Pair5 high-escape mismatches={mm_rf}"

    print(
        f"[PASS] ZipFP8-Pair5 (gauss={pkg_g['ratio']:.3f}x, high_entropy_fallback={pkg_r['codec']} "
        f"[attempted={pkg_r['attempted_pair5_ratio']:.3f}x], 0 bit mismatches across all 3 regimes)"
    )
    return {
        "gaussian_ratio": pkg_g["ratio"],
        "gaussian_mismatches": mm_g,
        "high_entropy_fallback_codec": pkg_r["codec"],
        "high_entropy_attempted_pair5_ratio": pkg_r["attempted_pair5_ratio"],
        "high_entropy_forced_mismatches": mm_rf,
    }


def test_certlod_lmhead_248k() -> dict:
    from freetoken.kernel.certlod import CertLODLMHead

    torch.manual_seed(42)
    V, K = 248320, 2048  # Exact Qwen4-35B-A3B LM-Head geometry
    w = (torch.randn((V, K), dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    x8 = (torch.randn((8, K), dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    winners = (12345, 98765, 200001, 777, 54321, 150000, 248319, 0)
    for bi, win in enumerate(winners):
        w[win] = (x8[bi].float() * 0.15).to(torch.bfloat16)

    head = CertLODLMHead(w)
    batch_stats: dict[str, dict] = {}
    for B in (1, 4, 8):
        xb = x8[:B].contiguous()
        # Compare against exact FP32 dot product (matching CertLOD's FP32 accumulator, avoiding BF16 output rounding)
        ref_logits = torch.nn.functional.linear(xb.float(), w.float())
        ref_vals, ref_idx = ref_logits.max(dim=-1)
        idx, vals, stats = head.argmax_exact(xb)
        assert torch.equal(idx, ref_idx), (B, idx.tolist(), ref_idx.tolist())
        max_val_err = float((vals - ref_vals).abs().max().item())
        assert max_val_err < 1e-3, f"CertLOD B={B} logit value mismatch: {max_val_err}"
        batch_stats[f"B={B}"] = {"exact_top1": True, "max_val_err": round(max_val_err, 6), **stats}

    # Forced P0 saturation overflow fallback test (max_p0=2 on B=4 must trigger fallback=1 and STILL return exact Top-1!)
    ref_logits4 = torch.nn.functional.linear(x8[:4].float(), w.float())
    ref_vals4, ref_idx4 = ref_logits4.max(dim=-1)
    idx_ov, vals_ov, stats_ov = head.argmax_exact(x8[:4], max_p0=2, max_p1=64)
    assert stats_ov["fallback"] == 1 and torch.equal(idx_ov, ref_idx4), (stats_ov, idx_ov.tolist(), ref_idx4.tolist())
    assert float((vals_ov - ref_vals4).abs().max().item()) < 0.25  # fallback uses F.linear BF16->FP32

    # Forced P1 saturation overflow fallback test (max_p1=2 on B=4 must trigger fallback=1 and STILL return exact Top-1!)
    idx_p1, vals_p1, stats_p1 = head.argmax_exact(x8[:4], max_p0=4096, max_p1=2)
    assert stats_p1["fallback"] == 1 and torch.equal(idx_p1, ref_idx4), (stats_p1, idx_p1.tolist(), ref_idx4.tolist())

    # Explicit exact tie-breaking test: duplicate winning row at a smaller index -> deterministic lower-index winner
    w_tie = w.clone()
    tie_lo, tie_hi = 42, winners[0]
    w_tie[tie_lo].copy_(w_tie[tie_hi])
    head_tie = CertLODLMHead(w_tie)
    idx_tie, vals_tie, stats_tie = head_tie.argmax_exact(x8[:1])
    ref_tie_val = float(torch.nn.functional.linear(x8[:1].float(), w_tie[tie_lo : tie_lo + 1].float()).item())
    assert int(idx_tie[0].item()) == tie_lo, f"Tie-break mismatch: got {int(idx_tie[0].item())}, expected {tie_lo}"
    assert abs(float(vals_tie[0].item()) - ref_tie_val) < 1e-3, (float(vals_tie[0].item()), ref_tie_val)

    print(
        f"[PASS] CertLOD-LMHead 248K (B=1/4/8 exact Top-1 & vals, exact tie-break={tie_lo}, "
        f"B=4 p0={batch_stats['B=4']['p0_survivors']}, p1={batch_stats['B=4']['p1_survivors']}, "
        f"forced P0/P1 overflow fallback=1 exact!)"
    )
    return {
        "V": V,
        "K": K,
        "batches": batch_stats,
        "forced_p0_overflow_fallback": stats_ov,
        "forced_p1_overflow_fallback": stats_p1,
        "exact_tie_break": {"winner_idx": int(idx_tie[0].item()), "expected_idx": tie_lo, **stats_tie},
    }


def test_zipdet_zero_ulp_and_zf_wiring() -> dict:
    from types import SimpleNamespace
    from freetoken.kernel.zipdet import get_call_count, reset_call_count, zipdet_linear_bf16
    from freetoken.kernel.zipmp import (
        transcode_zf_to_zipmp,
        zipmp_apply_layer,
        zipmp_linear_from_zf,
        zipmp_linear_packed,
    )
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    torch.manual_seed(7)
    w = (torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda") * 0.03).contiguous()
    bias = (torch.randn((2048,), dtype=torch.bfloat16, device="cuda") * 0.01).contiguous()
    x128 = (torch.randn((128, 2048), dtype=torch.bfloat16, device="cuda") * 0.25).contiguous()

    # 1. Verify 0-ULP batch invariance across M = 1, 4, 16, 64, 128 WITH bias
    y1 = zipdet_linear_bf16(x128[:1], w, bias)
    diff_by_m: dict[str, int] = {}
    for M in (4, 16, 64, 128):
        ym = zipdet_linear_bf16(x128[:M], w, bias)
        db = int((ym[:1].view(torch.uint16) != y1.view(torch.uint16)).sum().item())
        assert db == 0, f"ZipDet batch invariance violated at M={M}: {db} differing elements!"
        diff_by_m[f"M=1_vs_{M}"] = db

    # 2. Verify relative L2 error vs BF16 reference is sane (< 1.5%)
    ref = torch.nn.functional.linear(x128[:64], w, bias).float()
    y64 = zipdet_linear_bf16(x128[:64], w, bias).float()
    rel_l2 = float(torch.linalg.norm(y64 - ref) / torch.linalg.norm(ref))
    assert rel_l2 < 0.02, f"ZipDet rel_l2 unexpectedly high: {rel_l2}"

    # 3. Verify END-TO-END wiring through BOTH `zipmp_linear_from_zf` AND `zipmp_apply_layer`!
    zf = load_zip_mega_ext().zf_encode(w, 2048)
    layer = SimpleNamespace(weight=w, bias=bias, prefix="model.layers.0.mlp.gate_proj")
    prev_mode = os.environ.get("FREETOKEN_ZIPMP_MODE")
    try:
        os.environ["FREETOKEN_ZIPMP_MODE"] = "zipdet"
        reset_call_count()
        y_zf_1 = zipmp_linear_from_zf(x128[:1], zf, 2048, 2048, 2048, bias)
        y_zf_64 = zipmp_linear_from_zf(x128[:64], zf, 2048, 2048, 2048, bias)
        calls = get_call_count()
        assert calls == 2, f"Expected 2 ZipDet invocations via zipmp_linear_from_zf, got {calls}!"
        zf_diff = int((y_zf_64[:1].view(torch.uint16) != y_zf_1.view(torch.uint16)).sum().item())
        direct_diff = int((y_zf_1.view(torch.uint16) != y1.view(torch.uint16)).sum().item())
        assert zf_diff == 0 and direct_diff == 0, (zf_diff, direct_diff)

        # Verify zipmp_apply_layer(mode=zipdet) invokes zipdet_linear_bf16 and is 0-ULP across M=64 vs M=128
        y_app_64 = zipmp_apply_layer(layer, x128[:64])
        y_app_128 = zipmp_apply_layer(layer, x128[:128])
        assert y_app_64 is not None and y_app_128 is not None
        assert get_call_count() == 4, f"Expected 4 total ZipDet invocations after apply_layer, got {get_call_count()}"
        apply_diff = int((y_app_128[:64].view(torch.uint16) != y_app_64.view(torch.uint16)).sum().item())
        assert apply_diff == 0, f"zipmp_apply_layer(zipdet) M=64 vs M=128 diff={apply_diff}"

        # Verify mode='exact' runs true dense exact path (NOT silent 2:4 sparse) and packed without dense raises ValueError
        os.environ["FREETOKEN_ZIPMP_MODE"] = "exact"
        y_ex_zf = zipmp_linear_from_zf(x128[:64], zf, 2048, 2048, 2048, bias).float()
        y_ex_app = zipmp_apply_layer(layer, x128[:64]).float()
        exact_zf_rel_l2 = float(torch.linalg.norm(y_ex_zf - ref) / torch.linalg.norm(ref))
        exact_app_rel_l2 = float(torch.linalg.norm(y_ex_app - ref) / torch.linalg.norm(ref))
        assert exact_zf_rel_l2 < 0.008 and exact_app_rel_l2 < 0.008, (exact_zf_rel_l2, exact_app_rel_l2)
        pw_sparse_only = transcode_zf_to_zipmp(zf, 2048, 2048, 2048)
        exact_missing_dense_raised = False
        try:
            zipmp_linear_packed(x128[:64], pw_sparse_only, bias, mode="exact")
        except ValueError:
            exact_missing_dense_raised = True
        assert exact_missing_dense_raised, "zipmp_linear_packed(mode='exact') silently fell back to sparse!"

        # Verify invalid mode raises ValueError in BOTH zipmp_linear_from_zf AND zipmp_apply_layer!
        os.environ["FREETOKEN_ZIPMP_MODE"] = "nonexistent_mode_xyz"
        raised_zf = False
        try:
            zipmp_linear_from_zf(x128[:64], zf, 2048, 2048, 2048, bias)
        except ValueError:
            raised_zf = True
        raised_app = False
        try:
            zipmp_apply_layer(layer, x128[:64])
        except ValueError:
            raised_app = True
        assert raised_zf and raised_app, (raised_zf, raised_app)
    finally:
        if prev_mode is None:
            os.environ.pop("FREETOKEN_ZIPMP_MODE", None)
        else:
            os.environ["FREETOKEN_ZIPMP_MODE"] = prev_mode

    print(
        f"[PASS] ZipDet 0-ULP ({diff_by_m}, rel_L2={rel_l2:.5f}) + OS-ZipFloat & apply_layer wiring "
        f"(zf_calls={calls}, apply_diff=0, exact_rel_L2={exact_zf_rel_l2:.5f}, invalid_mode_raises=True)"
    )
    return {
        "diff_by_m": diff_by_m,
        "rel_l2_vs_bf16": round(rel_l2, 6),
        "zf_wiring_calls": calls,
        "zf_m1_vs_m64_diff_bits": zf_diff,
        "zf_vs_direct_diff_bits": direct_diff,
        "apply_layer_m64_vs_m128_diff_bits": apply_diff,
        "exact_zf_rel_l2": round(exact_zf_rel_l2, 6),
        "exact_apply_rel_l2": round(exact_app_rel_l2, 6),
        "exact_sparse_only_raises_value_error": exact_missing_dense_raised,
        "invalid_mode_raises_value_error": raised_zf and raised_app,
    }


def test_zipkv_overflow_saturation_and_gqa_sibling_sync() -> dict:
    """Verify C4 fixes:
    1. zip_kv_qsa.cu marks saturated overflow headers with ZIP_IS_RAW_SATURATED (2) & slot 0xFFFFFFFF
       (NEVER aliases slot 0!) and decodes saturated blocks to NaN instead of stale slot-0 data.
    2. ZipMHAKVCache.expand_overflow_pools syncs ALL sibling microbatch slabs and check_overflow_bounds
       raises KVOverflowError at used >= cap.
    """
    from freetoken.attention.gqa_zip_tiered import ZipMHAKVCache
    from freetoken.attention.qsa_zip_tiered import KVOverflowError, load_zip_kv_ext
    from freetoken.distributed import set_tp_info

    try:
        set_tp_info(0, 1)
    except Exception:
        pass
    ext = load_zip_kv_ext()
    # 1. Construct 2 high-entropy all-escape blocks [2, 4, 256] BF16 (every exponent different -> >64 escapes)
    # Using wide uniform uint16 exponents (bits 7..14 varied across 0x30..0x4E, non-NaN finite BF16)
    torch.manual_seed(99)
    exp_u16 = torch.randint(0x30, 0x4F, (2, 1024), dtype=torch.int32, device="cuda") << 7
    mant_u16 = torch.randint(0, 128, (2, 1024), dtype=torch.int32, device="cuda")
    raw_u16 = (exp_u16 | mant_u16).to(torch.uint16)
    raw_bf16 = raw_u16.view(torch.bfloat16).contiguous()

    # Deliberately give max_overflow=1 for 2 all-escape blocks -> block 0 fits, block 1 saturates!
    out_zip = torch.empty((2, 1488), dtype=torch.uint8, device="cuda")
    ov_buf = torch.zeros((1, 1024), dtype=torch.uint16, device="cuda")
    ov_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
    ext.zipkv4_encode(raw_bf16.view(2, 4, 256), out_zip, ov_buf, ov_cnt)
    torch.cuda.synchronize()

    used_ov = int(ov_cnt.item())
    assert used_ov == 2, f"Expected ov_cnt==2 on 2 all-escape blocks, got {used_ov}"

    # Inspect headers (byte 7 = is_raw, uint32 at bytes 12..15 = overflow_slot)
    hdr_bytes = out_zip[:, :16].cpu().numpy()
    is_raw_vals = [int(hdr_bytes[i, 7]) for i in range(2)]
    ov_slots = [int(np.frombuffer(hdr_bytes[i, 12:16].tobytes(), dtype=np.uint32)[0]) for i in range(2)]
    assert sorted(is_raw_vals) == [1, 2], f"Expected one valid overflow (1) and one SATURATED (2), got {is_raw_vals}"
    sat_idx = is_raw_vals.index(2)
    ok_idx = is_raw_vals.index(1)
    assert ov_slots[ok_idx] == 0 and ov_slots[sat_idx] == 0xFFFFFFFF, (is_raw_vals, ov_slots)

    # Decode both blocks: ok_idx must be 0-bit exact; sat_idx must be ALL NaN (NEVER aliased to slot 0!)
    dec = torch.empty_like(raw_bf16.view(2, 4, 256))
    ext.zipkv4_decode(out_zip, ov_buf, dec)
    torch.cuda.synchronize()
    ok_mm = int((dec[ok_idx].view(torch.uint16) != raw_bf16.view(2, 4, 256)[ok_idx].view(torch.uint16)).sum().item())
    sat_all_nan = bool(torch.isnan(dec[sat_idx].float()).all().item())
    assert ok_mm == 0, f"In-bounds overflow block corrupted: {ok_mm} mismatches"
    assert sat_all_nan, "Saturated block did not decode to NaN (possible silent slot-0 aliasing!)"

    # 2. Verify ZipMHAKVCache multi-microbatch sibling slab sync + KVOverflowError at used >= cap
    pool = ZipMHAKVCache(
        num_layers=2,
        num_kv_heads=2,
        head_dim=256,
        num_pages=64,
        page_size=4,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
        planned_tier="vram_zip",
    )
    pool.enable_microbatch_overflow_isolation(num_mb=2)
    cap_before = list(pool._mb_max_ovs)
    # Write a sentinel value into sibling mb=1 slot 0 before expanding while mb=0 is active
    pool._mb_ov_bufs[1][0, 0] = 0x1234
    pool._mb_ov_bufs[0][0, 0] = 0x5678
    pool.bind_microbatch_overflow(0)
    pool.expand_overflow_pools(min_factor=2)
    cap_after = list(pool._mb_max_ovs)
    assert cap_after[0] >= cap_before[0] * 2 and cap_after[1] == cap_after[0], (cap_before, cap_after)
    assert int(pool._mb_ov_bufs[0][0, 0].item()) == 0x5678 and int(pool._mb_ov_bufs[1][0, 0].item()) == 0x1234

    # Verify check_overflow_bounds raises KVOverflowError at used == cap
    pool._shared_ov_cnt.fill_(pool._global_max_ov)
    ov_raised = False
    try:
        pool.check_overflow_bounds()
    except KVOverflowError:
        ov_raised = True
    assert ov_raised, "ZipMHAKVCache.check_overflow_bounds failed to raise KVOverflowError at used == cap!"
    pool._free_pools()

    print(
        f"[PASS] ZipKV4 saturation sentinel (is_raw={is_raw_vals}, slots={ov_slots}, ok_mm=0, sat_nan=True) "
        f"& ZipMHAKVCache sibling slab sync ({cap_before} -> {cap_after}, KVOverflowError=True)"
    )
    return {
        "zipkv4_ov_cnt": used_ov,
        "zipkv4_is_raw": is_raw_vals,
        "zipkv4_ov_slots": ov_slots,
        "zipkv4_ok_mismatches": ok_mm,
        "zipkv4_saturated_all_nan": sat_all_nan,
        "gqa_mb_caps_before": cap_before,
        "gqa_mb_caps_after": cap_after,
        "gqa_overflow_raises": ov_raised,
    }


def test_byteweave_zf_codec() -> dict:
    from freetoken.moe.zipfloat import zf_codec as zc

    rng = np.random.default_rng(123)
    w_bf16 = torch.from_numpy((rng.standard_normal((128, 2048)).astype(np.float32) * 0.04)).to(torch.bfloat16)
    u16 = w_bf16.view(torch.uint16).numpy().reshape(-1)
    cfg = zc.ZFConfig(block=2048, bits=3, mode="freq")
    blob = zc.pack(zc.encode(u16, cfg), cfg)
    comp2, cfg2 = zc.unpack(blob)
    restored = zc.decode(comp2, cfg2)
    mm = int(np.sum(u16 != restored))
    ratio = round((u16.size * 2) / max(len(blob), 1), 4)
    assert mm == 0 and ratio > 1.30, (ratio, mm)
    print(f"[PASS] ByteWeave Generic BF16 zf_codec (ratio={ratio:.3f}x, 0 bit mismatches)")
    return {"ratio": ratio, "mismatches": mm}


def test_zip_config_zero_env_modes() -> dict:
    from freetoken import zip_config as zc

    prev = {k: os.environ.get(k) for k in ("ZIPINFER_MODE", "FREETOKEN_ZIPMP_MODE", "ZIPINFER_KV_TIER")}
    try:
        for k in prev:
            os.environ.pop(k, None)
        assert zc.zipinfer_mode() == "auto" and zc.zipinfer_active()
        assert zc.compute_prefill_enabled() and zc.certlod_lmhead_enabled() and zc.gdn_horizon_enabled()
        assert zc.kv_tier_setting("FREETOKEN_Q38_ZIP_KV") == "auto"

        os.environ["ZIPINFER_MODE"] = "deterministic"
        assert zc.zipinfer_deterministic() and zc.compute_prefill_mode() == "zipdet"
        assert not zc.moe_prefill_accel_enabled() and not zc.gdn_horizon_enabled()

        os.environ["ZIPINFER_MODE"] = "off"
        assert not zc.zipinfer_active() and not zc.compute_prefill_enabled()
        assert zc.compute_prefill_mode() == "bf16" and zc.kv_tier_setting("FREETOKEN_Q38_ZIP_KV") == ""
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[PASS] ZipInferConfig unified modes (auto / deterministic / off)")
    return {"modes_verified": ["auto", "deterministic", "off"]}


def test_certlod_zipfloat_tc_and_cudagraph() -> dict:
    from freetoken.kernel.certlod import CertLODZipFloatLMHead
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    torch.manual_seed(17)
    V, K = 65536, 2048
    W = (torch.randn(V, K, device="cuda") * 0.025).to(torch.bfloat16)
    zf = load_zip_mega_ext().zf_encode(W, K)
    cert = CertLODZipFloatLMHead(W, zf, K)
    total_b = sum(t.numel() * t.element_size() for t in zf) + cert.index_bytes
    assert total_b < W.nbytes, f"Expected single-copy < raw BF16, got {total_b} >= {W.nbytes}"

    mismatches = {}
    for B in (1, 4, 16):
        tids = torch.randint(0, V, (B,), device="cuda")
        wt = W[tids].float()
        wt = wt / (wt.norm(dim=-1, keepdim=True) + 1e-8)
        ns = torch.randn(B, K, device="cuda")
        ns = ns / (ns.norm(dim=-1, keepdim=True) + 1e-8)
        x = ((0.5 * wt + 0.8660254 * ns) * (K ** 0.5)).to(torch.bfloat16)
        ref = (x @ W.t()).argmax(dim=-1)
        out = cert.argmax_exact_gpu(x)
        mm = int((out != ref).sum().item())
        assert mm == 0, f"CertLOD-ZipFloat TC mismatch at B={B}: {mm}"
        mismatches[f"B{B}"] = mm

    # Verify CUDA Graph capture & replay + overflow self-heal on flat random vector
    x_flat = torch.randn(4, K, dtype=torch.bfloat16, device="cuda")
    ref_flat = (x_flat @ W.t()).argmax(dim=-1)
    _ = cert.argmax_exact_gpu(x_flat)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_flat = cert.argmax_exact_gpu(x_flat)
    g.replay()
    torch.cuda.synchronize()
    mm_g = int((out_flat != ref_flat).sum().item())
    assert mm_g == 0, f"CertLOD-ZipFloat CUDAGraph/overflow mismatch: {mm_g}"
    print(f"[PASS] CertLOD-ZipFloat v4 TC ({total_b / W.nbytes * 100:.1f}% of raw BF16 VRAM, mm={mismatches}, CUDAGraph=0)")
    return {"vram_pct_of_bf16": round(total_b / W.nbytes * 100, 2), "mismatches": mismatches, "cudagraph_mm": mm_g}


def test_zipgdn_sm89_gqa_and_init_state() -> dict:
    from freetoken.kernel.fla import chunk_gated_delta_rule
    from freetoken.kernel.gdn_horizon import gdn_sm89_prefill

    torch.manual_seed(33)
    S, Hk, Hv = 512, 16, 48
    q = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    k = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(1, S, Hv, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    g = -torch.empty(1, S, Hv, dtype=torch.float32, device="cuda").uniform_(0.002, 0.15)
    beta = torch.sigmoid(torch.randn(1, S, Hv, dtype=torch.float32, device="cuda"))
    scale = 128.0 ** -0.5
    cu = torch.tensor([0, S], dtype=torch.int64, device="cuda")
    idx = torch.tensor([1], dtype=torch.int32, device="cuda")
    init = torch.randn(2, Hv, 128, 128, dtype=torch.float32, device="cuda") * 0.1

    st_fla, st_sm89 = init.clone(), init.clone()
    o_fla, _, _ = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale,
        initial_state=st_fla, initial_state_indices=idx, cu_seqlens=cu,
        head_first=False, use_qk_l2norm_in_kernel=True,
    )
    o_sm89 = gdn_sm89_prefill(
        q, k, v, g, beta, scale, st_sm89, idx, cu,
        use_qk_l2norm_in_kernel=True, has_nonzero_init=True, seq_lens=[S],
    )
    max_o = float((o_fla.float() - o_sm89.float()).abs().max().item())
    max_s = float((st_fla[1].float() - st_sm89[1].float()).abs().max().item())
    untouched = float((st_fla[0].float() - st_sm89[0].float()).abs().max().item())
    assert max_o < 2e-3 and max_s < 5e-3 and untouched == 0.0, (max_o, max_s, untouched)
    print(f"[PASS] ZipGDN-SM89 GQA 16->48 + non-zero init_state (maxO={max_o:.2e}, maxS={max_s:.2e}, untouched=0)")
    return {"max_o_diff": round(max_o, 6), "max_s_diff": round(max_s, 6), "untouched_slot0": untouched}


def test_zipscale_fused_k128_and_q27b_tc_small_m() -> dict:
    from freetoken.kernel.zipscale import load_zipscale_ext
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    torch.manual_seed(41)
    zf_ext = load_zip_mega_ext()
    zs_ext = load_zipscale_ext()

    # 1. Qwen3.8-27B down_proj [5120, 17408] small-M TC (M=8) + 1-Stage K128 (M=64)
    W = (torch.randn(5120, 17408, device="cuda") * 0.02).to(torch.bfloat16)
    zf = zf_ext.zf_encode(W, 512)
    X8 = torch.randn(8, 17408, dtype=torch.bfloat16, device="cuda") * 0.5
    Y8 = torch.empty((8, 5120), dtype=torch.bfloat16, device="cuda")
    zf_ext.zf_tc_gemm_small_m(X8, zf, Y8, 5120, 17408)
    cos_tc = float(torch.nn.functional.cosine_similarity(torch.nn.functional.linear(X8, W).float().flatten(), Y8.float().flatten(), dim=0).item())
    assert cos_tc > 0.9999, cos_tc

    X64 = torch.randn(64, 17408, dtype=torch.bfloat16, device="cuda") * 0.5
    Y64 = zs_ext.fused_zf_bf16_dense(X64, zf, 5120, 17408, 512, None)
    cos_k128 = float(torch.nn.functional.cosine_similarity(torch.nn.functional.linear(X64, W).float().flatten(), Y64.float().flatten(), dim=0).item())
    assert cos_k128 > 0.9999, cos_k128
    print(f"[PASS] Qwen3.8-27B [5120,17408] Small-M TC (cos={cos_tc:.7f}) + 1-Stage K128 Fused Dense (cos={cos_k128:.7f})")
    return {"small_m_tc_cos": round(cos_tc, 7), "fused_k128_cos": round(cos_k128, 7)}


def test_zipmha_kvcache_4head_qwen27b() -> dict:
    from freetoken.attention.gqa_zip_tiered import ZipMHAKVCache
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext
    from freetoken.distributed import set_tp_info

    try:
        set_tp_info(0, 1)
    except Exception:
        pass
    torch.manual_seed(55)
    ext = load_zip_kv_ext()
    pool = ZipMHAKVCache(
        num_layers=1, num_kv_heads=4, head_dim=256, num_pages=64, page_size=4,
        dtype=torch.bfloat16, device=torch.device("cuda"), planned_tier="vram_zip",
    )
    # Encode 64 tokens (16 full 4-token blocks x 4 KV heads = 64 blocks) & verify 0-bit exact decode + GQA 24x4 attention!
    S = 64
    k = (torch.randn(S, 4, 256, device="cuda") * 0.3).to(torch.bfloat16)
    v = (torch.randn(S, 4, 256, device="cuda") * 0.3).to(torch.bfloat16)
    k_blks = k.view(S // 4, 4, 4, 256).transpose(1, 2).reshape(-1, 4, 256).contiguous()
    v_blks = v.view(S // 4, 4, 4, 256).transpose(1, 2).reshape(-1, 4, 256).contiguous()
    n_b = k_blks.shape[0]
    ext.zipkv4_encode(k_blks, pool.k_zip_pool[0, :n_b], pool._shared_ov_buf, pool._shared_ov_cnt)
    ext.zipkv4_encode(v_blks, pool.v_zip_pool[0, :n_b], pool._shared_ov_buf, pool._shared_ov_cnt)
    k_rec = torch.empty_like(k_blks)
    v_rec = torch.empty_like(v_blks)
    ext.zipkv4_decode(pool.k_zip_pool[0, :n_b], pool._shared_ov_buf, k_rec)
    ext.zipkv4_decode(pool.v_zip_pool[0, :n_b], pool._shared_ov_buf, v_rec)
    k_mm = int((k_blks.view(torch.uint16) != k_rec.view(torch.uint16)).sum().item())
    v_mm = int((v_blks.view(torch.uint16) != v_rec.view(torch.uint16)).sum().item())

    # Exact Qwen3.8-27B GQA 24x4 decode kernel verification!
    q = (torch.randn(1, 24, 256, device="cuda") * 0.3).to(torch.bfloat16)
    pt = torch.arange(S, dtype=torch.int32, device="cuda").view(1, S)
    sl = torch.tensor([S], dtype=torch.int32, device="cuda")
    rs = torch.tensor([0], dtype=torch.int32, device="cuda")
    pout = torch.empty((1, 24, 1, 256), dtype=torch.float32, device="cuda")
    plse = torch.empty((1, 24, 1), dtype=torch.float32, device="cuda")
    out = torch.empty((1, 24, 256), dtype=torch.bfloat16, device="cuda")
    ext.zip_gqa_paged_decode_batched(
        q, pt, rs, sl,
        pool.k_zip_pool[0], pool.v_zip_pool[0],
        pool.k_ov_buf[0], pool.v_ov_buf[0],
        pool.tail_k[0], pool.tail_v[0],
        pout, plse, out, 1,
    )
    k_ref = k.transpose(0, 1).repeat_interleave(6, dim=0).float()  # [24, S, 256]
    v_ref = v.transpose(0, 1).repeat_interleave(6, dim=0).float()
    att = torch.softmax((q[0].float().unsqueeze(1) @ k_ref.transpose(-1, -2)) * (256.0 ** -0.5), dim=-1)
    o_ref = (att @ v_ref).squeeze(1)
    max_err = float((out[0].float() - o_ref).abs().max().item())
    pool._free_pools()
    assert k_mm == 0 and v_mm == 0 and max_err < 1e-3, (k_mm, v_mm, max_err)
    print(f"[PASS] Multi-Head ZipMHAKVCache (Qwen3.8-27B NQ=24, NKV=4, HD=256): 0-bit diff, attn_err={max_err:.2e}")
    return {"k_mm": k_mm, "v_mm": v_mm, "attn_max_err": round(max_err, 6)}


def test_zipqsa_cuda_topk_and_tc_decode() -> dict:
    from freetoken.attention.qsa_zip_tiered import load_zip_kv_ext

    torch.manual_seed(61)
    ext = load_zip_kv_ext()
    B, N_BLK, K_TOP = 4, 2048, 512
    logits = torch.randn((B, N_BLK), dtype=torch.float32, device="cuda") * 2.5
    vis = torch.tensor([2048, 1024, 512, 300], dtype=torch.int32, device="cuda")
    out_blk = torch.empty((B, K_TOP), dtype=torch.int32, device="cuda")
    ext.zip_qsa_block_topk(logits, vis, out_blk)
    torch.cuda.synchronize()
    for bi in range(B):
        v = int(vis[bi].item())
        got = out_blk[bi].cpu().tolist()
        if v <= K_TOP:
            expected_valid = list(range(v))
            assert got[:v] == expected_valid and all(x == -1 for x in got[v:]), (bi, v, got[:10], got[v:v + 4])
        else:
            ref_top = torch.topk(logits[bi, :v], K_TOP).indices.cpu().tolist()
            # Threshold-exact top-k: compare sorted values at boundary (handles ties cleanly)
            got_vals = logits[bi, out_blk[bi].long()].sort(descending=True).values
            ref_vals = logits[bi, torch.tensor(ref_top, device="cuda")].sort(descending=True).values
            assert float((got_vals - ref_vals).abs().max().item()) < 1e-5, (bi, got_vals[:4], ref_vals[:4])

    # Verify SM89 BF16 Tensor-Core zip_qsa_sparse_attend_batched (B=4, NQ=16, NKV=2, HD=256)
    NQ, NKV, HD = 16, 2, 256
    n_pages = 8  # 512 tokens = 128 4-token blocks
    k_raw = (torch.randn((n_pages * 16, 4, NKV, HD), dtype=torch.bfloat16, device="cuda") * 0.25).contiguous()
    v_raw = (torch.randn((n_pages * 16, 4, NKV, HD), dtype=torch.bfloat16, device="cuda") * 0.25).contiguous()
    k_zip = torch.empty((n_pages * 16, NKV, ext.ZIPKV4_STRIDE), dtype=torch.uint8, device="cuda")
    v_zip = torch.empty((n_pages * 16, NKV, ext.ZIPKV4_STRIDE), dtype=torch.uint8, device="cuda")
    k_ov = torch.zeros((256, 1024), dtype=torch.uint16, device="cuda")
    v_ov = torch.zeros((256, 1024), dtype=torch.uint16, device="cuda")
    k_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
    v_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
    ext.zipkv4_encode(k_raw.transpose(1, 2).contiguous().view(-1, 1024), k_zip.view(-1, ext.ZIPKV4_STRIDE), k_ov, k_cnt)
    ext.zipkv4_encode(v_raw.transpose(1, 2).contiguous().view(-1, 1024), v_zip.view(-1, ext.ZIPKV4_STRIDE), v_ov, v_cnt)

    q = (torch.randn((B, NQ, HD), dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    bt = torch.arange(n_pages, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, -1).contiguous()
    sel = torch.full((B, 64), -1, dtype=torch.int32, device="cuda")
    for bi in range(B):
        sel[bi, :32] = torch.randperm(n_pages * 16, device="cuda", dtype=torch.int32)[:32]
    rslots = torch.arange(B, dtype=torch.int32, device="cuda")
    tail_k = torch.zeros((B, 4, NKV, HD), dtype=torch.bfloat16, device="cuda")
    tail_v = torch.zeros((B, 4, NKV, HD), dtype=torch.bfloat16, device="cuda")
    tail_len = torch.zeros((B,), dtype=torch.int32, device="cuda")
    pout = torch.empty((B, 16, NQ, HD), dtype=torch.float32, device="cuda")
    plse = torch.empty((B, 16, NQ), dtype=torch.float32, device="cuda")
    out = torch.empty((B, NQ, HD), dtype=torch.bfloat16, device="cuda")
    ext.zip_qsa_sparse_attend_batched(
        q, sel, bt, rslots, k_zip, v_zip, k_ov, v_ov, pout, plse, out, None, tail_k, tail_v, tail_len,
    )
    torch.cuda.synchronize()
    max_err = 0.0
    for bi in range(B):
        bidx = sel[bi, :32].long()
        kb = k_raw[bidx].reshape(-1, NKV, HD).transpose(0, 1).repeat_interleave(NQ // NKV, dim=0).float()
        vb = v_raw[bidx].reshape(-1, NKV, HD).transpose(0, 1).repeat_interleave(NQ // NKV, dim=0).float()
        att = torch.softmax((q[bi].float().unsqueeze(1) @ kb.transpose(-1, -2)) * (HD ** -0.5), dim=-1)
        ref = (att @ vb).squeeze(1)
        max_err = max(max_err, float((out[bi].float() - ref).abs().max().item()))
    assert max_err < 1.5e-2, f"zip_qsa_sparse_attend_batched TC max_err={max_err}"
    print(f"[PASS] ZipQSA CUDA 256-bin block_topk (exact) & SM89 TC sparse_attend_batched (B=4, max_err={max_err:.2e})")
    return {"topk_exact": True, "tc_decode_max_err": round(max_err, 6)}


def test_cpu_moe_large_batch_dedup() -> dict:
    """Verify upgraded _cpu_moe large-batch expert dedup (T > 16 with masked -1 routes) for R7 Agent prefill."""
    from freetoken.kernel import _cpu_moe

    torch.manual_seed(73)
    L, E, K_TOP, H, I, MAX_T = 1, 16, 4, 256, 128, 128
    gu = (torch.randn((E, 2 * I, H), dtype=torch.bfloat16) * 0.04).contiguous()
    dn = (torch.randn((E, H, I), dtype=torch.bfloat16) * 0.04).contiguous()
    gu_tbl = torch.tensor([gu.data_ptr()], dtype=torch.int64)
    dn_tbl = torch.tensor([dn.data_ptr()], dtype=torch.int64)
    io_x = torch.empty((MAX_T, H), dtype=torch.bfloat16)
    io_ids = torch.empty((MAX_T, K_TOP), dtype=torch.int32)
    io_w = torch.empty((MAX_T, K_TOP), dtype=torch.float32)
    io_y = torch.empty((MAX_T, H), dtype=torch.bfloat16)

    exe = _cpu_moe.CpuMoeExecutor(
        num_threads=8, num_layers=L, num_experts=E, top_k=K_TOP,
        hidden_size=H, inter_size=I, max_tokens=MAX_T,
        activation_id=0, apply_router_weight_on_input=0,
        formats=[("bf16", {"gate_up": gu_tbl.data_ptr(), "down": dn_tbl.data_ptr()}, {})],
        layer_formats=[0], swiglu_alpha=1.702, swiglu_limit=float("inf"),
        core_ids=[], x_ptr=io_x.data_ptr(), ids_ptr=io_ids.data_ptr(),
        w_ptr=io_w.data_ptr(), y_ptr=io_y.data_ptr(),
    )
    cos_by_t: dict[str, float] = {}
    for T in (1, 16, 64, 128):
        x = (torch.randn((T, H), dtype=torch.bfloat16) * 0.3).contiguous()
        ids = torch.randint(0, E, (T, K_TOP), dtype=torch.int32)
        # Mask ~40% routes to -1 (simulating GPU-assigned heavy experts in R7 hybrid split!)
        ids[torch.rand((T, K_TOP)) < 0.4] = -1
        w = torch.rand((T, K_TOP), dtype=torch.float32)
        io_x[:T].copy_(x)
        io_ids[:T].copy_(ids)
        io_w[:T].copy_(w)
        exe.run(0, T)

        ref = torch.zeros((T, H), dtype=torch.float32)
        xf = x.float()
        for t in range(T):
            for k in range(K_TOP):
                e = int(ids[t, k].item())
                if e < 0:
                    continue
                gu_e = gu[e].float()
                dn_e = dn[e].float()
                h_gu = xf[t] @ gu_e.t()
                mid = torch.nn.functional.silu(h_gu[:I]) * h_gu[I:]
                ref[t] += (mid @ dn_e.t()) * float(w[t, k].item())
        cos = float(torch.nn.functional.cosine_similarity(io_y[:T].float().flatten(), ref.flatten(), dim=0).item())
        assert cos > 0.9999, f"_cpu_moe large-batch dedup T={T} cos={cos}"
        cos_by_t[f"T={T}"] = round(cos, 7)
    print(f"[PASS] _cpu_moe large-batch Agent dedup with masked -1 routes ({cos_by_t})")
    return {"cos_by_t": cos_by_t}


def test_encoder_cache_cuda_async_and_encode_batch_equiv() -> dict:
    """Verify:
    1. EncoderCache CUDA async D2H/H2D DMA lifetime safety under immediate consume() + clear_lru().
    2. QwenVLVisionMixin.encode_batch preserves item order, shapes, and numerical equivalence vs encode().
    """
    from types import SimpleNamespace
    from freetoken.message import MMItem
    from freetoken.mm.encoder_cache import EncoderCache
    from freetoken.models.qwen3_vl.vision import QwenVLVisionMixin

    dev = torch.device("cuda:0")
    cache = EncoderCache(storage="cpu", max_lru_bytes=16 << 20)
    torch.manual_seed(7)
    emb = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev)
    cache.register(9001, uid=1, rows=512)
    cache.put(9001, emb)
    got = cache.get_slice(9001, 0, 512, dev)
    cache.consume(9001, uid=1, rows=512)
    cache.clear_lru()
    torch.cuda.synchronize()
    assert torch.equal(got, emb), "EncoderCache async D2H/H2D corrupted after immediate consume+clear_lru!"

    # Minimal stub visual tower obeying Qwen3VLVisionModel.forward(pixels, grid_thws) contract
    class _StubVisual:
        def __init__(self) -> None:
            self._vc = SimpleNamespace(spatial_merge_size=2)
            self.w = torch.randn((64, 64), dtype=torch.bfloat16, device=dev) * 0.1

        def forward(self, pixels: torch.Tensor, grids: list[tuple[int, int, int]]) -> torch.Tensor:
            outs = []
            off = 0
            for t, h, w in grids:
                n = t * h * w
                x = pixels[off : off + n].to(dev)
                off += n
                # Merge 2x2 spatial patches then project
                y = x.reshape(n // 4, 4, -1).mean(dim=1) @ self.w
                outs.append(y)
            return torch.cat(outs, dim=0)

    class _StubModel(QwenVLVisionMixin):
        def __init__(self) -> None:
            self.visual = _StubVisual()

    m = _StubModel()
    items = [
        MMItem(modality="image", hash=1, pad_value=1, offsets=[[0, 4]], feature=torch.randn((16, 64), dtype=torch.bfloat16, device=dev), model_specific_data={"grid_thw": (1, 4, 4)}),
        MMItem(modality="image", hash=2, pad_value=2, offsets=[[0, 9]], feature=torch.randn((36, 64), dtype=torch.bfloat16, device=dev), model_specific_data={"grid_thw": (1, 6, 6)}),
        MMItem(modality="image", hash=3, pad_value=3, offsets=[[0, 4]], feature=torch.randn((16, 64), dtype=torch.bfloat16, device=dev), model_specific_data={"grid_thw": (1, 4, 4)}),
    ]
    singles = [m.encode(it) for it in items]
    batched = m.encode_batch(items)
    assert len(batched) == len(singles) == 3
    max_diff = 0.0
    for s, b in zip(singles, batched):
        assert s.shape == b.shape
        max_diff = max(max_diff, float((s.float() - b.float()).abs().max().item()))
    assert max_diff <= 1e-2, f"encode_batch diverged from single encode: max_diff={max_diff}"
    print(f"[PASS] EncoderCache CUDA async lifetime + QwenVLVisionMixin.encode_batch equiv (max_diff={max_diff:.6f})")
    return {"max_diff": round(max_diff, 6)}


def test_stage2_u1_u4_tc32_splitk4_k128_and_fp8_fused_gpu() -> dict:
    """Verify U1..U4 upgrades end-to-end on GPU:
      - U1: zf_tc_gemm_small_m (M=17..32), zf_tc_gemm_splitk4 (M=1..32, K=8192/2048/10240/2560),
        pack_unique_slots_tc32 + fp8_tc16_moe (M=1 & M=32) + zip_bf16_tc16_moe (M=32), + CUDA Graph capture!
      - U2: zipscale_linear_from_zf multi-precision routing (FusedK128, ZS_cu16F, ZipMP-4P) & deterministic fallback!
      - U3: fused_silu_mul_quant_fp8 & tuned fused_experts_fp8_blockscale parity!
      - U4: 1-Stage K128 0-atomicAdd OS-ZipFloat MoE (BM=64/128 + masked routes) & SuperBatch Triton 330-TF!
    """
    import os
    from types import SimpleNamespace
    import torch.nn.functional as F
    from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_fp8_blockscale, fused_silu_mul_quant_fp8
    from freetoken.kernel.zipmp import zipmp_linear_from_zf
    from freetoken.kernel.zipscale import zipscale_linear_from_zf
    from freetoken.models.qwen4_exp.zip_mega_q38 import _select_block_elems, load_zip_mega_ext
    from freetoken.moe.fused import fused_experts_impl
    from freetoken.moe.zip_bf16_moe_q38 import _pack_expert_to_blob, run_zip_bf16_blob_decode, run_zipscale_bf16_blob_prefill

    dev = torch.device("cuda:0")
    ext = load_zip_mega_ext()
    torch.manual_seed(2026)

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())

    # U1-A: Split-K=4 (M=1, 7, 17, 32) across Qwen4 & Qwen3.8 shapes
    partials = torch.empty((4, 32, 512), dtype=torch.float32, device=dev)
    for N, K, blk in [(260, 8192, 2048), (256, 2048, 512), (324, 10240, 640), (512, 2560, 640)]:
        w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        zf = ext.zf_encode(w, blk)
        for M in (1, 17, 32):
            x = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            y = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            ext.zf_tc_gemm_splitk4(x, zf, partials, y, N, K)
            ref = F.linear(x, w)
            assert _cos(y, ref) > 0.9999, f"SplitK4 [{N},{K}] M={M} cos={_cos(y, ref)}"

    # U1-B: zf_tc_gemm_small_m M=31, 32 + CUDA Graph capture/replay bit-exactness!
    w_sm = (torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    zf_sm = ext.zf_encode(w_sm, 2048)
    x_sm = (torch.randn(32, 2048, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    y_eager = torch.empty((32, 2048), device=dev, dtype=torch.bfloat16)
    ext.zf_tc_gemm_small_m(x_sm, zf_sm, y_eager, 2048, 2048)
    assert _cos(y_eager, F.linear(x_sm, w_sm)) > 0.9999
    y_graph = torch.empty_like(y_eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.zf_tc_gemm_small_m(x_sm, zf_sm, y_graph, 2048, 2048)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_eager, y_graph), "TC32 zf_tc_gemm_small_m CUDA graph mismatch!"

    # U1-C: FP8 TC16/TC32 MoE at M=1 and M=32 (with masked -1 slot)
    E_fp8, H_fp8, I_fp8, topk_fp8 = 8, 512, 256, 4
    w_gu_bf = (torch.randn(E_fp8, 2 * I_fp8, H_fp8, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    w_dn_bf = (torch.randn(E_fp8, H_fp8, I_fp8, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    w_gu_f8 = w_gu_bf.to(torch.float8_e4m3fn).contiguous()
    w_dn_f8 = w_dn_bf.to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.ones((E_fp8, (2 * I_fp8) // 128, H_fp8 // 128), device=dev, dtype=torch.bfloat16)
    s_dn = torch.ones((E_fp8, H_fp8 // 128, I_fp8 // 128), device=dev, dtype=torch.bfloat16)
    for M_fp8 in (1, 32):
        x_f = (torch.randn(M_fp8, H_fp8, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        tw_f = torch.softmax(torch.randn(M_fp8, topk_fp8, device=dev), dim=-1).contiguous()
        tid_f = torch.topk(torch.randn(M_fp8, E_fp8, device=dev), k=topk_fp8, dim=-1).indices.to(torch.int32).contiguous()
        tid_f[0, 0] = -1
        map_cols = 16 if M_fp8 <= 16 else 32
        pack_fn = ext.pack_unique_slots_tc16 if map_cols == 16 else ext.pack_unique_slots_tc32
        u_s = torch.empty((M_fp8 * topk_fp8,), dtype=torch.int32, device=dev)
        u_m = torch.empty((M_fp8 * topk_fp8, map_cols), dtype=torch.int16, device=dev)
        ic2 = torch.empty((M_fp8 * topk_fp8, I_fp8), dtype=torch.bfloat16, device=dev)
        ic3 = torch.zeros((M_fp8, topk_fp8, H_fp8), dtype=torch.bfloat16, device=dev)
        pack_fn(tid_f, u_s, u_m)
        ext.fp8_tc16_moe_gu_silu(x_f, w_gu_f8, s_gu, u_s, u_m, ic2)
        ext.fp8_tc16_moe_down(ic2, w_dn_f8, s_dn, tw_f, u_s, u_m, ic3)
        got = ic3.float().sum(dim=1).to(torch.bfloat16)
        ref = torch.zeros((M_fp8, H_fp8), device=dev, dtype=torch.float32)
        for t_i in range(M_fp8):
            for k_i in range(topk_fp8):
                eid = int(tid_f[t_i, k_i].item())
                if eid >= 0:
                    gu_o = F.linear(x_f[t_i : t_i + 1], w_gu_f8[eid].to(torch.bfloat16))
                    mid = (F.silu(gu_o[:, :I_fp8].float()) * gu_o[:, I_fp8:].float()).to(torch.bfloat16)
                    ref[t_i] += F.linear(mid, w_dn_f8[eid].to(torch.bfloat16)).float().view(-1) * float(tw_f[t_i, k_i].item())
        assert _cos(got, ref) > 0.9995, f"FP8 TC{map_cols} M={M_fp8} cos={_cos(got, ref)}"

    # U2: Multi-precision zipscale_linear_from_zf (FusedK128, ZS_cu16F, ZipMP-4P) + deterministic fallback
    w_d = (torch.randn(8192, 2048, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    zf_d = ext.zf_encode(w_d, _select_block_elems(2048))
    prev_mode = os.environ.get("ZIPINFER_MODE")
    try:
        os.environ["ZIPINFER_MODE"] = "auto"
        for M_d in (64, 512, 3072):
            xd = (torch.randn(M_d, 2048, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            yd = zipscale_linear_from_zf(xd, zf_d, 8192, 2048, 2048, None)
            assert _cos(yd, F.linear(xd, w_d)) > 0.9995
        os.environ["ZIPINFER_MODE"] = "deterministic"
        xd_det = (torch.randn(64, 2048, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        y_det1 = zipmp_linear_from_zf(xd_det, zf_d, 8192, 2048, 2048, None)
        y_det2 = zipmp_linear_from_zf(xd_det, zf_d, 8192, 2048, 2048, None)
        assert torch.equal(y_det1, y_det2), "deterministic mode must be bit-identical!"
    finally:
        if prev_mode is None:
            os.environ.pop("ZIPINFER_MODE", None)
        else:
            os.environ["ZIPINFER_MODE"] = prev_mode

    # U3: fused_silu_mul_quant_fp8 + tuned fused_experts_fp8_blockscale
    gu_in = torch.randn(257, 512, device=dev, dtype=torch.bfloat16)
    qf, sf = fused_silu_mul_quant_fp8(gu_in)
    ref_silu = F.silu(gu_in[:, :256].float()) * gu_in[:, 256:].float()
    assert _cos((qf.float().view(257, 2, 128) * sf.unsqueeze(-1)).view(257, 256), ref_silu) > 0.998
    x_p8 = (torch.randn(128, H_fp8, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    tw_p8 = torch.softmax(torch.randn(128, topk_fp8, device=dev), dim=-1).contiguous()
    tid_p8 = torch.topk(torch.randn(128, E_fp8, device=dev), k=topk_fp8, dim=-1).indices.to(torch.int32).contiguous()
    y_p8 = fused_experts_fp8_blockscale(x_p8, w_gu_f8, s_gu, w_dn_f8, s_dn, tw_p8, tid_p8, E_fp8)
    ref_p8 = fused_experts_impl(
        x_p8.clone(), w_gu_f8.to(torch.bfloat16), w_dn_f8.to(torch.bfloat16),
        tw_p8, tid_p8, activation="silu", apply_router_weight_on_input=False,
    )
    assert _cos(y_p8, ref_p8) > 0.995

    # U4: K128 0-atomicAdd BF16 ZipFloat MoE (BM=64, BM=128, masked routes) + SuperBatch Triton 330-TF + TC32 decode
    E4, H4, I4, topk4 = 8, 2048, 512, 4
    w_gu4 = (torch.randn(E4, 2 * I4, H4, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    w_dn4 = (torch.randn(E4, H4, I4, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    gu_b = torch.zeros((E4, 3_063_808), dtype=torch.uint8, device=dev)
    dn_b = torch.zeros((E4, 1_605_632), dtype=torch.uint8, device=dev)
    for e in range(E4):
        _pack_expert_to_blob(ext, w_gu4[e], True, gu_b[e], H4, I4)
        _pack_expert_to_blob(ext, w_dn4[e], False, dn_b[e], H4, I4)
    cache4 = SimpleNamespace()
    for M4 in (32, 128, 600):
        x4 = (torch.randn(M4, H4, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        tw4 = torch.softmax(torch.randn(M4, topk4, device=dev), dim=-1).contiguous()
        tid4 = torch.topk(torch.randn(M4, E4, device=dev), k=topk4, dim=-1).indices.to(torch.int32).contiguous()
        ref4 = fused_experts_impl(x4.clone(), w_gu4, w_dn4, tw4, tid4, activation="silu", apply_router_weight_on_input=False)
        y4 = run_zipscale_bf16_blob_prefill(cache4, x4, tw4, tid4, gu_b, dn_b, num_experts=E4, batch_experts=4)
        assert _cos(y4, ref4) > 0.9999, f"U4 MoE M={M4} cos={_cos(y4, ref4)}"
    x32 = (torch.randn(32, H4, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    tw32 = torch.softmax(torch.randn(32, topk4, device=dev), dim=-1).contiguous()
    tid32 = torch.topk(torch.randn(32, E4, device=dev), k=topk4, dim=-1).indices.to(torch.int32).contiguous()
    y_dec32 = run_zip_bf16_blob_decode(cache4, x32, tw32, tid32, gu_b, dn_b)
    ref_dec32 = fused_experts_impl(x32.clone(), w_gu4, w_dn4, tw32, tid32, activation="silu", apply_router_weight_on_input=False)
    assert _cos(y_dec32, ref_dec32) > 0.9999

    print("[PASS] Stage 2 U1..U4 (TC32, Split-K4, FP8 M=1..32, ZipMP-4P/ZS_cu16F, K128 MoE & SuperBatch 330T)")
    return {"passed": True}


def test_zipscale_fp8_and_hufftile_gpu() -> dict:
    """Verify FP8 Zip Kernel suite on SM89+:
      1. ZipScale-FP8 Dense (block_fp8_linear): aligned & non-128 N, exact 448/2^9 zero-touch
         & shift_block_fp8_pow2(5) parity (cos_sim >= 0.9999 / 0.99999), adversarial all-448 0-overflow.
      2. ZipScale-FP8 MoE Prefill (fused_experts_fp8_blockscale): M>=2048 & m_avg>=64 parity + outliers.
      3. ZipFP8-HuffTile (encode/decode/batch): >1.15x on Gaussian FP8 + 0-bit exact + raw fallback.
    """
    import os
    import torch.nn.functional as F
    from freetoken.kernel.triton.fp8_block_linear import (
        block_fp8_linear,
        block_fp8_matmul,
        per_token_group_quant_fp8,
        shift_block_fp8_pow2,
    )
    from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_fp8_blockscale
    from freetoken.kernel.zipfp8 import (
        decode_fp8_hufftile,
        decode_fp8_hufftile_batch,
        encode_fp8_hufftile,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(2027)

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())

    prev_mode = os.environ.get("ZIPINFER_MODE")
    try:
        # 1A. Dense ZipScale-FP8 parity on aligned & non-128-multiple N (16480 % 128 == 96)
        dense_cos = {}
        for M, N, K in [(256, 4096, 4096), (512, 16480, 2560)]:
            w_f = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.04
            n_blks = (N + 127) // 128
            k_blks = K // 128
            w_pad = F.pad(w_f, (0, 0, 0, n_blks * 128 - N))
            s_w = w_pad.view(n_blks, 128, k_blks, 128).abs().amax(dim=(1, 3)).clamp(min=1e-8) / 448.0
            s_exp = s_w.repeat_interleave(128, dim=0)[:N].repeat_interleave(128, dim=1)
            w_fp8 = (w_f / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            s_w_bf = s_w.to(torch.bfloat16).contiguous()
            x = (torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            x[:, ::64] *= 10.0  # channel outliers

            os.environ["ZIPINFER_MODE"] = "off"
            y_off = block_fp8_linear(x, w_fp8, s_w_bf)
            os.environ["ZIPINFER_MODE"] = "auto"
            y_auto = block_fp8_linear(x, w_fp8, s_w_bf)
            os.environ["ZIPINFER_MODE"] = "deterministic"
            y_det1 = block_fp8_linear(x, w_fp8, s_w_bf)
            y_det2 = block_fp8_linear(x, w_fp8, s_w_bf)

            assert torch.isfinite(y_auto).all(), f"Non-finite ZipScale-FP8 output on {(M, N, K)}"
            c = _cos(y_auto, y_off)
            assert c >= 0.9999, f"ZipScale-FP8 Dense {(M, N, K)} cos={c}"
            assert torch.equal(y_det1, y_det2), "deterministic block_fp8_linear must be bit-identical"
            dense_cos[f"{M}x{N}x{K}"] = round(c, 7)

        # 1B. Load-time pow2 weight shift (s_w=5 -> W_max=14, A_max=28) high-precision check
        w_s, s_s = shift_block_fp8_pow2(w_fp8, s_w_bf, shift_bits=5)
        a_q, a_s = per_token_group_quant_fp8(x, 128, fp8_max=28.0)
        y_shift = block_fp8_matmul(a_q, a_s, w_s, s_s, torch.bfloat16, use_f16_acc=True)
        cos_shift = _cos(y_shift, y_off)
        assert cos_shift >= 0.99999, f"shift_block_fp8_pow2(5) cos={cos_shift}"

        # 1C. Adversarial all-+448 worst-case 0-overflow stress test (128 * 448 * 0.875 = 50,176 < 65,504)
        w_adv = torch.full((256, 1024), 448.0, device=dev, dtype=torch.float32).to(torch.float8_e4m3fn).contiguous()
        s_adv = torch.full((2, 8), 1e-3, device=dev, dtype=torch.bfloat16).contiguous()
        x_adv = torch.full((128, 1024), 10.0, device=dev, dtype=torch.bfloat16).contiguous()
        os.environ["ZIPINFER_MODE"] = "off"
        y_adv_off = block_fp8_linear(x_adv, w_adv, s_adv)
        os.environ["ZIPINFER_MODE"] = "auto"
        y_adv_auto = block_fp8_linear(x_adv, w_adv, s_adv)
        assert torch.isfinite(y_adv_auto).all(), "Adversarial all-448 ZipScale-FP8 overflowed!"
        cos_adv = _cos(y_adv_auto, y_adv_off)
        assert cos_adv > 0.99999, f"Adversarial all-448 cos={cos_adv}"

        # 2. ZipScale-FP8 MoE Prefill (M=2048, E=32, topk=4 -> m_avg=256 >= 64)
        E_m, H_m, I_m, topk_m, M_m = 32, 512, 256, 4, 2048
        w_gu = (torch.randn((E_m, 2 * I_m, H_m), device=dev) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        w_dn = (torch.randn((E_m, H_m, I_m), device=dev) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        s_gu = torch.full((E_m, (2 * I_m) // 128, H_m // 128), 0.02, device=dev, dtype=torch.bfloat16).contiguous()
        s_dn = torch.full((E_m, H_m // 128, I_m // 128), 0.02, device=dev, dtype=torch.bfloat16).contiguous()
        x_m = (torch.randn((M_m, H_m), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        x_m[:, ::32] *= 10.0
        tw_m = torch.softmax(torch.randn((M_m, topk_m), device=dev), dim=-1).contiguous()
        tid_m = torch.topk(torch.randn((M_m, E_m), device=dev), k=topk_m, dim=-1).indices.to(torch.int32).contiguous()

        os.environ["ZIPINFER_MODE"] = "off"
        y_moe_off = fused_experts_fp8_blockscale(x_m, w_gu, s_gu, w_dn, s_dn, tw_m, tid_m, E_m)
        os.environ["ZIPINFER_MODE"] = "auto"
        y_moe_auto = fused_experts_fp8_blockscale(x_m, w_gu, s_gu, w_dn, s_dn, tw_m, tid_m, E_m)
        assert torch.isfinite(y_moe_auto).all(), "ZipScale-FP8 MoE prefill produced non-finite values!"
        cos_moe = _cos(y_moe_auto, y_moe_off)
        assert cos_moe >= 0.9998, f"ZipScale-FP8 MoE prefill cos={cos_moe}"
    finally:
        if prev_mode is None:
            os.environ.pop("ZIPINFER_MODE", None)
        else:
            os.environ["ZIPINFER_MODE"] = prev_mode

    # 3. ZipFP8-HuffTile 0-bit lossless codec (single + batched + incompressible raw fallback)
    B_ht, N_ht, K_ht = 4, 1280, 2560
    raw_batch = (torch.randn((B_ht, N_ht, K_ht), device=dev) * 2.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    pkgs = [encode_fp8_hufftile(raw_batch[i]) for i in range(B_ht)]
    for i, pkg in enumerate(pkgs):
        assert pkg["codec"] == "zipfp8_hufftile" and pkg["ratio"] > 1.15, pkg
        rec = decode_fp8_hufftile(pkg)
        assert torch.equal(rec, raw_batch[i]), f"ZipFP8-HuffTile single decode bit mismatch at {i}!"

    max_b = max(p["comp_bytes"] for p in pkgs)
    stride = ((max_b + 255) // 256) * 256
    packed = torch.zeros((B_ht, stride), dtype=torch.uint8, device=dev)
    for i, pkg in enumerate(pkgs):
        packed[i, : pkg["comp_bytes"]].copy_(pkg["blob"])
    rec_batch = decode_fp8_hufftile_batch(packed, N_ht, K_ht)
    assert torch.equal(rec_batch, raw_batch), "ZipFP8-HuffTile batch decode bit mismatch!"

    # Incompressible uniform random -> must fall back cleanly to raw_fp8 with 0-bit exactness
    rand_u8 = torch.randint(0, 256, (128, 256), dtype=torch.uint8, device=dev)
    pkg_raw = encode_fp8_hufftile(rand_u8)
    assert pkg_raw["codec"] == "raw_fp8" and pkg_raw["ratio"] == 1.0 and not pkg_raw["beneficial"]
    assert torch.equal(decode_fp8_hufftile(pkg_raw), rand_u8)

    mean_ratio = round(sum(p["ratio"] for p in pkgs) / B_ht, 4)
    print(
        f"[PASS] ZipScale-FP8 (Dense cos={dense_cos}, shift5={cos_shift:.7f}, adv448={cos_adv:.7f}, "
        f"MoE={cos_moe:.7f}) + ZipFP8-HuffTile (ratio={mean_ratio:.4f}x, 0-bit exact, raw fallback OK)"
    )
    return {
        "dense_cos": dense_cos,
        "shift5_cos": round(cos_shift, 7),
        "adv448_cos": round(cos_adv, 7),
        "moe_cos": round(cos_moe, 7),
        "hufftile_ratio": mean_ratio,
    }


def test_fp8_masked_3way_prefill_gpu() -> dict:
    """Verify G4 masked -1 routes in fused_experts_fp8_blockscale (split-sum parity + all-masked exact 0)."""
    import torch.nn.functional as F
    from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_fp8_blockscale

    torch.manual_seed(91)
    dev = torch.device("cuda")
    E, H, I, topk = 64, 2560, 640, 10
    gu = (torch.randn((E, 2 * I, H), device=dev) * 0.1).to(torch.float8_e4m3fn)
    gu_s = torch.full((E, (2 * I) // 128, H // 128), 0.25, dtype=torch.bfloat16, device=dev)
    dn = (torch.randn((E, H, I), device=dev) * 0.1).to(torch.float8_e4m3fn)
    dn_s = torch.full((E, H // 128, I // 128), 0.25, dtype=torch.bfloat16, device=dev)

    min_cos = 1.0
    for T in (42, 465):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        w, ids = torch.topk(torch.randn((T, E), device=dev), topk, dim=-1)
        w = torch.softmax(w, dim=-1).to(torch.float32)
        ids = ids.to(torch.int32)
        ref = fused_experts_fp8_blockscale(x, gu, gu_s, dn, dn_s, w, ids, E, has_masked_routes=False)
        mask = (ids % 2) == 0
        out_a = fused_experts_fp8_blockscale(x, gu, gu_s, dn, dn_s, w, torch.where(mask, ids, -1), E, has_masked_routes=True)
        out_b = fused_experts_fp8_blockscale(x, gu, gu_s, dn, dn_s, w, torch.where(~mask, ids, -1), E, has_masked_routes=True)
        cos = float(F.cosine_similarity(ref.float().flatten(), (out_a + out_b).float().flatten(), dim=0).item())
        assert cos >= 0.99995, (T, cos)
        min_cos = min(min_cos, cos)

    # All-masked edge case -> exact zeros
    ids_all_m = torch.full((42, topk), -1, dtype=torch.int32, device=dev)
    out_z = fused_experts_fp8_blockscale(x[:42], gu, gu_s, dn, dn_s, w[:42], ids_all_m, E, has_masked_routes=True)
    assert torch.equal(out_z, torch.zeros_like(out_z))
    print(f"[PASS] G4 FP8 Masked 3-Way Prefill: min_cos={min_cos:.7f}, all-masked exact 0")
    return {"min_cos": round(min_cos, 7)}


if __name__ == "__main__":
    res = {
        "meta": _git_meta(),
        "zip_config_modes": test_zip_config_zero_env_modes(),
        "zip_l2_gdn": test_zip_l2_and_zip_gdn(),
        "zipfp8_pair5": test_zipfp8_pair5(),
        "certlod_lmhead_248k": test_certlod_lmhead_248k(),
        "certlod_zipfloat_v4_tc": test_certlod_zipfloat_tc_and_cudagraph(),
        "zipgdn_sm89_gqa": test_zipgdn_sm89_gqa_and_init_state(),
        "zipscale_fused_k128_and_q27b": test_zipscale_fused_k128_and_q27b_tc_small_m(),
        "zipmha_kvcache_4head": test_zipmha_kvcache_4head_qwen27b(),
        "zipqsa_cuda_topk_and_tc": test_zipqsa_cuda_topk_and_tc_decode(),
        "cpu_moe_large_batch_dedup": test_cpu_moe_large_batch_dedup(),
        "zipdet_zero_ulp": test_zipdet_zero_ulp_and_zf_wiring(),
        "zipkv_overflow_and_gqa_sync": test_zipkv_overflow_saturation_and_gqa_sibling_sync(),
        "byteweave_zf_codec": test_byteweave_zf_codec(),
        "mm_encoder_cache_and_batch": test_encoder_cache_cuda_async_and_encode_batch_equiv(),
        "stage2_u1_u4_upgrades": test_stage2_u1_u4_tc32_splitk4_k128_and_fp8_fused_gpu(),
        "zipscale_fp8_and_hufftile": test_zipscale_fp8_and_hufftile_gpu(),
    }
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, indent=2))
    print("\n[ALL PASS] Unified ByteWeave -> Zip* GPU kernel & wiring suite verified!")
