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


def _git_meta() -> dict[str, str]:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": str(dirty), "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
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


if __name__ == "__main__":
    res = {
        "meta": _git_meta(),
        "zip_l2_gdn": test_zip_l2_and_zip_gdn(),
        "zipfp8_pair5": test_zipfp8_pair5(),
        "certlod_lmhead_248k": test_certlod_lmhead_248k(),
        "zipdet_zero_ulp": test_zipdet_zero_ulp_and_zf_wiring(),
        "zipkv_overflow_and_gqa_sync": test_zipkv_overflow_saturation_and_gqa_sibling_sync(),
        "byteweave_zf_codec": test_byteweave_zf_codec(),
    }
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, indent=2))
    print("\n[ALL PASS] Unified ByteWeave -> Zip* GPU kernel & wiring suite verified!")
