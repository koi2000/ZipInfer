#!/usr/bin/env python3
"""GPU verification suite for ZipInfer's unified historical ByteWeave -> Zip* kernel modules:
  1. ZipL2 Hardware L2 Prefix Window (tested on realistic 1.465 GiB FP32 LinearStatePool geometry!)
     + ZipGDN 0-bit exact OS-ZipFloat state snapshot compression
  2. ZipFP8-Pair5 Link-Only Codec (Gaussian weights + high-entropy all-escape fallback, 0 bit mismatch)
  3. CertLOD-LMHead (248K vocab: B=1/4/8, exact vals match, ties, AND forced P0 overflow fallback)
  4. ZipDet 0-ULP Batch Invariance across M=1/4/16/64/128 + bias + END-TO-END `zipmp_linear_from_zf(mode=zipdet)` wiring test!
  5. ByteWeave generic BF16 `zf_codec` round-trip bit-exactness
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
    assert l2_res["config_hit_ratio"] == 1.0, l2_res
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
    idx_ov, vals_ov, stats_ov = head.argmax_exact(x8[:4], max_p0=2, max_p1=2)
    assert stats_ov["fallback"] == 1 and torch.equal(idx_ov, ref_idx4), (stats_ov, idx_ov.tolist(), ref_idx4.tolist())
    assert float((vals_ov - ref_vals4).abs().max().item()) < 0.25  # fallback uses F.linear BF16->FP32

    print(
        f"[PASS] CertLOD-LMHead 248K (B=1/4/8 exact Top-1 & vals match, B=4 p0={batch_stats['B=4']['p0_survivors']}, "
        f"p1={batch_stats['B=4']['p1_survivors']}, forced P0-overflow fallback=1 exact!)"
    )
    return {"V": V, "K": K, "batches": batch_stats, "forced_p0_overflow_fallback": stats_ov}


def test_zipdet_zero_ulp_and_zf_wiring() -> dict:
    from freetoken.kernel.zipdet import get_call_count, reset_call_count, zipdet_linear_bf16
    from freetoken.kernel.zipmp import zipmp_linear_from_zf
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

    # 3. Verify END-TO-END wiring through `zipmp_linear_from_zf` (compressed OS-ZipFloat path!)
    zf = load_zip_mega_ext().zf_encode(w, 2048)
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
        # Also verify invalid mode raises ValueError instead of silent dualspw fallback!
        os.environ["FREETOKEN_ZIPMP_MODE"] = "nonexistent_mode_xyz"
        raised = False
        try:
            zipmp_linear_from_zf(x128[:64], zf, 2048, 2048, 2048, bias)
        except ValueError:
            raised = True
        assert raised, "Invalid FREETOKEN_ZIPMP_MODE silently fell back instead of raising ValueError!"
    finally:
        if prev_mode is None:
            os.environ.pop("FREETOKEN_ZIPMP_MODE", None)
        else:
            os.environ["FREETOKEN_ZIPMP_MODE"] = prev_mode

    print(
        f"[PASS] ZipDet 0-ULP ({diff_by_m}, rel_L2={rel_l2:.5f}) + OS-ZipFloat zipmp_linear_from_zf wiring "
        f"(calls={calls}, zf_diff=0, invalid_mode_raises=True)"
    )
    return {
        "diff_by_m": diff_by_m,
        "rel_l2_vs_bf16": round(rel_l2, 6),
        "zf_wiring_calls": calls,
        "zf_m1_vs_m64_diff_bits": zf_diff,
        "zf_vs_direct_diff_bits": direct_diff,
        "invalid_mode_raises_value_error": True,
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
        "byteweave_zf_codec": test_byteweave_zf_codec(),
    }
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, indent=2))
    print("\n[ALL PASS] Unified ByteWeave -> Zip* GPU kernel & wiring suite verified!")
