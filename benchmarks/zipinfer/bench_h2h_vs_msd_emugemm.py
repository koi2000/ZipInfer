#!/usr/bin/env python3
"""Head-to-Head Frontier-Model Matrix & Outlier Comparison:
ZipScale-FP16 (Ours) vs. Latest 2025-2026 Methods on RTX 4090 (SM89):

  1. cuBLAS BF16-F32        (Stock Uncompressed Baseline, 165T ceiling)
  2. Comp-BF16           (DFloat11 NeurIPS'25 / ZipServ ASPLOS'26 decompress-to-BF16 prefill)
  3. MSD-W8A16              (Zheng et al., arXiv:2605.13915: Two-Pass INT8 Activation Decomp + W8 INT8 TC; lossy weights!)
  4. MSD-3Slice / EmuGEMM-I (arXiv:2606.25453 / GEMMul8: 3-Pass Triangular Lossless INT8 TC Emulation)
  5. ZipMP-4Pipe            (Our 4-Pipe INT8 + 2x SpINT4 + BF16 Outlier Comparator)
  6. ZipScale-FP16 (Ours)   (Direct 0-SMEM OS-ZipFloat Metadata Pow2-FP16 + 0.96% Idle-FP32 Drain)

Models (ALL >= 27B Frontier Checkpoints):
  - Qwen3.8-27B (52 GiB Dense): L0 down_proj (5120x17408), L0 gate_proj (17408x5120), L0 in_proj_qkv (10240x5120)
  - Qwen4-35B-A3B (106 GiB MoE): L0 in_proj_qkv (8192x2048)
  - Qwen3.8-Flash-Next (336 GiB MoE): L0 in_proj_qkv (10240x2560)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))

import safetensors
import torch
import torch.nn.functional as F

sys.path.insert(0, str(_REPO_ROOT / "python"))
from freetoken.kernel.msd_baseline import (
    msd_3slice_lossless_linear,
    msd_quantize_1pass,
    msd_quantize_2pass,
    msd_w8a16_linear,
)
from freetoken.kernel.zipmp import load_zipmp_ext, transcode_zf_to_zipmp, zipmp_linear_packed
from freetoken.kernel.zipscale import load_zipscale_ext, zipscale_linear_packed
from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext


def load_real_weight(model_path: str, key: str, dev: torch.device) -> torch.Tensor:
    idx = json.load(open(os.path.join(model_path, "model.safetensors.index.json")))["weight_map"]
    shard = idx[key]
    with safetensors.safe_open(os.path.join(model_path, shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(dev, dtype=torch.bfloat16).contiguous()


def bench_cuda_ms(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters


def compute_fidelity(y_ref: torch.Tensor, y_test: torch.Tensor) -> dict:
    r = y_ref.float().flatten()
    t = y_test.float().flatten()
    finite = torch.isfinite(t)
    nan_inf = int((~finite).sum().item())
    if nan_inf > 0:
        return {
            "cos": float("nan"), "rel_l2": float("inf"), "max_abs": float("inf"),
            "bf16_exact_pct": 0.0, "nan_inf_pct": round(100.0 * nan_inf / t.numel(), 2),
        }
    cos = float(F.cosine_similarity(r, t, dim=0).item())
    rel_l2 = float(((r - t).norm() / (r.norm() + 1e-12)).item())
    max_abs = float((r - t).abs().max().item())
    exact_pct = float((y_ref.view(torch.uint16) == y_test.to(torch.bfloat16).view(torch.uint16)).float().mean().item()) * 100.0
    return {
        "cos": round(cos, 8), "rel_l2": round(rel_l2, 6), "max_abs": round(max_abs, 4),
        "bf16_exact_pct": round(exact_pct, 2), "nan_inf_pct": 0.0,
    }


def main():
    dev = torch.device("cuda:0")
    zf_ext = load_zip_mega_ext()
    _ = load_zipmp_ext()
    zs_ext = load_zipscale_ext()

    real_cases = [
        ("Qwen3.8-27B_L0_down",       os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),      "model.language_model.layers.0.mlp.down_proj.weight"),
        ("Qwen3.8-27B_L0_gate",       os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),      "model.language_model.layers.0.mlp.gate_proj.weight"),
        ("Qwen3.8-27B_L0_qkv",        os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ("Qwen4-35B_L0_qkv",          os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ("Qwen3.8-Flash_L0_qkv",      os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next"),"model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
    ]

    print("=== 1. Frontier Real-Weight H2H: ZipScale-FP16 vs MSD-W8A16 vs MSD-3Slice/EmuGEMM vs ZipMP (M=4096) ===", flush=True)
    matrix_results = []
    for label, mpath, key in real_cases:
        w = load_real_weight(mpath, key, dev)
        N, K = int(w.shape[0]), int(w.shape[1])
        blk = next((b for b in (2560, 2048, 640, 512, 320, 256) if K % b == 0), 256)
        zf = zf_ext.zf_encode(w, blk)
        raw_mb = round(w.numel() * 2 / 2**20, 2)
        comp_mb = round(sum(t.numel() * t.element_size() for t in zf) / 2**20, 2)

        torch.manual_seed(17)
        M = 4096
        x = (torch.randn((M, K), device=dev, dtype=torch.float32) * 0.5)
        x[:, :32] *= 200.0
        x = x.to(torch.bfloat16).contiguous()

        w_tmp = torch.empty_like(w)
        pw_mp = transcode_zf_to_zipmp(zf, N, K, blk)
        w_f16, e_w = zs_ext.transcode_zf(zf, N, K, blk)
        w_msd1, s_msd1 = msd_quantize_1pass(w)
        w_msd2_1, w_msd2_2, s_msd2 = msd_quantize_2pass(w)

        def _msd_w8_from_zf():
            zf_ext.zf_decode_to_bf16(zf, w_tmp, blk)
            wq, sw = msd_quantize_1pass(w_tmp)
            return msd_w8a16_linear(x, wq, sw)

        def _msd_3s_from_zf():
            zf_ext.zf_decode_to_bf16(zf, w_tmp, blk)
            wq1, wq2, sw = msd_quantize_2pass(w_tmp)
            return msd_3slice_lossless_linear(x, wq1, wq2, sw)

        y_ref   = F.linear(x, w)
        y_msd8  = msd_w8a16_linear(x, w_msd1, s_msd1)
        y_msd3s = msd_3slice_lossless_linear(x, w_msd2_1, w_msd2_2, s_msd2)
        y_mp    = zipmp_linear_packed(x, pw_mp, None, mode="dualspw", peel_frac=0.02)
        y_zs    = zipscale_linear_packed(x, w_f16, e_w, None)

        ms_cublas   = bench_cuda_ms(lambda: F.linear(x, w))
        ms_zm_e2e   = bench_cuda_ms(lambda: (zf_ext.zf_decode_to_bf16(zf, w_tmp, blk), F.linear(x, w_tmp)))
        ms_msd8_cor = bench_cuda_ms(lambda: msd_w8a16_linear(x, w_msd1, s_msd1))
        ms_msd8_e2e = bench_cuda_ms(_msd_w8_from_zf)
        ms_msd3_cor = bench_cuda_ms(lambda: msd_3slice_lossless_linear(x, w_msd2_1, w_msd2_2, s_msd2))
        ms_msd3_e2e = bench_cuda_ms(_msd_3s_from_zf)
        ms_mp_e2e   = bench_cuda_ms(lambda: zipmp_linear_packed(x, transcode_zf_to_zipmp(zf, N, K, blk), None, mode="dualspw", peel_frac=0.02))
        ms_zs_cor   = bench_cuda_ms(lambda: zipscale_linear_packed(x, w_f16, e_w, None))
        ms_zs_e2e   = bench_cuda_ms(lambda: zipscale_linear_packed(x, *zs_ext.transcode_zf(zf, N, K, blk), None))

        flops = 2.0 * M * N * K
        tf = lambda ms: round(flops / (ms * 1e9), 1)
        row = {
            "label": label, "N": N, "K": K, "M": M, "raw_mb": raw_mb, "comp_mb": comp_mb,
            "latency_ms": {
                "cublas_bf16": round(ms_cublas, 3),
                "comp_bf16_e2e": round(ms_zm_e2e, 3),
                "msd_w8a16_core": round(ms_msd8_cor, 3),
                "msd_w8a16_e2e": round(ms_msd8_e2e, 3),
                "msd_3slice_core": round(ms_msd3_cor, 3),
                "msd_3slice_e2e": round(ms_msd3_e2e, 3),
                "zipmp_4pipe_e2e": round(ms_mp_e2e, 3),
                "zipscale_fp16_core": round(ms_zs_cor, 3),
                "zipscale_fp16_e2e": round(ms_zs_e2e, 3),
            },
            "tflops": {
                "cublas_bf16": tf(ms_cublas),
                "comp_bf16_e2e": tf(ms_zm_e2e),
                "msd_w8a16_core": tf(ms_msd8_cor),
                "msd_w8a16_e2e": tf(ms_msd8_e2e),
                "msd_3slice_core": tf(ms_msd3_cor),
                "msd_3slice_e2e": tf(ms_msd3_e2e),
                "zipmp_4pipe_e2e": tf(ms_mp_e2e),
                "zipscale_fp16_core": tf(ms_zs_cor),
                "zipscale_fp16_e2e": tf(ms_zs_e2e),
            },
            "fidelity_200x_outlier": {
                "msd_w8a16": compute_fidelity(y_ref, y_msd8),
                "msd_3slice_lossless": compute_fidelity(y_ref, y_msd3s),
                "zipmp_4pipe": compute_fidelity(y_ref, y_mp),
                "zipscale_fp16": compute_fidelity(y_ref, y_zs),
            },
        }
        matrix_results.append(row)
        print(
            f"  [{label:22s} {N:5d}x{K:5d}] "
            f"BF16={tf(ms_cublas):5.1f}T | ZM={tf(ms_zm_e2e):5.1f}T | "
            f"MSD-W8(cor/e2e)={tf(ms_msd8_cor):5.1f}/{tf(ms_msd8_e2e):5.1f}T | "
            f"MSD-3S/Emu(cor/e2e)={tf(ms_msd3_cor):5.1f}/{tf(ms_msd3_e2e):5.1f}T | "
            f"ZipMP={tf(ms_mp_e2e):5.1f}T | ZipScale(cor/e2e)={tf(ms_zs_cor):5.1f}/{tf(ms_zs_e2e):5.1f}T\n"
            f"     rel_L2: MSD-W8={row['fidelity_200x_outlier']['msd_w8a16']['rel_l2']:.5f} (Ex={row['fidelity_200x_outlier']['msd_w8a16']['bf16_exact_pct']:4.1f}%) | "
            f"MSD-3S={row['fidelity_200x_outlier']['msd_3slice_lossless']['rel_l2']:.5f} (Ex={row['fidelity_200x_outlier']['msd_3slice_lossless']['bf16_exact_pct']:4.1f}%) | "
            f"ZipMP={row['fidelity_200x_outlier']['zipmp_4pipe']['rel_l2']:.5f} | "
            f"ZipScale={row['fidelity_200x_outlier']['zipscale_fp16']['rel_l2']:.5f} (Ex={row['fidelity_200x_outlier']['zipscale_fp16']['bf16_exact_pct']:4.1f}%)",
            flush=True,
        )
        del w, zf, w_tmp, pw_mp, w_f16, e_w, w_msd1, s_msd1, w_msd2_1, w_msd2_2, s_msd2, x
        torch.cuda.empty_cache()

    # 2. Extreme SwiGLU Outlier Stress Sweep on REAL Qwen3.8-27B L0 down_proj (5120x17408)
    print("\n=== 2. Extreme SwiGLU Outlier Stress Test on Qwen3.8-27B L0 down_proj (5120x17408) ===", flush=True)
    w_dn = load_real_weight(os.path.join(_MODEL_ROOT, "Qwen3.8-27B"), "model.language_model.layers.0.mlp.down_proj.weight", dev)
    N, K = int(w_dn.shape[0]), int(w_dn.shape[1])
    zf_dn = zf_ext.zf_encode(w_dn, 256)
    pw_dn = transcode_zf_to_zipmp(zf_dn, N, K, 256)
    wf_dn, ew_dn = zs_ext.transcode_zf(zf_dn, N, K, 256)
    w_m1, s_m1 = msd_quantize_1pass(w_dn)
    w_m2_1, w_m2_2, s_m2 = msd_quantize_2pass(w_dn)
    w_raw_fp16 = w_dn.to(torch.float16).contiguous()

    outlier_sweep = []
    for mult in (10.0, 200.0, 2000.0, 20000.0, 150000.0):
        torch.manual_seed(99)
        x = (torch.randn((2048, K), device=dev, dtype=torch.float32) * 0.5)
        x[:, :64] *= mult
        x_bf = x.to(torch.bfloat16).contiguous()
        peak_x = round(float(x_bf.abs().max().item()), 1)

        y_ref = F.linear(x_bf, w_dn)
        f_naive = compute_fidelity(y_ref, F.linear(x_bf.to(torch.float16), w_raw_fp16))
        f_msd8  = compute_fidelity(y_ref, msd_w8a16_linear(x_bf, w_m1, s_m1))
        f_msd3s = compute_fidelity(y_ref, msd_3slice_lossless_linear(x_bf, w_m2_1, w_m2_2, s_m2))
        f_mp    = compute_fidelity(y_ref, zipmp_linear_packed(x_bf, pw_dn, None, mode="dualspw", peel_frac=0.02))
        f_zs    = compute_fidelity(y_ref, zipscale_linear_packed(x_bf, wf_dn, ew_dn, None))
        outlier_sweep.append({
            "outlier_mult": mult, "peak_abs_x": peak_x,
            "naive_fp16": f_naive, "msd_w8a16": f_msd8, "msd_3slice": f_msd3s,
            "zipmp_4pipe": f_mp, "zipscale_fp16": f_zs,
        })
        print(
            f"  [mult={mult:8.0f}x | peak={peak_x:9.1f}] "
            f"Naive={f_naive['nan_inf_pct']:5.1f}%NaN | "
            f"MSD-W8={f_msd8['rel_l2']:.5f}(Ex={f_msd8['bf16_exact_pct']:4.1f}%) | "
            f"MSD-3S={f_msd3s['rel_l2']:.5f}(Ex={f_msd3s['bf16_exact_pct']:4.1f}%) | "
            f"ZipMP={f_mp['rel_l2']:.5f} | "
            f"ZipScale={f_zs['rel_l2']:.5f}(Ex={f_zs['bf16_exact_pct']:4.1f}%)",
            flush=True,
        )

    out_path = (_RESULTS_DIR / "arxiv_h2h_vs_msd_emugemm_frontier.json")
    out_path.write_text(json.dumps({"matrix_results": matrix_results, "outlier_sweep": outlier_sweep}, indent=2))
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
