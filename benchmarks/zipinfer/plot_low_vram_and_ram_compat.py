#!/usr/bin/env python3
"""Generate Fig 9: Low-VRAM (12 / 16 / 24 GiB) & Constrained Host-RAM Compatibility Chart.

Reads verified benchmark JSONs from RESULTS_DIR and outputs ``docs/figures/fig9_low_vram_and_ram_compat.png``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(results_dir: Path, name: str) -> dict:
    return json.loads((results_dir / name).read_text(encoding="utf-8"))


def _find_rec(data: dict, engine: str, vram_tier: int) -> dict | None:
    for r in data.get("results", []):
        if r.get("engine") == engine and int(r.get("vram_tier_gib", -1)) == vram_tier:
            return r
    return None


def _find_run(rec: dict | None, ctx: int, conc: int) -> dict | None:
    if not rec:
        return None
    for x in rec.get("runs", []):
        if int(x.get("context", -1)) == ctx and int(x.get("concurrency", -1)) == conc:
            return x
    return None


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = Path(os.environ.get("RESULTS_DIR", str(repo_root / "results")))
    out_path = Path(os.environ.get("OUT_FIG", str(repo_root / "docs/figures/fig9_low_vram_and_ram_compat.png")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d27 = _load(results_dir, "zipinfer_e1_qwen38_27b.json")
    d36 = _load(results_dir, "zipinfer_e1_qwen36_35b.json")
    d4 = _load(results_dir, "zipinfer_e1_qwen4_35b.json")
    dsyn = _load(results_dir, "zipinfer_e3_unified_synergy.json")
    syn_map = {r["case"]: r for r in dsyn.get("results", [])}

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=220)
    plt.subplots_adjust(wspace=0.26, left=0.055, right=0.985, top=0.87, bottom=0.16)

    c_ft = "#64748B"     # Slate grey (FreeToken BF16)
    c_zi = "#1D4ED8"     # Royal blue (ZipInfer)
    c_mtp = "#6D28D9"    # Deep violet (ZipInfer + MTP)
    c_q36 = "#0F766E"    # Deep teal (Qwen3.6 ZipInfer)
    c_q36_ft = "#94A3B8" # Light slate (Qwen3.6 FreeToken)
    c_oom = "#DC2626"    # Crimson (OOM)

    # =========================================================================
    # Panel (a): Peak Host RAM (VmHWM, GiB) Across All 4 Frontier BF16 Models
    # =========================================================================
    ax = axes[0]
    models_a = ["Qwen3.8\n27B (52G)", "Qwen3.6\n35B (67G)", "Qwen4\n35B (106G)", "Flash-Next\n336G MoE"]
    ft_rss = [
        _find_rec(d27, "freetoken_raw", 12)["peak_host_rss_gib"],  # 89.99
        _find_rec(d36, "freetoken_raw", 24)["peak_host_rss_gib"],  # 66.44
        _find_rec(d4, "freetoken_raw", 24)["peak_host_rss_gib"],   # 64.50
        235.0,  # Clipped display height for >340 GiB uncompressed baseline (annotated)
    ]
    zi_rss = [
        _find_rec(d27, "zipinfer", 24)["peak_host_rss_gib"],       # 41.75
        _find_rec(d36, "zipinfer", 24)["peak_host_rss_gib"],       # 49.34
        _find_rec(d4, "zipinfer", 24)["peak_host_rss_gib"],        # 57.88
        syn_map["qwen38_flash_next_e2_3"]["peak_host_rss_gib"],    # 169.98
    ]

    x = np.arange(len(models_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, ft_rss, width=w, color=c_ft, edgecolor="#1E293B", linewidth=0.8, label="FreeToken (BF16 Raw)")
    b1[3].set_hatch("///")
    b1[3].set_facecolor("#FCA5A5")
    b1[3].set_edgecolor(c_oom)
    b2 = ax.bar(x + w / 2, zi_rss, width=w, color=c_zi, edgecolor="#0F172A", linewidth=0.8, label="ZipInfer (Lossless)")

    ax.axhline(64.0, color="#D97706", linestyle="--", linewidth=1.3, zorder=4)
    ax.annotate(
        "64 GiB RAM Ceiling",
        xy=(1.55, 64.0),
        xytext=(0.72, 114.0),
        color="#B45309",
        fontsize=8.6,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#D97706", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0),
        zorder=5,
    )
    ax.axhline(192.0, color="#0F766E", linestyle=":", linewidth=1.3, zorder=4)
    ax.text(
        1.15, 196.5, "192 GiB RAM Ceiling",
        color="#0F766E", fontsize=8.6, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=5,
    )

    for i in range(3):
        ax.text(x[i] - w / 2, ft_rss[i] + 3.2, f"{ft_rss[i]:.1f}", ha="center", va="bottom", fontsize=8.5, color="#334155", fontweight="bold")
        y_zi = zi_rss[i] + 3.2 if zi_rss[i] < 54 else zi_rss[i] - 13.0
        col_zi = c_zi if zi_rss[i] < 54 else "white"
        ax.text(x[i] + w / 2, y_zi, f"{zi_rss[i]:.1f}", ha="center", va="bottom", fontsize=8.5, color=col_zi, fontweight="bold")
    ax.text(x[3] - w / 2, ft_rss[3] + 3.2, ">340\n(OOM)", ha="center", va="bottom", fontsize=8.2, color=c_oom, fontweight="bold")
    ax.text(x[3] + w / 2, zi_rss[3] + 2.8, f"{zi_rss[3]:.1f}", ha="center", va="bottom", fontsize=8.5, color=c_zi, fontweight="bold")
    ax.text(x[3] + w / 2, zi_rss[3] - 22.0, "0 B\ndisk", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models_a)
    ax.set_ylabel("Peak Process Host RAM (VmHWM, GiB)")
    ax.set_ylim(0, 278)
    ax.set_title("(a) Constrained Host RAM Footprint")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # =========================================================================
    # Panel (b): Low-VRAM (12 / 16 / 24 GiB) MoE Survival & Decode (4K B=4)
    # =========================================================================
    ax = axes[1]
    tiers = [12, 16, 24]
    x_t = np.arange(len(tiers))
    wb = 0.19

    q4_ft = [(_find_run(_find_rec(d4, "freetoken_raw", t), 4096, 4) or {}).get("agg_decode_tok_s", 0.0) for t in tiers]
    q4_zi = [_find_run(_find_rec(d4, "zipinfer", t), 4096, 4)["agg_decode_tok_s"] for t in tiers]
    q36_ft = [_find_run(_find_rec(d36, "freetoken_raw", t), 4096, 4)["agg_decode_tok_s"] for t in tiers]
    q36_zi = [_find_run(_find_rec(d36, "zipinfer", t), 4096, 4)["agg_decode_tok_s"] for t in tiers]

    ax.bar(x_t - 1.5 * wb, q4_ft, width=wb, color=c_ft, edgecolor="#1E293B", linewidth=0.7, label="Qwen4-35B FreeToken")
    ax.bar(x_t - 0.5 * wb, q4_zi, width=wb, color=c_zi, edgecolor="#0F172A", linewidth=0.7, label="Qwen4-35B ZipInfer")
    ax.bar(x_t + 0.5 * wb, q36_ft, width=wb, color=c_q36_ft, edgecolor="#334155", linewidth=0.7, label="Qwen3.6-35B FreeToken")
    ax.bar(x_t + 1.5 * wb, q36_zi, width=wb, color=c_q36, edgecolor="#0F172A", linewidth=0.7, label="Qwen3.6-35B ZipInfer")

    for i, t in enumerate(tiers):
        if q4_ft[i] == 0.0:
            ax.text(x_t[i] - 1.5 * wb, 2.2, "OOM", ha="center", va="bottom", fontsize=8.0, color=c_oom, fontweight="bold", rotation=90)
        else:
            ax.text(x_t[i] - 1.5 * wb, q4_ft[i] + 1.4, f"{q4_ft[i]:.1f}", ha="center", va="bottom", fontsize=7.9, color="#334155")
        ax.text(x_t[i] - 0.5 * wb, q4_zi[i] + 1.4, f"{q4_zi[i]:.1f}", ha="center", va="bottom", fontsize=8.1, color=c_zi, fontweight="bold")
        ax.text(x_t[i] + 0.5 * wb, q36_ft[i] + 1.4, f"{q36_ft[i]:.1f}", ha="center", va="bottom", fontsize=7.9, color="#475569")
        ax.text(x_t[i] + 1.5 * wb, q36_zi[i] + 1.4, f"{q36_zi[i]:.1f}", ha="center", va="bottom", fontsize=8.1, color=c_q36, fontweight="bold")

    ax.annotate(
        "12G ZipInfer (35.9) beats\n24G FreeToken (34.6)\n& 256K TTFT 3.60x faster",
        xy=(x_t[0] - 0.5 * wb, q4_zi[0] + 6.0),
        xytext=(-0.44, 61.0),
        fontsize=8.0,
        fontweight="bold",
        color=c_zi,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=c_zi, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=c_zi, lw=1.1),
    )

    ax.set_xticks(x_t)
    ax.set_xticklabels(["12 GiB VRAM\n(RTX 4070)", "16 GiB VRAM\n(RTX 4080)", "24 GiB VRAM\n(RTX 4090)"])
    ax.set_ylabel("Aggregate Decode Throughput (tok/s, 4K B=4)")
    ax.set_ylim(0, 106)
    ax.set_title("(b) Low-VRAM MoE Serving (64 GiB RAM)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0, columnspacing=0.9)

    # =========================================================================
    # Panel (c): Low-VRAM Dense 52 GiB Qwen3.8-27B Survival + MTP (4K B=4)
    # =========================================================================
    ax = axes[2]
    d27_ft_b4 = [0.0, 0.0, 0.0]  # FreeToken fails OOM_BUDGET/OOM_INIT on B=4 across all 3 tiers!
    d27_zi_b4 = [_find_run(_find_rec(d27, "zipinfer", t), 4096, 4)["agg_decode_tok_s"] for t in tiers]
    d27_mtp_b4 = [
        0.0,  # 12 GiB MTP not run (4L res)
        _find_run(syn_map["qwen38_27b_mtp_16g"], 4096, 4)["agg_decode_tok_s"],  # 12.00
        _find_run(syn_map["qwen38_27b_mtp_24g"], 4096, 4)["agg_decode_tok_s"],  # 15.31
    ]

    wd = 0.25
    ax.bar(x_t - wd, d27_ft_b4, width=wd, color=c_ft, edgecolor="#1E293B", linewidth=0.8, label="FreeToken (BF16 Raw)")
    ax.bar(x_t, d27_zi_b4, width=wd, color=c_zi, edgecolor="#0F172A", linewidth=0.8, label="ZipInfer (No Draft)")
    ax.bar(x_t[1:] + wd, d27_mtp_b4[1:], width=wd, color=c_mtp, edgecolor="#0F172A", linewidth=0.8, label="ZipInfer + MTP (k=3)")

    oom_labels = ["OOM\n(KV)", "OOM\n(Init)", "OOM\n(KV)"]
    for i in range(3):
        ax.text(x_t[i] - wd, 0.35, oom_labels[i], ha="center", va="bottom", fontsize=7.9, color=c_oom, fontweight="bold")
        ax.text(x_t[i], d27_zi_b4[i] + 0.35, f"{d27_zi_b4[i]:.2f}", ha="center", va="bottom", fontsize=8.5, color=c_zi, fontweight="bold")
    for i in (1, 2):
        ax.text(x_t[i] + wd, d27_mtp_b4[i] + 0.35, f"{d27_mtp_b4[i]:.2f}", ha="center", va="bottom", fontsize=8.5, color=c_mtp, fontweight="bold")

    ax.text(
        -0.42, 7.6,
        "52G Dense in 42G RAM:\n"
        "- FreeToken OOM 10/12\n"
        "- ZipInfer OK 12/12 (32K)\n"
        "- KV cap: 3.3x - 5.4x\n"
        "- 100% bit-exact SHA",
        fontsize=8.0,
        color="#1E1B4B",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F5F3FF", edgecolor=c_mtp, linewidth=0.9),
    )

    ax.set_xticks(x_t)
    ax.set_xticklabels(["12 GiB VRAM\n(4L Res)", "16 GiB VRAM\n(11L / 8L MTP)", "24 GiB VRAM\n(24L / 21L MTP)"])
    ax.set_ylabel("Aggregate Decode Throughput (tok/s, 4K B=4)")
    ax.set_ylim(0, 19.6)
    ax.set_title("(c) Low-VRAM Dense 27B + MTP (42 GiB RAM)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.3)

    fig.savefig(out_path, dpi=220)
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
