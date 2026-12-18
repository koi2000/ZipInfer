"""Live Closed-Form Cross-Tier Execution Planner and Contention-Aware Regime Selector.

Implements:
  - Cross-tier joint slot budgeting (separating per-request recurrent state B_req * M_state^(1)
    and dense-GQA VRAM overflow slab B_req * M_ov^(1)(L) from fixed M_rt), KV residency tier tau*,
    and cross-layer speculative prefetch depth K*, sharing a single unified per-miss latency model
    (T_link, T_host).
  - Contention-aware minimax parallel-bandwidth regime selector modeling solo-calibrated PCIe/CPU
    split rho_0, two-stage DDR4 contention gamma_cont(P_act), multi-token CPU compute scaling
    kappa(b), and host-pool barrier floor T_sync(P_act).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TierHardware:
    vram_usable_gib: float = 19.644   # 23.111 GiB * 0.85 default RTX 4090 cap
    pcie_gbs: float = 25.3
    pcie_dispatch_us: float = 180.0   # Measured per-miss ensure + DMA staging overhead
    host_avx2_solo_gbs: float = 135.0  # Measured 40T Zen3 effective AVX2 GEMV bandwidth (bf16/fp8)
    host_dispatch_us: float = 35.0    # Measured per-miss host doorbell wake latency
    cpu_threads: int = 40


@dataclass(frozen=True)
class PlannerModelSpec:
    num_layers: int
    num_attn_layers: int
    num_experts: int
    topk: int
    dense_comp_gib: float
    expert_slot_mib: float
    kv_1m_comp_gib: float         # Compressed KV blocks at 1M tokens (before VRAM overflow slab)
    idx_1m_comp_gib: float        # Compressed sparse indexer at 1M tokens (0 for dense GQA)
    vram_ov_1m_gib: float         # VRAM overflow slab at 1M tokens (0 for QSA host slab; ~2.50 GiB for 10L GQA)
    state_per_req_gib: float      # Recurrent GDN state per active request (~0.20 GiB)
    fixed_rt_gib: float           # Workspace + CUDA graph + runtime fixed buffers (~0.96 GiB)
    attn_acc_us: float            # Per-attention-layer decode latency (vram_zip)
    attn_host_us: float           # Per-attention-layer decode latency (host_zip)
    overlap_win_us: float = 320.0 # Measured GDN/attention + shared-expert window hiding batched prefetch
    is_sparse_qsa: bool = True
    min_slots: int = 1280


# Calibrated once on WikiText-2 256-step trace (never refit on unseen holdout domains)
def empirical_lru_hit_rate(slots: int, total_experts: int) -> float:
    if slots <= 0 or total_experts <= 0:
        return 0.0
    f = min(1.0, float(slots) / float(total_experts))
    return min(0.96, 0.25 + 0.72 * (f ** 0.55))


def expected_unique_experts(batch_tokens: int, topk: int, num_experts: int, *, same_sequence: bool = False) -> float:
    """Expected deduplicated active experts u_bar(b) per layer for b concurrent/verify tokens."""
    b = max(1, int(batch_tokens))
    if b <= 1:
        return float(topk)
    exp = 0.45 if same_sequence else 0.72
    return min(float(num_experts), float(topk) * (float(b) ** exp))


def per_miss_latencies_us(hw: TierHardware, expert_slot_mib: float) -> tuple[float, float, float]:
    """Unified physical latency primitives shared identically by Paper 1 Eqs. (8) and (9).

    Returns (t_dma_us, t_link_us, t_host_us):
      - t_dma_us: pure wire transfer time S_exp / B_pcie (used per expert inside batched prefetch)
      - t_link_us: single-miss link latency S_exp / B_pcie + pcie_dispatch_us
      - t_host_us: host AVX2 miss latency S_exp / B_host + host_dispatch_us (inf when cpu_threads == 0)
    """
    slot_bytes = float(expert_slot_mib) * 1_048_576.0
    t_dma_us = slot_bytes / (hw.pcie_gbs * 1e3)
    t_link_us = t_dma_us + hw.pcie_dispatch_us
    if hw.cpu_threads > 0:
        bw_cpu = hw.host_avx2_solo_gbs * min(1.0, hw.cpu_threads / 40.0)
        t_host_us = slot_bytes / (bw_cpu * 1e3) + hw.host_dispatch_us
    else:
        t_host_us = float("inf")
    return t_dma_us, t_link_us, t_host_us


_PREC_AT_K = {0: 1.0, 2: 0.959, 4: 0.937, 6: 0.908, 8: 0.867}


def predict_slot_capacity(
    hw: TierHardware,
    spec: PlannerModelSpec,
    ctx_len: int,
    kv_tier: str,
    batch_size: int = 1,
    draft_gib: float = 0.0,
) -> int:
    """Joint slot capacity budget separating per-request recurrent state and VRAM overflow slab from fixed M_rt."""
    frac = max(1, int(ctx_len)) / 1_048_576.0
    b = max(1, int(batch_size))
    idx_gib = b * spec.idx_1m_comp_gib * frac
    ov_gib = b * spec.vram_ov_1m_gib * frac
    if kv_tier == "vram_zip":
        # Dense-GQA vram_zip allocates 40 MiB fixed scratch alongside 1,488 B/tok/L main stride + 272 B/tok/L overflow
        # (matching ZipMHAKVCache.kv_cost byte-for-byte); sparse-QSA fixed scratch is already folded into fixed_rt_gib.
        vram_fixed = (40.0 / 1024.0) if not spec.is_sparse_qsa else 0.0
        kv_gib = b * spec.kv_1m_comp_gib * frac + ov_gib + vram_fixed
    else:
        # Host-zip moves compressed KV blocks to pinned host RAM; dense-GQA retains its pooled
        # VRAM overflow slab (272 B/tok/layer + 48 MiB fixed), while sparse-QSA keeps overflow
        # slabs in pinned host RAM (vram_ov_1m_gib == 0.0) and needs only ~0.03 GiB staging.
        host_fixed = (48.0 / 1024.0) if not spec.is_sparse_qsa else 0.03
        kv_gib = ov_gib + host_fixed
    rem_gib = (
        hw.vram_usable_gib
        - spec.fixed_rt_gib
        - float(draft_gib)
        - b * spec.state_per_req_gib
        - spec.dense_comp_gib
        - idx_gib
        - kv_gib
    )
    if rem_gib <= 0.0:
        return 0
    return int(rem_gib / (spec.expert_slot_mib / 1024.0))


def solve_kv_tier(
    hw: TierHardware,
    spec: PlannerModelSpec,
    ctx_len: int,
    moe_strategy: str = "hybrid",
    batch_size: int = 1,
    verify_width: int = 1,
    draft_gib: float = 0.0,
) -> str:
    """Live runtime cross-tier KV residency selector (switches when capacity requires it or miss savings cover gather)."""
    s_acc = predict_slot_capacity(hw, spec, ctx_len, "vram_zip", batch_size=batch_size, draft_gib=draft_gib)
    s_host = predict_slot_capacity(hw, spec, ctx_len, "host_zip", batch_size=batch_size, draft_gib=draft_gib)
    if s_acc < spec.min_slots:
        return "host_zip"
    if not spec.is_sparse_qsa:
        # Dense GQA reads O(B_req * L) KV bytes over PCIe -> keep in Acc until slot floor forces spillover
        return "vram_zip"

    tot_e = spec.num_layers * spec.num_experts
    h_acc = empirical_lru_hit_rate(s_acc, tot_e)
    h_host = empirical_lru_hit_rate(s_host, tot_e)
    m_eff = max(1, int(batch_size) * int(verify_width))
    u_bar = expected_unique_experts(m_eff, spec.topk, spec.num_experts, same_sequence=(verify_width > 1 and batch_size == 1))

    _, t_link_us, t_host_us = per_miss_latencies_us(hw, spec.expert_slot_mib)
    if moe_strategy == "hybrid" and math.isfinite(t_host_us):
        t_miss_us = (t_link_us * t_host_us) / max(t_link_us + t_host_us, 1e-6)
    else:
        t_miss_us = t_link_us

    delta_moe_us = spec.num_layers * u_bar * max(0.0, h_host - h_acc) * t_miss_us
    delta_attn_us = spec.num_attn_layers * max(0.0, spec.attn_host_us - spec.attn_acc_us) * m_eff
    return "host_zip" if delta_moe_us > delta_attn_us else "vram_zip"


def solve_prefetch_k(
    hw: TierHardware,
    spec: PlannerModelSpec,
    moe_strategy: str,
    kv_tier: str,
    hit_rate: float,
    verify_width: int = 1,
    candidates: tuple[int, ...] = (2, 4, 6),
) -> int:
    """Live runtime speculative expert prefetch-width selector sharing the (T_link, T_host) latency model.

    Candidate search grid defaults to ``(2, 4, 6)`` (plus ``0``) to match the evaluated discrete prefetch widths.
    """
    if verify_width > 1 or kv_tier == "host_zip":
        return 0
    t_dma_us, t_link_us, t_host_us = per_miss_latencies_us(hw, spec.expert_slot_mib)
    if moe_strategy == "hybrid" and t_host_us < t_link_us:
        return 0

    best_k, best_gain = 0, 0.0
    for k in candidates:
        p_k = _PREC_AT_K[k]
        hidden = min(k * p_k * max(0.0, 1.0 - hit_rate) * t_dma_us, spec.overlap_win_us)
        c_fp = k * (1.0 - p_k) * t_dma_us * (1.0 + max(0.0, (0.55 - hit_rate) * 4.0))
        gain = hidden - c_fp
        if gain > best_gain:
            best_gain, best_k = gain, k
    return best_k


@dataclass(frozen=True)
class OffloadLookaheadPlan:
    """Shadow-bounded lossless cross-layer lookahead plan for pure-GPU offload (0T)."""

    mode: str  # "off", "half", or "full"
    k_pref: int
    max_fetch: int
    fast_pred: bool = False


def solve_offload_lookahead(
    *,
    residency_f: float,
    num_experts: int,
    topk: int,
    expert_slot_mib: float,
    m_tok: int,
    hidden_size: int = 2048,
    is_linear: bool = True,
    is_verify: bool = False,
    kv_tier: str = "vram_zip",
    moe_strategy: str = "offload",
    env_mode: str = "auto",
    k_override: int | None = None,
    max_fetch_override: int | None = None,
    fast_pred: bool = False,
    cpu_b1_gbs: float | None = None,
) -> OffloadLookaheadPlan:
    """Select (mode, k_pref, max_fetch) for offload (0T) and hybrid (GPU+CPU) across Qwen4 & Qwen3.8,
    B=1/2/4/8, and MTP/DFlash2 Verify, bounded dynamically by Attn/GDN compute shadow and live VMM residency."""
    if moe_strategy not in ("offload", "hybrid"):
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    mode_req = (env_mode or "auto").strip().lower()
    if mode_req in ("0", "off", "false", "none", "disabled"):
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    if kv_tier == "host_zip" and not is_linear and mode_req == "auto":
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)

    f = max(0.0, min(1.0, float(residency_f)))
    m = max(1, int(m_tok))
    # Chunked >32-token speculative verify (e.g. DFlash2 B>=4, m=64) splits MoE into 32-tok chunks and
    # already saturates expert union across chunks; bypass lookahead to avoid cross-chunk LRU eviction.
    if is_verify and m > 32 and mode_req == "auto":
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    t_dma_us = max(20.0, float(expert_slot_mib) * 1_048_576.0 / (25.0 * 1e3))
    if hidden_size >= 2560:
        shadow_us = 920.0 if is_linear else 1420.0
    else:
        shadow_us = 700.0 if is_linear else 1050.0
    if mode_req == "full":
        shadow_us += 220.0
    shadow_cap = max(1, min(8, int(shadow_us // t_dma_us)))

    u = expected_unique_experts(m, topk, num_experts, same_sequence=is_verify)
    h_emp = empirical_lru_hit_rate(int(round(f * 10000)), 10000)
    m_exp = max(0.0, u * (1.0 - h_emp))
    # Shared + Hit + bank-split Miss_GU already hides ~170 us of PCIe H2D.
    t_exp_us = max(0.0, m_exp * t_dma_us - 170.0)
    t_pred_us = 9.5 if fast_pred else (24.0 if hidden_size <= 2048 else (30.0 if m == 1 else 38.0))

    forced = mode_req in ("half", "full")
    # Profiling shows Full-Layer beats Half-Layer by +2.4-3.5% across Qwen4 & Qwen3.8 because
    # its predictor overlaps H2D_true(L) (in 0T) or CPU_sync(L) (in Hybrid) instead of stalling before Attn/GDN(L).
    chosen_mode = mode_req if forced else "full"

    if moe_strategy == "hybrid":
        # Hybrid M3-b roofline gate:
        #   - Engage when low-residency (f < 0.20, e.g. Qwen3.8-FP8 @ 7.1% or deep VMM shrink)
        #     where T_layer (440-600us) >> T_H2D(1) (210us) -> +1.1%..+7.0% speedup across B=1..4!
        #   - Engage on mid-residency (0.20 <= f < 0.38, e.g. Qwen4-BF16 @ 33%) ONLY for weak / no-AVX
        #     CPUs (cpu_b1_gbs < 50 GB/s) at multi-token B>=2/Verify where 60-87% of misses ride PCIe.
        #   - Bypass at B=1 on mid-residency (uses 0T fast-path), on all high-residency (f >= 0.38, 96%+ hit),
        #     and on strong AVX2 (cpu_b1_gbs >= 50 GB/s) where 202us H2D_pref exceeds the 80-120us GDN shadow.
        is_weak_cpu = (cpu_b1_gbs is not None) and (float(cpu_b1_gbs) < 50.0)
        if f < 0.20:
            k_pref = 3 if m == 1 else 2
            max_fetch = min(shadow_cap, 2)
        elif forced:
            k_pref = 2
            max_fetch = min(shadow_cap, 1 if m <= 2 else 2)
        elif is_weak_cpu and f < 0.38 and (m >= 2 or is_verify):
            k_pref = 2
            max_fetch = min(shadow_cap, 1 if m <= 2 else 2)
        else:
            return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    elif f < 0.15:
        # Low-residency regime (e.g. Qwen3.8-FP8 at 7.1% = 36 slots/layer):
        # keep B=1 k_pref=4 and B>=4 k_pref=2 (82.2% precision) to avoid false-positive PCIe/LRU thrashing.
        if m == 1:
            k_pref = 4
            max_fetch = min(shadow_cap, 4 if is_linear else 5)
        elif m == 2:
            k_pref = 4
            max_fetch = min(shadow_cap, 5 if is_linear else 7)
        else:
            k_pref = 2
            max_fetch = min(shadow_cap, 4 if is_linear else 5)
    elif f < 0.38:
        # Medium-residency regime (e.g. Qwen4-BF16 at 29.4%, or Qwen4-FP8 after 32K+ VMM shrink).
        if m == 1:
            k_pref = 2
            max_fetch = min(shadow_cap, 2)
        elif m == 2:
            k_pref = 2
            max_fetch = min(shadow_cap, 2)
        else:
            k_pref = 2
            max_fetch = min(shadow_cap, max(2, min(4, int(round(m_exp * 0.45)))))
    else:
        # High-residency regime (e.g. Qwen4-FP8 @ 1K at 45.4%): zero-overhead bypass unless
        # multi-token verify / large batch exposes significant PCIe wait beyond predictor cost.
        if not forced and (m <= 4 or t_exp_us < 1.8 * t_pred_us):
            return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
        k_pref = 2
        max_fetch = min(shadow_cap, max(2, min(4, int(round(max(m_exp, 2.0) * 0.45)))))

    if k_override is not None and k_override > 0:
        k_pref = min(topk, int(k_override))
    if max_fetch_override is not None and max_fetch_override >= 0:
        max_fetch = int(max_fetch_override)
    if k_pref <= 0 or max_fetch <= 0:
        return OffloadLookaheadPlan("off", 0, 0, fast_pred=False)
    return OffloadLookaheadPlan(chosen_mode, min(k_pref, num_experts), max_fetch, fast_pred=fast_pred)


def resolve_prefetch_k_from_spec(
    hw: TierHardware,
    spec: PlannerModelSpec,
    ctx_len: int,
    moe_strategy: str = "hybrid",
    kv_tier: str = "vram_zip",
    verify_width: int = 1,
    batch_size: int = 1,
) -> tuple[int, float, int]:
    """Derive nominal slot forecast ``s_acc`` and LRU hit rate ``h_emp`` before solving Eq. (9)."""
    s_acc = predict_slot_capacity(hw, spec, ctx_len, kv_tier, batch_size=batch_size)
    h_emp = empirical_lru_hit_rate(s_acc, spec.num_layers * spec.num_experts)
    k_opt = solve_prefetch_k(
        hw, spec, moe_strategy=moe_strategy, kv_tier=kv_tier, hit_rate=h_emp, verify_width=verify_width
    )
    return k_opt, h_emp, s_acc


def default_spec_for_qsa(num_attn_layers: int, is_bf16: bool = False) -> PlannerModelSpec:
    if num_attn_layers >= 12:
        # Qwen3.8-Flash-Next (48L: 12 QSA, 512 exp/L, top-10)
        return PlannerModelSpec(
            num_layers=48, num_attn_layers=12, num_experts=512, topk=10,
            dense_comp_gib=5.73, expert_slot_mib=(6.72 if is_bf16 else 4.6875),
            kv_1m_comp_gib=17.44, idx_1m_comp_gib=0.558, vram_ov_1m_gib=0.0,
            state_per_req_gib=0.20, fixed_rt_gib=0.96,
            attn_acc_us=31.75, attn_host_us=236.3, overlap_win_us=320.0,
            is_sparse_qsa=True, min_slots=1280,
        )
    # Qwen4-35B-A3B (40L: 10 QSA, 256 exp/L, top-8)
    return PlannerModelSpec(
        num_layers=40, num_attn_layers=10, num_experts=256, topk=8,
        dense_comp_gib=3.04, expert_slot_mib=(4.45 if is_bf16 else 3.01),
        kv_1m_comp_gib=14.53, idx_1m_comp_gib=0.465, vram_ov_1m_gib=0.0,
        state_per_req_gib=0.18, fixed_rt_gib=0.85,
        attn_acc_us=28.0, attn_host_us=210.0, overlap_win_us=300.0,
        is_sparse_qsa=True, min_slots=1024,
    )


def default_spec_for_gqa(num_gqa_layers: int) -> PlannerModelSpec:
    # Qwen3.6-35B-A3B (40L: 10 GQA, 256 exp/L, top-8; pooled VRAM overflow slab = 272 B/tok/layer = 2.65625 GiB @ 1M)
    scale = max(1, int(num_gqa_layers)) / 10.0
    return PlannerModelSpec(
        num_layers=int(round(40 * scale)), num_attn_layers=max(1, int(num_gqa_layers)),
        num_experts=256, topk=8,
        dense_comp_gib=3.41 * scale, expert_slot_mib=4.45,
        kv_1m_comp_gib=14.53125 * scale, idx_1m_comp_gib=0.0,
        vram_ov_1m_gib=2.65625 * scale, state_per_req_gib=0.18 * scale, fixed_rt_gib=1.10,
        attn_acc_us=28.0, attn_host_us=650.0, overlap_win_us=300.0,
        is_sparse_qsa=False, min_slots=1024,
    )


def select_lf_macro_window(
    ctx_len: int,
    *,
    max_win_tok: int = 65536,
    num_stages: int = 2,
    t_comp_64k_s: float = 6.803,
    t_hand_64k_s: float = 0.0386,
    dt_re_s: float = 0.5388,
    candidates: tuple[int, ...] = (8192, 16384, 32768, 65536),
) -> int:
    """Live runtime discrete macro-window ranking selector (Eq. 4) over the ring-aligned grid.

    Minimizes T_LF(W) = (1 + (P - 1) / W) * (T_comp(L) + T_hand(L)) + W * dT_re
    over W_m in {8K, 16K, 32K, 64K} union {min(L, max_win_tok)} with W_m <= min(L, max_win_tok)
    and W = ceil(L / W_m), using linear per-token scaling of calibrated (T_comp_64k, T_hand_64k).
    Including the feasible full-prompt endpoint min(L, max_win_tok) ensures ragged lengths
    L <= max_win_tok always consider W=1 alongside the power-of-two grid.
    """
    L = max(1, int(ctx_len))
    raw_max_win = int(max_win_tok)
    if raw_max_win <= 0:
        raise ValueError(f"max_win_tok must be positive, got {max_win_tok}")
    cap = min(L, raw_max_win)
    valid = [w for w in candidates if w <= cap]
    if cap not in valid:
        valid.append(cap)
    scale = float(L) / 65536.0
    t_base = (t_comp_64k_s + t_hand_64k_s) * scale
    best_wm = valid[0]
    best_ttft = float("inf")
    for wm in valid:
        W = max(1, math.ceil(L / wm))
        ttft = (1.0 + float(max(0, num_stages - 1)) / float(W)) * t_base + float(W) * dt_re_s
        if ttft < best_ttft:
            best_ttft = ttft
            best_wm = wm
    return int(best_wm)


def select_zippipe_regime(
    p_act: int,
    b_stage: int,
    topk: int,
    num_experts: int,
    cache_residency_f: float,
    expert_slot_mib: float,
    *,
    cache_residency_f_stage1: float | None = None,
    same_sequence: bool = False,
    b_link_solo_1_gbs: float = 24.48,
    b_link_solo_2_gbs: float = 24.23,
    b_link_cont_2_gbs: float = 14.37,
    b_simd_solo_stage_gbs: float = 120.00,
    b_simd_solo_stage1_gbs: float | None = 120.21,
    gamma_cont_2stage: float = 1.924,
    gamma_cont_2stage_stage1: float | None = 1.917,
    t_sync_1_us: float = 80.0,
    t_sync_2_us: float = 260.0,
    beta_tok_scale: float = 0.55,
    uncertainty_margin: float = 0.05,
) -> str:
    """Live runtime implementation of the stage-aware Minimax Contention Regime Selector heuristic.

    Uses the fixed WikiText-2 parametric LRU hit-rate curve ``empirical_lru_hit_rate(f)``
    (never refit per domain) and per-stage calibrated AVX2 CpuMoeExecutor bandwidths at
    28 threads/stage (Stage 0: B_SIMD,0^solo=120.00 GB/s, gamma_0=1.924x;
    Stage 1: B_SIMD,1^solo=120.21 GB/s, gamma_1=1.917x;
    Dual H2D DMA: 24.23 GB/s/GPU solo -> 14.37 GB/s/GPU under 2x28T DDR4 saturation).
    Evaluates the bottleneck stage max_p T_hyb^(p) vs max_p T_off^(p), with a conservative
    Hybrid fallback when Offload's predicted relative advantage is below ``uncertainty_margin``.
    """
    u = expected_unique_experts(b_stage, topk, num_experts, same_sequence=same_sequence)
    t_e = (max(1, int(b_stage)) * float(topk)) / max(u, 1e-6)
    kappa = 1.0 + beta_tok_scale * max(0.0, t_e - 1.0)
    b_link_solo = b_link_solo_1_gbs if p_act <= 1 else b_link_solo_2_gbs
    b_link_eff = b_link_solo_1_gbs if p_act <= 1 else b_link_cont_2_gbs
    t_sync = t_sync_1_us if p_act <= 1 else t_sync_2_us

    f1 = cache_residency_f if cache_residency_f_stage1 is None else cache_residency_f_stage1
    b_s1 = b_simd_solo_stage_gbs if b_simd_solo_stage1_gbs is None else b_simd_solo_stage1_gbs
    g1 = gamma_cont_2stage if gamma_cont_2stage_stage1 is None else gamma_cont_2stage_stage1

    max_t_off = 0.0
    max_t_hyb = 0.0
    for f_p, b_simd_p, g_p in (
        (cache_residency_f, b_simd_solo_stage_gbs, 1.0 if p_act <= 1 else max(gamma_cont_2stage, 1.0)),
        (f1, b_s1, 1.0 if p_act <= 1 else max(g1, 1.0)),
    ):
        h_p = empirical_lru_hit_rate(int(round(f_p * 10000)), 10000)
        m_p = max(0.0, u * (1.0 - h_p))
        if m_p <= 1e-6:
            continue
        rho0_p = b_link_solo_1_gbs / max(b_link_solo_1_gbs + b_simd_p, 1e-6)
        vol_bytes = m_p * float(expert_slot_mib) * 1_048_576.0
        t_off_p = vol_bytes / (b_link_solo * 1e3)
        t_dma_p = (rho0_p * vol_bytes) / (b_link_eff * 1e3)
        t_cpu_p = ((1.0 - rho0_p) * kappa * g_p * vol_bytes) / (b_simd_p * 1e3)
        t_hyb_p = t_sync + max(t_dma_p, t_cpu_p)
        if t_off_p > max_t_off:
            max_t_off = t_off_p
        if t_hyb_p > max_t_hyb:
            max_t_hyb = t_hyb_p
    if max_t_off <= 1e-6:
        return "offload"
    if max_t_hyb < max_t_off:
        return "hybrid"
    rel_adv_off = (max_t_hyb - max_t_off) / max(max_t_hyb, 1e-6)
    return "offload" if rel_adv_off >= float(uncertainty_margin) else "hybrid"
