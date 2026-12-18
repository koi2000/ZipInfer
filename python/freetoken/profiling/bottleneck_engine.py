"""Multi-Resource Roofline Bottleneck Classifier, Amdahl Priority Ranker & Regression Gate.

Combines:
  - `HardwareSpec` (multi-precision TC, CUDA Core, DRAM/L2/SMEM, PCIe, Issue/Occupancy, Host DDR)
  - `KernelResourceProfile` list (from Nsight Compute hardware counters)
  - `TimelineSummary` (from Nsight Systems multi-stream SQLite trace)
  - Optional macro telemetry (TTFT, TPOT, tok/s, MoE hit/miss/fetch/cpu, GPU power/clocks)

Produces:
  1. Per-kernel 11-class hardware bottleneck diagnosis + precision upgrade flags
  2. Workload-level unified 6-plane resource utilization dashboard
  3. Amdahl-ranked optimization recommendations mapped to concrete ZipInfer engineering actions
  4. Automated Before/After A/B regression gate (`compare_profiles`)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .hardware_spec import HardwareSpec
from .ncu_collector import KernelResourceProfile
from .nsys_collector import TimelineSummary


# Canonical 11-class multi-resource bottleneck taxonomy
BN_PCIE_UVA = "PCIE_UVA_BOUND"
BN_DRAM_BW = "DRAM_BW_BOUND"
BN_L2_BW = "L2_BW_BOUND"
BN_TC_PREC_CEILING = "TC_PRECISION_CEILING"
BN_TC_COMPUTE = "TC_COMPUTE_BOUND"
BN_CUDA_CORE_ALU = "CUDA_CORE_ALU_BOUND"
BN_ISSUE_SCHEDULER = "ISSUE_SCHEDULER_BOUND"
BN_LATENCY_OCCUPANCY = "LATENCY_OCCUPANCY_BOUND"
BN_REGISTER_SPILL = "REGISTER_SPILL_BOUND"
BN_HOST_CPU_BUBBLE = "HOST_CPU_MOE_BUBBLE"
BN_LAUNCH_SYNC = "LAUNCH_SYNC_OVERHEAD"


@dataclass
class KernelDiagnosis:
    """Resource-level diagnosis for one CUDA kernel."""

    short_name: str
    subsystem: str
    launches: int
    total_duration_us: float
    time_share_pct: float
    primary_bottleneck: str
    secondary_bottleneck: str | None
    dominant_tc_precision: str
    dominant_tc_pct: float
    dominant_stall: str
    dominant_stall_pct: float
    headroom_pct: float
    actionable_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceUtilizationSummary:
    """Time-weighted aggregate utilization across all six hardware resource planes."""

    # Plane 1: Multi-Precision Tensor Cores (%)
    tc_overall_active_pct: float
    tc_fp16_f16_pct: float
    tc_bf16_f32_pct: float
    tc_fp16_f32_pct: float
    tc_fp8_pct: float
    tc_int8_pct: float
    tc_int4_pct: float
    tc_tf32_pct: float
    # Plane 2: CUDA Core Pipes (%)
    cuda_fma_pct: float
    cuda_alu_pct: float
    cuda_xu_sfu_pct: float
    cuda_fp16_vec_pct: float
    cuda_lsu_pct: float
    # Plane 3: Memory Hierarchy
    dram_sol_pct: float
    dram_eff_bw_gbs: float
    l2_sol_pct: float
    l2_hit_rate_pct: float
    l1_sol_pct: float
    total_local_spill_sectors: float
    # Plane 4: Instruction Issue & Warp Stalls
    issue_active_pct: float
    occupancy_pct: float
    ipc: float
    stall_long_scoreboard_pct: float
    stall_short_scoreboard_pct: float
    stall_math_throttle_pct: float
    stall_mio_throttle_pct: float
    stall_lg_throttle_pct: float
    stall_barrier_pct: float
    stall_wait_pct: float
    stall_not_selected_pct: float
    # Plane 5: PCIe & UVA Sysmem
    pcie_sol_pct: float
    pcie_uva_eff_bw_gbs: float
    pcie_copy_engine_h2d_gbs: float
    pcie_copy_engine_d2h_gbs: float
    sysmem_total_mb: float
    # Plane 6: Timeline / Host Overlap
    gpu_idle_bubble_pct: float
    micro_kernel_share_pct: float
    graph_coverage_pct: float
    host_sync_share_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationRecommendation:
    """Prioritized optimization action derived from measured resource bottlenecks."""

    priority: int
    bottleneck_class: str
    target_subsystem: str
    affected_time_pct: float
    amdahl_max_speedup: float
    evidence: str
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BottleneckVerdict:
    """Complete multi-resource profiling report for one workload configuration."""

    workload_name: str
    hardware: HardwareSpec
    resource_summary: ResourceUtilizationSummary
    primary_bottleneck: str
    secondary_bottleneck: str | None
    bottleneck_time_breakdown_pct: dict[str, float]
    subsystem_time_breakdown_pct: dict[str, float]
    kernel_diagnoses: list[KernelDiagnosis] = field(default_factory=list)
    recommendations: list[OptimizationRecommendation] = field(default_factory=list)
    timeline: TimelineSummary | None = None
    macro_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_name": self.workload_name,
            "hardware": self.hardware.to_dict(),
            "primary_bottleneck": self.primary_bottleneck,
            "secondary_bottleneck": self.secondary_bottleneck,
            "resource_summary": self.resource_summary.to_dict(),
            "bottleneck_time_breakdown_pct": self.bottleneck_time_breakdown_pct,
            "subsystem_time_breakdown_pct": self.subsystem_time_breakdown_pct,
            "kernel_diagnoses": [k.to_dict() for k in self.kernel_diagnoses],
            "recommendations": [r.to_dict() for r in self.recommendations],
            "timeline": self.timeline.to_dict() if self.timeline is not None else None,
            "macro_metrics": self.macro_metrics,
        }


@dataclass
class ProfileComparison:
    """Before/After profiling-driven regression gate comparison."""

    baseline_name: str
    candidate_name: str
    passed: bool
    speedup_x: float | None
    deltas: dict[str, float]
    bottleneck_shift: str
    regressions: list[str]
    improvements: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_kernel(
    kp: KernelResourceProfile,
    hw: HardwareSpec,
    total_workload_us: float,
) -> KernelDiagnosis:
    """Classify a single kernel across all five on-GPU hardware resource planes."""
    share = 100.0 * kp.total_duration_us / max(total_workload_us, 1e-9)
    tc_prec, tc_prec_pct = kp.dominant_tc_precision()
    dom_stall, dom_stall_pct = kp.dominant_stall()

    scores: list[tuple[float, str, str]] = []

    # 0. Register spills (always flag prominently)
    if kp.local_spill_sectors >= 64:
        spill_kb = (kp.local_spill_sectors * 32.0) / 1024.0
        scores.append((
            min(95.0, 55.0 + kp.stall_lg_throttle_pct),
            BN_REGISTER_SPILL,
            f"Local-memory register spill detected ({spill_kb:.1f} KiB); reduce live registers or split tile/stage.",
        ))

    # 1. PCIe / UVA Sysmem Traffic
    sysmem_bytes = kp.sysmem_read_bytes + kp.sysmem_write_bytes
    pcie_bytes = kp.pcie_read_bytes + kp.pcie_write_bytes
    pcie_eff_pct = min(100.0, max(kp.pcie_sol_pct, 100.0 * kp.sysmem_bw_gbs / max(hw.pcie_eff_gbs, 1.0)))
    if (pcie_eff_pct >= 35.0 or (sysmem_bytes > 65536 and sysmem_bytes > 0.25 * (kp.dram_bytes_read + kp.dram_bytes_write + 1.0))):
        scores.append((
            max(pcie_eff_pct, 70.0 if sysmem_bytes > kp.dram_bytes_read else 45.0),
            BN_PCIE_UVA,
            f"PCIe/UVA traffic ({kp.sysmem_bw_gbs:.1f} GB/s sysmem, {kp.pcie_bw_gbs:.1f} GB/s PCIe, {pcie_eff_pct:.0f}% link); "
            "cut transferred bytes (compression/fetch_frac), hoist index division, vectorize/unroll loads, or overlap with compute.",
        ))

    # 2. Multi-Precision Tensor Core (distinguish half-rate precision ceiling vs full-rate saturation!)
    if kp.tc_pipe_active_pct >= 40.0 or tc_prec_pct >= 35.0:
        half_rate_bf16 = tc_prec in ("bf16_f32", "fp16_f32", "tf32_f32") and hw.has_2x_fp16_tc()
        if half_rate_bf16:
            scores.append((
                max(kp.tc_pipe_active_pct, tc_prec_pct) + 12.0,
                BN_TC_PREC_CEILING,
                f"Running on half-rate `{tc_prec}` Tensor Core ({tc_prec_pct:.1f}% SOL, pipe {kp.tc_pipe_active_pct:.1f}%); "
                "migrate to ZipScale-FP16 (`HMMA.F16.F16`, 2x ceiling) or ZipScale-FP8/ZipMP-4Pipe (4x+ ceiling).",
            ))
        else:
            scores.append((
                max(kp.tc_pipe_active_pct, tc_prec_pct),
                BN_TC_COMPUTE,
                f"Tensor Core `{tc_prec}` compute-heavy ({tc_prec_pct:.1f}% SOL, pipe {kp.tc_pipe_active_pct:.1f}%, "
                f"math_throttle={kp.stall_math_throttle_pct:.1f}%); check higher-rate precision or tile/pipeline tuning.",
            ))

    # 3. GPU DRAM Bandwidth
    if kp.dram_sol_pct >= 45.0:
        scores.append((
            kp.dram_sol_pct,
            BN_DRAM_BW,
            f"DRAM bandwidth bound ({kp.dram_sol_pct:.1f}% SOL, {kp.dram_bw_gbs:.0f} GB/s, L2 hit {kp.l2_hit_rate_pct:.0f}%); "
            "compress weights/KV (OS-ZipFloat/ZipKV), fuse adjacent elementwise/norm passes, or increase batch/spec reuse.",
        ))

    # 4. L2 Cache Bandwidth
    if kp.l2_sol_pct >= 50.0 and kp.l2_sol_pct > kp.dram_sol_pct + 10.0:
        scores.append((
            kp.l2_sol_pct,
            BN_L2_BW,
            f"L2 bandwidth bound ({kp.l2_sol_pct:.1f}% SOL, L2 hit {kp.l2_hit_rate_pct:.0f}%, DRAM {kp.dram_sol_pct:.1f}%); "
            "improve shared-memory/register reuse, L2 tile swizzling, or fuse producer-consumer kernels.",
        ))

    # 5. CUDA Core Sub-Pipes (FMA / INT32 ALU / SFU XU / FP16x2)
    cuda_peak = max(kp.cuda_fma_pct, kp.cuda_alu_pct, kp.cuda_xu_sfu_pct, kp.cuda_fp16_vec_pct)
    if cuda_peak >= 35.0 and cuda_peak > kp.tc_pipe_active_pct:
        pipe_lbl = (
            "INT32 ALU" if kp.cuda_alu_pct == cuda_peak else
            "SFU/XU" if kp.cuda_xu_sfu_pct == cuda_peak else
            "FP16x2" if kp.cuda_fp16_vec_pct == cuda_peak else
            "FP32 FMA"
        )
        scores.append((
            cuda_peak,
            BN_CUDA_CORE_ALU,
            f"CUDA Core `{pipe_lbl}` saturated ({cuda_peak:.1f}% active; ALU={kp.cuda_alu_pct:.1f}%, "
            f"FMA={kp.cuda_fma_pct:.1f}%, XU={kp.cuda_xu_sfu_pct:.1f}%); simplify bit-unpacking/address math, "
            "use warp-shuffle/LUT/fast-math, or offload dot-products to Tensor Cores.",
        ))

    # 6. Instruction Issue / Warp Scheduler / Pipe Throttle
    if (
        kp.issue_active_pct >= 55.0
        or kp.stall_mio_throttle_pct >= 25.0
        or (kp.stall_wait_pct >= 30.0 and kp.dram_sol_pct < 45.0)
        or (kp.cuda_lsu_pct >= 45.0 and kp.dram_sol_pct < 45.0)
    ):
        issue_score = max(kp.issue_active_pct, kp.stall_mio_throttle_pct * 1.4, kp.stall_wait_pct * 1.2, kp.cuda_lsu_pct)
        scores.append((
            issue_score,
            BN_ISSUE_SCHEDULER,
            f"Instruction issue / pipeline queue bound (issue={kp.issue_active_pct:.1f}%, IPC={kp.ipc:.2f}, "
            f"LSU={kp.cuda_lsu_pct:.1f}%, {dom_stall}={dom_stall_pct:.1f}%); vectorize 128-bit ld/st, unroll, reduce address/predicate instructions.",
        ))

    # 7. Latency / Low Occupancy / Micro-Kernel Launch Floor
    if kp.avg_duration_us < 8.0 and max(kp.dram_sol_pct, kp.tc_pipe_active_pct, kp.l2_sol_pct) < 35.0:
        scores.append((
            50.0,
            BN_LAUNCH_SYNC,
            f"Short micro-kernel ({kp.avg_duration_us:.1f} us avg, {kp.launches}x, grid={kp.grid_size}); "
            "fuse into stage/layer megakernel or capture inside CUDA Graph.",
        ))
    else:
        lat_score = max(
            30.0,
            (100.0 - max(kp.dram_sol_pct, kp.tc_pipe_active_pct, kp.l2_sol_pct, cuda_peak)) * 0.65,
        )
        scores.append((
            lat_score,
            BN_LATENCY_OCCUPANCY,
            f"Latency/occupancy limited (occ={kp.occupancy_pct:.1f}%, DRAM={kp.dram_sol_pct:.1f}%, "
            f"TC={kp.tc_pipe_active_pct:.1f}%, stall={dom_stall} {dom_stall_pct:.1f}%); increase grid parallelism (Split-K/Split-R), "
            "hide loads with cp.async/double-buffering, or fuse launches.",
        ))

    scores.sort(key=lambda x: x[0], reverse=True)
    prim_score, prim_cls, prim_hint = scores[0]
    sec_cls = scores[1][1] if len(scores) > 1 and scores[1][0] >= 35.0 and scores[1][1] != prim_cls else None
    peak_sol = max(kp.dram_sol_pct, kp.tc_pipe_active_pct, kp.l2_sol_pct, kp.pcie_sol_pct, cuda_peak, kp.issue_active_pct)
    headroom = max(0.0, round(100.0 - min(100.0, peak_sol), 1))

    return KernelDiagnosis(
        short_name=kp.short_name,
        subsystem=kp.subsystem,
        launches=kp.launches,
        total_duration_us=round(kp.total_duration_us, 2),
        time_share_pct=round(share, 2),
        primary_bottleneck=prim_cls,
        secondary_bottleneck=sec_cls,
        dominant_tc_precision=tc_prec if tc_prec_pct > 0.5 else "none",
        dominant_tc_pct=round(tc_prec_pct, 2),
        dominant_stall=dom_stall,
        dominant_stall_pct=round(dom_stall_pct, 2),
        headroom_pct=headroom,
        actionable_hint=prim_hint,
    )


def _amdahl_ceiling(frac: float, local_speedup: float = 2.0) -> float:
    f = max(0.0, min(0.99, frac))
    if f <= 1e-6:
        return 1.0
    return round(1.0 / ((1.0 - f) + f / max(local_speedup, 1.01)), 2)


def _base_kernel_name(name: str) -> str:
    """Normalize a demangled CUDA kernel name to its bare function identifier for cross-tool matching."""
    head = name.split("(")[0].split("<")[0].strip()
    if not head:
        return name.strip()
    return head.split()[-1].split("::")[-1].strip()


def analyze_workload(
    workload_name: str,
    hw: HardwareSpec,
    kernel_profiles: Sequence[KernelResourceProfile] = (),
    timeline: TimelineSummary | None = None,
    macro_metrics: dict[str, Any] | None = None,
) -> BottleneckVerdict:
    """Synthesize a unified multi-resource bottleneck verdict from NCU + NSYS + macro metrics."""
    macro = dict(macro_metrics or {})
    tl = timeline

    # When both nsys timeline and sampled NCU profiles (e.g. --filter-mode per-launch-config
    # or a multi-phase kernel_suite CSV) are present, match each NCU kernel to its true full-step
    # nsys duration by exact name -> short_name -> bare function name. Kernels that did not execute
    # in the nsys timeline receive weight 0 so multi-phase suites never contaminate decode/prefill averages.
    nsys_dur_by_name: dict[str, float] = {}
    nsys_dur_by_short: dict[str, float] = {}
    nsys_dur_by_base: dict[str, float] = {}
    if tl is not None and tl.top_kernels:
        for tk in tl.top_kernels:
            nsys_dur_by_name[tk.kernel_name] = nsys_dur_by_name.get(tk.kernel_name, 0.0) + tk.total_us
            nsys_dur_by_short[tk.short_name] = nsys_dur_by_short.get(tk.short_name, 0.0) + tk.total_us
            bk = _base_kernel_name(tk.kernel_name)
            nsys_dur_by_base[bk] = nsys_dur_by_base.get(bk, 0.0) + tk.total_us

    matched_profiles: list[KernelResourceProfile] = []
    weights_us: list[float] = []
    if tl is not None and tl.top_kernels and kernel_profiles:
        # Split shared base-name duration proportionally across matching NCU template variants
        base_ncu_sum: dict[str, float] = {}
        for k in kernel_profiles:
            bk = _base_kernel_name(k.kernel_name)
            base_ncu_sum[bk] = base_ncu_sum.get(bk, 0.0) + max(k.total_duration_us, 1e-6)
        for k in kernel_profiles:
            w = nsys_dur_by_name.get(k.kernel_name)
            if w is None:
                w = nsys_dur_by_short.get(k.short_name)
            if w is None:
                bk = _base_kernel_name(k.kernel_name)
                bw = nsys_dur_by_base.get(bk)
                if bw is not None and bw > 0.0:
                    w = bw * (max(k.total_duration_us, 1e-6) / base_ncu_sum[bk])
            if w is not None and w > 0.0:
                matched_profiles.append(k)
                weights_us.append(w)

    if matched_profiles:
        active_profiles = matched_profiles
    else:
        active_profiles = list(kernel_profiles)
        weights_us = [k.total_duration_us for k in active_profiles]

    tot_weight_us = sum(weights_us)
    denom = max(tot_weight_us, 1e-9)

    def _wavg(attr: str) -> float:
        if not active_profiles:
            return 0.0
        return round(sum(getattr(k, attr) * w for k, w in zip(active_profiles, weights_us)) / denom, 2)

    tot_spills = sum(k.local_spill_sectors for k in active_profiles)
    dram_bw_wavg = round(sum(k.dram_bw_gbs * w for k, w in zip(active_profiles, weights_us)) / denom, 2) if active_profiles else 0.0
    uva_bw_wavg = round(sum(k.sysmem_bw_gbs * w for k, w in zip(active_profiles, weights_us)) / denom, 2) if active_profiles else 0.0
    tot_sysmem_bytes = sum(k.sysmem_read_bytes + k.sysmem_write_bytes for k in active_profiles)
    graph_cov = (
        round(100.0 * tl.graph_kernel_launches / max(tl.total_kernel_launches, 1), 2)
        if tl is not None and tl.total_kernel_launches > 0
        else 0.0
    )
    sync_share = (
        round(100.0 * tl.host_sync_api_us / max(tl.window_wall_us, 1.0), 2)
        if tl is not None and tl.window_wall_us > 0
        else 0.0
    )

    res = ResourceUtilizationSummary(
        tc_overall_active_pct=_wavg("tc_pipe_active_pct"),
        tc_fp16_f16_pct=_wavg("tc_fp16_f16_pct"),
        tc_bf16_f32_pct=_wavg("tc_bf16_f32_pct"),
        tc_fp16_f32_pct=_wavg("tc_fp16_f32_pct"),
        tc_fp8_pct=_wavg("tc_fp8_pct"),
        tc_int8_pct=_wavg("tc_int8_pct"),
        tc_int4_pct=_wavg("tc_int4_pct"),
        tc_tf32_pct=_wavg("tc_tf32_pct"),
        cuda_fma_pct=_wavg("cuda_fma_pct"),
        cuda_alu_pct=_wavg("cuda_alu_pct"),
        cuda_xu_sfu_pct=_wavg("cuda_xu_sfu_pct"),
        cuda_fp16_vec_pct=_wavg("cuda_fp16_vec_pct"),
        cuda_lsu_pct=_wavg("cuda_lsu_pct"),
        dram_sol_pct=_wavg("dram_sol_pct"),
        dram_eff_bw_gbs=dram_bw_wavg,
        l2_sol_pct=_wavg("l2_sol_pct"),
        l2_hit_rate_pct=_wavg("l2_hit_rate_pct"),
        l1_sol_pct=_wavg("l1_sol_pct"),
        total_local_spill_sectors=round(tot_spills, 1),
        issue_active_pct=_wavg("issue_active_pct"),
        occupancy_pct=_wavg("occupancy_pct"),
        ipc=_wavg("ipc"),
        stall_long_scoreboard_pct=_wavg("stall_long_scoreboard_pct"),
        stall_short_scoreboard_pct=_wavg("stall_short_scoreboard_pct"),
        stall_math_throttle_pct=_wavg("stall_math_throttle_pct"),
        stall_mio_throttle_pct=_wavg("stall_mio_throttle_pct"),
        stall_lg_throttle_pct=_wavg("stall_lg_throttle_pct"),
        stall_barrier_pct=_wavg("stall_barrier_pct"),
        stall_wait_pct=_wavg("stall_wait_pct"),
        stall_not_selected_pct=_wavg("stall_not_selected_pct"),
        pcie_sol_pct=_wavg("pcie_sol_pct"),
        pcie_uva_eff_bw_gbs=uva_bw_wavg,
        pcie_copy_engine_h2d_gbs=tl.h2d_eff_gbs if tl is not None else 0.0,
        pcie_copy_engine_d2h_gbs=tl.d2h_eff_gbs if tl is not None else 0.0,
        sysmem_total_mb=round(tot_sysmem_bytes / (1024.0 * 1024.0), 3),
        gpu_idle_bubble_pct=tl.gpu_idle_bubble_pct if tl is not None else 0.0,
        micro_kernel_share_pct=tl.micro_kernel_share_pct if tl is not None else 0.0,
        graph_coverage_pct=graph_cov,
        host_sync_share_pct=sync_share,
    )

    # Per-kernel diagnoses & wall-weighted bottleneck aggregation
    diags = []
    for kp, w in zip(active_profiles, weights_us):
        d = classify_kernel(kp, hw, denom)
        d.total_duration_us = round(w, 2)
        d.time_share_pct = round(100.0 * w / denom, 2)
        diags.append(d)
    diags.sort(key=lambda d: d.total_duration_us, reverse=True)
    bn_shares: dict[str, float] = {}
    sub_shares: dict[str, float] = {}

    if tl is not None and tl.window_wall_us > 0:
        gpu_active_frac = max(0.0, min(1.0, tl.gpu_active_union_us / tl.window_wall_us))
        bubble_pct = tl.gpu_idle_bubble_pct
        if bubble_pct >= 5.0:
            # Distinguish host CPU-MoE bubble vs host sync/launch overhead
            if tl.host_sync_api_us > 0.50 * tl.gpu_idle_bubble_us and tl.host_sync_calls > 10:
                bn_shares[BN_LAUNCH_SYNC] = round(bn_shares.get(BN_LAUNCH_SYNC, 0.0) + bubble_pct, 2)
            else:
                bn_shares[BN_HOST_CPU_BUBBLE] = round(bn_shares.get(BN_HOST_CPU_BUBBLE, 0.0) + bubble_pct, 2)
        if tl.h2d_us + tl.d2h_us > 0 and tl.gpu_memcpy_union_us > 0:
            exposed_copy_us = max(0.0, tl.gpu_memcpy_union_us - tl.compute_copy_overlap_us)
            exposed_copy_pct = 100.0 * exposed_copy_us / tl.window_wall_us
            if exposed_copy_pct >= 2.0:
                bn_shares[BN_PCIE_UVA] = round(bn_shares.get(BN_PCIE_UVA, 0.0) + exposed_copy_pct, 2)
        for d in diags:
            scaled = d.time_share_pct * gpu_active_frac
            bn_shares[d.primary_bottleneck] = round(bn_shares.get(d.primary_bottleneck, 0.0) + scaled, 2)
        sub_shares = dict(tl.subsystem_pct)
    else:
        for d in diags:
            bn_shares[d.primary_bottleneck] = round(bn_shares.get(d.primary_bottleneck, 0.0) + d.time_share_pct, 2)
            sub_shares[d.subsystem] = round(sub_shares.get(d.subsystem, 0.0) + d.time_share_pct, 2)

    bn_sorted = sorted(bn_shares.items(), key=lambda kv: kv[1], reverse=True)
    primary_bn = bn_sorted[0][0] if bn_sorted else "UNKNOWN"
    secondary_bn = bn_sorted[1][0] if len(bn_sorted) > 1 and bn_sorted[1][1] >= 10.0 else None

    # Generate Amdahl-ranked recommendations
    recs: list[OptimizationRecommendation] = []
    # Group kernel diagnoses by (bottleneck_class, subsystem)
    buckets: dict[tuple[str, str], list[KernelDiagnosis]] = {}
    for d in diags:
        buckets.setdefault((d.primary_bottleneck, d.subsystem), []).append(d)

    raw_recs: list[tuple[float, str, str, float, str, str]] = []
    if tl is not None and tl.gpu_idle_bubble_pct >= 12.0:
        is_sync = tl.host_sync_api_us > 0.50 * tl.gpu_idle_bubble_us and tl.host_sync_calls > 10
        cls = BN_LAUNCH_SYNC if is_sync else BN_HOST_CPU_BUBBLE
        local_sp = 2.0 if is_sync else 1.6
        ev = (
            f"GPU idle bubble = {tl.gpu_idle_bubble_pct:.1f}% ({tl.gpu_idle_bubble_us/1000:.2f} ms / "
            f"{tl.window_wall_us/1000:.2f} ms wall; sync_api={tl.host_sync_api_us/1000:.2f} ms over {tl.host_sync_calls} calls)"
        )
        act = (
            "Eliminate eager host syncs / capture full step in CUDA Graph (incl. CertLOD / sampler epilogue)."
            if is_sync
            else "CPU MoE overflow / host doorbell latency dominates GPU wait bubbles: increase GPU slot residency, "
                 "tune hybrid fetch fraction, add AVX2 dual/multi-token prefetch & L3 NTA, or overlap next-layer attention with CPU MoE."
        )
        raw_recs.append((tl.gpu_idle_bubble_pct, cls, "Host_CPU_Offload_Or_Sync", local_sp, ev, act))

    for (cls, sub), items in buckets.items():
        pct = sum(x.time_share_pct for x in items)
        if tl is not None and tl.window_wall_us > 0:
            pct *= max(0.0, min(1.0, tl.gpu_active_union_us / tl.window_wall_us))
        if pct < 3.0:
            continue
        top_k = max(items, key=lambda x: x.total_duration_us)
        local_sp = {
            BN_TC_PREC_CEILING: 1.85,
            BN_PCIE_UVA: 1.75,
            BN_REGISTER_SPILL: 1.50,
            BN_CUDA_CORE_ALU: 1.60,
            BN_ISSUE_SCHEDULER: 1.45,
            BN_LATENCY_OCCUPANCY: 1.65,
            BN_LAUNCH_SYNC: 1.80,
            BN_DRAM_BW: 1.35,
            BN_L2_BW: 1.35,
            BN_TC_COMPUTE: 1.25,
        }.get(cls, 1.4)
        ev = (
            f"{len(items)} kernel(s), top=`{top_k.short_name}` ({top_k.total_duration_us:.1f} us, "
            f"TC={top_k.dominant_tc_precision}:{top_k.dominant_tc_pct:.0f}%, stall={top_k.dominant_stall} {top_k.dominant_stall_pct:.0f}%)"
        )
        raw_recs.append((pct, cls, sub, local_sp, ev, top_k.actionable_hint))

    raw_recs.sort(key=lambda r: r[0], reverse=True)
    for idx, (pct, cls, sub, local_sp, ev, act) in enumerate(raw_recs[:8], start=1):
        recs.append(
            OptimizationRecommendation(
                priority=idx,
                bottleneck_class=cls,
                target_subsystem=sub,
                affected_time_pct=round(pct, 2),
                amdahl_max_speedup=_amdahl_ceiling(pct / 100.0, local_sp),
                evidence=ev,
                recommended_action=act,
            )
        )

    return BottleneckVerdict(
        workload_name=workload_name,
        hardware=hw,
        resource_summary=res,
        primary_bottleneck=primary_bn,
        secondary_bottleneck=secondary_bn,
        bottleneck_time_breakdown_pct=dict(bn_sorted),
        subsystem_time_breakdown_pct=sub_shares,
        kernel_diagnoses=diags,
        recommendations=recs,
        timeline=timeline,
        macro_metrics=macro,
    )


def compare_profiles(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_regression_pct: float = 2.0,
) -> ProfileComparison:
    """Profiling-driven A/B regression gate ("No Profile, No Code")."""
    b_res = baseline.get("resource_summary") or {}
    c_res = candidate.get("resource_summary") or {}
    b_tl = baseline.get("timeline") or {}
    c_tl = candidate.get("timeline") or {}

    b_wall = float(b_tl.get("window_wall_us") or sum(k.get("total_duration_us", 0.0) for k in baseline.get("kernel_diagnoses", [])))
    c_wall = float(c_tl.get("window_wall_us") or sum(k.get("total_duration_us", 0.0) for k in candidate.get("kernel_diagnoses", [])))
    speedup = round(b_wall / c_wall, 4) if b_wall > 0 and c_wall > 0 else None

    tracked = (
        "tc_overall_active_pct",
        "tc_fp16_f16_pct",
        "tc_bf16_f32_pct",
        "tc_fp8_pct",
        "cuda_alu_pct",
        "cuda_fma_pct",
        "dram_sol_pct",
        "l2_sol_pct",
        "issue_active_pct",
        "occupancy_pct",
        "pcie_sol_pct",
        "gpu_idle_bubble_pct",
        "total_local_spill_sectors",
    )
    deltas: dict[str, float] = {}
    for k in tracked:
        if k in b_res and k in c_res:
            deltas[k] = round(float(c_res[k]) - float(b_res[k]), 2)

    regressions: list[str] = []
    improvements: list[str] = []
    if speedup is not None:
        pct_change = (c_wall - b_wall) / max(b_wall, 1e-9) * 100.0
        if pct_change > max_regression_pct:
            regressions.append(f"Wall/GPU latency regressed by +{pct_change:.2f}% ({b_wall/1000:.2f} -> {c_wall/1000:.2f} ms)")
        elif pct_change < -1.0:
            improvements.append(f"Wall/GPU latency improved by {-pct_change:.2f}% ({speedup:.3f}x speedup)")

    if deltas.get("total_local_spill_sectors", 0.0) > 0:
        regressions.append(f"New register spills introduced (+{deltas['total_local_spill_sectors']:.0f} local-mem sectors)")
    if deltas.get("gpu_idle_bubble_pct", 0.0) > 3.0:
        regressions.append(f"GPU idle bubble increased by +{deltas['gpu_idle_bubble_pct']:.1f} pp")
    elif deltas.get("gpu_idle_bubble_pct", 0.0) < -3.0:
        improvements.append(f"GPU idle bubble reduced by {-deltas['gpu_idle_bubble_pct']:.1f} pp")
    if deltas.get("tc_fp16_f16_pct", 0.0) > 5.0 or deltas.get("tc_fp8_pct", 0.0) > 5.0:
        improvements.append(
            f"Full-rate Tensor Core utilization rose (FP16-F16 {deltas.get('tc_fp16_f16_pct', 0):+.1f} pp, "
            f"FP8 {deltas.get('tc_fp8_pct', 0):+.1f} pp)"
        )

    shift = f"{baseline.get('primary_bottleneck', '?')} -> {candidate.get('primary_bottleneck', '?')}"
    return ProfileComparison(
        baseline_name=str(baseline.get("workload_name", "baseline")),
        candidate_name=str(candidate.get("workload_name", "candidate")),
        passed=len(regressions) == 0,
        speedup_x=speedup,
        deltas=deltas,
        bottleneck_shift=shift,
        regressions=regressions,
        improvements=improvements,
    )


def render_markdown_report(verdict: BottleneckVerdict) -> str:
    """Render a concise, decision-ready Multi-Resource Bottleneck Profile Card in Markdown."""
    r = verdict.resource_summary
    tl = verdict.timeline
    lines = [
        f"## Multi-Resource Bottleneck Report: `{verdict.workload_name}`",
        "",
        f"- **Primary Bottleneck**: **`{verdict.primary_bottleneck}`**"
        + (f" | **Secondary**: `{verdict.secondary_bottleneck}`" if verdict.secondary_bottleneck else ""),
        f"- **Hardware**: `{verdict.hardware.gpu_name}` (SM{verdict.hardware.compute_capability[0]}{verdict.hardware.compute_capability[1]}, "
        f"{verdict.hardware.sm_count} SMs, DRAM {verdict.hardware.dram_bw_gbs:.0f} GB/s, PCIe Gen{verdict.hardware.pcie_gen}x{verdict.hardware.pcie_lanes} "
        f"eff {verdict.hardware.pcie_eff_gbs:.1f} GB/s, Host DDR ~{verdict.hardware.host_ddr_bw_gbs:.0f} GB/s)",
        "",
        "### 1. Six-Plane Hardware Resource Utilization Matrix",
        "",
        "| Resource Plane | Key Hardware Counters | Measured Utilization |",
        "| :--- | :--- | :--- |",
        f"| **Tensor Core (Multi-Precision)** | Overall Pipe / FP16-F16 / BF16-F32 / FP8 / INT8 / INT4 | "
        f"Pipe `{r.tc_overall_active_pct:.1f}%` · FP16-16 `{r.tc_fp16_f16_pct:.1f}%` · BF16-32 `{r.tc_bf16_f32_pct:.1f}%` · "
        f"FP8 `{r.tc_fp8_pct:.1f}%` · INT8 `{r.tc_int8_pct:.1f}%` · INT4 `{r.tc_int4_pct:.1f}%` |",
        f"| **CUDA Core Sub-Pipes** | FP32 FMA / INT32 ALU / SFU XU / FP16x2 / LSU | "
        f"FMA `{r.cuda_fma_pct:.1f}%` · ALU `{r.cuda_alu_pct:.1f}%` · XU `{r.cuda_xu_sfu_pct:.1f}%` · "
        f"FP16x2 `{r.cuda_fp16_vec_pct:.1f}%` · LSU `{r.cuda_lsu_pct:.1f}%` |",
        f"| **Memory Hierarchy** | DRAM SOL (BW) / L2 SOL (Hit%) / L1 SOL / Local Spills | "
        f"DRAM `{r.dram_sol_pct:.1f}%` (`{r.dram_eff_bw_gbs:.0f} GB/s`) · L2 `{r.l2_sol_pct:.1f}%` (`{r.l2_hit_rate_pct:.1f}%` hit) · "
        f"L1 `{r.l1_sol_pct:.1f}%` · Spills `{r.total_local_spill_sectors:.0f}` sect |",
        f"| **Instruction Issue & Stalls** | Issue Active / Occupancy / IPC / Top Stalls | "
        f"Issue `{r.issue_active_pct:.1f}%` · Occ `{r.occupancy_pct:.1f}%` · IPC `{r.ipc:.2f}` · "
        f"LongSB `{r.stall_long_scoreboard_pct:.1f}%` · Math `{r.stall_math_throttle_pct:.1f}%` · "
        f"Wait `{r.stall_wait_pct:.1f}%` · MIO `{r.stall_mio_throttle_pct:.1f}%` · Bar `{r.stall_barrier_pct:.1f}%` |",
        f"| **PCIe & UVA Sysmem** | NCU PCIe SOL / UVA Sysmem BW / Copy Engine H2D & D2H | "
        f"PCIe `{r.pcie_sol_pct:.1f}%` · UVA `{r.pcie_uva_eff_bw_gbs:.1f} GB/s` (`{r.sysmem_total_mb:.2f} MiB`) · "
        f"CE H2D `{r.pcie_copy_engine_h2d_gbs:.1f} GB/s` · CE D2H `{r.pcie_copy_engine_d2h_gbs:.1f} GB/s` |",
        f"| **Timeline & Launch/Sync** | GPU Idle Bubble / CUDA Graph Cov / Micro-Kernels (<8us) / Sync | "
        f"Bubble `{r.gpu_idle_bubble_pct:.1f}%` · Graph `{r.graph_coverage_pct:.1f}%` · "
        f"MicroKern `{r.micro_kernel_share_pct:.1f}%` · SyncAPI `{r.host_sync_share_pct:.1f}%` |",
        "",
    ]

    if tl is not None:
        lines.extend([
            "### 2. Multi-Stream Timeline & Overlap Accounting (`nsys`)",
            "",
            f"- Wall window: **`{tl.window_wall_us/1000:.2f} ms`** | GPU Active Union: `{tl.gpu_active_union_us/1000:.2f} ms` | "
            f"**GPU Idle Bubble**: `{tl.gpu_idle_bubble_us/1000:.2f} ms` (**{tl.gpu_idle_bubble_pct:.1f}%**)",
            f"- Kernel Sum: `{tl.gpu_kernel_sum_us/1000:.2f} ms` across `{tl.total_kernel_launches}` launches "
            f"(`{tl.graph_kernel_launches}` graph nodes, avg `{tl.avg_kernel_us:.1f} us`, `{tl.stream_count}` streams) | "
            f"Multi-Stream Kernel Overlap: `{tl.multi_stream_kernel_overlap_us/1000:.2f} ms` | "
            f"Compute||Copy Overlap: `{tl.compute_copy_overlap_us/1000:.2f} ms`",
            f"- Copy Engine PCIe: H2D `{tl.h2d_bytes/1048576:.2f} MiB` (`{tl.h2d_us/1000:.2f} ms`, `{tl.h2d_eff_gbs:.1f} GB/s`) | "
            f"D2H `{tl.d2h_bytes/1048576:.2f} MiB` (`{tl.d2h_us/1000:.2f} ms`, `{tl.d2h_eff_gbs:.1f} GB/s`) | "
            f"D2D `{tl.d2d_bytes/1048576:.2f} MiB` (`{tl.d2d_us/1000:.2f} ms`)",
            "",
        ])

    if verdict.subsystem_time_breakdown_pct:
        lines.extend([
            "### 3. Subsystem GPU Time Breakdown",
            "",
            "| Subsystem | Share (%) |",
            "| :--- | ---: |",
        ])
        for sub, pct in list(verdict.subsystem_time_breakdown_pct.items())[:12]:
            lines.append(f"| `{sub}` | {pct:.2f}% |")
        lines.append("")

    if verdict.kernel_diagnoses:
        lines.extend([
            "### 4. Top Kernel Multi-Resource Attribution (`ncu`)",
            "",
            "| Kernel | Subsystem | Calls | Total (us) | Share | Primary Bottleneck | TC Prec | Top Stall | Headroom |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
        ])
        for kd in verdict.kernel_diagnoses[:15]:
            lines.append(
                f"| `{kd.short_name}` | `{kd.subsystem}` | {kd.launches} | {kd.total_duration_us:,.1f} | "
                f"{kd.time_share_pct:.1f}% | `{kd.primary_bottleneck}` | `{kd.dominant_tc_precision}:{kd.dominant_tc_pct:.0f}%` | "
                f"{kd.dominant_stall.split(' ')[0]} ({kd.dominant_stall_pct:.0f}%) | {kd.headroom_pct:.0f}% |"
            )
        lines.append("")

    if verdict.recommendations:
        lines.extend([
            "### 5. Amdahl-Ranked Optimization Playbook",
            "",
            "| Prio | Bottleneck | Subsystem | Wall Share | Amdahl Ceiling | Evidence & Next Action |",
            "| :---: | :--- | :--- | ---: | :---: | :--- |",
        ])
        for rec in verdict.recommendations:
            lines.append(
                f"| P{rec.priority} | `{rec.bottleneck_class}` | `{rec.target_subsystem}` | "
                f"{rec.affected_time_pct:.1f}% | **{rec.amdahl_max_speedup:.2f}x** | "
                f"{rec.evidence} -> {rec.recommended_action} |"
            )
        lines.append("")

    return "\n".join(lines)
