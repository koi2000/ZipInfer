"""ZipInfer Multi-Resource Hardware Profiling & Bottleneck Localization Framework.

Unifies simultaneous measurement and Roofline attribution across six hardware resource planes:
  1. Multi-Precision Tensor Cores (FP16-acc-FP16, BF16/FP16-acc-FP32, FP8-acc-FP16/FP32,
     INT8, 2:4 SpINT4/SpINT8, TF32)
  2. CUDA Cores (FP32 FMA, INT32 ALU, FP16x2 vector, SFU/XU transcendentals, LSU)
  3. Memory Hierarchy (GDDR/HBM DRAM read/write GB/s & SOL%, L2 bandwidth & hit rate,
     L1/TEX/SMEM throughput, register/local-memory spills, Host DDR bandwidth)
  4. Instruction Issue & Warp Scheduler (issue active%, warp occupancy%, IPC, 10-way stall taxonomy)
  5. PCIe & UVA/Sysmem Interconnect (H2D/D2H Copy Engine GB/s + in-kernel UVA sysmem traffic)
  6. Multi-Stream Timeline, Overlap & Launch/Sync Overhead (GPU active union, CPU-MoE/sync bubbles,
     CUDA Graph node-level attribution, micro-kernel launch overhead)
"""
from __future__ import annotations

from .bottleneck_engine import (
    BottleneckVerdict,
    KernelDiagnosis,
    OptimizationRecommendation,
    ProfileComparison,
    ResourceUtilizationSummary,
    analyze_workload,
    classify_kernel,
    compare_profiles,
    render_markdown_report,
)
from .hardware_spec import HardwareSpec, PrecisionCeiling, detect_hardware_spec
from .ncu_collector import (
    NCU_MULTI_RESOURCE_METRICS,
    KernelResourceProfile,
    aggregate_ncu_profiles,
    classify_kernel_subsystem,
    parse_ncu_csv,
    run_ncu_profile,
)
from .nsys_collector import (
    KernelTimelineEntry,
    TimelineSummary,
    parse_nsys_sqlite,
    run_nsys_profile,
)

__all__ = [
    "BottleneckVerdict",
    "HardwareSpec",
    "KernelDiagnosis",
    "KernelResourceProfile",
    "KernelTimelineEntry",
    "NCU_MULTI_RESOURCE_METRICS",
    "OptimizationRecommendation",
    "PrecisionCeiling",
    "ProfileComparison",
    "ResourceUtilizationSummary",
    "TimelineSummary",
    "aggregate_ncu_profiles",
    "analyze_workload",
    "classify_kernel",
    "classify_kernel_subsystem",
    "compare_profiles",
    "detect_hardware_spec",
    "parse_ncu_csv",
    "parse_nsys_sqlite",
    "render_markdown_report",
    "run_ncu_profile",
    "run_nsys_profile",
]
