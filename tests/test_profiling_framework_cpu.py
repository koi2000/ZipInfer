"""Unit tests for ZipInfer's Multi-Resource Profiling & Bottleneck Localization Framework."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from freetoken.profiling import (
    HardwareSpec,
    KernelResourceProfile,
    aggregate_ncu_profiles,
    analyze_workload,
    classify_kernel,
    classify_kernel_subsystem,
    compare_profiles,
    detect_hardware_spec,
    parse_ncu_csv,
    parse_nsys_sqlite,
    render_markdown_report,
)
from freetoken.profiling.bottleneck_engine import (
    BN_CUDA_CORE_ALU,
    BN_DRAM_BW,
    BN_HOST_CPU_BUBBLE,
    BN_PCIE_UVA,
    BN_REGISTER_SPILL,
    BN_TC_PREC_CEILING,
)
from freetoken.profiling.hardware_spec import _build_precision_ceilings
from freetoken.profiling.nsys_collector import interval_intersection_ns, interval_union_ns


def _mock_4090_spec() -> HardwareSpec:
    ceilings, arch = _build_precision_ceilings(
        cc=(8, 9), sm_count=128, sm_clock_ghz=2.52, dram_bw_gbs=1008.0, l2_bw_gbs=5160.0, pcie_eff_gbs=25.8
    )
    return HardwareSpec(
        gpu_name="NVIDIA GeForce RTX 4090",
        device_index=0,
        compute_capability=(8, 9),
        sm_count=128,
        sm_clock_mhz=2520.0,
        max_sm_clock_mhz=3105.0,
        vram_gib=24.0,
        dram_bw_gbs=1008.0,
        l2_cache_mib=72.0,
        l2_bw_gbs=5160.0,
        smem_bw_gbs=41287.7,
        pcie_gen=4,
        pcie_lanes=16,
        pcie_raw_gbs=31.5,
        pcie_eff_gbs=25.8,
        power_limit_w=450.0,
        max_warps_per_sm=int(arch["max_warps_per_sm"]),
        warp_schedulers_per_sm=int(arch["warp_schedulers_per_sm"]),
        max_issue_inst_per_sm_cycle=float(arch["warp_schedulers_per_sm"]),
        cpu_model="AMD Ryzen Threadripper PRO 5995WX",
        cpu_physical_cores=64,
        host_ram_gib=503.0,
        host_ddr_bw_gbs=135.0,
        precision_ceilings=ceilings,
    )


def test_hardware_spec_sm89_multi_precision_ceilings():
    hw = _mock_4090_spec()
    assert hw.has_2x_fp16_tc() is True
    assert hw.has_2x_fp8_f16_tc() is True
    assert 325.0 < hw.precision_ceilings["tc_fp16_f16"].peak_tops < 335.0
    assert 162.0 < hw.precision_ceilings["tc_bf16_f32"].peak_tops < 168.0
    assert 655.0 < hw.precision_ceilings["tc_fp8_f16"].peak_tops < 666.0
    assert 80.0 < hw.precision_ceilings["cuda_fp32_fma"].peak_tops < 85.0
    table = hw.format_summary_table()
    assert "tc_fp16_f16" in table and "tc_fp8_f16" in table and "cuda_int32_alu" in table
    # Live detection must never raise even without GPU
    live = detect_hardware_spec(0)
    assert live.sm_count > 0 and live.dram_bw_gbs > 0


def test_ncu_csv_parse_and_aggregate():
    sample_csv = "\n".join([
        '==PROF== Connected to process 1234',
        '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"',
        '"0","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","gpu__time_duration.sum","ns","100000"',
        '"0","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active","%","78.0"',
        '"0","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed","%","72.0"',
        '"0","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","22.0"',
        '"1","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","gpu__time_duration.sum","ns","200000"',
        '"1","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active","%","84.0"',
        '"1","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed","%","78.0"',
        '"1","1234","python","127.0.0.1","ampere_bf16_s16816gemm_bf16_128x64","1","7","(128,1,1)","(64,1,1)","0","8.9","cmd","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","25.0"',
    ])
    raw = parse_ncu_csv(sample_csv)
    assert len(raw) == 2
    agg = aggregate_ncu_profiles(raw)
    assert len(agg) == 1
    k = agg[0]
    assert k.launches == 2
    assert k.total_duration_us == pytest.approx(300.0, abs=0.1)
    assert k.tc_pipe_active_pct == pytest.approx(82.0, abs=0.1)
    assert k.subsystem == "Dense_ZipScale_TC"


def test_classify_kernel_all_resource_planes():
    hw = _mock_4090_spec()

    # 1. Half-rate BF16-acc-FP32 Tensor Core ceiling on SM89
    k_tc = KernelResourceProfile(
        kernel_name="ampere_bf16_gemm", short_name="ampere_bf16_gemm", subsystem="Dense_ZipScale_TC",
        launches=1, total_duration_us=500.0, avg_duration_us=500.0,
        tc_pipe_active_pct=78.0, tc_bf16_f32_pct=75.0, dram_sol_pct=20.0,
    )
    assert classify_kernel(k_tc, hw, 1000.0).primary_bottleneck == BN_TC_PREC_CEILING

    # 2. PCIe / UVA Sysmem bound kernel (fast_index_copy_multi)
    k_pcie = KernelResourceProfile(
        kernel_name="fast_index_copy_multi", short_name="fast_index_copy_multi", subsystem="MoE_PCIe_UVA_Copy",
        launches=1, total_duration_us=200.0, avg_duration_us=200.0,
        pcie_sol_pct=72.0, sysmem_read_bytes=4_500_000, sysmem_bw_gbs=22.5, dram_sol_pct=5.0,
    )
    assert classify_kernel(k_pcie, hw, 1000.0).primary_bottleneck == BN_PCIE_UVA

    # 3. DRAM Bandwidth bound kernel (LM-Head GEMV)
    k_dram = KernelResourceProfile(
        kernel_name="zip_q38_lmhead", short_name="zip_q38_lmhead", subsystem="LMHead_CertLOD",
        launches=1, total_duration_us=900.0, avg_duration_us=900.0,
        dram_sol_pct=88.0, dram_bw_gbs=890.0, stall_long_scoreboard_pct=55.0,
    )
    assert classify_kernel(k_dram, hw, 1000.0).primary_bottleneck == BN_DRAM_BW

    # 4. CUDA Core INT32 ALU bound (bit-plane unpacking)
    k_alu = KernelResourceProfile(
        kernel_name="zf_decode_bitplane", short_name="zf_decode_bitplane", subsystem="Dense_ZipFloat_GEMV",
        launches=1, total_duration_us=100.0, avg_duration_us=100.0,
        cuda_alu_pct=68.0, dram_sol_pct=30.0, tc_pipe_active_pct=0.0,
    )
    assert classify_kernel(k_alu, hw, 1000.0).primary_bottleneck == BN_CUDA_CORE_ALU

    # 5. Register spill bound
    k_spill = KernelResourceProfile(
        kernel_name="spilly_kernel", short_name="spilly_kernel", subsystem="Other",
        launches=1, total_duration_us=100.0, avg_duration_us=100.0,
        local_spill_sectors=4096.0, stall_lg_throttle_pct=30.0, dram_sol_pct=20.0,
    )
    assert classify_kernel(k_spill, hw, 1000.0).primary_bottleneck == BN_REGISTER_SPILL


def test_nsys_sqlite_interval_math_and_full_verdict(tmp_path: Path):
    # Exact interval union & overlap tests
    assert interval_union_ns([(0, 100), (50, 150), (200, 300)]) == 250
    assert interval_intersection_ns([(0, 100), (200, 300)], [(50, 250)]) == 100

    # Construct synthetic NSYS SQLite with GPU bubble + Copy overlap + Graph nodes
    db = tmp_path / "trace.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
    conn.executemany("INSERT INTO StringIds VALUES (?, ?)", [
        (1, "fast_index_copy_multi<int, 1024, 8>"),
        (2, "fp8_tc16_moe_gu_silu"),
        (3, "cudaStreamSynchronize"),
        (4, "zipinfer_decode_B1"),
    ])
    conn.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER)")
    conn.execute("INSERT INTO NVTX_EVENTS VALUES (0, 2000000, 'zipinfer_decode_B1', NULL)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphNodeId INTEGER, streamId INTEGER)"
    )
    # 0..400us UVA copy on stream 8 overlapping 100..600us MoE TC on stream 7; then 600..2000us GPU idle bubble (CPU MoE wait!)
    conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", [
        (0, 400_000, 1, 101, 8),
        (100_000, 600_000, 2, 102, 7),
    ])
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (100000, 200000, 2500000, 1)")
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1900000, 2000000, 3)")
    conn.commit()
    conn.close()

    tl = parse_nsys_sqlite(db, nvtx_filter="zipinfer_decode_B1")
    assert tl.window_wall_us == pytest.approx(2000.0)
    assert tl.gpu_kernel_union_us == pytest.approx(600.0)
    assert tl.multi_stream_kernel_overlap_us == pytest.approx(300.0)
    assert tl.gpu_idle_bubble_pct == pytest.approx(70.0)
    assert tl.graph_kernel_launches == 2
    assert tl.h2d_eff_gbs == pytest.approx(25.0)
    assert classify_kernel_subsystem("fp8_tc16_moe_gu_silu") == "MoE_GPU_TC"

    hw = _mock_4090_spec()
    verdict = analyze_workload("qwen38_b1_synthetic", hw, kernel_profiles=[], timeline=tl)
    assert verdict.primary_bottleneck == BN_HOST_CPU_BUBBLE
    md = render_markdown_report(verdict)
    assert "Six-Plane Hardware Resource Utilization Matrix" in md
    assert "HOST_CPU_MOE_BUBBLE" in md

    # Compare regression gate
    cand_dict = verdict.to_dict()
    cand_dict["timeline"]["window_wall_us"] = 1400.0
    cand_dict["resource_summary"]["gpu_idle_bubble_pct"] = 45.0
    cmp_ok = compare_profiles(verdict.to_dict(), cand_dict)
    assert cmp_ok.passed is True
    assert cmp_ok.speedup_x > 1.4

    bad_dict = verdict.to_dict()
    bad_dict["timeline"]["window_wall_us"] = 2400.0
    cmp_bad = compare_profiles(verdict.to_dict(), bad_dict)
    assert cmp_bad.passed is False and len(cmp_bad.regressions) >= 1
