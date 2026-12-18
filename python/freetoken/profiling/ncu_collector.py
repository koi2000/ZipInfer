"""Nsight Compute (`ncu`) Multi-Resource Hardware Counter Collector & Parser.

Collects verified SM80/SM86/SM89/SM90+ hardware performance counters spanning all five
on-GPU resource dimensions in a single `ncu` invocation:
  1. Multi-Precision Tensor Cores (FP16->FP16, BF16->FP32, FP16->FP32, FP8, INT8, INT4, TF32, HMMA, IMMA)
  2. CUDA Core Pipes (FP32 FMA, INT32 ALU, FP16x2 vector, SFU/XU transcendentals, LSU)
  3. Memory Hierarchy (DRAM throughput + read/write bytes, L2 throughput + hit rate, L1/TEX, local spills)
  4. Instruction Issue & Warp Stalls (issue active%, occupancy%, IPC, 10 stall categories)
  5. PCIe & UVA Sysmem Aperture Traffic (PCIe throughput + read/write bytes, L2 sysmem sectors)
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import signal
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Sequence


# Verified AD102 (SM89) / Ampere / Hopper Nsight Compute metric set.
NCU_MULTI_RESOURCE_METRICS: tuple[str, ...] = (
    # Execution time & SM overall
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    # 1. Multi-Precision Tensor Cores
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__ops_path_tensor_src_fp16_dst_fp16.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_fp16_dst_fp32.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_fp8.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_int8.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_int4.sum.pct_of_peak_sustained_elapsed",
    "sm__ops_path_tensor_src_tf32_dst_fp32.sum.pct_of_peak_sustained_elapsed",
    # 2. CUDA Core Sub-Pipes
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_fma_type_fp16.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    # 3. Memory Hierarchy (DRAM / L2 / L1 / Local Spills)
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    # 4. PCIe & UVA Sysmem
    "pcie__throughput.avg.pct_of_peak_sustained_elapsed",
    "pcie__read_bytes.sum",
    "pcie__write_bytes.sum",
    "lts__t_sectors_aperture_sysmem_op_read.sum",
    "lts__t_sectors_aperture_sysmem_op_write.sum",
    # 5. Instruction Issue, Occupancy & Warp Stall Taxonomy
    "sm__issue_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed.avg.per_cycle_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct",
)


# Kernels that spin-wait on host-GPU doorbells / CPU worker threads (unsafe for `ncu --replay-mode kernel`).
DOORBELL_KERNEL_RE = re.compile(r"cpu_moe|publish_kernel|wait_kernel|doorbell", re.I)

# Logical ZipInfer subsystem classification rules (ordered most-specific first).
_SUBSYSTEM_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MoE_PCIe_UVA_Copy", re.compile(r"fast_index_copy|MultiIndexCopy|copy_missing", re.I)),
    ("MoE_CPU_Sync", re.compile(r"cpu_moe|publish_kernel|wait_kernel|doorbell", re.I)),
    ("MoE_Routing_Cache", re.compile(r"ensure_experts|split_hit_miss|pack_unique_slots|moe_align|fused_topk|invalidate_prefill", re.I)),
    ("MoE_GPU_TC", re.compile(r"fp8_tc16_moe|zip_bf16_tc16_moe|_prefill_fp8_moe|_zs_moe_f16|zf_blob_batch_to_zipscale|fused_silu_mul_to_zipscale|fused_zf_bf16_moe|grouped_moe_gemm|_fused_silu_mul_quant|fp8_blockscale_moe", re.I)),
    ("MoE_GPU_GEMV", re.compile(r"zip_bf16_blob.*moe|_decode_fp8_moe|moe_sum_reduce|shared_expert|shared_gate|_gate_sigmoid|_gate_mul_add", re.I)),
    ("LMHead_CertLOD", re.compile(r"zipcert|certlod|lmhead|zip_q38_lmhead", re.I)),
    ("GDN_Prefill_TC", re.compile(r"zipgdn_h|gdn_stage|gdn_prefill|gdn_horizon|chunk_gated_delta|chunk_fwd|wy_fast|solve_tril", re.I)),
    ("GDN_Decode_Recurrent", re.compile(r"layer_gdn|gdn_state_replay|fused_sigmoid_gating|causal_conv1d|gated_rmsnorm", re.I)),
    ("QSA_Indexer", re.compile(r"pagemax|qsa_idx|zipidx|indexer|topk.*qsa", re.I)),
    ("QSA_Attention", re.compile(r"zip_kv|zipkv|qsa_|flash_fwd|flashinfer|layer_qsa|ring_attention", re.I)),
    ("HC_Mix_Norm", re.compile(r"hc_mix|hc_combine|hc_gate_mix|hc_silu|mlp_combine|combine_and_rmsnorm|rmsnorm|gated_residual|rope|rotary", re.I)),
    ("Dense_ZipScale_TC", re.compile(r"zipscale|zipmp|zipdet|cublas|gemm|cutlass|ampere_.*gemm|ada_.*gemm|sm89_.*gemm", re.I)),
    ("Dense_ZipFloat_GEMV", re.compile(r"zf_gemv|zf_tc_gemm|zf_decode|zf_encode|zipact", re.I)),
    ("Spec_Draft_Verify", re.compile(r"dflash|mtp|reject|sample|argmax", re.I)),
)


def classify_kernel_subsystem(kernel_name: str) -> str:
    """Map a raw or demangled CUDA kernel name to a logical ZipInfer subsystem."""
    for subsystem, pattern in _SUBSYSTEM_RULES:
        if pattern.search(kernel_name):
            return subsystem
    return "Other"


def short_kernel_name(kernel_name: str, max_len: int = 72) -> str:
    """Strip C++ template noise and return a readable kernel identifier."""
    s = kernel_name.strip()
    # Drop return type prefix like "void "
    s = re.sub(r"^(?:void|int|float)\s+", "", s)
    # Remove parameter list "(...)" at the end
    paren = s.find("(")
    if paren > 0:
        s = s[:paren]
    # Collapse nested angle brackets "<...>" if very long
    if len(s) > max_len and "<" in s:
        s = re.sub(r"<[^>]{24,}>", "<...>", s)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


@dataclass
class KernelResourceProfile:
    """Hardware-measured multi-resource profile for one kernel (or aggregated launches)."""

    kernel_name: str
    short_name: str
    subsystem: str
    launches: int
    total_duration_us: float
    avg_duration_us: float
    grid_size: str = ""
    block_size: str = ""

    # Overall SM
    sm_sol_pct: float = 0.0

    # 1. Multi-Precision Tensor Cores (%)
    tc_pipe_active_pct: float = 0.0
    tc_hmma_active_pct: float = 0.0
    tc_imma_active_pct: float = 0.0
    tc_fp16_f16_pct: float = 0.0
    tc_bf16_f32_pct: float = 0.0
    tc_fp16_f32_pct: float = 0.0
    tc_fp8_pct: float = 0.0
    tc_int8_pct: float = 0.0
    tc_int4_pct: float = 0.0
    tc_tf32_pct: float = 0.0

    # 2. CUDA Core Pipes (%)
    cuda_fma_pct: float = 0.0
    cuda_alu_pct: float = 0.0
    cuda_xu_sfu_pct: float = 0.0
    cuda_fp16_vec_pct: float = 0.0
    cuda_lsu_pct: float = 0.0

    # 3. Memory Hierarchy
    dram_sol_pct: float = 0.0
    dram_bytes_read: float = 0.0
    dram_bytes_write: float = 0.0
    dram_bw_gbs: float = 0.0
    l2_sol_pct: float = 0.0
    l2_hit_rate_pct: float = 0.0
    l1_sol_pct: float = 0.0
    local_spill_sectors: float = 0.0

    # 4. PCIe & UVA Sysmem
    pcie_sol_pct: float = 0.0
    pcie_read_bytes: float = 0.0
    pcie_write_bytes: float = 0.0
    pcie_bw_gbs: float = 0.0
    sysmem_read_bytes: float = 0.0
    sysmem_write_bytes: float = 0.0
    sysmem_bw_gbs: float = 0.0

    # 5. Instruction Issue, Occupancy & Warp Stalls
    issue_active_pct: float = 0.0
    occupancy_pct: float = 0.0
    ipc: float = 0.0
    stall_long_scoreboard_pct: float = 0.0
    stall_short_scoreboard_pct: float = 0.0
    stall_math_throttle_pct: float = 0.0
    stall_mio_throttle_pct: float = 0.0
    stall_lg_throttle_pct: float = 0.0
    stall_barrier_pct: float = 0.0
    stall_wait_pct: float = 0.0
    stall_not_selected_pct: float = 0.0
    stall_no_inst_pct: float = 0.0
    stall_drain_pct: float = 0.0

    def dominant_tc_precision(self) -> tuple[str, float]:
        precisions = {
            "fp16_f16": self.tc_fp16_f16_pct,
            "bf16_f32": self.tc_bf16_f32_pct,
            "fp16_f32": self.tc_fp16_f32_pct,
            "fp8": self.tc_fp8_pct,
            "int8": self.tc_int8_pct,
            "int4": self.tc_int4_pct,
            "tf32_f32": self.tc_tf32_pct,
        }
        best_k = max(precisions, key=lambda k: precisions[k])
        return best_k, precisions[best_k]

    def dominant_stall(self) -> tuple[str, float]:
        stalls = {
            "long_scoreboard (DRAM/L2/PCIe lat)": self.stall_long_scoreboard_pct,
            "short_scoreboard (SMEM/SFU lat)": self.stall_short_scoreboard_pct,
            "math_pipe_throttle (TC/FMA/ALU full)": self.stall_math_throttle_pct,
            "mio_throttle (SMEM/L1 queue)": self.stall_mio_throttle_pct,
            "lg_throttle (Global/Local queue)": self.stall_lg_throttle_pct,
            "barrier (__syncthreads)": self.stall_barrier_pct,
            "wait (fixed exec dep)": self.stall_wait_pct,
            "not_selected (warp contention)": self.stall_not_selected_pct,
            "no_instruction (I-cache)": self.stall_no_inst_pct,
            "drain (exit tail)": self.stall_drain_pct,
        }
        best_k = max(stalls, key=lambda k: stalls[k])
        return best_k, stalls[best_k]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_float(val: str) -> float:
    cleaned = val.strip().replace(",", "")
    if not cleaned or cleaned.lower() in ("n/a", "nan", "inf", "-inf"):
        return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _unit_scale_bytes(unit: str) -> float:
    u = unit.strip().lower()
    if u in ("byte", "bytes", "b"):
        return 1.0
    if u in ("kbyte", "kb"):
        return 1e3
    if u in ("mbyte", "mb"):
        return 1e6
    if u in ("gbyte", "gb"):
        return 1e9
    return 1.0


def _unit_scale_us(unit: str) -> float:
    u = unit.strip().lower()
    if u in ("ns", "nsecond"):
        return 1e-3
    if u in ("us", "usecond"):
        return 1.0
    if u in ("ms", "msecond"):
        return 1e3
    if u in ("s", "second"):
        return 1e6
    return 1e-3


def parse_ncu_csv(csv_text: str) -> list[KernelResourceProfile]:
    """Parse `ncu --csv` output into per-launch `KernelResourceProfile` objects."""
    lines = csv_text.splitlines()
    header_idx = -1
    for i, ln in enumerate(lines):
        if ln.startswith('"ID","Process ID"') or ln.startswith("ID,Process ID"):
            header_idx = i
            break
    if header_idx < 0:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    by_id: dict[str, dict[str, Any]] = {}
    for row in reader:
        kid = row.get("ID")
        if kid is None:
            continue
        entry = by_id.setdefault(
            kid,
            {
                "kernel_name": row.get("Kernel Name", ""),
                "grid_size": row.get("Grid Size", ""),
                "block_size": row.get("Block Size", ""),
                "metrics": {},
            },
        )
        mname = (row.get("Metric Name") or "").strip()
        mval = _parse_float(row.get("Metric Value") or "")
        munit = (row.get("Metric Unit") or "").strip()
        if mname:
            entry["metrics"][mname] = (mval, munit)

    profiles: list[KernelResourceProfile] = []
    for kid in sorted(by_id.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        e = by_id[kid]
        m = e["metrics"]

        def _val(name: str) -> float:
            return m[name][0] if name in m else 0.0

        def _bytes(name: str) -> float:
            if name not in m:
                return 0.0
            return m[name][0] * _unit_scale_bytes(m[name][1])

        dur_raw, dur_unit = m.get("gpu__time_duration.sum", (0.0, "ns"))
        dur_us = dur_raw * _unit_scale_us(dur_unit)
        dur_s = max(dur_us * 1e-6, 1e-12)

        dram_r = _bytes("dram__bytes_read.sum")
        dram_w = _bytes("dram__bytes_write.sum")
        pcie_r = _bytes("pcie__read_bytes.sum")
        pcie_w = _bytes("pcie__write_bytes.sum")
        # Each L2 sector is 32 bytes
        sys_r = _val("lts__t_sectors_aperture_sysmem_op_read.sum") * 32.0
        sys_w = _val("lts__t_sectors_aperture_sysmem_op_write.sum") * 32.0
        local_spills = (
            _val("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum")
            + _val("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")
        )

        kname = e["kernel_name"]
        profiles.append(
            KernelResourceProfile(
                kernel_name=kname,
                short_name=short_kernel_name(kname),
                subsystem=classify_kernel_subsystem(kname),
                launches=1,
                total_duration_us=dur_us,
                avg_duration_us=dur_us,
                grid_size=e["grid_size"],
                block_size=e["block_size"],
                sm_sol_pct=_val("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                tc_pipe_active_pct=_val("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"),
                tc_hmma_active_pct=_val("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"),
                tc_imma_active_pct=_val("sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active"),
                tc_fp16_f16_pct=_val("sm__ops_path_tensor_src_fp16_dst_fp16.sum.pct_of_peak_sustained_elapsed"),
                tc_bf16_f32_pct=_val("sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed"),
                tc_fp16_f32_pct=_val("sm__ops_path_tensor_src_fp16_dst_fp32.sum.pct_of_peak_sustained_elapsed"),
                tc_fp8_pct=_val("sm__ops_path_tensor_src_fp8.sum.pct_of_peak_sustained_elapsed"),
                tc_int8_pct=_val("sm__ops_path_tensor_src_int8.sum.pct_of_peak_sustained_elapsed"),
                tc_int4_pct=_val("sm__ops_path_tensor_src_int4.sum.pct_of_peak_sustained_elapsed"),
                tc_tf32_pct=_val("sm__ops_path_tensor_src_tf32_dst_fp32.sum.pct_of_peak_sustained_elapsed"),
                cuda_fma_pct=_val("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"),
                cuda_alu_pct=_val("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active"),
                cuda_xu_sfu_pct=_val("sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active"),
                cuda_fp16_vec_pct=_val("sm__inst_executed_pipe_fma_type_fp16.avg.pct_of_peak_sustained_active"),
                cuda_lsu_pct=_val("sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active"),
                dram_sol_pct=_val("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                dram_bytes_read=dram_r,
                dram_bytes_write=dram_w,
                dram_bw_gbs=(dram_r + dram_w) / (dur_s * 1e9),
                l2_sol_pct=_val("lts__throughput.avg.pct_of_peak_sustained_elapsed"),
                l2_hit_rate_pct=_val("lts__t_sector_hit_rate.pct"),
                l1_sol_pct=_val("l1tex__throughput.avg.pct_of_peak_sustained_active"),
                local_spill_sectors=local_spills,
                pcie_sol_pct=_val("pcie__throughput.avg.pct_of_peak_sustained_elapsed"),
                pcie_read_bytes=pcie_r,
                pcie_write_bytes=pcie_w,
                pcie_bw_gbs=(pcie_r + pcie_w) / (dur_s * 1e9),
                sysmem_read_bytes=sys_r,
                sysmem_write_bytes=sys_w,
                sysmem_bw_gbs=(sys_r + sys_w) / (dur_s * 1e9),
                issue_active_pct=_val("sm__issue_active.avg.pct_of_peak_sustained_active"),
                occupancy_pct=_val("sm__warps_active.avg.pct_of_peak_sustained_active"),
                ipc=_val("sm__inst_executed.avg.per_cycle_active"),
                stall_long_scoreboard_pct=_val("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
                stall_short_scoreboard_pct=_val("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"),
                stall_math_throttle_pct=_val("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"),
                stall_mio_throttle_pct=_val("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
                stall_lg_throttle_pct=_val("smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"),
                stall_barrier_pct=_val("smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
                stall_wait_pct=_val("smsp__warp_issue_stalled_wait_per_warp_active.pct"),
                stall_not_selected_pct=_val("smsp__warp_issue_stalled_not_selected_per_warp_active.pct"),
                stall_no_inst_pct=_val("smsp__warp_issue_stalled_no_instruction_per_warp_active.pct"),
                stall_drain_pct=_val("smsp__warp_issue_stalled_drain_per_warp_active.pct"),
            )
        )
    return profiles


def aggregate_ncu_profiles(profiles: Sequence[KernelResourceProfile]) -> list[KernelResourceProfile]:
    """Aggregate repeated launches of the same kernel using duration-weighted averages."""
    groups: dict[str, list[KernelResourceProfile]] = {}
    for p in profiles:
        groups.setdefault(p.kernel_name, []).append(p)

    rate_fields = (
        "sm_sol_pct",
        "tc_pipe_active_pct",
        "tc_hmma_active_pct",
        "tc_imma_active_pct",
        "tc_fp16_f16_pct",
        "tc_bf16_f32_pct",
        "tc_fp16_f32_pct",
        "tc_fp8_pct",
        "tc_int8_pct",
        "tc_int4_pct",
        "tc_tf32_pct",
        "cuda_fma_pct",
        "cuda_alu_pct",
        "cuda_xu_sfu_pct",
        "cuda_fp16_vec_pct",
        "cuda_lsu_pct",
        "dram_sol_pct",
        "l2_sol_pct",
        "l2_hit_rate_pct",
        "l1_sol_pct",
        "pcie_sol_pct",
        "issue_active_pct",
        "occupancy_pct",
        "ipc",
        "stall_long_scoreboard_pct",
        "stall_short_scoreboard_pct",
        "stall_math_throttle_pct",
        "stall_mio_throttle_pct",
        "stall_lg_throttle_pct",
        "stall_barrier_pct",
        "stall_wait_pct",
        "stall_not_selected_pct",
        "stall_no_inst_pct",
        "stall_drain_pct",
    )

    aggregated: list[KernelResourceProfile] = []
    for kname, items in groups.items():
        tot_us = sum(x.total_duration_us for x in items)
        denom = max(tot_us, 1e-9)
        tot_s = max(tot_us * 1e-6, 1e-12)
        n = sum(x.launches for x in items)
        dram_r = sum(x.dram_bytes_read for x in items)
        dram_w = sum(x.dram_bytes_write for x in items)
        pcie_r = sum(x.pcie_read_bytes for x in items)
        pcie_w = sum(x.pcie_write_bytes for x in items)
        sys_r = sum(x.sysmem_read_bytes for x in items)
        sys_w = sum(x.sysmem_write_bytes for x in items)
        spills = sum(x.local_spill_sectors for x in items)

        kwargs: dict[str, Any] = {
            "kernel_name": kname,
            "short_name": items[0].short_name,
            "subsystem": items[0].subsystem,
            "launches": n,
            "total_duration_us": round(tot_us, 2),
            "avg_duration_us": round(tot_us / max(n, 1), 2),
            "grid_size": items[0].grid_size,
            "block_size": items[0].block_size,
            "dram_bytes_read": dram_r,
            "dram_bytes_write": dram_w,
            "dram_bw_gbs": round((dram_r + dram_w) / (tot_s * 1e9), 2),
            "pcie_read_bytes": pcie_r,
            "pcie_write_bytes": pcie_w,
            "pcie_bw_gbs": round((pcie_r + pcie_w) / (tot_s * 1e9), 2),
            "sysmem_read_bytes": sys_r,
            "sysmem_write_bytes": sys_w,
            "sysmem_bw_gbs": round((sys_r + sys_w) / (tot_s * 1e9), 2),
            "local_spill_sectors": spills,
        }
        for rf in rate_fields:
            wavg = sum(getattr(x, rf) * max(x.total_duration_us, 1e-9) for x in items) / denom
            kwargs[rf] = round(wavg, 2)
        aggregated.append(KernelResourceProfile(**kwargs))

    aggregated.sort(key=lambda x: x.total_duration_us, reverse=True)
    return aggregated


def find_ncu_binary() -> str:
    """Prefer the newest CUDA toolkit `ncu` (e.g. /usr/local/cuda-13.2/bin/ncu) over older PATH ones."""
    for cand in (
        "/usr/local/cuda-13.2/bin/ncu",
        "/usr/local/cuda-13/bin/ncu",
        "/usr/local/cuda/bin/ncu",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("ncu")
    if found:
        return found
    raise FileNotFoundError("Nsight Compute (`ncu`) binary not found on PATH or /usr/local/cuda*/bin")


def run_ncu_profile(
    command: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    kernel_regex: str | None = None,
    launch_skip: int = 0,
    launch_count: int | None = None,
    filter_mode: str = "global",
    profile_from_start: bool = True,
    nvtx_include: str | None = None,
    replay_mode: str = "kernel",
    graph_profiling: str = "node",
    metrics: Sequence[str] = NCU_MULTI_RESOURCE_METRICS,
    timeout_s: float = 600.0,
) -> tuple[list[KernelResourceProfile], str]:
    """Invoke `ncu` on `command` and return `(aggregated_profiles, raw_csv_stdout)`."""
    ncu_bin = find_ncu_binary()
    cmd = [
        ncu_bin,
        "--csv",
        "--kernel-name-base",
        "demangled",
        "--replay-mode",
        replay_mode,
        "--graph-profiling",
        graph_profiling,
        "--filter-mode",
        filter_mode,
        "--metrics",
        ",".join(metrics),
    ]
    if not profile_from_start:
        cmd.extend(["--profile-from-start", "off"])
    if kernel_regex:
        cmd.extend(["--kernel-name", f"regex:{kernel_regex}"])
    if nvtx_include:
        cmd.extend(["--nvtx", "--nvtx-include", nvtx_include])
    if launch_skip > 0:
        cmd.extend(["--launch-skip", str(launch_skip)])
    if launch_count is not None and launch_count > 0:
        cmd.extend(["--launch-count", str(launch_count)])
    cmd.extend(command)

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.communicate()
        raise RuntimeError(f"ncu timed out after {timeout_s:.0f}s (cleaned up process group)")
    combined = (stdout or "") + ("\n" + stderr if stderr else "")
    raw_profiles = parse_ncu_csv(stdout or "")
    if proc.returncode != 0 and not raw_profiles:
        raise RuntimeError(f"ncu exited with rc={proc.returncode}:\n{combined[-3000:]}")
    return aggregate_ncu_profiles(raw_profiles), (stdout or "")
