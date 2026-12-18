"""Multi-resource hardware capability & Roofline ceiling model for NVIDIA GPUs + Host CPU/PCIe.

Computes peak sustained ceilings across:
  - Every Tensor Core precision path (FP16->FP16, BF16->FP32, FP16->FP32, FP8->FP16, FP8->FP32,
    INT8->INT32, 2:4 SpINT8, INT4, 2:4 SpINT4, TF32->FP32)
  - CUDA Core pipes (FP32 FMA, INT32 ALU, FP16x2 vector, SFU/XU transcendentals)
  - Memory hierarchy (GPU DRAM/HBM/GDDR, L2 cache, SMEM, Host DDR)
  - Instruction issue & warp occupancy limits
  - PCIe link theoretical and effective payload bandwidth
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any


# Per-SM operations per clock cycle (FMA = 2 ops) by Compute Capability.
# Reference: NVIDIA Ampere / Ada Lovelace (AD102 Whitepaper) / Hopper / Blackwell architecture specs.
# Keys: (major, minor) -> dict[resource_key, ops_per_sm_per_cycle]
_ARCH_OPS_PER_SM_CYCLE: dict[tuple[int, int], dict[str, float]] = {
    # Ampere Datacenter (A100, SM80): FP16-F16 == FP16-F32 == BF16-F32 (no 2x FP16-acc boost)
    (8, 0): {
        "tc_fp16_f16": 2048.0,
        "tc_bf16_f32": 2048.0,
        "tc_fp16_f32": 2048.0,
        "tc_tf32_f32": 1024.0,
        "tc_fp8_f16": 0.0,
        "tc_fp8_f32": 0.0,
        "tc_int8_i32": 4096.0,
        "tc_sp_int8_i32": 8192.0,
        "tc_int4_i32": 8192.0,
        "tc_sp_int4_i32": 16384.0,
        "cuda_fp32_fma": 128.0,   # 64 FP32 cores/SM * 2
        "cuda_int32_alu": 64.0,
        "cuda_fp16x2": 256.0,
        "cuda_sfu_xu": 16.0,
        "max_warps_per_sm": 64.0,
        "warp_schedulers_per_sm": 4.0,
        "l2_bytes_per_cycle_est": 2048.0,
    },
    # Ampere Consumer (RTX 3090 / A6000, SM86): 2x HMMA.F16.F16 vs HMMA.F32.BF16!
    (8, 6): {
        "tc_fp16_f16": 1024.0,
        "tc_bf16_f32": 512.0,
        "tc_fp16_f32": 512.0,
        "tc_tf32_f32": 256.0,
        "tc_fp8_f16": 0.0,
        "tc_fp8_f32": 0.0,
        "tc_int8_i32": 2048.0,
        "tc_sp_int8_i32": 4096.0,
        "tc_int4_i32": 4096.0,
        "tc_sp_int4_i32": 8192.0,
        "cuda_fp32_fma": 256.0,   # 128 FP32 cores/SM * 2
        "cuda_int32_alu": 64.0,
        "cuda_fp16x2": 256.0,
        "cuda_sfu_xu": 16.0,
        "max_warps_per_sm": 48.0,
        "warp_schedulers_per_sm": 4.0,
        "l2_bytes_per_cycle_est": 1024.0,
    },
    # Ada Lovelace Consumer (RTX 4090 / AD102, SM89):
    #   2x HMMA.F16.F16 (1024 ops/SM/cyc -> 330.3 TF @2.52 GHz) vs BF16->FP32 (512 -> 165.2 TF)
    #   2x FP8->FP16    (2048 ops/SM/cyc -> 660.6 TF @2.52 GHz) vs FP8->FP32  (1024 -> 330.3 TF)
    #   INT8            (2048 ops/SM/cyc -> 660.6 TOPS)
    #   2:4 SpINT4      (8192 ops/SM/cyc -> 2642.4 TOPS)
    (8, 9): {
        "tc_fp16_f16": 1024.0,
        "tc_bf16_f32": 512.0,
        "tc_fp16_f32": 512.0,
        "tc_tf32_f32": 256.0,
        "tc_fp8_f16": 2048.0,
        "tc_fp8_f32": 1024.0,
        "tc_int8_i32": 2048.0,
        "tc_sp_int8_i32": 4096.0,
        "tc_int4_i32": 4096.0,
        "tc_sp_int4_i32": 8192.0,
        "cuda_fp32_fma": 256.0,   # 128 FP32 cores/SM * 2 -> 82.6 TF @2.52 GHz
        "cuda_int32_alu": 64.0,   # 64 INT32 ops/SM/cyc -> 20.6 TOPS (or 41.3 w/ dual issue)
        "cuda_fp16x2": 256.0,
        "cuda_sfu_xu": 16.0,      # 16 SFU ops/SM/cyc -> 5.16 TOPS
        "max_warps_per_sm": 48.0,
        "warp_schedulers_per_sm": 4.0,
        "l2_bytes_per_cycle_est": 2048.0,  # 72 MiB L2 ~ 5.1 TB/s @2.52 GHz
    },
    # Hopper (H100 / H200, SM90): full-rate FP32-acc HMMA & FP8 WGMMA
    (9, 0): {
        "tc_fp16_f16": 4096.0,
        "tc_bf16_f32": 4096.0,
        "tc_fp16_f32": 4096.0,
        "tc_tf32_f32": 2048.0,
        "tc_fp8_f16": 8192.0,
        "tc_fp8_f32": 8192.0,
        "tc_int8_i32": 8192.0,
        "tc_sp_int8_i32": 16384.0,
        "tc_int4_i32": 0.0,
        "tc_sp_int4_i32": 0.0,
        "cuda_fp32_fma": 256.0,
        "cuda_int32_alu": 64.0,
        "cuda_fp16x2": 256.0,
        "cuda_sfu_xu": 16.0,
        "max_warps_per_sm": 64.0,
        "warp_schedulers_per_sm": 4.0,
        "l2_bytes_per_cycle_est": 4096.0,
    },
    # Blackwell Consumer (RTX 5090, SM120): 2x FP16-F16, FP8-F16, native NVFP4!
    (12, 0): {
        "tc_fp16_f16": 1024.0,
        "tc_bf16_f32": 512.0,
        "tc_fp16_f32": 512.0,
        "tc_tf32_f32": 256.0,
        "tc_fp8_f16": 2048.0,
        "tc_fp8_f32": 1024.0,
        "tc_int8_i32": 2048.0,
        "tc_sp_int8_i32": 4096.0,
        "tc_int4_i32": 4096.0,
        "tc_sp_int4_i32": 8192.0,
        "cuda_fp32_fma": 256.0,
        "cuda_int32_alu": 128.0,
        "cuda_fp16x2": 256.0,
        "cuda_sfu_xu": 16.0,
        "max_warps_per_sm": 48.0,
        "warp_schedulers_per_sm": 4.0,
        "l2_bytes_per_cycle_est": 2560.0,
    },
}

# Theoretical unidirectional PCIe payload bandwidth (GB/s per lane) after encoding/TLP overhead
_PCIE_GBS_PER_LANE_RAW: dict[int, float] = {
    3: 0.985,
    4: 1.969,
    5: 3.938,
    6: 7.563,
}
_PCIE_EFFECTIVE_EFFICIENCY = 0.82  # ~25.8 GB/s effective unidirectional on PCIe 4.0 x16 (31.5 GB/s raw)


@dataclass(frozen=True)
class PrecisionCeiling:
    """Peak throughput and memory-hierarchy Roofline ridge points for one compute precision."""

    name: str
    pipe: str  # "tensor_core" | "cuda_core"
    peak_tops: float  # TFLOPS or TOPS at reference sustained clock
    dram_ridge_ops_per_byte: float
    l2_ridge_ops_per_byte: float
    pcie_ridge_ops_per_byte: float


@dataclass(frozen=True)
class HardwareSpec:
    """Unified multi-resource hardware envelope for Roofline & bottleneck attribution."""

    gpu_name: str
    device_index: int
    compute_capability: tuple[int, int]
    sm_count: int
    sm_clock_mhz: float           # Reference sustained/boost SM clock used for TFLOPS ceilings
    max_sm_clock_mhz: float
    vram_gib: float
    dram_bw_gbs: float            # GPU HBM/GDDR peak bandwidth (GB/s)
    l2_cache_mib: float
    l2_bw_gbs: float              # Estimated sustained L2 bandwidth (GB/s)
    smem_bw_gbs: float            # Aggregate shared memory bandwidth (GB/s)
    pcie_gen: int
    pcie_lanes: int
    pcie_raw_gbs: float           # Theoretical unidirectional PCIe bandwidth (GB/s)
    pcie_eff_gbs: float           # Effective DMA/UVA unidirectional PCIe payload bandwidth (GB/s)
    power_limit_w: float
    max_warps_per_sm: int
    warp_schedulers_per_sm: int
    max_issue_inst_per_sm_cycle: float
    cpu_model: str
    cpu_physical_cores: int
    host_ram_gib: float
    host_ddr_bw_gbs: float        # Effective multi-core AVX2/DDR host bandwidth (GB/s)
    precision_ceilings: dict[str, PrecisionCeiling] = field(default_factory=dict)

    def has_2x_fp16_tc(self) -> bool:
        c_f16 = self.precision_ceilings.get("tc_fp16_f16")
        c_bf16 = self.precision_ceilings.get("tc_bf16_f32")
        return bool(c_f16 and c_bf16 and c_f16.peak_tops > 1.5 * c_bf16.peak_tops)

    def has_2x_fp8_f16_tc(self) -> bool:
        c_f8_16 = self.precision_ceilings.get("tc_fp8_f16")
        c_f8_32 = self.precision_ceilings.get("tc_fp8_f32")
        return bool(c_f8_16 and c_f8_32 and c_f8_16.peak_tops > 1.5 * c_f8_32.peak_tops)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compute_capability"] = list(self.compute_capability)
        return d

    def format_summary_table(self) -> str:
        lines = [
            f"### Hardware Multi-Resource Ceiling: {self.gpu_name} (SM{self.compute_capability[0]}{self.compute_capability[1]}, {self.sm_count} SMs @ {self.sm_clock_mhz:.0f} MHz)",
            "",
            f"- **GPU Memory**: {self.vram_gib:.1f} GiB | DRAM Peak `{self.dram_bw_gbs:.1f} GB/s` | L2 `{self.l2_cache_mib:.0f} MiB` (~`{self.l2_bw_gbs:.0f} GB/s`) | SMEM ~`{self.smem_bw_gbs:.0f} GB/s`",
            f"- **PCIe Link**: Gen{self.pcie_gen} x{self.pcie_lanes} | Raw `{self.pcie_raw_gbs:.1f} GB/s` | Effective `{self.pcie_eff_gbs:.1f} GB/s` | Power Cap `{self.power_limit_w:.0f} W`",
            f"- **Warp Scheduler**: `{self.warp_schedulers_per_sm}` schedulers/SM (`{self.max_warps_per_sm}` max warps/SM, `{self.max_issue_inst_per_sm_cycle:.0f}` warp-inst/SM/cyc)",
            f"- **Host CPU/RAM**: {self.cpu_model} (`{self.cpu_physical_cores}` cores, `{self.host_ram_gib:.0f} GiB` RAM, ~`{self.host_ddr_bw_gbs:.0f} GB/s` effective DDR/AVX2)",
            "",
            "| Resource / Precision Path | Pipe | Peak (TFLOPS / TOPS) | DRAM Ridge (ops/B) | L2 Ridge (ops/B) | PCIe Ridge (ops/B) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        order = [
            "tc_sp_int4_i32",
            "tc_int4_i32",
            "tc_sp_int8_i32",
            "tc_fp8_f16",
            "tc_int8_i32",
            "tc_fp16_f16",
            "tc_fp8_f32",
            "tc_bf16_f32",
            "tc_fp16_f32",
            "tc_tf32_f32",
            "cuda_fp32_fma",
            "cuda_fp16x2",
            "cuda_int32_alu",
            "cuda_sfu_xu",
        ]
        for key in order:
            c = self.precision_ceilings.get(key)
            if c is None or c.peak_tops <= 0.0:
                continue
            lines.append(
                f"| `{c.name}` | {c.pipe} | {c.peak_tops:,.1f} | {c.dram_ridge_ops_per_byte:,.1f} | "
                f"{c.l2_ridge_ops_per_byte:,.1f} | {c.pcie_ridge_ops_per_byte:,.0f} |"
            )
        return "\n".join(lines)


def _query_nvidia_smi_fields(device_index: int) -> dict[str, str]:
    fields = [
        "name",
        "memory.total",
        "compute_cap",
        "pcie.link.gen.max",
        "pcie.link.width.max",
        "clocks.max.sm",
        "clocks.max.mem",
        "power.limit",
    ]
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"-i={device_index}",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        vals = [v.strip() for v in out.splitlines()[0].split(",")]
        return dict(zip(fields, vals))
    except Exception:
        return {}


def _detect_cpu_info() -> tuple[str, int, float, float]:
    model = "Unknown CPU"
    phys_cores = os.cpu_count() or 16
    ram_gib = 64.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        ram_gib = round((pages * psize) / (1024.0**3), 1)
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            txt = f.read()
        for ln in txt.splitlines():
            if ln.startswith("model name") and ":" in ln:
                model = ln.split(":", 1)[1].strip()
                break
        core_ids = set()
        phys_id = "0"
        for ln in txt.splitlines():
            if ln.startswith("physical id"):
                phys_id = ln.split(":", 1)[1].strip()
            elif ln.startswith("core id"):
                core_ids.add((phys_id, ln.split(":", 1)[1].strip()))
        if core_ids:
            phys_cores = len(core_ids)
    except Exception:
        pass
    # Heuristic effective AVX2 MoE DDR bandwidth (can be overridden by caller or calibration)
    if "5995WX" in model or "5975WX" in model or "EPYC" in model or phys_cores >= 48:
        ddr_bw = 135.0
    elif phys_cores >= 24:
        ddr_bw = 90.0
    else:
        ddr_bw = 50.0
    return model, phys_cores, ram_gib, ddr_bw


def _build_precision_ceilings(
    cc: tuple[int, int],
    sm_count: int,
    sm_clock_ghz: float,
    dram_bw_gbs: float,
    l2_bw_gbs: float,
    pcie_eff_gbs: float,
) -> tuple[dict[str, PrecisionCeiling], dict[str, float]]:
    arch = _ARCH_OPS_PER_SM_CYCLE.get(cc)
    if arch is None:
        # Closest major-architecture fallback
        if cc >= (12, 0):
            arch = _ARCH_OPS_PER_SM_CYCLE[(12, 0)]
        elif cc >= (9, 0):
            arch = _ARCH_OPS_PER_SM_CYCLE[(9, 0)]
        elif cc >= (8, 9):
            arch = _ARCH_OPS_PER_SM_CYCLE[(8, 9)]
        elif cc >= (8, 6):
            arch = _ARCH_OPS_PER_SM_CYCLE[(8, 6)]
        else:
            arch = _ARCH_OPS_PER_SM_CYCLE[(8, 0)]

    ceilings: dict[str, PrecisionCeiling] = {}
    for key, ops_per_sm_cyc in arch.items():
        if not (key.startswith("tc_") or key.startswith("cuda_")):
            continue
        pipe = "tensor_core" if key.startswith("tc_") else "cuda_core"
        # ops/cycle * SMs * GHz * 1e9 / 1e12 = TFLOPS/TOPS
        peak_tops = (ops_per_sm_cyc * sm_count * sm_clock_ghz) / 1000.0
        dram_ridge = (peak_tops * 1000.0) / max(dram_bw_gbs, 1.0) if peak_tops > 0 else 0.0
        l2_ridge = (peak_tops * 1000.0) / max(l2_bw_gbs, 1.0) if peak_tops > 0 else 0.0
        pcie_ridge = (peak_tops * 1000.0) / max(pcie_eff_gbs, 1.0) if peak_tops > 0 else 0.0
        ceilings[key] = PrecisionCeiling(
            name=key,
            pipe=pipe,
            peak_tops=round(peak_tops, 2),
            dram_ridge_ops_per_byte=round(dram_ridge, 2),
            l2_ridge_ops_per_byte=round(l2_ridge, 2),
            pcie_ridge_ops_per_byte=round(pcie_ridge, 1),
        )
    return ceilings, arch


def detect_hardware_spec(
    device_index: int = 0,
    *,
    sustained_sm_clock_mhz: float | None = None,
    host_ddr_bw_gbs: float | None = None,
) -> HardwareSpec:
    """Detect GPU, PCIe, and Host CPU/RAM capabilities and compute multi-resource ceilings."""
    smi = _query_nvidia_smi_fields(device_index)
    cpu_model, phys_cores, ram_gib, est_ddr = _detect_cpu_info()

    gpu_name = smi.get("name", "NVIDIA GeForce RTX 4090")
    vram_gib = round(float(smi["memory.total"]) / 1024.0, 2) if "memory.total" in smi else 24.0
    if "compute_cap" in smi and "." in smi["compute_cap"]:
        maj, minr = (int(x) for x in smi["compute_cap"].split(".", 1))
        cc = (maj, minr)
    else:
        cc = (8, 9)
    pcie_gen = int(float(smi.get("pcie.link.gen.max", "4") or 4))
    pcie_lanes = int(float(smi.get("pcie.link.width.max", "16") or 16))
    max_sm_mhz = float(smi.get("clocks.max.sm", "2520") or 2520.0)
    power_limit_w = float(smi.get("power.limit", "450") or 450.0)

    sm_count = 128
    l2_mib = 72.0
    dram_bw_gbs = 1008.0
    ref_sm_mhz = sustained_sm_clock_mhz

    try:
        import torch

        if torch.cuda.is_available():
            # Respect CUDA_VISIBLE_DEVICES mapping when querying torch device 0 vs explicit idx
            t_idx = device_index if device_index < torch.cuda.device_count() else 0
            props = torch.cuda.get_device_properties(t_idx)
            gpu_name = props.name
            cc = (int(props.major), int(props.minor))
            sm_count = int(props.multi_processor_count)
            vram_gib = round(props.total_memory / (1024.0**3), 2)
            l2_mib = round(getattr(props, "L2_cache_size", 72 * 1024 * 1024) / (1024.0**2), 1)
            # Query exact CUDA runtime memory bus width & clock if available via cudart / nvidia-smi
            if "RTX 4090" in gpu_name:
                dram_bw_gbs = 1008.0
                if ref_sm_mhz is None:
                    ref_sm_mhz = 2520.0  # Official boost clock (typical live boost 2700-2760 MHz)
            elif "RTX 5090" in gpu_name:
                dram_bw_gbs = 1792.0
                if ref_sm_mhz is None:
                    ref_sm_mhz = 2407.0
            elif "H100" in gpu_name and "SXM" in gpu_name:
                dram_bw_gbs = 3350.0
            elif "H100" in gpu_name:
                dram_bw_gbs = 2000.0
            elif "A100" in gpu_name:
                dram_bw_gbs = 2039.0
            elif "RTX 3090" in gpu_name:
                dram_bw_gbs = 936.2
            elif "L40S" in gpu_name or "L40" in gpu_name:
                dram_bw_gbs = 864.0
    except Exception:
        pass

    if ref_sm_mhz is None:
        # Use conservative boost clock (~85% of max_sm_mhz when nvidia-smi reports max OC bin 3105 MHz)
        ref_sm_mhz = min(max_sm_mhz, 2520.0) if "4090" in gpu_name else max_sm_mhz * 0.90

    sm_clock_ghz = ref_sm_mhz / 1000.0
    pcie_raw_gbs = round(_PCIE_GBS_PER_LANE_RAW.get(pcie_gen, 1.969) * pcie_lanes, 2)
    pcie_eff_gbs = round(pcie_raw_gbs * _PCIE_EFFECTIVE_EFFICIENCY, 2)

    arch_prelim = _ARCH_OPS_PER_SM_CYCLE.get(cc, _ARCH_OPS_PER_SM_CYCLE[(8, 9)])
    l2_bw_gbs = round(arch_prelim["l2_bytes_per_cycle_est"] * sm_clock_ghz, 1)
    # Shared memory: 128 B/cycle/SM (32 banks x 4B)
    smem_bw_gbs = round(128.0 * sm_count * sm_clock_ghz, 1)

    ceilings, arch = _build_precision_ceilings(
        cc=cc,
        sm_count=sm_count,
        sm_clock_ghz=sm_clock_ghz,
        dram_bw_gbs=dram_bw_gbs,
        l2_bw_gbs=l2_bw_gbs,
        pcie_eff_gbs=pcie_eff_gbs,
    )

    return HardwareSpec(
        gpu_name=gpu_name,
        device_index=device_index,
        compute_capability=cc,
        sm_count=sm_count,
        sm_clock_mhz=round(ref_sm_mhz, 1),
        max_sm_clock_mhz=round(max_sm_mhz, 1),
        vram_gib=vram_gib,
        dram_bw_gbs=dram_bw_gbs,
        l2_cache_mib=l2_mib,
        l2_bw_gbs=l2_bw_gbs,
        smem_bw_gbs=smem_bw_gbs,
        pcie_gen=pcie_gen,
        pcie_lanes=pcie_lanes,
        pcie_raw_gbs=pcie_raw_gbs,
        pcie_eff_gbs=pcie_eff_gbs,
        power_limit_w=power_limit_w,
        max_warps_per_sm=int(arch["max_warps_per_sm"]),
        warp_schedulers_per_sm=int(arch["warp_schedulers_per_sm"]),
        max_issue_inst_per_sm_cycle=float(arch["warp_schedulers_per_sm"]),
        cpu_model=cpu_model,
        cpu_physical_cores=phys_cores,
        host_ram_gib=ram_gib,
        host_ddr_bw_gbs=float(host_ddr_bw_gbs if host_ddr_bw_gbs is not None else est_ddr),
        precision_ceilings=ceilings,
    )
