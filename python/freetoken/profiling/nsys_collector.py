"""Nsight Systems (`nsys`) Multi-Stream Timeline, Overlap, PCIe & Bubble Analyzer.

Captures CUDA kernel launches (including CUDA Graph nodes via `--cuda-graph-trace=node`),
CUDA memcpy H2D/D2H/D2D transfers, CUDA API sync stalls, and NVTX ranges, then queries
the exported SQLite database to compute exact interval unions:
  - GPU active time vs. GPU idle/bubble time (CPU-MoE wait, host sync, Python gaps)
  - Multi-stream overlap (Compute || Copy Engine, Compute || UVA Copy stream)
  - Copy Engine PCIe H2D / D2H volume and effective GB/s
  - Micro-kernel (< 8 us) launch overhead & CUDA Graph vs. eager coverage
  - Per-subsystem time breakdown and Top-N hotspot kernels
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .ncu_collector import classify_kernel_subsystem, short_kernel_name


@dataclass
class KernelTimelineEntry:
    """Aggregated timeline entry for one CUDA kernel (including CUDA Graph nodes)."""

    kernel_name: str
    short_name: str
    subsystem: str
    instances: int
    total_us: float
    avg_us: float
    min_us: float
    max_us: float
    share_of_gpu_kern_pct: float
    graph_instances: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TimelineSummary:
    """End-to-end multi-stream GPU timeline accounting over a profiled window."""

    window_wall_us: float
    gpu_kernel_sum_us: float
    gpu_kernel_union_us: float
    gpu_memcpy_union_us: float
    gpu_active_union_us: float
    gpu_idle_bubble_us: float
    gpu_idle_bubble_pct: float
    compute_copy_overlap_us: float
    multi_stream_kernel_overlap_us: float

    # PCIe Copy Engine transfers
    h2d_bytes: int
    h2d_us: float
    h2d_eff_gbs: float
    d2h_bytes: int
    d2h_us: float
    d2h_eff_gbs: float
    d2d_bytes: int
    d2d_us: float

    # Launch / Graph / Sync overhead
    total_kernel_launches: int
    graph_kernel_launches: int
    micro_kernel_launches: int      # kernels with duration < 8 us
    micro_kernel_share_pct: float
    avg_kernel_us: float
    host_sync_api_us: float         # cudaStreamSynchronize / cudaDeviceSynchronize / cudaEventSynchronize
    host_sync_calls: int
    stream_count: int

    subsystem_us: dict[str, float] = field(default_factory=dict)
    subsystem_pct: dict[str, float] = field(default_factory=dict)
    top_kernels: list[KernelTimelineEntry] = field(default_factory=list)
    nvtx_ranges_us: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top_kernels"] = [k.to_dict() for k in self.top_kernels]
        return d


def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge half-open `[start, end)` integer timestamp intervals in O(N log N)."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    valid.sort()
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def interval_union_ns(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))


def interval_intersection_ns(
    a: Sequence[tuple[int, int]],
    b: Sequence[tuple[int, int]],
) -> int:
    """Compute exact total overlap in nanoseconds between two sets of intervals."""
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i = j = 0
    total = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def find_nsys_binary() -> str:
    """Prefer the newest CUDA toolkit `nsys` binary."""
    for cand in (
        "/usr/local/cuda-13.2/bin/nsys",
        "/usr/local/cuda-13/bin/nsys",
        "/usr/local/cuda/bin/nsys",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("nsys")
    if found:
        return found
    raise FileNotFoundError("Nsight Systems (`nsys`) binary not found on PATH or /usr/local/cuda*/bin")


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def parse_nsys_sqlite(
    sqlite_path: str | Path,
    *,
    nvtx_filter: str | None = None,
    top_n: int = 25,
) -> TimelineSummary:
    """Parse an `nsys` SQLite export into a multi-stream `TimelineSummary`."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        strings: dict[int, str] = {}
        if _table_exists(conn, "StringIds"):
            for sid, val in conn.execute("SELECT id, value FROM StringIds"):
                strings[int(sid)] = str(val)

        # Optional NVTX window restriction
        win_lo: int | None = None
        win_hi: int | None = None
        nvtx_ranges_us: dict[str, float] = {}
        if _table_exists(conn, "NVTX_EVENTS"):
            cols = _table_columns(conn, "NVTX_EVENTS")
            text_col = "text" if "text" in cols else None
            tid_col = "textId" if "textId" in cols else None
            if "start" in cols and "end" in cols:
                sel = f"start, end, {text_col or 'NULL'}, {tid_col or 'NULL'}"
                for st, en, txt, tid in conn.execute(f"SELECT {sel} FROM NVTX_EVENTS WHERE end > start"):
                    label = txt if txt else (strings.get(int(tid), "") if tid is not None else "")
                    if not label:
                        continue
                    nvtx_ranges_us[label] = nvtx_ranges_us.get(label, 0.0) + (int(en) - int(st)) / 1000.0
                    if nvtx_filter and nvtx_filter in label:
                        win_lo = int(st) if win_lo is None else min(win_lo, int(st))
                        win_hi = int(en) if win_hi is None else max(win_hi, int(en))

        # Kernels
        kern_intervals: list[tuple[int, int]] = []
        kern_by_name: dict[str, dict[str, Any]] = {}
        subsystem_ns: dict[str, int] = {}
        streams_seen: set[int] = set()
        total_launches = 0
        graph_launches = 0
        micro_launches = 0
        kern_sum_ns = 0

        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
            kcols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = "demangledName" if "demangledName" in kcols else "shortName"
            has_graph = "graphNodeId" in kcols
            has_stream = "streamId" in kcols
            q = (
                f"SELECT start, end, {name_col}, "
                f"{'graphNodeId' if has_graph else '0'}, "
                f"{'streamId' if has_stream else '0'} "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > start"
            )
            for st, en, nid, gid, sid in conn.execute(q):
                s_i, e_i = int(st), int(en)
                if win_lo is not None and win_hi is not None and (e_i <= win_lo or s_i >= win_hi):
                    continue
                if win_lo is not None:
                    s_i = max(s_i, win_lo)
                if win_hi is not None:
                    e_i = min(e_i, win_hi)
                dur = e_i - s_i
                if dur <= 0:
                    continue
                kname = strings.get(int(nid), f"kernel_{nid}")
                sub = classify_kernel_subsystem(kname)
                kern_intervals.append((s_i, e_i))
                streams_seen.add(int(sid))
                total_launches += 1
                kern_sum_ns += dur
                if dur < 8000:
                    micro_launches += 1
                is_graph = bool(gid and int(gid) != 0)
                if is_graph:
                    graph_launches += 1
                subsystem_ns[sub] = subsystem_ns.get(sub, 0) + dur
                rec = kern_by_name.get(kname)
                if rec is None:
                    kern_by_name[kname] = {
                        "subsystem": sub,
                        "instances": 1,
                        "total_ns": dur,
                        "min_ns": dur,
                        "max_ns": dur,
                        "graph_instances": 1 if is_graph else 0,
                    }
                else:
                    rec["instances"] += 1
                    rec["total_ns"] += dur
                    if dur < rec["min_ns"]:
                        rec["min_ns"] = dur
                    if dur > rec["max_ns"]:
                        rec["max_ns"] = dur
                    if is_graph:
                        rec["graph_instances"] += 1

        # Memcpy (Copy Engine H2D / D2H / D2D)
        # CUPTI_ACTIVITY_MEMCPY_KIND: 1=HtoD, 2=DtoH, 8=DtoD (and 10=PtoP)
        copy_intervals: list[tuple[int, int]] = []
        h2d_bytes = h2d_ns = 0
        d2h_bytes = d2h_ns = 0
        d2d_bytes = d2d_ns = 0
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            mcols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
            if {"start", "end", "bytes", "copyKind"}.issubset(mcols):
                for st, en, nbytes, kind in conn.execute(
                    "SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > start"
                ):
                    s_i, e_i = int(st), int(en)
                    if win_lo is not None and win_hi is not None and (e_i <= win_lo or s_i >= win_hi):
                        continue
                    dur = e_i - s_i
                    nb = int(nbytes or 0)
                    copy_intervals.append((s_i, e_i))
                    k_i = int(kind or 0)
                    if k_i == 1:
                        h2d_bytes += nb
                        h2d_ns += dur
                    elif k_i == 2:
                        d2h_bytes += nb
                        d2h_ns += dur
                    elif k_i in (8, 10):
                        d2d_bytes += nb
                        d2d_ns += dur

        # Host CUDA Sync API stalls
        host_sync_ns = 0
        host_sync_calls = 0
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            rcols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
            if {"start", "end", "nameId"}.issubset(rcols):
                for st, en, nid in conn.execute(
                    "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE end > start"
                ):
                    s_i, e_i = int(st), int(en)
                    if win_lo is not None and win_hi is not None and (e_i <= win_lo or s_i >= win_hi):
                        continue
                    aname = strings.get(int(nid), "")
                    if "Synchronize" in aname:
                        host_sync_ns += e_i - s_i
                        host_sync_calls += 1
    finally:
        conn.close()

    all_gpu = kern_intervals + copy_intervals
    if win_lo is not None and win_hi is not None and win_hi > win_lo:
        wall_ns = win_hi - win_lo
    elif all_gpu:
        wall_ns = max(e for _, e in all_gpu) - min(s for s, _ in all_gpu)
    else:
        wall_ns = 0

    kern_union_ns = interval_union_ns(kern_intervals)
    copy_union_ns = interval_union_ns(copy_intervals)
    active_union_ns = interval_union_ns(all_gpu)
    bubble_ns = max(0, wall_ns - active_union_ns)
    comp_copy_ov_ns = interval_intersection_ns(kern_intervals, copy_intervals)
    multi_kern_ov_ns = max(0, kern_sum_ns - kern_union_ns)

    denom_kern = max(kern_sum_ns, 1)
    sub_us = {k: round(v / 1000.0, 2) for k, v in sorted(subsystem_ns.items(), key=lambda kv: kv[1], reverse=True)}
    sub_pct = {k: round(100.0 * v / denom_kern, 2) for k, v in sorted(subsystem_ns.items(), key=lambda kv: kv[1], reverse=True)}

    top_kernels: list[KernelTimelineEntry] = []
    for kname, r in sorted(kern_by_name.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)[:top_n]:
        n = r["instances"]
        top_kernels.append(
            KernelTimelineEntry(
                kernel_name=kname,
                short_name=short_kernel_name(kname),
                subsystem=r["subsystem"],
                instances=n,
                total_us=round(r["total_ns"] / 1000.0, 2),
                avg_us=round((r["total_ns"] / max(n, 1)) / 1000.0, 2),
                min_us=round(r["min_ns"] / 1000.0, 2),
                max_us=round(r["max_ns"] / 1000.0, 2),
                share_of_gpu_kern_pct=round(100.0 * r["total_ns"] / denom_kern, 2),
                graph_instances=r["graph_instances"],
            )
        )

    return TimelineSummary(
        window_wall_us=round(wall_ns / 1000.0, 2),
        gpu_kernel_sum_us=round(kern_sum_ns / 1000.0, 2),
        gpu_kernel_union_us=round(kern_union_ns / 1000.0, 2),
        gpu_memcpy_union_us=round(copy_union_ns / 1000.0, 2),
        gpu_active_union_us=round(active_union_ns / 1000.0, 2),
        gpu_idle_bubble_us=round(bubble_ns / 1000.0, 2),
        gpu_idle_bubble_pct=round(100.0 * bubble_ns / max(wall_ns, 1), 2),
        compute_copy_overlap_us=round(comp_copy_ov_ns / 1000.0, 2),
        multi_stream_kernel_overlap_us=round(multi_kern_ov_ns / 1000.0, 2),
        h2d_bytes=h2d_bytes,
        h2d_us=round(h2d_ns / 1000.0, 2),
        h2d_eff_gbs=round(h2d_bytes / max(h2d_ns, 1), 2) if h2d_ns > 0 else 0.0,
        d2h_bytes=d2h_bytes,
        d2h_us=round(d2h_ns / 1000.0, 2),
        d2h_eff_gbs=round(d2h_bytes / max(d2h_ns, 1), 2) if d2h_ns > 0 else 0.0,
        d2d_bytes=d2d_bytes,
        d2d_us=round(d2d_ns / 1000.0, 2),
        total_kernel_launches=total_launches,
        graph_kernel_launches=graph_launches,
        micro_kernel_launches=micro_launches,
        micro_kernel_share_pct=round(100.0 * micro_launches / max(total_launches, 1), 2),
        avg_kernel_us=round((kern_sum_ns / max(total_launches, 1)) / 1000.0, 2),
        host_sync_api_us=round(host_sync_ns / 1000.0, 2),
        host_sync_calls=host_sync_calls,
        stream_count=len(streams_seen),
        subsystem_us=sub_us,
        subsystem_pct=sub_pct,
        top_kernels=top_kernels,
        nvtx_ranges_us={k: round(v, 2) for k, v in sorted(nvtx_ranges_us.items(), key=lambda kv: kv[1], reverse=True)[:20]},
    )


def run_nsys_profile(
    command: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    capture_cuda_profiler_api: bool = False,
    nvtx_filter: str | None = None,
    keep_report_prefix: Path | None = None,
    timeout_s: float = 600.0,
) -> TimelineSummary:
    """Capture an Nsight Systems trace (`--cuda-graph-trace=node`), export SQLite, and parse it."""
    nsys_bin = find_nsys_binary()
    tmp_ctx = None
    if keep_report_prefix is not None:
        prefix = Path(keep_report_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="zipinfer_nsys_")
        prefix = Path(tmp_ctx.name) / "trace"

    try:
        cmd = [
            nsys_bin,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--cuda-graph-trace=node",
            "--force-overwrite=true",
            "-o",
            str(prefix),
        ]
        if capture_cuda_profiler_api:
            cmd.extend(["--capture-range=cudaProfilerApi", "--capture-range-end=stop"])
        cmd.extend(command)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        rep = prefix.with_suffix(".nsys-rep")
        if proc.returncode != 0 or not rep.is_file():
            raise RuntimeError(
                f"nsys profile failed rc={proc.returncode}:\n{(proc.stdout + proc.stderr)[-3000:]}"
            )
        sqlite_path = prefix.with_suffix(".sqlite")
        exp = subprocess.run(
            [nsys_bin, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_path), str(rep)],
            capture_output=True,
            text=True,
            timeout=180.0,
        )
        if exp.returncode != 0 or not sqlite_path.is_file():
            raise RuntimeError(f"nsys export failed rc={exp.returncode}:\n{(exp.stdout + exp.stderr)[-2000:]}")
        return parse_nsys_sqlite(sqlite_path, nvtx_filter=nvtx_filter)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
