"""Lightweight non-blocking CUDA Event profiler for MiniMax-H3 DiT per-layer breakdown.

Activated only when ZIPH3_PROFILE=1. Records CUDA events on Rank 0 during step 1
(steady state) across all 50 DiT blocks, synchronizing ONCE at the end of step 1.
"""
from __future__ import annotations

import json
import os
import torch


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ZipH3Profiler:
    def __init__(self) -> None:
        self.enabled = os.environ.get("ZIPH3_PROFILE", "0") == "1"
        self.target_step = int(os.environ.get("ZIPH3_PROFILE_STEP", "1"))
        self.out_path = os.environ.get(
            "ZIPH3_PROFILE_OUT",
            os.path.join(_REPO_ROOT, "results", "p6_profile_breakdown.json"),
        )
        self.active = False
        self.dumped = False
        self.step_start_ev = None
        self.step_end_ev = None
        self.blocks: list[dict] = []
        self._cur: dict | None = None

    def _is_rank0(self) -> bool:
        try:
            if torch.distributed.is_initialized():
                return torch.distributed.get_rank() == 0
        except Exception:
            pass
        return os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) == "0"

    def begin_step(self, step_idx: int) -> None:
        if not self.enabled or self.dumped or not self._is_rank0():
            self.active = False
            return
        if step_idx == self.target_step:
            self.active = True
            self.blocks = []
            self._cur = None
            self.step_start_ev = torch.cuda.Event(enable_timing=True)
            self.step_start_ev.record()
        else:
            self.active = False

    def end_step(self, step_idx: int) -> None:
        if not self.active:
            return
        self.step_end_ev = torch.cuda.Event(enable_timing=True)
        self.step_end_ev.record()
        self.active = False
        self.dumped = True
        self._finalize_and_dump()

    def begin_block(self, idx: int) -> None:
        if not self.active:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._cur = {"idx": idx, "ev": {"block_s": ev}}
        self.blocks.append(self._cur)

    def end_block(self) -> None:
        if not self.active or self._cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._cur["ev"]["block_e"] = ev
        self._cur = None

    def mark(self, name: str) -> None:
        if not self.active or self._cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._cur["ev"][name] = ev

    def _finalize_and_dump(self) -> None:
        torch.cuda.synchronize()
        step_ms = self.step_start_ev.elapsed_time(self.step_end_ev)

        def dt(evs: dict, a: str, b: str) -> float:
            if a in evs and b in evs:
                return float(evs[a].elapsed_time(evs[b]))
            return 0.0

        rows = []
        for i, blk in enumerate(self.blocks):
            e = blk["ev"]
            gap = float(self.blocks[i - 1]["ev"]["block_e"].elapsed_time(e["block_s"])) if i > 0 else 0.0
            row = {
                "idx": blk["idx"],
                "block_total": dt(e, "block_s", "block_e"),
                "inter_block_gap": gap,
                "norm1_mod": dt(e, "block_s", "gemm_qkv_s"),
                "gemm_qkv": dt(e, "gemm_qkv_s", "gemm_qkv_e"),
                "qknorm_rope": dt(e, "gemm_qkv_e", "ring_attn_s"),
                "ring_attn_total": dt(e, "ring_attn_s", "ring_attn_e"),
                "attn_layout_in": dt(e, "ring_attn_s", "attn_quant_q_s"),
                "attn_quant_q": dt(e, "attn_quant_q_s", "attn_gsk_s"),
                "attn_gsk": dt(e, "attn_gsk_s", "attn_quant_kv_s"),
                "attn_quant_kv": dt(e, "attn_quant_kv_s", "attn_pack_s"),
                "attn_pack_buf0": dt(e, "attn_pack_s", "attn_hop0_s"),
                "attn_v3_hop0": dt(e, "attn_hop0_s", "attn_hop0_e"),
                "attn_merge0": dt(e, "attn_hop0_e", "attn_shm_wait_s"),
                "attn_shm_wait": dt(e, "attn_shm_wait_s", "attn_hop1_s"),
                "attn_v3_hop1": dt(e, "attn_hop1_s", "attn_hop1_e"),
                "attn_merge1_out": dt(e, "attn_hop1_e", "ring_attn_e"),
                "post_attn_misc": dt(e, "ring_attn_e", "gemm_out_s"),
                "gemm_out": dt(e, "gemm_out_s", "gemm_out_e"),
                "gate1_norm2_mod": dt(e, "gemm_out_e", "gemm_fc1_s"),
                "gemm_fc1": dt(e, "gemm_fc1_s", "gemm_fc1_e"),
                "mlp_silu_mul": dt(e, "gemm_fc1_e", "gemm_fc2_s"),
                "gemm_fc2": dt(e, "gemm_fc2_s", "gemm_fc2_e"),
                "gate2_res": dt(e, "gemm_fc2_e", "block_e"),
            }
            row["gemm_4_total"] = row["gemm_qkv"] + row["gemm_out"] + row["gemm_fc1"] + row["gemm_fc2"]
            row["attn_compute_2hops"] = row["attn_v3_hop0"] + row["attn_v3_hop1"]
            row["attn_overhead_non_mma"] = row["ring_attn_total"] - row["attn_compute_2hops"] - row["attn_shm_wait"]
            row["non_core_total"] = (
                row["norm1_mod"] + row["qknorm_rope"] + row["post_attn_misc"]
                + row["gate1_norm2_mod"] + row["mlp_silu_mul"] + row["gate2_res"]
            )
            rows.append(row)

        def avg_slice(sl):
            if not sl:
                return {}
            keys = [k for k in sl[0].keys() if k != "idx"]
            return {k: round(sum(r[k] for r in sl) / len(sl), 3) for k in keys}

        summary = {
            "step_idx": self.target_step,
            "step_total_ms": round(step_ms, 2),
            "num_blocks": len(rows),
            "all_50_avg_ms": avg_slice(rows),
            "resident_0_15_avg_ms": avg_slice(rows[:16]),
            "offloaded_16_49_avg_ms": avg_slice(rows[16:]),
            "per_block_ms": rows,
        }
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        with open(self.out_path, "w") as f:
            json.dump(summary, f, indent=2)

        a = summary["all_50_avg_ms"]
        r0 = summary["resident_0_15_avg_ms"]
        r1 = summary["offloaded_16_49_avg_ms"]
        tot = a["block_total"] + a["inter_block_gap"]
        print(f"\n[ziph3-prof] === P6 Step {self.target_step} Exact CUDA-Event Breakdown (step={step_ms:.1f} ms, {len(rows)} blocks, avg_layer={tot:.2f} ms) ===", flush=True)
        for k in [
            "gemm_4_total", "gemm_qkv", "gemm_out", "gemm_fc1", "gemm_fc2",
            "attn_compute_2hops", "attn_v3_hop0", "attn_v3_hop1",
            "attn_overhead_non_mma", "attn_layout_in", "attn_quant_q", "attn_gsk", "attn_quant_kv", "attn_pack_buf0", "attn_merge0", "attn_merge1_out",
            "attn_shm_wait",
            "non_core_total", "norm1_mod", "qknorm_rope", "gate1_norm2_mod", "mlp_silu_mul", "gate2_res",
            "inter_block_gap", "block_total",
        ]:
            pct = 100.0 * a[k] / max(1e-6, tot)
            print(f"[ziph3-prof]   {k:24s}: {a[k]:6.3f} ms ({pct:5.1f}%) | res0-15={r0.get(k,0):6.3f} | off16-49={r1.get(k,0):6.3f}", flush=True)
        print(f"[ziph3-prof] Dumped full JSON to {self.out_path}\n", flush=True)


PROF = ZipH3Profiler()
