"""Native Single-GPU CUDA 13.2 Green Context Prefill-Decode Co-Execution Engine for FreeToken-Zip.

Architecture (Single-Copy OS-ZipFloat + SM-Rebalanced Green Context PD):
  1. Hardware SM Partitioning: Uses CUDA 13.2 Driver API (`cuDevSmResourceSplitByCount` +
     `cuGreenCtxCreate`) via `ZipMPGreenPD` to carve one RTX 4090 (128 SMs) into two
     hardware-isolated execution domains:
       - Prefill Lane (`S_P` SMs, e.g., 96 / 80 / 64): runs compute-dense `ZipMP`
         (INT8 + 2x Pairwise-2:4 SpINT4 + In-Register BF16 Outlier) directly over
         compressed `OS-ZipFloat` weights.
       - Decode Lane  (`S_D` SMs, e.g., 32 / 48 / 64): runs bandwidth-amplified `ZipInfer`
         register-fused `OS-ZipFloat` GEMV / MoE directly over the EXACT SAME single-copy
         compressed weights in VRAM (ZERO duplicate weight storage!).
  2. Disjoint Runtime Isolation:
       - Disjoint request KV page-table rows & GDN linear-state slots (`slot 0` Prefill,
         `slot 1` Decode).
       - Dedicated FlashInfer Decode workspace (eliminates workspace aliasing with Prefill).
       - `GreenPDMoeStager`: dedicated 2-layer compressed `ZipFloat` staging ring fed by an
         async H2D stream for MoE Prefill, leaving the Decode Lane's GPU MoE slot cache
         100% untouched (ZERO slot invalidation or stomping!).
  3. Event-Driven Dual-Stream Scheduling:
       - Launches Prefill layer-by-layer on `pd.prefill_stream` (`S_P` SMs) with shallow
         GPU lookahead (`lookahead=2`) while polling `decode_done_ev.query()` between layers
         to keep `pd.decode_stream` (`S_D` SMs) continuously advancing autoregressive Decode
         steps with ZERO head-of-line blocking!
"""
from __future__ import annotations

import math
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from freetoken.core import Batch, Req
from freetoken.kernel.zipmp import ZipMPGreenPD
from freetoken.models.blocks import embed_input_ids


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


class NVMLTelemetrySampler:
    """Background 40 Hz NVML GPU power / clock / thermal telemetry sampler."""

    def __init__(self, device_id: int = 0, interval_s: float = 0.025) -> None:
        self.device_id = device_id
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._nvml = None
        self._handle = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._t0 = time.perf_counter()
        try:
            import pynvml  # type: ignore[import-untyped]
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
        except Exception:
            self._nvml = None
            self._handle = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._nvml is not None and self._handle is not None:
            nv = self._nvml
            h = self._handle
            while not self._stop.is_set():
                try:
                    t_ms = (time.perf_counter() - self._t0) * 1000.0
                    pw = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                    sm_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                    mem_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
                    temp = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                    util = float(nv.nvmlDeviceGetUtilizationRates(h).gpu)
                    self.samples.append({
                        "t_ms": round(t_ms, 1),
                        "power_w": round(pw, 1),
                        "sm_clock_mhz": round(sm_clk, 1),
                        "mem_clock_mhz": round(mem_clk, 1),
                        "temp_c": round(temp, 1),
                        "gpu_util": round(util, 1),
                    })
                except Exception:
                    pass
                self._stop.wait(self.interval_s)
        else:
            while not self._stop.is_set():
                try:
                    t_ms = (time.perf_counter() - self._t0) * 1000.0
                    out = subprocess.check_output(
                        [
                            "nvidia-smi", f"--id={self.device_id}",
                            "--query-gpu=power.draw,clocks.current.sm,clocks.current.memory,temperature.gpu,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=0.5,
                    ).strip()
                    parts = [float(x.strip()) for x in out.split(",")]
                    self.samples.append({
                        "t_ms": round(t_ms, 1),
                        "power_w": round(parts[0], 1),
                        "sm_clock_mhz": round(parts[1], 1),
                        "mem_clock_mhz": round(parts[2], 1),
                        "temp_c": round(parts[3], 1),
                        "gpu_util": round(parts[4], 1),
                    })
                except Exception:
                    pass
                self._stop.wait(max(self.interval_s, 0.05))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None
        if not self.samples:
            return {"count": 0}
        pws = [s["power_w"] for s in self.samples]
        clks = [s["sm_clock_mhz"] for s in self.samples]
        temps = [s["temp_c"] for s in self.samples]
        utils = [s["gpu_util"] for s in self.samples]
        return {
            "count": len(self.samples),
            "avg_power_w": round(sum(pws) / len(pws), 1),
            "peak_power_w": round(max(pws), 1),
            "avg_sm_clock_mhz": round(sum(clks) / len(clks), 1),
            "min_sm_clock_mhz": round(min(clks), 1),
            "peak_temp_c": round(max(temps), 1),
            "avg_gpu_util": round(sum(utils) / len(utils), 1),
            # Downsample trace cleanly to <= 200 points for plotting
            "trace": self.samples[:: max(1, len(self.samples) // 200)],
        }


def isolate_flashinfer_decode_workspace(engine: Any) -> bool:
    """Give FlashInfer's decode wrapper its own disjoint float/int workspace buffers
    so concurrent Prefill & Decode on Green Context streams NEVER collide."""
    ab = getattr(engine, "attn_backend", None)
    if ab is None or not hasattr(ab, "decode_wrappers") or not hasattr(ab, "prefill_wrapper"):
        return False
    if getattr(ab, "_green_pd_isolated", False):
        return True
    try:
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        dev = engine.device
        dec_fws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=dev)
        # Preserve tensor-core / layout flags from existing decode_wrappers
        old_w = ab.decode_wrappers
        use_tc = bool(getattr(old_w, "_use_tensor_cores", False))
        new_w = BatchDecodeWithPagedKVCacheWrapper(dec_fws, "NHD", use_tensor_cores=use_tc)
        ab._green_pd_dec_float_ws = dec_fws
        ab.decode_wrappers = new_w
        ab._green_pd_isolated = True
        return True
    except Exception:
        return False


class GreenPDMoeStager:
    """Dedicated 2-layer compressed ZipFloat staging ring for MoE Prefill during Green PD.

    Leaves `OffloadMoeCache`'s GPU decode slot pool 100% untouched (ZERO slot invalidation!),
    allowing concurrent Decode on `S_D` SMs and Prefill on `S_P` SMs without stomping!
    """

    def __init__(self, cache: Any, device: torch.device, num_ring: int = 2) -> None:
        self.cache = cache
        self.device = device
        self.num_ring = num_ring
        # Read host compressed 2-blob banks from cache.bank_sources
        banks = cache.bank_sources
        self.gu_host: list[torch.Tensor] = banks["gate_up"]
        self.dn_host: list[torch.Tensor] = banks["down"]
        self.num_layers = len(self.gu_host)
        gu_shape = tuple(self.gu_host[0].shape)
        dn_shape = tuple(self.dn_host[0].shape)
        self.gu_ring = [torch.empty(gu_shape, dtype=self.gu_host[0].dtype, device=device) for _ in range(num_ring)]
        self.dn_ring = [torch.empty(dn_shape, dtype=self.dn_host[0].dtype, device=device) for _ in range(num_ring)]
        self.copy_stream = torch.cuda.Stream(device=device)
        self.ready_ev = [torch.cuda.Event() for _ in range(num_ring)]
        self.done_ev = [torch.cuda.Event() for _ in range(num_ring)]
        self._inited = [False] * num_ring
        self.nbytes = sum(t.numel() * t.element_size() for t in self.gu_ring + self.dn_ring)

    def prefetch(self, lid: int) -> None:
        if lid < 0 or lid >= self.num_layers:
            return
        slot = lid % self.num_ring
        with torch.cuda.stream(self.copy_stream):
            if self._inited[slot]:
                self.copy_stream.wait_event(self.done_ev[slot])
            self.gu_ring[slot].copy_(self.gu_host[lid], non_blocking=True)
            self.dn_ring[slot].copy_(self.dn_host[lid], non_blocking=True)
            self.ready_ev[slot].record(self.copy_stream)
            self._inited[slot] = True

    def acquire(self, lid: int, compute_stream: torch.cuda.Stream) -> tuple[torch.Tensor, torch.Tensor]:
        slot = lid % self.num_ring
        compute_stream.wait_event(self.ready_ev[slot])
        return (self.gu_ring[slot], self.dn_ring[slot])

    def release(self, lid: int, compute_stream: torch.cuda.Stream) -> None:
        slot = lid % self.num_ring
        self.done_ev[slot].record(compute_stream)

    def close(self) -> None:
        self.gu_ring.clear()
        self.dn_ring.clear()


@dataclass
class OnlinePDMetrics:
    mode: str
    sm_split: str
    prefill_sms: int
    decode_sms: int
    prefill_ctx: int
    decode_ctx: int
    num_prefills: int
    num_decode_tokens: int
    wall_time_ms: float
    ttft_ms_list: list[float] = field(default_factory=list)
    tpot_ms_list: list[float] = field(default_factory=list)
    decode_tokens: list[int] = field(default_factory=list)
    prefill_next_tokens: list[int] = field(default_factory=list)
    nvml: dict[str, Any] = field(default_factory=dict)

    def to_summary(self, slo_thresholds_ms: tuple[float, ...] = (25.0, 40.0, 60.0, 100.0)) -> dict[str, Any]:
        ttft_p50 = _percentile(self.ttft_ms_list, 50)
        ttft_p95 = _percentile(self.ttft_ms_list, 95)
        ttft_max = max(self.ttft_ms_list) if self.ttft_ms_list else 0.0
        tpot_p50 = _percentile(self.tpot_ms_list, 50)
        tpot_p90 = _percentile(self.tpot_ms_list, 90)
        tpot_p95 = _percentile(self.tpot_ms_list, 95)
        tpot_p99 = _percentile(self.tpot_ms_list, 99)
        tpot_max = max(self.tpot_ms_list) if self.tpot_ms_list else 0.0
        tpot_mean = (sum(self.tpot_ms_list) / len(self.tpot_ms_list)) if self.tpot_ms_list else 0.0
        slo = {
            f"tpot_le_{int(th)}ms": round(
                sum(1 for x in self.tpot_ms_list if x <= th) / max(1, len(self.tpot_ms_list)), 4
            )
            for th in slo_thresholds_ms
        }
        prefill_tok_s = (self.num_prefills * self.prefill_ctx) / max(1e-6, self.wall_time_ms / 1000.0)
        decode_tok_s = self.num_decode_tokens / max(1e-6, self.wall_time_ms / 1000.0)
        return {
            "mode": self.mode,
            "sm_split": self.sm_split,
            "prefill_sms": self.prefill_sms,
            "decode_sms": self.decode_sms,
            "prefill_ctx": self.prefill_ctx,
            "decode_ctx": self.decode_ctx,
            "num_prefills": self.num_prefills,
            "num_decode_tokens": self.num_decode_tokens,
            "wall_time_ms": round(self.wall_time_ms, 2),
            "ttft_p50_ms": round(ttft_p50, 2),
            "ttft_p95_ms": round(ttft_p95, 2),
            "ttft_max_ms": round(ttft_max, 2),
            "tpot_mean_ms": round(tpot_mean, 2),
            "tpot_p50_ms": round(tpot_p50, 2),
            "tpot_p90_ms": round(tpot_p90, 2),
            "tpot_p95_ms": round(tpot_p95, 2),
            "tpot_p99_ms": round(tpot_p99, 2),
            "tpot_max_ms": round(tpot_max, 2),
            "slo_attainment": slo,
            "combined_prefill_tok_s": round(prefill_tok_s, 1),
            "combined_decode_tok_s": round(decode_tok_s, 1),
            "ttft_samples_ms": [round(x, 2) for x in self.ttft_ms_list],
            "tpot_samples_ms": [round(x, 2) for x in self.tpot_ms_list],
            "decode_tokens_head": self.decode_tokens[:32],
            "prefill_next_tokens": self.prefill_next_tokens,
            "nvml": self.nvml,
        }


class SingleGPUGreenPDRunner:
    """Live Engine-Integrated Single-GPU Green Context PD Runner.

    Supports BOTH:
      - Dense models (`Qwen3_5ForCausalLM`, e.g., Qwen3.8-27B)
      - MoE Offload models (`Qwen3_5MoeForCausalLM` / `Qwen4ExpForCausalLM`, e.g., Qwen3.6-35B-A3B, Qwen4-35B-A3B)
    """

    def __init__(self, engine: Any, prefill_sms: int = 80, use_moe_stager: bool = True) -> None:
        self.engine = engine
        self.dev = engine.device
        self.cfg = engine.config
        self.lm = getattr(engine.model, "language_model", engine.model)
        self.inner_model = self.lm.model
        self.layers = self.inner_model.layers.op_list
        self.num_layers = len(self.layers)
        self.is_qwen4 = hasattr(self.inner_model, "hc_count")
        self.prefill_sms = prefill_sms
        self.total_sms = int(torch.cuda.get_device_properties(self.dev).multi_processor_count)

        isolate_flashinfer_decode_workspace(engine)

        self.pd: ZipMPGreenPD | None = None
        if 0 < prefill_sms < self.total_sms:
            self.pd = ZipMPGreenPD(prefill_sms=prefill_sms, device_id=self.dev.index or 0)

        self.stager: GreenPDMoeStager | None = None
        cache = getattr(engine, "moe_offload_cache", None)
        if use_moe_stager and cache is not None and getattr(cache, "_zip_bf16_blob_mode", False):
            free_b, _ = torch.cuda.mem_get_info(self.dev)
            gu0 = cache.bank_sources["gate_up"][0]
            dn0 = cache.bank_sources["down"][0]
            one_layer_b = gu0.numel() * gu0.element_size() + dn0.numel() * dn0.element_size()
            n_ring = 2 if free_b >= (2 * one_layer_b + (512 << 20)) else (1 if free_b >= (one_layer_b + (384 << 20)) else 0)
            if n_ring >= 1:
                self.stager = GreenPDMoeStager(cache, self.dev, num_ring=n_ring)

    def close(self) -> None:
        if self.stager is not None:
            self.stager.close()
            self.stager = None
        if self.pd is not None:
            self.pd.close()
            self.pd = None

    def _prepare_decode_slot(self, dec_ids: list[int], max_gen: int, slot: int = 1, page_base: int = 8192) -> tuple[Req, torch.Tensor, int]:
        """Prefill Decode slot `slot` once BEFORE starting the online mixed P+D window so its KV/GDN state is live."""
        p_cpu = torch.tensor(dec_ids, dtype=torch.int32, device="cpu")
        p_gpu = p_cpu.to(self.dev)
        ctx_d = len(dec_ids)
        row_d = torch.arange(page_base, page_base + ctx_d + max_gen + 32, dtype=torch.int32, device=self.dev)
        self.engine.page_table[slot, : ctx_d + max_gen + 32] = row_d
        req = Req(
            input_ids=p_cpu.clone(),
            table_idx=slot,
            cached_len=0,
            output_len=max_gen,
            uid=slot + 1,
            sampling_params=None,  # type: ignore[arg-type]
            cache_handle=None,     # type: ignore[arg-type]
            prompt_len=ctx_d,
            linear_slot_idx=slot,
        )
        req.device_len = ctx_d
        b = Batch(reqs=[req], phase="prefill")
        b.padded_reqs = b.reqs
        b.active_table_idx = torch.tensor([slot], dtype=torch.int32, device=self.dev)
        b.input_ids = p_gpu
        b.positions = torch.arange(ctx_d, dtype=torch.int32, device=self.dev)
        if self.cfg.model_config.model_is_mrope:
            b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
        b.out_loc = row_d[:ctx_d]
        if self.engine.linear_backend is not None:
            self.engine.linear_backend.prepare_metadata(b)
        self.engine.attn_backend.prepare_metadata(b)
        with torch.cuda.stream(self.engine.stream):
            with self.engine.ctx.forward_batch(b), self.engine.model.forward_host_ctx(b, False):
                logits = self.engine.model.forward()
        torch.cuda.synchronize(self.dev)
        first_tok = int(logits[-1].argmax().item())
        req.complete_one()
        req.append_host(torch.tensor([first_tok], dtype=torch.int32))
        return req, row_d, first_tok

    def _enqueue_decode_step(
        self,
        stream: torch.cuda.Stream,
        req: Req,
        row_d: torch.Tensor,
        cur_tok: int,
        pos: int,
        slot: int,
        active_tbl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.cuda.Event]:
        """Launch ONE full-model autoregressive Decode step asynchronously on `stream` (S_D SMs)."""
        b_dec = Batch(reqs=[req], phase="decode")
        b_dec.padded_reqs = b_dec.reqs
        b_dec.active_table_idx = active_tbl
        b_dec.input_ids = torch.tensor([cur_tok], dtype=torch.int32, device=self.dev)
        b_dec.positions = torch.tensor([pos], dtype=torch.int32, device=self.dev)
        if self.cfg.model_config.model_is_mrope:
            b_dec.mrope_positions = b_dec.positions.unsqueeze(0).expand(3, -1).contiguous()
        b_dec.out_loc = row_d[pos : pos + 1]
        self.engine.page_table[slot, pos] = row_d[pos]
        with torch.cuda.stream(stream):
            if self.engine.linear_backend is not None:
                self.engine.linear_backend.prepare_metadata(b_dec)
            self.engine.attn_backend.prepare_metadata(b_dec)
            with self.engine.ctx.forward_batch(b_dec), self.engine.model.forward_host_ctx(b_dec, False):
                d_logits = self.engine.model.forward()
            next_tok_gpu = d_logits[-1].argmax().to(torch.int32)
            done_ev = torch.cuda.Event()
            done_ev.record(stream)
        return next_tok_gpu, done_ev

    @torch.inference_mode()
    def run_online_mixed_workload(
        self,
        prefill_ids: list[int],
        decode_ids: list[int],
        *,
        num_prefills: int = 3,
        prefill_arrival_gap_ms: float = 120.0,
        target_decode_steps: int = 40,
        mode_label: str = "green_pd_zipmp",
        concurrent: bool = True,
        elastic: bool = False,
        chunk_size: int = 0,
        decode_batch_size: int = 1,
    ) -> OnlinePDMetrics:
        """Run a real online mixed Prefill + Decode trace on ONE GPU!

        Supports four scheduling policies on the EXACT same single-copy weights:
          1. Sequential (concurrent=False, chunk_size=0): 128-SM Prefill blocks Decode (HoL spike).
          2. Chunked Prefill (concurrent=False, chunk_size>0): 128-SM Sarathi/vLLM-style chunked
             prefill interleaved with Decode (No Green Context baseline for TPOT protection).
          3. Static Green Context (concurrent=True, elastic=False): always traps Prefill on S_P
             and Decode on S_D even during solo windows.
          4. Elastic Green Context (concurrent=True, elastic=True): 3-stream zero-rebuild elastic
             routing — uses full 128-SM stream whenever only Decode or only Prefill is active, and
             hands off via <5us CUDA events into S_P:S_D Green Contexts ONLY during true P+D overlap!
        """
        pf_ctx = len(prefill_ids)
        dec_ctx = len(decode_ids)
        B_dec = max(1, int(decode_batch_size))
        # Disjoint KV page regions: slot 0 uses [0, pf_ctx + 64), decode slots 1..B_dec follow
        max_dec_total = max(target_decode_steps + 256, 512)
        stride_dec = dec_ctx + max_dec_total + 64
        dec_reqs: list[Req] = []
        dec_rows: list[torch.Tensor] = []
        dec_cur_toks: list[int] = []
        for di in range(B_dec):
            slot = 1 + di
            pbase = pf_ctx + 128 + di * stride_dec
            r_d, row_d, ft = self._prepare_decode_slot(decode_ids, max_gen=max_dec_total, slot=slot, page_base=pbase)
            dec_reqs.append(r_d)
            dec_rows.append(row_d)
            dec_cur_toks.append(ft)

        # Keep backward-compatible aliases for B_dec == 1
        req_dec, row_dec, cur_dec_tok = dec_reqs[0], dec_rows[0], dec_cur_toks[0]
        dec_pos = dec_ctx
        dec_tbl = torch.arange(1, 1 + B_dec, dtype=torch.int32, device=self.dev)
        full_stream = self.engine.stream
        dec_stream = self.pd.decode_stream if (concurrent and self.pd is not None) else full_stream
        pf_stream = self.pd.prefill_stream if (concurrent and self.pd is not None) else full_stream

        def _enqueue_decode_batch(stream: torch.cuda.Stream, cur_toks: list[int], pos: int) -> tuple[torch.Tensor, torch.cuda.Event]:
            if B_dec == 1:
                return self._enqueue_decode_step(stream, dec_reqs[0], dec_rows[0], cur_toks[0], pos, 1, dec_tbl)
            b_dec = Batch(reqs=dec_reqs, phase="decode", rows_per_req=1)
            b_dec.padded_reqs = b_dec.reqs
            b_dec.active_table_idx = dec_tbl
            b_dec.input_ids = torch.tensor(cur_toks, dtype=torch.int32, device=self.dev)
            b_dec.positions = torch.full((B_dec,), pos, dtype=torch.int32, device=self.dev)
            if self.cfg.model_config.model_is_mrope:
                b_dec.mrope_positions = b_dec.positions.unsqueeze(0).expand(3, -1).contiguous()
            locs = []
            for di in range(B_dec):
                self.engine.page_table[1 + di, pos] = dec_rows[di][pos]
                locs.append(dec_rows[di][pos])
            b_dec.out_loc = torch.stack(locs)
            with torch.cuda.stream(stream):
                if self.engine.linear_backend is not None:
                    self.engine.linear_backend.prepare_metadata(b_dec)
                self.engine.attn_backend.prepare_metadata(b_dec)
                with self.engine.ctx.forward_batch(b_dec), self.engine.model.forward_host_ctx(b_dec, False):
                    d_logits = self.engine.model.forward()
                next_toks_gpu = d_logits[:B_dec].argmax(dim=-1).to(torch.int32)
                done_ev = torch.cuda.Event()
                done_ev.record(stream)
            return next_toks_gpu, done_ev

        # Warm up 3 decode steps before measurement (warms MoE GPU decode slots!)
        warm_stream = full_stream if (not concurrent or elastic) else dec_stream
        for _ in range(3):
            nt_gpu, ev = _enqueue_decode_batch(warm_stream, dec_cur_toks, dec_pos)
            ev.synchronize()
            if B_dec == 1:
                dec_cur_toks = [int(nt_gpu.item())]
            else:
                dec_cur_toks = [int(x) for x in nt_gpu.tolist()]
            dec_pos += 1
            for di in range(B_dec):
                dec_reqs[di].complete_one()
                dec_reqs[di].append_host(torch.tensor([dec_cur_toks[di]], dtype=torch.int32))
        cur_dec_tok = dec_cur_toks[0]

        pf_cpu = torch.tensor(prefill_ids, dtype=torch.int32, device="cpu")
        pf_gpu = pf_cpu.to(self.dev)
        row_pf = torch.arange(0, pf_ctx + 32, dtype=torch.int32, device=self.dev)
        self.engine.page_table[0, :pf_ctx] = row_pf[:pf_ctx]
        pf_tbl = torch.tensor([0], dtype=torch.int32, device=self.dev)

        def _make_pf_batch(uid: int, off: int = 0, clen: int | None = None) -> Batch:
            L = pf_ctx if clen is None else clen
            r = Req(
                input_ids=pf_cpu[: off + L].clone(),
                table_idx=0,
                cached_len=off,
                output_len=1,
                uid=uid,
                sampling_params=None,  # type: ignore[arg-type]
                cache_handle=None,     # type: ignore[arg-type]
                prompt_len=pf_ctx,
                linear_slot_idx=0,
            )
            r.device_len = off + L
            b = Batch(reqs=[r], phase="prefill")
            b.padded_reqs = b.reqs
            b.active_table_idx = pf_tbl
            b.input_ids = pf_gpu[off : off + L]
            b.positions = torch.arange(off, off + L, dtype=torch.int32, device=self.dev)
            if self.cfg.model_config.model_is_mrope:
                b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
            b.out_loc = row_pf[off : off + L]
            return b

        cache = getattr(self.engine, "moe_offload_cache", None)
        nvml = NVMLTelemetrySampler(device_id=self.dev.index or 0, interval_s=0.025)
        ttft_list: list[float] = []
        tpot_list: list[float] = []
        dec_toks: list[int] = []
        pf_next_toks: list[int] = []

        torch.cuda.synchronize(self.dev)
        nvml.start()
        t_wall0 = time.perf_counter()

        # Special case: Pure Prefill (target_decode_steps == 0)
        if target_decode_steps <= 0:
            run_s = full_stream if (not concurrent or elastic) else pf_stream
            for pi in range(num_prefills):
                t_pf0 = time.perf_counter()
                b_pf = _make_pf_batch(uid=100 + pi)
                with torch.cuda.stream(run_s):
                    if self.engine.linear_backend is not None:
                        self.engine.linear_backend.prepare_metadata(b_pf)
                    self.engine.attn_backend.prepare_metadata(b_pf)
                    with self.engine.ctx.forward_batch(b_pf), self.engine.model.forward_host_ctx(b_pf, False):
                        lg_pf = self.engine.model.forward()
                torch.cuda.synchronize(self.dev)
                ttft_list.append((time.perf_counter() - t_pf0) * 1000.0)
                pf_next_toks.append(int(lg_pf[-1].argmax().item()))
            torch.cuda.synchronize(self.dev)
            wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            nvml_summary = nvml.stop()
            p_sms = self.total_sms if (not concurrent or elastic) else self.pd.prefill_sms
            d_sms = self.total_sms if (not concurrent or elastic) else self.pd.decode_sms
            return OnlinePDMetrics(
                mode=mode_label,
                sm_split=f"{p_sms}:solo" if (not concurrent or elastic) else f"{p_sms}:{d_sms}",
                prefill_sms=p_sms, decode_sms=d_sms, prefill_ctx=pf_ctx, decode_ctx=dec_ctx,
                num_prefills=len(ttft_list), num_decode_tokens=0, wall_time_ms=wall_ms,
                ttft_ms_list=ttft_list, tpot_ms_list=[], decode_tokens=[], prefill_next_tokens=pf_next_toks,
                nvml=nvml_summary,
            )

        if not concurrent:
            # --- NON-GREEN BASELINES (128 SM): Sequential Prefill OR Chunked Prefill (Sarathi/vLLM) ---
            pf_done = 0
            pf_in_prog = False
            pf_off = 0
            pf_t0 = 0.0
            next_arrival_t = t_wall0 + (prefill_arrival_gap_ms / 1000.0)
            last_dec_finish_t = t_wall0
            while pf_done < num_prefills or pf_in_prog or len(tpot_list) < target_decode_steps:
                now = time.perf_counter()
                if (not pf_in_prog) and pf_done < num_prefills and now >= next_arrival_t:
                    pf_in_prog = True
                    pf_off = 0
                    pf_t0 = time.perf_counter()

                if pf_in_prog:
                    clen = (pf_ctx - pf_off) if chunk_size <= 0 else min(chunk_size, pf_ctx - pf_off)
                    b_pf = _make_pf_batch(uid=100 + pf_done, off=pf_off, clen=clen)
                    with torch.cuda.stream(full_stream):
                        if self.engine.linear_backend is not None:
                            self.engine.linear_backend.prepare_metadata(b_pf)
                        self.engine.attn_backend.prepare_metadata(b_pf)
                        with self.engine.ctx.forward_batch(b_pf), self.engine.model.forward_host_ctx(b_pf, False):
                            lg_pf = self.engine.model.forward()
                    torch.cuda.synchronize(self.dev)
                    pf_off += clen
                    if pf_off >= pf_ctx:
                        ttft_list.append((time.perf_counter() - pf_t0) * 1000.0)
                        pf_next_toks.append(int(lg_pf[-1].argmax().item()))
                        pf_in_prog = False
                        pf_done += 1
                        next_arrival_t = time.perf_counter() + (prefill_arrival_gap_ms / 1000.0)

                # Step Decode (user experiences inter-token gap INCLUDING full prefill or chunk!)
                nt_gpu, ev = _enqueue_decode_batch(full_stream, dec_cur_toks, dec_pos)
                ev.synchronize()
                t_dec_end = time.perf_counter()
                tpot_list.append((t_dec_end - last_dec_finish_t) * 1000.0)
                last_dec_finish_t = t_dec_end
                dec_cur_toks = [int(nt_gpu.item())] if B_dec == 1 else [int(x) for x in nt_gpu.tolist()]
                dec_toks.append(dec_cur_toks[0])
                dec_pos += 1
                for di in range(B_dec):
                    dec_reqs[di].complete_one()
                    dec_reqs[di].append_host(torch.tensor([dec_cur_toks[di]], dtype=torch.int32))
        else:
            # --- CONCURRENT CUDA 13.2 GREEN CONTEXT PD (Static S_P:S_D OR Elastic 128 <-> S_P:S_D) ---
            assert self.pd is not None
            if cache is not None:
                cache._green_prefill_single_stream = True
            try:
                # Track active decode stream for zero-rebuild elastic handoff (<5us event wait!)
                last_dec_finish_t = t_wall0
                pf_active = False
                cur_dec_stream = full_stream if elastic else dec_stream
                dec_nt_gpu, dec_ev = _enqueue_decode_batch(cur_dec_stream, dec_cur_toks, dec_pos)

                def _poll_decode() -> bool:
                    nonlocal last_dec_finish_t, dec_nt_gpu, dec_ev, dec_cur_toks, dec_pos, cur_dec_stream
                    if dec_ev.query():
                        t_now = time.perf_counter()
                        tpot_list.append((t_now - last_dec_finish_t) * 1000.0)
                        last_dec_finish_t = t_now
                        dec_cur_toks = [int(dec_nt_gpu.item())] if B_dec == 1 else [int(x) for x in dec_nt_gpu.tolist()]
                        dec_toks.append(dec_cur_toks[0])
                        dec_pos += 1
                        for di in range(B_dec):
                            dec_reqs[di].complete_one()
                            dec_reqs[di].append_host(torch.tensor([dec_cur_toks[di]], dtype=torch.int32))
                        # Elastic stream selection: 128 SMs when solo, S_D SMs ONLY when Prefill is active!
                        want_stream = (dec_stream if pf_active else full_stream) if elastic else dec_stream
                        if want_stream is not cur_dec_stream:
                            want_stream.wait_event(dec_ev)
                            cur_dec_stream = want_stream
                        dec_nt_gpu, dec_ev = _enqueue_decode_batch(cur_dec_stream, dec_cur_toks, dec_pos)
                        return True
                    return False

                # Prefill state machine (layer-by-layer on pd.prefill_stream with lookahead=4!)
                pf_done = 0
                next_arrival_t = t_wall0 + (prefill_arrival_gap_ms / 1000.0)
                pf_lid = 0
                pf_t0 = 0.0
                pf_batch: Batch | None = None
                pf_x: torch.Tensor | None = None
                pf_r: torch.Tensor | None = None
                pf_ple_meta = None
                pf_layer_evs: list[torch.cuda.Event] = []
                pf_final_ev: torch.cuda.Event | None = None
                pf_final_tok_gpu: torch.Tensor | None = None
                max_lookahead = 4 if self.stager is None else 2

                while pf_done < num_prefills or pf_active or len(tpot_list) < target_decode_steps:
                    _poll_decode()

                    # Check completion of current Prefill
                    if pf_active and pf_final_ev is not None:
                        if pf_final_ev.query():
                            ttft_list.append((time.perf_counter() - pf_t0) * 1000.0)
                            assert pf_final_tok_gpu is not None
                            pf_next_toks.append(int(pf_final_tok_gpu.item()))
                            pf_active = False
                            pf_final_ev = None
                            pf_final_tok_gpu = None
                            pf_batch = None
                            pf_x = pf_r = None
                            pf_done += 1
                            next_arrival_t = time.perf_counter() + (prefill_arrival_gap_ms / 1000.0)
                        else:
                            time.sleep(0.00005)
                            continue

                    # Admit next arriving Prefill
                    if (not pf_active) and pf_done < num_prefills and time.perf_counter() >= next_arrival_t:
                        pf_t0 = time.perf_counter()
                        # If elastic decode is still finishing a 128-SM step, start Prefill cleanly after handoff
                        if elastic and cur_dec_stream is full_stream:
                            pf_stream.wait_event(dec_ev)
                        pf_batch = _make_pf_batch(uid=100 + pf_done)
                        pf_lid = 0
                        pf_layer_evs.clear()
                        with torch.cuda.stream(pf_stream):
                            if self.engine.linear_backend is not None:
                                self.engine.linear_backend.prepare_metadata(pf_batch)
                            self.engine.attn_backend.prepare_metadata(pf_batch)
                            with self.engine.ctx.forward_batch(pf_batch):
                                emb = embed_input_ids(self.inner_model.embed_tokens, pf_batch.input_ids, pf_batch)
                                if self.is_qwen4:
                                    pf_x = emb.repeat(1, self.inner_model.hc_count)
                                    pf_r = None
                                else:
                                    pf_x = emb
                                    pf_r = None
                        if self.stager is not None:
                            self.stager.prefetch(0)
                            if self.stager.num_ring >= 2 and self.num_layers > 1:
                                self.stager.prefetch(1)
                        pf_active = True

                    # Advance Prefill by 1 layer when lookahead < max_lookahead
                    if pf_active and pf_lid < self.num_layers:
                        while len(pf_layer_evs) >= max_lookahead and not pf_layer_evs[0].query():
                            if not _poll_decode():
                                time.sleep(0.00005)
                        while pf_layer_evs and pf_layer_evs[0].query():
                            pf_layer_evs.pop(0)

                        assert pf_batch is not None and pf_x is not None
                        layer = self.layers[pf_lid]
                        if self.stager is not None:
                            if self.stager.num_ring >= 2 and pf_lid + 1 < self.num_layers:
                                self.stager.prefetch(pf_lid + 1)
                            elif self.stager.num_ring == 1 and pf_lid > 0:
                                self.stager.prefetch(pf_lid)
                            views = self.stager.acquire(pf_lid, pf_stream)
                            cache._pinned_layer_first_views = (pf_lid, views)

                        with torch.cuda.stream(pf_stream):
                            if self.is_qwen4:
                                has_ple = (layer.ple is not None)
                                if has_ple:
                                    from freetoken.models.qwen4_exp.ple import build_ple_metadata, commit_ngram_context
                                    with self.engine.ctx.forward_batch(pf_batch), self.lm.forward_host_ctx(pf_batch, False):
                                        pf_ple_meta = build_ple_metadata(pf_batch, layer.ple.args, self.dev)
                                        layer.ple.start_prefetch(pf_batch, pf_ple_meta)
                                        pf_x = layer.forward(pf_x, pf_batch)
                                        commit_ngram_context(pf_ple_meta, getattr(pf_batch, "fla_metadata", None))
                                else:
                                    with self.engine.ctx.forward_batch(pf_batch):
                                        pf_x = layer.forward(pf_x, pf_batch)
                            else:
                                with self.engine.ctx.forward_batch(pf_batch):
                                    pf_x, pf_r = layer.forward(pf_x, pf_r)

                            if self.stager is not None:
                                cache._pinned_layer_first_views = None
                                self.stager.release(pf_lid, pf_stream)

                            ev_l = torch.cuda.Event()
                            ev_l.record(pf_stream)
                            pf_layer_evs.append(ev_l)
                        pf_lid += 1

                        # Final norm + LM head right after last layer!
                        if pf_lid == self.num_layers:
                            with torch.cuda.stream(pf_stream):
                                with self.engine.ctx.forward_batch(pf_batch):
                                    if self.is_qwen4:
                                        x_last = self.inner_model.hyper_connection_mixer.mix(pf_x[-1:])[0]
                                    else:
                                        assert pf_r is not None
                                        x_last, _ = self.inner_model.norm.forward(pf_x[-1:], pf_r[-1:])
                                    lg_last = self.lm.lm_head.logits(x_last)
                                pf_final_tok_gpu = lg_last[-1].argmax().to(torch.int32)
                                pf_final_ev = torch.cuda.Event()
                                pf_final_ev.record(pf_stream)
                    elif (not pf_active) and (pf_done >= num_prefills or time.perf_counter() + 0.025 < next_arrival_t):
                        # Solo decode fast path: block directly on dec_ev with zero OS sleep preemption!
                        dec_ev.synchronize()
                    else:
                        time.sleep(0.00005)

                # Drain final in-flight decode step cleanly
                dec_ev.synchronize()
            finally:
                if cache is not None:
                    cache._pinned_layer_first_views = None
                    cache._green_prefill_single_stream = False

        torch.cuda.synchronize(self.dev)
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        nvml_summary = nvml.stop()

        p_sms = self.pd.prefill_sms if (concurrent and self.pd is not None) else self.total_sms
        d_sms = self.pd.decode_sms if (concurrent and self.pd is not None) else self.total_sms
        split_tag = (
            f"{self.total_sms}/{p_sms}:{d_sms}"
            if (concurrent and elastic)
            else (
                f"{p_sms}:{d_sms}"
                if concurrent
                else (f"{self.total_sms}:c{chunk_size}" if chunk_size > 0 else f"{self.total_sms}:seq")
            )
        )
        return OnlinePDMetrics(
            mode=mode_label,
            sm_split=split_tag,
            prefill_sms=p_sms,
            decode_sms=d_sms,
            prefill_ctx=pf_ctx,
            decode_ctx=dec_ctx,
            num_prefills=len(ttft_list),
            num_decode_tokens=len(tpot_list) * B_dec,
            wall_time_ms=wall_ms,
            ttft_ms_list=ttft_list,
            tpot_ms_list=tpot_list,
            decode_tokens=dec_toks,
            prefill_next_tokens=pf_next_toks,
            nvml=nvml_summary,
        )
