from __future__ import annotations

import ctypes
import functools
import gc
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal

import torch
from freetoken.core import Batch, Req, get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.utils import init_logger, mem_GB
from freetoken.utils.progress import emit_progress
from tqdm import tqdm

if TYPE_CHECKING:
    from freetoken.attention import BaseAttnBackend
    from freetoken.attention.linear import LinearAttnBackend
    from freetoken.moe.offload_cache import OffloadMoeCache

logger = init_logger(__name__)


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    # [3, bs * rows_per_req] t/h/w rope positions; allocated only for mrope models (else None).
    mrope_positions: torch.Tensor | None
    rows_per_req: int = 1

    @classmethod
    def init(cls, bs: int, device: torch.device, dummy_loc: int, mrope: bool = False, rows_per_req: int = 1) -> GraphCaptureBuffer:
        n = bs * rows_per_req
        return GraphCaptureBuffer(
            input_ids=torch.zeros(n, dtype=torch.int32, device=device),
            out_loc=torch.full((n,), dummy_loc, dtype=torch.int32, device=device),
            positions=torch.zeros(n, dtype=torch.int32, device=device),
            mrope_positions=(
                torch.zeros(3, n, dtype=torch.int32, device=device) if mrope else None
            ),
            rows_per_req=rows_per_req,
        )

    def set_batch(self, batch: Batch) -> None:
        bs = batch.padded_size
        _rows = slice(bs * self.rows_per_req)
        batch.input_ids = self.input_ids[_rows]
        batch.out_loc = self.out_loc[_rows]
        batch.positions = self.positions[_rows]
        if self.mrope_positions is not None:
            batch.mrope_positions = self.mrope_positions[:, _rows]

    def copy_from(self, batch: Batch) -> None:
        _rows = slice(batch.padded_size * self.rows_per_req)
        self.input_ids[_rows] = batch.input_ids
        if batch.out_loc is not None:
            self.out_loc[_rows] = batch.out_loc
        self.positions[_rows] = batch.positions
        if self.mrope_positions is not None:
            self.mrope_positions[:, _rows] = batch.mrope_positions


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    candidates = [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
    return [bs for bs in candidates if bs <= cuda_graph_max_bs]


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


@functools.cache
def _cu_graph_upload():
    if sys.platform != "linux" or torch.version.hip is not None:
        return None
    fn = ctypes.CDLL("libcuda.so.1").cuGraphUpload
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _upload_graph(graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream) -> None:
    """Upload the graph at capture time.

    Otherwise the first replay pushes every node behind the graph's own stream WAIT, and a large graph then blocks cudaGraphLaunch until the WAIT is released. PLE wait-sync releases it only after the launch returns, so that deadlocks.
    """
    upload = _cu_graph_upload()
    if upload is None:
        return
    rc = upload(graph.raw_cuda_graph_exec(), stream.cuda_stream)
    if rc != 0:
        raise RuntimeError(f"cuGraphUpload failed with CUresult {rc}")
    stream.synchronize()


class GraphRunner:
    """CUDA graphs of ``forward`` over padded batches of ``rows_per_req`` rows per request, one graph per batch size; ``replay`` returns the real requests' rows of each output."""

    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        forward: Callable[[], Any],
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        dummy_req: Req,
        moe_offload_cache: OffloadMoeCache | None = None,
        mrope: bool = False,
        *,
        rows_per_req: int = 1,
        phase: Literal["decode", "verify"] = "decode",
        ctx_override: Dict[str, Any] | None = None,
        batch_hook: Callable[[Batch], None] | None = None,
        pool: Any = None,
        out_dtype: torch.dtype | None = None,
        linear_backend: LinearAttnBackend | None = None,
    ) -> None:
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        if phase == "verify" and not getattr(attn_backend, "_supports_verify_cuda_graph", True):
            logger.info_rank0(
                f"Skipping CUDA graph capture for phase='verify' on {type(attn_backend).__name__} "
                "(exact speculative rollback requires eager per-step verify metadata)."
            )
            cuda_graph_bs = []
        # the padded rows replay the dummy request, so it must carry rows_per_req rows
        assert rows_per_req == 1 or dummy_req.extend_len == rows_per_req, (rows_per_req, dummy_req.extend_len)
        self.forward = forward
        self.attn_backend = attn_backend
        self.linear_backend = linear_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.moe_offload_cache = moe_offload_cache
        self.mrope = mrope
        self.stream = stream
        self.device = device
        self.rows_per_req = rows_per_req
        self.phase = phase
        self.ctx_override = ctx_override or {}
        self.batch_hook = batch_hook
        self.graph_pool = pool
        self.out_dtype = out_dtype
        self._out: List[torch.Tensor] | None = None
        self._out_is_tuple = False
        self._out_rows: Dict[int, tuple[int, ...]] = {}
        self._captured_overflow_version: Any = None
        self._overflow_invalidated: bool = False
        self.graph_map_pp: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_map_lowres: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_map_offload0t: Dict[int, torch.cuda.CUDAGraph] = {}
        self._pp_force: bool = (
            os.getenv("FREETOKEN_OFFLOAD_PINGPONG", "auto").strip().lower() in ("1", "on", "true", "force")
        )
        self.std_replays: int = 0
        self.pp_replays: int = 0
        self.lowres_replays: int = 0
        self.off0t_replays: int = 0
        self._offload_f_init: float = 0.0
        # Live miss-pressure hysteresis state (zero-sync async pinned D2H polling).
        self._pp_mid_active: Dict[int, bool] = {}
        self._lowres_active: Dict[int, bool] = {}
        self._off0t_active: Dict[int, bool] = {}
        self._stat_last_bs: int = -1
        self._stat_last: tuple[int, int] = (0, 0)  # (last_calls, last_misses)
        self._stat_poll_cnt: int = 0
        self._stat_pending: bool = False
        self._stat_reset_baseline: bool = False
        self._stat_first_sample: bool = True
        self._stat_dev: torch.Tensor | None = None
        self._stat_host: torch.Tensor | None = None
        self._stat_ev: torch.cuda.Event | None = None
        self._capture_graphs(max_seq_len)

    def _kv_overflow_version(self) -> Any:
        """Current KV/index overflow slab generation & pointer/capacity signature, or None if uncompressed."""
        kv = getattr(self.attn_backend, "kvcache", None)
        if kv is None:
            try:
                kv = getattr(get_global_ctx(), "kv_cache", None)
            except Exception:
                kv = None
        if kv is None:
            return None
        ver_fn = getattr(kv, "overflow_state_version", None)
        if callable(ver_fn):
            return ver_fn()
        return getattr(kv, "_overflow_generation", None)

    def is_overflow_stale(self) -> bool:
        """True if captured CUDA graphs hold stale overflow slab pointers/capacities."""
        if self._overflow_invalidated:
            return True
        if not getattr(self, "graph_map", None) or self._captured_overflow_version is None:
            return False
        return self._kv_overflow_version() != self._captured_overflow_version

    def invalidate_for_overflow(self) -> None:
        """Drop all captured CUDA graphs after overflow slab replacement so subsequent decode runs eager."""
        if getattr(self, "graph_map", None):
            logger.warning_rank0(
                f"Invalidating captured CUDA graphs (phase={self.phase!r}) after KV/index overflow slab replacement."
            )
        self.graph_map = {}
        self.graph_map_pp = {}
        self.graph_map_lowres = {}
        self.graph_map_offload0t = {}
        self.max_graph_bs = 0
        self._overflow_invalidated = True

    def _reset_moe_offload_cache(self) -> None:
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.reset()

    def _store_output(self, bs: int, out: Any) -> None:
        self._out_is_tuple = isinstance(out, tuple)
        outs = out if self._out_is_tuple else (out,)
        if self._out is None:
            # the largest batch is captured first, so its outputs size the buffers
            assert self.out_dtype is None or len(outs) == 1, "out_dtype applies to a single output"
            self._out = [torch.empty_like(o, dtype=self.out_dtype or o.dtype) for o in outs]
        for buf, o in zip(self._out, outs, strict=True):
            buf[: o.shape[0]] = o
        self._out_rows[bs] = tuple(o.shape[0] for o in outs)

    def _capture_graphs(self, max_seq_len: int):
        # Mark the post-weights "warmup" phase for /health: this stretch (graph capture — or the
        # remaining readiness work when graphs are disabled) moves no bytes, so without this the
        # loader would sit at 100% (last byte bar) until the ready ack. total=0 ⇒ the desktop
        # reads it as an indeterminate phase and animates the bar. Must precede the
        # graphs-disabled early return so that config gets the phase too.
        emit_progress("Capturing CUDA graphs / warming up", 0, 0)
        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_map_pp: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_map_lowres: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_map_offload0t: Dict[int, torch.cuda.CUDAGraph] = {}
        if self.max_graph_bs == 0:
            return logger.info_rank0("CUDA graph is disabled.")

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list, rows_per_req=self.rows_per_req)
        if self.linear_backend is not None:
            self.linear_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list, rows_per_req=self.rows_per_req)

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")

        # capture runs the forward eagerly and stores K/V, so aim it at the dummy page as replay does for padded rows; slot 0 is a real page
        dummy_loc = int(get_global_ctx().page_table[self.dummy_req.table_idx, 0])
        self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, self.device, dummy_loc, mrope=self.mrope, rows_per_req=self.rows_per_req)
        self._reset_moe_offload_cache()
        ver_before_capture = self._kv_overflow_version()

        pbar = tqdm(
            sorted(self.graph_bs_list, reverse=True),
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        from freetoken.zip_config import zipinfer_active

        cache = self.moe_offload_cache
        offload_0t_decode = (
            cache is not None
            and getattr(cache, "decode_target", "") != "hybrid"
            and self.phase == "decode"
            and self.rows_per_req == 1
        )
        hybrid_decode = (
            cache is not None
            and getattr(cache, "decode_target", "") == "hybrid"
            and self.phase == "decode"
            and self.rows_per_req == 1
            and zipinfer_active()
            and os.getenv("FREETOKEN_HYBRID_0T_FASTPATH", "auto").strip().lower()
            not in ("0", "off", "false", "none", "disabled")
        )
        pp_env = os.getenv("FREETOKEN_OFFLOAD_PINGPONG", "auto").strip().lower()
        la_env = os.getenv("FREETOKEN_OFFLOAD_LOOKAHEAD", "auto").strip().lower()
        want_pp_graphs = (
            offload_0t_decode
            and pp_env not in ("0", "off", "false", "none", "disabled")
            and (zipinfer_active() or pp_env in ("1", "on", "true", "force"))
        )
        f_init = (
            float(getattr(cache, "active_slots", 0))
            / float(max(1, int(getattr(cache, "num_layers", 0)) * int(getattr(cache, "num_experts", 0))))
            if (offload_0t_decode or hybrid_decode) and hasattr(cache, "active_slots")
            else 0.0
        )
        self._offload_f_init = f_init
        # Hybrid zero-bubble pure-GPU 0T fast-path graphs (shared pool, 0 extra weight VRAM):
        # Eliminates per-layer flag_publish/flag_wait/flag_combine launch overhead when warm hit>=92-97%
        # (guaranteeing >=1.00x Final A 0T across all ISAs), while seamlessly switching to Hybrid CPU+PCIe
        # whenever live VMM residency shrinks or miss pressure rises (32K+ / diverse bursts).
        off0t_bs: set[int] = set()
        self._hybrid_is_noavx: bool = False
        if hybrid_decode:
            exec_obj = getattr(cache, "cpu_executor", None)
            exec_isa = str(getattr(exec_obj, "isa", "") or "").lower()
            is_noavx_hyb = bool(exec_isa) and ("avx" not in exec_isa) and any(
                t in exec_isa for t in ("scalar", "sse2", "sse42")
            )
            self._hybrid_is_noavx = is_noavx_hyb
            cal_bw = getattr(cache, "hybrid_calibrated_bw", None)
            cpu_b1_gbs = float(cal_bw["cpu_b1_gbs"]) if isinstance(cal_bw, dict) and "cpu_b1_gbs" in cal_bw else None
            is_weak_hyb = is_noavx_hyb and (cpu_b1_gbs is None or cpu_b1_gbs < 45.0)
            if f_init >= 0.42:
                # Very-high-residency (e.g. Qwen4-FP8 @ 49.6%, 96% hit):
                #   - No-AVX (all 8T/16T/60T): capture {1, 2, 4} so 1K warmup & decode keep GPU LRU 96-97% hot
                #     matching/beating Final A 0T across ALL batches, flipping to Hybrid on 32K+ / bursts!
                #   - Strong AVX2 (109 GB/s): stays Hybrid across B=1..4 (B=1 hits 98 tok/s, B=4 hits 294+ tok/s).
                off0t_bs = {1, 2, 4} if is_noavx_hyb else set()
            elif f_init >= 0.28 and is_weak_hyb:
                # Mid-high-residency (e.g. Qwen4-BF16 @ 33.4%, 92% hit) + weak no-AVX (SSE2/SSE4.2 8T/16T):
                #   - B=1 only (B=2,4 already beat Final A 0T by +6%..+35% in Hybrid!).
                off0t_bs = {1}
            if off0t_bs and hasattr(cache, "collect_stats"):
                cache.collect_stats = True
        # High-residency (f>=0.38): standard graph has LA=off, lowres graph has LA=full for bs<=4 (32K+ shrink / high miss).
        # Mid-residency (0.20<=f<0.38): on bs==1, standard graph has LA=off (0 overhead when warm hit>=88% compute-bound)
        # and lowres graph has LA=full (engages when PCIe-bound e.g. 32K_B1 / cold cache).
        want_highres_lowres = (
            offload_0t_decode
            and zipinfer_active()
            and la_env == "auto"
            and f_init >= 0.38
        )
        want_midres_b1_gate = (
            offload_0t_decode
            and zipinfer_active()
            and la_env == "auto"
            and 0.20 <= f_init < 0.38
        )

        def _make_capture_batch(bs_cur: int) -> Batch:
            b = Batch(reqs=[self.dummy_req] * bs_cur, phase=self.phase, rows_per_req=self.rows_per_req)
            b.padded_reqs = b.reqs
            if self.batch_hook is not None:
                self.batch_hook(b)
            self.attn_backend.prepare_for_capture(b)
            self.buffer.set_batch(b)
            if self.linear_backend is not None:
                self.linear_backend.prepare_for_capture(b)
            return b

        gctx = get_global_ctx()
        pool = self.graph_pool
        for bs in pbar:
            free_memory = get_free_memory(self.device)
            pbar.desc = f"Capturing graphs: bs = {bs:<3} | avail_mem = {mem_GB(free_memory)}"
            pbar.refresh()
            graph = torch.cuda.CUDAGraph()
            batch = _make_capture_batch(bs)
            gctx._graph_pingpong_override = False
            # For mid-residency bs==1 live-gated Lookahead, standard graph captures LA=off (0 predictor overhead
            # when compute-bound at hit>=88%), while graph_map_lowres[1] captures LA=full for PCIe-bound steps.
            gctx._graph_residency_override = 0.50 if (want_midres_b1_gate and bs == 1) else None
            try:
                with gctx.forward_batch(batch, **self.ctx_override):
                    self._store_output(bs, self.forward())
                    # Keep the offload cache warmed for capture. Resetting here forces
                    # CUDA graph capture to replay cold-cache expert copies.
                    with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                        self._store_output(bs, self.forward())
                    _upload_graph(graph, self.stream)
                    self._reset_moe_offload_cache()
            finally:
                gctx._graph_pingpong_override = None
                gctx._graph_residency_override = None
            if pool is None:
                pool = graph.pool()  # reuse cuda graph handle to reduce memory
            self.graph_map[bs] = graph

            # M3-c: Capture low-residency/high-miss Ping-Pong graph sharing the exact same pool (0 extra weight VRAM).
            if want_pp_graphs and bs >= 4 and (bs & 1) == 0 and bs <= 64:
                batch_pp = _make_capture_batch(bs)
                gctx._graph_pingpong_override = True
                gctx._graph_pingpong_used = False
                gctx._graph_residency_override = None
                try:
                    with gctx.forward_batch(batch_pp, **self.ctx_override):
                        self._store_output(bs, self.forward())
                        if getattr(gctx, "_graph_pingpong_used", False):
                            graph_pp = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph_pp, pool=pool, stream=self.stream):
                                self._store_output(bs, self.forward())
                            _upload_graph(graph_pp, self.stream)
                            self.graph_map_pp[bs] = graph_pp
                        self._reset_moe_offload_cache()
                finally:
                    gctx._graph_pingpong_override = None
                    gctx._graph_pingpong_used = False

            # M3-b: Capture secondary LA=full graph sharing the same pool:
            #   - high-residency models (f>=0.38, bs<=4): engages on 32K+ VMM shrink or high miss spikes
            #   - mid-residency models (0.20<=f<0.38, bs==1): engages on PCIe-bound B=1 (32K_B1 / cold cache)
            if (want_highres_lowres and bs <= 4) or (want_midres_b1_gate and bs == 1):
                batch_lr = _make_capture_batch(bs)
                gctx._graph_pingpong_override = False
                gctx._graph_residency_override = 0.25
                try:
                    with gctx.forward_batch(batch_lr, **self.ctx_override):
                        self._store_output(bs, self.forward())
                        graph_lr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_lr, pool=pool, stream=self.stream):
                            self._store_output(bs, self.forward())
                        _upload_graph(graph_lr, self.stream)
                        self.graph_map_lowres[bs] = graph_lr
                        self._reset_moe_offload_cache()
                finally:
                    gctx._graph_pingpong_override = None
                    gctx._graph_residency_override = None

            # Hybrid zero-bubble pure-GPU 0T fast-path graph sharing the exact same pool (0 extra weight VRAM).
            # High-residency (f>=0.38, e.g. Qwen4-FP8 49.6%): LA=OFF (0.50) avoids 0.15ms predictor tax when compute-bound.
            # Mid-residency (f<0.38, e.g. Qwen4-BF16 30.1%): LA=ON (0.25) inherits Final A 0T's M3-b Lookahead speedup!
            if bs in off0t_bs:
                batch_0t = _make_capture_batch(bs)
                gctx._graph_force_offload_0t = True
                gctx._graph_pingpong_override = False
                gctx._graph_residency_override = 0.50 if f_init >= 0.38 else 0.25
                try:
                    with gctx.forward_batch(batch_0t, **self.ctx_override):
                        self._store_output(bs, self.forward())
                        graph_0t = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_0t, pool=pool, stream=self.stream):
                            self._store_output(bs, self.forward())
                        _upload_graph(graph_0t, self.stream)
                        self.graph_map_offload0t[bs] = graph_0t
                        self._reset_moe_offload_cache()
                finally:
                    gctx._graph_force_offload_0t = False
                    gctx._graph_pingpong_override = None
                    gctx._graph_residency_override = None
        self.graph_pool = pool
        if self.graph_map_pp or self.graph_map_lowres or self.graph_map_offload0t:
            logger.info_rank0(
                f"Offload/Hybrid live-gated CUDA graphs captured (shared pool): "
                f"pingpong_bs={sorted(self.graph_map_pp)}, lowres_la_bs={sorted(self.graph_map_lowres)}, "
                f"hybrid_0t_bs={sorted(self.graph_map_offload0t)}"
            )

        ver_after_capture = self._kv_overflow_version()
        if ver_before_capture is not None and ver_after_capture != ver_before_capture:
            self.invalidate_for_overflow()
        else:
            self._captured_overflow_version = ver_after_capture
            self._overflow_invalidated = False

        self._reset_moe_offload_cache()
        kv_cap = getattr(self.attn_backend, "kvcache", None)
        if kv_cap is not None and hasattr(kv_cap, "clear_req_slot"):
            kv_cap.clear_req_slot(int(self.dummy_req.table_idx))
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        if batch.phase == "verify" and not getattr(self.attn_backend, "_supports_verify_cuda_graph", True):
            return False
        if self.is_overflow_stale():
            self.invalidate_for_overflow()
            return False
        return (
            batch.phase == self.phase
            and batch.rows_per_req == self.rows_per_req
            and batch.size <= self.max_graph_bs
            and bool(self.graph_map)
        )

    def _poll_live_pcie_ms(self, cache: Any, padded: int, *, cur_pp_on: bool) -> float | None:
        """Zero-sync live PCIe H2D ms/step sampler using non-blocking pinned D2H + CUDA event query.
        Never calls cudaStreamSynchronize or .tolist() on GPU tensors in the decode hot loop."""
        if not getattr(cache, "collect_stats", False):
            return None
        lru = getattr(cache, "lru_stats", None)
        if lru is None:
            return None
        if self._stat_host is None:
            self._stat_dev = torch.empty(3, dtype=lru.dtype, device=lru.device)
            self._stat_host = torch.empty(3, dtype=lru.dtype, pin_memory=True)
            self._stat_ev = torch.cuda.Event()

        def _launch_async_read() -> None:
            with torch.cuda.stream(self.stream):
                torch.sum(lru, dim=0, out=self._stat_dev)
                # Hybrid ensure_experts_hybrid updates stat_missing/stat_calls (not lru_stats),
                # while pure-GPU 0T ensure_experts updates lru_stats: summing both gives a single
                # monotonic (tot_miss, tot_calls) counter across 0T <-> Hybrid transitions!
                sm = getattr(cache, "stat_missing", None)
                sc = getattr(cache, "stat_calls", None)
                if sm is not None and sc is not None:
                    self._stat_dev[1].add_(sm.view(-1)[0])
                    self._stat_dev[2].add_(sc.view(-1)[0])
                self._stat_host.copy_(self._stat_dev, non_blocking=True)
                self._stat_ev.record(self.stream)
            self._stat_pending = True

        # Batch-size change: reset delta baseline asynchronously so cross-batch stats never contaminate.
        if padded != self._stat_last_bs:
            self._stat_last_bs = padded
            self._stat_poll_cnt = 0
            self._stat_first_sample = True
            self._stat_reset_baseline = True
            _launch_async_read()
            return None

        # Harvest completed async D2H without blocking.
        est_out: float | None = None
        if self._stat_pending:
            if not self._stat_ev.query():
                return None
            self._stat_pending = False
            tot_miss = int(self._stat_host[1].item())
            tot_calls = int(self._stat_host[2].item())
            if self._stat_reset_baseline:
                self._stat_last = (tot_calls, tot_miss)
                self._stat_reset_baseline = False
                self._stat_poll_cnt = 0
            else:
                prev_calls, prev_miss = self._stat_last
                self._stat_last = (tot_calls, tot_miss)
                if tot_calls > prev_calls:
                    d_calls = tot_calls - prev_calls
                    d_miss = max(0, tot_miss - prev_miss)
                    # In Ping-Pong, ensure_experts runs twice per layer (MB0 + MB1).
                    miss_per_layer = (float(d_miss) / float(d_calls)) * (2.0 if cur_pp_on else 1.0)
                    rb = getattr(cache, "_row_bytes", None)
                    slot_mib = (sum(int(x) for x in rb[0]) / 1_048_576.0) if (rb and len(rb) > 0) else 4.45
                    est_out = miss_per_layer * slot_mib * float(cache.num_layers) / 25.0
                    self._stat_first_sample = False

        self._stat_poll_cnt += 1
        interval = 4 if self._stat_first_sample else 8
        if not self._stat_pending and (self._stat_poll_cnt % interval) == 0:
            _launch_async_read()
        return est_out

    def _select_offload_graph(self, padded: int) -> torch.cuda.CUDAGraph:
        """Select between standard, M3-c Ping-Pong, M3-b low-residency, and Hybrid 0T fast-path CUDA graphs
        with live VMM-residency + zero-sync miss-pressure gating (0 graph skips, 0-overhead bypass)."""
        cache = self.moe_offload_cache
        if cache is None or not (self.graph_map_pp or self.graph_map_lowres or self.graph_map_offload0t):
            self.std_replays += 1
            return self.graph_map[padded]

        total_e = max(1, int(getattr(cache, "num_layers", 0)) * int(getattr(cache, "num_experts", 0)))
        f_live = float(getattr(cache, "active_slots", 0)) / float(total_e)

        # Hybrid zero-bubble pure-GPU 0T fast path: stay in exact 0T (zero flag_publish/wait/combine
        # overhead) while warm hit>=92-97% (f_live >= f_min_0t and est_pcie_ms < hi_th), and flip
        # seamlessly to Hybrid CPU+PCIe whenever VMM shrinks or live miss pressure spikes (32K+ / bursts).
        if padded in self.graph_map_offload0t:
            f_min_0t = 0.34 if self._offload_f_init >= 0.42 else 0.24
            if f_live < f_min_0t:
                if self._off0t_active.get(padded, True):
                    logger.info_rank0(
                        f"Hybrid 0T fast-path gate (bs={padded}): OFF -> Hybrid (VMM shrink f_live={f_live:.3f} < {f_min_0t:.2f})"
                    )
                self._off0t_active[padded] = False
                self.std_replays += 1
                return self.graph_map[padded]
            cur_0t = self._off0t_active.get(padded, True)
            est_pcie_ms = self._poll_live_pcie_ms(cache, padded, cur_pp_on=False)
            if est_pcie_ms is not None:
                if self._offload_f_init >= 0.42:
                    if getattr(self, "_hybrid_is_noavx", False):
                        hi_th = 11.5 if padded <= 2 else 9.0
                        lo_th = 7.0 if padded <= 2 else 5.8
                    else:
                        hi_th = 8.5 if padded <= 2 else 9.5
                        lo_th = 5.5 if padded <= 2 else 6.5
                else:
                    # Mid-residency weak no-AVX B=1 (e.g. 8T/16T on ZipBF16, gate_b1=2..3):
                    # 1-2.5 misses/L (<18ms) are faster on 0T than waking slow 8T/16T CPU;
                    # only switch to Hybrid on sustained heavy misses (>=18ms, >=2.5 miss/L) or VMM shrink.
                    hi_th = 18.0
                    lo_th = 10.0
                # cur_0t=True switches OFF (to Hybrid) when est_pcie_ms >= hi_th;
                # cur_0t=False switches ON (back to 0T) when est_pcie_ms < lo_th.
                new_0t = (est_pcie_ms < hi_th) if cur_0t else (est_pcie_ms < lo_th)
                if new_0t != cur_0t:
                    logger.info_rank0(
                        f"Hybrid 0T fast-path gate (bs={padded}): {'ON (0T)' if new_0t else 'OFF (Hybrid)'} "
                        f"(f_live={f_live:.3f}, est_pcie={est_pcie_ms:.1f}ms)"
                    )
                cur_0t = new_0t
                self._off0t_active[padded] = cur_0t
            if cur_0t:
                self.off0t_replays += 1
                return self.graph_map_offload0t[padded]
            self.std_replays += 1
            return self.graph_map[padded]

        # Poll live miss pressure asynchronously when mid-res Ping-Pong or Lookahead gating is eligible.
        need_pp_poll = (padded in self.graph_map_pp) and (not self._pp_force) and (0.20 <= f_live < 0.40)
        need_lr_poll = (padded in self.graph_map_lowres) and (
            (self._offload_f_init < 0.38 and f_live >= 0.22)
            or (self._offload_f_init >= 0.38 and f_live >= 0.38)
        )
        cur_pp_on = self._pp_mid_active.get(padded, False)
        est_pcie_ms = (
            self._poll_live_pcie_ms(cache, padded, cur_pp_on=cur_pp_on)
            if (need_pp_poll or need_lr_poll)
            else None
        )

        if padded in self.graph_map_pp:
            use_pp = False
            if self._pp_force or f_live < 0.20:
                # Low-residency regime (e.g. Qwen3.8-FP8 7.1%, or deep VMM shrink <20%): always engage.
                use_pp = True
            elif f_live < 0.40:
                # Mid-residency regime (e.g. ZipBF16 29%, or 32K+ shrunk FP8): engage Ping-Pong only when
                # raw PCIe transfer (>=50ms) clearly outweighs the ~6.4ms HBM weight re-read tax over M3-b.
                if est_pcie_ms is not None:
                    new_pp_on = (est_pcie_ms >= 38.0) if cur_pp_on else (est_pcie_ms >= 50.0)
                    if new_pp_on != cur_pp_on:
                        logger.info_rank0(
                            f"Offload 0T Ping-Pong gate (bs={padded}): {'ON' if new_pp_on else 'OFF'} "
                            f"(f_live={f_live:.3f}, est_pcie={est_pcie_ms:.1f}ms)"
                        )
                    cur_pp_on = new_pp_on
                    self._pp_mid_active[padded] = cur_pp_on
                use_pp = cur_pp_on
            if use_pp:
                self.pp_replays += 1
                return self.graph_map_pp[padded]

        if padded in self.graph_map_lowres:
            if self._offload_f_init >= 0.38:
                # High-residency model (e.g. Qwen4-FP8 @ 44%): engage M3-b if VMM shrinks below 38%
                # OR if live miss pressure spikes (e.g. 32K multi-stream).
                if f_live < 0.38:
                    use_lr = True
                else:
                    cur_lr = self._lowres_active.get(padded, False)
                    if est_pcie_ms is not None:
                        hi_th = 10.5 if padded == 1 else 16.0
                        lo_th = 8.2 if padded == 1 else 12.0
                        new_lr = (est_pcie_ms >= lo_th) if cur_lr else (est_pcie_ms >= hi_th)
                        if new_lr != cur_lr:
                            logger.info_rank0(
                                f"Offload 0T Lookahead gate (bs={padded}): {'ON' if new_lr else 'OFF'} "
                                f"(f_live={f_live:.3f}, est_pcie={est_pcie_ms:.1f}ms)"
                            )
                        cur_lr = new_lr
                        self._lowres_active[padded] = cur_lr
                    use_lr = cur_lr
            else:
                # Mid-residency B=1 (e.g. Qwen4-BF16 @ 30%): bypass predictor when warm hit>=85% (compute-bound),
                # engage M3-b automatically when PCIe-bound (cold/heavy-miss B=1 >=10.5ms or VMM shrink <22%).
                if f_live < 0.22:
                    use_lr = True
                else:
                    cur_lr = self._lowres_active.get(padded, False)
                    if est_pcie_ms is not None:
                        new_lr = (est_pcie_ms >= 8.5) if cur_lr else (est_pcie_ms >= 10.5)
                        if new_lr != cur_lr:
                            logger.info_rank0(
                                f"Offload 0T Lookahead gate (bs={padded}): {'ON' if new_lr else 'OFF'} "
                                f"(f_live={f_live:.3f}, est_pcie={est_pcie_ms:.1f}ms)"
                            )
                        cur_lr = new_lr
                        self._lowres_active[padded] = cur_lr
                    use_lr = cur_lr
            if use_lr:
                self.lowres_replays += 1
                return self.graph_map_lowres[padded]

        self.std_replays += 1
        return self.graph_map[padded]

    def replay(self, batch: Batch) -> Any:
        if self.is_overflow_stale():
            self.invalidate_for_overflow()
            raise RuntimeError(
                "Captured CUDA graph invalidated by KV/index overflow slab replacement; run eager decode or recapture."
            )
        assert self.can_use_cuda_graph(batch) and self._out is not None
        self.buffer.copy_from(batch)
        padded = batch.padded_size
        g = self._select_offload_graph(padded)
        self.attn_backend.prepare_for_replay(batch)
        if self.linear_backend is not None:
            self.linear_backend.prepare_for_replay(batch)
        g.replay()
        outs = tuple(
            buf[: rows // padded * batch.size] for buf, rows in zip(self._out, self._out_rows[padded], strict=True)
        )
        return outs if self._out_is_tuple else outs[0]

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        # Drop the CUDAGraph objects (and the shared mempool they hold) AND the static
        # GraphCaptureBuffer tensors (input/out_loc/positions/...) and the output buffers (_out).
        # Dropping the references is the load-bearing step; without it a runtime rebuild's
        # free-before-alloc cannot reclaim this GPU memory. empty_cache() is left to the
        # caller / next capture (GraphRunner._capture_graphs already runs it).
        self.graph_map = {}
        self.graph_map_pp = {}
        self.graph_map_lowres = {}
        self.graph_map_offload0t = {}
        self.buffer = None
        self._out = None
        gc.collect()
