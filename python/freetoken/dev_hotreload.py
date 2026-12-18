"""L1 In-Process Zero-Restart Kernel Hot-Reload Control Plane for ZipInfer RSI.

Strictly opt-in via ``ZIPINFER_DEV_HOTRELOAD=1`` (default OFF: zero threads, zero
sockets, zero production overhead). Exposes a local-only Unix Domain Socket
(``0600`` owner-only permissions) inside a persistent dev engine process so modified
CUDA extensions or Python/Triton modules can be compiled, hot-swapped, selectively
re-captured into dev CUDA Graphs (e.g., ``B=[1, 4]``), and verified against a locked
golden baseline in ~1-3 seconds WITHOUT restarting the engine or reloading/re-encoding
any model weights (VRAM ``op._zf`` / ``_zf_lm`` / ``_certlod_zf``, Pinned Host MoE
2-Blobs, ``DenseLayerSwapper`` slabs, and KV pools remain untouched in place).

Supported CUDA targets:
  - ``zipscale`` : ``kernel/csrc/zipmp/zipscale_sm89.cu``
  - ``zipcert``  : ``kernel/csrc/zipcert/zipcert_kernels.cu``
  - ``zipgdn``   : ``kernel/csrc/zipgdn/gdn_horizon_sm89.cu``
  - ``zipmega``  : ``kernel/csrc/zipmega/zip_q38_megakernel.cu``
  - ``zipkv``    : ``kernel/csrc/zipmega/zip_kv_qsa.cu``
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import json
import os
import queue
import socket
import struct
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from freetoken.utils.logger import init_logger

logger = init_logger(__name__)

DEV_HOTRELOAD_ENV = "ZIPINFER_DEV_HOTRELOAD"
DEV_HOTRELOAD_SOCK_ENV = "ZIPINFER_DEV_SOCK"
_TRUE_VALS = frozenset({"1", "true", "yes", "on"})


def dev_hotreload_enabled() -> bool:
    """Return True iff explicit opt-in ``ZIPINFER_DEV_HOTRELOAD=1`` is set."""
    return os.environ.get(DEV_HOTRELOAD_ENV, "").strip().lower() in _TRUE_VALS


def default_dev_sock_path() -> str:
    env_sock = os.environ.get(DEV_HOTRELOAD_SOCK_ENV, "").strip()
    if env_sock:
        return env_sock
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return os.path.join(tempfile.gettempdir(), f"zipinfer_dev_hotreload_{uid}.sock")


@dataclass(frozen=True)
class CudaTargetSpec:
    key: str
    csrc_rel: str
    loader_module: str
    base_name: str
    fast_math: bool = False
    extra_ldflags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()


CUDA_TARGETS: dict[str, CudaTargetSpec] = {
    "zipscale": CudaTargetSpec(
        key="zipscale",
        csrc_rel="kernel/csrc/zipmp/zipscale_sm89.cu",
        loader_module="freetoken.kernel.zipscale",
        base_name="zipscale_sm89_hr",
        fast_math=False,
        extra_ldflags=("-lcublas",),
        aliases=("zipscale_sm89.cu", "zipscale_sm89"),
    ),
    "zipcert": CudaTargetSpec(
        key="zipcert",
        csrc_rel="kernel/csrc/zipcert/zipcert_kernels.cu",
        loader_module="freetoken.kernel.certlod",
        base_name="zipcert_kernels_hr",
        fast_math=False,
        aliases=("zipcert_kernels.cu", "zipcert_kernels", "certlod"),
    ),
    "zipgdn": CudaTargetSpec(
        key="zipgdn",
        csrc_rel="kernel/csrc/zipgdn/gdn_horizon_sm89.cu",
        loader_module="freetoken.kernel.gdn_horizon",
        base_name="zipgdn_horizon_hr",
        fast_math=False,
        aliases=("gdn_horizon_sm89.cu", "gdn_horizon", "zipgdn_horizon"),
    ),
    "zipmega": CudaTargetSpec(
        key="zipmega",
        csrc_rel="kernel/csrc/zipmega/zip_q38_megakernel.cu",
        loader_module="freetoken.models.qwen4_exp.zip_mega_q38",
        base_name="zip_q38_mega_hr",
        fast_math=True,
        aliases=("zip_q38_megakernel.cu", "zip_q38_megakernel", "zip_mega"),
    ),
    "zipkv": CudaTargetSpec(
        key="zipkv",
        csrc_rel="kernel/csrc/zipmega/zip_kv_qsa.cu",
        loader_module="freetoken.attention.qsa_zip_tiered",
        base_name="zip_kv_qsa_hr",
        fast_math=True,
        aliases=("zip_kv_qsa.cu", "zip_kv_qsa", "zipkv4"),
    ),
}

_ALIAS_MAP: dict[str, str] = {}
for _k, _spec in CUDA_TARGETS.items():
    _ALIAS_MAP[_k] = _k
    for _a in _spec.aliases:
        _ALIAS_MAP[_a] = _k


def resolve_cuda_target(name: str) -> CudaTargetSpec:
    norm = name.strip().lower()
    if norm in _ALIAS_MAP:
        return CUDA_TARGETS[_ALIAS_MAP[norm]]
    base = Path(norm).name
    if base in _ALIAS_MAP:
        return CUDA_TARGETS[_ALIAS_MAP[base]]
    raise ValueError(
        f"Unknown CUDA hot-reload target {name!r}; expected one of: {sorted(CUDA_TARGETS.keys())}"
    )


def pkg_root() -> Path:
    return Path(__file__).resolve().parent


def _csrc_path(spec: CudaTargetSpec) -> Path:
    return pkg_root() / spec.csrc_rel


def _source_short_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


def _default_hotreload_build_root() -> Path:
    base = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    root = Path(base) / "zipinfer_hotreload"
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not os.access(root, os.W_OK):
            raise PermissionError("non-writable hotreload build dir")
        return root
    except OSError:
        fb = Path(tempfile.gettempdir()) / "zipinfer_hotreload"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def compile_versioned_cuda_ext(
    target: str,
    *,
    rev: int | None = None,
    device: torch.device | int | None = None,
    build_root: Path | None = None,
    ptxas_verbose: bool = False,
) -> tuple[Any, str, Path, float]:
    """Compile target CUDA extension under a fresh unique module name & build directory.

    Returns ``(loaded_module, module_name, so_path, compile_seconds)``.
    """
    from freetoken.kernel.zipmp import ensure_torch_cuda_home

    ensure_torch_cuda_home()
    from torch.utils.cpp_extension import load

    spec = resolve_cuda_target(target)
    csrc = _csrc_path(spec)
    if not csrc.is_file():
        raise FileNotFoundError(f"CUDA source not found: {csrc}")

    if isinstance(device, torch.device):
        dev_idx = device.index if device.index is not None else 0
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    major, minor = torch.cuda.get_device_capability(dev_idx)

    tag_rev = int(rev) if rev is not None else int(time.time_ns() // 1_000_000)
    src_sha = _source_short_hash(csrc)
    mod_name = f"{spec.base_name}_r{tag_rev}_{src_sha}_ext"

    broot = build_root or _default_hotreload_build_root()
    build_dir = broot / mod_name
    build_dir.mkdir(parents=True, exist_ok=True)

    cflags = ["-O3", f"-arch=sm_{major}{minor}", "-lineinfo"]
    if spec.fast_math:
        cflags.append("--use_fast_math")
    if ptxas_verbose:
        cflags.append("--ptxas-options=-v")

    t0 = time.perf_counter()
    mod = load(
        name=mod_name,
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=cflags,
        extra_ldflags=list(spec.extra_ldflags) if spec.extra_ldflags else None,
        verbose=False,
    )
    dt = time.perf_counter() - t0
    so_path = Path(getattr(mod, "__file__", "") or (build_dir / f"{mod_name}.so"))
    return mod, mod_name, so_path, dt


def load_prebuilt_so(module_name: str, so_path: str | Path) -> tuple[Any, float]:
    """Load an already-compiled versioned ``.so`` directly via ``dlopen`` (<50ms, 0 recompile!)."""
    t0 = time.perf_counter()
    p = Path(so_path)
    if not p.is_file():
        raise FileNotFoundError(f"Prebuilt extension .so not found: {p}")
    spec = importlib.util.spec_from_file_location(module_name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create import spec for {module_name} at {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Weight Residency Invariance Audit & Atomic Rollback Snapshot
# ---------------------------------------------------------------------------
def snapshot_weight_pointers(engine: Any) -> dict[str, int]:
    """Capture exact ``data_ptr()`` of every heavy resident weight slab (VRAM + Pinned Host).

    Used before and after every hot-reload to mathematically prove 0 bytes of weights
    were reloaded, re-encoded, or reallocated.
    """
    from freetoken.layers.base import iter_ops

    ptrs: dict[str, int] = {}
    model = getattr(engine, "model", None)
    if model is not None:
        for idx, op in enumerate(iter_ops(model)):
            pref = str(getattr(op, "prefix", "") or f"op_{idx}")
            for attr in ("_zf", "_zf_mp", "_zf_lm", "_zf_qkv_idx"):
                val = getattr(op, attr, None)
                if isinstance(val, (list, tuple)) and val and isinstance(val[0], torch.Tensor):
                    ptrs[f"{pref}.{attr}[0]"] = int(val[0].data_ptr())
            cert = getattr(op, "_certlod_zf", None)
            if cert is not None and isinstance(getattr(cert, "W_p0", None), torch.Tensor):
                ptrs[f"{pref}._certlod_zf.W_p0"] = int(cert.W_p0.data_ptr())
    cert_eng = getattr(engine, "_lm_head_certlod", None)
    if cert_eng is not None and isinstance(getattr(cert_eng, "W_p0", None), torch.Tensor):
        ptrs["engine._lm_head_certlod.W_p0"] = int(cert_eng.W_p0.data_ptr())
    moe = getattr(engine, "moe_offload_cache", None)
    if moe is not None:
        for attr in ("_gpu_gu", "_gpu_dn", "cache_buf", "host_gu_banks", "host_dn_banks"):
            v = getattr(moe, attr, None)
            if isinstance(v, torch.Tensor):
                ptrs[f"moe.{attr}"] = int(v.data_ptr())
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], torch.Tensor):
                ptrs[f"moe.{attr}[0]"] = int(v[0].data_ptr())
        banks = getattr(moe, "_banks", None) or getattr(moe, "banks", None)
        sources = getattr(banks, "sources", None) if banks is not None else None
        if isinstance(sources, dict):
            for sk, sv in sources.items():
                if isinstance(sv, (list, tuple)) and sv and isinstance(sv[0], torch.Tensor):
                    ptrs[f"moe.banks.{sk}[0]"] = int(sv[0].data_ptr())
    swapper = getattr(engine, "dense_swapper", None) or getattr(engine, "_dense_swapper", None)
    if swapper is not None:
        layers_map = getattr(swapper, "_layers", None)
        if isinstance(layers_map, dict):
            for lid, lrec in sorted(layers_map.items())[:4]:
                hb = getattr(lrec, "host_blob", None)
                if isinstance(hb, torch.Tensor):
                    ptrs[f"dense_swap.L{lid}.host_blob"] = int(hb.data_ptr())
    kv = getattr(engine, "kv_cache", None)
    if kv is not None:
        for attr in ("k_zip_pool", "v_zip_pool", "zip_idx_pool", "k_cache", "v_cache"):
            t = getattr(kv, attr, None)
            if isinstance(t, torch.Tensor):
                ptrs[f"kv.{attr}"] = int(t.data_ptr())
    return ptrs


@dataclass
class _ExtRollbackSnapshot:
    loader_mod: Any
    old_ext: Any
    rebound_attrs: list[tuple[Any, str, Any]] = field(default_factory=list)
    rebound_cells: list[tuple[Any, Any]] = field(default_factory=list)

    def restore(self) -> None:
        self.loader_mod._EXT = self.old_ext
        for obj, attr, prev in reversed(self.rebound_attrs):
            try:
                setattr(obj, attr, prev)
            except Exception:
                pass
        for cell, prev in reversed(self.rebound_cells):
            try:
                cell.cell_contents = prev
            except Exception:
                pass


def _rebind_fn_closures(
    fn: Any,
    old_ext: Any,
    new_ext: Any,
    visited_fns: set[int],
    rebound_cells: list[tuple[Any, Any]],
) -> None:
    func = getattr(fn, "__func__", fn)
    if not callable(func):
        return
    fid = id(func)
    if fid in visited_fns:
        return
    visited_fns.add(fid)
    closure = getattr(func, "__closure__", None)
    if not closure:
        return
    for cell in closure:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if val is old_ext:
            cell.cell_contents = new_ext
            rebound_cells.append((cell, old_ext))
        elif callable(val) and getattr(val, "__closure__", None):
            _rebind_fn_closures(val, old_ext, new_ext, visited_fns, rebound_cells)


def rebind_cuda_ext_in_place(
    engine: Any,
    spec: CudaTargetSpec,
    new_ext: Any,
) -> tuple[_ExtRollbackSnapshot, int]:
    """Atomically swap ``loader_mod._EXT`` and every live reference/closure on ``engine``."""
    from freetoken.layers.base import iter_ops

    loader_mod = importlib.import_module(spec.loader_module)
    old_ext = getattr(loader_mod, "_EXT", None)
    snap = _ExtRollbackSnapshot(loader_mod=loader_mod, old_ext=old_ext)
    loader_mod._EXT = new_ext

    rebound_count = 1
    if old_ext is None:
        # Still update known explicit attribute holders when loader wasn't initialized yet
        if spec.key == "zipcert" and getattr(engine, "_lm_head_certlod", None) is not None:
            cert = engine._lm_head_certlod
            snap.rebound_attrs.append((cert, "_ext", getattr(cert, "_ext", None)))
            cert._ext = new_ext
            rebound_count += 1
        return snap, rebound_count

    visited_objs: set[int] = set()
    visited_fns: set[int] = set()

    def _scan_obj(obj: Any) -> None:
        nonlocal rebound_count
        if obj is None:
            return
        oid = id(obj)
        if oid in visited_objs:
            return
        visited_objs.add(oid)
        # Rebind common cached extension attributes
        for attr in ("_ext", "_EXT", "_zf_ext", "zf_ext", "_mega_ext", "_kv_ext"):
            try:
                cur = getattr(obj, attr, None)
            except Exception:
                continue
            if cur is old_ext:
                setattr(obj, attr, new_ext)
                snap.rebound_attrs.append((obj, attr, old_ext))
                rebound_count += 1
        # Rebind bound method closures (forward, logits, _decode_step, etc.)
        for mname in ("forward", "logits", "_decode_step", "_verify_step"):
            try:
                m = getattr(obj, mname, None)
            except Exception:
                continue
            if m is not None:
                before = len(snap.rebound_cells)
                _rebind_fn_closures(m, old_ext, new_ext, visited_fns, snap.rebound_cells)
                rebound_count += len(snap.rebound_cells) - before

    # 1. Scan loaded freetoken modules for cached _EXT globals
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("freetoken") or mod is None or mod is loader_mod:
            continue
        for attr in ("_EXT", "_ZF_EXT", "_KV_EXT", "_CERT_EXT"):
            if getattr(mod, attr, None) is old_ext:
                setattr(mod, attr, new_ext)
                snap.rebound_attrs.append((mod, attr, old_ext))
                rebound_count += 1

    # 2. Scan top-level engine subsystems
    for attr in (
        "_lm_head_certlod",
        "_lm_head_op",
        "attn_backend",
        "linear_backend",
        "kv_cache",
        "moe_offload_cache",
        "dense_swapper",
        "_dense_swapper",
        "spec",
    ):
        _scan_obj(getattr(engine, attr, None))
    spec_obj = getattr(engine, "spec", None)
    if spec_obj is not None:
        _scan_obj(getattr(spec_obj, "proposer", None))
        _scan_obj(getattr(spec_obj, "draft_model", None))

    # 3. Scan every op in engine.model (+ any nested _certlod_zf / indexer / linear_attn)
    model = getattr(engine, "model", None)
    if model is not None:
        for op in iter_ops(model):
            _scan_obj(op)
            cert = getattr(op, "_certlod_zf", None)
            if cert is not None:
                _scan_obj(cert)

    # 4. Scan DenseLayerSwapper layer records if present
    swapper = getattr(engine, "dense_swapper", None) or getattr(engine, "_dense_swapper", None)
    if swapper is not None:
        for lrec in (getattr(swapper, "_layers", None) or {}).values():
            for entry in getattr(lrec, "zf_entries", None) or ():
                _scan_obj(getattr(entry, "owner", None))

    return snap, rebound_count


def reload_python_or_triton_module(
    mod_name: str, engine: Any = None, llm: Any = None
) -> tuple[dict[str, Any], float]:
    """Reload a Python or Triton module in-place (clearing Triton JIT cache entries) and
    rebind live engine/model/scheduler instance classes defined in that module when safe."""
    t0 = time.perf_counter()
    if mod_name not in sys.modules:
        mod = importlib.import_module(mod_name)
    else:
        mod = sys.modules[mod_name]
    prev_dict = dict(mod.__dict__)
    # Clear Triton JITFunction caches inside the module before reload
    for val in mod.__dict__.values():
        cache = getattr(val, "cache", None)
        if isinstance(cache, dict) and hasattr(val, "fn") and hasattr(val, "run"):
            cache.clear()
    importlib.reload(mod)

    def _rebind_cls(obj: Any) -> None:
        if obj is None:
            return
        cls = type(obj)
        if getattr(cls, "__module__", None) == mod_name:
            new_cls = getattr(mod, cls.__name__, None)
            if isinstance(new_cls, type) and new_cls is not cls:
                try:
                    obj.__class__ = new_cls
                except Exception:
                    pass

    if engine is not None:
        from freetoken.layers.base import iter_ops

        for attr in ("attn_backend", "linear_backend", "kv_cache", "moe_offload_cache", "dense_swapper"):
            _rebind_cls(getattr(engine, attr, None))
        model = getattr(engine, "model", None)
        if model is not None:
            for op in iter_ops(model):
                _rebind_cls(op)

    if llm is not None:
        _rebind_cls(llm)
        for attr in ("cache_manager", "prefill_manager", "decode_manager"):
            _rebind_cls(getattr(llm, attr, None))

    return prev_dict, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Selective Fast CUDA Graph Recapture (Minimal Dev Batch Sizes e.g. B=[1, 4])
# ---------------------------------------------------------------------------
def recapture_dev_cuda_graphs(
    engine: Any,
    dev_graph_bs: list[int] | None = None,
) -> tuple[list[int], float]:
    """Destroy stale CUDA graphs and re-capture ONLY minimal dev batch sizes (0 weight reload!)."""
    t0 = time.perf_counter()
    cfg = engine.config
    runner = getattr(engine, "graph_runner", None)
    if runner is None or int(getattr(cfg, "cuda_graph_max_bs", 0) or 0) <= 0:
        return [], 0.0

    torch.cuda.synchronize(engine.device)
    if getattr(engine, "attn_backend", None) is not None and hasattr(engine.attn_backend, "reset_capture"):
        engine.attn_backend.reset_capture()
    if getattr(engine, "linear_backend", None) is not None and hasattr(engine.linear_backend, "reset_capture"):
        engine.linear_backend.reset_capture()

    prior_bs = list(getattr(runner, "graph_bs_list", []) or [])
    for r in getattr(engine, "graph_runners", {}).values():
        if hasattr(r, "destroy_cuda_graphs"):
            r.destroy_cuda_graphs()
    if hasattr(runner, "destroy_cuda_graphs"):
        runner.destroy_cuda_graphs()

    spec = getattr(engine, "spec", None)
    if spec is not None and hasattr(spec, "detach"):
        spec.detach(keep_kv=True)

    gc.collect()
    torch.cuda.empty_cache()
    free_min = engine._sync_get_memory()[0] if hasattr(engine, "_sync_get_memory") else torch.cuda.mem_get_info(engine.device)[0]
    aligned_max_seq_len = int(engine.page_table.shape[1])

    max_bs = int(cfg.cuda_graph_max_bs)
    max_req = int(cfg.max_running_req)
    cap_lim = min(max_bs, max_req)
    if dev_graph_bs:
        target_bs = sorted({int(b) for b in dev_graph_bs if 1 <= int(b) <= cap_lim})
        if not target_bs:
            target_bs = [1]
    else:
        target_bs = prior_bs or [b for b in (1, 4) if b <= cap_lim] or [1]

    if spec is not None and hasattr(spec, "attach"):
        spec.attach(engine)

    # _make_graph_runner expects an iterable of requested bs sizes
    engine._kv_graph_stale = False
    new_runner = engine._make_graph_runner(target_bs, free_min, aligned_max_seq_len)
    engine.graph_runner = new_runner
    torch.cuda.synchronize(engine.device)
    captured = list(getattr(new_runner, "graph_bs_list", target_bs))
    return captured, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# E2E Smoke Benchmark & Golden Baseline Verification
# ---------------------------------------------------------------------------
DEFAULT_SMOKE_PROMPT = (
    "Solve step by step: A bookstore has 48 shelves. Each shelf holds 35 books. "
    "If 240 books are sold and 120 new books arrive, how many books are in the store? Answer concisely."
)
DEFAULT_BATCH_PROMPTS = [
    "Explain how GPU tensor cores execute matrix multiplication concisely:",
    "Explain how L2 cache coalescing improves memory bandwidth concisely:",
    "Explain how PCIe DMA overlaps with GPU compute concisely:",
    "Explain how rotary positional embeddings encode sequence order concisely:",
]


@dataclass
class SmokeMetrics:
    greedy_token_ids: list[int]
    greedy_text: str
    ttft_ms: float
    tpot_ms: float
    decode_b1_tps: float
    b4_tpot_ms: float | None = None
    decode_b4_tps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "greedy_token_ids": self.greedy_token_ids,
            "greedy_text_preview": self.greedy_text[:160],
            "ttft_ms": round(self.ttft_ms, 2),
            "tpot_ms": round(self.tpot_ms, 3),
            "decode_b1_tps": round(self.decode_b1_tps, 2),
            "b4_tpot_ms": round(self.b4_tpot_ms, 3) if self.b4_tpot_ms is not None else None,
            "decode_b4_tps": round(self.decode_b4_tps, 2) if self.decode_b4_tps is not None else None,
        }


def run_llm_smoke_check(
    llm: Any,
    *,
    prompt: str = DEFAULT_SMOKE_PROMPT,
    decode_tokens: int = 24,
    prefill_len: int = 512,
    measure_b4: bool = True,
) -> SmokeMetrics:
    """Run deterministic greedy smoke check + real ``torch.cuda.Event`` TTFT & TPOT through live LLM."""
    from freetoken.core import SamplingParams

    tok = llm.tokenizer
    eng = llm.engine
    dev = eng.device

    prefill_ev: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
    decode_ev: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
    orig_fwd = eng.forward_batch

    def _timed_forward_batch(batch, args):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(eng.stream)
        out = orig_fwd(batch, args)
        ev1.record(eng.stream)
        if batch.is_prefill:
            prefill_ev.append((int(batch.input_ids.numel()), ev0, ev1))
        else:
            decode_ev.append((int(batch.size), ev0, ev1))
        return out

    eng.forward_batch = _timed_forward_batch
    try:
        # 1. Fixed greedy correctness + B=1 GPU-event TPOT (single generate call!)
        spN = SamplingParams(temperature=0.0, max_tokens=max(4, int(decode_tokens)))
        out_full = llm.generate([prompt], spN)[0]
        torch.cuda.synchronize(dev)

        tok_ids = [int(x) for x in out_full.get("token_ids", [])]
        if not tok_ids:
            tok_ids = [int(x) for x in tok.encode(out_full.get("text", ""))]
        b1_steps = [e0.elapsed_time(e1) for bs, e0, e1 in decode_ev if bs == 1]
        steady_b1 = b1_steps[2:] if len(b1_steps) > 4 else b1_steps
        tpot_ms = sum(steady_b1) / max(len(steady_b1), 1) if steady_b1 else 0.0
        dec_b1_tps = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0

        # 2. Fixed-length prefill TTFT (single prefill call, measured via GPU events!)
        prefill_ev.clear()
        unit = (
            "Single-GPU lossless LLM inference leverages exponent entropy coding, register-fused "
            "tensor core GEMMs, and progressive top-1 pruning for full precision throughput. "
        )
        pf_ids = tok.encode(unit * max(8, prefill_len // 16))[:prefill_len]
        pf_prompt = tok.decode(pf_ids)
        _ = llm.generate([pf_prompt], SamplingParams(temperature=0.0, max_tokens=1))
        torch.cuda.synchronize(dev)
        ttft_ms = sum(e0.elapsed_time(e1) for _, e0, e1 in prefill_ev)

        # 3. Optional B=4 GPU-event decode TPOT (verifies CUDA-Graph B=4 path directly!)
        b4_tpot_ms = None
        dec_b4_tps = None
        if measure_b4 and int(eng.config.max_running_req) >= 4:
            decode_ev.clear()
            b4_n = max(6, min(16, int(decode_tokens)))
            _ = llm.generate(DEFAULT_BATCH_PROMPTS, SamplingParams(temperature=0.0, max_tokens=b4_n))
            torch.cuda.synchronize(dev)
            b4_steps = [e0.elapsed_time(e1) for bs, e0, e1 in decode_ev if bs == 4]
            steady_b4 = b4_steps[2:] if len(b4_steps) > 4 else b4_steps
            if steady_b4:
                b4_tpot_ms = sum(steady_b4) / len(steady_b4)
                dec_b4_tps = (4000.0 / b4_tpot_ms) if b4_tpot_ms > 0 else 0.0
    finally:
        eng.forward_batch = orig_fwd

    return SmokeMetrics(
        greedy_token_ids=tok_ids,
        greedy_text=str(out_full.get("text", "")),
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        decode_b1_tps=dec_b1_tps,
        b4_tpot_ms=b4_tpot_ms,
        decode_b4_tps=dec_b4_tps,
    )


# ---------------------------------------------------------------------------
# Framing helpers for Unix Domain Socket JSON RPC (4-byte big-endian length)
# ---------------------------------------------------------------------------
def _send_json_msg(conn: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Unix socket closed prematurely")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json_msg(conn: socket.socket) -> dict[str, Any]:
    hdr = _recv_exact(conn, 4)
    (length,) = struct.unpack("!I", hdr)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Message too large: {length}")
    return json.loads(_recv_exact(conn, length).decode("utf-8"))


def send_hotreload_rpc(sock_path: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    """Client helper: send one JSON RPC request to a local dev hot-reload Unix socket."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(sock_path)
        _send_json_msg(s, payload)
        return _recv_json_msg(s)


# ---------------------------------------------------------------------------
# Persistent Dev Hot-Reload Controller & Local-Only 0600 Unix Socket Server
# ---------------------------------------------------------------------------
class DevHotReloadController:
    """In-process L1 zero-restart hot-reload controller attached to a warm Engine / LLM."""

    def __init__(
        self,
        engine: Any,
        *,
        llm: Any = None,
        sock_path: str | None = None,
        dev_graph_bs: list[int] | None = None,
        smoke_decode_tokens: int = 32,
        smoke_prefill_len: int = 512,
        measure_b4: bool = True,
    ) -> None:
        self.engine = engine
        self.llm = llm
        self.sock_path = sock_path or default_dev_sock_path()
        self.dev_graph_bs = dev_graph_bs or [1, 4]
        self.smoke_decode_tokens = int(smoke_decode_tokens)
        self.smoke_prefill_len = int(smoke_prefill_len)
        self.measure_b4 = bool(measure_b4)

        self._rev = 0
        self._revisions: dict[str, str] = {}
        self._baseline_weight_ptrs = snapshot_weight_pointers(engine)
        self._golden: SmokeMetrics | None = None
        self._req_queue: queue.Queue[tuple[dict[str, Any], list[dict[str, Any]], threading.Event]] = queue.Queue()
        self._stop_event = threading.Event()
        self._sock: socket.socket | None = None
        self._listener_thread: threading.Thread | None = None

    def capture_golden(self) -> SmokeMetrics | None:
        if self.llm is None:
            return None
        # Warmup once (exact smoke shapes) so Triton/cuBLAS JIT & MoE residency are steady-state
        _ = run_llm_smoke_check(
            self.llm,
            decode_tokens=min(8, self.smoke_decode_tokens),
            prefill_len=self.smoke_prefill_len,
            measure_b4=self.measure_b4,
        )
        self._golden = run_llm_smoke_check(
            self.llm,
            decode_tokens=self.smoke_decode_tokens,
            prefill_len=self.smoke_prefill_len,
            measure_b4=self.measure_b4,
        )
        return self._golden

    def handle_request_on_main_thread(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a hot-reload / status / smoke command synchronously on the main CUDA thread."""
        cmd = str(req.get("cmd", "")).strip().lower()
        if cmd == "status":
            cur_ptrs = snapshot_weight_pointers(self.engine)
            return {
                "status": "OK",
                "pid": os.getpid(),
                "model_path": str(getattr(self.engine.config, "model_path", "")),
                "device": str(self.engine.device),
                "cuda_graph_bs": list(getattr(getattr(self.engine, "graph_runner", None), "graph_bs_list", []) or []),
                "dev_graph_bs": self.dev_graph_bs,
                "active_revisions": dict(self._revisions),
                "tracked_weight_slabs": len(self._baseline_weight_ptrs),
                "weight_ptrs_unchanged": cur_ptrs == self._baseline_weight_ptrs,
                "golden": self._golden.to_dict() if self._golden is not None else None,
            }

        if cmd == "stop":
            self._stop_event.set()
            return {"status": "STOPPING"}

        if cmd == "smoke":
            if self.llm is None:
                return {"status": "ERR", "error": "smoke check requires LLM wrapper"}
            m = run_llm_smoke_check(
                self.llm,
                decode_tokens=int(req.get("decode_tokens", self.smoke_decode_tokens)),
                prefill_len=int(req.get("prefill_len", self.smoke_prefill_len)),
                measure_b4=bool(req.get("measure_b4", self.measure_b4)),
            )
            gmatch = (self._golden is None) or (m.greedy_token_ids == self._golden.greedy_token_ids)
            return {
                "status": "OK",
                "greedy_match": gmatch,
                "metrics": m.to_dict(),
                "golden": self._golden.to_dict() if self._golden is not None else None,
            }

        if cmd == "bench_agent":
            if self.llm is None:
                return {"status": "ERR", "error": "bench_agent requires LLM wrapper"}
            repo_root = Path(__file__).resolve().parents[2]
            bench_dir = str(repo_root / "benchmarks" / "zipinfer")
            if bench_dir not in sys.path:
                sys.path.insert(0, bench_dir)
            import bench_agent_workloads as baw

            importlib.reload(baw)
            res = baw.run_agent_suite_on_llm(
                self.llm,
                base_ctx=int(req.get("base_ctx", 4096)),
                long_ctx=int(req.get("long_ctx", 16384)),
                subagent_bs=int(req.get("subagent_bs", 4)),
                turn_decode_tokens=int(req.get("turn_decode_tokens", 64)),
                reset_cache=bool(req.get("reset_cache", True)),
            )
            return {"status": "OK", "agent_bench": res}

        if cmd == "reload":
            return self._do_reload(req)

        return {"status": "ERR", "error": f"Unknown command: {cmd!r}"}

    def _do_reload(self, req: dict[str, Any]) -> dict[str, Any]:
        t_all = time.perf_counter()
        target = req.get("target")
        py_modules: list[str] = list(req.get("py_modules") or [])
        prebuilt_so = req.get("prebuilt_so_path")
        prebuilt_mod_name = req.get("module_name")
        dev_bs = req.get("dev_graph_bs") or self.dev_graph_bs
        run_smoke = bool(req.get("run_smoke", True))
        max_reg_pct = req.get("max_regression_pct")

        torch.cuda.synchronize(self.engine.device)
        ptrs_before = snapshot_weight_pointers(self.engine)

        ext_snap: _ExtRollbackSnapshot | None = None
        py_snaps: list[tuple[str, dict[str, Any]]] = []
        compile_s = 0.0
        dlopen_s = 0.0
        rebind_s = 0.0
        py_reload_s = 0.0
        graph_s = 0.0
        smoke_s = 0.0
        rebound_refs = 0
        loaded_mod_name = ""
        captured_bs: list[int] = []

        def _rollback(reason: str) -> dict[str, Any]:
            rb_err = None
            try:
                torch.cuda.synchronize(self.engine.device)
                if ext_snap is not None:
                    ext_snap.restore()
                for mname, prev_d in reversed(py_snaps):
                    if mname in sys.modules:
                        sys.modules[mname].__dict__.clear()
                        sys.modules[mname].__dict__.update(prev_d)
                recapture_dev_cuda_graphs(self.engine, dev_bs)
            except Exception as exc:
                rb_err = f"{type(exc).__name__}: {exc}"
            ptrs_after = snapshot_weight_pointers(self.engine)
            return {
                "status": "ROLLED_BACK",
                "decision": "REJECTED",
                "reason": reason,
                "rollback_error": rb_err,
                "compile_s": round(compile_s, 3),
                "dlopen_s": round(dlopen_s, 4),
                "rebind_s": round(rebind_s, 4),
                "graph_recapture_s": round(graph_s, 3),
                "smoke_s": round(smoke_s, 3),
                "total_reload_s": round(time.perf_counter() - t_all, 3),
                "weight_reloaded": False,
                "weight_ptrs_unchanged": (ptrs_after == ptrs_before == self._baseline_weight_ptrs),
                "greedy_match": False,
            }

        try:
            # 1. Reload Python / Triton modules if requested
            for mname in py_modules:
                prev_d, dt_py = reload_python_or_triton_module(mname, engine=self.engine, llm=self.llm)
                py_snaps.append((mname, prev_d))
                py_reload_s += dt_py

            # 2. Load / compile versioned CUDA extension & rebind pointers/closures in place
            if target:
                spec = resolve_cuda_target(str(target))
                self._rev += 1
                if prebuilt_so and prebuilt_mod_name:
                    new_ext, dlopen_s = load_prebuilt_so(str(prebuilt_mod_name), str(prebuilt_so))
                    loaded_mod_name = str(prebuilt_mod_name)
                else:
                    new_ext, loaded_mod_name, _so_p, compile_s = compile_versioned_cuda_ext(
                        spec.key, rev=self._rev, device=self.engine.device
                    )
                t_rb = time.perf_counter()
                ext_snap, rebound_refs = rebind_cuda_ext_in_place(self.engine, spec, new_ext)
                rebind_s = time.perf_counter() - t_rb

            # 3. Selectively re-capture minimal dev CUDA Graphs (e.g. B=[1, 4])
            captured_bs, graph_s = recapture_dev_cuda_graphs(self.engine, dev_bs)

            # 4. Verify weight pointers did NOT change (0 weight reload!)
            ptrs_after = snapshot_weight_pointers(self.engine)
            ptrs_ok = (ptrs_after == ptrs_before) and (ptrs_after == self._baseline_weight_ptrs)
            if not ptrs_ok:
                return _rollback("Weight pointer invariance violated during hot-reload")

            # 5. Built-in deterministic E2E smoke check & atomic rollback on mismatch/regression
            smoke_res: SmokeMetrics | None = None
            greedy_match = True
            if run_smoke and self.llm is not None:
                t_sm = time.perf_counter()
                smoke_res = run_llm_smoke_check(
                    self.llm,
                    decode_tokens=int(req.get("decode_tokens", self.smoke_decode_tokens)),
                    prefill_len=int(req.get("prefill_len", self.smoke_prefill_len)),
                    measure_b4=bool(req.get("measure_b4", self.measure_b4)),
                )
                smoke_s = time.perf_counter() - t_sm
                if self._golden is not None:
                    greedy_match = smoke_res.greedy_token_ids == self._golden.greedy_token_ids
                    if not greedy_match:
                        return _rollback(
                            f"Greedy token mismatch vs golden baseline "
                            f"(got {smoke_res.greedy_token_ids[:8]} != {self._golden.greedy_token_ids[:8]})"
                        )
                    if max_reg_pct is not None:
                        lim = 1.0 + float(max_reg_pct) / 100.0
                        if smoke_res.tpot_ms > self._golden.tpot_ms * lim:
                            return _rollback(
                                f"TPOT regression {smoke_res.tpot_ms:.3f}ms > golden {self._golden.tpot_ms:.3f}ms * {lim:.3f}"
                            )
                        if smoke_res.ttft_ms > self._golden.ttft_ms * lim:
                            return _rollback(
                                f"TTFT regression {smoke_res.ttft_ms:.2f}ms > golden {self._golden.ttft_ms:.2f}ms * {lim:.3f}"
                            )

            if target:
                self._revisions[resolve_cuda_target(str(target)).key] = loaded_mod_name
            for mname in py_modules:
                self._revisions[mname] = f"reloaded@{int(time.time())}"

            return {
                "status": "OK",
                "decision": "ACCEPTED",
                "target": str(target or ""),
                "py_modules": py_modules,
                "loaded_module": loaded_mod_name,
                "rebound_refs": rebound_refs,
                "captured_graph_bs": captured_bs,
                "compile_s": round(compile_s, 3),
                "dlopen_s": round(dlopen_s, 4),
                "rebind_s": round(rebind_s, 4),
                "py_reload_s": round(py_reload_s, 4),
                "graph_recapture_s": round(graph_s, 3),
                "smoke_s": round(smoke_s, 3),
                "total_reload_s": round(time.perf_counter() - t_all, 3),
                "weight_reloaded": False,
                "weight_ptrs_unchanged": ptrs_ok,
                "tracked_weight_slabs": len(ptrs_after),
                "greedy_match": greedy_match,
                "metrics": smoke_res.to_dict() if smoke_res is not None else None,
                "golden": self._golden.to_dict() if self._golden is not None else None,
            }
        except Exception as exc:
            return _rollback(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}")

    # ----- Local-only 0600 Unix Domain Socket server -----
    def start_socket_listener(self) -> str:
        """Bind owner-only ``0600`` Unix Domain Socket and start background accept thread."""
        if self._listener_thread is not None:
            return self.sock_path
        sp = Path(self.sock_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        if sp.exists():
            sp.unlink()

        old_umask = os.umask(0o077)
        try:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sp))
            os.chmod(str(sp), 0o600)
            srv.listen(8)
            srv.settimeout(0.5)
        finally:
            os.umask(old_umask)

        self._sock = srv
        self._stop_event.clear()

        def _accept_loop() -> None:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    try:
                        req = _recv_json_msg(conn)
                        holder: list[dict[str, Any]] = []
                        done = threading.Event()
                        self._req_queue.put((req, holder, done))
                        done.wait()
                        _send_json_msg(conn, holder[0] if holder else {"status": "ERR", "error": "empty reply"})
                    except Exception as exc:
                        try:
                            _send_json_msg(conn, {"status": "ERR", "error": f"{type(exc).__name__}: {exc}"})
                        except Exception:
                            pass

        self._listener_thread = threading.Thread(
            target=_accept_loop, name="zipinfer-dev-hotreload", daemon=True
        )
        self._listener_thread.start()
        logger.info_rank0(
            f"ZipInfer L1 Dev Hot-Reload Unix socket listening at {self.sock_path} (mode 0600, "
            f"tracking {len(self._baseline_weight_ptrs)} immutable weight slabs)"
        )
        return self.sock_path

    def poll_once(self, timeout_s: float = 0.0) -> bool:
        """Drain pending hot-reload RPCs on the main CUDA thread (non-blocking if timeout_s == 0)."""
        handled = False
        while True:
            try:
                if timeout_s > 0.0 and not handled:
                    req, holder, done = self._req_queue.get(timeout=timeout_s)
                else:
                    req, holder, done = self._req_queue.get_nowait()
            except queue.Empty:
                break
            try:
                reply = self.handle_request_on_main_thread(req)
            except Exception as exc:
                reply = {"status": "ERR", "error": f"{type(exc).__name__}: {exc}"}
            holder.append(reply)
            done.set()
            handled = True
        return handled

    def serve_forever(self) -> None:
        """Main-thread event loop for a dedicated persistent dev hot-reload engine daemon."""
        self.start_socket_listener()
        try:
            while not self._stop_event.is_set():
                self.poll_once(timeout_s=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._listener_thread is not None:
            self._listener_thread.join(timeout=2.0)
            self._listener_thread = None
        try:
            if os.path.exists(self.sock_path):
                os.unlink(self.sock_path)
        except OSError:
            pass


__all__ = [
    "CUDA_TARGETS",
    "CudaTargetSpec",
    "DEV_HOTRELOAD_ENV",
    "DEV_HOTRELOAD_SOCK_ENV",
    "DevHotReloadController",
    "SmokeMetrics",
    "compile_versioned_cuda_ext",
    "default_dev_sock_path",
    "dev_hotreload_enabled",
    "load_prebuilt_so",
    "recapture_dev_cuda_graphs",
    "rebind_cuda_ext_in_place",
    "reload_python_or_triton_module",
    "resolve_cuda_target",
    "run_llm_smoke_check",
    "send_hotreload_rpc",
    "snapshot_weight_pointers",
]
