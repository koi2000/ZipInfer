"""ZipFloat-Primary Compressed-Slot BF16 MoE Integration for Qwen3.8-Flash-Next.

Opt-in via ``FREETOKEN_Q38_ZIP_BF16_MOE=1`` (default OFF; zero overhead on baseline).

Architecture (2-Blob Packed Lossless BF16 ZipFloat):
  Every BF16 expert's ``gate_up`` ([1280, 2560] BF16 = 6.250 MiB) and ``down`` ([2560, 640] BF16
  = 3.125 MiB) is encoded into a fixed-stride 16B-aligned uint8 ZipFloat blob (~4.45 MiB + ~2.25 MiB
  = ~6.70 MiB total, **1.40x lossless, 0 bit mismatches**).

  Because the 2 compressed blobs replace FreeToken's 2 raw BF16 host banks directly:
    1. ``resolve_moe_cache_auto`` automatically allocates **+40% more GPU MoE cache slots**
       (~1,950-2,050 BF16 slots across 4K..1M vs ~1,180 baseline at 4K and OOM at 256K..1M!).
    2. Every PCIe miss transfer and prefill layer stream moves **1.40x fewer bytes** automatically
       inside FreeToken's CUDA-graph-captured copy machinery!
    3. Decode (M=1) executes our register-fused ``zip_bf16_blob_moe_forward`` kernel directly over
       compressed GPU slots (**0 decompression to VRAM, 780-1,015 GB/s eff raw, CUDA-graph safe**)!
    4. Prefill (M>1) decodes staged experts in 64-expert batches (~0.6 ms/batch via
       ``zip_bf16_blob_decode_batch`` into reusable 600 MiB GPU scratch) and dispatches
       Tensor-Core grouped BF16 GEMM (0 wasted FLOPs via expert-sorted token slicing)!
    5. Disk cache lives on ``FREETOKEN_Q38_ZIP_BF16_CACHE_DIR`` (default
       ``FREETOKEN_Q38_ZIP_BF16_CACHE_DIR``, defaulting to ``~/.cache/freetoken/zf_bf16_cache``).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import safetensors
import torch
import torch.nn.functional as F

from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext
from freetoken.moe.expert_banks import ExpertBanks
from freetoken.moe.host_banks import HostBank, read_file_into
from freetoken.utils import init_logger

logger = init_logger(__name__)

_DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "freetoken", "zf_bf16_cache")
# Generous lossless fixed strides (~4.4% escape cap on top of 2.8% Qwen3.8 BF16 mean -> 1.40x lossless!)
_DEFAULT_GU_STRIDE = 4_685_824   # 4.469 MiB (vs 6.250 MiB raw = 1.399x)
_DEFAULT_DN_STRIDE = 2_359_296   # 2.250 MiB (vs 3.125 MiB raw = 1.389x)


def zip_bf16_moe_enabled() -> bool:
    from freetoken.zip_config import moe_zip_blob_enabled
    return moe_zip_blob_enabled()


def zipmp_moe_enabled() -> bool:
    from freetoken.zip_config import moe_prefill_accel_enabled
    return moe_prefill_accel_enabled()


def _cache_dir(model_path: str) -> Path:
    """Key derived BF16 banks by checkpoint metadata/shard-manifest + Python & CUDA codec source digests
    (plus optional verified checkpoint digest env var), so replacing a checkpoint or updating the codec
    invalidates stale derived banks."""
    from freetoken.zip_config import zip_cache_dir
    base = Path(os.path.expanduser(zip_cache_dir()))
    h = hashlib.sha256()
    h.update(f"zip_bf16_blob_format_v1:strides={_DEFAULT_GU_STRIDE}:{_DEFAULT_DN_STRIDE}\n".encode())
    # Hash the CUDA codec kernel source whenever present in the package tree
    for rel_cu in (
        Path(__file__).resolve().parents[1] / "kernel/csrc/zipmega/zip_q38_megakernel.cu",
    ):
        if rel_cu.is_file():
            h.update(b"zip_q38_megakernel.cu:")
            h.update(rel_cu.read_bytes())
            break
    ckpt_digest = os.getenv("ZIPINFER_CKPT_DIGEST", "").strip()
    if ckpt_digest:
        h.update(f"ckpt_digest={ckpt_digest}\n".encode())
    mpath = Path(model_path)
    if mpath.is_dir():
        for mf in ("config.json", "model.safetensors.index.json"):
            fp = mpath / mf
            if fp.is_file():
                h.update(mf.encode())
                h.update(fp.read_bytes())
        shards = sorted(mpath.glob("*.safetensors"))
        for sf in shards:
            st = sf.stat()
            h.update(f"{sf.name}:{st.st_size}:{int(st.st_mtime_ns)}\n".encode())
    else:
        h.update(os.path.abspath(model_path).encode())
    tag = h.hexdigest()[:16]
    d = base / f"q38_bf16_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pack_expert_to_blob(
    ext, w_bf16: torch.Tensor, is_gu: bool, blob_out: torch.Tensor, hidden_size: int = 2560, inter_size: int = 640
) -> int:
    """Encode one [N, K] BF16 expert on GPU into preallocated 1D uint8 GPU blob_out. Returns used bytes."""
    blk = hidden_size if is_gu else inter_size
    p8, ec, lut, eo, esc = ext.zf_encode(w_bf16.contiguous(), blk)
    if hidden_size == 2048 and inter_size == 512:
        if is_gu:
            off_p8, off_ec, off_lut, off_eo, off_esc = (
                ext.ZF_Q36_GU_OFF_P8, ext.ZF_Q36_GU_OFF_EC, ext.ZF_Q36_GU_OFF_LUT, ext.ZF_Q36_GU_OFF_EO, ext.ZF_Q36_GU_OFF_ESC
            )
        else:
            off_p8, off_ec, off_lut, off_eo, off_esc = (
                ext.ZF_Q36_DN_OFF_P8, ext.ZF_Q36_DN_OFF_EC, ext.ZF_Q36_DN_OFF_LUT, ext.ZF_Q36_DN_OFF_EO, ext.ZF_Q36_DN_OFF_ESC
            )
    elif is_gu:
        off_p8, off_ec, off_lut, off_eo, off_esc = (
            ext.ZF_GU_OFF_P8, ext.ZF_GU_OFF_EC, ext.ZF_GU_OFF_LUT, ext.ZF_GU_OFF_EO, ext.ZF_GU_OFF_ESC
        )
    else:
        off_p8, off_ec, off_lut, off_eo, off_esc = (
            ext.ZF_DN_OFF_P8, ext.ZF_DN_OFF_EC, ext.ZF_DN_OFF_LUT, ext.ZF_DN_OFF_EO, ext.ZF_DN_OFF_ESC
        )
    used = off_esc + int(esc.numel())
    assert used <= blob_out.numel(), (
        f"ZipFloat BF16 blob overflow (is_gu={is_gu}, H={hidden_size}, I={inter_size}): need {used} > stride {blob_out.numel()}"
    )
    blob_out[off_p8:off_ec].copy_(p8.view(-1))
    blob_out[off_ec:off_lut].copy_(ec.view(-1))
    blob_out[off_lut:off_eo].copy_(lut.view(-1))
    blob_out[off_eo : off_eo + eo.numel() * 4].copy_(eo.view(torch.uint8))
    if esc.numel() > 0:
        blob_out[off_esc : off_esc + esc.numel()].copy_(esc)
    return used


def _alloc_pinned_layer(num_experts: int, stride: int) -> torch.Tensor:
    return torch.empty((num_experts, stride), dtype=torch.uint8, device="cpu", pin_memory=True)


def _safetensors_tensor_offset(shard_path: str, key: str) -> tuple[int, list[int]]:
    with open(shard_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = hdr[key]
    data_start = 8 + hdr_len + int(meta["data_offsets"][0])
    return data_start, list(meta["shape"])


def _open_safetensors_raw_cpu_mmap(
    model_path: str,
    num_layers: int,
    num_experts: int,
    hidden_size: int = 2560,
    inter_size: int = 640,
) -> dict[str, list[torch.Tensor]]:
    """Zero-copy read-only mmap directly into BF16 safetensors shards for Hybrid CPU misses (0 extra disk, 0 pinned RAM!)."""
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    wmap = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
    gu_mm: list[torch.Tensor] = []
    dn_mm: list[torch.Tensor] = []
    for lid in range(num_layers):
        k_gu = f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{lid}.mlp.experts.down_proj"
        p_gu = os.path.join(model_path, wmap[k_gu])
        p_dn = os.path.join(model_path, wmap[k_dn])
        off_gu, shp_gu = _safetensors_tensor_offset(p_gu, k_gu)
        off_dn, shp_dn = _safetensors_tensor_offset(p_dn, k_dn)
        assert tuple(shp_gu) == (num_experts, 2 * inter_size, hidden_size), (lid, shp_gu)
        assert tuple(shp_dn) == (num_experts, hidden_size, inter_size), (lid, shp_dn)
        g_arr = np.memmap(p_gu, dtype=np.uint16, mode="c", offset=off_gu, shape=(num_experts, 2 * inter_size, hidden_size))
        d_arr = np.memmap(p_dn, dtype=np.uint16, mode="c", offset=off_dn, shape=(num_experts, hidden_size, inter_size))
        gu_mm.append(torch.from_numpy(g_arr).view(torch.bfloat16))
        dn_mm.append(torch.from_numpy(d_arr).view(torch.bfloat16))
    return {"gate_up": gu_mm, "down": dn_mm}


def is_zip_bf16_moe_compatible(model_path: str, hidden_size: int, inter_size: int) -> bool:
    """Return True iff the checkpoint uses the Qwen3.6/Qwen4/Flash 2-Blob BF16 MoE layout
    (H=2048/I=512 or H=2560/I=640 with packed ``model.language_model.layers.0.mlp.experts.gate_up_proj``).
    Generic BF16 MoE architectures return False so they stay on standard ``load_expert_banks``."""
    if (int(hidden_size), int(inter_size)) not in ((2048, 512), (2560, 640)):
        return False
    mp = Path(model_path)
    idx_path = mp / "model.safetensors.index.json"
    probe_key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
            return probe_key in wmap
        except Exception:
            return False
    single = mp / "model.safetensors"
    if single.is_file():
        try:
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as f:
                return probe_key in f.keys()
        except Exception:
            return False
    return False


def build_or_load_zip_bf16_banks_direct(
    model_path: str,
    num_layers: int,
    num_experts: int,
    device: torch.device,
    keep_raw_for_cpu: bool = False,
    hidden_size: int = 2560,
    inter_size: int = 640,
) -> tuple[ExpertBanks, dict[str, list[torch.Tensor]] | None]:
    """Stream-encode BF16 safetensors directly to 2-Blob ZipFloat cache (ONLY ~8 GiB RAM during encode!)
    and load ONLY the compressed pinned banks (supports Q38 H=2560,I=640 and Q36 H=2048,I=512).
    Set ``FREETOKEN_Q38_ZIP_BF16_CACHE_DIR=memory`` (or ``none``/``off``) to encode directly into
    pinned HostBanks with zero disk cache writes (ideal for disk-constrained hosts).
    """
    from freetoken.zip_config import zip_cache_dir
    cache_env = zip_cache_dir().strip().lower()
    in_memory_only = cache_env in ("memory", "none", "off", "ram")
    t0 = time.perf_counter()

    if hidden_size == 2048 and inter_size == 512:
        gu_stride = 3_063_808  # 2.922 MiB (vs 4.000 MiB raw = 1.369x, 8.0% escape headroom)
        dn_stride = 1_605_632  # 1.531 MiB (vs 2.000 MiB raw = 1.306x, 13.3% escape headroom)
    else:
        gu_stride = _DEFAULT_GU_STRIDE
        dn_stride = _DEFAULT_DN_STRIDE
    exp_gu_bytes = num_experts * gu_stride
    exp_dn_bytes = num_experts * dn_stride

    cdir = None
    missing_layers: list[int] = []
    if not in_memory_only:
        import shutil as _shutil

        cdir = _cache_dir(model_path)
        meta_path = cdir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                if meta.get("num_layers") == num_layers and meta.get("num_experts") == num_experts:
                    gu_stride = int(meta["gu_stride"])
                    dn_stride = int(meta["dn_stride"])
                    exp_gu_bytes = num_experts * gu_stride
                    exp_dn_bytes = num_experts * dn_stride
            except Exception:
                pass
        missing_layers = [
            lid for lid in range(num_layers)
            if not (
                (cdir / f"layer_{lid:02d}_gu.bin").exists()
                and (cdir / f"layer_{lid:02d}_gu.bin").stat().st_size == exp_gu_bytes
                and (cdir / f"layer_{lid:02d}_dn.bin").exists()
                and (cdir / f"layer_{lid:02d}_dn.bin").stat().st_size == exp_dn_bytes
            )
        ]
        if missing_layers:
            need_bytes = len(missing_layers) * (exp_gu_bytes + exp_dn_bytes) + 4 * (2**30)
            try:
                free_bytes = _shutil.disk_usage(cdir).free
            except OSError:
                free_bytes = 0
            if free_bytes < need_bytes:
                logger.warning_rank0(
                    f"ZipFloat-Primary BF16: disk free {free_bytes / 2**30:.1f} GiB < required "
                    f"{need_bytes / 2**30:.1f} GiB at {cdir} -> falling back to zero-disk in-memory stream!"
                )
                in_memory_only = True

    if in_memory_only:
        ext = load_zip_mega_ext()
        idx_path = os.path.join(model_path, "model.safetensors.index.json")
        wmap = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
        comp_gib = num_layers * num_experts * (gu_stride + dn_stride) / (2**30)
        logger.info_rank0(
            f"ZipFloat-Primary BF16 In-Memory Stream: encoding {num_layers}x{num_experts} experts directly "
            f"to {comp_gib:.1f} GiB pinned RAM (0 B disk cache)..."
        )
        gpu_gu_in = torch.empty((2 * inter_size, hidden_size), dtype=torch.bfloat16, device=device)
        gpu_dn_in = torch.empty((hidden_size, inter_size), dtype=torch.bfloat16, device=device)
        gpu_gu_blob = torch.empty((gu_stride,), dtype=torch.uint8, device=device)
        gpu_dn_blob = torch.empty((dn_stride,), dtype=torch.uint8, device=device)
        zf_gu_layers = [None] * num_layers  # type: ignore[list-item]
        zf_dn_layers = [None] * num_layers  # type: ignore[list-item]
        max_gu_used = 0
        max_dn_used = 0
        for lid in range(num_layers):
            k_gu = f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{lid}.mlp.experts.down_proj"
            with safetensors.safe_open(os.path.join(model_path, wmap[k_gu]), framework="pt", device="cpu") as f:
                g_raw = f.get_tensor(k_gu)
            with safetensors.safe_open(os.path.join(model_path, wmap[k_dn]), framework="pt", device="cpu") as f:
                d_raw = f.get_tensor(k_dn)
            gb = HostBank((num_experts, gu_stride), torch.uint8)
            db = HostBank((num_experts, dn_stride), torch.uint8)
            g_t = gb.tensor
            d_t = db.tensor
            for e in range(num_experts):
                gpu_gu_in.copy_(g_raw[e], non_blocking=False)
                gpu_gu_blob.zero_()
                u_g = _pack_expert_to_blob(ext, gpu_gu_in, True, gpu_gu_blob, hidden_size, inter_size)
                if u_g > max_gu_used:
                    max_gu_used = u_g
                g_t[e].copy_(gpu_gu_blob, non_blocking=False)

                gpu_dn_in.copy_(d_raw[e], non_blocking=False)
                gpu_dn_blob.zero_()
                u_d = _pack_expert_to_blob(ext, gpu_dn_in, False, gpu_dn_blob, hidden_size, inter_size)
                if u_d > max_dn_used:
                    max_dn_used = u_d
                d_t[e].copy_(gpu_dn_blob, non_blocking=False)
            del g_raw, d_raw
            gb.pin()
            db.pin()
            zf_gu_layers[lid] = gb.tensor
            zf_dn_layers[lid] = db.tensor
            if (lid + 1) % 8 == 0 or lid == num_layers - 1:
                logger.info_rank0(
                    f"  ZipFloat BF16 in-memory encoded {lid + 1}/{num_layers} layers in "
                    f"{time.perf_counter() - t0:.1f}s (max_gu={max_gu_used/2**20:.3f}/{gu_stride/2**20:.3f} MiB, "
                    f"max_dn={max_dn_used/2**20:.3f}/{dn_stride/2**20:.3f} MiB)"
                )
        del gpu_gu_in, gpu_dn_in, gpu_gu_blob, gpu_dn_blob
        gc.collect()
        torch.cuda.empty_cache()
        raw_for_cpu = (
            _open_safetensors_raw_cpu_mmap(model_path, num_layers, num_experts, hidden_size, inter_size)
            if keep_raw_for_cpu
            else None
        )
        raw_bytes_tot = num_layers * num_experts * (3 * hidden_size * inter_size) * 2
        comp_bytes_tot = num_layers * num_experts * (gu_stride + dn_stride)
        logger.info_rank0(
            f"ZipFloat-Primary BF16 MoE ready in {time.perf_counter() - t0:.1f}s (in-memory, 0 B disk): "
            f"{raw_bytes_tot/2**30:.1f} -> {comp_bytes_tot/2**30:.1f} GiB "
            f"({raw_bytes_tot/comp_bytes_tot:.3f}x lossless, +{(raw_bytes_tot/comp_bytes_tot - 1)*100:.1f}% GPU slots!)"
        )
        return (
            ExpertBanks(
                quant_format="bf16",
                sources={"gate_up": zf_gu_layers, "down": zf_dn_layers},
                gate_up_alpha=None,
                down_alpha=None,
                layer_residency=None,
                kind=None,
                kernel=None,
                layout=None,
                layer_tags=None,
            ),
            raw_for_cpu,
        )

    assert cdir is not None
    meta_path = cdir / "meta.json"

    if missing_layers:
        ext = load_zip_mega_ext()
        idx_path = os.path.join(model_path, "model.safetensors.index.json")
        wmap = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
        logger.info_rank0(
            f"ZipFloat-Primary BF16 Direct Stream: encoding {len(missing_layers)}/{num_layers} missing layers "
            f"(~8 GiB peak RAM!) -> {cdir}..."
        )
        # Single reusable CPU + GPU staging buffers (~3.4 GiB CPU + 15 MiB GPU!)
        g_stage = torch.empty((num_experts, gu_stride), dtype=torch.uint8, device="cpu")
        d_stage = torch.empty((num_experts, dn_stride), dtype=torch.uint8, device="cpu")
        gpu_gu_in = torch.empty((2 * inter_size, hidden_size), dtype=torch.bfloat16, device=device)
        gpu_dn_in = torch.empty((hidden_size, inter_size), dtype=torch.bfloat16, device=device)
        gpu_gu_blob = torch.empty((gu_stride,), dtype=torch.uint8, device=device)
        gpu_dn_blob = torch.empty((dn_stride,), dtype=torch.uint8, device=device)
        max_gu_used = 0
        max_dn_used = 0

        for idx_i, lid in enumerate(missing_layers):
            k_gu = f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{lid}.mlp.experts.down_proj"
            with safetensors.safe_open(os.path.join(model_path, wmap[k_gu]), framework="pt", device="cpu") as f:
                g_raw = f.get_tensor(k_gu)
            with safetensors.safe_open(os.path.join(model_path, wmap[k_dn]), framework="pt", device="cpu") as f:
                d_raw = f.get_tensor(k_dn)
            for e in range(num_experts):
                gpu_gu_in.copy_(g_raw[e], non_blocking=False)
                gpu_gu_blob.zero_()
                u_g = _pack_expert_to_blob(ext, gpu_gu_in, True, gpu_gu_blob, hidden_size, inter_size)
                if u_g > max_gu_used:
                    max_gu_used = u_g
                g_stage[e].copy_(gpu_gu_blob, non_blocking=False)

                gpu_dn_in.copy_(d_raw[e], non_blocking=False)
                gpu_dn_blob.zero_()
                u_d = _pack_expert_to_blob(ext, gpu_dn_in, False, gpu_dn_blob, hidden_size, inter_size)
                if u_d > max_dn_used:
                    max_dn_used = u_d
                d_stage[e].copy_(gpu_dn_blob, non_blocking=False)
            del g_raw, d_raw

            # Atomic write via .tmp -> rename so partial files never corrupt resume!
            tmp_gu = cdir / f"layer_{lid:02d}_gu.bin.tmp"
            tmp_dn = cdir / f"layer_{lid:02d}_dn.bin.tmp"
            with open(tmp_gu, "wb") as f:
                f.write(memoryview(g_stage.numpy()))
            with open(tmp_dn, "wb") as f:
                f.write(memoryview(d_stage.numpy()))
            tmp_gu.rename(cdir / f"layer_{lid:02d}_gu.bin")
            tmp_dn.rename(cdir / f"layer_{lid:02d}_dn.bin")

            if (idx_i + 1) % 8 == 0 or idx_i == len(missing_layers) - 1:
                logger.info_rank0(
                    f"  ZipFloat BF16 encoded {idx_i + 1}/{len(missing_layers)} layers (lid={lid}) in "
                    f"{time.perf_counter() - t0:.1f}s (max_gu={max_gu_used/2**20:.3f}/{gu_stride/2**20:.3f} MiB, "
                    f"max_dn={max_dn_used/2**20:.3f}/{dn_stride/2**20:.3f} MiB)"
                )

        meta_path.write_text(json.dumps({
            "num_layers": num_layers,
            "num_experts": num_experts,
            "gu_stride": gu_stride,
            "dn_stride": dn_stride,
            "max_gu_used": max_gu_used,
            "max_dn_used": max_dn_used,
        }, indent=2))
        del g_stage, d_stage, gpu_gu_in, gpu_dn_in, gpu_gu_blob, gpu_dn_blob
        gc.collect()
        torch.cuda.empty_cache()

    # Load ONLY the compressed 2-blob banks into pinned HostBanks (pin-after-fill!)
    t_load0 = time.perf_counter()
    comp_gib = num_layers * num_experts * (gu_stride + dn_stride) / (2**30)
    logger.info_rank0(
        f"ZipFloat-Primary BF16 MoE: loading {comp_gib:.1f} GiB cached 2-blob banks from {cdir} "
        f"(gu={gu_stride/2**20:.3f} MiB, dn={dn_stride/2**20:.3f} MiB)..."
    )
    zf_gu_layers: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]
    zf_dn_layers: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]

    for lid in range(num_layers):
        gb = HostBank((num_experts, gu_stride), torch.uint8)
        read_file_into(gb.memoryview(), str(cdir / f"layer_{lid:02d}_gu.bin"), workers=8)
        gb.pin()
        zf_gu_layers[lid] = gb.tensor

        db = HostBank((num_experts, dn_stride), torch.uint8)
        read_file_into(db.memoryview(), str(cdir / f"layer_{lid:02d}_dn.bin"), workers=8)
        db.pin()
        zf_dn_layers[lid] = db.tensor

    raw_for_cpu = (
        _open_safetensors_raw_cpu_mmap(model_path, num_layers, num_experts, hidden_size, inter_size)
        if keep_raw_for_cpu
        else None
    )
    raw_bytes_tot = num_layers * num_experts * (3 * hidden_size * inter_size) * 2
    comp_bytes_tot = num_layers * num_experts * (gu_stride + dn_stride)
    logger.info_rank0(
        f"ZipFloat-Primary BF16 MoE ready in {time.perf_counter() - t0:.1f}s (disk load {time.perf_counter() - t_load0:.1f}s): "
        f"{raw_bytes_tot/2**30:.1f} -> {comp_bytes_tot/2**30:.1f} GiB "
        f"({raw_bytes_tot/comp_bytes_tot:.3f}x lossless, +{(raw_bytes_tot/comp_bytes_tot - 1)*100:.1f}% GPU slots!)"
    )

    zip_banks = ExpertBanks(
        quant_format="bf16",
        sources={"gate_up": zf_gu_layers, "down": zf_dn_layers},
        gate_up_alpha=None,
        down_alpha=None,
        layer_residency=None,
        kind=None,
        kernel=None,
        layout=None,
        layer_tags=None,
    )
    return zip_banks, raw_for_cpu


def _open_raw_cpu_mmap(raw_dir: Path, num_layers: int, num_experts: int) -> dict[str, list[torch.Tensor]]:
    """Open read-only copy-on-write mmap BF16 views for CPU hybrid misses (0 pinned RAM overhead!)."""
    gu_mm: list[torch.Tensor] = []
    dn_mm: list[torch.Tensor] = []
    for lid in range(num_layers):
        g_arr = np.memmap(raw_dir / f"layer_{lid:02d}_gu.bin", dtype=np.uint16, mode="c", shape=(num_experts, 1280, 2560))
        d_arr = np.memmap(raw_dir / f"layer_{lid:02d}_dn.bin", dtype=np.uint16, mode="c", shape=(num_experts, 2560, 640))
        gu_mm.append(torch.from_numpy(g_arr).view(torch.bfloat16))
        dn_mm.append(torch.from_numpy(d_arr).view(torch.bfloat16))
    return {"gate_up": gu_mm, "down": dn_mm}


def _materialize_raw_cpu_mmap(
    cdir: Path,
    raw_gu_list: list[torch.Tensor],
    raw_dn_list: list[torch.Tensor],
    num_layers: int,
    num_experts: int,
) -> dict[str, list[torch.Tensor]]:
    """Persist raw BF16 experts to NVMe mmap files and free pinned host copies so peak RAM stays <=242 GiB."""
    raw_dir = cdir / "raw_cpu"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_ok = all(
        (raw_dir / f"layer_{lid:02d}_gu.bin").exists() and (raw_dir / f"layer_{lid:02d}_dn.bin").exists()
        for lid in range(num_layers)
    )
    if not raw_ok:
        logger.info_rank0(f"ZipFloat-Primary BF16 Hybrid: writing mmap CPU expert cache -> {raw_dir}...")
        def _dump(lid: int) -> None:
            g = raw_gu_list[lid]
            d = raw_dn_list[lid]
            with open(raw_dir / f"layer_{lid:02d}_gu.bin", "wb") as f:
                f.write(memoryview(g.contiguous().view(torch.uint16).numpy()))
            with open(raw_dir / f"layer_{lid:02d}_dn.bin", "wb") as f:
                f.write(memoryview(d.contiguous().view(torch.uint16).numpy()))
            raw_gu_list[lid] = None  # type: ignore[call-overload]
            raw_dn_list[lid] = None  # type: ignore[call-overload]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_dump, range(num_layers)))
    else:
        raw_gu_list.clear()
        raw_dn_list.clear()
    gc.collect()
    return _open_raw_cpu_mmap(raw_dir, num_layers, num_experts)


def build_or_load_zip_bf16_banks(
    raw_banks: ExpertBanks,
    model_path: str,
    device: torch.device,
    keep_raw_for_cpu: bool = False,
) -> tuple[ExpertBanks, dict[str, list[torch.Tensor]] | None]:
    """Convert raw BF16 ``ExpertBanks`` (``gate_up``, ``down``) to 2-Blob ZipFloat-Primary pinned banks.

    Caches encoded layer files under ``FREETOKEN_Q38_ZIP_BF16_CACHE_DIR`` so repeated runs load in ~20s.
    In Hybrid mode (``keep_raw_for_cpu=True``), backs CPU raw experts via NVMe mmap so pinned RAM stays
    only ~162 GiB (instead of 242+162 = 404 GiB), while Linux page cache keeps hot CPU experts in RAM.
    Returns ``(zip_banks, raw_sources_for_cpu_or_None)``.
    """
    assert raw_banks.quant_format == "bf16", f"Expected bf16 banks, got {raw_banks.quant_format}"
    raw_gu_list = raw_banks.sources["gate_up"]
    raw_dn_list = raw_banks.sources["down"]
    num_layers = len(raw_gu_list)
    num_experts = int(raw_gu_list[0].shape[0])
    assert tuple(raw_gu_list[0].shape[1:]) == (1280, 2560), f"Unexpected GU shape {raw_gu_list[0].shape}"
    assert tuple(raw_dn_list[0].shape[1:]) == (2560, 640), f"Unexpected DN shape {raw_dn_list[0].shape}"

    cdir = _cache_dir(model_path)
    meta_path = cdir / "meta.json"
    t0 = time.perf_counter()

    gu_stride = _DEFAULT_GU_STRIDE
    dn_stride = _DEFAULT_DN_STRIDE
    cache_valid = False
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if (
                meta.get("num_layers") == num_layers
                and meta.get("num_experts") == num_experts
                and all((cdir / f"layer_{l:02d}_gu.bin").exists() and (cdir / f"layer_{l:02d}_dn.bin").exists()
                        for l in range(num_layers))
            ):
                gu_stride = int(meta["gu_stride"])
                dn_stride = int(meta["dn_stride"])
                cache_valid = True
        except Exception:
            cache_valid = False

    zf_gu_layers: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]
    zf_dn_layers: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]
    raw_for_cpu: dict[str, list[torch.Tensor]] | None = None

    if cache_valid:
        logger.info_rank0(
            f"ZipFloat-Primary BF16 MoE: loading cached 2-blob banks from {cdir} "
            f"(gu={gu_stride/2**20:.3f} MiB, dn={dn_stride/2**20:.3f} MiB)..."
        )
        if keep_raw_for_cpu:
            raw_for_cpu = _materialize_raw_cpu_mmap(cdir, raw_gu_list, raw_dn_list, num_layers, num_experts)
        else:
            raw_gu_list.clear()
            raw_dn_list.clear()
            gc.collect()

        def _read_layer(lid: int) -> None:
            g_t = _alloc_pinned_layer(num_experts, gu_stride)
            d_t = _alloc_pinned_layer(num_experts, dn_stride)
            with open(cdir / f"layer_{lid:02d}_gu.bin", "rb") as f:
                f.readinto(memoryview(g_t.numpy()))
            with open(cdir / f"layer_{lid:02d}_dn.bin", "rb") as f:
                f.readinto(memoryview(d_t.numpy()))
            zf_gu_layers[lid] = g_t
            zf_dn_layers[lid] = d_t

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_read_layer, range(num_layers)))
    else:
        ext = load_zip_mega_ext()
        logger.info_rank0(
            f"ZipFloat-Primary BF16 MoE: encoding {num_layers}x{num_experts} experts on GPU -> {cdir}..."
        )
        raw_dir = cdir / "raw_cpu"
        if keep_raw_for_cpu:
            raw_dir.mkdir(parents=True, exist_ok=True)
        # GPU staging for 1 expert at a time (only 15 MiB!)
        gpu_gu_in = torch.empty((1280, 2560), dtype=torch.bfloat16, device=device)
        gpu_dn_in = torch.empty((2560, 640), dtype=torch.bfloat16, device=device)
        gpu_gu_blob = torch.empty((gu_stride,), dtype=torch.uint8, device=device)
        gpu_dn_blob = torch.empty((dn_stride,), dtype=torch.uint8, device=device)
        max_gu_used = 0
        max_dn_used = 0

        for lid in range(num_layers):
            g_raw = raw_gu_list[lid]
            d_raw = raw_dn_list[lid]
            g_host = _alloc_pinned_layer(num_experts, gu_stride)
            d_host = _alloc_pinned_layer(num_experts, dn_stride)
            for e in range(num_experts):
                gpu_gu_in.copy_(g_raw[e], non_blocking=False)
                gpu_gu_blob.zero_()
                u_g = _pack_expert_to_blob(ext, gpu_gu_in, True, gpu_gu_blob)
                if u_g > max_gu_used:
                    max_gu_used = u_g
                g_host[e].copy_(gpu_gu_blob, non_blocking=False)

                gpu_dn_in.copy_(d_raw[e], non_blocking=False)
                gpu_dn_blob.zero_()
                u_d = _pack_expert_to_blob(ext, gpu_dn_in, False, gpu_dn_blob)
                if u_d > max_dn_used:
                    max_dn_used = u_d
                d_host[e].copy_(gpu_dn_blob, non_blocking=False)

            # Persist compressed layer (and raw layer if hybrid) to local cache dir
            with open(cdir / f"layer_{lid:02d}_gu.bin", "wb") as f:
                f.write(memoryview(g_host.numpy()))
            with open(cdir / f"layer_{lid:02d}_dn.bin", "wb") as f:
                f.write(memoryview(d_host.numpy()))
            if keep_raw_for_cpu:
                with open(raw_dir / f"layer_{lid:02d}_gu.bin", "wb") as f:
                    f.write(memoryview(g_raw.contiguous().view(torch.uint16).numpy()))
                with open(raw_dir / f"layer_{lid:02d}_dn.bin", "wb") as f:
                    f.write(memoryview(d_raw.contiguous().view(torch.uint16).numpy()))

            zf_gu_layers[lid] = g_host
            zf_dn_layers[lid] = d_host
            raw_gu_list[lid] = None  # type: ignore[call-overload]
            raw_dn_list[lid] = None  # type: ignore[call-overload]
            if (lid + 1) % 8 == 0 or lid == num_layers - 1:
                logger.info_rank0(
                    f"  ZipFloat BF16 encoded {lid + 1}/{num_layers} layers in {time.perf_counter() - t0:.1f}s "
                    f"(max_gu={max_gu_used/2**20:.3f}/{gu_stride/2**20:.3f} MiB, "
                    f"max_dn={max_dn_used/2**20:.3f}/{dn_stride/2**20:.3f} MiB)"
                )

        meta_path.write_text(json.dumps({
            "num_layers": num_layers,
            "num_experts": num_experts,
            "gu_stride": gu_stride,
            "dn_stride": dn_stride,
            "max_gu_used": max_gu_used,
            "max_dn_used": max_dn_used,
        }, indent=2))
        del gpu_gu_in, gpu_dn_in, gpu_gu_blob, gpu_dn_blob
        gc.collect()
        torch.cuda.empty_cache()
        if keep_raw_for_cpu:
            raw_for_cpu = _open_raw_cpu_mmap(raw_dir, num_layers, num_experts)

    raw_bytes_tot = num_layers * num_experts * (1280 * 2560 + 2560 * 640) * 2
    comp_bytes_tot = num_layers * num_experts * (gu_stride + dn_stride)
    logger.info_rank0(
        f"ZipFloat-Primary BF16 MoE ready in {time.perf_counter() - t0:.1f}s: "
        f"{raw_bytes_tot/2**30:.1f} -> {comp_bytes_tot/2**30:.1f} GiB "
        f"({raw_bytes_tot/comp_bytes_tot:.3f}x lossless, +{(raw_bytes_tot/comp_bytes_tot - 1)*100:.1f}% GPU slots!)"
    )

    zip_banks = ExpertBanks(
        quant_format="bf16",
        sources={"gate_up": zf_gu_layers, "down": zf_dn_layers},
        gate_up_alpha=None,
        down_alpha=None,
        layer_residency=raw_banks.layer_residency,
        kind=raw_banks.kind,
        kernel=raw_banks.kernel,
        layout=raw_banks.layout,
        layer_tags=raw_banks.layer_tags,
    )
    return zip_banks, raw_for_cpu


def run_zip_bf16_blob_decode(
    cache,
    hidden_states: torch.Tensor,   # [T, 2560] bf16 (T=1 for decode, T>1 for spec verify)
    topk_weights: torch.Tensor,    # [T, topk] f32
    topk_ids: torch.Tensor,        # [T, topk] i32 (-1 = skip for hybrid CPU!)
    gu_blobs: torch.Tensor,        # [nslots, gu_stride] uint8
    dn_blobs: torch.Tensor,        # [nslots, dn_stride] uint8
) -> torch.Tensor:
    """Register-fused decode over compressed GPU ZipFloat BF16 slots (CUDA-graph safe for T=1)."""
    ext = load_zip_mega_ext()
    T = int(hidden_states.shape[0])
    H = int(hidden_states.shape[1])
    is_q36 = (H == 2048)
    I_dim = 512 if is_q36 else 640
    n_splits = 4 if is_q36 else 5
    topk = int(topk_ids.shape[-1])
    if T == 1:
        sc = getattr(cache, "_zip_bf16_dec_scratch", None)
        if sc is None:
            mid_buf = torch.empty((topk, I_dim), dtype=torch.bfloat16, device=hidden_states.device)
            out_buf = torch.empty((1, H), dtype=torch.bfloat16, device=hidden_states.device)
            f32_tmp = torch.empty((n_splits, H), dtype=torch.float32, device=hidden_states.device)
            sc = (mid_buf, out_buf, f32_tmp)
            cache._zip_bf16_dec_scratch = sc
        mid_buf, out_buf, f32_tmp = sc
        if is_q36:
            ext.zip_bf16_blob_q36_moe_gu_silu(hidden_states.view(-1), topk_ids.view(-1), gu_blobs, mid_buf)
            ext.zip_bf16_blob_q36_moe_down_splitr4(
                mid_buf, topk_ids.view(-1), topk_weights.view(-1), dn_blobs, f32_tmp, out_buf.view(-1), False
            )
        else:
            ext.zip_bf16_blob_moe_forward(
                hidden_states.view(-1),
                topk_ids.view(-1),
                topk_weights.view(-1),
                gu_blobs,
                dn_blobs,
                mid_buf,
                out_buf.view(-1),
                False,
            )
        return out_buf
    if 2 <= T <= 32 and (T * topk) <= 512:
        from freetoken.models.qwen4_exp.zip_mega_q38 import tc16_moe_enabled, verify_opt_enabled
        if verify_opt_enabled() and tc16_moe_enabled():
            from freetoken.kernel import moe_sum_reduce_triton
            map_cols = 16 if T <= 16 else 32
            pack_fn = ext.pack_unique_slots_tc16 if map_cols == 16 else ext.pack_unique_slots_tc32
            tsc_map = getattr(cache, "_zip_bf16_tc16_scratch", None)
            if tsc_map is None:
                tsc_map = {}
                cache._zip_bf16_tc16_scratch = tsc_map
            key = (T, topk, H, I_dim)
            sc_tc = tsc_map.get(key)
            if sc_tc is None:
                dev = hidden_states.device
                sc_tc = (
                    torch.empty((T * topk,), dtype=torch.int32, device=dev),
                    torch.empty((T * topk, map_cols), dtype=torch.int16, device=dev),
                    torch.empty((T * topk, I_dim), dtype=torch.bfloat16, device=dev),
                    torch.empty((T, topk, H), dtype=torch.bfloat16, device=dev),
                    torch.empty((T, H), dtype=torch.bfloat16, device=dev),
                )
                tsc_map[key] = sc_tc
            u_slots, u_map, ic2, ic3, out_buf = sc_tc
            ic3.zero_()
            pack_fn(topk_ids.contiguous(), u_slots, u_map)
            ext.zip_bf16_tc16_moe_gu_silu(hidden_states.contiguous(), gu_blobs, u_slots, u_map, ic2)
            ext.zip_bf16_tc16_moe_down(ic2, dn_blobs, topk_weights.contiguous(), u_slots, u_map, ic3)
            moe_sum_reduce_triton(ic3, out_buf)
            return out_buf
    # Multi-token verify fallback: reuse single-token scratch per row
    mid_buf = torch.empty((topk, I_dim), dtype=torch.bfloat16, device=hidden_states.device)
    out_buf = torch.empty((T, H), dtype=torch.bfloat16, device=hidden_states.device)
    f32_tmp = torch.empty((n_splits, H), dtype=torch.float32, device=hidden_states.device)
    for t in range(T):
        if is_q36:
            ext.zip_bf16_blob_q36_moe_gu_silu(hidden_states[t].contiguous(), topk_ids[t].contiguous(), gu_blobs, mid_buf)
            ext.zip_bf16_blob_q36_moe_down_splitr4(
                mid_buf, topk_ids[t].contiguous(), topk_weights[t].contiguous(), dn_blobs, f32_tmp, out_buf[t], False
            )
        else:
            ext.zip_bf16_blob_moe_forward(
                hidden_states[t].contiguous(),
                topk_ids[t].contiguous(),
                topk_weights[t].contiguous(),
                gu_blobs,
                dn_blobs,
                mid_buf,
                out_buf[t],
                False,
            )
    return out_buf


def run_zipmp_bf16_blob_prefill(
    cache,
    hidden_states: torch.Tensor,   # [T, H] bf16
    topk_weights: torch.Tensor,    # [T, topk] f32
    topk_ids: torch.Tensor,        # [T, topk] i32
    gu_blobs: torch.Tensor,        # [E, gu_stride] uint8
    dn_blobs: torch.Tensor,        # [E, dn_stride] uint8
    num_experts: int = 512,
    batch_experts: int = 16,
    peel_frac: float = 0.02,
) -> torch.Tensor:
    """Direct ZipFloat 2-Blob -> ZipMP Grouped MoE Prefill (ZERO BF16 weight scratch!).
    Pipelines async `dec_stream` (ZipFloat 2-Blob -> ZipMP batch transcode) || `main_stream`
    (Single-Launch Grouped Four-Pipe ZipMP MoE GEMM with direct sorted_tok gather & FP32 scatter-add).
    """
    from freetoken.kernel.zipmp import load_zipmp_ext

    mp_ext = load_zipmp_ext()
    dev = hidden_states.device
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    is_q36 = (H == 2048)
    I_dim = 512 if is_q36 else 640
    N_gu, K_gu = 2 * I_dim, H
    N_dn, K_dn = H, I_dim
    topk = int(topk_ids.shape[1])

    k_out_gu = max(16, ((int(round(K_gu * peel_frac)) + 15) // 16) * 16)
    k_out_dn = max(16, ((int(round(K_dn * peel_frac)) + 15) // 16) * 16)

    # Step 1: Quantize & peel hidden_states ONCE for ALL experts in this layer!
    X_hi8, X_top4, X_lo4, sX, X_out, top_idx_gu = mp_ext.peel_quantize_x_only(hidden_states.contiguous(), k_out_gu)

    # Step 2: Single sort + GPU bincount/cumsum -> 1 tiny 9-17 int D2H for group boundaries (ZERO Python tile loop!)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    tok_idx = torch.arange(T, device=dev, dtype=torch.int32).repeat_interleave(topk)
    order = torch.argsort(flat_ids)
    sorted_tok = tok_idx.index_select(0, order).contiguous()
    sorted_w = flat_w.index_select(0, order).contiguous()
    e_offs_gpu = torch.zeros((num_experts + 1,), dtype=torch.int32, device=dev)
    e_offs_gpu[1:] = torch.cumsum(
        torch.bincount(flat_ids.to(torch.int64), minlength=num_experts), dim=0
    ).to(torch.int32)

    # Reusable double-buffered ZipMP scratch (~110-160 MiB total, LESS than raw BF16 scratch!)
    be = batch_experts
    mp_sc = getattr(cache, "_zipmp_moe_pf_scratch", None)
    if mp_sc is None or mp_sc["shape"] != (be, H, I_dim, k_out_gu, k_out_dn):
        def _alloc_pack_buf(n_dim: int, k_dim: int, ko: int):
            return {
                "W_hi8":       torch.empty((be, n_dim, k_dim), dtype=torch.int8, device=dev),
                "W_lo4_sp":    torch.empty((be, n_dim, k_dim // 4), dtype=torch.uint8, device=dev),
                "W_lo4_meta":  torch.empty((be, (n_dim + 15) // 16, k_dim // 128, 32), dtype=torch.int32, device=dev),
                "W_top4_sp":   torch.empty((be, n_dim, k_dim // 4), dtype=torch.uint8, device=dev),
                "W_top4_meta": torch.empty((be, (n_dim + 15) // 16, k_dim // 128, 32), dtype=torch.int32, device=dev),
                "sW":          torch.empty((be, n_dim), dtype=torch.float32, device=dev),
                "W_out":       torch.empty((be, n_dim, ko), dtype=torch.bfloat16, device=dev),
            }
        mp_sc = {
            "shape": (be, H, I_dim, k_out_gu, k_out_dn),
            "gu": [_alloc_pack_buf(N_gu, K_gu, k_out_gu) for _ in range(2)],
            "dn": [_alloc_pack_buf(N_dn, K_dn, k_out_dn) for _ in range(2)],
            "dec_stream": torch.cuda.Stream(device=dev),
            "tile_desc": torch.empty((32768, 4), dtype=torch.int32, device=dev),
            "tile_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            "gu_out": None,
            "mid": None,
        }
        cache._zipmp_moe_pf_scratch = mp_sc

    gu_bufs = mp_sc["gu"]
    dn_bufs = mp_sc["dn"]
    dec_stream = mp_sc["dec_stream"]

    grp_edges = list(range(0, num_experts, be)) + [num_experts]
    grp_bounds = e_offs_gpu[grp_edges].cpu().tolist()
    active_groups = [
        (grp_edges[i], grp_edges[i + 1], grp_bounds[i], grp_bounds[i + 1])
        for i in range(len(grp_edges) - 1)
        if grp_bounds[i + 1] > grp_bounds[i]
    ]

    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    if not active_groups:
        return out.to(torch.bfloat16)

    max_grp_m = max(b1 - b0 for _, _, b0, b1 in active_groups)
    if mp_sc["gu_out"] is None or int(mp_sc["gu_out"].shape[0]) < max_grp_m:
        mp_sc["gu_out"] = torch.empty((max_grp_m, N_gu), dtype=torch.bfloat16, device=dev)
        mp_sc["mid"] = torch.empty((max_grp_m, I_dim), dtype=torch.bfloat16, device=dev)
    gu_out_buf = mp_sc["gu_out"]
    mid_buf = mp_sc["mid"]

    max_n_tiles = max((N_gu + 127) // 128, (N_dn + 127) // 128)
    need_td = ((max_grp_m + 63) // 64 + be) * max_n_tiles
    if int(mp_sc["tile_desc"].shape[0]) < need_td:
        mp_sc["tile_desc"] = torch.empty((need_td + 4096, 4), dtype=torch.int32, device=dev)
    tile_desc_buf = mp_sc["tile_desc"]
    tile_cnt_buf = mp_sc["tile_cnt"]

    def _transcode_group(buf_idx: int, e0: int, e1: int) -> None:
        n_e = e1 - e0
        gb = gu_bufs[buf_idx]
        db = dn_bufs[buf_idx]
        mp_ext.zf_blob_batch_to_zipmp_into(
            gu_blobs[e0:e1], top_idx_gu,
            gb["W_hi8"][:n_e], gb["W_lo4_sp"][:n_e], gb["W_lo4_meta"][:n_e],
            gb["W_top4_sp"][:n_e], gb["W_top4_meta"][:n_e], gb["sW"][:n_e], gb["W_out"][:n_e],
            N_gu, K_gu, K_gu, is_q36, True,
        )
        mp_ext.zf_blob_batch_to_zipmp_into(
            dn_blobs[e0:e1], None,
            db["W_hi8"][:n_e], db["W_lo4_sp"][:n_e], db["W_lo4_meta"][:n_e],
            db["W_top4_sp"][:n_e], db["W_top4_meta"][:n_e], db["sW"][:n_e], None,
            N_dn, K_dn, K_dn, is_q36, False,
        )

    main_stream = torch.cuda.current_stream(dev)
    single_stream = bool(getattr(cache, "_green_prefill_single_stream", False))
    if single_stream or len(active_groups) <= 1:
        for gi, (e0, e1, b0, b1) in enumerate(active_groups):
            n_e = e1 - e0
            m_grp = b1 - b0
            bn = 64 if (m_grp / max(1, n_e)) < 192.0 else 128
            st_grp = sorted_tok[b0:b1]
            sw_grp = sorted_w[b0:b1]
            gb = gu_bufs[0]
            db = dn_bufs[0]
            _transcode_group(0, e0, e1)
            mp_ext.grouped_moe_gemm_auto_tiles(
                e_offs_gpu, e0, e1, b0, tile_desc_buf, tile_cnt_buf,
                st_grp, None,
                gb["W_hi8"][:n_e], gb["W_lo4_sp"][:n_e], gb["W_top4_sp"][:n_e],
                gb["W_lo4_meta"][:n_e], gb["W_top4_meta"][:n_e], gb["sW"][:n_e], gb["W_out"][:n_e],
                X_hi8, X_lo4, X_top4, sX, X_out,
                gu_out_buf[:m_grp], None,
                N_gu, K_gu, m_grp, bn, True, False,
            )
            mp_ext.silu_and_mul(gu_out_buf[:m_grp], mid_buf[:m_grp])
            M_hi8, M_top4, M_lo4, sM, M_out, top_idx_dn = mp_ext.peel_quantize_x_only(mid_buf[:m_grp], k_out_dn)
            mp_ext.gather_w_out_batched_into(db["W_hi8"][:n_e], db["sW"][:n_e], top_idx_dn, db["W_out"][:n_e])
            mp_ext.grouped_moe_gemm_auto_tiles(
                e_offs_gpu, e0, e1, b0, tile_desc_buf, tile_cnt_buf,
                st_grp, sw_grp,
                db["W_hi8"][:n_e], db["W_lo4_sp"][:n_e], db["W_top4_sp"][:n_e],
                db["W_lo4_meta"][:n_e], db["W_top4_meta"][:n_e], db["sW"][:n_e], db["W_out"][:n_e],
                M_hi8, M_lo4, M_top4, sM, M_out,
                None, out,
                N_dn, K_dn, m_grp, bn, False, True,
            )
        return out.to(torch.bfloat16)

    dec_ready = [torch.cuda.Event(), torch.cuda.Event()]
    gemm_done = [torch.cuda.Event(), torch.cuda.Event()]
    start_ev = torch.cuda.Event()
    start_ev.record(main_stream)

    # Launch group 0 transcode immediately on dec_stream
    e0_0, e1_0, _, _ = active_groups[0]
    with torch.cuda.stream(dec_stream):
        dec_stream.wait_event(start_ev)
        _transcode_group(0, e0_0, e1_0)
        dec_ready[0].record(dec_stream)

    for gi, (e0, e1, b0, b1) in enumerate(active_groups):
        cur = gi & 1
        nxt = cur ^ 1
        n_e = e1 - e0
        m_grp = b1 - b0

        if gi + 1 < len(active_groups):
            ne0, ne1, _, _ = active_groups[gi + 1]
            with torch.cuda.stream(dec_stream):
                if gi >= 1:
                    dec_stream.wait_event(gemm_done[nxt])
                _transcode_group(nxt, ne0, ne1)
                dec_ready[nxt].record(dec_stream)

        bn = 64 if (m_grp / max(1, n_e)) < 192.0 else 128
        st_grp = sorted_tok[b0:b1]
        sw_grp = sorted_w[b0:b1]
        gb = gu_bufs[cur]
        db = dn_bufs[cur]

        main_stream.wait_event(dec_ready[cur])
        # Pass 1: Zero-Sync GPU Tile-Build + Grouped GateUp (direct sorted_tok gather from X -> gu_out_buf[:m_grp])
        mp_ext.grouped_moe_gemm_auto_tiles(
            e_offs_gpu, e0, e1, b0, tile_desc_buf, tile_cnt_buf,
            st_grp, None,
            gb["W_hi8"][:n_e], gb["W_lo4_sp"][:n_e], gb["W_top4_sp"][:n_e],
            gb["W_lo4_meta"][:n_e], gb["W_top4_meta"][:n_e], gb["sW"][:n_e], gb["W_out"][:n_e],
            X_hi8, X_lo4, X_top4, sX, X_out,
            gu_out_buf[:m_grp], None,
            N_gu, K_gu, m_grp, bn, True, False,
        )
        # Fused SiLU(gate) * up -> mid_buf[:m_grp]
        mp_ext.silu_and_mul(gu_out_buf[:m_grp], mid_buf[:m_grp])
        # Quantize mid & gather 16-32 outlier cols for down_proj
        M_hi8, M_top4, M_lo4, sM, M_out, top_idx_dn = mp_ext.peel_quantize_x_only(mid_buf[:m_grp], k_out_dn)
        mp_ext.gather_w_out_batched_into(db["W_hi8"][:n_e], db["sW"][:n_e], top_idx_dn, db["W_out"][:n_e])
        # Pass 2: Zero-Sync GPU Tile-Build + Grouped Down (fused in-epilogue router-weighted FP32 atomicAdd into out!)
        mp_ext.grouped_moe_gemm_auto_tiles(
            e_offs_gpu, e0, e1, b0, tile_desc_buf, tile_cnt_buf,
            st_grp, sw_grp,
            db["W_hi8"][:n_e], db["W_lo4_sp"][:n_e], db["W_top4_sp"][:n_e],
            db["W_lo4_meta"][:n_e], db["W_top4_meta"][:n_e], db["sW"][:n_e], db["W_out"][:n_e],
            M_hi8, M_lo4, M_top4, sM, M_out,
            None, out,
            N_dn, K_dn, m_grp, bn, False, True,
        )
        gemm_done[cur].record(main_stream)

    main_stream.wait_stream(dec_stream)
    return out.to(torch.bfloat16)


def run_zipscale_bf16_blob_prefill(
    cache,
    hidden_states: torch.Tensor,   # [T, H] bf16
    topk_weights: torch.Tensor,    # [T, topk] f32
    topk_ids: torch.Tensor,        # [T, topk] i32
    gu_blobs: torch.Tensor,        # [E, gu_stride] uint8
    dn_blobs: torch.Tensor,        # [E, dn_stride] uint8
    num_experts: int = 512,
    batch_experts: int = 32,
) -> torch.Tensor:
    """Two-Regime Adaptive ZipFloat-2-Blob Grouped MoE Prefill (SM86/SM89/SM120):
      - Regime 1 (m_avg <= 144, T = 16..4608 on Qwen4/Q3.6 & T = 16..7372 on Flash-Next):
          Single-Stage Zero-Pass0 Register-Fused ZipFloat-2-Blob -> BF16 TC (0 B weight scratch,
          0-bit lossless weight decode into BF16 MMA).
      - Regime 2 (m_avg > 144, T >= 8K / SuperBatch 16K):
          Two-Stage Pipelined ZipScale-FP16 330-TF Grouped MoE (0-bit lossless weight storage +
          near-lossless exponent-anchored FP16 TC compute with K_chunk=512 FP32 accumulation).
    """
    from freetoken.kernel.zipscale import load_zipscale_ext

    zs = load_zipscale_ext()
    dev = hidden_states.device
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    is_q36 = (H == 2048)
    I_dim = 512 if is_q36 else 640
    N_gu, K_gu = 2 * I_dim, H
    N_dn, K_dn = H, I_dim
    topk = int(topk_ids.shape[1])
    m_tot = T * topk
    m_avg = float(m_tot) / float(max(1, num_experts))

    masked_routes = bool(getattr(cache, "_active_prefill_has_masked_routes", False))
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    tok_idx = torch.arange(T, device=dev, dtype=torch.int32).repeat_interleave(topk)
    route_idx = torch.arange(m_tot, device=dev, dtype=torch.int32)
    if masked_routes:
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        flat_ids = flat_ids[valid]
        flat_w = flat_w[valid]
        tok_idx = tok_idx[valid]
        route_idx = route_idx[valid]
        m_tot = int(flat_ids.numel())
        if m_tot == 0:
            return torch.zeros((T, H), dtype=hidden_states.dtype, device=dev)
        m_avg = float(m_tot) / float(max(1, num_experts))

    # Regime 2 (SuperBatch m_avg > 288, e.g. 16K+ tokens/layer): Zero-Overhead Pipelined Triton
    # ZipScale-FP16 330-TF Grouped MoE (ZERO index_select, ZERO atomicAdd, 330T HMMA.F16.F16!).
    if m_avg > 288.0 and not masked_routes:
        from freetoken.kernel.triton.zipscale_moe import run_zero_overhead_zipscale_triton_moe

        return run_zero_overhead_zipscale_triton_moe(
            zs, cache, hidden_states, topk_weights, topk_ids, gu_blobs, dn_blobs,
            num_experts=num_experts, is_q36=is_q36, batch_experts=batch_experts,
        )

    order = torch.argsort(flat_ids)
    sorted_tok = tok_idx.index_select(0, order).contiguous()
    sorted_route = route_idx.index_select(0, order).contiguous()
    sorted_w = flat_w.index_select(0, order).contiguous()
    e_offs = torch.zeros((num_experts + 1,), dtype=torch.int32, device=dev)
    e_offs[1:] = torch.cumsum(
        torch.bincount(flat_ids.to(torch.int64), minlength=num_experts), dim=0
    ).to(torch.int32)

    # Regime 1 (m_avg <= 288, covering M=16..9K on Qwen4 and M=16..14K on Qwen3.8):
    # 1-Stage K128 Coalesced + 0-AtomicAdd OS-ZipFloat -> BF16 TC (0 B weight scratch, cos=1.000000,
    # 1.39x-1.46x faster than K64 atomicAdd across M=128..8192!).
    if m_avg <= 288.0 and (K_gu % 128 == 0) and (K_dn % 128 == 0) and hasattr(zs, "fused_zf_bf16_moe_k128_auto_tiles"):
        from freetoken.kernel import moe_sum_reduce_triton

        bm = 64 if m_avg < 40.0 else 128
        max_n_tiles = max((N_gu + 63) // 64, (N_dn + 63) // 64)
        need_td = ((m_tot + bm - 1) // bm + num_experts) * max_n_tiles
        sc1 = getattr(cache, "_zipscale_fused_moe_sc", None)
        if sc1 is None or sc1["shape"] != (H, I_dim):
            sc1 = {
                "shape": (H, I_dim),
                "tile_desc": torch.empty((max(need_td, 65536), 4), dtype=torch.int32, device=dev),
                "tile_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            }
            cache._zipscale_fused_moe_sc = sc1
        if int(sc1["tile_desc"].shape[0]) < need_td:
            sc1["tile_desc"] = torch.empty((need_td + 8192, 4), dtype=torch.int32, device=dev)
        gu_out = torch.empty((m_tot, N_gu), dtype=torch.bfloat16, device=dev)
        mid_bf = torch.empty((m_tot, I_dim), dtype=torch.bfloat16, device=dev)
        dn_out = (
            torch.zeros((T, topk, H), dtype=torch.bfloat16, device=dev)
            if masked_routes
            else torch.empty((T, topk, H), dtype=torch.bfloat16, device=dev)
        )
        zs.fused_zf_bf16_moe_k128_auto_tiles(
            e_offs, num_experts, sc1["tile_desc"], sc1["tile_cnt"],
            sorted_tok, None, None, gu_blobs, hidden_states.contiguous(),
            gu_out, N_gu, K_gu, m_tot, bm, is_q36, True, True, False,
        )
        zs.silu_mul_bf16_into(gu_out, mid_bf)
        zs.fused_zf_bf16_moe_k128_auto_tiles(
            e_offs, num_experts, sc1["tile_desc"], sc1["tile_cnt"],
            sorted_tok, sorted_route, sorted_w, dn_blobs, mid_bf,
            dn_out.view(T * topk, H), N_dn, K_dn, m_tot, bm, is_q36, False, False, True,
        )
        out_bf16 = torch.empty_like(hidden_states)
        moe_sum_reduce_triton(dn_out, out_bf16)
        return out_bf16

    out = torch.zeros((T, H), dtype=torch.float32, device=dev)

    # Fallback Regime 1 (K % 128 != 0): Single-Stage K64 Register-Fused ZipFloat-2-Blob -> BF16 TC
    if m_avg <= 144.0:
        bm = 32 if m_avg < 40.0 else 64
        max_n_tiles = max((N_gu + 63) // 64, (N_dn + 63) // 64)
        need_td = ((m_tot + bm - 1) // bm + num_experts) * max_n_tiles
        sc1 = getattr(cache, "_zipscale_fused_moe_sc", None)
        if sc1 is None or sc1["shape"] != (H, I_dim):
            sc1 = {
                "shape": (H, I_dim),
                "tile_desc": torch.empty((max(need_td, 65536), 4), dtype=torch.int32, device=dev),
                "tile_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            }
            cache._zipscale_fused_moe_sc = sc1
        if int(sc1["tile_desc"].shape[0]) < need_td:
            sc1["tile_desc"] = torch.empty((need_td + 8192, 4), dtype=torch.int32, device=dev)
        gu_out = torch.empty((m_tot, N_gu), dtype=torch.bfloat16, device=dev)
        mid_bf = torch.empty((m_tot, I_dim), dtype=torch.bfloat16, device=dev)
        zs.fused_zf_bf16_moe_auto_tiles(
            e_offs, num_experts, sc1["tile_desc"], sc1["tile_cnt"],
            sorted_tok, None, gu_blobs, hidden_states.contiguous(),
            gu_out, None, N_gu, K_gu, m_tot, bm, is_q36, True, True, False,
        )
        zs.silu_mul_bf16_into(gu_out, mid_bf)
        zs.fused_zf_bf16_moe_auto_tiles(
            e_offs, num_experts, sc1["tile_desc"], sc1["tile_cnt"],
            sorted_tok, sorted_w, dn_blobs, mid_bf,
            None, out, N_dn, K_dn, m_tot, bm, is_q36, False, False, True,
        )
        return out.to(torch.bfloat16)

    # Regime 2: Compute-bound high tokens/expert -> Two-Stage ZipScale-FP16 330-TF Grouped MoE!
    # Allocate transient double-buffered FP16 staging + intermediate activations via PyTorch's
    # caching allocator so 300-700 MiB is immediately freed back to GDN/QSA between layers!
    X_f16, e_X = zs.quantize_x(hidden_states.contiguous())
    be = batch_experts
    sc2 = getattr(cache, "_zipscale_2s_moe_sc", None)
    if sc2 is None or sc2["shape"] != (H, I_dim):
        sc2 = {
            "shape": (H, I_dim),
            "dec_stream": torch.cuda.Stream(device=dev),
            "tile_desc": torch.empty((65536, 4), dtype=torch.int32, device=dev),
            "tile_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
        }
        cache._zipscale_2s_moe_sc = sc2

    edges = list(range(0, num_experts, be)) + [num_experts]
    bounds = e_offs[edges].cpu().tolist()
    groups = [
        (edges[i], edges[i + 1], bounds[i], bounds[i + 1])
        for i in range(len(edges) - 1)
        if bounds[i + 1] > bounds[i]
    ]
    if not groups:
        return out.to(torch.bfloat16)
    max_mg = max(b1 - b0 for _, _, b0, b1 in groups)
    gu_out2 = torch.empty((max_mg, N_gu), dtype=torch.bfloat16, device=dev)
    M_f16 = torch.empty((max_mg, I_dim), dtype=torch.float16, device=dev)
    e_M = torch.empty((max_mg,), dtype=torch.int8, device=dev)
    max_nt = max((N_gu + 127) // 128, (N_dn + 127) // 128)
    need_td2 = ((max_mg + 63) // 64 + be) * max_nt
    if int(sc2["tile_desc"].shape[0]) < need_td2:
        sc2["tile_desc"] = torch.empty((need_td2 + 4096, 4), dtype=torch.int32, device=dev)

    main_stream = torch.cuda.current_stream(dev)
    single_stream = bool(getattr(cache, "_green_prefill_single_stream", False))
    dec_stream = sc2["dec_stream"]
    nbuf = 1 if (single_stream or len(groups) <= 1) else 2
    W_gu = [torch.empty((be, N_gu, K_gu), dtype=torch.float16, device=dev) for _ in range(nbuf)]
    e_gu = [torch.empty((be, N_gu), dtype=torch.int8, device=dev) for _ in range(nbuf)]
    W_dn = [torch.empty((be, N_dn, K_dn), dtype=torch.float16, device=dev) for _ in range(nbuf)]
    e_dn = [torch.empty((be, N_dn), dtype=torch.int8, device=dev) for _ in range(nbuf)]

    def _tc(bi: int, e0: int, e1: int) -> None:
        ne = e1 - e0
        zs.zf_blob_batch_to_zipscale_fp16_into(gu_blobs[e0:e1], W_gu[bi][:ne], e_gu[bi][:ne], N_gu, K_gu, is_q36, True)
        zs.zf_blob_batch_to_zipscale_fp16_into(dn_blobs[e0:e1], W_dn[bi][:ne], e_dn[bi][:ne], N_dn, K_dn, is_q36, False)

    if nbuf == 1:
        for e0, e1, b0, b1 in groups:
            ne, mg = e1 - e0, b1 - b0
            _tc(0, e0, e1)
            zs.grouped_moe_gemm_auto_tiles(
                e_offs, e0, e1, b0, sc2["tile_desc"], sc2["tile_cnt"],
                sorted_tok[b0:b1], None, W_gu[0][:ne], e_gu[0][:ne],
                X_f16, e_X, gu_out2[:mg], None, N_gu, K_gu, mg, 64, True, False,
            )
            zs.fused_silu_mul_quant_into(gu_out2[:mg], M_f16[:mg], e_M[:mg])
            zs.grouped_moe_gemm_auto_tiles(
                e_offs, e0, e1, b0, sc2["tile_desc"], sc2["tile_cnt"],
                sorted_tok[b0:b1], sorted_w[b0:b1], W_dn[0][:ne], e_dn[0][:ne],
                M_f16[:mg], e_M[:mg], None, out, N_dn, K_dn, mg, 64, False, True,
            )
        return out.to(torch.bfloat16)

    for bi in range(2):
        W_gu[bi].record_stream(dec_stream)
        e_gu[bi].record_stream(dec_stream)
        W_dn[bi].record_stream(dec_stream)
        e_dn[bi].record_stream(dec_stream)
    dec_ready = [torch.cuda.Event(), torch.cuda.Event()]
    gemm_done = [torch.cuda.Event(), torch.cuda.Event()]
    st_ev = torch.cuda.Event()
    st_ev.record(main_stream)
    with torch.cuda.stream(dec_stream):
        dec_stream.wait_event(st_ev)
        _tc(0, groups[0][0], groups[0][1])
        dec_ready[0].record(dec_stream)
    for gi, (e0, e1, b0, b1) in enumerate(groups):
        cur, nxt = gi & 1, (gi & 1) ^ 1
        ne, mg = e1 - e0, b1 - b0
        if gi + 1 < len(groups):
            with torch.cuda.stream(dec_stream):
                if gi >= 1:
                    dec_stream.wait_event(gemm_done[nxt])
                _tc(nxt, groups[gi + 1][0], groups[gi + 1][1])
                dec_ready[nxt].record(dec_stream)
        main_stream.wait_event(dec_ready[cur])
        zs.grouped_moe_gemm_auto_tiles(
            e_offs, e0, e1, b0, sc2["tile_desc"], sc2["tile_cnt"],
            sorted_tok[b0:b1], None, W_gu[cur][:ne], e_gu[cur][:ne],
            X_f16, e_X, gu_out2[:mg], None, N_gu, K_gu, mg, 64, True, False,
        )
        zs.fused_silu_mul_quant_into(gu_out2[:mg], M_f16[:mg], e_M[:mg])
        zs.grouped_moe_gemm_auto_tiles(
            e_offs, e0, e1, b0, sc2["tile_desc"], sc2["tile_cnt"],
            sorted_tok[b0:b1], sorted_w[b0:b1], W_dn[cur][:ne], e_dn[cur][:ne],
            M_f16[:mg], e_M[:mg], None, out, N_dn, K_dn, mg, 64, False, True,
        )
        gemm_done[cur].record(main_stream)
    main_stream.wait_stream(dec_stream)
    return out.to(torch.bfloat16)


def run_zip_bf16_blob_prefill(
    cache,
    hidden_states: torch.Tensor,   # [T, 2560] bf16
    topk_weights: torch.Tensor,    # [T, topk] f32
    topk_ids: torch.Tensor,        # [T, topk] i32 (0..511)
    gu_blobs: torch.Tensor,        # [512, gu_stride] uint8
    dn_blobs: torch.Tensor,        # [512, dn_stride] uint8
    num_experts: int = 512,
    batch_experts: int = 16,
) -> torch.Tensor:
    """P2-B4 Prefill MoE over compressed 256/512-expert layer blobs (0-bit lossless storage):
    - ``cmode == 'zipscale'`` (T >= 16 on SM86/SM89/SM120): Two-Regime Register-Fused BF16 /
      ZipScale-FP16 Grouped MoE (0 B weight scratch in Regime 1, 330-TF FP16 TC in Regime 2).
    - ``cmode in {'dualspw_g256', 'zipmp', 'zipmp4', '4pipe'}`` (SM80/SM90, T >= 2048):
      ZipMP-4Pipe INT8/INT4 accelerated prefill.
    - ``cmode in {'bf16', 'exact', 'zipdet'}``: exact BF16 decompressed ``fused_experts_impl``.
    """
    T = int(hidden_states.shape[0])
    if zipmp_moe_enabled() and T >= 16:
        from freetoken.zip_config import compute_prefill_mode
        dev_idx = hidden_states.device.index if hidden_states.device.type == "cuda" else None
        cmode = compute_prefill_mode(dev_idx)
        if cmode == "zipscale":
            dev_h = hidden_states.device
            avail_b = int(torch.cuda.mem_get_info(dev_h)[0]) + max(
                0, int(torch.cuda.memory_reserved(dev_h)) - int(torch.cuda.memory_allocated(dev_h))
            )
            be = 32 if avail_b >= (2600 << 20) else (16 if avail_b >= (1100 << 20) else 8)
            return run_zipscale_bf16_blob_prefill(
                cache, hidden_states, topk_weights, topk_ids, gu_blobs, dn_blobs,
                num_experts=num_experts, batch_experts=be,
            )
        if cmode in ("dualspw_g256", "zipmp", "zipmp4", "4pipe") and T >= 2048:
            free_b, _ = torch.cuda.mem_get_info(hidden_states.device)
            mp_be = 32 if free_b >= (1800 << 20) else 16
            return run_zipmp_bf16_blob_prefill(
                cache, hidden_states, topk_weights, topk_ids, gu_blobs, dn_blobs,
                num_experts=num_experts, batch_experts=mp_be,
            )
        if cmode not in ("bf16", "exact", "zipdet", "dualspw_g256", "zipmp", "zipmp4", "4pipe"):
            raise ValueError(
                f"Unsupported MoE prefill compute mode {cmode!r} "
                "(expected 'zipscale', 'dualspw_g256', 'bf16', 'exact', or 'zipdet')"
            )
    from freetoken.moe.fused import fused_experts_impl

    ext = load_zip_mega_ext()
    dev = hidden_states.device
    T, H = hidden_states.shape
    is_q36 = (H == 2048)
    I_dim = 512 if is_q36 else 640
    decode_fn = ext.zip_bf16_blob_q36_decode_batch if is_q36 else ext.zip_bf16_blob_decode_batch
    topk = topk_ids.shape[1]

    # Reusable double-buffered transient scratch (adaptive to free VRAM so 64K..1M never OOMs!)
    pbuf = getattr(cache, "_zip_bf16_pf_scratch", None)
    if pbuf is None:
        free_b, _ = torch.cuda.mem_get_info(dev)
        if free_b >= (3500 << 20):
            be, nb = batch_experts, 2         # 16 x 2
        elif free_b >= (1100 << 20):
            be, nb = 8, 2                     #  8 x 2 (full async overlap!)
        else:
            be, nb = 8, 1                     #  8 x 1 (1M Raw SL-VRAM headroom!)
        raw_gu = [torch.empty((be, 2 * I_dim, H), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
        raw_dn = [torch.empty((be, H, I_dim), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
        dec_stream = torch.cuda.Stream(device=dev) if nb == 2 else None
        pbuf = (raw_gu, raw_dn, be, nb, dec_stream)
        cache._zip_bf16_pf_scratch = pbuf
    raw_gu, raw_dn, be, nb, dec_stream = pbuf

    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    tok_idx = torch.arange(T, device=dev, dtype=torch.int64).repeat_interleave(topk)
    if getattr(cache, "_active_prefill_has_masked_routes", False):
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        flat_ids = flat_ids[valid]
        flat_w = flat_w[valid]
        tok_idx = tok_idx[valid]
        if flat_ids.numel() == 0:
            return torch.zeros((T, H), dtype=hidden_states.dtype, device=dev)

    # Single sort + single boundary searchsorted (1 tiny ~132 B D2H instead of 32 syncs!)
    order = torch.argsort(flat_ids)
    sorted_ids = flat_ids.index_select(0, order)
    sorted_tok = tok_idx.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    edges_list = list(range(0, num_experts, be)) + [num_experts]
    edges_t = torch.tensor(edges_list, dtype=sorted_ids.dtype, device=dev)
    bounds = torch.searchsorted(sorted_ids, edges_t).cpu().tolist()
    active_groups = [
        (edges_list[i], edges_list[i + 1], bounds[i], bounds[i + 1])
        for i in range(len(edges_list) - 1)
        if bounds[i + 1] > bounds[i]
    ]

    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    if not active_groups:
        return out.to(torch.bfloat16)

    main_stream = torch.cuda.current_stream(dev)
    single_stream = bool(getattr(cache, "_green_prefill_single_stream", False))
    if (not single_stream) and nb == 2 and dec_stream is not None and len(active_groups) > 1:
        dec_ready = [torch.cuda.Event(), torch.cuda.Event()]
        gemm_done = [torch.cuda.Event(), torch.cuda.Event()]
        start_ev = torch.cuda.Event()
        start_ev.record(main_stream)

        # Kick off group 0 decode on dec_stream immediately
        e0_0, e1_0, _, _ = active_groups[0]
        n0 = e1_0 - e0_0
        with torch.cuda.stream(dec_stream):
            dec_stream.wait_event(start_ev)
            decode_fn(gu_blobs[e0_0:e1_0], raw_gu[0][:n0], True)
            decode_fn(dn_blobs[e0_0:e1_0], raw_dn[0][:n0], False)
            dec_ready[0].record(dec_stream)

        for gi, (e0, e1, b0, b1) in enumerate(active_groups):
            cur = gi & 1
            nxt = cur ^ 1
            n_e = e1 - e0

            # Pipeline next group's ZipFloat decode || current group's Tensor-Core GEMM!
            if gi + 1 < len(active_groups):
                ne0, ne1, _, _ = active_groups[gi + 1]
                nn_e = ne1 - ne0
                with torch.cuda.stream(dec_stream):
                    if gi >= 1:
                        dec_stream.wait_event(gemm_done[nxt])
                    decode_fn(gu_blobs[ne0:ne1], raw_gu[nxt][:nn_e], True)
                    decode_fn(dn_blobs[ne0:ne1], raw_dn[nxt][:nn_e], False)
                    dec_ready[nxt].record(dec_stream)

            sel_tok = sorted_tok[b0:b1]
            sel_eid = (sorted_ids[b0:b1] - e0).to(torch.int32).unsqueeze(1).contiguous()
            sel_w = sorted_w[b0:b1].unsqueeze(1).contiguous()
            sel_x = hidden_states.index_select(0, sel_tok)

            main_stream.wait_event(dec_ready[cur])
            grp_out = fused_experts_impl(
                sel_x, raw_gu[cur][:n_e], raw_dn[cur][:n_e], sel_w, sel_eid,
                activation="silu", apply_router_weight_on_input=False,
            )
            gemm_done[cur].record(main_stream)
            out.index_add_(0, sel_tok, grp_out.float())
        # Ensure dec_stream is idle before caller releases staged blobs
        main_stream.wait_stream(dec_stream)
    else:
        for e0, e1, b0, b1 in active_groups:
            n_e = e1 - e0
            sel_tok = sorted_tok[b0:b1]
            sel_eid = (sorted_ids[b0:b1] - e0).to(torch.int32).unsqueeze(1).contiguous()
            sel_w = sorted_w[b0:b1].unsqueeze(1).contiguous()
            sel_x = hidden_states.index_select(0, sel_tok)
            gu_view = raw_gu[0][:n_e]
            dn_view = raw_dn[0][:n_e]
            decode_fn(gu_blobs[e0:e1], gu_view, True)
            decode_fn(dn_blobs[e0:e1], dn_view, False)
            grp_out = fused_experts_impl(
                sel_x, gu_view, dn_view, sel_w, sel_eid,
                activation="silu", apply_router_weight_on_input=False,
            )
            out.index_add_(0, sel_tok, grp_out.float())
    return out.to(torch.bfloat16)
