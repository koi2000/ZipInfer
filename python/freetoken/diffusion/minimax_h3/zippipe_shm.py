"""Python wrapper & singleton cache for ZipPipe-SHM full-duplex DMA 2-GPU ring exchange."""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_MOD = None
_RINGS: dict[tuple[int, int, int, int], object] = {}
_CPP_PATH = os.path.join(_CSRC_DIR, "zippipe_shm_ring.cpp")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "zippipe_shm_ring")


def get_shm_ring_mod():
    global _MOD
    if _MOD is not None:
        return _MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    _MOD = load(
        name="zippipe_shm_ring_ext",
        sources=[_CPP_PATH],
        extra_cflags=["-O3", cpp_std, "-pthread"],
        extra_ldflags=["-lrt", "-pthread"],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _MOD


def get_shm_ring(ring_pg, rank: int, slot_bytes: int = 512 * 1024 * 1024, num_chunks: int = 8):
    """Create or fetch a synchronized 2-GPU ZipPipeShmRing bound to this process group and geometry."""
    key = (id(ring_pg), int(rank), int(slot_bytes), int(num_chunks))
    if key in _RINGS:
        return _RINGS[key]
    mod = get_shm_ring_mod()
    # Rank 0 generates a unique shm name and broadcasts it via ring_pg so both ranks open the exact same segment!
    tag = [f"/zippipe_ring_{os.getpid()}_{rank}_{len(_RINGS)}"] if rank == 0 else [None]
    torch.distributed.broadcast_object_list(tag, src=torch.distributed.get_global_rank(ring_pg, 0), group=ring_pg)
    shm_name = tag[0]
    # Rank 0 creates & zeroes header first; barrier ensures rank 1 opens after ftruncate + header zero!
    if rank == 0:
        ring = mod.ZipPipeShmRing(shm_name, rank, slot_bytes, num_chunks)
        torch.distributed.barrier(group=ring_pg)
    else:
        torch.distributed.barrier(group=ring_pg)
        ring = mod.ZipPipeShmRing(shm_name, rank, slot_bytes, num_chunks)
    torch.distributed.barrier(group=ring_pg)
    _RINGS[key] = ring
    return ring
