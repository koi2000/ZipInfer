"""Microbenchmark the multi-bank compressed-row H2D copy in situ.

Allocates the real ZipFloat row strides (gate_up 2,953,216 B, down 1,478,656 B),
pinned host banks, and times fast_index_copy_multi (old) vs the pipelined variant
(4 loads in flight), both solo and under a saturating GEMM on another stream.
"""
from __future__ import annotations

import argparse

import torch

from freetoken.kernel.fast_index_copy import (
    fast_index_copy_multi_jit,
    fast_index_copy_multi_pipe_jit,
)

STRIDES = {"gate_up": 2953216, "down": 1478656}
KERNELS = {"old": fast_index_copy_multi_jit, "pipe": fast_index_copy_multi_pipe_jit}


def build(rows: int, dev):
    host = {name: torch.empty((rows, stride), dtype=torch.uint8, pin_memory=True)
            for name, stride in STRIDES.items()}
    for t in host.values():
        t.fill_(1)
    dst = {name: torch.empty((64, stride), dtype=torch.uint8, device=dev)
           for name, stride in STRIDES.items()}
    dst_ptrs = torch.tensor([dst[n].data_ptr() for n in STRIDES], dtype=torch.int64, device=dev)
    src_ptrs = torch.tensor([host[n].data_ptr() for n in STRIDES], dtype=torch.int64, device=dev)
    feat = torch.tensor([STRIDES[n] for n in STRIDES], dtype=torch.int64, device=dev)
    idx = torch.arange(64, dtype=torch.int32, device=dev)
    return host, dst, dst_ptrs, src_ptrs, feat, idx


def timed(fn, iters=30):
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters * 1e3  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--blocks", type=int, nargs="+", default=[8])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--gemm", type=int, default=16384, help="side length of the saturating GEMM")
    a = ap.parse_args()
    torch.cuda.set_device(a.gpu)
    dev = torch.device("cuda", a.gpu)
    host, dst, dst_ptrs, src_ptrs, feat, idx = build(max(a.rows, 8), dev)

    print(f"# rows={a.rows} (one row {sum(STRIDES.values())/2**20:.3f} MiB over 2 banks), "
          f"link ceiling from torch pinned copy ~25.4 GB/s")
    total_mib = 0
    for blocks in a.blocks:
        for name, kern in KERNELS.items():
            for n in range(1, a.rows + 1):
                num = torch.full((1,), n, dtype=torch.int64, device=dev)
                srcs = torch.zeros(max(n, 8), dtype=torch.int32, device=dev)
                idx2 = idx[: max(n, 8)].contiguous()
                nbytes = n * sum(STRIDES.values()) / 2**20

                def run():
                    kern(dst_ptrs, src_ptrs, feat, idx2, srcs, num, blocks_per_bank=blocks)

                for _ in range(5):
                    run()
                torch.cuda.synchronize()
                us = timed(run, a.iters)
                print(f"blocks/bank {blocks:3d} {name:5s} n={n}: {us:8.1f} us  {nbytes:6.2f} MiB  "
                      f"{nbytes*1024**2/us*1e6/1e9:6.2f} GB/s")

    # contend with a saturating GEMM: 16384^3 bf16 ~= 27 ms of full-GPU work
    N = a.gemm
    A = torch.randn(N, N, dtype=torch.bfloat16, device=dev)
    B = torch.randn(N, N, dtype=torch.bfloat16, device=dev)
    side = torch.cuda.Stream()
    hi = torch.cuda.Stream(priority=-1)
    print(f"\n# under a {N}^3 bf16 GEMM on another stream (copy stream default / high priority)")
    for name, kern in KERNELS.items():
        for prio, where in (("default", side), ("high", hi)):
            for n in range(1, a.rows + 1):
                num = torch.full((1,), n, dtype=torch.int64, device=dev)
                srcs = torch.zeros(max(n, 8), dtype=torch.int32, device=dev)
                idx2 = idx[: max(n, 8)].contiguous()
                nbytes = n * sum(STRIDES.values()) / 2**20
                C = torch.empty(N, N, dtype=torch.bfloat16, device=dev)
                torch.cuda.synchronize()
                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                g = A @ B  # noqa: F841 -- queued on the default stream
                with torch.cuda.stream(where):
                    ev0.record()
                    kern(dst_ptrs, src_ptrs, feat, idx2, srcs, num, blocks_per_bank=8)
                    ev1.record()
                torch.cuda.synchronize()
                us = ev0.elapsed_time(ev1) * 1e3
                print(f"{name:5s} copy stream {prio:7s} n={n}: {us:8.1f} us  "
                      f"{nbytes*1024**2/us*1e6/1e9:6.2f} GB/s")


if __name__ == "__main__":
    main()
