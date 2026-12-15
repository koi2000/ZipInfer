"""Read-only L2 warm-up for weights whose next use is a known, fixed tensor.

The decode pipeline leaves the main stream idle while the ZipFloat copy kernel is
still moving compressed rows over PCIe. At that point the *next* layer's attention
projection is already known (it is a model weight, not a computed value), so a few
tens of MiB of the following layer's weight can be pulled into L2 during the copy
and read from L2, instead of DRAM, when its GEMV finally runs. On the 4090's 72 MiB L2
the 40-50 MiB in_proj/qkv of one layer plus its 16 MiB out_proj still fit: the
next layer's copy staging is a few MiB, far less than the saved GEMV.

This is a pure cache warm-up: every load is discarded into one int32 scratch slot
per program, and no model buffer is written, so it cannot change the decode result.
The grid and the pointer set are fixed, so it is CUDA-graph capturable.

``l2_touch(..., gate=num)`` makes the whole grid a no-op when ``num == 0``. The
trailer group's copy is empty exactly when the trailer column hits, and then there
is no copy-1 window to hide in: running the warm-up anyway would add its full DRAM
time to the critical path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# One program reads VEC int32 values ITER times (8192 * 8 * 4 B = 256 KiB). 256 KiB
# per program gives ~190 programs for a 40-50 MiB weight, which measured at
# ~700 GB/s cold on the 4090: enough to finish inside a ~120 us copy-1 window.
_VEC = 8192
_ITER = 8
_SCRATCH: dict[int, torch.Tensor] = {}


@triton.jit
def _touch_kernel(src, out, n, gate_ptr, VEC: tl.constexpr, ITER: tl.constexpr, GATED: tl.constexpr):
    if GATED:
        run = tl.load(gate_ptr)
    else:
        run = 1
    if run != 0:
        pid = tl.program_id(0)
        acc = tl.zeros((VEC,), tl.int32)
        base = pid * VEC * ITER
        for i in range(0, ITER):
            offs = base + i * VEC + tl.arange(0, VEC)
            acc += tl.load(src + offs, mask=offs < n, other=0)
        tl.store(out + (pid % 4096), tl.sum(acc))


def _scratch(device: torch.device) -> torch.Tensor:
    key = device.index if device.index is not None else -1
    out = _SCRATCH.get(key)
    if out is None:
        out = torch.empty(4096, dtype=torch.int32, device=device)
        _SCRATCH[key] = out
    return out


def l2_touch(tensors, gate: torch.Tensor | None = None) -> None:
    """Read every ``tensor`` once on the current stream to pull it into L2.

    ``gate`` is an optional device scalar: when it is zero the launch is skipped.
    """
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    for t in tensors:
        if t is None or t.numel() == 0:
            continue
        flat = t.reshape(-1)
        if flat.numel() % 4 == 0:
            src = flat.view(torch.int32)
            n = src.numel()
        else:
            src = flat.view(torch.uint8)
            n = src.numel() // 4
            src = src[: n * 4].view(torch.int32)
        grid = triton.cdiv(n, _VEC * _ITER)
        if grid > 0:
            _touch_kernel[(grid,)](
                src, _scratch(t.device), n, gate,
                VEC=_VEC, ITER=_ITER, GATED=gate is not None, num_warps=8,
            )
