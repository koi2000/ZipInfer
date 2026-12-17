"""ZipInfer GDN-SM89 / GDN-Horizon: Zero-Transpose Native-GQA Fused-L2Norm Tensor-Core GDN Prefill.

Provides drop-in SM89 Tensor-Core acceleration for FreeToken's `chunk_gated_delta_rule` when
`D_k == D_v == 128`, `dtype == bfloat16`, `initial_state.dtype == float32`, and no mid-chunk
radix snapshot (`fla.track_dst is None`) is required:
  - Reads FreeToken's native `[1, T, H_k, 128]` / `[1, T, H_v, 128]` token-major layout directly
    (ZERO transpose, ZERO `repeat_interleave`, 2x-3x fewer Q/K DRAM reads via L2 reuse!)
  - Fuses 16-lane half-warp L2-norm of Q & K directly into Stage-1 SMEM load (eliminating 2
    separate Triton `l2norm_fwd` kernel launches & DRAM roundtrips!)
  - Reads/writes FreeToken's `[N_slots, H_v, V=128, K=128]` state pool in-place with ZERO copies!
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch

_EXT = None


def load_gdn_horizon_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from freetoken.kernel.zipmp import ensure_torch_cuda_home

    ensure_torch_cuda_home()
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipgdn" / "gdn_horizon_sm89.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    dev_idx = (
        device.index
        if isinstance(device, torch.device)
        else (device if isinstance(device, int) else torch.cuda.current_device())
    )
    major, minor = torch.cuda.get_device_capability(dev_idx if dev_idx is not None else 0)
    build_dir = Path(base_ext) / f"zipgdn_horizon_sm{major}{minor}_v2"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(build_dir, os.W_OK):
            raise PermissionError("read-only build_dir")
    except OSError:
        build_dir = Path(tempfile.gettempdir()) / "freetoken_jit" / f"zipgdn_horizon_sm{major}{minor}_v2"
        build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="zipgdn_horizon_sm89_v2_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", f"-arch=sm_{major}{minor}", "-lineinfo"],
        verbose=False,
    )
    return _EXT


def gdn_sm89_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    use_qk_l2norm_in_kernel: bool = True,
    has_nonzero_init: bool = True,
    seq_lens: list[int] | None = None,
) -> torch.Tensor:
    """Zero-transpose, zero-copy SM89 Tensor-Core GDN prefill matching `chunk_gated_delta_rule`.

    Args:
        q, k: `[1, total, H_k, 128]` bf16
        v: `[1, total, H_v, 128]` bf16
        g, beta: `[1, total, H_v]` fp32
        initial_state: `[N_slots, H_v, 128, 128]` fp32 (updated in place)
        initial_state_indices: `[n_seq]` int32
        cu_seqlens: `[n_seq + 1]` int64
        seq_lens: optional host list of sequence lengths (avoids any cu_seqlens D2H sync!)
    """
    ext = load_gdn_horizon_ext(q.device)
    n_seq = int(initial_state_indices.numel())
    total = int(v.shape[1])

    # Zero-sync fast path for single sequence (the 99% prefill case, including Layer-First chunks!)
    if n_seq == 1:
        return ext.gdn_prefill_thd_gqa(
            q, k, v, g, beta,
            initial_state, initial_state_indices,
            1, total, float(scale), bool(use_qk_l2norm_in_kernel), bool(has_nonzero_init),
        )

    lens = seq_lens
    if lens is None:
        cu_cpu = cu_seqlens.detach().cpu().tolist()
        lens = [cu_cpu[i + 1] - cu_cpu[i] for i in range(n_seq)]

    if len(set(lens)) == 1 and lens[0] > 0:
        return ext.gdn_prefill_thd_gqa(
            q, k, v, g, beta,
            initial_state, initial_state_indices,
            n_seq, lens[0], float(scale), bool(use_qk_l2norm_in_kernel), bool(has_nonzero_init),
        )

    out = torch.empty_like(v)
    off = 0
    for i, slen in enumerate(lens):
        if slen <= 0:
            continue
        o_i = ext.gdn_prefill_thd_gqa(
            q[:, off : off + slen], k[:, off : off + slen], v[:, off : off + slen],
            g[:, off : off + slen], beta[:, off : off + slen],
            initial_state, initial_state_indices[i : i + 1],
            1, slen, float(scale), bool(use_qk_l2norm_in_kernel), bool(has_nonzero_init),
        )
        out[:, off : off + slen].copy_(o_i)
        off += slen
    return out
