"""FP32-accumulated BF16 Fused DiT Block Pre-Ops (RMSNorm + Indexed AdaLN + Gated Residual + ColMax/Quant)."""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_MOD = None
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_dit_fused.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "dit_fused_v3")
_H_BUFS: dict[int, torch.Tensor] = {}


def get_dit_fused_mod():
    global _MOD
    if _MOD is not None:
        return _MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    maj, mino = torch.cuda.get_device_capability()
    sm = f"{maj}{mino}"
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    decls = """
#include <torch/extension.h>
void fused_rmsnorm_adaln_into(torch::Tensor x, c10::optional<torch::Tensor> norm_w,
                              torch::Tensor shift, torch::Tensor scale, torch::Tensor indices,
                              double eps, torch::Tensor h_out, c10::optional<torch::Tensor> col_max);
void fused_gate_rmsnorm_adaln_into(torch::Tensor residual_inout, torch::Tensor other, torch::Tensor gate,
                                   c10::optional<torch::Tensor> norm_w, torch::Tensor shift, torch::Tensor scale,
                                   torch::Tensor indices, double eps, torch::Tensor h_out,
                                   c10::optional<torch::Tensor> col_max, bool write_x_inplace);
void fused_gate_rmsnorm_adaln_perrow_quant_into(
    torch::Tensor residual_inout, torch::Tensor other, torch::Tensor gate,
    c10::optional<torch::Tensor> norm_w, torch::Tensor shift, torch::Tensor scale,
    torch::Tensor indices, double eps, torch::Tensor qx, torch::Tensor sx, bool write_x_inplace);
void fused_rmsnorm_adaln_bk128_quant_into(
    torch::Tensor x, c10::optional<torch::Tensor> norm_w,
    torch::Tensor shift, torch::Tensor scale, torch::Tensor indices,
    double eps, torch::Tensor qx, torch::Tensor sx);
"""
    with open(_CU_PATH) as fp:
        src = fp.read()
    _MOD = load_inline(
        name=f"ziptc_dit_fused_v3_sm{sm}",
        cpp_sources=decls,
        cuda_sources=src,
        functions=[
            "fused_rmsnorm_adaln_into",
            "fused_gate_rmsnorm_adaln_into",
            "fused_gate_rmsnorm_adaln_perrow_quant_into",
            "fused_rmsnorm_adaln_bk128_quant_into",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _MOD


def get_h_buf(device: torch.device, M: int, K: int) -> torch.Tensor:
    key = device.index if device.index is not None else 0
    need = M * K
    buf = _H_BUFS.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), device=device, dtype=torch.bfloat16)
        _H_BUFS[key] = buf
    return buf[:need].view(M, K)
