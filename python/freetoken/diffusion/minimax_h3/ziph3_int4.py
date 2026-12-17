"""Zero-invasive SM89 INT4 (2S-FWHT PerRow s4 @ 850-918 TOPS) Runtime Wrapper for MiniMax-H3 DiT."""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_INT4_MOD = None
_ARENAS: dict[int, "Int4Arena"] = {}
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_gemm_int4.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "gemm_int4_v4")


def get_int4_gemm_mod():
    global _INT4_MOD
    if _INT4_MOD is not None:
        return _INT4_MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    maj, mino = torch.cuda.get_device_capability()
    sm = f"{maj}{mino}"
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    decls = """
#include <torch/extension.h>
void ziptc_s4_quant_x_2sfwht_perrow_into(torch::Tensor x, c10::optional<torch::Tensor> zero_mask, torch::Tensor qx, torch::Tensor sx, double sigma_mult);
void ziptc_s4_quant_w_2sfwht_perrow_into(torch::Tensor w, torch::Tensor qw, torch::Tensor sw, double sigma_mult);
void ziptc_s4_gemm_perrow_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out);
"""
    with open(_CU_PATH) as fp:
        src = fp.read()
    _INT4_MOD = load_inline(
        name=f"ziptc_gemm_int4_v4_sm{sm}",
        cpp_sources=decls,
        cuda_sources=src,
        functions=[
            "ziptc_s4_quant_x_2sfwht_perrow_into",
            "ziptc_s4_quant_w_2sfwht_perrow_into",
            "ziptc_s4_gemm_perrow_into",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _INT4_MOD


class Int4Arena:
    def __init__(self, device: torch.device, max_m: int = 16384, max_k: int = 14336):
        self.device = device
        self.qx = torch.empty((max_m * (max_k // 2),), dtype=torch.uint8, device=device)
        self.sx = torch.empty((max_m,), dtype=torch.float32, device=device)
        self.zmask = torch.zeros((max_k,), dtype=torch.uint8, device=device)

    def ensure(self, m: int, k: int):
        need_q = m * (k // 2)
        if self.qx.numel() < need_q:
            self.qx = torch.empty((need_q,), dtype=torch.uint8, device=self.device)
        if self.sx.numel() < m:
            self.sx = torch.empty((m,), dtype=torch.float32, device=self.device)
        if self.zmask.numel() < k:
            self.zmask = torch.zeros((k,), dtype=torch.uint8, device=self.device)


def get_int4_arena(device: torch.device) -> Int4Arena:
    idx = device.index if device.index is not None else 0
    a = _ARENAS.get(idx)
    if a is None:
        a = Int4Arena(device)
        _ARENAS[idx] = a
    return a


def prepare_weight_int4_2sfwht(w_bf16: torch.Tensor, sigma_mult: float = 2.8):
    """Quantize BF16 weight [N, K] on GPU -> (qw_u4 [N, K/2] uint8, sw [N] float32)."""
    mod = get_int4_gemm_mod()
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    qw = torch.empty((N, K // 2), dtype=torch.uint8, device=w_bf16.device)
    sw = torch.empty((N,), dtype=torch.float32, device=w_bf16.device)
    mod.ziptc_s4_quant_w_2sfwht_perrow_into(w_bf16.contiguous(), qw, sw, float(sigma_mult))
    return qw, sw


def int4_2sfwht_linear(
    x: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16: torch.Tensor,
    bias: torch.Tensor | None,
    N: int,
    K: int,
    ko: int = 0,
    w8_bf16: torch.Tensor | None = None,
    sw8_bf16: torch.Tensor | None = None,
    m_chunk: int = 16384,
) -> torch.Tensor:
    """Execute 2S-FWHT PerRow INT4 GEMM (850-918 TOPS) with optional TopK64 BF16 outlier compensation."""
    mod = get_int4_gemm_mod()
    sigma_mult = float(os.environ.get("ZIPH3_INT4_SIGMA", "2.8"))
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.shape[0])

    qw = qw_bf16.view(torch.uint8).view(N, K // 2)
    sw = sw_bf16.view(torch.float32).view(N)
    arena = get_int4_arena(x2.device)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)

    for s in range(0, M, m_chunk):
        e = min(s + m_chunk, M)
        mc = e - s
        xc = x2[s:e]
        oc = out[s:e]
        arena.ensure(mc, K)
        qx = arena.qx[: mc * (K // 2)].view(mc, K // 2)
        sx = arena.sx[:mc]

        if ko > 0 and w8_bf16 is not None and sw8_bf16 is not None:
            col_max = xc.abs().amax(dim=0)
            idx = torch.topk(col_max, ko, sorted=False).indices.to(torch.int32)
            zmask = arena.zmask[:K]
            zmask.zero_()
            zmask.index_fill_(0, idx.long(), 1)
            mod.ziptc_s4_quant_x_2sfwht_perrow_into(xc, zmask, qx, sx, sigma_mult)
            mod.ziptc_s4_gemm_perrow_into(qx, sx, qw, sw, oc)
            # Gather exact ko outlier columns from compact INT8 W8 + addmm!
            qw8 = w8_bf16.view(torch.int8).view(N, K)
            sw8 = sw8_bf16.view(torch.float32).view(N)
            x_out = xc.index_select(1, idx.long()).contiguous()
            w_out = qw8.index_select(1, idx.long()).to(torch.bfloat16) * sw8.to(torch.bfloat16).unsqueeze(1)
            oc.addmm_(x_out, w_out.t())
        else:
            mod.ziptc_s4_quant_x_2sfwht_perrow_into(xc, None, qx, sx, sigma_mult)
            mod.ziptc_s4_gemm_perrow_into(qx, sx, qw, sw, oc)

    if bias is not None:
        out.add_(bias.to(out.dtype))
    return out.reshape(*orig_shape[:-1], N)
