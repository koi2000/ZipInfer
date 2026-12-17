"""High-throughput Zero-Inner-Rescale Per-Row INT8 + In-Register Top-K BF16 GEMM & Fused SwiGLU runtime.

Registered as torch.library.custom_op (with register_fake) for zero-graph-break torch.compile compatibility.
"""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernel", "csrc", "ziph3")
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_MOD = None
_ARENAS: dict[int, "PerRowArena"] = {}
_OPS_REG = False
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_gemm_perrow.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "gemm_perrow_v5")


def get_perrow_mod():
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
std::vector<torch::Tensor> prepare_weight_perrow(torch::Tensor w);
void gemm_perrow_prequant_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out, int64_t cfg);
void gemm_perrow_plain_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg);
void gemm_perrow_topk_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t kp, bool precomputed_colmax, int64_t cfg);
void gemm_perrow_fused_swiglu_plain_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw, torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg);
void gemm_perrow_fused_swiglu_topk_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw, torch::Tensor act_buf, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t kp, int64_t cfg);
"""
    with open(_CU_PATH) as fp:
        src = fp.read()
    _MOD = load_inline(
        name=f"ziptc_gemm_perrow_v5_sm{sm}",
        cpp_sources=decls,
        cuda_sources=src,
        functions=[
            "prepare_weight_perrow",
            "gemm_perrow_prequant_into",
            "gemm_perrow_plain_into",
            "gemm_perrow_topk_into",
            "gemm_perrow_fused_swiglu_plain_into",
            "gemm_perrow_fused_swiglu_topk_into",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _MOD


class PerRowArena:
    """Zero-alloc persistent workspace per GPU for Per-Row INT8 + Top-K + Fused SwiGLU."""

    def __init__(self, device: torch.device):
        self.device = device
        self.qx = torch.empty((16384 * 14336,), device=device, dtype=torch.int8)
        self.sx = torch.empty((32768,), device=device, dtype=torch.float32)
        self.col_max = torch.empty((32768,), device=device, dtype=torch.int32)
        self.topk_v = torch.empty((256,), device=device, dtype=torch.int32)
        self.topk_i = torch.empty((256,), device=device, dtype=torch.int64)
        self.col_slot = torch.empty((32768,), device=device, dtype=torch.int32)
        self.idx_i32 = torch.empty((256,), device=device, dtype=torch.int32)
        self.xc = torch.empty((16384 * 128,), device=device, dtype=torch.bfloat16)
        self.wc = torch.empty((32768 * 128,), device=device, dtype=torch.bfloat16)
        self.act_buf = torch.empty((16384 * 14336,), device=device, dtype=torch.bfloat16)

    def ensure_qx(self, need: int):
        if need > self.qx.numel():
            self.qx = torch.empty((need,), device=self.device, dtype=torch.int8)

    def ensure_sx(self, need: int):
        if need > self.sx.numel():
            self.sx = torch.empty((need,), device=self.device, dtype=torch.float32)

    def ensure_xc(self, need: int):
        if need > self.xc.numel():
            self.xc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)

    def ensure_wc(self, need: int):
        if need > self.wc.numel():
            self.wc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)

    def ensure_act(self, need: int):
        if need > self.act_buf.numel():
            self.act_buf = torch.empty((need,), device=self.device, dtype=torch.bfloat16)

    def ws_topk(self, M: int, N: int, K: int, kp: int):
        self.ensure_qx(M * K)
        self.ensure_sx(M)
        self.ensure_xc(M * kp)
        self.ensure_wc(N * kp)
        return [
            self.qx[: M * K].view(M, K),
            self.sx[:M],
            self.col_max[:K],
            self.topk_v[:kp],
            self.topk_i[:kp],
            self.col_slot[:K],
            self.idx_i32[:kp],
            self.xc[: M * kp].view(M, kp),
            self.wc[: N * kp].view(N, kp),
        ]


def get_perrow_arena(device: torch.device) -> PerRowArena:
    key = device.index if device.index is not None else 0
    if key not in _ARENAS:
        _ARENAS[key] = PerRowArena(device)
    return _ARENAS[key]


def _perrow_linear_impl(
    x: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16_or_f32: torch.Tensor,
    bias: torch.Tensor | None,
    N: int,
    K: int,
    kp: int,
    m_chunk: int = 16384,
    precomputed_colmax: bool = False,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.size(0)
    qw = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16_or_f32.view(torch.float32).view(N)
    out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    mod = get_perrow_mod()
    arena = get_perrow_arena(x2.device)
    use_kp = kp if (kp > 0 and M >= 64) else 0
    for s in range(0, M, m_chunk):
        e = min(M, s + m_chunk)
        mc = e - s
        xc_in = x2[s:e]
        oc = out[s:e]
        if use_kp > 0:
            ws = arena.ws_topk(mc, N, K, use_kp)
            use_pre = bool(precomputed_colmax and s == 0 and e == M)
            mod.gemm_perrow_topk_into(xc_in, qw, sw, ws, oc, use_kp, use_pre, 0)
        else:
            arena.ensure_qx(mc * K)
            arena.ensure_sx(mc)
            mod.gemm_perrow_plain_into(xc_in, qw, sw, arena.qx[: mc * K].view(mc, K), arena.sx[:mc], oc, 0)
    if bias is not None:
        out.add_(bias)
    return out.view(*orig_shape[:-1], N)


def perrow_prequant_linear_fast(
    qx: torch.Tensor,
    sx: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16_or_f32: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    M = qx.size(0)
    qw = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16_or_f32.view(torch.float32).view(N)
    out = torch.empty((M, N), device=qx.device, dtype=torch.bfloat16)
    get_perrow_mod().gemm_perrow_prequant_into(qx, sx, qw, sw, out, 0)
    return out


def _perrow_fused_swiglu_linear_impl(
    gate_up: torch.Tensor,
    qw_bf16: torch.Tensor,
    sw_bf16_or_f32: torch.Tensor,
    N: int,
    K: int,
    kp: int,
    m_chunk: int = 16384,
) -> torch.Tensor:
    orig_shape = gate_up.shape
    gu2 = gate_up.reshape(-1, 2 * K)
    if not gu2.is_contiguous():
        gu2 = gu2.contiguous()
    M = gu2.size(0)
    qw = qw_bf16.view(torch.int8).view(N, K)
    sw = sw_bf16_or_f32.view(torch.float32).view(N)
    out = torch.empty((M, N), device=gu2.device, dtype=torch.bfloat16)
    mod = get_perrow_mod()
    arena = get_perrow_arena(gu2.device)
    use_kp = kp if (kp > 0 and M >= 64) else 0
    for s in range(0, M, m_chunk):
        e = min(M, s + m_chunk)
        mc = e - s
        guc = gu2[s:e]
        oc = out[s:e]
        if use_kp > 0:
            ws = arena.ws_topk(mc, N, K, use_kp)
            arena.ensure_act(mc * K)
            act = arena.act_buf[: mc * K].view(mc, K)
            mod.gemm_perrow_fused_swiglu_topk_into(guc, qw, sw, act, ws, oc, use_kp, 0)
        else:
            arena.ensure_qx(mc * K)
            arena.ensure_sx(mc)
            mod.gemm_perrow_fused_swiglu_plain_into(guc, qw, sw, arena.qx[: mc * K].view(mc, K), arena.sx[:mc], oc, 0)
    return out.view(*orig_shape[:-1], N)


def register_perrow_ops():
    global _OPS_REG
    if _OPS_REG:
        return
    _OPS_REG = True

    @torch.library.custom_op("ziph3::perrow_linear", mutates_args=())
    def perrow_linear_op(
        x: torch.Tensor, qw_bf16: torch.Tensor, sw_bf16: torch.Tensor,
        bias: torch.Tensor | None, N: int, K: int, kp: int, m_chunk: int,
    ) -> torch.Tensor:
        return _perrow_linear_impl(x, qw_bf16, sw_bf16, bias, N, K, kp, m_chunk)

    @perrow_linear_op.register_fake
    def _(
        x: torch.Tensor, qw_bf16: torch.Tensor, sw_bf16: torch.Tensor,
        bias: torch.Tensor | None, N: int, K: int, kp: int, m_chunk: int,
    ) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], N), device=x.device, dtype=torch.bfloat16)

    @torch.library.custom_op("ziph3::perrow_swiglu_linear", mutates_args=())
    def perrow_swiglu_op(
        gate_up: torch.Tensor, qw_bf16: torch.Tensor, sw_bf16: torch.Tensor,
        N: int, K: int, kp: int, m_chunk: int,
    ) -> torch.Tensor:
        return _perrow_fused_swiglu_linear_impl(gate_up, qw_bf16, sw_bf16, N, K, kp, m_chunk)

    @perrow_swiglu_op.register_fake
    def _(
        gate_up: torch.Tensor, qw_bf16: torch.Tensor, sw_bf16: torch.Tensor,
        N: int, K: int, kp: int, m_chunk: int,
    ) -> torch.Tensor:
        return torch.empty((*gate_up.shape[:-1], N), device=gate_up.device, dtype=torch.bfloat16)


def perrow_linear(x, qw_bf16, sw_bf16, bias, N: int, K: int, kp: int, m_chunk: int = 16384):
    register_perrow_ops()
    return torch.ops.ziph3.perrow_linear(x, qw_bf16, sw_bf16, bias, N, K, kp, m_chunk)


def perrow_fused_swiglu_linear(gate_up, qw_bf16, sw_bf16, N: int, K: int, kp: int, m_chunk: int = 16384):
    register_perrow_ops()
    return torch.ops.ziph3.perrow_swiglu_linear(gate_up, qw_bf16, sw_bf16, N, K, kp, m_chunk)
