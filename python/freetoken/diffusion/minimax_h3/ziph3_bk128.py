"""Self-contained SM89 Bk=128 Block-Scaled INT8 + Top-K BF16 GEMM & Fused SwiGLU runtime for MiniMax-H3.

Compiles `freetoken/kernel/csrc/ziph3/ziptc_real_engine.cu` directly into `~/.cache/zipinfer/ziph3_build`
with zero external repository dependencies.
"""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load_inline

_CSRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "kernel", "csrc", "ziph3",
)
_BUILD_ROOT = os.environ.get("ZIPH3_BUILD_DIR", os.path.expanduser("~/.cache/zipinfer/ziph3_build"))
_CU_PATH = os.path.join(_CSRC_DIR, "ziptc_real_engine.cu")
_BUILD_DIR = os.path.join(_BUILD_ROOT, "real_engine_bk128")
_RE_MOD = None
_ARENAS: dict[int, "ZipTCScratchArena"] = {}


def get_re():
    global _RE_MOD
    if _RE_MOD is not None:
        return _RE_MOD
    os.makedirs(_BUILD_DIR, exist_ok=True)
    maj, mino = torch.cuda.get_device_capability()
    sm = f"{maj}{mino}"
    pt_minor = int(torch.__version__.split(".")[1])
    cpp_std = "-std=c++20" if pt_minor >= 12 else "-std=c++17"
    decls = """
#include <torch/extension.h>
std::vector<torch::Tensor> real_prepare_weight(torch::Tensor w, int64_t bk);
std::vector<torch::Tensor> real_gemm_alloc_ws(int64_t M, int64_t N, int64_t K, int64_t bk, int64_t k_out, torch::Tensor like);
void real_gemm_prequant_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor xc, torch::Tensor wc, torch::Tensor sk_ws, torch::Tensor Y, int64_t bk, int64_t cfg_in, int64_t sk_in);
void real_gemm_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t cfg_in, int64_t sk_in);
void real_gemm_topk_into(torch::Tensor x, torch::Tensor w, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t k_out, bool precomputed_colmax, int64_t cfg_in, int64_t sk_in);
void real_gemm_topk_compact_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, std::vector<torch::Tensor> ws, torch::Tensor out, int64_t bk, int64_t k_out, bool precomputed_colmax, int64_t cfg_in, int64_t sk_in);
void real_gemv_decode_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw, torch::Tensor out, int64_t bk);
void fused_rmsnorm_plus1_bf16_into(torch::Tensor h, torch::Tensor w, torch::Tensor out, double eps, double w_bias);
void fused_rmsnorm_plus1_quant_into(torch::Tensor h, torch::Tensor w, torch::Tensor qx, torch::Tensor sx, int64_t bk, double eps, double w_bias);
void fused_rmsnorm_plus1_colmax_into(torch::Tensor h, torch::Tensor w, torch::Tensor out, torch::Tensor col_max, double eps, double w_bias);
void fused_swiglu_bf16_into(torch::Tensor gate, torch::Tensor up, torch::Tensor out);
void fused_swiglu_quant_into(torch::Tensor gate, torch::Tensor up, torch::Tensor qx, torch::Tensor sx, int64_t bk);
void fused_swiglu_colmax_into(torch::Tensor gate, torch::Tensor up, torch::Tensor out, torch::Tensor col_max);
void fused_rmsnorm_gated_bf16_into(torch::Tensor core_hm, torch::Tensor z_2d, torch::Tensor w, torch::Tensor out, double eps);
void fused_rmsnorm_gated_quant_into(torch::Tensor core_hm, torch::Tensor z_2d, torch::Tensor w, torch::Tensor qx, torch::Tensor sx, int64_t bk, double eps);
"""
    with open(_CU_PATH, encoding="utf-8") as fp:
        src = fp.read()
    _RE_MOD = load_inline(
        name=f"ziph3_real_engine_sm{sm}",
        cpp_sources=decls,
        cuda_sources=src,
        functions=[
            "real_prepare_weight", "real_gemm_alloc_ws", "real_gemm_prequant_into", "real_gemm_into",
            "real_gemm_topk_into", "real_gemm_topk_compact_into", "real_gemv_decode_into",
            "fused_rmsnorm_plus1_bf16_into", "fused_rmsnorm_plus1_quant_into",
            "fused_rmsnorm_plus1_colmax_into", "fused_swiglu_bf16_into", "fused_swiglu_quant_into",
            "fused_swiglu_colmax_into", "fused_rmsnorm_gated_bf16_into", "fused_rmsnorm_gated_quant_into",
        ],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{sm},code=sm_{sm}", cpp_std],
        extra_cflags=["-O3", cpp_std],
        build_directory=_BUILD_DIR,
        verbose=False,
    )
    return _RE_MOD


class ZipTCScratchArena:
    """Preallocated zero-alloc workspace per GPU for Bk=128 ZipTC GEMM + Top-K BF16 epilogue."""

    def __init__(self, device: torch.device, max_qx_elems: int = 80 * 1024 * 1024):
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.qx = torch.empty((max_qx_elems,), device=device, dtype=torch.int8)
        self.sx = torch.zeros((4 * 1024 * 1024,), device=device, dtype=torch.bfloat16)
        self.col_max = torch.empty((65536,), device=device, dtype=torch.int32)
        self.topk_vals = torch.empty((512,), device=device, dtype=torch.int32)
        self.topk_idx = torch.empty((512,), device=device, dtype=torch.int64)
        self.col_slot = torch.empty((65536,), device=device, dtype=torch.int32)
        self.idx_i32 = torch.empty((512,), device=device, dtype=torch.int32)
        self.xc = torch.empty((16384 * 128,), device=device, dtype=torch.bfloat16)
        self.wc = torch.empty((65536 * 128,), device=device, dtype=torch.bfloat16)
        self.sk = torch.empty((16 * 1024 * 1024,), device=device, dtype=torch.float32)
        self.emp_bf = torch.empty((0, 0), device=device, dtype=torch.bfloat16)
        self.emp_i32 = torch.empty((0,), device=device, dtype=torch.int32)
        self.emp_i64 = torch.empty((0,), device=device, dtype=torch.int64)

    def ensure_qx(self, need: int):
        if need > self.qx.numel():
            self.qx = torch.empty((need,), device=self.device, dtype=torch.int8)

    def ensure_sx(self, need: int):
        if need > self.sx.numel():
            self.sx = torch.zeros((need,), device=self.device, dtype=torch.bfloat16)

    def ensure_xc(self, need: int):
        if need > self.xc.numel():
            self.xc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)

    def ensure_wc(self, need: int):
        if need > self.wc.numel():
            self.wc = torch.empty((need,), device=self.device, dtype=torch.bfloat16)

    def ensure_sk(self, need: int):
        if need > self.sk.numel():
            self.sk = torch.empty((need,), device=self.device, dtype=torch.float32)

    def slice_ws(self, M: int, N: int, K: int, bk: int, ko: int):
        KB = K // bk
        Mp = ((M + 255) // 256) * 256
        self.ensure_qx(M * K)
        self.ensure_sx(KB * Mp)
        qx = self.qx[: M * K].view(M, K)
        sx = self.sx[: KB * Mp].view(KB, Mp)
        sx.zero_()

        target_big = (self.sms * 7) // 8
        target_med = (self.sms * 3) // 4
        sk_need = 0
        if N % 256 == 0 and bk != 256:
            tiles_big = ((M + 127) // 128) * (N // 256)
            if (tiles_big < target_big and K >= 2048) or (M <= 64 and tiles_big <= self.sms * 2 and K >= 4096):
                sk_need = 4 * M * N
        else:
            tiles_med = ((M + 127) // 128) * (N // 128)
            if tiles_med < target_med and K >= 2048:
                sk_need = 4 * M * N
        if sk_need > 0:
            self.ensure_sk(sk_need)
            sk_ws = self.sk[:sk_need]
        else:
            sk_ws = self.sk[:1]

        if ko > 0:
            self.ensure_xc(M * ko)
            self.ensure_wc(N * ko)
            return [
                qx, sx,
                self.col_max[:K], self.topk_vals[:ko], self.topk_idx[:ko],
                self.col_slot[:K], self.idx_i32[:ko],
                self.xc[: M * ko].view(M, ko), self.wc[: N * ko].view(N, ko),
                sk_ws,
            ]
        return [
            qx, sx,
            self.emp_i32, self.emp_i32, self.emp_i64,
            self.emp_i32, self.emp_i32,
            self.emp_bf, self.emp_bf,
            sk_ws,
        ]


def get_arena(device: torch.device) -> ZipTCScratchArena:
    key = device.index if device.index is not None else 0
    if key not in _ARENAS:
        _ARENAS[key] = ZipTCScratchArena(device)
    return _ARENAS[key]


def prepare_weight_ziptc(w: torch.Tensor, bk: int = 128):
    return get_re().real_prepare_weight(w.contiguous(), bk)
