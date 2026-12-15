"""CertLOD-LMHead: Standalone Verified Lossless 248K-Vocab Exact Top-1 Progressive Pruning Kernel.

Decomposes large BF16 LM-Head weights `[V, K]` (e.g., V=248,320 on Qwen4-35B-A3B / Qwen3.8-Flash-Next)
into progressive mid-tread 4-bit planes (`P0 + P1`) with exact L2 residual norms and zero-sync GPU
Cauchy-Schwarz interval pruning (`P0 -> P01 -> exact BF16 verify`), guaranteeing 0 Top-1 decision
error (with automatic BF16 fallback if either P0 or P1 survivor buffers saturate).

Note: Holds `W_bf16` alongside `W_p0`/`W_p1` (~2x BF16 memory) and is currently exposed as a
standalone verified library module (`CertLODLMHead`), not auto-wired into the default serving loop.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import torch

_EXT = None


def _ensure_nvcc_on_path() -> None:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = os.path.join(cuda_home, "bin")
        if os.path.isdir(cand) and cand not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cand + ":" + os.environ.get("PATH", "")
            return
    if shutil.which("nvcc") is None and os.path.isdir("/usr/local/cuda/bin"):
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")


def load_certlod_ext(device: torch.device | int | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc" / "zipcert" / "zipcert_kernels.cu"
    base_ext = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "freetoken", "torch_extensions"
    )
    dev_idx = device.index if isinstance(device, torch.device) else (device if isinstance(device, int) else torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev_idx if dev_idx is not None else 0)
    build_dir = Path(base_ext) / f"zipcert_sm{major}{minor}_v1"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ensure_nvcc_on_path()
    _EXT = load(
        name="zipcert_kernels_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", f"-arch=sm_{major}{minor}"],
        verbose=False,
    )
    return _EXT


def pack_progressive_planes(w_bf16: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pack `[V, K]` BF16 weight (`K % 256 == 0`) into P0 (4b) + P1 (4b) + exact L2 residuals."""
    assert w_bf16.ndim == 2 and w_bf16.dtype == torch.bfloat16 and (w_bf16.shape[1] % 256 == 0)
    V, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    nb = K // 128
    wf = w_bf16.float().view(V, nb, 128)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
    scale = (amax / 119.0).to(torch.bfloat16)  # q8 in [-119, 119] -> hi in [-7, 7], lo in [-8, 7]
    sf = scale.float().unsqueeze(-1)
    q8 = torch.round(wf / sf).clamp(-119, 119).to(torch.int32)
    # Mid-tread split: q8 = 16 * hi + lo, lo in [-8, 7]
    hi = torch.floor((q8 + 8) / 16.0).to(torch.int32).clamp(-7, 7)
    lo = (q8 - 16 * hi).clamp(-8, 7)

    w_p0_rec = (16.0 * hi.float()) * sf
    w_p01_rec = q8.float() * sf
    # Exact Cauchy-Schwarz residual L2 norms (+ tiny FP32 safety epsilon for Higham guard)
    r_p0 = torch.linalg.vector_norm((wf - w_p0_rec).reshape(V, K), dim=-1) * (1.0 + 1e-4) + 1e-6
    r_p01 = torch.linalg.vector_norm((wf - w_p01_rec).reshape(V, K), dim=-1) * (1.0 + 1e-4) + 1e-6

    # Pack two 4-bit offset nibbles (+8) per byte -> [V, K//2] uint8
    hi_u = (hi + 8).to(torch.uint8).reshape(V, K // 2, 2)
    lo_u = (lo + 8).to(torch.uint8).reshape(V, K // 2, 2)
    W_p0 = (hi_u[:, :, 0] | (hi_u[:, :, 1] << 4)).contiguous()
    W_p1 = (lo_u[:, :, 0] | (lo_u[:, :, 1] << 4)).contiguous()

    return {
        "W_p0": W_p0,
        "W_p1": W_p1,
        "S": scale.contiguous(),
        "R_p0": r_p0.contiguous(),
        "R_p01": r_p01.contiguous(),
    }


class CertLODLMHead:
    """Standalone verified progressive P0 -> P01 -> exact BF16 LM Head returning exact Top-1 IDs & logits.

    Note: Holds `W_bf16` alongside `W_p0`/`W_p1` (~2x BF16 VRAM) to provide exact fallback and
    exact candidate verification; currently exposed as a standalone library API (not auto-wired
    into the default serving loop).
    """

    def __init__(self, w_bf16: torch.Tensor) -> None:
        self.W_bf16 = w_bf16.contiguous()
        self.V, self.K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        packed = pack_progressive_planes(self.W_bf16)
        self.W_p0 = packed["W_p0"]
        self.W_p1 = packed["W_p1"]
        self.S = packed["S"]
        self.R_p0 = packed["R_p0"]
        self.R_p01 = packed["R_p01"]

    @torch.inference_mode()
    def argmax_exact(
        self,
        x_bf16: torch.Tensor,
        *,
        max_p0: int | None = None,
        max_p1: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Return exact Top-1 token indices `[B]`, exact BF16 logits `[B]`, and survivor counts."""
        x2 = x_bf16.reshape(-1, self.K).contiguous()
        B = int(x2.shape[0])
        x_f32 = x2.float().contiguous()
        x_norm = torch.linalg.vector_norm(x_f32, dim=-1).contiguous()
        empty = torch.empty((0,), dtype=torch.float32, device=x2.device)
        cap_p0 = min(self.V * B, max(8192, B * 4096)) if max_p0 is None else int(max_p0)
        cap_p1 = min(self.V * B, max(2048, B * 512)) if max_p1 is None else int(max_p1)
        ext = load_certlod_ext(x2.device)
        surv1_b, surv1_v, exact_logits, cnt0, cnt1, _b0, _b1, _sh0, _lo0, _up0 = (
            ext.lmhead_progressive_p0_p1_bf16_batched(
                self.W_p0, self.W_p1, self.S, self.R_p0, self.R_p01,
                self.W_bf16, x_f32, x2, x_norm, empty, empty, cap_p0, cap_p1,
            )
        )
        n0 = int(cnt0.item())
        n1_raw = int(cnt1.item())
        if n0 >= cap_p0 or n1_raw == 0 or n1_raw >= cap_p1:
            # Overflow safety fallback to exact dense BF16 GEMM (0 decision error guaranteed even on P0/P1 saturation)
            full = torch.nn.functional.linear(x2, self.W_bf16).float()
            vals, idxs = full.max(dim=-1)
            return idxs, vals, {"p0_survivors": n0, "p1_survivors": n1_raw, "fallback": 1}

        n1 = n1_raw
        best_val = torch.full((B,), float("-inf"), dtype=torch.float32, device=x2.device)
        best_idx = torch.zeros((B,), dtype=torch.long, device=x2.device)
        sb = surv1_b[:n1].tolist()
        sv = surv1_v[:n1].tolist()
        sl = exact_logits[:n1].tolist()
        seen = [False] * B
        for b_i, v_i, lg in zip(sb, sv, sl):
            if not seen[b_i] or lg > float(best_val[b_i].item()) or (lg == float(best_val[b_i].item()) and v_i < int(best_idx[b_i].item())):
                seen[b_i] = True
                best_val[b_i] = lg
                best_idx[b_i] = v_i
        if not all(seen):
            full = torch.nn.functional.linear(x2, self.W_bf16).float()
            vals, idxs = full.max(dim=-1)
            return idxs, vals, {"p0_survivors": n0, "p1_survivors": n1, "fallback": 1}
        return best_idx, best_val, {"p0_survivors": n0, "p1_survivors": n1, "fallback": 0}
