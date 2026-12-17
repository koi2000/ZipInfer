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
    from freetoken.kernel.zipmp import ensure_torch_cuda_home

    ensure_torch_cuda_home()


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
    build_dir = Path(base_ext) / f"zipcert_sm{major}{minor}_v4"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ensure_nvcc_on_path()
    _EXT = load(
        name="zipcert_kernels_v4_ext",
        sources=[str(csrc)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", f"-arch=sm_{major}{minor}"],
        verbose=False,
    )
    return _EXT


def pack_progressive_planes(
    w_bf16: torch.Tensor,
    *,
    p0_only: bool = False,
    chunk_rows: int = 16384,
) -> dict[str, torch.Tensor]:
    """Pack `[V, K]` BF16 weight (`K % 256 == 0`) into P0 (4b) [+ optional P1 (4b)] + exact L2 residuals.

    Chunks along V (default 16,384 rows -> <= 320 MiB transient peak VRAM even on V=248K, K=5120!).
    """
    assert w_bf16.ndim == 2 and w_bf16.dtype == torch.bfloat16 and (w_bf16.shape[1] % 256 == 0)
    V, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    nb = K // 128
    dev = w_bf16.device
    W_p0 = torch.empty((V, K // 2), dtype=torch.uint8, device=dev)
    W_p1 = None if p0_only else torch.empty((V, K // 2), dtype=torch.uint8, device=dev)
    S = torch.empty((V, nb), dtype=torch.bfloat16, device=dev)
    R_p0 = torch.empty((V,), dtype=torch.float32, device=dev)
    R_p01 = None if p0_only else torch.empty((V,), dtype=torch.float32, device=dev)

    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        n = r1 - r0
        wf = w_bf16[r0:r1].float().view(n, nb, 128)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        scale = (amax / 119.0).to(torch.bfloat16)
        sf = scale.float().unsqueeze(-1)
        q8 = torch.round(wf / sf).clamp(-119, 119).to(torch.int32)
        hi = torch.floor((q8 + 8) / 16.0).to(torch.int32).clamp(-7, 7)

        w_p0_rec = (16.0 * hi.float()) * sf
        r_p0 = torch.linalg.vector_norm((wf - w_p0_rec).reshape(n, K), dim=-1) * (1.0 + 1e-4) + 1e-6
        hi_u = (hi + 8).to(torch.uint8).reshape(n, K // 2, 2)
        W_p0[r0:r1] = hi_u[:, :, 0] | (hi_u[:, :, 1] << 4)
        S[r0:r1] = scale
        R_p0[r0:r1] = r_p0

        if not p0_only:
            lo = (q8 - 16 * hi).clamp(-8, 7)
            w_p01_rec = q8.float() * sf
            r_p01 = torch.linalg.vector_norm((wf - w_p01_rec).reshape(n, K), dim=-1) * (1.0 + 1e-4) + 1e-6
            lo_u = (lo + 8).to(torch.uint8).reshape(n, K // 2, 2)
            assert W_p1 is not None and R_p01 is not None
            W_p1[r0:r1] = lo_u[:, :, 0] | (lo_u[:, :, 1] << 4)
            R_p01[r0:r1] = r_p01

    out: dict[str, torch.Tensor] = {
        "W_p0": W_p0,
        "S": S,
        "R_p0": R_p0,
    }
    if not p0_only and W_p1 is not None and R_p01 is not None:
        out["W_p1"] = W_p1
        out["R_p01"] = R_p01
    return out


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


class CertLODZipFloatLMHead:
    """Single-Copy CertLOD-ZipFloat 248K-Vocab Exact Top-1 LM-Head (ZERO duplicate W_bf16!).

    Stores ONLY compact 4-bit Plane-0 (`W_p0`, `S`, `R_p0` = 4.14 b/w) alongside the already-resident
    single-copy OS-ZipFloat `lm_head` (`11.47 b/w`) -> TOTAL 15.61 b/w (< raw BF16 16.0 b/w!).
    Stage 1 scans ONLY 4-bit P0 (3.86x fewer DRAM bytes than BF16) with L2-hot upper bounds &
    GPU atomicMax seed/tau reduction; Stage 2 verifies ONLY the surviving rows directly from
    single-copy OS-ZipFloat with 100% bit-exact BF16 dot products & deterministic smallest-ID
    tie-breaking, falling back automatically to full OS-ZipFloat if survivor cap saturates.
    """

    def __init__(self, w_bf16: torch.Tensor, zf_lm: list[torch.Tensor], blk: int) -> None:
        self.zf_lm = zf_lm
        self.V, self.K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.blk = int(blk)
        self.device = w_bf16.device
        # Build ONLY Plane-0 (4-bit MSB + block-128 scale + exact L2 residual norm); drop W_p1 & W_bf16!
        packed = pack_progressive_planes(w_bf16, p0_only=True)
        self.W_p0 = packed["W_p0"].contiguous()
        self.S = packed["S"].contiguous()
        self.R_p0 = packed["R_p0"].contiguous()
        # Persistent CUDA-Graph-safe scratch workspace (zero per-call allocations!)
        self._max_b = 16
        self._cap = min(self.V * self._max_b, 65536)
        self._upper_buf = torch.empty((self._max_b, self.V), dtype=torch.float32, device=self.device)
        self._seed_pk = torch.empty((self._max_b,), dtype=torch.int64, device=self.device)
        self._best_pk = torch.empty((self._max_b,), dtype=torch.int64, device=self.device)
        self._batch_tau = torch.empty((self._max_b,), dtype=torch.float32, device=self.device)
        self._surv_b = torch.empty((self._cap,), dtype=torch.int32, device=self.device)
        self._surv_v = torch.empty((self._cap,), dtype=torch.int32, device=self.device)
        self._d_n_surv = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._out_ids = torch.empty((self._max_b,), dtype=torch.int64, device=self.device)
        self._out_vals = torch.empty((self._max_b,), dtype=torch.float32, device=self.device)
        self._ext = load_certlod_ext(self.device)

    @property
    def index_bytes(self) -> int:
        return int(self.W_p0.nbytes + self.S.nbytes + self.R_p0.nbytes)

    @torch.inference_mode()
    def argmax_exact_gpu(self, x_bf16: torch.Tensor) -> torch.Tensor:
        """100% CUDA-Graph-safe, zero-sync, zero-alloc exact Top-1 token IDs `[B]` (int64) on GPU!
        Uses warp-dot for B=1 and register-fused 4-bit P0 -> BF16 Tensor Core MMA for 2 <= B <= 16,
        with GPU self-healing exact verification (never drops survivors even if n_surv > cap)."""
        x2 = x_bf16.reshape(-1, self.K).contiguous()
        B = int(x2.shape[0])
        assert 1 <= B <= self._max_b, f"CertLODZipFloatLMHead supports 1 <= B <= {self._max_b}, got B={B}"
        x_norm = torch.linalg.vector_norm(x2.float(), dim=-1).contiguous()
        self._ext.lmhead_certlod_zipfloat_argmax_into(
            self.W_p0, self.S, self.R_p0,
            self.zf_lm, self.blk,
            x2, x_norm, self._upper_buf[:B],
            self._seed_pk[:B], self._best_pk[:B], self._batch_tau[:B],
            self._surv_b, self._surv_v, self._d_n_surv,
            self._out_ids[:B], self._out_vals[:B],
        )
        return self._out_ids[:B].clone()

    @torch.inference_mode()
    def argmax_exact(
        self,
        x_bf16: torch.Tensor,
        *,
        max_cap: int | None = None,
        fallback_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Return exact Top-1 token indices `[B]` (int64), exact logits `[B]` (fp32), and stats."""
        x2 = x_bf16.reshape(-1, self.K).contiguous()
        B = int(x2.shape[0])
        if B < 1 or B > self._max_b:
            if fallback_fn is not None:
                logits = fallback_fn(x2).float()
                vals, idxs = logits.max(dim=-1)
                return idxs, vals, {"survivors": self.V * B, "fallback": 1}
            raise ValueError(f"CertLODZipFloatLMHead supports 1 <= B <= {self._max_b}, got B={B}")
        x_norm = torch.linalg.vector_norm(x2.float(), dim=-1).contiguous()
        cap = self._cap if max_cap is None else min(self._cap, int(max_cap))
        self._ext.lmhead_certlod_zipfloat_argmax_into(
            self.W_p0, self.S, self.R_p0,
            self.zf_lm, self.blk,
            x2, x_norm, self._upper_buf[:B],
            self._seed_pk[:B], self._best_pk[:B], self._batch_tau[:B],
            self._surv_b[:cap], self._surv_v[:cap], self._d_n_surv,
            self._out_ids[:B], self._out_vals[:B],
        )
        n_surv = int(self._d_n_surv.item())
        return self._out_ids[:B].clone(), self._out_vals[:B].clone(), {
            "survivors": n_surv,
            "fallback": 1 if n_surv > cap else 0,
        }
