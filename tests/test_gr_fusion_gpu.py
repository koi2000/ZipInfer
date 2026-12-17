"""Gated Residual (HC=4) 100% Lossless Kernel Fusion tests (CPU + GPU).

Covers:
  1. CPU parity, routing guards (zip_mega_q38 compatibility, OS-ZipFloat compatibility,
     MTP cached mixer handoff), and offline SM89 Triton SASS 0-spill audit.
  2. GPU 0-1 ULP parity for ``hc_combine_and_rmsnorm`` across T in {1, 2, 4, 16, 128, 1024}
     and shipping geometries (Qwen3.8 H=2560/K=320, Qwen4-35B H=2048/K=256), including
     0-ULP batch invariance, shared vs per-stream norm weights, non-contiguous slices, and
     direct ``out=`` writeback.
  3. GPU 0-1 ULP parity for ``hc_silu_up_gate_mix`` across T in {1, 2, 4, 16}.
  4. Full multi-layer ``Qwen4ExpModel`` (with PLE on layer 1 + feature sinks) and
     ``Qwen4ExpMTPDraft`` parity between ``ZIPINFER_MODE=auto|deterministic|off``.
  5. CUDA Graph capture & replay bit-exactness across T in {1, 4, 16}.
  6. Microbenchmark latency speedup of fused vs unfused kernels.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.qwen4_exp.hc import GatedResidual, grouped_plus_one_rms_norm
from freetoken.models.qwen4_exp.model import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForCausalLM,
    _can_use_fused_layer,
)
from freetoken.models.qwen4_exp.mtp import Qwen4ExpMTPDraft

from tests.models.qwen4_exp.common import EOS, hash_constants, hf_config, toy_hf_config

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ensure_tp() -> None:
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact ULP distance between two BF16 tensors (handles sign boundary cleanly)."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    ai = a.contiguous().view(torch.int16).to(torch.int32)
    bi = b.contiguous().view(torch.int16).to(torch.int32)
    # Map sign-magnitude BF16 bits to lexicographically ordered signed integers.
    ao = torch.where(ai < 0, -0x8000 - ai, ai)
    bo = torch.where(bi < 0, -0x8000 - bi, bi)
    return (ao - bo).abs()


def _bf16_ulp_diff_away_from_zero(a: torch.Tensor, b: torch.Tensor, near_zero_eps: float = 1e-4) -> torch.Tensor:
    """ULP distance ignoring sub-1e-4 cancellation around zero where 1e-7 fp32 diff spans many BF16 exponents."""
    ulp = _bf16_ulp_diff(a, b)
    abs_diff = (a.float() - b.float()).abs()
    return torch.where(abs_diff <= near_zero_eps, torch.zeros_like(ulp), ulp)


def _fill_op(op, seed: int, scale: float = 0.05, device: torch.device | str = "cpu") -> None:
    from freetoken.layers import iter_moe_layers

    gen = torch.Generator(device=device).manual_seed(seed)
    for tensor in op.state_dict().values():
        if tensor.is_floating_point():
            tensor.normal_(0.0, scale, generator=gen)
        else:
            tensor.zero_()
    for layer in iter_moe_layers(op):
        layer._expert_banks = {
            role: torch.randn((layer.num_experts, *spec.shape), generator=gen, device=device, dtype=spec.dtype) * scale
            for role, spec in layer.quant_method.layout().items()
        }


# --------------------------------------------------------------------------------------
# CPU unit tests & offline SM89 SASS audit (always run even with CUDA_VISIBLE_DEVICES="")
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [0, 1, 7])
def test_cpu_combine_and_rmsnorm_and_mix_from_normed_parity(tokens: int):
    _ensure_tp()
    torch.manual_seed(0)
    cfg = parse_config(toy_hf_config(4))
    args = cfg.qwen4_args
    hc1 = GatedResidual(cfg)
    hc2 = GatedResidual(cfg)
    _fill_op(hc1, seed=11)
    _fill_op(hc2, seed=12)

    R = torch.randn(tokens, args.ple_state_width)
    y = torch.randn(tokens, args.hidden_size)
    _, s = hc1.mix(R)
    assert s is not None

    # Reference unfused chain
    r_ref = hc1.combine(R, y, s)
    x_ref, s2_ref = hc2.mix(r_ref)

    # Fused combine_and_rmsnorm (GroupedPlusOneRMSNorm arg) + mix_from_normed
    r_fused, rn_fused = hc1.combine_and_rmsnorm(R, y, s, hc2.hc_norm)
    x_fused, s2_fused = hc2.mix_from_normed(rn_fused)
    assert torch.equal(r_fused, r_ref)
    assert torch.equal(x_fused, x_ref)
    assert s2_fused is not None and s2_ref is not None and torch.equal(s2_fused, s2_ref)

    # Fused combine_and_rmsnorm (explicit weight + eps + out= buffer)
    out_buf = torch.empty_like(R)
    r_out, rn_out = hc1.combine_and_rmsnorm(R, y, s, hc2.hc_norm.weight, hc2.hc_norm.eps, out=out_buf)
    assert r_out.data_ptr() == out_buf.data_ptr()
    assert torch.equal(r_out, r_ref)
    assert torch.equal(rn_out, rn_fused)


def test_cpu_zip_mega_layer_routing_logic():
    _ensure_tp()
    cfg = parse_config(toy_hf_config(4))
    layer = Qwen4ExpDecoderLayer(cfg, layer_id=0)
    h1 = torch.empty(1, cfg.qwen4_args.ple_state_width)
    h4 = torch.empty(4, cfg.qwen4_args.ple_state_width)
    b_decode = SimpleNamespace(phase="decode")
    b_verify = SimpleNamespace(phase="verify")
    b_prefill = SimpleNamespace(phase="prefill")

    # Unpatched layer always allows fused path
    assert _can_use_fused_layer(layer, h1, b_decode) is True
    assert _can_use_fused_layer(layer, h4, b_decode) is True

    # Simulated zip_mega_q38 hook: only T==1 decode uses C++ megakernel; all else uses fused path
    def _gdn_layer_forward(self, hidden, batch):
        return hidden

    layer.forward = types.MethodType(_gdn_layer_forward, layer)
    assert _can_use_fused_layer(layer, h1, b_decode) is False
    assert _can_use_fused_layer(layer, h4, b_decode) is True
    assert _can_use_fused_layer(layer, h1, b_verify) is True
    assert _can_use_fused_layer(layer, h1, b_prefill) is True

    # Arbitrary user/test monkeypatch must always be respected (never bypassed)
    def _custom_mock(self, hidden, batch):
        return hidden

    layer.forward = types.MethodType(_custom_mock, layer)
    assert _can_use_fused_layer(layer, h1, b_decode) is False
    assert _can_use_fused_layer(layer, h4, b_prefill) is False


def test_cpu_can_fuse_up_gate_mix_guards():
    _ensure_tp()
    cfg = parse_config(toy_hf_config(4))
    hc = GatedResidual(cfg)
    rn = torch.randn(4, cfg.qwen4_args.ple_state_width)
    # CPU tensor must return False
    assert hc._can_fuse_up_gate_mix(rn) is False

    # Simulated OS-ZipFloat compression (weight=None, _zf set, patched forward) must return False
    hc.input_mix_weight_up._zf = [torch.empty(1)]
    hc.input_mix_weight_up.weight = None
    assert hc._can_fuse_up_gate_mix(rn) is False


def test_cpu_mtp_cached_mixer_handoff():
    _ensure_tp()
    cfg = parse_config(toy_hf_config(4))
    target = Qwen4ExpForCausalLM(cfg)
    draft = Qwen4ExpMTPDraft(cfg, target)
    _fill_op(draft, seed=31)

    R = torch.randn(3, cfg.qwen4_args.ple_state_width)
    ref = draft.hyper_connection_mixer.mix(R)[0]

    # Valid cached handoff returns exact match and clears cache
    rn = grouped_plus_one_rms_norm(
        R,
        draft.hyper_connection_mixer.hc_norm.weight,
        draft.hyper_connection_mixer.hc_norm.eps,
        draft.hc_count,
    )
    draft._cached_mixer = (R, R._version, rn)
    got = draft.head_input(R)
    assert draft._cached_mixer is None
    assert torch.equal(got, ref)

    # In-place mutation invalidates cache via _version and recomputes cleanly
    R_mut = R.clone()
    draft._cached_mixer = (R_mut, R_mut._version, rn)
    R_mut.add_(0.25)
    got_mut = draft.head_input(R_mut)
    ref_mut = draft.hyper_connection_mixer.mix(R_mut)[0]
    assert torch.equal(got_mut, ref_mut)


def test_cpu_triton_sm89_offline_compile_zero_spills():
    """Compile all GR fusion Triton kernels offline to SM89 cubin and verify 0 stack/local spills."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda-13.2/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump not available")

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from freetoken.kernel.triton.hc import (
        _hc_combine_norm_kernel,
        _hc_silu_up_gate_mix_m1_kernel,
        _hc_silu_up_gate_mix_tc_kernel,
    )

    target = GPUTarget("cuda", 89, 32)

    def _audit(src, options=None):
        compiled = triton.compile(src, target=target, options=options or {})
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            out = subprocess.check_output([cuobjdump, "-res-usage", f.name], text=True)
        res_lines = [line.strip() for line in out.splitlines() if "REG:" in line]
        assert res_lines, f"missing REG line in cuobjdump output:\n{out}"
        for line in res_lines:
            assert "STACK:0" in line, f"stack spill detected: {line}"
            assert "LOCAL:0" in line, f"local spill detected: {line}"

    for hc_dim, k_dim in ((2560, 320), (2048, 256)):
        _audit(
            ASTSource(
                fn=_hc_combine_norm_kernel,
                signature={
                    "block_ptr": "*bf16",
                    "res_ptr": "*bf16",
                    "inj_ptr": "*bf16",
                    "w_ptr": "*bf16",
                    "out_ptr": "*bf16",
                    "y_ptr": "*bf16",
                    "stride_block": "i32",
                    "stride_res": "i32",
                    "stride_inj": "i32",
                    "stride_out": "i32",
                    "stride_y": "i32",
                },
                constexprs={
                    "HC_DIM": hc_dim,
                    "HC": 4,
                    "W_SHARED": False,
                    "EPS": 1e-6,
                    "BLOCK_SIZE": 512,
                    "launch_pdl": False,
                },
            ),
            options={"num_warps": 8},
        )
        _audit(
            ASTSource(
                fn=_hc_silu_up_gate_mix_m1_kernel,
                signature={
                    "lora_ptr": "*bf16",
                    "rn_ptr": "*bf16",
                    "w_ptr": "*bf16",
                    "out_ptr": "*bf16",
                    "stride_wn": "i32",
                },
                constexprs={
                    "HC_DIM": hc_dim,
                    "K": k_dim,
                    "HC": 4,
                    "BLOCK_N": 8,
                    "BLOCK_K": 64,
                    "EVEN_K": True,
                    "launch_pdl": False,
                },
            ),
            options={"num_warps": 4, "num_stages": 2},
        )
        _audit(
            ASTSource(
                fn=_hc_silu_up_gate_mix_tc_kernel,
                signature={
                    "lora_ptr": "*bf16",
                    "rn_ptr": "*bf16",
                    "w_ptr": "*bf16",
                    "out_ptr": "*bf16",
                    "N": "i32",
                    "stride_lora": "i32",
                    "stride_rn": "i32",
                    "stride_wn": "i32",
                    "stride_out": "i32",
                },
                constexprs={
                    "HC_DIM": hc_dim,
                    "K": k_dim,
                    "HC": 4,
                    "BLOCK_M": 16,
                    "BLOCK_N": 32,
                    "BLOCK_K": 32,
                    "EVEN_K": True,
                    "launch_pdl": False,
                },
            ),
            options={"num_warps": 4, "num_stages": 3},
        )


# --------------------------------------------------------------------------------------
# GPU tests: 0-1 ULP parity, batch invariance, CUDA Graphs, full model, & microbenchmark
# --------------------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("hc_dim,lowrank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("T", [1, 2, 4, 16, 128, 1024])
@pytest.mark.parametrize("shared_w", [False, True])
def test_gpu_hc_combine_and_rmsnorm_parity(hc_dim: int, lowrank: int, T: int, shared_w: bool):
    from freetoken.kernel.triton.hc import (
        grouped_gemma_rmsnorm,
        hc_combine,
        hc_combine_and_rmsnorm,
    )

    hc_count = 4
    eps = 1e-6
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1000 + hc_dim + T + int(shared_w))

    R = torch.randn((T, hc_count * hc_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    y = torch.randn((T, hc_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    # Use a realistic column slice with stride(0) = lowrank + 16 (matching GatedResidual._down)
    pad = (-(lowrank + hc_count)) % 16
    down_buf = torch.randn((T, lowrank + hc_count + pad), device=dev, dtype=torch.bfloat16, generator=gen)
    s = down_buf[:, lowrank : lowrank + hc_count]
    assert s.stride(0) == lowrank + hc_count + pad and s.stride(1) == 1
    w = torch.randn((hc_dim if shared_w else hc_count * hc_dim,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    # Unfused Triton reference
    r_unfused = hc_combine(R, y, s, hc_count)
    x_unfused = grouped_gemma_rmsnorm(r_unfused, w, eps, hc_count)

    # Pure FP32-accumulated PyTorch reference
    inj_f = 2.0 * torch.sigmoid(s.float() / hc_count)
    r_torch = (
        R.float().unflatten(-1, (hc_count, hc_dim))
        + y.float().unsqueeze(-2) * inj_f.unsqueeze(-1)
    ).flatten(-2).to(torch.bfloat16)
    w_full = w.repeat(hc_count) if shared_w else w
    x_torch = grouped_plus_one_rms_norm(r_torch, w_full, eps, hc_count)

    # Fused kernel
    r_fused, x_fused = hc_combine_and_rmsnorm(R, y, s, w, eps, hc_count)

    # R_next must be 0-ULP bit-exact to unfused hc_combine and <= 1 ULP to torch fp32 ref
    assert torch.equal(r_fused, r_unfused), f"R_next max ULP={_bf16_ulp_diff(r_fused, r_unfused).max().item()}"
    assert _bf16_ulp_diff_away_from_zero(r_fused, r_torch).max().item() <= 1

    # X_next must be 0-1 ULP vs unfused Triton and fp32 ref on identical R_next (<= 2 ULP end-to-end vs torch sigmoid)
    ulp_triton = _bf16_ulp_diff(x_fused, x_unfused).max().item()
    x_torch_same_r = grouped_plus_one_rms_norm(r_fused, w_full, eps, hc_count)
    ulp_torch_norm = _bf16_ulp_diff_away_from_zero(x_fused, x_torch_same_r).max().item()
    ulp_torch_e2e = _bf16_ulp_diff_away_from_zero(x_fused, x_torch).max().item()
    assert ulp_triton <= 1, f"X_next vs unfused Triton max ULP={ulp_triton}"
    assert ulp_torch_norm <= 1, f"X_next vs torch norm(r_fused) max ULP={ulp_torch_norm}"
    assert ulp_torch_e2e <= 2, f"X_next vs torch e2e max ULP={ulp_torch_e2e}"

    # Direct out= destination buffer must be 0-ULP identical
    r_dest = torch.empty_like(R)
    r_out, x_out = hc_combine_and_rmsnorm(R, y, s, w, eps, hc_count, out=r_dest)
    assert r_out.data_ptr() == r_dest.data_ptr()
    assert torch.equal(r_out, r_fused)
    assert torch.equal(x_out, x_fused)


@requires_cuda
@pytest.mark.parametrize("hc_dim", [2560, 2048])
def test_gpu_hc_combine_and_rmsnorm_batch_invariant(hc_dim: int):
    """Row 0 at T=1 must be 0-ULP bit-exact to row 0 at T in {2, 4, 16, 128}."""
    from freetoken.kernel.triton.hc import hc_combine_and_rmsnorm

    hc_count = 4
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(42 + hc_dim)
    R_big = torch.randn((128, hc_count * hc_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    y_big = torch.randn((128, hc_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    s_big = torch.randn((128, hc_count), device=dev, dtype=torch.bfloat16, generator=gen)
    w = torch.randn((hc_count * hc_dim,), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1

    r1, x1 = hc_combine_and_rmsnorm(R_big[:1], y_big[:1], s_big[:1], w, 1e-6, hc_count)
    for T in (2, 4, 16, 128):
        rT, xT = hc_combine_and_rmsnorm(R_big[:T], y_big[:T], s_big[:T], w, 1e-6, hc_count)
        assert torch.equal(rT[:1], r1), f"R_next batch invariance violated at T={T}"
        assert torch.equal(xT[:1], x1), f"X_next batch invariance violated at T={T}"


@requires_cuda
@pytest.mark.parametrize("hc_dim,lowrank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("T", [1, 2, 4, 16])
def test_gpu_hc_silu_up_gate_mix_parity(hc_dim: int, lowrank: int, T: int):
    from freetoken.kernel.triton.hc import hc_gate_mix, hc_silu, hc_silu_up_gate_mix

    hc_count = 4
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2000 + hc_dim + T)

    pad = (-(lowrank + hc_count)) % 16
    down_buf = torch.randn((T, lowrank + hc_count + pad), device=dev, dtype=torch.bfloat16, generator=gen)
    lora = down_buf[:, :lowrank]  # non-contiguous row stride, unit inner stride
    rn = torch.randn((T, hc_count * hc_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    w_up = torch.randn((hc_count * hc_dim, lowrank), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05

    # Unfused Triton + cuBLAS BF16 reference
    lora_act = hc_silu(lora, hc_count)
    gate_ref = F.linear(lora_act, w_up)
    out_unfused = hc_gate_mix(rn, gate_ref, hc_count)

    # Pure FP32 reference
    la_f = F.silu(lora.float() / hc_count).to(torch.bfloat16).float()
    gate_f = F.linear(la_f, w_up.float()).to(torch.bfloat16).float()
    out_torch = (
        torch.sigmoid(gate_f).unflatten(-1, (hc_count, hc_dim))
        * rn.float().unflatten(-1, (hc_count, hc_dim))
    ).mean(-2).to(torch.bfloat16)

    out_fused = hc_silu_up_gate_mix(lora, rn, w_up, hc_count)

    ulp_unfused = _bf16_ulp_diff(out_fused, out_unfused).max().item()
    ulp_torch = _bf16_ulp_diff_away_from_zero(out_fused, out_torch).max().item()
    assert ulp_unfused <= 1, f"hc_silu_up_gate_mix vs unfused max ULP={ulp_unfused}"
    assert ulp_torch <= 2, f"hc_silu_up_gate_mix vs torch fp32 max ULP={ulp_torch}"


@requires_cuda
@pytest.mark.parametrize("mode", ["auto", "deterministic", "off"])
@pytest.mark.parametrize("simulate_zf", [False, True])
def test_gpu_gated_residual_chain_modes_and_os_zipfloat_compat(monkeypatch, mode: str, simulate_zf: bool):
    from freetoken.utils.torch_utils import torch_dtype

    _ensure_tp()
    monkeypatch.setenv("ZIPINFER_MODE", mode)
    cfg = parse_config(hf_config(4, hidden=256, hc_lowrank=32))
    dev = torch.device("cuda")
    with torch.device(dev), torch_dtype(torch.bfloat16):
        hc1 = GatedResidual(cfg)
        hc2 = GatedResidual(cfg)
    _fill_op(hc1, seed=51, device=dev)
    _fill_op(hc2, seed=52, device=dev)

    # Save unfused reference weights BEFORE simulating OS-ZipFloat
    w2_up_ref = hc2.input_mix_weight_up.weight.clone()
    zf_calls = []
    if simulate_zf:
        hc2.input_mix_weight_up._zf = [w2_up_ref]
        hc2.input_mix_weight_up.weight = None

        def _fake_zf_forward(self, x: torch.Tensor) -> torch.Tensor:
            zf_calls.append(x.shape)
            return F.linear(x, self._zf[0])

        hc2.input_mix_weight_up.forward = types.MethodType(_fake_zf_forward, hc2.input_mix_weight_up)

    gen = torch.Generator(device=dev).manual_seed(53)
    for T in (1, 4, 16, 32):
        R = torch.randn((T, cfg.qwen4_args.ple_state_width), device=dev, dtype=torch.bfloat16, generator=gen)
        y = torch.randn((T, cfg.qwen4_args.hidden_size), device=dev, dtype=torch.bfloat16, generator=gen)
        _, s1 = hc1.mix(R)
        assert s1 is not None

        r_unfused = hc1.combine(R, y, s1)
        x_unfused, s2_unfused = hc2.mix(r_unfused)

        r_fused, rn_fused = hc1.combine_and_rmsnorm(R, y, s1, hc2.hc_norm)
        x_fused, s2_fused = hc2.mix_from_normed(rn_fused)

        assert torch.equal(r_fused, r_unfused)
        assert _bf16_ulp_diff(x_fused, x_unfused).max().item() <= 1
        assert s2_fused is not None and s2_unfused is not None
        assert _bf16_ulp_diff(s2_fused, s2_unfused).max().item() <= 1

    if simulate_zf:
        assert len(zf_calls) == 8  # 4 T values x (unfused + fused)


@requires_cuda
def test_gpu_decoder_stack_fused_vs_unfused_and_ple(monkeypatch):
    """Full 4-layer Qwen4ExpModel (with PLE on layer 1) matches between ZIPINFER_MODE=auto and off."""
    import freetoken.core as core
    from freetoken.core import Context, set_global_ctx
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.layers import BaseOP, LinearReplicated
    from freetoken.layers.rotary import get_rope
    from freetoken.models.qwen4_exp import model as model_module
    from freetoken.models.qwen4_exp.attention import TorchDenseQSAReference
    from freetoken.models.qwen4_exp.ple import GpuResidentTable
    from freetoken.utils.torch_utils import torch_dtype

    get_rope.cache_clear()

    class _StubLinear(BaseOP):
        def __init__(self, config, layer_id, prefix=""):
            self.out_proj = LinearReplicated(config.hidden_size, config.hidden_size, has_bias=False)

        def forward(self, x):
            return self.out_proj.forward(x)

    _ensure_tp()
    cfg = parse_config(toy_hf_config(4))
    args = cfg.qwen4_args
    dev, dtype = torch.device("cuda"), torch.bfloat16
    monkeypatch.setattr(model_module, "build_linear_mixer", _StubLinear)

    def _run_mode(mode: str):
        monkeypatch.setenv("ZIPINFER_MODE", mode)
        with torch.device(dev), torch_dtype(dtype):
            model = model_module.Qwen4ExpForCausalLM(cfg)
        _fill_op(model, seed=77, device=dev)
        gen = torch.Generator(device=dev).manual_seed(78)
        multipliers, sizes, offsets = hash_constants(args)
        table = torch.randn(4096, args.ngram_head_dim, generator=gen, device=dev, dtype=dtype) * 0.05
        for ple in model.model.ple_layers:
            ple.ple_embedding.layer_multipliers.copy_(multipliers)
            ple.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
            ple.ple_embedding.ngram_heads_offsets.copy_(offsets)
            ple.ple_embedding.attach_table(GpuResidentTable(table, dtype=dtype))

        num_slots, max_len = 4, 64
        pool = LinearStatePool(cfg.linear_attention_group(), num_slots, dtype, dev, slot_states=cfg.slot_states)
        core._GLOBAL_CTX = None
        ctx = Context(page_size=64)
        ctx.attn_backend = TorchDenseQSAReference(cfg, num_slots, max_len, dev, dtype)
        ctx.linear_state_pool = pool
        set_global_ctx(ctx)

        prompts = [[3, 4, EOS, 5, 6, 8], [2, EOS, 11, 12], [9, 10, 11, 12, 13]]
        reqs = [
            SimpleNamespace(
                extend_len=len(p),
                cached_len=0,
                table_idx=i + 1,
                linear_slot_idx=None,
                input_ids=torch.tensor(p, dtype=torch.int64),
            )
            for i, p in enumerate(prompts)
        ]
        flat = [t for p in prompts for t in p]
        last = torch.tensor([sum(len(p) for p in prompts[: i + 1]) - 1 for i in range(len(prompts))], device=dev)
        positions = torch.cat([torch.arange(len(p)) for p in prompts]).to(dev)
        captured = {}

        class _Sink:
            wanted_layers = (0, 1, 2, 3)

            def layer_output(self, lid, hidden, num_streams=1):
                captured[lid] = hidden.clone()

            def final_hidden(self, hidden):
                captured["final"] = hidden.clone()

        batch = SimpleNamespace(
            padded_reqs=reqs,
            reqs=reqs,
            size=len(reqs),
            phase="prefill",
            is_prefill=True,
            is_decode=False,
            input_ids=torch.tensor(flat, dtype=torch.int64, device=dev),
            positions=positions,
            get_attn_positions=lambda: positions,
            mm_embeds=None,
            features=_Sink(),
            attn_metadata=SimpleNamespace(get_last_indices=lambda bs: last[:bs]),
        )
        with ctx.forward_batch(batch):
            pf_logits = model.forward().clone()

        for r, p in zip(reqs, prompts):
            r.cached_len = len(p)
            r.extend_len = 1
            r.input_ids = torch.cat([r.input_ids, torch.tensor([14], dtype=torch.int64)])
        dec_pos = torch.tensor([len(p) for p in prompts], dtype=torch.int64, device=dev)
        decode = SimpleNamespace(
            padded_reqs=reqs,
            reqs=reqs,
            size=len(reqs),
            phase="decode",
            is_prefill=False,
            is_decode=True,
            input_ids=torch.tensor([14] * len(reqs), dtype=torch.int64, device=dev),
            positions=dec_pos,
            get_attn_positions=lambda: dec_pos,
            mm_embeds=None,
            features=None,
            attn_metadata=None,
        )
        with ctx.forward_batch(decode):
            dec_logits = model.forward().clone()
        return pf_logits, dec_logits, captured

    pf_off, dec_off, cap_off = _run_mode("off")
    pf_det, dec_det, cap_det = _run_mode("deterministic")
    pf_auto, dec_auto, cap_auto = _run_mode("auto")

    for tag, pf_got, dec_got, cap_got in (("det", pf_det, dec_det, cap_det), ("auto", pf_auto, dec_auto, cap_auto)):
        for k in (0, 1, 2, 3, "final"):
            torch.testing.assert_close(cap_got[k], cap_off[k], rtol=2e-2, atol=2e-2, msg=f"{tag} layer {k}")
        torch.testing.assert_close(pf_got, pf_off, rtol=2e-2, atol=2e-2, msg=f"{tag} prefill logits")
        torch.testing.assert_close(dec_got, dec_off, rtol=2e-2, atol=2e-2, msg=f"{tag} decode logits")
        assert torch.equal(pf_got.argmax(-1), pf_off.argmax(-1)), f"{tag} prefill greedy mismatch"
        assert torch.equal(dec_got.argmax(-1), dec_off.argmax(-1)), f"{tag} decode greedy mismatch"


@requires_cuda
@pytest.mark.parametrize("T", [1, 4, 16])
def test_gpu_cuda_graph_capture_and_replay(monkeypatch, T: int):
    """CUDA Graph capture & multi-input replay of fused GatedResidual chain is 0-ULP bit-exact to eager."""
    from freetoken.utils.torch_utils import torch_dtype

    _ensure_tp()
    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    cfg = parse_config(hf_config(4, hidden=2560, hc_lowrank=320))
    dev = torch.device("cuda")
    with torch.device(dev), torch_dtype(torch.bfloat16):
        hcs = [GatedResidual(cfg) for _ in range(4)]
        mixer = GatedResidual(cfg, use_combine=False)
    for i, hc in enumerate(hcs):
        _fill_op(hc, seed=100 + i, device=dev)
    _fill_op(mixer, seed=199, device=dev)

    width = cfg.qwen4_args.ple_state_width
    hidden = cfg.qwen4_args.hidden_size

    def _run_chain(r_in: torch.Tensor, ys: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        r = r_in
        rn = None
        for idx, hc in enumerate(hcs):
            x, s = hc.mix_from_normed(rn) if rn is not None else hc.mix(r)
            assert s is not None
            nxt_norm = hcs[idx + 1].hc_norm if idx + 1 < len(hcs) else mixer.hc_norm
            r, rn = hc.combine_and_rmsnorm(r, x + ys[idx], s, nxt_norm)
        assert rn is not None
        return r, mixer.mix_from_normed(rn)[0]

    static_r = torch.randn((T, width), device=dev, dtype=torch.bfloat16)
    static_ys = [torch.randn((T, hidden), device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(4)]

    # Warmup outside graph so Triton JIT compilation finishes cleanly before capture
    s_cap = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_cap):
        _ = _run_chain(static_r, static_ys)
    s_cap.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s_cap):
        g_r_out, g_x_out = _run_chain(static_r, static_ys)
    s_cap.synchronize()

    for step in range(3):
        gen = torch.Generator(device=dev).manual_seed(300 + T * 10 + step)
        new_r = torch.randn((T, width), device=dev, dtype=torch.bfloat16, generator=gen)
        new_ys = [torch.randn((T, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.1 for _ in range(4)]
        static_r.copy_(new_r)
        for dst, src in zip(static_ys, new_ys):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize(dev)

        eager_r, eager_x = _run_chain(new_r, new_ys)
        assert torch.equal(g_r_out, eager_r), f"CUDA Graph R mismatch at T={T} step={step}"
        assert torch.equal(g_x_out, eager_x), f"CUDA Graph X mismatch at T={T} step={step}"


@requires_cuda
def test_gpu_microbenchmark_speedup():
    """Microbenchmark fused hc_combine_and_rmsnorm (T=1..4096) & T=1 hc_silu_up_gate_mix in cold-L2 CUDA Graphs."""
    from freetoken.kernel.triton.hc import (
        grouped_gemma_rmsnorm,
        hc_combine,
        hc_combine_and_rmsnorm,
        hc_gate_mix,
        hc_silu,
        hc_silu_up_gate_mix,
    )

    dev = torch.device("cuda")
    hc_count = 4
    eps = 1e-6

    def _bench_graph_cold(fn_list, replays: int = 8) -> float:
        s_cap = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s_cap):
            for fn in fn_list:
                fn()
        s_cap.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s_cap):
            for fn in fn_list:
                fn()
        s_cap.synchronize()
        g.replay()
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(replays):
            g.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        return ev0.elapsed_time(ev1) * 1000.0 / (len(fn_list) * replays)

    print("\n=== GR Fusion Cold-L2 CUDA-Graph Microbenchmark (pure GPU us/call, RTX 4090) ===")
    for label, hc_dim, lowrank, n_bounds in (
        ("Qwen3.8-Flash-Next (H=2560, 95 bounds)", 2560, 320, 95),
        ("Qwen4-35B-A3B      (H=2048, 79 bounds)", 2048, 256, 79),
    ):
        print(f"\n[{label}]")
        for T in (1, 2, 4, 16, 128, 1024, 4096):
            n_buf = 16 if T <= 128 else (8 if T == 1024 else 2)
            bufs = [
                (
                    torch.randn((T, hc_count * hc_dim), device=dev, dtype=torch.bfloat16),
                    torch.randn((T, hc_dim), device=dev, dtype=torch.bfloat16),
                    torch.randn((T, hc_count), device=dev, dtype=torch.bfloat16),
                    torch.randn((hc_count * hc_dim,), device=dev, dtype=torch.bfloat16) * 0.1,
                )
                for _ in range(n_buf)
            ]
            t_unfused = _bench_graph_cold(
                [lambda R=R, y=y, s=s, w=w: grouped_gemma_rmsnorm(hc_combine(R, y, s, hc_count), w, eps, hc_count) for R, y, s, w in bufs]
            )
            t_fused = _bench_graph_cold(
                [lambda R=R, y=y, s=s, w=w: hc_combine_and_rmsnorm(R, y, s, w, eps, hc_count) for R, y, s, w in bufs]
            )
            speedup = t_unfused / max(t_fused, 1e-6)
            step_save_ms = (t_unfused - t_fused) * n_bounds / 1000.0
            print(
                f"  combine+norm  T={T:4d}: unfused={t_unfused:7.2f} us  fused={t_fused:7.2f} us  "
                f"speedup={speedup:4.2f}x  step_save={step_save_ms:+6.3f} ms"
            )
            assert t_fused < t_unfused, f"fused not faster than unfused at H={hc_dim} T={T}: {t_fused} vs {t_unfused}"
            del bufs
            torch.cuda.empty_cache()

        # T=1 decode cold-L2 silu+up+gate_mix across 24 distinct W_up matrices (>96 MiB > 72 MiB L2)
        n_w = 24
        w_list = [torch.randn((hc_count * hc_dim, lowrank), device=dev, dtype=torch.bfloat16) * 0.05 for _ in range(n_w)]
        l_list = [torch.randn((1, lowrank), device=dev, dtype=torch.bfloat16) for _ in range(n_w)]
        r_list = [torch.randn((1, hc_count * hc_dim), device=dev, dtype=torch.bfloat16) for _ in range(n_w)]
        t_unfused = _bench_graph_cold(
            [lambda l=l, r=r, w=w: hc_gate_mix(r, F.linear(hc_silu(l, hc_count), w), hc_count) for l, r, w in zip(l_list, r_list, w_list)]
        )
        t_fused = _bench_graph_cold(
            [lambda l=l, r=r, w=w: hc_silu_up_gate_mix(l, r, w, hc_count) for l, r, w in zip(l_list, r_list, w_list)]
        )
        speedup = t_unfused / max(t_fused, 1e-6)
        step_save_ms = (t_unfused - t_fused) * (n_bounds + 2) / 1000.0
        print(
            f"  silu+up+mix   T=   1: unfused={t_unfused:7.2f} us  fused={t_fused:7.2f} us  "
            f"speedup={speedup:4.2f}x  step_save={step_save_ms:+6.3f} ms"
        )
        assert t_fused < t_unfused, f"T=1 silu+up+mix not faster at H={hc_dim}: {t_fused} vs {t_unfused}"
        del w_list, l_list, r_list
        torch.cuda.empty_cache()
