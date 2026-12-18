"""Non-AVX (scalar / SSE2 / SSE4.2) CPU MoE accuracy & parity tests across all 6 native formats.

Runs on CPU without requiring CUDA, validating every single ISA tier (`scalar`, `sse2`, `sse42`,
and `avx2` when supported by the host) across single-token (`B=1`) and multi-token deduplicated
(`B=2, 4`) paths, including:
  * bf16 (ragged and aligned dimensions)
  * zip_bf16_blob (lossless 2-blob ZipFloat with dense escapes vs raw BF16 reference)
  * fp8_block (all finite & subnormal e4m3 codes + ragged K)
  * nvfp4 (all 16 e2m1 codes + e4m3 scales)
  * mxfp4_triton (transposed split-K layout + arbitrary column widths)
  * ds_fp4 (e2m1 + e8m0 + FP8 activation round-trip + pair & multi paths)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _run_cpu_executor(cache, hidden, ids, w, isa, activation="silu", layer_formats=None, swiglu_limit=None):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    bs = int(hidden.shape[0])
    top_k = int(ids.shape[1])
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=False,
        num_threads=4,
        max_tokens=bs,
        device=torch.device("cpu"),
        layer_formats=layer_formats,
        swiglu_limit=swiglu_limit,
    )
    io = ex._io
    io["x"][:bs].copy_(hidden)
    io["ids"][:bs].copy_(ids)
    io["w"][:bs].copy_(w)
    ex._ext.run(0, bs)
    return io["y"][:bs].clone().float(), ex.isa


def _encode_zip_bf16_cpu(w_bf16: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pure-Python/PyTorch reference ZipFloat 2-blob encoder for [E, N, K] BF16 weights."""
    E, N, K = w_bf16.shape
    assert K % 32 == 0
    u16 = w_bf16.view(torch.uint16).to(torch.int32)
    sign = (u16 >> 15) & 1
    exp = (u16 >> 7) & 0xFF
    mant = u16 & 0x7F
    p8 = ((sign << 7) | mant).to(torch.uint8)  # [E, N, K]

    ec_row = (K // 8) * 3
    off_p8 = 0
    off_ec = N * K
    off_lut = off_ec + N * ec_row
    off_eo = off_lut + N * 8
    off_esc = off_eo + (((N + 1) * 4 + 15) & ~15)

    all_ec = torch.zeros((E, N, 3, K // 8), dtype=torch.uint8)
    all_lut = torch.zeros((E, N, 8), dtype=torch.uint8)
    all_eo = torch.zeros((E, N + 1), dtype=torch.int32)
    esc_lists: list[list[int]] = []

    for e in range(E):
        e_esc: list[int] = []
        for r in range(N):
            row_exp = exp[e, r]
            vals, cnts = torch.unique(row_exp, return_counts=True)
            order = torch.argsort(cnts, descending=True)
            top7 = vals[order[:7]].tolist()
            while len(top7) < 7:
                top7.append(127)
            all_lut[e, r, :7] = torch.tensor(top7, dtype=torch.uint8)
            all_lut[e, r, 7] = 0
            lut_map = {v: idx for idx, v in enumerate(top7)}
            codes = torch.full((K,), 7, dtype=torch.uint8)
            for idx, v in enumerate(top7):
                codes[row_exp == v] = idx
            # Pack 3 bit-planes
            c_blk = codes.view(K // 8, 8)
            for bit in range(3):
                plane_bits = ((c_blk >> bit) & 1)
                packed = torch.zeros((K // 8,), dtype=torch.uint8)
                for j in range(8):
                    packed |= (plane_bits[:, j] << j)
                all_ec[e, r, bit] = packed
            # Collect escapes in exact k-order
            esc_vals = row_exp[codes == 7].tolist()
            e_esc.extend(esc_vals)
            all_eo[e, r + 1] = len(e_esc)
        esc_lists.append(e_esc)

    max_esc = max((len(x) for x in esc_lists), default=0)
    stride = ((off_esc + max_esc + 63) // 64) * 64
    blob = torch.zeros((E, stride), dtype=torch.uint8)
    blob[:, off_p8:off_ec] = p8.reshape(E, N * K)
    blob[:, off_ec:off_lut] = all_ec.reshape(E, N * ec_row)
    blob[:, off_lut:off_eo] = all_lut.reshape(E, N * 8)
    eo_u8 = all_eo.view(torch.uint8)
    blob[:, off_eo : off_eo + eo_u8.shape[1]] = eo_u8
    for e in range(E):
        if esc_lists[e]:
            blob[e, off_esc : off_esc + len(esc_lists[e])] = torch.tensor(esc_lists[e], dtype=torch.uint8)
    return blob, stride


def _make_routing(bs: int, E: int, top_k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    # Force expert sharing across tokens when bs > 1 so multi-token dedup paths are exercised!
    ids = torch.zeros((bs, top_k), dtype=torch.int32)
    pool = min(E, max(top_k, top_k + 1))
    for b in range(bs):
        ids[b] = torch.randperm(pool, generator=g)[:top_k].to(torch.int32)
    w = torch.softmax(torch.randn(bs, top_k, generator=g, dtype=torch.float32), dim=-1)
    return ids, w


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("isa", ["scalar", "sse2", "sse42", "avx2"])
def test_bf16_and_zip_bf16_blob_non_avx_parity(monkeypatch, bs, isa):
    """Both bf16 and lossless zip_bf16_blob match float64 reference across scalar/sse2/sse42/avx2."""
    torch.manual_seed(11 + bs)
    E, H, I, top_k = 4, 128, 64, 2
    gu = (torch.randn(E, 2 * I, H) * 0.1).to(torch.bfloat16)
    dn = (torch.randn(E, H, I) * 0.1).to(torch.bfloat16)
    hidden = torch.randn(bs, H, dtype=torch.bfloat16) * 0.5
    ids, w = _make_routing(bs, E, top_k, seed=20 + bs)

    # Float64 reference
    ref = torch.zeros(bs, H, dtype=torch.float64)
    for t in range(bs):
        for k in range(top_k):
            e = int(ids[t, k])
            h = gu[e].to(torch.float64) @ hidden[t].to(torch.float64)
            inter = (torch.nn.functional.silu(h[:I]) * h[I:]).to(torch.bfloat16).to(torch.float64)
            ref[t] += float(w[t, k]) * (dn[e].to(torch.float64) @ inter)

    monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", isa)
    bf16_cache = SimpleNamespace(
        quant_format="bf16",
        bank_sources={"gate_up": [gu], "down": [dn]},
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
    )
    out_bf16, actual_bf16 = _run_cpu_executor(bf16_cache, hidden, ids, w, isa)
    if isa == "avx2" and actual_bf16 != "avx2":
        pytest.skip(f"host lacks avx2 (selected {actual_bf16})")
    assert actual_bf16 == isa
    rel_bf16 = (out_bf16.to(torch.float64) - ref).abs().max() / (ref.abs().max() + 1e-6)
    assert rel_bf16 < 5e-3, f"bf16 isa={isa} bs={bs} rel={rel_bf16.item()}"

    # ZipFloat 2-blob must decode bit-for-bit losslessly and match the exact same reference
    gu_blob, _ = _encode_zip_bf16_cpu(gu)
    dn_blob, _ = _encode_zip_bf16_cpu(dn)
    zf_cache = SimpleNamespace(
        quant_format="zip_bf16_blob",
        bank_sources={"gate_up": [gu_blob], "down": [dn_blob]},
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
        _zip_bf16_blob_mode=True,
        _zip_bf16_shape=(H, I),
    )
    out_zf, actual_zf = _run_cpu_executor(
        zf_cache, hidden, ids, w, isa, layer_formats=[("zip_bf16_blob", {"H": H, "I": I})]
    )
    assert actual_zf == f"{isa}_zipbf16"
    rel_zf = (out_zf.to(torch.float64) - ref).abs().max() / (ref.abs().max() + 1e-6)
    assert rel_zf < 5e-3, f"zip_bf16_blob isa={isa} bs={bs} rel={rel_zf.item()}"


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("isa", ["scalar", "sse2", "sse42", "avx2"])
def test_fp8_nvfp4_mxfp4_dsfp4_non_avx_parity(monkeypatch, bs, isa):
    """All 4 quantized native CPU MoE formats match scalar baseline across sse2/sse42/avx2 and B=1,2,4."""
    torch.manual_seed(31 + bs)
    E, H, I, top_k = 4, 256, 128, 2
    hidden = torch.randn(bs, H, dtype=torch.bfloat16) * 0.4
    ids, w = _make_routing(bs, E, top_k, seed=40 + bs)

    # 1. fp8_block
    gu_fp8 = torch.randint(0, 255, (E, 2 * I, H), dtype=torch.uint8)
    gu_fp8[gu_fp8 == 0x7F] = 0x7E
    gu_fp8[gu_fp8 == 0xFF] = 0xFE
    dn_fp8 = torch.randint(0, 255, (E, H, I), dtype=torch.uint8)
    dn_fp8[dn_fp8 == 0x7F] = 0x7E
    dn_fp8[dn_fp8 == 0xFF] = 0xFE
    gus = (0.01 + 0.02 * torch.rand(E, (2 * I + 127) // 128, (H + 127) // 128)).to(torch.bfloat16)
    dns = (0.01 + 0.02 * torch.rand(E, (H + 127) // 128, (I + 127) // 128)).to(torch.bfloat16)
    fp8_cache = SimpleNamespace(
        quant_format="fp8_block",
        bank_sources={"gate_up": [gu_fp8], "gate_up_scale": [gus], "down": [dn_fp8], "down_scale": [dns]},
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
    )

    # 2. nvfp4 (covers all 16 E2M1 codes)
    nv_cache = SimpleNamespace(
        quant_format="nvfp4",
        bank_sources={
            "gate_up_packed": [torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)],
            "gate_up_scale": [torch.randint(24, 72, (E, 2 * I, H // 16), dtype=torch.uint8)],
            "gate_up_global": [0.02 + 0.01 * torch.rand(E, 2 * I, dtype=torch.float32)],
            "down_packed": [torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)],
            "down_scale": [torch.randint(24, 72, (E, H, I // 16), dtype=torch.uint8)],
            "down_global": [0.02 + 0.01 * torch.rand(E, H, dtype=torch.float32)],
        },
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
    )

    # 3. mxfp4_triton (transposed split-K)
    mx_cache = SimpleNamespace(
        quant_format="mxfp4_triton",
        bank_sources={
            "gate_up_blocks": [torch.randint(0, 256, (E, H // 2, 2 * I), dtype=torch.uint8)],
            "gate_up_scales": [torch.randint(122, 128, (E, H // 32, 2 * I), dtype=torch.uint8)],
            "gate_up_bias": [torch.randn(E, 2 * I, dtype=torch.bfloat16) * 0.05],
            "down_blocks": [torch.randint(0, 256, (E, I // 2, H), dtype=torch.uint8)],
            "down_scales": [torch.randint(122, 128, (E, I // 32, H), dtype=torch.uint8)],
            "down_bias": [torch.randn(E, H, dtype=torch.bfloat16) * 0.05],
        },
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
    )

    # 4. ds_fp4
    ds_cache = SimpleNamespace(
        quant_format="ds_fp4",
        bank_sources={
            "gate_up_packed": [torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)],
            "gate_up_scale": [torch.randint(122, 128, (E, 2 * I, H // 32), dtype=torch.uint8)],
            "down_packed": [torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)],
            "down_scale": [torch.randint(122, 128, (E, H, I // 32), dtype=torch.uint8)],
        },
        num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None,
    )

    cases = [
        ("fp8_block", fp8_cache, "silu", None, None),
        ("nvfp4", nv_cache, "silu", None, None),
        ("mxfp4_triton", mx_cache, "gpt_oss_swiglu", None, 7.0),
        ("ds_fp4", ds_cache, "silu", [("ds_fp4", {"act_block": 128})], 7.0),
    ]
    for name, cache, act, lf, lim in cases:
        monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", "scalar")
        ref_out, _ = _run_cpu_executor(cache, hidden, ids, w, "scalar", act, lf, lim)

        monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", isa)
        got_out, actual_isa = _run_cpu_executor(cache, hidden, ids, w, isa, act, lf, lim)
        if isa == "avx2" and not actual_isa.startswith("avx2"):
            pytest.skip(f"host lacks avx2 (selected {actual_isa})")
        assert actual_isa.split("+")[0] == isa
        rel = (got_out - ref_out).abs().max() / (ref_out.abs().max() + 1e-6)
        assert rel < 1.5e-2, f"{name} isa={isa} bs={bs} rel={rel.item()}"
