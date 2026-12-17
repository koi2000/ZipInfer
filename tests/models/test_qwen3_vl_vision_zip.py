"""Regression tests for Qwen3-VL Vision Encoder optimizations (OS-ZipFloat streaming, ZipScale-FP16 TC, Varlen FA)."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.models.qwen3_vl import Qwen3VLVisionModel, VisionConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _single_rank():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _real_dim_tower(depth: int = 2) -> Qwen3VLVisionModel:
    """2-layer tower with exact Qwen4-35B-A3B / Qwen3.8-Flash-Next ViT dimensions (H=1152, I=4304, D=72)."""
    vc = VisionConfig(
        hidden_size=1152,
        depth=depth,
        num_heads=16,
        intermediate_size=4304,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=2304,
        out_hidden_size=2048,
        in_channels=3,
        deepstack_visual_indexes=(),
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            tower = Qwen3VLVisionModel(vc)
    finally:
        torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    for p in tower.state_dict().values():
        p.normal_(0, 0.02)
    return tower


def test_compressed_block_weight_streamer_0bit_lossless(monkeypatch):
    """OS-ZipFloat compressed BlockWeightStreamer reduces PCIe bytes (~1.4x) with 0-bit exact BF16 outputs & unstream."""
    tower = _real_dim_tower(depth=2)
    orig_qkv = tower.blocks.op_list[0].attn.qkv.weight.detach().clone()
    orig_fc2 = tower.blocks.op_list[1].mlp.linear_fc2.weight.detach().clone()
    pixels = torch.randn(576, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cpu")
    grids = [[1, 24, 24]]

    monkeypatch.setenv("ZIPINFER_MODE", "off")
    ref = tower.forward(pixels, grids)

    monkeypatch.setenv("ZIPINFER_MODE", "deterministic")
    keys_before = set(tower.state_dict().keys())
    tower.place_weights("host")
    st = tower._streamer
    assert st is not None and st.compressed
    assert st.compression_ratio > 1.25
    assert st.pcie_bytes_per_pass < st.raw_bytes_per_pass
    assert set(tower.state_dict().keys()) == keys_before
    assert tower.state_dict()["blocks.0.attn.qkv.weight"].device.type == "cpu"

    for _ in range(2):
        out_det = tower.forward(pixels, grids)
        assert torch.equal(out_det, ref), "ZIPINFER_MODE=deterministic compressed stream must be 0-bit exact vs off"

    tower.place_weights("gpu")
    assert torch.equal(tower.blocks.op_list[0].attn.qkv.weight, orig_qkv)
    assert torch.equal(tower.blocks.op_list[1].mlp.linear_fc2.weight, orig_fc2)


@pytest.mark.parametrize("placement", ["host", "gpu"])
def test_zipscale_and_varlen_fa_multi_image_fidelity(monkeypatch, placement):
    """Full ZIPINFER_MODE=auto (OS-ZipFloat + ZipScale-FP16 + Varlen FA) matches BF16 on multi-image & K=4304."""
    tower = _real_dim_tower(depth=2)
    grids = [[1, 32, 32]] * 4  # M = 4096 (triggers both Varlen FA and ZipScale-FP16 in host & gpu)
    pixels = torch.randn(4096, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cpu") * 0.5

    monkeypatch.setenv("ZIPINFER_MODE", "off")
    tower.place_weights("gpu")
    ref = tower.forward(pixels, grids)

    monkeypatch.setenv("ZIPINFER_MODE", "auto")
    tower.place_weights(placement)
    out = tower.forward(pixels, grids)

    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    cos = F.cosine_similarity(out.double().reshape(-1), ref.double().reshape(-1), dim=0).item()
    mean_err = (out.float() - ref.float()).abs().mean().item()
    assert cos > 0.999, f"cosine_similarity too low ({placement}): {cos}"
    assert mean_err < 0.01, f"mean_abs_err too high ({placement}): {mean_err}"
