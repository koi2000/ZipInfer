"""Pure-CPU unit tests for scripts/convert_to_zipfloat.py (0 GPU required).

Verifies bit-exact round-trip encoding/decoding on:
  1. Realistic LLM BF16 weight distributions + extreme edge bit patterns (NaN, +-Inf, +-0, subnormals).
  2. Standalone Dense HuggingFace safetensors -> OS-ZipFloat archive -> restored BF16 safetensors.
  3. MoE 2-Blob fixed-stride OS-ZipFloat conversion (H=2048, I=512) matching ZipScale's runtime layout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import convert_to_zipfloat as czf  # noqa: E402


def _make_llm_bf16_u16(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    """Generate realistic BF16 weight bit patterns (clustered exponents around 120..126)."""
    rng = np.random.default_rng(seed)
    vals = (rng.standard_normal(shape).astype(np.float32) * 0.02)
    u32 = vals.view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def test_codec_roundtrip_and_edge_patterns():
    for blk in (256, 512, 640, 2048, 2560):
        w = _make_llm_bf16_u16((4, blk), seed=blk)
        # Inject raw IEEE edge bit patterns: +0, -0, +Inf, -Inf, qNaN, subnormal
        w[0, :6] = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x0001], dtype=np.uint16)
        p8, ec, lut, eo, esc = czf.encode_os_zipfloat_cpu(w, blk)
        rec = czf.decode_os_zipfloat_cpu(p8, ec, lut, eo, esc, blk).reshape(w.shape)
        assert np.array_equal(rec, w), f"Bit mismatch for blk={blk}"
        comp_bytes = p8.nbytes + ec.nbytes + lut.nbytes + eo.nbytes + esc.nbytes
        assert comp_bytes < w.nbytes * 0.78, f"Expected ~30% savings, got {comp_bytes}/{w.nbytes}"


def test_dense_safetensors_compress_and_decompress(tmp_path: Path):
    src_dir = tmp_path / "hf_dense"
    zf_dir = tmp_path / "zf_dense"
    rec_dir = tmp_path / "restored_dense"
    src_dir.mkdir(parents=True, exist_ok=True)

    w_proj = _make_llm_bf16_u16((512, 1024), seed=7)
    w_norm = _make_llm_bf16_u16((1024,), seed=11)
    czf._write_safetensors_raw(
        src_dir / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": ("BF16", w_proj.shape, w_proj.tobytes()),
            "model.layers.0.input_layernorm.weight": ("BF16", w_norm.shape, w_norm.tobytes()),
        },
    )
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")

    manifest = czf.convert_dense_to_zipfloat(src_dir, zf_dir, backend="cpu", verify=True)
    assert manifest["summary"]["compressed_tensor_count"] == 1
    assert manifest["summary"]["raw_tensor_count"] == 1
    assert manifest["summary"]["ratio"] > 1.30
    assert (zf_dir / "config.json").is_file()

    czf.decompress_dense_from_zipfloat(zf_dir, rec_dir, verify=True)
    rec_proj, _ = czf._read_tensor_u16(rec_dir / "model.safetensors", "model.layers.0.mlp.down_proj.weight")
    rec_norm, _ = czf._read_tensor_u16(rec_dir / "model.safetensors", "model.layers.0.input_layernorm.weight")
    assert np.array_equal(rec_proj, w_proj)
    assert np.array_equal(rec_norm, w_norm)


def test_moe_2blob_conversion_roundtrip(tmp_path: Path):
    src_dir = tmp_path / "hf_moe"
    out_dir = tmp_path / "moe_cache"
    src_dir.mkdir(parents=True, exist_ok=True)

    # Tiny 1-layer, 2-expert Qwen3.6/Qwen4-shaped MoE (H=2048, I=512)
    gu = _make_llm_bf16_u16((2, 1024, 2048), seed=42)
    dn = _make_llm_bf16_u16((2, 2048, 512), seed=43)
    k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    k_dn = "model.language_model.layers.0.mlp.experts.down_proj"
    czf._write_safetensors_raw(
        src_dir / "model-00001-of-00001.safetensors",
        {
            k_gu: ("BF16", gu.shape, gu.tobytes()),
            k_dn: ("BF16", dn.shape, dn.tobytes()),
        },
    )
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k_gu: "model-00001-of-00001.safetensors", k_dn: "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    meta = czf.convert_moe_to_zipfloat(
        model_path=src_dir,
        out_dir=out_dir,
        cache_root=tmp_path,
        backend="cpu",
        workers=2,
        verify=True,
    )
    assert meta["num_layers"] == 1
    assert meta["num_experts"] == 2
    assert (out_dir / "layer_00_gu.bin").stat().st_size == 2 * czf.MOE_SPEC_2048_512.gu_stride
    assert (out_dir / "layer_00_dn.bin").stat().st_size == 2 * czf.MOE_SPEC_2048_512.dn_stride

    # Read back raw disk binaries and assert exact bit-level equality
    gu_disk = np.fromfile(out_dir / "layer_00_gu.bin", dtype=np.uint8).reshape(2, -1)
    dn_disk = np.fromfile(out_dir / "layer_00_dn.bin", dtype=np.uint8).reshape(2, -1)
    for e in range(2):
        rec_g = czf.unpack_moe_expert_blob_cpu(gu_disk[e], czf.MOE_SPEC_2048_512, is_gu=True).reshape(gu[e].shape)
        rec_d = czf.unpack_moe_expert_blob_cpu(dn_disk[e], czf.MOE_SPEC_2048_512, is_gu=False).reshape(dn[e].shape)
        assert np.array_equal(rec_g, gu[e])
        assert np.array_equal(rec_d, dn[e])


if __name__ == "__main__":
    import tempfile
    test_codec_roundtrip_and_edge_patterns()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_dense_safetensors_compress_and_decompress(p / "dense")
        test_moe_2blob_conversion_roundtrip(p / "moe")
    print("[PASS] All OS-ZipFloat CPU conversion & bit-exact round-trip tests passed!")
