# Model Weights & Lossless `OS-ZipFloat` Conversion Guide

**ZipInfer** runs directly on standard HuggingFace BFloat16 (`.safetensors`) checkpoints without lossy quantization or calibration datasets. Under the hood, it stores weights in **OS-ZipFloat** (`~11.47 bits/parameter`, `-28%` to `-30%` bytes, **0 bit mismatches** across all IEEE-754 patterns including subnormals, `±0`, `±Inf`, and `NaN`).

This guide explains:
1. When conversion happens automatically vs. offline.
2. How to use [`scripts/convert_to_zipfloat.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/convert_to_zipfloat.py) for MoE and Dense checkpoints (GPU or CPU-only).
3. Exact `OS-ZipFloat` byte layout used by both CUDA and CPU codecs.
4. Optional FreeToken FTW fast-load checkpoint conversion.

---

## 1. Automatic On-the-Fly Compression vs. Offline Pre-Conversion

| Checkpoint Type | Default Runtime Behavior (Stock HF BF16 Dir) | When to Use `scripts/convert_to_zipfloat.py` |
| :--- | :--- | :--- |
| **Dense BF16** (e.g., `Qwen3.8-27B`) | `FREETOKEN_ZIPMP_STREAM_LOAD=1 FREETOKEN_ZIPMP_SWAP=1` stream-encodes layers on-the-fly during startup with zero VRAM loading spike. | Use `--mode dense` to archive or distribute a **~30% smaller** lossless `.zf.safetensors` checkpoint, and `--decompress` to restore bit-exact BF16 `.safetensors`. |
| **MoE BF16** (e.g., `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) | `FREETOKEN_Q38_ZIP_BF16_MOE=1` auto-builds the 2-Blob `OS-ZipFloat` expert bank cache on first launch (~8 GiB peak RAM) into `$FREETOKEN_Q38_ZIP_BF16_CACHE_DIR`. | Use `--mode moe` to pre-build the exact runtime cache offline (on GPU or a CPU-only staging host) with `--verify` bit-exact checking so the GPU server boots in ~20 s. |

---

## 2. Using `scripts/convert_to_zipfloat.py`

### (a) Pre-Build MoE 2-Blob `OS-ZipFloat` Expert Cache (`--mode moe`)

```bash
# Auto-selects CUDA if a GPU is present, or falls back to multi-threaded CPU
python scripts/convert_to_zipfloat.py \
    --model /path/to/Qwen4-35B-A3B \
    --mode moe \
    --cache-dir ~/.cache/freetoken/zf_bf16_cache \
    --verify
```

**CPU-only conversion (zero GPU required):**

```bash
CUDA_VISIBLE_DEVICES="" python scripts/convert_to_zipfloat.py \
    --model /path/to/Qwen3.6-35B-A3B \
    --mode moe \
    --backend cpu \
    --workers 16 \
    --cache-dir ~/.cache/freetoken/zf_bf16_cache \
    --verify
```

**Resume & partial layer ranges:**
Every layer is written atomically (`layer_XX_{gu,dn}.bin.tmp` → `layer_XX_{gu,dn}.bin`). If a run is interrupted, re-running the exact same command skips already-completed layers. You can also encode subsets via `--layers 0-19`.

When serving, point `ZIPINFER_CACHE_DIR` at the same `--cache-dir` (no per-kernel env vars needed under default `ZIPINFER_MODE=auto`):

```bash
ZIPINFER_CACHE_DIR=~/.cache/freetoken/zf_bf16_cache \
ft serve /path/to/Qwen4-35B-A3B --mem-ratio 0.85 --moe-strategy hybrid --moe-cache-auto
```

### (b) Lossless Dense BF16 Compression (`--mode dense`) & Restoration (`--decompress`)

```bash
# Compress 52 GiB Qwen3.8-27B -> ~37 GiB lossless OS-ZipFloat archive
python scripts/convert_to_zipfloat.py \
    --model /path/to/Qwen3.8-27B \
    --output /path/to/Qwen3.8-27B-OSZipFloat \
    --mode dense \
    --backend cpu \
    --verify

# Restore bit-exact HuggingFace BF16 .safetensors shards from the archive
python scripts/convert_to_zipfloat.py \
    --model /path/to/Qwen3.8-27B-OSZipFloat \
    --output /path/to/Qwen3.8-27B-Restored \
    --decompress \
    --verify
```

Embeddings (`embed_tokens`), output head (`lm_head`), routers (`.gate`), layer norms, biases, and non-BF16 tensors are preserved verbatim; all eligible 2D BF16 projections (`N >= 512`, `K >= 512`, `K % 128 == 0`) are compressed into five lossless streams (`__zf_p8`, `__zf_ec`, `__zf_lut`, `__zf_eo`, `__zf_esc`) recorded in `zipfloat_manifest.json`.

### (c) Pure-CPU Bit-Exact Verification Test

```bash
CUDA_VISIBLE_DEVICES="" python tests/test_convert_zipfloat_cpu.py
```

Verifies bit-for-bit round-trip fidelity on realistic BF16 weight distributions, extreme IEEE-754 patterns (`+0`, `-0`, `+Inf`, `-Inf`, `qNaN`, subnormal), dense `.zf.safetensors` compression/restoration, and MoE 2-Blob binary layouts.

---

## 3. Exact `OS-ZipFloat` Byte Layout Specification

For each block of `B` BF16 elements (`B ∈ {2560, 2048, 640, 512, 320, 256}`):

| Stream | Dtype | Size per Block | Exact Bit Definition |
| :--- | :---: | :--- | :--- |
| `p8` | `uint8` | `B` bytes | Raw sign + 7-bit mantissa: `((u16 >> 8) & 0x80) \| (u16 & 0x7F)` |
| `ec` | `uint8` | `3 * B / 8` bytes | 3 little-endian bit-planes (`b0, b1, b2`) encoding code `0..6` (LUT index) or `7` (escape) |
| `lut` | `uint8` | `8` bytes | Top-7 most frequent 8-bit exponents (ascending tie-break) + 1 zero pad byte |
| `eo` | `int32` | `4` bytes (`num_blocks + 1`) | Prefix sum of per-block escape counts |
| `esc` | `uint8` | variable (`~1–3% * B`) | Raw 8-bit escape exponents in exact appearance order |

Because `lut[0..6]` and `escoff` occupy `<1%` of total weight bytes, `ZipScale-FP16`'s zero-SMEM transcoder (`zf_to_zipscale_fp16_zsmem_kernel`) locates the exact per-row maximum BF16 exponent without decompressing weights to shared memory.

### Fixed-Stride MoE 2-Blob Offsets (16-Byte Aligned)

| Expert Geometry | Projection | `OFF_P8` | `OFF_EC` | `OFF_LUT` | `OFF_EO` | `OFF_ESC` | Fixed Stride | Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H=2560, I=640` (`Qwen3.8-Flash-Next`) | `gate_up` `[1280, 2560]` | 0 | 3,276,800 | 4,505,600 | 4,515,840 | 4,520,976 | 4,685,824 B (4.469 MiB) | `1.399×` |
| `H=2560, I=640` (`Qwen3.8-Flash-Next`) | `down` `[2560, 640]` | 0 | 1,638,400 | 2,252,800 | 2,273,280 | 2,283,536 | 2,359,296 B (2.250 MiB) | `1.389×` |
| `H=2048, I=512` (`Qwen3.6-35B`, `Qwen4-35B`) | `gate_up` `[1024, 2048]` | 0 | 2,097,152 | 2,883,584 | 2,891,776 | 2,895,888 | 3,063,808 B (2.922 MiB) | `1.369×` |
| `H=2048, I=512` (`Qwen3.6-35B`, `Qwen4-35B`) | `down` `[2048, 512]` | 0 | 1,048,576 | 1,441,792 | 1,458,176 | 1,466,384 | 1,605,632 B (1.531 MiB) | `1.306×` |

---

## 4. Optional FreeToken FTW Fast-Load Conversion

FreeToken also includes a built-in FTW pre-packed checkpoint converter for faster cold load of standard checkpoints:

```bash
python -m freetoken.checkpoint.convert /path/to/hf_model /path/to/ftw_model
```
