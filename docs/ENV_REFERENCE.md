# ZipInfer Environment Variables & Python API Reference

All `ZipInfer` acceleration modules are **strictly opt-in** (default OFF; `FREETOKEN_ZIPMP=0` and `FREETOKEN_Q38_ZIP_*=0` preserve unmodified baseline behavior with zero overhead). Use [`scripts/zipinfer_launch.py`](../scripts/zipinfer_launch.py) to auto-configure these flags for your GPU VRAM, Host RAM, context length, and concurrency.

---

## 1. Idle-Silicon Tensor Core Prefill, Streaming Residency & Green Context P/D

| Variable | Default | Values | Description |
| :--- | :--- | :--- | :--- |
| `FREETOKEN_ZIPMP` | `0` | `0`, `1` | Master opt-in switch enabling single-copy `OS-ZipFloat` Tensor Core prefill acceleration on eligible dense projections (skips `.gate` routers and `lm_head`). |
| `FREETOKEN_ZIPMP_MODE` | `dualspw_g256` | `zipscale`, `dualspw`, `dualspw_g256`, `exact`, `zipdet`, `msd_w8a16`, `bf16` | Selects prefill kernel: `zipscale` (**recommended on SM86/SM89/SM120**, zero-SMEM `ZipScale-FP16` + idle-FP32 drain), `dualspw` (4-pipe `ZipMP-4Pipe`), `zipdet` (0-ULP batch-invariant INT8 TC linear), `msd_w8a16` (native `MSD-W8A16` comparator), or `bf16` (decompress-to-BF16). |
| `FREETOKEN_ZIPMP_MIN_M` | `64` | Integer | Minimum token count `M` to dispatch prefill TC kernels (`M=1` uses bit-exact `OS-ZipFloat` decode GEMV). |
| `FREETOKEN_ZIPMP_PEEL` | `0.02` / `0.01` | Float `0.00–0.10` | Online outlier column-peel fraction for `ZipMP-4Pipe` (`ZipScale-FP16` uses **0% peeling**). |
| `FREETOKEN_ZIPMP_DENSE_ZF` | `0` | `0`, `1` | Compresses resident dense BF16 linear weights into single-copy VRAM `OS-ZipFloat` before KV sizing. |
| `FREETOKEN_ZIPMP_STREAM_LOAD` | `0` | `0`, `1` | Enables zero-peak **Streaming Compressed Residency** (loads dense layers on CPU, stream-encodes into VRAM `OS-ZipFloat`, and frees host BF16 immediately). |
| `FREETOKEN_ZIPMP_SWAP` | `0` | `0`, `1` | Enables compressed `OS-ZipFloat` host-pinned layer swapping with double-buffered async H2D overlap inside `DenseLayerSwapper`. |
| `FREETOKEN_DENSE_STAGE_LAYERS` | `""` | e.g. `last:40`, `24-63` | Selects which decoder layers are host-staged (auto-sized for 12/16/24 GiB VRAM by `zipinfer_launch.py`). |
| `FREETOKEN_ZIPMP_CACHE_WEIGHTS` | `auto` | `auto`, `0`, `1` | Controls caching of unpacked FP16/packed weights on uncompressed dense linears (`auto` uses transient 0.02 ms packing whenever free VRAM is tight to prevent OOM). |
| `FREETOKEN_ZIPMP_GREEN_PD` | `""` | e.g. `80:48`, `64:64` | Optional CUDA 13.2 Green Context SM split (`S_P:S_D`) for single-GPU P/D co-execution. |

---

## 2. Single-GPU 4K–1M Long-Context & Offloaded MoE Toggles

| Variable | Default | Values | Description |
| :--- | :--- | :--- | :--- |
| `FREETOKEN_Q38_ZIP_BF16_MOE` | `0` | `0`, `1` | Enables single-copy 2-Blob `OS-ZipFloat` BF16 MoE expert banks (`+40%` GPU slot capacity, `-29%` PCIe H2D traffic, register-fused decode). |
| `FREETOKEN_Q38_ZIP_BF16_CACHE_DIR` | `~/.cache/freetoken/zf_bf16_cache` | Directory path or `memory` | Persistent disk cache directory for 2-Blob `OS-ZipFloat` MoE expert banks. Set to `memory` (`none`/`off`) to stream-encode directly into pinned RAM with **0 B disk usage**. |
| `FREETOKEN_Q38_ZIP_DENSE` | `0` | `0`, `1` | Enables `OS-ZipFloat` compression for QSA/MoE dense attention, shared-MLP, and head projections before MoE/KV sizing (`+1.2–2.3 GiB` VRAM freed). |
| `FREETOKEN_Q38_ZIP_KV` | `0` | `0`, `auto`, `vram_zip`, `host_zip` | Selects lossless tiered `ZipQSAKVCache` (`auto` invokes `SolvePlanner` at startup). |
| `FREETOKEN_Q38_TC_PAGEMAX` | `0` | `0`, `1` | Enables two-stage Tensor-Core-exact `PageMax` sparse indexer scoring (`0` TC mismatches, `32–64 MiB` scratch). |
| `FREETOKEN_Q38_LAYER_FIRST_PREFILL` | `0` | `0`, `1` | Enables layer-first transient-KV prefill (streams offloaded MoE experts once per layer). |
| `FREETOKEN_Q38_ZIP_ACT` | `0` | `0`, `1` | Enables 4-bit lossless `ZipAct` compression on wide multi-stream activations during layer-first prefill. |
| `FREETOKEN_Q38_XLAYER_PREFETCH_K` | `0` | `auto`, `0`, `2`, `4`, `6` | Cross-layer expert prefetch budget (`auto` invokes `SolvePlanner`). |
| `FREETOKEN_Q36_ZIP_DENSE` | `0` | `0`, `1` | Enables `OS-ZipFloat` dense projection compression on `Qwen3.6-35B-A3B`. |
| `FREETOKEN_Q36_ZIP_KV` | `0` | `0`, `auto`, `vram_zip`, `host_zip` | Enables fixed-stride pooled-overflow `ZipMHAKVCache` on dense-GQA MoE models. |
| `FREETOKEN_Q36_LAYER_FIRST` | `0` | `0`, `1` | Enables layer-first transient prefill for `Qwen3.6-35B-A3B`. |
| `FREETOKEN_ZIPMP_MOE` | inherits `FREETOKEN_ZIPMP` | `0`, `1` | Enables direct 2-Blob `OS-ZipFloat` → `ZipMP` grouped MoE prefill kernels (automatically forced to `0` by `--deterministic`). |
| `FREETOKEN_ZIPFLOAT_H2D` | `0` | `0`, `1` | Enables ByteWeave generic BF16 `ZipFloat` H2D compression for non-Qwen3.6/3.8/4 MoE architectures. |
| `FREETOKEN_ZIP_L2_PERSIST` | `0` | `0`, `1` | Opt-in experimental CUDA persisting L2 prefix window (up to 50% of `cudaDevAttrMaxPersistingL2CacheSize`, e.g. `24.8 MiB` on RTX 4090, covering ~0.7%–1.7% prefix of the full 1.46–3.52 GiB FP32 GDN `LinearStatePool.recurrent_states`; `missProp=NORMAL`). |
| `FREETOKEN_TRUST_REMOTE_CODE` | `0` | `0`, `1` | Controls `trust_remote_code` across HF `AutoConfig`, `AutoTokenizer`, and `AutoImageProcessor` loading (secure default `0`; unrecognized `model_type` configs fall back to pure-JSON `RawConfigShim` without executing checkpoint `.py` files). |
| `FREETOKEN_PREFER_TOKENIZER_COMPAT` | `1` | `0`, `1` | Prefers a checkpoint's standard Jinja `tokenizer-compat/` directory (e.g., `Qwen4-35B-A3B`) to avoid custom remote-code optional dependencies (`xgrammar`/`tiktoken`). |
| `TORCH_EXTENSIONS_DIR` | `~/.cache/freetoken/torch_extensions` | Directory path | JIT build cache for CUDA extensions. |

---

## 3. Key Python APIs (Engine-Wired vs. Standalone Verified Library Modules)

- **Engine-Wired Production Modules**:
  - **`freetoken.zipinfer_profile`**: `HostHardware`, `ModelSummary`, `infer_model_summary_from_config()`, `resolve_zipinfer_plan()` — Hardware-aware compatibility resolver for 12/16/24/32+ GiB VRAM and 32/64/128+ GiB RAM.
  - **`freetoken.zip_planner`**: `TierHardware`, `PlannerModelSpec`, `predict_slot_capacity()`, `solve_kv_tier()`, `solve_prefetch_k()`, `resolve_prefetch_k_from_spec()`.
  - **`freetoken.kernel.zipscale`**: `load_zipscale_ext()`, `zipscale_linear_from_zf()`, `zipscale_pack_bf16()`, `zipscale_linear_packed()`.
  - **`freetoken.kernel.zipmp`**: `zipmp_enabled()`, `zipmp_mode()`, `zipmp_linear_from_zf()`, `zipmp_zf_gemv()`, `attach_resident_dense_zipfloat()`, `ZipMPGreenPD`.
  - **`freetoken.kernel.zipdet`**: `zipdet_linear_bf16()`, `get_call_count()`, `reset_call_count()` — 0-ULP batch-invariant deterministic INT8 TC linear GEMM (wired into both `zipmp_apply_layer` and `zipmp_linear_from_zf` when `FREETOKEN_ZIPMP_MODE=zipdet`; both entry points also dispatch true dense `exact` and raise `ValueError` on unknown modes).
  - **`freetoken.kernel.zip_l2`**: `query_l2_persistence_caps()`, `pin_tensor_in_l2()`, `reset_l2_persistence()`, `attach_gdn_l2_persistence()` (opt-in engine hook via `FREETOKEN_ZIP_L2_PERSIST=1`), plus standalone `zip_gdn_compress_state()` / `zip_gdn_decompress_state()`.
  - **`freetoken.engine.green_pd`**: `SingleGPUGreenPDRunner`, `GreenPDMoeStager`, `isolate_flashinfer_decode_workspace()`, `NVMLTelemetrySampler`.
- **Standalone Verified Library Modules** *(verified on GPU via `tests/test_zip_kernels_gpu.py`; not auto-wired into the default HTTP serving loop)*:
  - **`freetoken.kernel.zipfp8`**: `encode_fp8_pair5()`, `decode_fp8_pair5()`, `zipfp8_link_beneficial()` — link-only 5-bit pair FP8 codec with automatic raw passthrough fallback on high-entropy tensors.
  - **`freetoken.kernel.certlod`**: `CertLODLMHead` — exact Top-1 248K-vocab progressive pruning (`P0 → P01 → BF16`, holding `W_bf16 + W_p0 + W_p1` ~2× BF16 memory, with automatic BF16 fallback on P0/P1 saturation).
  - **`freetoken.kernel.msd_baseline`**: `msd_quantize_1pass`, `msd_w8a16_linear`, `msd_quantize_2slice`, `msd_3slice_lossless_linear`.
