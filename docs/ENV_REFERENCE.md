# ZipInfer Environment Variables & Python API Reference

ZipInfer provides a **zero-configuration default experience** controlled by a single top-level knob **`ZIPINFER_MODE`** (default `auto`): all verified lossless codecs, SM89 Tensor-Core prefill/GDN/QSA kernels, `CertLOD-ZipFloat` LM-Head, `HybridRadixCache` sparse Agent delta prefill (Heavy-Tail Hybrid GPU/CPU Split), and tiered `ZipKV` activate automatically without setting dozens of legacy `FREETOKEN_*` variables. Set `ZIPINFER_MODE=off` to restore unmodified baseline FreeToken behavior, or `ZIPINFER_MODE=deterministic` for 0-ULP batch-invariant `ZipDet` serving.

Use [`scripts/zipinfer_launch.py`](https://github.com/koi2000/ZipInfer/blob/main/scripts/zipinfer_launch.py) to auto-configure hardware profiles for your GPU VRAM, Host RAM, context length, and concurrency.

---

## 0. Unified Top-Level Knobs (Recommended)

| Variable | Default | Values | Description |
| :--- | :--- | :--- | :--- |
| `ZIPINFER_MODE` | `auto` | `auto`, `deterministic`, `off` | **Single master knob**: `auto` enables the full verified ZipInfer stack (0-bit lossless weight/KV storage + near-lossless `ZipScale-FP16` TC prefill + Agent optimizations) with zero extra env vars; `deterministic` switches dense TC prefill to 0-ULP batch-invariant `ZipDet`, disables `ZipMP` MoE prefill, and disables multi-image ViT batching (`encode_batch`) — pass `--deterministic` to `scripts/zipinfer_launch.py` to also add `--router-batch-invariant` and `--moe-strategy offload` *(caveat: cold LRU misses during initial expert-cache warmup can still introduce 1-ULP BF16 accumulation drift)*; `off` reverts to vanilla FreeToken. |
| `ZIPINFER_CACHE_DIR` | `~/.cache/freetoken/zf_bf16_cache` | Directory path or `memory` | Storage location for 2-Blob `OS-ZipFloat` MoE caches. Set to `memory` for **0 B disk** in-RAM streaming (recommended for 335 GiB `Qwen3.8-Flash-Next` on hosts with ≥256 GiB RAM). |
| `ZIPINFER_KV_TIER` | `auto` | `auto`, `vram_zip`, `host_zip`, `off` | Optional override for lossless `ZipKV` tier placement (`auto` uses `SolvePlanner`). |
| `ZIPINFER_DEV_HOTRELOAD` | `0` | `0`, `1` | Strictly opt-in developer control plane (`0600` local Unix socket) for zero-weight-reload CUDA/Python kernel hot-reloading via `scripts/hot_reload_eval.py` (default `0`: zero threads, zero sockets, zero runtime overhead). |
| `ZIPINFER_H3_MODEL` | `""` | Directory path | Optional default checkpoint path for `scripts/zipinfer_h3.py` (`MiniMax-H3` 37.8B FL2VA DiT; `--mode off\|exact_shm\|zipscale\|zipmp\|ultrafid\|auto\|fast\|rdt\|turbo\|turbo_max`). |
| `ZIPINFER_H3_ADALN_CACHE_DIR` | `""` | Directory path | Optional directory holding prebuilt `adaln_t2va_{steps}nfe.safetensors` caches for `scripts/zipinfer_h3.py` (`--adaln-cache-dir`). |
| `ZIPH3_BUILD_DIR` | `~/.cache/zipinfer/ziph3_build` | Directory path | JIT build cache directory for self-contained `MiniMax-H3` SM89 CUDA/C++ extensions (`ziph3/` + `zipscale_sm89.cu` / `zipmp_sm89.cu`). |

---

## 1. Advanced Per-Kernel Overrides (Optional Fine-Grained Control)

All legacy `FREETOKEN_*` variables remain supported as explicit overrides when set; otherwise they inherit automatically from `ZIPINFER_MODE`.

| Variable | Default | Values | Description |
| :--- | :--- | :--- | :--- |
| `FREETOKEN_ZIPMP` | `0` | `0`, `1` | Master opt-in switch enabling single-copy `OS-ZipFloat` Tensor Core prefill acceleration on eligible dense projections (skips `.gate` routers and `lm_head`). |
| `FREETOKEN_ZIPMP_MODE` | `zipscale` (SM86/89/120) / `dualspw_g256` (SM80/90) | `zipscale`, `dualspw`, `dualspw_g256`, `exact`, `zipdet`, `msd_w8a16`, `bf16` | Selects prefill kernel: `zipscale` (**default on SM86/SM89/SM120**, zero-SMEM `ZipScale-FP16` + idle-FP32 drain), `dualspw` / `dualspw_g256` (4-pipe `ZipMP-4Pipe`, default on datacenter SM80/SM90), `zipdet` (0-ULP batch-invariant INT8 TC linear), `msd_w8a16` (native `MSD-W8A16` comparator), or `bf16` (decompress-to-BF16). |
| `FREETOKEN_ZIPMP_MIN_M` | `17` | Integer | Minimum token count `M` to dispatch prefill TC kernels (`M <= 16` uses `OS-ZipFloat` register-fused GEMV / small-M TC). |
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
| `FREETOKEN_Q38_ZIP_ACT` | `0` | `0`, `1` | Enables 4-bit exponent-LUT lossless `ZipAct` compression (with raw escape exponents) on wide multi-stream activations during layer-first prefill. |
| `FREETOKEN_Q38_XLAYER_PREFETCH_K` | `0` | `auto`, `0`, `2`, `4`, `6` | Cross-layer expert prefetch budget (`auto` invokes `SolvePlanner`). |
| `FREETOKEN_Q36_ZIP_DENSE` | `0` | `0`, `1` | Enables `OS-ZipFloat` dense projection compression on `Qwen3.6-35B-A3B`. |
| `FREETOKEN_Q36_ZIP_KV` | `0` | `0`, `auto`, `vram_zip`, `host_zip` | Enables fixed-stride pooled-overflow `ZipMHAKVCache` on dense-GQA MoE models. |
| `FREETOKEN_Q36_LAYER_FIRST` | `0` | `0`, `1` | Enables layer-first transient prefill for `Qwen3.6-35B-A3B`. |
| `FREETOKEN_ZIPMP_MOE` | inherits `ZIPINFER_MODE` (`1` in `auto`, `0` in `deterministic`/`off`) | `0`, `1` | Enables direct 2-Blob `OS-ZipFloat` → `ZipScale`/`ZipMP` grouped MoE prefill kernels (explicit override takes precedence; disabled automatically in `ZIPINFER_MODE=deterministic` and `off`). |
| `FREETOKEN_ZIPFLOAT_H2D` | `0` | `0`, `1` | Enables ByteWeave generic BF16 `ZipFloat` H2D compression for non-Qwen3.6/3.8/4 MoE architectures. |
| `FREETOKEN_ZIP_L2_PERSIST` | `0` | `0`, `1` | Opt-in experimental CUDA persisting L2 prefix window (up to 50% of `cudaDevAttrMaxPersistingL2CacheSize`, e.g. `24.8 MiB` on RTX 4090, covering ~0.7%–1.7% prefix of the full 1.46–3.52 GiB FP32 GDN `LinearStatePool.recurrent_states`; `missProp=NORMAL`). |
| `FREETOKEN_TRUST_REMOTE_CODE` | `0` | `0`, `1` | Controls `trust_remote_code` across HF `AutoConfig`, `AutoTokenizer`, and `AutoImageProcessor` loading (secure default `0`; unrecognized `model_type` configs fall back to pure-JSON `RawConfigShim` without executing checkpoint `.py` files). |
| `FREETOKEN_PREFER_TOKENIZER_COMPAT` | `1` | `0`, `1` | Prefers a checkpoint's standard Jinja `tokenizer-compat/` directory (e.g., `Qwen4-35B-A3B`) to avoid custom remote-code optional dependencies (`xgrammar`/`tiktoken`). |
| `TORCH_EXTENSIONS_DIR` | `~/.cache/freetoken/torch_extensions` | Directory path | JIT build cache for CUDA extensions. |

---

## 3. Key Python APIs (Engine-Wired vs. Standalone Verified Library Modules)

- **Engine-Wired Production Modules**:
  - **`freetoken.engine.unified_vmm_pool`**: `UnifiedVMMPool`, `UnifiedVMMController`, `borrow_transient_vram()`, `release_transient_vram()` — 2 MiB CUDA Driver VMM unified dynamic slab pool for KV cache, MoE expert slots, and transient Layer-First prefill residuals (`0` CUDA Graph recaptures).
  - **`freetoken.zipinfer_profile`**: `HostHardware`, `ModelSummary`, `infer_model_summary_from_config()`, `resolve_zipinfer_plan()` — Hardware-aware compatibility resolver for 12/16/24/32+ GiB VRAM and 32/64/128+ GiB RAM.
  - **`freetoken.zip_planner`**: `TierHardware`, `PlannerModelSpec`, `predict_slot_capacity()`, `solve_kv_tier()`, `solve_prefetch_k()`, `resolve_prefetch_k_from_spec()`.
  - **`freetoken.kernel.zipscale`**: `load_zipscale_ext()`, `zipscale_linear_from_zf()`, `zipscale_pack_bf16()`, `zipscale_linear_packed()`, and FP8-acc-FP16 (`448/2^k`) dispatch (`ZipScale-FP8`).
  - **`freetoken.kernel.zipmp`**: `zipmp_enabled()`, `zipmp_mode()`, `zipmp_linear_from_zf()`, `zipmp_zf_gemv()`, `attach_resident_dense_zipfloat()`, `ZipMPGreenPD`.
  - **`freetoken.kernel.zipdet`**: `zipdet_linear_bf16()`, `get_call_count()`, `reset_call_count()` — 0-ULP batch-invariant deterministic INT8 TC linear GEMM (`ZIPINFER_MODE=deterministic`).
  - **`freetoken.kernel.zip_l2`**: `query_l2_persistence_caps()`, `pin_tensor_in_l2()`, `reset_l2_persistence()`, `attach_gdn_l2_persistence()` (opt-in via `FREETOKEN_ZIP_L2_PERSIST=1`), plus `zip_gdn_compress_state()` / `zip_gdn_decompress_state()`.
  - **`freetoken.engine.green_pd`**: `SingleGPUGreenPDRunner`, `GreenPDMoeStager`, `isolate_flashinfer_decode_workspace()`, `NVMLTelemetrySampler`.
  - **`freetoken.dev_hotreload` &amp; `freetoken.weight_holder`**: Opt-in (`ZIPINFER_DEV_HOTRELOAD=1`) local `0600` Unix-socket zero-weight-reload CUDA/Triton hot-reload control plane and CUDA IPC/VMM + POSIX SHM weight-holder daemon.
- **Standalone Verified Library Modules** *(verified on GPU via `tests/test_zip_kernels_gpu.py`; not auto-wired into the default HTTP serving loop)*:
  - **`freetoken.kernel.zipfp8`**: `encode_fp8_pair5()`, `decode_fp8_pair5()`, `zipfp8_link_beneficial()` — link-only 5-bit pair FP8 codec with automatic raw passthrough fallback on high-entropy tensors.
  - **`freetoken.kernel.certlod`**: `CertLODLMHead` — exact Top-1 248K-vocab progressive pruning (`P0 → P01 → BF16`, holding `W_bf16 + W_p0 + W_p1` ~2× BF16 memory, with automatic BF16 fallback on P0/P1 saturation).
  - **`freetoken.kernel.msd_baseline`**: `msd_quantize_1pass`, `msd_w8a16_linear`, `msd_quantize_2slice`, `msd_3slice_lossless_linear`.
