# Speculative Decoding (MTP &amp; DFlash2 + Full Verify CUDA Graphs)

**ZipInfer** eliminates eager-mode fallback during speculative decoding by implementing **native `phase="verify"` CUDA Graph capture** across both `ZipGQAAttnBackend` and `ZipQSASparseAttnBackend`, stacked directly with **MTP (`extend_graphs` + `chain_graphs`)** and **DFlash2 (`_graphs` + `_inject_graphs`, supporting both `is_causal=True` and `is_causal=False`)** — achieving **`0` CUDA Graph skips** and **`0` crashes** even under dynamic `UnifiedVMMPool` scaling from 4K to 128K+.

---

## 1. Key Engineering Innovations

1. **Zero-Allocation, Zero-Host-Sync Verify CUDA Graphs**
   - Source: [`gqa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/gqa_zip_tiered.py), [`qsa_zip_tiered.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/attention/qsa_zip_tiered.py)
   - `init_capture_graph(max_seq_len, bs_list, rows_per_req)` pre-allocates all rollback snapshots (`_vsnap_*`, `_vsave_*`), verify output buffers, QSA block tables, and tail scratch once per `(L_tot, max_bs, rows_per_req)`.
   - All per-request metadata copies (`seq_lens`, `req_slots`, `out_loc`, `positions`, `block_table`) and `commit_verify()` span tracking execute outside the graph in `prepare_for_replay(batch)`; inside the graph, snapshot/restore operations use fixed-shape batched device ops with zero `tolist()` host syncs.
2. **MTP `OS-ZipFloat` Draft Compression**
   - Source: [`spec/mtp/zip_draft.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/spec/mtp/zip_draft.py), [`models/qwen4_exp/mtp.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/qwen4_exp/mtp.py)
   - Compresses BF16 MTP draft experts via `OS-ZipFloat` so the draft layer does not starve the target model's `OffloadMoeCache` slot budget.
3. **DFlash2 `is_causal` &amp; `num_target_layers=None` Support**
   - Source: [`models/dflash/config.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/dflash/config.py), [`models/dflash/model.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/models/dflash/model.py), [`kernel/triton/dflash.py`](https://github.com/koi2000/ZipInfer/blob/main/python/freetoken/kernel/triton/dflash.py)
   - Supports both bidirectional block drafts (`is_causal=False`, e.g., `Qwen3.8-Flash-Next-DFlash2`) and intra-block causal drafts (`is_causal=True`, e.g., `Qwen4-35B-A3B-DFlash2`) via compile-time `IS_CAUSAL: tl.constexpr` in `ring_attention`, plus accurate VRAM budgeting inside `UnifiedVMMPool`.
4. **Zero-Sync Prefill Invalidation (`G3`)**
   - Replacing `_invalidate_prefill_buffer`'s host syncs with zero-sync Triton `invalidate_prefill_slots` and zeroing recycled VMM KV slabs resolved the `UnifiedVMM [MoE -> KV]` shrink race during long-context speculative serving.

---

## 2. Launching MTP and DFlash2

=== "MTP (`k=1`, Best Overall Speedup on `B=1..4`)"

    ```bash
    # Qwen4-35B-A3B: 109.94 tok/s (B=1), 175.4 agg (B=2), 238.3 agg (B=4), 0 graph skips
    python -m freetoken \
      --model-path /path/to/Qwen4-35B-A3B \
      --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
      --max-running-req 4 --mm-encoder-weights host \
      --speculative-algorithm mtp --speculative-num-steps 1
    ```

=== "DFlash2 (`block_size=8`, Strongest at 54K+ Long Context on FP8)"

    ```bash
    # Qwen3.8-Flash-Next-FP8 + DFlash2: 51.74 tok/s at 54.5K context, AL=3.26-3.54
    python -m freetoken \
      --model-path /path/to/Qwen3.8-Flash-Next-FP8 \
      --moe-strategy hybrid --moe-cache-auto --num-tokens 131072 \
      --max-running-req 4 --mm-encoder-weights host \
      --speculative-algorithm dflash \
      --speculative-draft-model-path /path/to/Qwen3.8-Flash-Next-DFlash2
    ```

=== "Downloading DFlash2 Draft Models (ModelScope / HF)"

    ```python
    # ModelScope direct download (clear proxy env vars if using direct domestic mirror)
    from modelscope import snapshot_download
    snapshot_download("incoai/Qwen4-35B-A3B-DFlash2", local_dir="/path/to/Qwen4-35B-A3B-DFlash2")
    snapshot_download("incoai/Qwen3.8-Flash-Next-DFlash2", local_dir="/path/to/Qwen3.8-Flash-Next-DFlash2")
    ```

---

## 3. Verified End-to-End Performance Matrix (1× RTX 4090, Serial Single-Instance)

Measured with `ZIPINFER_MODE=auto` across identical prompts (`off`, `auto`, `mtp_k1`, `dflash2`). **All 8 runs achieved `graph_skips = 0` and `errors = 0`.**

| Model | Config | `B=1` TTFT / TPOT (`tok/s`) | `B=2` TPOT (`agg tok/s`) | `B=4` TPOT (`agg tok/s`) | `54.5K` TTFT (`tok/s`) / TPOT | Mean Acceptance `AL` (`B1/B2/B4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** *(BF16)* | `off` *(KV=8320)* | `2,643 ms` / `17.68 ms` (`56.6`) | `23.90 ms` (`83.7`) | *B=3 cap `103.7 agg`* | *exceeds 8320* | `1.00` |
| | `auto` | **`715 ms`** / `11.47 ms` (`87.2`) | `14.18 ms` (`141.0`) | `18.17 ms` (`220.2`) | **`4.99 s` (`10,939 t/s`)** / `12.96 ms` | `1.00` |
| | **`auto + mtp_k1`** | `722 ms` / **`9.10 ms` (`109.9`)** | **`11.40 ms` (`175.4`)** | **`16.79 ms` (`238.3`)** | **`4.96 s` (`10,998 t/s`)** / **`11.95 ms` (`83.7`)** | `1.91 / 1.95 / 1.91` |
| | **`auto + dflash2`** | `711 ms` / **`11.31 ms` (`88.4`)** | `15.47 ms` (`129.3`) | `19.62 ms` (`203.9`) | `4.97 s` (`10,963 t/s`) / `14.04 ms` | `2.40 / 3.32 / 3.35` |
| **`Qwen3.8-Flash-Next-FP8`** | `off` *(KV=8320)* | `5,546 ms` / `26.42 ms` (`37.9`) | `30.56 ms` (`65.5`) | *B=3 cap `77.9 agg`* | *exceeds 8320* | `1.00` |
| | `auto` | **`1,509 ms`** / `21.57 ms` (`46.4`) | `26.69 ms` (`74.9`) | `35.66 ms` (`112.2`) | **`6.94 s` (`7,863 t/s`)** / `23.09 ms` | `1.00` |
| | **`auto + mtp_k1`** | `1,570 ms` / **`20.16 ms` (`49.6`)** | **`25.17 ms` (`79.5`)** | **`35.04 ms` (`114.2`)** | `6.97 s` (`7,832 t/s`) / **`21.44 ms` (`46.6`)** | `1.76 / 1.80 / 1.76` |
| | **`auto + dflash2`** | `1,533 ms` / `21.99 ms` (`45.5`) | `31.18 ms` (`64.1`) | `51.34 ms` (`77.9`) | **`6.93 s` (`7,879 t/s`)** / **`19.33 ms` (`51.7`)** | `3.26 / 3.54 / 3.16` |

### Practical Recommendation
- **General interactive &amp; concurrent serving (`B = 1..4`)**: Use **`--speculative-algorithm mtp --speculative-num-steps 1`** — highest throughput across all batch sizes on both models (`+26%` on `Qwen4-35B` `B=1` to `109.9 tok/s`, `+8%` at `B=4` to `238.3 tok/s`) with minimal MoE expert fan-out (`T = 2B`).
- **Single-stream ultra-long context (`B = 1`, `>= 50K`–`1M` on `Qwen3.8-FP8`)**: Use **`--speculative-algorithm dflash`** (`AL = 3.26–3.54`, **`51.74 tok/s`** at `54.5K` and **`57.13 tok/s`** at `1M`) where amortizing large sparse KV/weight reads over `block_size = 8` wins strongly. At `B = 4` on 512-expert FP8, `rows = 8` causes `32`-token MoE fan-out, so prefer `mtp_k1` for multi-user concurrency.

Auditable JSON artifacts: [`results/zipinfer_spec_matrix_qwen4_bf16.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_spec_matrix_qwen4_bf16.json) and [`results/zipinfer_spec_matrix_qwen38_fp8.json`](https://github.com/koi2000/ZipInfer/blob/main/results/zipinfer_spec_matrix_qwen38_fp8.json).
