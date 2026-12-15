# ZipFloat-style lossless BF16 expert-row codec

Research code for the "compress expert rows before H2D" idea: a lossless codec that a
GPU can decode with a branch-free, table-free kernel, the microbenchmark that decided the
pipeline was worth integrating, and the integration checks for the engine H2D path.

The codec and decoder now live in the engine package
(`python/freetoken/moe/zipfloat/`); `zf_codec.py` / `zf_kernel.py` here are compatibility
shims so the microbenchmark keeps working.

```bash
cd /path/to/ZipInfer
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python \
    benchmarks/zipfloat/bench_zipfloat.py --model $MODEL_ROOT/Qwen3.6-35B-A3B
```

Result on real Qwen3.6-35B-A3B expert rows (see `docs/research-zipfloat-codec.md` for the
full report): 1.42x lossless, 4 MiB decoded in 13 us (324 GB/s) on a 4090, and 120.8 us per
row in a two-stream compressed-H2D + decode pipeline against 175.7 us for the raw copy.

The integrated engine path (`FREETOKEN_ZIPFLOAT_H2D=1`) is measured in
`docs/research-zipfloat-h2d.md`: +22.3% decode tok/s on the 4K/512 BF16 graph, exact.

## Files

* `zf_codec.py`, `zf_kernel.py` - shims to `freetoken.moe.zipfloat.zf_codec` /
  `zf_kernel` (the format definition and kernels moved into the engine package).
* `bench_zipfloat.py` - the codec microbenchmark: exhaustive bit-pattern self-test, ratio
  and exactness on real rows, decode throughput, H2D/zstd/DF11 break-even, overlapped
  pipeline, fused GEMV.
* `verify_cache_path.py` - drives the real `OffloadMoeCache` through the trailer route
  split with the compressed H2D path; checks every touched slot bit-for-bit, full-hit
  and all-miss plans, and a CUDA-graph capture/replay.
* `timeline_overlap.py` - nsys copy vs decode busy time, overlap and exposed decode for
  one trace.

## Format in one paragraph

A block is 2048 BF16 values. Its exponent field is replaced by a 3-bit code that indexes a
per-block table of 7 frequent exponents; the 8th code marks an escape, and escaped
exponents travel in a per-block byte stream in order of appearance (the decoder recovers
each escape's slot with a prefix sum, so no index bits are stored). Sign and mantissa stay
raw in a byte per value, the codes are packed as 3 bit-planes, and the table is 8 bytes.
That is 11.03 bits/value plus 8 bits per escape (2.3% of values) = 11.24 bits = 1.42x, and
every BF16 bit pattern round-trips.

## Options

* `--modes freq,window,zipfloat` - per-block top-7 table (default), best contiguous
  7-window, or ZipFloat's published fixed 8-window rule with explicit outlier records.
* `--bits 2|3` - dense code width (3 wins: 11.24 vs 12.25 bits).
* `--throughput-rows N` - working set for the sustained decode measurement (32 rows =
  128 MiB, large enough to defeat L2 and show the HBM-bound rate).
* `--skip-zstd`, `--skip-df11` - the CPU zstd and in-repo DF11 comparisons.
* `--json-out PATH` - machine-readable results.
