"""ZipFloat-style lossless BF16 expert-row codec: ratio, GPU decode, break-even.

Answers one question: can compressed expert rows cross PCIe faster than raw BF16?

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python \
        benchmarks/zipfloat/bench_zipfloat.py --model $MODEL_ROOT/Qwen3.6-35B-A3B

Sections:
  1. ratio + escape rate on real Qwen3.6 expert rows, per layer and tensor kind
  2. exactness: numpy reference round-trip, then the Triton kernel vs the raw bytes
  3. GPU decode latency (one 4 MiB row) and sustained throughput (16 rows)
  4. H2D microbench: raw 4 MiB vs the compressed blob, plus CPU zstd and the in-repo
     DF11 (DFloat11-style Huffman) GPU decoder on the same bytes
  5. optional fused decode + dummy GEMV, to show the decode can be consumed in flight

No engine code is imported except the DF11 baseline; nothing here changes a model.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from zf_codec import (  # noqa: E402
    ZFConfig,
    bits_per_value,
    concat_parts,
    decode,
    encode,
    pack,
    unpack,
)
from zf_kernel import bundle_from_host, zf_decode, zf_decode_gemv  # noqa: E402
from zf_codec import parse_header as zf_kernel_parse  # noqa: E402

KINDS = {"gate_up": ("gate_up_proj", 4 * 1024 * 1024), "down": ("down_proj", 2 * 1024 * 1024)}


# ---------------------------------------------------------------- data loading


def _tensor_key(layer: int, kind: str) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts.{KINDS[kind][0]}"


class ExpertRows:
    """Reads single expert rows out of a sharded HF checkpoint without loading a whole shard."""

    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._handles: dict[str, object] = {}

    def _handle(self, layer: int, kind: str):
        key = _tensor_key(layer, kind)
        if key not in self._handles:
            from safetensors import safe_open

            path = os.path.join(self.dir, self.weight_map[key])
            self._handles[key] = safe_open(path, "pt").get_slice(key)
        return self._handles[key]

    def row(self, layer: int, kind: str, expert: int = 0) -> torch.Tensor:
        """One expert row as a flat uint16 numpy array of BF16 bit patterns."""
        t = self._handle(layer, kind)[expert]
        return t.reshape(-1).view(torch.int16).numpy().view(np.uint16)

    def rows(self, layer: int, kind: str, n: int) -> np.ndarray:
        return np.concatenate([self.row(layer, kind, e) for e in range(n)])


# ---------------------------------------------------------------- measurement


def cuda_time(fn, iters: int, warmup: int = 3) -> list[float]:
    """Per-call CUDA time in seconds (event pair per call) after JIT warmup."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) / 1e3)
    return out


def summarise(samples: list[float]) -> dict:
    return {
        "median_us": statistics.median(samples) * 1e6,
        "min_us": min(samples) * 1e6,
        "mean_us": statistics.fmean(samples) * 1e6,
    }


def bench_h2d(src: torch.Tensor, dst: torch.Tensor, iters: int) -> list[float]:
    """Time a pinned-host -> device copy with the default stream (a warm copy engine)."""
    for _ in range(3):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src, non_blocking=True)
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) / 1e3)
    return out


def bench_zstd_cpu(x: np.ndarray, level: int = 19, iters: int = 5) -> dict:
    """byte-shuffle (even/odd bytes split, the best lossless BF16 trick) + zstd -N, CPU only."""
    raw = x.tobytes()
    shuffled = raw[0::2] + raw[1::2]
    with tempfile.TemporaryDirectory() as td:
        plain = os.path.join(td, "row.bin")
        comp = os.path.join(td, "row.zst")
        with open(plain, "wb") as f:
            f.write(shuffled)
        subprocess.run(["zstd", "-q", "-f", f"-{level}", plain, "-o", comp], check=True)
        n_comp = os.path.getsize(comp)
        dec = []
        for _ in range(iters):
            t0 = time.perf_counter()
            subprocess.run(
                ["zstd", "-q", "-d", "-c", comp], stdout=subprocess.DEVNULL, check=True
            )
            dec.append(time.perf_counter() - t0)
        # process spawn dominates a 4 MiB decode; subtract the cost of an empty run.
        with open(plain, "wb") as f:
            f.write(b"x" * 1024)
        subprocess.run(["zstd", "-q", "-f", "-1", plain, "-o", comp], check=True)
        startup = []
        for _ in range(iters):
            t0 = time.perf_counter()
            subprocess.run(
                ["zstd", "-q", "-d", "-c", comp], stdout=subprocess.DEVNULL, check=True
            )
            startup.append(time.perf_counter() - t0)
    med = statistics.median(dec)
    base = statistics.median(startup)
    return {
        "ratio": len(shuffled) / n_comp,
        "compressed_bytes": n_comp,
        "decompress_s": med,
        "startup_s": base,
        "net_decompress_s": max(med - base, 1e-9),
        "decompress_GBps": (len(shuffled) / 1e9) / med,
        "net_decompress_GBps": (len(shuffled) / 1e9) / max(med - base, 1e-9),
    }


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(os.environ.get("MODEL_ROOT", "./models"), "Qwen3.6-35B-A3B"))
    ap.add_argument("--layers", default="0,5,10,20,30,39")
    ap.add_argument("--throughput-rows", type=int, default=16)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--modes", default="freq,window,zipfloat")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--block", type=int, default=2048, help="values per block (row length)")
    ap.add_argument("--skip-zstd", action="store_true")
    ap.add_argument("--skip-df11", action="store_true")
    ap.add_argument("--gemv", action="store_true", default=True)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)

    layers = [int(v) for v in args.layers.split(",") if v]
    modes = [m for m in args.modes.split(",") if args.bits == 3 or m != "zipfloat"]
    if len(modes) != len(args.modes.split(",")):
        print("# zipfloat mode needs bits=3; skipped for --bits 2")
    configs = [ZFConfig(bits=args.bits, block=args.block, mode=m) for m in modes]
    rows = ExpertRows(args.model)
    report: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "configs": [c.__dict__ for c in configs],
        "ratio": {},
        "decode": {},
        "break_even": {},
    }

    print(f"# GPU {report['gpu']}  torch {torch.__version__}")
    print(
        f"# configs: {[(c.mode, c.bits, c.block) for c in configs]}\n"
        f"# rows: one expert row = 4 MiB (gate_up [1024,2048]) / 2 MiB (down [2048,512])"
    )

    # ---- 0. exhaustive bit-pattern self-test ---------------------------------
    # All 65536 BF16 bit patterns (zeros, subnormals, NaN, Inf, every exponent) as 32-128
    # blocks, depending on --block. The exponents are spread out, so this is also the
    # worst case for escapes: the codec expands and still has to be exact.
    all_bits = np.arange(1 << 16, dtype=np.uint16)
    selftest_ok = True
    for cfg in configs:
        blob = pack(encode(all_bits, cfg), cfg)
        comp, dcfg = unpack(blob)
        y = decode(comp, dcfg)
        ok_np = bool(np.array_equal(all_bits, y))
        b = bundle_from_host(blob, dev)
        yg = zf_decode(b).view(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
        ok_gpu = bool(np.array_equal(all_bits, yg))
        selftest_ok &= ok_np and ok_gpu
        esc = float(comp["esc_off"][-1]) / all_bits.size
        print(
            f"# selftest {cfg.mode:>9} bits={cfg.bits}: all 65536 BF16 patterns exact "
            f"(numpy={ok_np} gpu={ok_gpu}), esc {esc * 100:.1f}%, "
            f"{bits_per_value(blob, all_bits.size):.2f} bits/val (expansion on random exponents)"
        )
    report["selftest_all_patterns"] = selftest_ok

    # ---- 1. ratio + exactness on real rows ------------------------------------
    exact_all = True
    print("\n## 1. ratio and exactness on real expert rows (numpy reference codec)")
    hdr = f"{'layer':>5} {'tensor':>8} {'mode':>9} {'esc%':>6} {'bits/val':>9} {'ratio':>6} {'numpy':>6} {'gpu':>5}"
    print(hdr)
    for layer in layers:
        for kind in ("gate_up", "down"):
            x = rows.row(layer, kind)
            for cfg in configs:
                comp = encode(x, cfg)
                blob = pack(comp, cfg)
                comp2, cfg2 = unpack(blob)
                y = decode(comp2, cfg2)
                ok_np = bool(np.array_equal(x, y))
                bundle = bundle_from_host(blob, dev)
                out = zf_decode(bundle)
                yg = out.view(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
                ok_gpu = bool(np.array_equal(x, yg))
                exact_all &= ok_np and ok_gpu
                n = int(comp["n_values"])
                bpv = bits_per_value(blob, n)
                esc = float(comp["esc_off"][-1]) / n
                rec = {
                    "esc_frac": esc,
                    "bits_per_value": bpv,
                    "ratio": 16.0 / bpv,
                    "compressed_bytes": len(blob),
                    "exact_numpy": ok_np,
                    "exact_gpu": ok_gpu,
                }
                report["ratio"][f"L{layer}/{kind}/{cfg.mode}"] = rec
                print(
                    f"{layer:>5} {kind:>8} {cfg.mode:>9} {esc * 100:>6.2f} {bpv:>9.3f} "
                    f"{16.0 / bpv:>6.3f} {str(ok_np):>6} {str(ok_gpu):>5}"
                )
    # ---- 1b. exactness sweep over more experts (GPU path) ---------------------
    n_experts = max(1, args.experts)
    cfg0 = configs[0]
    ok_rows = 0
    for e in range(n_experts):
        xr = rows.row(20, "gate_up", e)
        b = bundle_from_host(pack(encode(xr, cfg0), cfg0), dev)
        yg = zf_decode(b).view(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
        ok_rows += int(np.array_equal(xr, yg))
    print(
        f"\n## 1b. exactness sweep: {ok_rows}/{n_experts} layer-20 gate_up experts "
        f"bit-exact through the Triton decoder ({cfg0.mode})"
    )
    report["expert_sweep"] = {"mode": cfg0.mode, "ok": ok_rows, "n": n_experts}
    report["exact_all"] = exact_all
    print(f"# all round-trips bit-exact: {exact_all}")

    # ---- 2. GPU decode latency / throughput ----------------------------------
    print("\n## 2. GPU decode: one 4 MiB row and a large working set")
    print(
        f"{'rows':>5} {'MB':>7} {'mode':>9} {'evt_us':>8} {'per_row_us':>11} "
        f"{'GB/s':>8} {'GB/s(traffic)':>14}")
    layer, kind = 20, "gate_up"
    decode_rows = max(1, args.throughput_rows)
    part_list = {cfg.mode: [] for cfg in configs}
    for e in range(decode_rows):
        xr = rows.row(layer, kind, e)
        for cfg in configs:
            part_list[cfg.mode].append(encode(xr, cfg))
    for cfg in configs:
        bundle = bundle_from_host(pack(concat_parts(part_list[cfg.mode]), cfg), dev)
        out = torch.empty(bundle.n_values, dtype=torch.int16, device=dev)
        for n_rows in (1, decode_rows):
            nb = n_rows * (bundle.n_blocks // decode_rows)
            part = out[: nb * cfg.block]
            nbytes = nb * cfg.block * 2
            comp_bytes = len(pack(concat_parts(part_list[cfg.mode][:n_rows]), cfg))
            evt = summarise(cuda_time(lambda: zf_decode(bundle, part, n_blocks=nb), args.iters))
            reps = max(2, args.iters // 5)
            zf_decode(bundle, part, n_blocks=nb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                zf_decode(bundle, part, n_blocks=nb)
            torch.cuda.synchronize()
            per_launch = (time.perf_counter() - t0) / reps
            report["decode"][f"{n_rows}row/{cfg.mode}"] = {
                "event_us": evt["median_us"],
                "per_row_us": per_launch * 1e6 / n_rows,
                "GBps_decoded": nbytes / 1e9 / per_launch,
                "GBps_traffic": (nbytes + comp_bytes) / 1e9 / per_launch,
                "blocks": nb,
                "bytes": nbytes,
                "compressed_bytes": comp_bytes,
            }
            print(
                f"{n_rows:>5} {nbytes / 2**20:>7.1f} {cfg.mode:>9} {evt['median_us']:>8.1f} "
                f"{per_launch * 1e6 / n_rows:>11.1f} {nbytes / 1e9 / per_launch:>8.1f} "
                f"{(nbytes + comp_bytes) / 1e9 / per_launch:>14.1f}"
            )

    # ---- 3. break-even: H2D, CPU zstd, DF11 -----------------------------------
    print("\n## 3. break-even: what crosses PCIe, and what the alternatives cost")
    x4 = rows.row(20, "gate_up")
    raw_host = torch.frombuffer(bytearray(x4.tobytes()), dtype=torch.uint8)
    pinned = torch.empty_like(raw_host, pin_memory=True)
    pinned.copy_(raw_host)
    dst_raw = torch.empty_like(raw_host, device=dev)
    h2d_raw = summarise(bench_h2d(pinned, dst_raw, args.iters))
    gbps_raw = pinned.numel() / 1e9 / (h2d_raw["median_us"] / 1e6)
    report["break_even"]["h2d_raw_4MiB"] = {**h2d_raw, "GBps": gbps_raw}
    print(
        f"H2D raw 4 MiB row            : {h2d_raw['median_us']:>7.1f} us  "
        f"({gbps_raw:.1f} GB/s)  [min {h2d_raw['min_us']:.1f}]"
    )

    for cfg in configs:
        blob = pack(encode(x4, cfg), cfg)
        hb = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
        hb_pin = torch.empty_like(hb, pin_memory=True)
        hb_pin.copy_(hb)
        dst_c = torch.empty_like(hb_pin, device=dev)
        t = summarise(bench_h2d(hb_pin, dst_c, args.iters))
        bundle = bundle_from_host(blob, dev)
        out = torch.empty(bundle.n_values, dtype=torch.int16, device=dev)
        tdec = summarise(cuda_time(lambda: zf_decode(bundle, out), args.iters))
        seq = t["median_us"] + tdec["median_us"]
        report["break_even"][f"zf_{cfg.mode}"] = {
            "compressed_bytes": len(blob),
            "h2d_us": t["median_us"],
            "decode_us": tdec["median_us"],
            "sum_us": seq,
            "vs_raw_us": h2d_raw["median_us"] - seq,
        }
        budget = h2d_raw["median_us"] - t["median_us"]
        report["break_even"][f"zf_{cfg.mode}"].update(
            {
                "decode_budget_us": budget,
                "decode_margin_x": budget / tdec["median_us"],
                "pipelined_us": max(t["median_us"], tdec["median_us"]),
            }
        )
        print(
            f"ZF {cfg.mode:<9} {len(blob) / 2**20:.2f} MiB    : H2D {t['median_us']:>7.1f} us + "
            f"decode {tdec['median_us']:>6.1f} us = {seq:>7.1f} us  "
            f"({h2d_raw['median_us'] - seq:+.1f} us vs raw H2D; "
            f"pipelined {max(t['median_us'], tdec['median_us']):.1f} us; "
            f"decode budget {budget:.1f} us -> {budget / tdec['median_us']:.1f}x margin)"
        )

    if not args.skip_zstd:
        z = bench_zstd_cpu(x4)
        report["break_even"]["zstd19_shuffle"] = z
        print(
            f"CPU byte-shuffle + zstd -19  : {z['ratio']:.3f}x  "
            f"decompress {z['decompress_s'] * 1e6:>8.1f} us "
            f"(net {z['net_decompress_GBps']:.3f} GB/s after {z['startup_s'] * 1e6:.0f} us spawn, "
            f"{os.cpu_count()} cores)  -> {z['net_decompress_s'] / (h2d_raw['median_us'] / 1e6):.0f}x slower than the copy"
        )

    if not args.skip_df11:
        # The in-repo DF11 codec is DFloat11-style: per-tensor Huffman on the exponent,
        # sequential bitstream per chunk. Same row, same GPU, GPU decoder.
        from freetoken.kernel.triton.df11 import df11_compress
        from freetoken.kernel.triton.df11_decode import df11_decompress
        from freetoken.kernel.triton.df11 import df11_decompress_ref

        w = torch.from_numpy(x4.copy()).view(torch.bfloat16).reshape(1024, 2048).cuda()
        t0 = time.perf_counter()
        cdf = df11_compress(w)
        t_comp = time.perf_counter() - t0
        ref = df11_decompress(cdf)
        ok_df11 = bool(torch.equal(ref.view(torch.int16), w.view(torch.int16)))
        n = w.numel()
        df_bytes = cdf["low8"].numel() + cdf["bitstream"].numel() * 4 + cdf["chunk_start"].numel() * 4 + cdf["lut"].numel() * 4
        tdec = summarise(cuda_time(lambda: df11_decompress(cdf), max(10, args.iters // 2)))
        gbps = n * 2 / 1e9 / (tdec["median_us"] / 1e6)
        report["break_even"]["df11_gpu"] = {
            "bits_per_value": 8.0 * df_bytes / n,
            "ratio": 16.0 / (8.0 * df_bytes / n),
            "compressed_bytes": df_bytes,
            "exact": ok_df11,
            "compress_s": t_comp,
            "decode_us": tdec["median_us"],
            "decode_GBps": gbps,
        }
        print(
            f"DF11 (Huffman, in-repo)      : {16.0 / (8.0 * df_bytes / n):.3f}x  "
            f"decode {tdec['median_us']:>8.1f} us  ({gbps:.1f} GB/s)  exact={ok_df11}  "
            f"compress {t_comp * 1e3:.1f} ms"
        )

    # ---- 4. fused decode + dummy GEMV ---------------------------------------
    if args.gemv and args.block != 2048:
        print("\n## 4. skipped: the fused GEMV kernel wants one 2048-value block per row")
    elif args.gemv:
        print("\n## 4. fused decode + dummy GEMV (gate_up row, 1024 blocks of 2048)")
        cfg = configs[0]
        bundle = bundle_from_host(pack(encode(x4, cfg), cfg), dev)
        w = torch.from_numpy(x4.copy()).view(torch.bfloat16).reshape(1024, 2048).cuda()
        x = torch.randn(2048, device=dev, dtype=torch.bfloat16)
        ref = (w.float() @ x.float()).double()
        y = zf_decode_gemv(bundle, x)
        err = (y.double() - ref).abs().max().item() / ref.abs().max().item()
        tm = summarise(cuda_time(lambda: torch.mv(w, x), args.iters))
        tf = summarise(cuda_time(lambda: zf_decode_gemv(bundle, x), args.iters))
        dec_out = torch.empty(bundle.n_values, dtype=torch.int16, device=dev)
        tplain = summarise(cuda_time(lambda: zf_decode(bundle, dec_out), args.iters))
        report["gemv"] = {
            "bf16_mv_us": tm["median_us"],
            "fused_decode_mv_us": tf["median_us"],
            "decode_only_us": tplain["median_us"],
            "max_rel_err_vs_fp64": err,
        }
        print(f"torch.mv (bf16 row)          : {tm['median_us']:>7.1f} us")
        print(f"ZF decode + dot (fused)      : {tf['median_us']:>7.1f} us  (rel err {err:.2e})")
        print(f"ZF decode alone (writes 4 MiB): {tplain['median_us']:>7.1f} us")
        print(
            f"# fused decode+GEMV vs plain GEMV: {tf['median_us'] - tm['median_us']:+.1f} us "
            f"({(tf['median_us'] / tm['median_us'] - 1) * 100:+.0f}%)"
        )

    # ---- 5. real overlap: compressed H2D and decode on two streams -----------
    print("\n## 5. overlapped pipeline: compressed H2D || GPU decode (2 streams)")
    cfg = configs[0]
    chunk_rows = 8
    n_chunks = 4
    chunks = []
    for c in range(n_chunks):
        parts = [encode(rows.row(20, "gate_up", c * chunk_rows + k), cfg) for k in range(chunk_rows)]
        chunks.append(pack(concat_parts(parts), cfg))
    raw_rows = [
        rows.row(20, "gate_up", c * chunk_rows + k).tobytes()
        for c in range(n_chunks)
        for k in range(chunk_rows)
    ]
    pin = [torch.empty(len(c), dtype=torch.uint8, pin_memory=True) for c in chunks]
    for p_, c in zip(pin, chunks):
        p_.copy_(torch.frombuffer(bytearray(c), dtype=torch.uint8))
    stage = [torch.empty(len(c), dtype=torch.uint8, device=dev) for c in chunks]
    # Views must point at the staging buffers the copy stream fills, not at a copy of them.
    from zf_kernel import ZFBundle

    bundles = [ZFBundle(st, zf_kernel_parse(c)) for st, c in zip(stage, chunks)]
    outs = [torch.empty(b.n_values, dtype=torch.int16, device=dev) for b in bundles]
    copy_stream = torch.cuda.Stream()
    dec_stream = torch.cuda.Stream()
    total_rows = chunk_rows * n_chunks

    # Unrolled, fully async: every chunk copy is enqueued before the first decode needs
    # it, so per-row time is max(copy, decode) and the copy runs at back-to-back rates.
    raw_pin = [torch.empty(chunk_rows * 4 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
               for _ in range(n_chunks)]
    raw_stage = [torch.empty_like(p_, device=dev) for p_ in raw_pin]
    for k, p_ in enumerate(raw_pin):
        rows_k = b"".join(raw_rows[k * chunk_rows + j] for j in range(chunk_rows))
        p_.copy_(torch.frombuffer(bytearray(rows_k), dtype=torch.uint8))

    def run(kind: str, iters: int = 5) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            evs = []
            with torch.cuda.stream(copy_stream):
                for p_, st in zip(pin if kind == "zf" else raw_pin,
                                  stage if kind == "zf" else raw_stage):
                    st.copy_(p_, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(copy_stream)
                    evs.append(ev)
            if kind == "zf":
                with torch.cuda.stream(dec_stream):
                    for ev, b, o in zip(evs, bundles, outs):
                        dec_stream.wait_event(ev)
                        zf_decode(b, o)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters / total_rows

    raw_per_row = run("raw")
    per_row = run("zf")
    # End-to-end check: the rows that came out of the overlapped pipeline must be the
    # original bytes, not just plausible ones (the staging views are easy to get wrong).
    pipe_exact = all(
        np.array_equal(
            o[: b.n_values].view(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16),
            np.frombuffer(b"".join(raw_rows[k * chunk_rows : (k + 1) * chunk_rows]),
                          dtype=np.uint16),
        )
        for k, (b, o) in enumerate(zip(bundles, outs))
    )
    h2d_raw_s = h2d_raw["median_us"] / 1e6
    report["exact_all"] = bool(report.get("exact_all", True) and pipe_exact)
    report["overlap"] = {
        "rows": total_rows,
        "exact": pipe_exact,
        "per_row_us": per_row * 1e6,
        "per_row_us_raw_pipeline": raw_per_row * 1e6,
        "per_row_us_raw_h2d_single": h2d_raw["median_us"],
        "speedup_vs_raw_pipeline": raw_per_row / per_row,
        "GBps_effective_h2d": (total_rows * 4 * 1024 * 1024) / 1e9 / (per_row * total_rows),
    }
    print(
        f"raw BF16 rows, same pipeline : {raw_per_row * 1e6:>7.1f} us/row  "
        f"({(4 * 1024 * 1024) / 1e9 / raw_per_row:.1f} GB/s)"
    )
    print(
        f"ZF compressed, same pipeline : {per_row * 1e6:>7.1f} us/row  "
        f"-> {raw_per_row / per_row:.3f}x ({100 * (1 - per_row / raw_per_row):.0f}% less time)"
        f", exact={pipe_exact}"
    )
    print(
        f"# single-row H2D measured alone: {h2d_raw['median_us']:.1f} us "
        f"({h2d_raw['median_us'] / (raw_per_row * 1e6):.2f}x the pipelined rate)"
    )
    print(
        f"# {chunk_rows}-row chunks, {n_chunks} chunks, copy stream + decode stream, "
        f"decode {report['decode'][f'1row/{cfg.mode}']['per_row_us']:.1f} us/row"
    )

    print("\n## summary")
    print(f"ratio (gate_up L20, {configs[0].mode}): {report['ratio'][f'L20/gate_up/{configs[0].mode}']['ratio']:.3f}x")
    key = f"{decode_rows}row/{configs[0].mode}"
    print(f"decode throughput: {report['decode'][key]['GBps_decoded']:.1f} GB/s decoded")
    one = report["decode"][f"1row/{configs[0].mode}"]
    print(
        f"one 4 MiB row: {one['per_row_us']:.1f} us kernel / {one['event_us']:.1f} us with sync"
        f" -> {one['GBps_decoded']:.0f} GB/s"
    )
    print(f"all round-trips bit-exact (codec, kernel, pipeline): {report['exact_all']}")
    if report["break_even"].get(f"zf_{configs[0].mode}"):
        be = report["break_even"][f"zf_{configs[0].mode}"]
        print(f"H2D + decode vs raw H2D: {be['sum_us']:.1f} us vs {h2d_raw['median_us']:.1f} us")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
