"""Copy vs decode busy time and overlap from an nsys graph-node export.

Quantifies the ZipFloat H2D pipeline's two streams: how much of the compressed-copy
interval the decode kernels actually cover, and how much decode time is exposed. The
comparison baseline is the same query on a raw-H2D trace (no zf decode kernels).

    nsys profile -t cuda --sample=none --cuda-graph-trace=node \
        --trace-fork-before-exec=true -o /tmp/zf_prof \
        .venv/bin/python benchmarks/bench_decode_moe.py ... --decode 64
    nsys export --type sqlite -o /tmp/zf_prof.sqlite /tmp/zf_prof.nsys-rep
    PYTHONPATH=python .venv/bin/python benchmarks/zipfloat/timeline_overlap.py \
        /tmp/zf_prof.sqlite --tokens 64
"""

from __future__ import annotations

import argparse
import sqlite3


def kernel_rows(con):
    cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    if "name" in cols:
        q = "SELECT name, start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=0 AND end>start"
    else:
        q = (
            "SELECT s.value, k.start, k.end, k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName WHERE k.deviceId=0 AND k.end>k.start"
        )
    return list(con.execute(q))


def union(intervals):
    """Total covered time of a list of [start, end) intervals."""
    total = 0
    cur_lo = cur_hi = None
    for lo, hi in sorted(intervals):
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        total += cur_hi - cur_lo
    return total


def intersect(a, b):
    """Total time covered by both interval sets."""
    ia, ib = sorted(a), sorted(b)
    i = j = 0
    total = 0
    while i < len(ia) and j < len(ib):
        lo = max(ia[i][0], ib[j][0])
        hi = min(ia[i][1], ib[j][1])
        if hi > lo:
            total += hi - lo
        if ia[i][1] <= ib[j][1]:
            i += 1
        else:
            j += 1
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = kernel_rows(sqlite3.connect(a.sqlite))
    copies = [(r[1], r[2]) for r in rows if "fast_index_copy" in r[0]]
    decodes = [(r[1], r[2]) for r in rows if "zf_decode_plan" in r[0]]
    csum = sum(hi - lo for lo, hi in copies)
    dsum = sum(hi - lo for lo, hi in decodes)
    cu = union(copies)
    du = union(decodes)
    ov = intersect(copies, decodes)
    toks = max(1, a.tokens)
    # CUPTI start/end are nanoseconds.
    us = 1e3
    ms = 1e6
    print(f"# {a.label or a.sqlite}: {toks} decode tokens (all 40 MoE layers per token)")
    print(f"copy kernels     : n {len(copies):6d}  busy {csum / ms:9.2f} ms  "
          f"({csum / us / toks:7.1f} us/token, union {cu / us / toks:.1f})")
    if decodes:
        print(f"decode kernels   : n {len(decodes):6d}  busy {dsum / ms:9.2f} ms  "
              f"({dsum / us / toks:7.1f} us/token, union {du / us / toks:.1f})")
        print(f"decode under copy: {ov / ms:9.2f} ms  ({ov / dsum * 100:5.1f}% of decode, "
              f"{ov / csum * 100:5.1f}% of copy)")
        print(f"decode exposed   : {(du - ov) / ms:9.2f} ms  ({(du - ov) / us / toks:7.1f} us/token)")
        print(f"per-launch decode: {dsum / max(1, len(decodes)) / us:7.1f} us "
              f"(grid includes the route-group cap, empty rows exit early)")
    else:
        print("decode kernels   : none (raw H2D baseline)")
    print(f"copy-only average: {csum / max(1, len(copies)) / us:7.1f} us/launch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
