"""Integration check: compressed H2D copy + side-stream decode into the real slot cache.

Builds a small but geometrically real ``OffloadMoeCache`` (2 layers x 8 experts,
gate_up [1024, 2048] + down [2048, 512] BF16, top-8), drives it through the actual
``begin_group_copies`` route split with ``FREETOKEN_ZIPFLOAT_H2D=1``, and compares every
touched cache slot byte-for-byte against the source banks. Also checks the full-hit and
all-miss cases, and that untouched slots are untouched.

Run:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python \
        benchmarks/zipfloat/verify_cache_path.py

The cache lives in a temp dir; pass --cache-dir to reuse one across runs.
"""

from __future__ import annotations

import argparse
import os
import tempfile

import torch

from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.moe.offload_cache import OffloadMoeCache

H, I, E, TOPK = 2048, 512, 8, 8
GU_SHAPE = (2 * I, H)  # 4 MiB BF16
DN_SHAPE = (H, I)  # 2 MiB BF16


def build_cache(layers: int, cache_size: int, cache_dir: str) -> OffloadMoeCache:
    cache = OffloadMoeCache(
        num_layers=layers,
        num_experts=E,
        cache_size=cache_size,
        device=torch.device("cuda"),
        prefill_overlap=False,
        quant_format="bf16",
    )
    gu = [alloc_pinned_tensor(E, *GU_SHAPE, dtype=torch.bfloat16) for _ in range(layers)]
    dn = [alloc_pinned_tensor(E, *DN_SHAPE, dtype=torch.bfloat16) for _ in range(layers)]
    torch.manual_seed(0)
    for t in gu + dn:
        t.normal_()
    cache.set_bank_sources({"gate_up": gu, "down": dn})
    assert cache.zipfloat is not None, "zipfloat path did not activate"
    return cache


def run_plan(cache: OffloadMoeCache, layer: int, misses: list[tuple[int, int]], topk_slots: list[int]):
    """Drive one route-group copy for ``misses`` = [(slot, expert), ...] and return the events."""
    cache._pending_src_layer = layer
    cache._pending_whole_layer = False
    cache.num_indices.fill_(len(misses))
    for i, (slot, expert) in enumerate(misses):
        cache.evict_slots[i] = slot
        cache.src_indices[i] = expert
    topk_ids = torch.tensor([topk_slots], dtype=torch.int32, device="cuda")
    cache.ensure_experts = lambda *a, **k: None  # type: ignore[assignment] -- plan already staged
    events = cache.begin_group_copies(layer, topk_ids)
    torch.cuda.current_stream().wait_event(events[0])
    torch.cuda.current_stream().wait_event(events[1])
    torch.cuda.synchronize()
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--cache-size", type=int, default=16)
    args = ap.parse_args()
    os.environ.setdefault("FREETOKEN_ZIPFLOAT_H2D", "1")
    os.environ.setdefault("FREETOKEN_FUSED_GROUP_MOE", "1")
    os.environ.setdefault("FREETOKEN_FUSED_GROUP_TRAILER", "1")
    os.environ.setdefault("FREETOKEN_FUSED_GROUP_COPY_GEMV", "1")  # must be forced off by zipfloat
    os.environ.setdefault("FREETOKEN_ZIPFLOAT_WORKERS", "4")
    tmp = None
    if not args.cache_dir:
        tmp = tempfile.mkdtemp(prefix="zf_cache_")
        args.cache_dir = tmp
    os.environ["FREETOKEN_ZIPFLOAT_CACHE_DIR"] = args.cache_dir
    print(f"# cache dir {args.cache_dir}")

    cache = build_cache(args.layers, args.cache_size, args.cache_dir)
    cache.fused_group_trailer_active = True
    gu, dn = cache.bank_sources["gate_up"], cache.bank_sources["down"]

    cases = {
        "3 misses (trailer schedule)": [(0, 2), (5, 7), (9, 1)],
        "full hit": [],
        "all 8 miss": [(i, i) for i in range(8)],
    }
    ok = True
    for layer in range(args.layers):
        exp_gu = gu[layer].cuda()
        exp_dn = dn[layer].cuda()
        for name, misses in cases.items():
            for _, c in cache.banks:
                c.zero_()
            torch.cuda.synchronize()
            # top-k slot ids: the missed slots plus slots that are resident (no copy)
            topk_slots = [m[0] for m in misses] + [args.cache_size - 1 - i for i in range(TOPK - len(misses))]
            run_plan(cache, layer, misses, topk_slots)
            guv, dnv = cache.pool_bank_views(layer)
            got_gu, got_dn = guv[: args.cache_size], dnv[: args.cache_size]
            hit_ok = True
            for slot, expert in misses:
                hit_ok &= torch.equal(got_gu[slot], exp_gu[expert])
                hit_ok &= torch.equal(got_dn[slot], exp_dn[expert])
            touched = {s for s, _ in misses}
            untouched = [s for s in range(args.cache_size) if s not in touched]
            clean = all(bool((got_gu[s] == 0).all()) and bool((got_dn[s] == 0).all()) for s in untouched)
            gu_ratio = gu[layer].numel() * 2 / cache.zipfloat.banks["gate_up"][layer].stride / E
            print(f"# layer {layer} {name:<28} slots exact={hit_ok} untouched slots clean={clean}")
            ok &= hit_ok and clean

    # CUDA-graph capture/replay of the side-stream copy+decode chain (the serving path
    # captures the whole decode step). Replays twice; both must land exact bytes.
    layer = 0
    misses = [(0, 2), (5, 7), (9, 1)]
    topk_slots = [m[0] for m in misses] + [args.cache_size - 1 - i for i in range(TOPK - len(misses))]
    cache._pending_src_layer = layer
    cache._pending_whole_layer = False
    cache.num_indices.fill_(len(misses))
    for i, (slot, expert) in enumerate(misses):
        cache.evict_slots[i] = slot
        cache.src_indices[i] = expert
    topk = torch.tensor([topk_slots], dtype=torch.int32, device="cuda")
    exp_gu = gu[layer].cuda()
    exp_dn = dn[layer].cuda()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    with torch.cuda.graph(g, stream=capture_stream):
        ev = cache.begin_group_copies(layer, topk)
        torch.cuda.current_stream().wait_event(ev[0])
        torch.cuda.current_stream().wait_event(ev[1])
    graph_ok = True
    for _ in range(2):
        for _, c in cache.banks:
            c.zero_()
        g.replay()
        torch.cuda.synchronize()
        guv, dnv = cache.pool_bank_views(layer)
        for slot, expert in misses:
            graph_ok &= torch.equal(guv[slot], exp_gu[expert])
            graph_ok &= torch.equal(dnv[slot], exp_dn[expert])
    print(f"# CUDA-graph capture/replay (2 replays) exact={graph_ok}")
    ok &= graph_ok
    print(f"# all cases exact: {ok}")
    print(f"# bank strides: gate_up {cache.zipfloat.banks['gate_up'][0].stride} B, "
          f"down {cache.zipfloat.banks['down'][0].stride} B")
    if tmp is not None:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
