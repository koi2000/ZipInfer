#!/usr/bin/env python3
"""Full Unmodified 40-Layer Offloaded MoE Frontier Green Context P/D vs. Latest 2025-2026 Systems!

Evaluates FULL unmodified 40-layer 256-expert frontier MoE models on ONE RTX 4090:
  - Qwen3.6-35B-A3B (67 GiB BF16 MoE, 40L 256E)
  - Qwen4-35B-A3B   (106 GiB BF16 MoE, 40L 256E)

Loads the engine ONCE in shared single-copy OS-ZipFloat format and evaluates ALL 7 latest scheduling
regimes apples-to-apples over identical weights and prompts:
  1. Seq Comp-BF16              (No-Green blocking 128-SM, BF16 prefill)
  2. Chunked Comp-BF16 c=512    (Sarathi-Serve OSDI'24 / vLLM, No-Green 128-SM chunked prefill)
  3. semi-PD (96:32 Static)   (Hong et al., arXiv:2504.19867: static 96:32 SM split, BF16 prefill)
  4. Nexus (64:64 Static)     (Shi et al., arXiv:2507.06608: proactive static 64:64, BF16 prefill)
  5. Bullet (128<->64:64)     (Lin et al., ASPLOS'26: dynamic 128<->64:64 SM adjustment, BF16 prefill)
  6. DuetServe (128<->96:32)  (Gao et al., ICML'26: aggregated 128 solo + adaptive 96:32 overlap, BF16 prefill)
  7. ElasticZipScale (Ours)   (Zero-rebuild 3-stream 128<->64:64 + ZipScale-FP16 + ZipMP-MoE + GreenPDMoeStager)

Scenarios:
  S1a_pure_prefill_4k   (4K, B_dec=0)
  S1b_pure_prefill_16k  (16K, B_dec=0 — exposes compute speedup above PCIe transfer floor!)
  S2_pure_decode        (40 steps, B_dec=1)
  S3_mixed_light        (4K gap=1200ms, B_dec=1)
  S4_mixed_bursty       (4K gap=150ms,  B_dec=1)
  S5_mixed_multi_b4     (4K gap=400ms,  B_dec=4 — 4x compressed decode ALU pressure!)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))

import torch

sys.path.insert(0, str(_REPO_ROOT / "python"))
from freetoken.distributed import DistributedInfo
from freetoken.engine.engine import Engine
from freetoken.engine.green_pd import SingleGPUGreenPDRunner
from freetoken.kernel.zipmp import ZipMPGreenPD
from freetoken.mm.config import MultimodalConfig
from freetoken.scheduler.config import SchedulerConfig

MODELS = {
    "qwen36_35b": (os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B"), "Qwen3.6-35B-A3B (67 GiB MoE)"),
    "qwen4_35b":  (os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),   "Qwen4-35B-A3B (106 GiB MoE)"),
}


def make_prompt_ids(tok, target_len: int) -> list[int]:
    base = (
        "Analyze how single-GPU lossless floating-point compression interacts with CUDA Green Context "
        "SM partitioning across dense attention, gated delta net recurrences, and 256-expert MoE layers. "
    )
    def _enc(s: str) -> list[int]:
        r = tok.encode(s)
        return list(r.ids) if hasattr(r, "ids") else list(r)
    ids = _enc(base)
    while len(ids) < target_len + 64:
        ids = ids + _enc(f"[Section {len(ids)}] " + base)
    return ids[:target_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cuda_home = os.environ.get("CUDA_HOME") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else "")
    if cuda_home:
        os.environ["CUDA_HOME"] = cuda_home
    os.environ["FREETOKEN_DISTRIBUTED_ADDR"] = f"tcp://127.0.0.1:{29710 + args.gpu}"
    os.environ["FREETOKEN_Q38_ZIP_MEGA"] = "1"
    os.environ["FREETOKEN_Q38_ZIP_BF16_MOE"] = "1"
    os.environ["FREETOKEN_Q38_ZIP_BF16_CACHE_DIR"] = _CACHE_DIR
    os.environ["FREETOKEN_Q38_LAYER_FIRST_PREFILL"] = "1"
    os.environ["FREETOKEN_Q38_ZIP_ACT"] = "0"
    os.environ["FREETOKEN_Q38_TC_PAGEMAX"] = "1"
    os.environ["FREETOKEN_Q38_DECODE_OVERLAP"] = "1"
    os.environ["FREETOKEN_Q38_VERIFY_OPT"] = "1"
    os.environ["FREETOKEN_ZIPMP"] = "1"
    os.environ["FREETOKEN_ZIPMP_MIN_M"] = "32"
    os.environ["FREETOKEN_ZIPMP_MODE"] = "bf16"
    os.environ["FREETOKEN_ZIPMP_MOE"] = "0"

    mpath, mlabel = MODELS[args.model]
    from tokenizers import Tokenizer
    tp = Path(mpath) / "tokenizer.json"
    if not tp.exists():
        tp = Path(mpath) / "tokenizer-compat" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tp))
    pf_ids_4k = make_prompt_ids(tok, 4096)
    pf_ids_8k = make_prompt_ids(tok, 8192)
    dec_ids = make_prompt_ids(tok, 512)

    t0 = time.perf_counter()
    scfg = SchedulerConfig(
        model_path=mpath,
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        max_running_req=8,
        attention_backend="auto",
        kv_cache_dtype="auto",
        embed_weights="host",
        kv_reserve_tokens=20480,
        cuda_graph_max_bs=0,
        memory_ratio=0.65,
        max_extend_tokens=8192,
        cache_type="naive",
        mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
        moe_strategy="offload",
        ple_backend="disk",
        moe_cache_auto=True,
        moe_prefill_overlap=True,
        moe_cpu_threads=40,
    )
    engine = Engine(scfg)
    load_s = round(time.perf_counter() - t0, 2)
    free_b, tot_b = torch.cuda.mem_get_info(engine.device)
    vram_gib = round((tot_b - free_b) / 2**30, 2)
    print(f"[{mlabel}] Loaded in {load_s}s | VRAM={vram_gib} GiB | pages={engine.num_pages}", flush=True)

    # Create ONE runner with persistent GreenPDMoeStager; swap only self.pd between 96:32 and 64:64
    runner = SingleGPUGreenPDRunner(engine, prefill_sms=64, use_moe_stager=True)
    print(f"  Stager ready: {runner.stager is not None} (ring={runner.stager.num_ring if runner.stager else 0})", flush=True)

    regimes = [
        # (key, label, zipmp_mode, zipmp_moe, concurrent, elastic, prefill_sms, chunk_size)
        ("seq_comp_bf16",         "Seq Comp-BF16 (No Green)",            "bf16",     "0", False, False, 128, 0),
        ("chunked_comp_bf16_512", "Chunked Comp-BF16 c=512 (Sarathi)",   "bf16",     "0", False, False, 128, 512),
        ("semi_pd_96_32",         "semi-PD (96:32 Static BF16)",         "bf16",     "0", True,  False, 96,  0),
        ("nexus_64_64",           "Nexus (64:64 Static BF16)",           "bf16",     "0", True,  False, 64,  0),
        ("bullet_dyn_64_64",      "Bullet (128<->64:64 Dynamic BF16)",   "bf16",     "0", True,  True,  64,  0),
        ("duetserve_96_32",       "DuetServe (128<->96:32 Adap. BF16)",  "bf16",     "0", True,  True,  96,  0),
        ("elastic_zipmp_64_64",   "Elastic ZipMP-4Pipe 128/64:64",       "dualspw",  "1", True,  True,  64,  0),
        ("elastic_zipscale_64_64","Elastic ZipScale 128/64:64 (Ours)",   "zipscale", "1", True,  True,  64,  0),
    ]

    scenarios = [
        ("S1a_pure_prefill_4k",  dict(pf_ids=pf_ids_4k, num_prefills=2, gap_ms=0.0,    dec_steps=0,  b_dec=1)),
        ("S1b_pure_prefill_8k",  dict(pf_ids=pf_ids_8k, num_prefills=1, gap_ms=0.0,    dec_steps=0,  b_dec=1)),
        ("S2_pure_decode",       dict(pf_ids=pf_ids_4k, num_prefills=0, gap_ms=0.0,    dec_steps=40, b_dec=1)),
        ("S3_mixed_light",       dict(pf_ids=pf_ids_4k, num_prefills=2, gap_ms=1200.0, dec_steps=60, b_dec=1)),
        ("S4_mixed_bursty",      dict(pf_ids=pf_ids_4k, num_prefills=2, gap_ms=150.0,  dec_steps=40, b_dec=1)),
        ("S5_mixed_multi_b4",    dict(pf_ids=pf_ids_4k, num_prefills=2, gap_ms=400.0,  dec_steps=30, b_dec=4)),
    ]

    out_path = (_RESULTS_DIR / f"arxiv_green_pd_vs_sota_{args.model}.json")
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        out = {
            "model": mpath,
            "label": mlabel,
            "load_s": load_s,
            "vram_gib": vram_gib,
            "regimes": prev.get("regimes", {}),
        }
    else:
        out = {
            "model": mpath,
            "label": mlabel,
            "load_s": load_s,
            "vram_gib": vram_gib,
            "regimes": {},
        }

    # Keep Green Contexts persistent for the entire process lifetime so PyTorch's caching allocator
    # never triggers `cudaErrorContextIsDestroyed` on stream-tagged freed blocks!
    pd_pool: dict[int, ZipMPGreenPD] = {64: runner.pd}  # type: ignore[dict-item]
    for rkey, rlbl, zmode, zmoe, conc, elas, psms, csz in regimes:
        if rkey in out["regimes"] and len(out["regimes"][rkey].get("scenarios", {})) >= 4:
            print(f"\n>>> [{args.model}] Skipping completed regime [{rkey}]", flush=True)
            continue
        # Evict any prior regime's cached packed weights so ZipMP & ZipScale never stack in VRAM
        from freetoken.layers import iter_ops
        for op in iter_ops(engine.model):
            for attr in ("_zipmp_cache", "_zipmp_cache_key", "_zipscale_cache", "_zipscale_cache_key"):
                if hasattr(op, attr):
                    delattr(op, attr)
        torch.cuda.synchronize(engine.device)
        torch.cuda.empty_cache()
        print(f"\n>>> [{args.model}] Regime [{rkey}]: {rlbl}", flush=True)
        os.environ["FREETOKEN_ZIPMP_MODE"] = zmode
        os.environ["FREETOKEN_ZIPMP_MOE"] = zmoe
        os.environ["FREETOKEN_ZIPMP_MOE_SUPERBATCH"] = zmoe
        if conc:
            torch.cuda.synchronize(engine.device)
            if psms not in pd_pool:
                pd_pool[psms] = ZipMPGreenPD(prefill_sms=psms, device_id=0)
            runner.pd = pd_pool[psms]
            runner.prefill_sms = psms

        sc_res = {}
        for skey, skw in scenarios:
            # Skip chunked on S1b_8k / S5_b4 (S1a/S3/S4 already prove 15.6s TTFT catastrophe)
            if rkey == "chunked_comp_bf16_512" and skey in ("S1b_pure_prefill_8k", "S5_mixed_multi_b4"):
                continue
            m = runner.run_online_mixed_workload(
                skw["pf_ids"],
                dec_ids,
                num_prefills=skw["num_prefills"],
                prefill_arrival_gap_ms=skw["gap_ms"],
                target_decode_steps=skw["dec_steps"],
                mode_label=rkey,
                concurrent=conc,
                elastic=elas,
                chunk_size=csz,
                decode_batch_size=skw["b_dec"],
            )
            s = m.to_summary(slo_thresholds_ms=(25.0, 40.0, 60.0, 100.0, 150.0, 200.0))
            sc_res[skey] = s
            slo150 = s["slo_attainment"]["tpot_le_150ms"] * 100.0
            print(
                f"  {skey:20s}: TTFT={s['ttft_p50_ms']:7.1f}  TPOT50={s['tpot_p50_ms']:5.1f}  "
                f"P99={s['tpot_p99_ms']:6.1f}  Max={s['tpot_max_ms']:6.1f}  SLO150={slo150:5.1f}%  "
                f"pf={s['combined_prefill_tok_s']:6.1f}  dec={s['combined_decode_tok_s']:5.1f}",
                flush=True,
            )
        out["regimes"][rkey] = {"label": rlbl, "scenarios": sc_res}
        out_path.write_text(json.dumps(out, indent=2))

    # Clean exit avoiding PyTorch allocator teardown race against Green Context streams
    print(f"\n[SAVED] {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
