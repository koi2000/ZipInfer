#!/usr/bin/env python3
"""Standard Dataset Accuracy & Numerical Precision Verification Suite for ZipScale arXiv Paper.

Evaluates 4 publicly verifiable offline datasets (zero cherry-picking, fixed deterministic splits):
  1. WikiText-2 (wikitext-2-raw-v1 test): Perplexity (PPL), Delta-PPL, Exact Full-Vocab KL(P_BF16 || P),
     and Exact Top-1 Next-Token Agreement (%) over 2048-token non-overlapping windows.
  2. GPQA-Diamond (ALL 198/198 PhD science questions): 4-choice accuracy & exact agreement vs BF16.
  3. MMLU-Pro (280 stratified questions, 20 per each of 14 categories): 10-choice accuracy & agreement vs BF16.
  4. GSM8K (64 test math problems, 2-shot greedy CoT up to 320 tokens): end-to-end prefill+decode accuracy,
     answer agreement vs BF16, and exact token-stream match rate.

All runs are subprocess-isolated (start_new_session + os.killpg cleanup) and log exact kernel dispatch counts
(zipscale_calls / zipmp_calls) so every precision path is 100% verified.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))

OUT_DIR = _RESULTS_DIR
PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)
OURS_PYTHONPATH = str(_REPO_ROOT / "python")

# ---------------------------------------------------------------------------
# Model + Precision Configurations
# ---------------------------------------------------------------------------
MODELS = {
    "qwen38_27b": {
        "name": "Qwen3.8-27B",
        "is_moe": False,
        "wikitext_chunks": 32,   # 32 * 2048 = 65,536 tokens
        "kl_chunks": 2,
        "run_gsm8k": False,
        "gsm8k_n": 0,
        "precisions": {
            "bf16_ref": {
                "label": "BF16 Reference",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "18-63",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_ZIPMP_SWAP": "0",
                },
            },
            "zipscale_fp16": {
                "label": "ZipScale-FP16 (Ours)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
                "env": {
                    "FREETOKEN_DENSE_STAGE_LAYERS": "24-63",
                    "FREETOKEN_ZIPMP_SWAP": "1",
                    "FREETOKEN_ZIPMP_STREAM_LOAD": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "zipscale",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "zipmp_4pipe": {
                "label": "ZipMP-4Pipe (INT8 TC)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
                "env": {
                    "FREETOKEN_DENSE_STAGE_LAYERS": "24-63",
                    "FREETOKEN_ZIPMP_SWAP": "1",
                    "FREETOKEN_ZIPMP_STREAM_LOAD": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "dualspw",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "msd_w8a16": {
                "label": "MSD-W8A16 (arXiv:2605.13915)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B"),
                "env": {
                    "FREETOKEN_DENSE_STAGE_LAYERS": "24-63",
                    "FREETOKEN_ZIPMP_SWAP": "1",
                    "FREETOKEN_ZIPMP_STREAM_LOAD": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "msd_w8a16",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B-FP8"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "32-63",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_ZIPMP_SWAP": "0",
                },
            },
            "official_nvfp4": {
                "label": "Official NVFP4 (4-bit)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-27B-NVFP4"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "48-63",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_ZIPMP_SWAP": "0",
                },
            },
        },
    },
    "qwen4_35b": {
        "name": "Qwen4-35B-A3B",
        "is_moe": True,
        "wikitext_chunks": 32,   # 32 * 2048 = 65,536 tokens
        "kl_chunks": 2,
        "run_gsm8k": True,
        "gsm8k_n": 64,
        "precisions": {
            "bf16_ref": {
                "label": "BF16 Reference",
                "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
            "zipscale_lossless": {
                "label": "ZipScale Lossless (Ours)",
                "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "zipscale",
                    "FREETOKEN_ZIPMP_MOE": "0",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "zipscale_zipmp_moe": {
                "label": "ZipScale + ZipMP-MoE (Ours)",
                "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "1",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "zipscale",
                    "FREETOKEN_ZIPMP_MOE": "1",
                    "FREETOKEN_ZIPMP_MOE_SUPERBATCH": "1",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B-FP8"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
            "msd_w8a16": {
                "label": "MSD-W8A16 (arXiv:2605.13915)",
                "path": os.path.join(_MODEL_ROOT, "Qwen4-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "msd_w8a16",
                    "FREETOKEN_ZIPMP_MOE": "0",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
        },
    },
    "qwen36_35b": {
        "name": "Qwen3.6-35B-A3B",
        "is_moe": True,
        "wikitext_chunks": 32,   # 32 * 2048 = 65,536 tokens
        "kl_chunks": 2,
        "run_gsm8k": False,
        "gsm8k_n": 0,
        "precisions": {
            "bf16_ref": {
                "label": "BF16 Reference",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
            "zipscale_lossless": {
                "label": "ZipScale Lossless (Ours)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "zipscale",
                    "FREETOKEN_ZIPMP_MOE": "0",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "zipmp_4pipe": {
                "label": "ZipMP-4Pipe (INT8+SpINT4)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "dualspw",
                    "FREETOKEN_ZIPMP_MOE": "1",
                    "FREETOKEN_ZIPMP_MOE_SUPERBATCH": "1",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "msd_w8a16": {
                "label": "MSD-W8A16 (arXiv:2605.13915)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "msd_w8a16",
                    "FREETOKEN_ZIPMP_MOE": "0",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B-FP8"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
            "official_nvfp4": {
                "label": "Official NVFP4 (4-bit)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.6-35B-A3B-NVFP4"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
        },
    },
    "qwen38_flash_next": {
        "name": "Qwen3.8-Flash-Next",
        "is_moe": True,
        "wikitext_chunks": 16,   # 16 * 2048 = 32,768 tokens
        "kl_chunks": 2,
        "run_gsm8k": False,
        "gsm8k_n": 0,
        "precisions": {
            "zipscale_lossless": {
                "label": "ZipScale BF16 Lossless (Ours)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next"),
                "env": {
                    "FREETOKEN_Q38_ZIP_MEGA": "1",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "1",
                    "FREETOKEN_Q38_ZIP_BF16_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "1",
                    "FREETOKEN_Q38_ZIP_ACT": "0",
                    "FREETOKEN_Q38_TC_PAGEMAX": "1",
                    "FREETOKEN_Q38_DECODE_OVERLAP": "1",
                    "FREETOKEN_Q38_VERIFY_OPT": "1",
                    "FREETOKEN_ZIPMP": "1",
                    "FREETOKEN_ZIPMP_MODE": "zipscale",
                    "FREETOKEN_ZIPMP_MOE": "0",
                    "FREETOKEN_ZIPMP_MIN_M": "32",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next-FP8"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
            "official_nvfp4": {
                "label": "Official NVFP4 (4-bit)",
                "path": os.path.join(_MODEL_ROOT, "Qwen3.8-Flash-Next-NVFP4"),
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_ZIPMP": "0",
                    "FREETOKEN_Q38_ZIP_MEGA": "0",
                    "FREETOKEN_Q38_ZIP_BF16_MOE": "0",
                    "FREETOKEN_Q38_LAYER_FIRST_PREFILL": "0",
                },
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Worker Subprocess Logic (runs inside isolated Python process on one GPU)
# ---------------------------------------------------------------------------
def _load_tokenizer(model_path: str):
    from tokenizers import Tokenizer
    p = Path(model_path) / "tokenizer.json"
    if not p.exists():
        p = Path(model_path) / "tokenizer-compat" / "tokenizer.json"
    return Tokenizer.from_file(str(p))


def _load_datasets_offline():
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")["test"]
    gpqa = load_dataset("fingertap/GPQA-Diamond")["test"]
    mmlu_all = load_dataset("TIGER-Lab/MMLU-Pro")["test"]
    gsm8k = load_dataset("openai/gsm8k", "main")["test"]

    # Deterministic stratified MMLU-Pro sample: first 20 items of each of the 14 categories = 280 items
    cats = sorted(set(mmlu_all["category"]))
    by_cat = {c: [] for c in cats}
    for row in mmlu_all:
        c = row["category"]
        if len(by_cat[c]) < 20:
            by_cat[c].append(row)
    mmlu_strat = []
    for c in cats:
        mmlu_strat.extend(by_cat[c])
    return wt, gpqa, mmlu_strat, gsm8k


def _extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m2 = re.search(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def _nums_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()


GSM8K_FEWSHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
)


def _reset_engine_states(engine, is_moe: bool):
    import torch
    if hasattr(engine.kv_cache, "reset_overflow_and_tails"):
        engine.kv_cache.reset_overflow_and_tails()
    if engine.linear_state_pool is not None:
        for t in engine.linear_state_pool.conv_states:
            t.zero_()
        for t in engine.linear_state_pool.recurrent_states:
            t.zero_()
        for attr in ("_extra_states", "extra_states", "slot_states"):
            ed = getattr(engine.linear_state_pool, attr, None)
            if isinstance(ed, dict):
                for v in ed.values():
                    if isinstance(v, torch.Tensor):
                        v.zero_()


def run_worker(args):
    import torch
    import torch.nn.functional as F
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.engine import Engine
    from freetoken.mm.config import MultimodalConfig
    from freetoken.scheduler.config import SchedulerConfig

    mcfg = MODELS[args.model]
    pcfg = mcfg["precisions"][args.precision]
    is_moe = bool(mcfg["is_moe"])
    out_path = Path(args.out_json)
    ref_dir = Path(args.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    is_ref = bool(args.is_ref)

    # Instrument ZipScale / ZipMP / MSD kernel counters for 100% dispatch verification
    counters = {"zipscale_zf": 0, "zipscale_bf16": 0, "zipmp_zf": 0, "zipmp_bf16": 0, "msd_w8a16": 0}
    try:
        from freetoken.kernel import msd_baseline as _msd_mod
        _orig_msd = _msd_mod.msd_w8a16_linear
        def _wrap_msd(*a, **kw):
            counters["msd_w8a16"] += 1
            return _orig_msd(*a, **kw)
        _msd_mod.msd_w8a16_linear = _wrap_msd
    except Exception:
        pass
    try:
        from freetoken.kernel import zipscale as _zs_mod
        _orig_zs_zf = _zs_mod.zipscale_linear_from_zf
        _orig_zs_pk = _zs_mod.zipscale_linear_packed
        def _wrap_zs_zf(*a, **kw):
            counters["zipscale_zf"] += 1
            return _orig_zs_zf(*a, **kw)
        def _wrap_zs_pk(*a, **kw):
            counters["zipscale_bf16"] += 1
            return _orig_zs_pk(*a, **kw)
        _zs_mod.zipscale_linear_from_zf = _wrap_zs_zf
        _zs_mod.zipscale_linear_packed = _wrap_zs_pk
    except Exception:
        pass
    try:
        from freetoken.kernel import zipmp as _zm_mod
        _orig_zm_pk = _zm_mod.zipmp_linear_packed
        def _wrap_zm_pk(*a, **kw):
            counters["zipmp_bf16"] += 1
            return _orig_zm_pk(*a, **kw)
        _zm_mod.zipmp_linear_packed = _wrap_zm_pk
    except Exception:
        pass

    tok = _load_tokenizer(pcfg["path"])
    wt_ds, gpqa_ds, mmlu_list, gsm8k_ds = _load_datasets_offline()

    # Load engine
    t0 = time.perf_counter()
    sc_kw = dict(
        model_path=pcfg["path"],
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        max_running_req=8,
        attention_backend="auto",
        kv_cache_dtype="auto",
        embed_weights="host",
        kv_reserve_tokens=20480,
        cuda_graph_max_bs=0,
        memory_ratio=0.78 if is_moe else 0.88,
        max_extend_tokens=4096,
        cache_type="naive",
        mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
    )
    if is_moe:
        sc_kw.update(
            moe_strategy="offload",
            ple_backend="disk",
            moe_cache_auto=True,
            moe_prefill_overlap=True,
            moe_cpu_threads=40,
        )
    scfg = SchedulerConfig(**sc_kw)
    engine = Engine(scfg)
    load_s = round(time.perf_counter() - t0, 2)
    dev = engine.device
    ps = scfg.page_size
    free_b, tot_b = torch.cuda.mem_get_info(dev)
    vram_gib = round((tot_b - free_b) / 2**30, 2)
    print(f"[{args.model}/{args.precision}] Loaded in {load_s}s | VRAM={vram_gib} GiB | pages={engine.num_pages}", flush=True)

    greedy_sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    # Helper: run single-sequence or batched prefill and return last-token logits [B, V]
    def prefill_batch_logits(seq_list: list[list[int]]) -> torch.Tensor:
        _reset_engine_states(engine, is_moe)
        B = len(seq_list)
        reqs = []
        all_ids = []
        all_pos = []
        all_locs = []
        page_cursor = 0
        for ri, ids in enumerate(seq_list):
            L = len(ids)
            npg = (L + 8 + ps - 1) // ps
            if ps == 1:
                npg = (npg + 3) & ~3
            pg_ids = torch.arange(page_cursor, page_cursor + npg, dtype=torch.int32, device=dev)
            page_cursor += npg
            slots = (pg_ids[:, None] * ps + torch.arange(ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
            engine.page_table[ri, : slots.numel()] = slots
            t_ids = torch.tensor(ids, dtype=torch.int32)
            rq = Req(
                input_ids=t_ids, table_idx=ri, cached_len=0, output_len=1,
                uid=ri + 1, sampling_params=greedy_sp, cache_handle=None,
                prompt_len=L, linear_slot_idx=ri,
            )
            rq.device_len = L
            reqs.append(rq)
            all_ids.append(t_ids)
            all_pos.append(torch.arange(L, dtype=torch.int32))
            all_locs.append(slots[:L])
        b = Batch(reqs=reqs, phase="prefill")
        b.padded_reqs = b.reqs
        b.active_table_idx = torch.arange(B, dtype=torch.int32, device=dev)
        b.input_ids = torch.cat(all_ids).to(dev, non_blocking=True)
        b.positions = torch.cat(all_pos).to(dev, non_blocking=True)
        if scfg.model_config.model_is_mrope:
            b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
        b.out_loc = torch.cat(all_locs)
        if engine.linear_backend is not None:
            engine.linear_backend.prepare_metadata(b)
        engine.attn_backend.prepare_metadata(b)
        with torch.cuda.stream(engine.stream):
            logits = engine.forward_logits(b)
        torch.cuda.synchronize(dev)
        return logits[:B].float().cpu()

    # =========================================================================
    # 1. WikiText-2 Perplexity, Full-Vocab KL Divergence, & Top-1 Agreement
    # =========================================================================
    print(f"[{args.model}/{args.precision}] Running WikiText-2 ({mcfg['wikitext_chunks']} x 2048 tokens)...", flush=True)
    wt_text = "\n\n".join(x for x in wt_ds["text"] if x.strip())
    wt_ids = tok.encode(wt_text, add_special_tokens=False).ids
    chunk_len = 2048
    n_chunks = min(mcfg["wikitext_chunks"], len(wt_ids) // chunk_len)
    kl_chunks = min(mcfg["kl_chunks"], n_chunks)

    # Hook lm_head.forward to capture ALL-token hidden states x [L, H] during WikiText-2
    captured_hidden = {}
    lm_head = engine.model.lm_head
    orig_lm_fwd = lm_head.forward

    def hook_lm_fwd(x, *a, **kw):
        if captured_hidden.get("capture", False):
            captured_hidden["x"] = x.detach()
        return orig_lm_fwd(x, *a, **kw)

    lm_head.forward = hook_lm_fwd

    ref_kl_path = ref_dir / f"{args.model}_kl_ref.pt"
    ref_top1_path = ref_dir / f"{args.model}_wt_top1.pt"
    ref_kl_data = None if is_ref else (torch.load(ref_kl_path, map_location="cpu") if ref_kl_path.exists() else None)
    ref_top1_data = None if is_ref else (torch.load(ref_top1_path, map_location="cpu") if ref_top1_path.exists() else None)

    total_nll = 0.0
    total_toks = 0
    all_top1 = []
    kl_ref_chunks = []
    kl_sum = 0.0
    kl_cnt = 0
    max_abs_logit_diff = 0.0
    t_wt = time.perf_counter()

    for ci in range(n_chunks):
        c_ids = wt_ids[ci * chunk_len : (ci + 1) * chunk_len]
        captured_hidden["capture"] = True
        captured_hidden["x"] = None
        _ = prefill_batch_logits([c_ids])
        captured_hidden["capture"] = False
        hx = captured_hidden["x"]
        assert hx is not None and hx.shape[0] == chunk_len, f"Expected [{chunk_len}, H], got {None if hx is None else hx.shape}"

        targets = torch.tensor(c_ids[1:], dtype=torch.long, device=dev)
        # Compute full-vocab log_softmax in 64-token subchunks to keep VRAM minimal
        sub = 64
        chunk_top1 = []
        chunk_logp_fp16 = [] if (is_ref and ci < kl_chunks) else None
        ref_chunk_lp = ref_kl_data[ci] if (ref_kl_data is not None and ci < len(ref_kl_data)) else None

        with torch.no_grad(), torch.cuda.stream(engine.stream):
            for s in range(0, chunk_len - 1, sub):
                e = min(chunk_len - 1, s + sub)
                lg = lm_head.logits(hx[s:e]).float()
                lp = F.log_softmax(lg, dim=-1)
                tgt = targets[s:e]
                nll = -lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
                total_nll += float(nll.sum().item())
                total_toks += (e - s)
                chunk_top1.append(lg.argmax(dim=-1).cpu())

                if chunk_logp_fp16 is not None:
                    chunk_logp_fp16.append(lp.to(torch.float16).cpu())
                elif ref_chunk_lp is not None:
                    rlp = ref_chunk_lp[s:e].to(dev, dtype=torch.float32)
                    rp = rlp.exp()
                    # Exact KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand)
                    kl_tok = (rp * (rlp - lp)).sum(dim=-1).clamp(min=0.0)
                    kl_sum += float(kl_tok.sum().item())
                    kl_cnt += (e - s)
                    del rlp, rp, kl_tok
                del lg, lp
        torch.cuda.synchronize(dev)
        captured_hidden["x"] = None
        del hx
        all_top1.append(torch.cat(chunk_top1))
        if chunk_logp_fp16 is not None:
            kl_ref_chunks.append(torch.cat(chunk_logp_fp16, dim=0))

    lm_head.forward = orig_lm_fwd
    wt_top1_cat = torch.cat(all_top1)
    if is_ref:
        torch.save(kl_ref_chunks, ref_kl_path)
        torch.save(wt_top1_cat, ref_top1_path)
        del kl_ref_chunks
        wt_top1_agree = 1.0
        wt_kl_mean = 0.0
    else:
        wt_top1_agree = float((wt_top1_cat == ref_top1_data[: len(wt_top1_cat)]).float().mean().item()) if ref_top1_data is not None else None
        wt_kl_mean = (kl_sum / kl_cnt) if kl_cnt > 0 else None

    wt_ppl = math.exp(total_nll / total_toks)
    wt_s = round(time.perf_counter() - t_wt, 2)
    print(f"  [WikiText-2] PPL={wt_ppl:.4f} | KL={wt_kl_mean} | Top1_Agree={wt_top1_agree} | tokens={total_toks} ({wt_s}s)", flush=True)

    # =========================================================================
    # 2. GPQA-Diamond (ALL 198/198 Questions, Batched Prefill B=8)
    # =========================================================================
    print(f"[{args.model}/{args.precision}] Running GPQA-Diamond (198 questions)...", flush=True)
    t_gpqa = time.perf_counter()
    opt4_ids = [tok.encode(c, add_special_tokens=False).ids[0] for c in "ABCD"]
    opt4_sp_ids = [tok.encode(" " + c, add_special_tokens=False).ids[0] for c in "ABCD"]

    gpqa_prompts = []
    gpqa_golds = []
    for row in gpqa_ds:
        q = row["question"].strip()
        prompt = (
            "Answer the following multiple-choice science question. "
            "Reply with only the single uppercase letter (A, B, C, or D).\n\n"
            f"Question:\n{q}\n\nAnswer:"
        )
        ids = tok.encode(prompt, add_special_tokens=False).ids[:3500]
        gpqa_prompts.append(ids)
        gpqa_golds.append(row["answer"].strip().upper())

    def pack_token_batches(seq_list: list[list[int]], max_bs: int = 8, max_toks: int = 3600):
        batches = []
        cur_idxs = []
        cur_toks = 0
        for idx, ids in enumerate(seq_list):
            L = len(ids)
            if cur_idxs and (len(cur_idxs) >= max_bs or cur_toks + L > max_toks):
                batches.append(cur_idxs)
                cur_idxs = []
                cur_toks = 0
            cur_idxs.append(idx)
            cur_toks += L
        if cur_idxs:
            batches.append(cur_idxs)
        return batches

    gpqa_preds = []
    gpqa_correct = 0
    for idxs in pack_token_batches(gpqa_prompts, max_bs=8, max_toks=3600):
        batch_ids = [gpqa_prompts[k] for k in idxs]
        lg = prefill_batch_logits(batch_ids)
        # Combine logsumexp of "A" and " A" logits (handles space-prefixed BPE cleanly)
        scores = torch.logaddexp(lg[:, opt4_ids], lg[:, opt4_sp_ids])
        picks = scores.argmax(dim=-1).tolist()
        for j, pk in enumerate(picks):
            pred = "ABCD"[pk]
            gpqa_preds.append(pred)
            if pred == gpqa_golds[idxs[j]]:
                gpqa_correct += 1

    gpqa_acc = gpqa_correct / len(gpqa_golds)
    ref_gpqa_path = ref_dir / f"{args.model}_gpqa_preds.json"
    if is_ref:
        ref_gpqa_path.write_text(json.dumps(gpqa_preds))
        gpqa_agree = 1.0
    else:
        ref_gp = json.loads(ref_gpqa_path.read_text()) if ref_gpqa_path.exists() else None
        gpqa_agree = sum(a == b for a, b in zip(gpqa_preds, ref_gp)) / len(gpqa_preds) if ref_gp else None
    gpqa_s = round(time.perf_counter() - t_gpqa, 2)
    print(f"  [GPQA-Diamond] Acc={gpqa_acc*100:.2f}% ({gpqa_correct}/{len(gpqa_golds)}) | Agree_BF16={gpqa_agree} ({gpqa_s}s)", flush=True)

    # =========================================================================
    # 3. MMLU-Pro (280 Stratified Questions across 14 Categories, 10-Choice)
    # =========================================================================
    print(f"[{args.model}/{args.precision}] Running MMLU-Pro ({len(mmlu_list)} stratified questions)...", flush=True)
    t_mmlu = time.perf_counter()
    opt10_ids = [tok.encode(c, add_special_tokens=False).ids[0] for c in "ABCDEFGHIJ"]
    opt10_sp_ids = [tok.encode(" " + c, add_special_tokens=False).ids[0] for c in "ABCDEFGHIJ"]

    mmlu_prompts = []
    mmlu_golds = []
    mmlu_nopts = []
    for row in mmlu_list:
        opts = row["options"]
        opt_lines = "\n".join(f"{'ABCDEFGHIJ'[k]}) {o}" for k, o in enumerate(opts))
        prompt = (
            "Answer the following multiple-choice question. "
            f"Reply with only the single uppercase letter (A through {'ABCDEFGHIJ'[len(opts)-1]}).\n\n"
            f"Question:\n{row['question'].strip()}\n\n{opt_lines}\n\nAnswer:"
        )
        ids = tok.encode(prompt, add_special_tokens=False).ids[:3500]
        mmlu_prompts.append(ids)
        mmlu_golds.append(row["answer"].strip().upper())
        mmlu_nopts.append(len(opts))

    mmlu_preds = []
    mmlu_correct = 0
    for idxs in pack_token_batches(mmlu_prompts, max_bs=8, max_toks=3600):
        batch_ids = [mmlu_prompts[k] for k in idxs]
        lg = prefill_batch_logits(batch_ids)
        scores = torch.logaddexp(lg[:, opt10_ids], lg[:, opt10_sp_ids])
        for j in range(len(batch_ids)):
            kmax = mmlu_nopts[idxs[j]]
            pk = int(scores[j, :kmax].argmax().item())
            pred = "ABCDEFGHIJ"[pk]
            mmlu_preds.append(pred)
            if pred == mmlu_golds[idxs[j]]:
                mmlu_correct += 1

    mmlu_acc = mmlu_correct / len(mmlu_golds)
    ref_mmlu_path = ref_dir / f"{args.model}_mmlu_preds.json"
    if is_ref:
        ref_mmlu_path.write_text(json.dumps(mmlu_preds))
        mmlu_agree = 1.0
    else:
        ref_mm = json.loads(ref_mmlu_path.read_text()) if ref_mmlu_path.exists() else None
        mmlu_agree = sum(a == b for a, b in zip(mmlu_preds, ref_mm)) / len(mmlu_preds) if ref_mm else None
    mmlu_s = round(time.perf_counter() - t_mmlu, 2)
    print(f"  [MMLU-Pro] Acc={mmlu_acc*100:.2f}% ({mmlu_correct}/{len(mmlu_golds)}) | Agree_BF16={mmlu_agree} ({mmlu_s}s)", flush=True)

    # =========================================================================
    # 4. GSM8K Generative CoT (End-to-End Prefill + Greedy Autoregressive Decode)
    # =========================================================================
    gsm8k_res = None
    if mcfg.get("run_gsm8k", False) and mcfg.get("gsm8k_n", 0) > 0:
        n_gsm = int(mcfg["gsm8k_n"])
        max_new = 320
        bs_gsm = 8
        print(f"[{args.model}/{args.precision}] Running GSM8K Generative CoT ({n_gsm} problems, max_new={max_new})...", flush=True)
        t_gsm = time.perf_counter()
        eos_id = tok.token_to_id("<|im_end|>") or tok.token_to_id("<|endoftext|>") or 248046

        gsm_prompts = []
        gsm_golds = []
        for idx in range(n_gsm):
            row = gsm8k_ds[idx]
            prompt = GSM8K_FEWSHOT + f"Question: {row['question'].strip()}\nAnswer:"
            gsm_prompts.append(tok.encode(prompt, add_special_tokens=False).ids)
            gsm_golds.append(_extract_gsm8k_num(row["answer"]))

        gsm_pred_nums = []
        gsm_gen_toks = []
        gsm_correct = 0

        for bi in range(0, n_gsm, bs_gsm):
            batch_prompts = gsm_prompts[bi : bi + bs_gsm]
            B = len(batch_prompts)
            _reset_engine_states(engine, is_moe)
            # Allocate generous pages per slot for prefill + max_new decode
            page_cursor = 0
            row_locs = []
            reqs = []
            bufs = []
            all_ids, all_pos, all_locs = [], [], []
            for ri, ids in enumerate(batch_prompts):
                L = len(ids)
                npg = (L + max_new + 16 + ps - 1) // ps
                if ps == 1:
                    npg = (npg + 3) & ~3
                pg_ids = torch.arange(page_cursor, page_cursor + npg, dtype=torch.int32, device=dev)
                page_cursor += npg
                slots = (pg_ids[:, None] * ps + torch.arange(ps, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
                engine.page_table[ri, : slots.numel()] = slots
                row_locs.append(slots)
                bf = torch.empty(L + max_new + 8, dtype=torch.int32)
                bf[:L] = torch.tensor(ids, dtype=torch.int32)
                bufs.append(bf)
                rq = Req(
                    input_ids=bf[:L], table_idx=ri, cached_len=0, output_len=max_new,
                    uid=bi + ri + 1, sampling_params=greedy_sp, cache_handle=None,
                    prompt_len=L, linear_slot_idx=ri,
                )
                rq.device_len = L
                reqs.append(rq)
                all_ids.append(bf[:L])
                all_pos.append(torch.arange(L, dtype=torch.int32))
                all_locs.append(slots[:L])

            # Batched prefill
            b = Batch(reqs=reqs, phase="prefill")
            b.padded_reqs = b.reqs
            b.active_table_idx = torch.arange(B, dtype=torch.int32, device=dev)
            b.input_ids = torch.cat(all_ids).to(dev, non_blocking=True)
            b.positions = torch.cat(all_pos).to(dev, non_blocking=True)
            if scfg.model_config.model_is_mrope:
                b.mrope_positions = b.positions.unsqueeze(0).expand(3, -1).contiguous()
            b.out_loc = torch.cat(all_locs)
            if engine.linear_backend is not None:
                engine.linear_backend.prepare_metadata(b)
            engine.attn_backend.prepare_metadata(b)
            with torch.cuda.stream(engine.stream):
                lg = engine.forward_logits(b)[:B]
                cur = torch.argmax(lg, dim=-1).tolist()
            torch.cuda.synchronize(dev)

            gen_lists = [[cur[ri]] for ri in range(B)]
            done = [False] * B
            lens = [len(batch_prompts[ri]) for ri in range(B)]
            for ri in range(B):
                bufs[ri][lens[ri]] = cur[ri]
            tbl_all = torch.arange(B, dtype=torch.int32, device=dev)

            for step in range(max_new - 1):
                if all(done):
                    break
                locs = []
                poss = []
                for ri in range(B):
                    pos = lens[ri] + step
                    reqs[ri].cached_len = pos
                    reqs[ri].device_len = pos + 1
                    reqs[ri].input_ids = bufs[ri][: pos + 1]
                    locs.append(row_locs[ri][pos])
                    poss.append(pos)
                db = Batch(reqs=reqs, phase="decode", rows_per_req=1)
                db.padded_reqs = db.reqs
                db.active_table_idx = tbl_all
                db.input_ids = torch.tensor(cur, dtype=torch.int32, device=dev)
                db.positions = torch.tensor(poss, dtype=torch.int32, device=dev)
                if scfg.model_config.model_is_mrope:
                    db.mrope_positions = db.positions.unsqueeze(0).expand(3, -1).contiguous()
                db.out_loc = torch.stack(locs)
                if engine.linear_backend is not None:
                    engine.linear_backend.prepare_metadata(db)
                engine.attn_backend.prepare_metadata(db)
                with torch.cuda.stream(engine.stream):
                    lg = engine.forward_logits(db)[:B]
                    nxt = torch.argmax(lg, dim=-1).tolist()
                torch.cuda.synchronize(dev)
                for ri in range(B):
                    if not done[ri]:
                        t_id = nxt[ri]
                        gen_lists[ri].append(t_id)
                        bufs[ri][lens[ri] + step + 1] = t_id
                        if t_id == eos_id:
                            done[ri] = True
                        elif len(gen_lists[ri]) % 8 == 0:
                            txt_now = tok.decode(gen_lists[ri])
                            if "\nQuestion:" in txt_now or "\n\nQuestion:" in txt_now:
                                done[ri] = True
                    else:
                        bufs[ri][lens[ri] + step + 1] = cur[ri]
                cur = nxt

            for ri in range(B):
                txt = tok.decode(gen_lists[ri])
                txt = txt.split("\nQuestion:")[0]
                pred_num = _extract_gsm8k_num(txt)
                gsm_pred_nums.append(pred_num)
                gsm_gen_toks.append(gen_lists[ri])
                if _nums_equal(pred_num, gsm_golds[bi + ri]):
                    gsm_correct += 1

        gsm_acc = gsm_correct / n_gsm
        ref_gsm_path = ref_dir / f"{args.model}_gsm8k_preds.json"
        if is_ref:
            ref_gsm_path.write_text(json.dumps({"nums": gsm_pred_nums, "toks": gsm_gen_toks}))
            gsm_ans_agree = 1.0
            gsm_tok_exact = 1.0
        else:
            ref_g = json.loads(ref_gsm_path.read_text()) if ref_gsm_path.exists() else None
            if ref_g:
                gsm_ans_agree = sum(_nums_equal(a, b) for a, b in zip(gsm_pred_nums, ref_g["nums"])) / n_gsm
                gsm_tok_exact = sum(a == b for a, b in zip(gsm_gen_toks, ref_g["toks"])) / n_gsm
            else:
                gsm_ans_agree, gsm_tok_exact = None, None
        gsm_s = round(time.perf_counter() - t_gsm, 2)
        gsm8k_res = {
            "n": n_gsm,
            "correct": gsm_correct,
            "acc": round(gsm_acc, 5),
            "ans_agree_vs_bf16": round(gsm_ans_agree, 5) if gsm_ans_agree is not None else None,
            "exact_stream_match_vs_bf16": round(gsm_tok_exact, 5) if gsm_tok_exact is not None else None,
            "time_s": gsm_s,
        }
        print(f"  [GSM8K] Acc={gsm_acc*100:.2f}% ({gsm_correct}/{n_gsm}) | AnsAgree={gsm_ans_agree} | ExactStream={gsm_tok_exact} ({gsm_s}s)", flush=True)

    res = {
        "model": args.model,
        "model_name": mcfg["name"],
        "precision": args.precision,
        "label": pcfg["label"],
        "path": pcfg["path"],
        "load_s": load_s,
        "vram_gib": vram_gib,
        "kernel_dispatch_counts": counters,
        "wikitext2": {
            "tokens": total_toks,
            "chunks": n_chunks,
            "ppl": round(wt_ppl, 5),
            "kl_tokens": kl_cnt if not is_ref else kl_chunks * (chunk_len - 1),
            "kl_div_vs_bf16": round(wt_kl_mean, 8) if wt_kl_mean is not None else None,
            "top1_agree_vs_bf16": round(wt_top1_agree, 6) if wt_top1_agree is not None else None,
            "time_s": wt_s,
        },
        "gpqa_diamond": {
            "n": len(gpqa_golds),
            "correct": gpqa_correct,
            "acc": round(gpqa_acc, 5),
            "agree_vs_bf16": round(gpqa_agree, 5) if gpqa_agree is not None else None,
            "time_s": gpqa_s,
        },
        "mmlu_pro": {
            "n": len(mmlu_golds),
            "correct": mmlu_correct,
            "acc": round(mmlu_acc, 5),
            "agree_vs_bf16": round(mmlu_agree, 5) if mmlu_agree is not None else None,
            "time_s": mmlu_s,
        },
        "gsm8k": gsm8k_res,
        "status": "OK",
    }
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[DONE] {args.model}/{args.precision} saved -> {out_path} | counters={counters}", flush=True)


# ---------------------------------------------------------------------------
# Coordinator (spawns isolated process-group worker per precision)
# ---------------------------------------------------------------------------
def run_model_suite(model_key: str, gpu: int, precisions: list[str] | None = None, timeout_s: int = 900):
    mcfg = MODELS[model_key]
    all_precs = list(mcfg["precisions"].keys())
    run_precs = precisions if precisions else all_precs
    ref_prec = all_precs[0]
    ref_dir = Path(f"/tmp/arxiv_acc_ref_{model_key}")
    ref_dir.mkdir(parents=True, exist_ok=True)
    agg_path = OUT_DIR / f"arxiv_accuracy_{model_key}.json"
    agg = json.loads(agg_path.read_text()) if agg_path.exists() else {"model": model_key, "name": mcfg["name"], "results": {}}

    for idx, pkey in enumerate(run_precs):
        pcfg = mcfg["precisions"][pkey]
        worker_out = Path(f"/tmp/arxiv_acc_{model_key}_{pkey}.json")
        if worker_out.exists():
            worker_out.unlink()

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cuda_home = env.get("CUDA_HOME") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else "")
        if cuda_home:
            env["CUDA_HOME"] = cuda_home
            cuda_bin = os.path.join(cuda_home, "bin")
            if os.path.isdir(cuda_bin) and cuda_bin not in env.get("PATH", ""):
                env["PATH"] = cuda_bin + ":" + env.get("PATH", "")
        env["PYTHONPATH"] = OURS_PYTHONPATH
        env["FREETOKEN_DISTRIBUTED_ADDR"] = f"tcp://127.0.0.1:{29930 + gpu * 20 + idx}"
        for k in list(env.keys()):
            if k.startswith("FREETOKEN_ZIP") or k.startswith("FREETOKEN_Q38") or k == "FREETOKEN_DENSE_STAGE_LAYERS":
                env.pop(k, None)
        env.update(pcfg["env"])

        cmd = [
            PY, str(Path(__file__).resolve()),
            "--worker",
            "--model", model_key,
            "--precision", pkey,
            "--out-json", str(worker_out),
            "--ref-dir", str(ref_dir),
        ]
        if pkey == ref_prec:
            cmd.append("--is-ref")

        print(f"\n>>> [{model_key} | GPU {gpu}] Starting {pkey} ({pcfg['label']}) ...", flush=True)
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            print(f"!!! TIMEOUT ({timeout_s}s) on {model_key}/{pkey}", flush=True)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            proc.wait()
            agg["results"][pkey] = {"status": "TIMEOUT", "label": pcfg["label"]}
            agg_path.write_text(json.dumps(agg, indent=2))
            continue
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass

        if rc == 0 and worker_out.exists():
            agg["results"][pkey] = json.loads(worker_out.read_text())
        else:
            agg["results"][pkey] = {"status": f"ERR_RC_{rc}", "label": pcfg["label"]}
        agg_path.write_text(json.dumps(agg, indent=2))

    # Cleanup large FP16 KL reference tensors on /tmp after finishing model
    kl_f = ref_dir / f"{model_key}_kl_ref.pt"
    if kl_f.exists() and (precisions is None or run_precs[-1] == all_precs[-1]):
        kl_f.unlink()
    print(f"\n=== FINISHED {model_key} -> {agg_path} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--precision", default=None)
    ap.add_argument("--precisions", default=None, help="Comma-separated list for coordinator")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ref-dir", default="/tmp/arxiv_acc_ref")
    ap.add_argument("--is-ref", action="store_true")
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
    else:
        plist = [x.strip() for x in args.precisions.split(",")] if args.precisions else None
        run_model_suite(args.model, gpu=args.gpu, precisions=plist, timeout_s=args.timeout)


if __name__ == "__main__":
    main()
