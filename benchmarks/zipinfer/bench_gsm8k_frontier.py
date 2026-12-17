#!/usr/bin/env python3
"""Reproducible GSM8K Generative CoT (64 test problems, greedy T=0.0) Benchmark for Frontier Models.

Completes the missing GSM8K CoT (64) precision-fidelity rows across:
  - Qwen3.6-35B-A3B (67 GiB MoE): bf16_ref, zipscale_lossless, zipmp_4pipe, msd_w8a16, official_nvfp4
  - Qwen3.8-27B (52 GiB Dense):   bf16_ref, zipscale_fp16, zipmp_4pipe, msd_w8a16, official_fp8, official_nvfp4
  - Qwen3.8-Flash-Next (335.3G):  zipscale_lossless (40T Hybrid, 0 B disk memory), official_fp8

Uses Qwen3.5/3.6/3.8/4 standard 2-shot non-thinking chat template (`<think>\\n\\n</think>\\n`),
deterministic offline `openai/gsm8k` test split [0..63], subprocess isolation per precision,
and logs exact `meta` (`git_head`, `git_dirty`), accuracy, answer agreement vs BF16, and throughput.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "python"))

_MODEL_ROOT = os.environ.get("MODEL_ROOT", str(_REPO_ROOT / "models"))
_RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "results")))
_CACHE_DIR = os.environ.get("FREETOKEN_Q38_ZIP_BF16_CACHE_DIR", os.path.expanduser("~/.cache/freetoken/zf_bf16_cache"))
_PY = os.environ.get("FREETOKEN_PYTHON", sys.executable)

from freetoken.kernel.zipmp import _resolve_cuda_home  # noqa: E402

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "qwen36_35b": {
        "name": "Qwen3.6-35B-A3B",
        "is_moe": True,
        "moe_strategy": "hybrid",
        "cpu_threads": 40,
        "batch_size": 8,
        "precisions": {
            "bf16_ref": {
                "label": "BF16 Reference",
                "path": "Qwen3.6-35B-A3B",
                "env": {"ZIPINFER_MODE": "off"},
            },
            "zipscale_lossless": {
                "label": "ZipInfer (Zero-Env Auto)",
                "path": "Qwen3.6-35B-A3B",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "ZIPINFER_CACHE_DIR": _CACHE_DIR,
                },
            },
            "msd_w8a16": {
                "label": "MSD-W8A16 (arXiv:2605.13915)",
                "path": "Qwen3.6-35B-A3B",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "ZIPINFER_CACHE_DIR": _CACHE_DIR,
                    "FREETOKEN_ZIPMP_MODE": "msd_w8a16",
                    "FREETOKEN_ZIPMP_MOE": "0",
                },
            },
            "official_nvfp4": {
                "label": "Official NVFP4 (4-bit)",
                "path": "Qwen3.6-35B-A3B-NVFP4",
                "env": {"ZIPINFER_MODE": "off"},
            },
        },
    },
    "qwen38_27b": {
        "name": "Qwen3.8-27B",
        "is_moe": False,
        "moe_strategy": "none",
        "cpu_threads": 0,
        "batch_size": 8,
        "precisions": {
            "bf16_ref": {
                "label": "BF16 Reference",
                "path": "Qwen3.8-27B",
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:44",
                },
            },
            "zipscale_fp16": {
                "label": "ZipInfer (Zero-Env Auto)",
                "path": "Qwen3.8-27B",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:40",
                },
            },
            "zipmp_4pipe": {
                "label": "ZipMP-4Pipe",
                "path": "Qwen3.8-27B",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:40",
                    "FREETOKEN_ZIPMP_MODE": "dualspw",
                },
            },
            "msd_w8a16": {
                "label": "MSD-W8A16",
                "path": "Qwen3.8-27B",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:40",
                    "FREETOKEN_ZIPMP_MODE": "msd_w8a16",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": "Qwen3.8-27B-FP8",
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:28",
                },
            },
            "official_nvfp4": {
                "label": "Official NVFP4 (4-bit)",
                "path": "Qwen3.8-27B-NVFP4",
                "env": {
                    "ZIPINFER_MODE": "off",
                    "FREETOKEN_DENSE_STAGE_LAYERS": "last:12",
                },
            },
        },
    },
    "qwen38_flash_next": {
        "name": "Qwen3.8-Flash-Next",
        "is_moe": True,
        "moe_strategy": "hybrid",
        "cpu_threads": 40,
        "batch_size": 8,
        "precisions": {
            "zipscale_lossless": {
                "label": "ZipInfer BF16 (40T Hybrid, 0 B Disk)",
                "path": "Qwen3.8-Flash-Next",
                "env": {
                    "ZIPINFER_MODE": "auto",
                    "ZIPINFER_CACHE_DIR": "memory",
                },
            },
            "official_fp8": {
                "label": "Official FP8 (E4M3)",
                "path": "Qwen3.8-Flash-Next-FP8",
                "env": {"ZIPINFER_MODE": "off"},
            },
        },
    },
}

_WORKER = r'''
import json, os, re, sys, time
from pathlib import Path
import torch

cfg = json.loads(sys.argv[1])
os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset
from tokenizers import Tokenizer
from freetoken.core import Batch, Req, SamplingParams
from freetoken.distributed import DistributedInfo
from freetoken.engine import Engine
from freetoken.engine.config import MultimodalConfig
from freetoken.scheduler.config import SchedulerConfig

def _extract_num(text: str):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m2 = re.search(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None

def _nums_eq(a, b):
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()

def _build_chat_prompt(q_text: str) -> str:
    return (
        "<|im_start|>system\n"
        "Solve each grade-school math word problem concisely step by step, and end your final line with `#### <number>`.<|im_end|>\n"
        "<|im_start|>user\n"
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6.\n#### 6<|im_end|>\n"
        "<|im_start|>user\n"
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5<|im_end|>\n"
        f"<|im_start|>user\n{q_text.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )

def _reset_states(engine):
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

res = {"model": cfg["model_key"], "precision": cfg["precision"], "label": cfg["label"], "status": "INIT"}
try:
    gsm = load_dataset("openai/gsm8k", "main")["test"]
    n_gsm = int(cfg["n"])
    max_new = int(cfg["max_new"])
    bs = int(cfg["batch_size"])
    mpath = cfg["model_path"]
    tok_p = Path(mpath) / "tokenizer.json"
    if not tok_p.exists():
        tok_p = Path(mpath) / "tokenizer-compat" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_p))
    eos_ids = {x for x in (tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")) if x is not None}

    t0 = time.perf_counter()
    if cfg["is_moe"]:
        sc = SchedulerConfig(
            model_path=mpath, tp_info=DistributedInfo(rank=0, size=1), dtype=torch.bfloat16,
            max_running_req=bs, attention_backend="auto", kv_cache_dtype="auto",
            moe_strategy=cfg["moe_strategy"], moe_cpu_threads=int(cfg["cpu_threads"]),
            ple_backend="disk", embed_weights="host", moe_cache_auto=True,
            kv_reserve_tokens=max(16384, bs * 1536), moe_prefill_overlap=True,
            cache_type="naive", memory_ratio=0.85, max_extend_tokens=4096,
            cuda_graph_max_bs=0, mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
        )
    else:
        sc = SchedulerConfig(
            model_path=mpath, tp_info=DistributedInfo(rank=0, size=1), dtype=torch.bfloat16,
            max_running_req=bs, attention_backend="auto", kv_cache_dtype="auto",
            embed_weights="host", kv_reserve_tokens=max(16384, bs * 1536),
            cache_type="naive", memory_ratio=0.85, max_extend_tokens=4096,
            cuda_graph_max_bs=0, mm=MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"})),
        )
    engine = Engine(sc)
    res["load_s"] = round(time.perf_counter() - t0, 2)
    dev = engine.device
    ps = int(sc.page_size)
    greedy_sp = SamplingParams(temperature=0.0, top_k=1, max_tokens=max_new)

    prompts = []
    golds = []
    for i in range(n_gsm):
        row = gsm[i]
        prompts.append(tok.encode(_build_chat_prompt(row["question"]), add_special_tokens=False).ids)
        golds.append(_extract_num(row["answer"]))

    preds = []
    correct = 0
    total_gen_toks = 0
    t_eval = time.perf_counter()
    for bi in range(0, n_gsm, bs):
        bp = prompts[bi : bi + bs]
        B = len(bp)
        _reset_states(engine)
        page_cursor = 0
        row_locs, reqs, bufs = [], [], []
        all_ids, all_pos, all_locs = [], [], []
        for ri, ids in enumerate(bp):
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

        b = Batch(reqs=reqs, phase="prefill")
        b.padded_reqs = b.reqs
        b.active_table_idx = torch.arange(B, dtype=torch.int32, device=dev)
        b.input_ids = torch.cat(all_ids).to(dev, non_blocking=True)
        b.positions = torch.cat(all_pos).to(dev, non_blocking=True)
        if sc.model_config.model_is_mrope:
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
        done = [cur[ri] in eos_ids for ri in range(B)]
        lens = [len(bp[ri]) for ri in range(B)]
        for ri in range(B):
            bufs[ri][lens[ri]] = cur[ri]
        tbl_all = torch.arange(B, dtype=torch.int32, device=dev)

        for step in range(max_new - 1):
            if all(done):
                break
            locs, poss = [], []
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
            if sc.model_config.model_is_mrope:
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
                    if t_id in eos_ids:
                        done[ri] = True
                else:
                    bufs[ri][lens[ri] + step + 1] = cur[ri]
            cur = nxt

        for ri in range(B):
            total_gen_toks += len(gen_lists[ri])
            txt = tok.decode(gen_lists[ri])
            pn = _extract_num(txt)
            preds.append(pn)
            if _nums_eq(pn, golds[bi + ri]):
                correct += 1
        print(f"  [{cfg['model_key']}/{cfg['precision']}] {min(bi+B, n_gsm)}/{n_gsm} correct={correct} ({100.0*correct/min(bi+B,n_gsm):.1f}%)", flush=True)

    dt = time.perf_counter() - t_eval
    res.update({
        "status": "OK",
        "n": n_gsm,
        "correct": correct,
        "acc": round(correct / n_gsm, 5),
        "acc_pct": round(100.0 * correct / n_gsm, 2),
        "elapsed_s": round(dt, 2),
        "agg_tok_s": round(total_gen_toks / max(dt, 1e-3), 2),
        "preds": preds,
    })
except Exception as exc:
    import traceback
    res["status"] = "ERR"
    res["error"] = f"{type(exc).__name__}: {exc}"
    res["traceback"] = traceback.format_exc()[-1000:]
Path(cfg["out_tmp"]).write_text(json.dumps(res, indent=2))
'''


def _git_meta() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(_REPO_ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head": sha, "git_dirty": dirty, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except Exception:
        return {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _nums_eq(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()


def run_precision(model_key: str, prec_key: str, gpu: int, n: int, max_new: int) -> dict[str, Any]:
    mcfg = MODEL_CONFIGS[model_key]
    pcfg = mcfg["precisions"][prec_key]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")
    env["FREETOKEN_TRUST_REMOTE_CODE"] = "0"
    cuda_home = _resolve_cuda_home()
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
        cbin = os.path.join(cuda_home, "bin")
        if cbin not in env.get("PATH", ""):
            env["PATH"] = cbin + ":" + env.get("PATH", "")
    for k in list(env.keys()):
        if k.startswith(("FREETOKEN_ZIPMP", "FREETOKEN_Q38_", "FREETOKEN_Q36_", "FREETOKEN_DENSE_STAGE")):
            env.pop(k, None)
    env.update(pcfg["env"])

    with tempfile.NamedTemporaryFile(prefix="gsm8k_", suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    cfg = {
        "model_key": model_key,
        "precision": prec_key,
        "label": pcfg["label"],
        "model_path": os.path.join(_MODEL_ROOT, pcfg["path"]),
        "is_moe": mcfg["is_moe"],
        "moe_strategy": mcfg["moe_strategy"],
        "cpu_threads": mcfg["cpu_threads"],
        "batch_size": mcfg["batch_size"],
        "n": n,
        "max_new": max_new,
        "out_tmp": tmp_path,
    }
    try:
        subprocess.run([_PY, "-c", _WORKER, json.dumps(cfg)], env=env, timeout=1800)
        data = json.loads(Path(tmp_path).read_text()) if Path(tmp_path).exists() and Path(tmp_path).stat().st_size > 0 else {"status": "NO_OUTPUT"}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return data


def main() -> None:
    p = argparse.ArgumentParser(description="ZipInfer Frontier GSM8K CoT (64) Benchmark")
    p.add_argument("--models", nargs="+", default=list(MODEL_CONFIGS.keys()), choices=list(MODEL_CONFIGS.keys()))
    p.add_argument("--precisions", nargs="+", default=None, help="Optional subset of precision keys")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--max-new", type=int, default=320)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--out", type=Path, default=_RESULTS_DIR / "zipinfer_gsm8k_frontier.json")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_doc: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {"models": {}}
    out_doc["meta"] = _git_meta()

    for mk in args.models:
        mcfg = MODEL_CONFIGS[mk]
        m_out = out_doc["models"].setdefault(mk, {"name": mcfg["name"], "results": {}})
        precs = args.precisions or list(mcfg["precisions"].keys())
        for pk in precs:
            if pk not in mcfg["precisions"]:
                continue
            print(f"\n=== GSM8K ({args.n}) :: {mk} :: {pk} ===", flush=True)
            rec = run_precision(mk, pk, args.gpu, args.n, args.max_new)
            m_out["results"][pk] = rec
            # Compute agreement vs reference row (bf16_ref or zipscale_lossless)
            ref_key = "bf16_ref" if "bf16_ref" in m_out["results"] else "zipscale_lossless"
            ref_preds = m_out["results"].get(ref_key, {}).get("preds")
            if ref_preds and rec.get("preds"):
                agree = sum(_nums_eq(a, b) for a, b in zip(rec["preds"], ref_preds)) / len(ref_preds)
                rec["ans_agree_vs_ref"] = round(agree, 5)
                rec["ans_agree_pct"] = round(100.0 * agree, 2)
            # Strip raw preds list after agreement calculation to keep JSON compact
            out_doc["meta"] = _git_meta()
            args.out.write_text(json.dumps(out_doc, indent=2))
            print(f"[DONE] {mk}/{pk}: status={rec.get('status')} acc={rec.get('acc_pct')}% agree={rec.get('ans_agree_pct')}% ({rec.get('elapsed_s')}s, {rec.get('agg_tok_s')} tok/s)", flush=True)

    print(f"\n[ALL DONE] Saved frontier GSM8K CoT results to {args.out}")


if __name__ == "__main__":
    main()
