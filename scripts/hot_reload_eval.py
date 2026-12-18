#!/usr/bin/env python3
"""ZipInfer RSI Hot-Reload Driver (L0 Real-Weight Sandbox -> L1 Zero-Restart Hot-Reload -> Ledger).

Strictly opt-in developer workflow (`ZIPINFER_DEV_HOTRELOAD=1`, local `0600` Unix socket,
explicit `--gpu <idle_id>` isolation). Never reloads model weights or restarts the engine
when iterating on CUDA/Triton kernels.

Usage:
  # 1. Start a persistent warm dev engine on idle GPU 1 (loads & compresses weights ONCE):
  python scripts/hot_reload_eval.py serve \\
      --model /path/to/Qwen4-35B-A3B --gpu 1 --sock /tmp/zipinfer_dev.sock --dev-graph-bs 1,4

  # 2. Edit a CUDA kernel (e.g., zipcert_kernels.cu) and run the L0 -> L1 verification funnel:
  python scripts/hot_reload_eval.py eval \\
      --target zipcert --gpu 1 --sock /tmp/zipinfer_dev.sock \\
      --hypothesis "128B cache-line coalescing in P0 scan" --memcheck \\
      --ledger /tmp/rsi_ledger.jsonl

  # 3. Inspect or stop the warm dev engine:
  python scripts/hot_reload_eval.py status --sock /tmp/zipinfer_dev.sock
  python scripts/hot_reload_eval.py stop   --sock /tmp/zipinfer_dev.sock
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


# ---------------------------------------------------------------------------
# CUDA Tool Discovery (matches PyTorch CUDA major version)
# ---------------------------------------------------------------------------
def _find_cuda_tool(tool_name: str) -> str | None:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    cands: list[str] = []
    if cuda_home:
        cands.append(os.path.join(cuda_home, "bin", tool_name))
    for p in ("/usr/local/cuda-13/bin", "/usr/local/cuda/bin"):
        cands.append(os.path.join(p, tool_name))
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which(tool_name)


def audit_cuobjdump_resources(so_path: Path) -> dict[str, Any]:
    """Run ``cuobjdump --dump-resource-usage`` on compiled ``.so`` and verify STACK:0, LOCAL:0."""
    tool = _find_cuda_tool("cuobjdump")
    if not tool:
        return {"tool": None, "ok": True, "skipped": True, "max_regs": 0, "max_stack": 0, "max_local": 0, "kernels": []}
    proc = subprocess.run(
        [tool, "--dump-resource-usage", str(so_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return {
            "tool": tool,
            "ok": False,
            "error": proc.stderr[-500:] or proc.stdout[-500:],
            "max_regs": -1,
            "max_stack": -1,
            "max_local": -1,
            "kernels": [],
        }

    kernels: list[dict[str, Any]] = []
    cur_func = None
    for line in proc.stdout.splitlines():
        m_fn = re.search(r"Function\s+([^\s:]+)", line)
        if m_fn:
            cur_func = m_fn.group(1)
            continue
        if "REG:" in line and "STACK:" in line:
            m_reg = re.search(r"REG:(\d+)", line)
            m_stk = re.search(r"STACK:(\d+)", line)
            m_loc = re.search(r"LOCAL:(\d+)", line)
            m_smem = re.search(r"SHARED:(\d+)", line)
            kernels.append(
                {
                    "name": cur_func or "unknown",
                    "regs": int(m_reg.group(1)) if m_reg else 0,
                    "stack": int(m_stk.group(1)) if m_stk else 0,
                    "local": int(m_loc.group(1)) if m_loc else 0,
                    "shared": int(m_smem.group(1)) if m_smem else 0,
                }
            )
    max_regs = max((k["regs"] for k in kernels), default=0)
    max_stack = max((k["stack"] for k in kernels), default=0)
    max_local = max((k["local"] for k in kernels), default=0)
    spilling = [k for k in kernels if k["stack"] > 0 or k["local"] > 0]
    return {
        "tool": tool,
        "ok": len(spilling) == 0,
        "num_kernels": len(kernels),
        "max_regs": max_regs,
        "max_stack": max_stack,
        "max_local": max_local,
        "spilling_kernels": spilling[:5],
    }


# ---------------------------------------------------------------------------
# L0 Isolated Single-Layer Real-Weight Sandbox Subprocess
# ---------------------------------------------------------------------------
_L0_SANDBOX_SCRIPT = r'''
import json, math, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

cfg = json.loads(sys.argv[1])
target = cfg["target"]
model_path = cfg.get("model_path") or ""
memcheck_mode = bool(cfg.get("memcheck_mode", False))
prebuilt_so = cfg.get("prebuilt_so_path")
prebuilt_mod = cfg.get("module_name")

from freetoken.dev_hotreload import (
    compile_versioned_cuda_ext,
    load_prebuilt_so,
    resolve_cuda_target,
)

spec = resolve_cuda_target(target)
if prebuilt_so and prebuilt_mod:
    ext, load_s = load_prebuilt_so(prebuilt_mod, prebuilt_so)
    mod_name, so_path, compile_s = prebuilt_mod, Path(prebuilt_so), 0.0
else:
    ext, mod_name, so_path, compile_s = compile_versioned_cuda_ext(
        spec.key, rev=cfg.get("rev"), device=0
    )

dev = torch.device("cuda:0")
free_b, _ = torch.cuda.mem_get_info(dev)
free_gib = free_b / (2**30)


def _read_model_cfg(mpath: str) -> dict:
    if not mpath:
        return {}
    cp = Path(mpath) / "config.json"
    if not cp.is_file():
        return {}
    raw = json.loads(cp.read_text(encoding="utf-8"))
    return raw.get("text_config", raw) if isinstance(raw.get("text_config"), dict) else raw


def _load_real_weight(mpath: str, candidate_keys: list[str], max_rows: int = 0) -> tuple[torch.Tensor | None, str]:
    if not mpath or not Path(mpath).is_dir():
        return None, ""
    import safetensors

    idx_p = Path(mpath) / "model.safetensors.index.json"
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        for pat in candidate_keys:
            for k, shard in wmap.items():
                if k == pat or k.endswith(pat):
                    with safetensors.safe_open(str(Path(mpath) / shard), framework="pt", device="cpu") as f:
                        if max_rows > 0:
                            sl = f.get_slice(k)
                            shp = sl.get_shape()
                            r = min(max_rows, int(shp[0]))
                            t = sl[:r, :].to(dtype=torch.bfloat16, device=dev).contiguous()
                        else:
                            t = f.get_tensor(k).to(dtype=torch.bfloat16, device=dev).contiguous()
                        return t, k
    else:
        for sf in sorted(Path(mpath).glob("*.safetensors")):
            with safetensors.safe_open(str(sf), framework="pt", device="cpu") as f:
                ks = set(f.keys())
                for pat in candidate_keys:
                    for k in ks:
                        if k == pat or k.endswith(pat):
                            if max_rows > 0:
                                sl = f.get_slice(k)
                                shp = sl.get_shape()
                                r = min(max_rows, int(shp[0]))
                                t = sl[:r, :].to(dtype=torch.bfloat16, device=dev).contiguous()
                            else:
                                t = f.get_tensor(k).to(dtype=torch.bfloat16, device=dev).contiguous()
                            return t, k
    return None, ""


def _bench_ms(fn, iters: int = 12, warmup: int = 4) -> float:
    if memcheck_mode:
        fn()
        torch.cuda.synchronize(dev)
        return 0.0
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize(dev)
    return ev0.elapsed_time(ev1) / float(iters)


torch.manual_seed(42)
mcfg = _read_model_cfg(model_path)
l0_out = {
    "target": spec.key,
    "module_name": mod_name,
    "so_path": str(so_path),
    "compile_s": round(compile_s, 3),
    "real_weight_key": "",
    "free_vram_gib": round(free_gib, 2),
    "ok": False,
    "l0_ms": 0.0,
    "baseline_ms": 0.0,
    "l0_speedup": 0.0,
    "l0_max_err": 0.0,
    "details": {},
}

if spec.key == "zipcert":
    import freetoken.kernel.certlod as certlod_mod
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    certlod_mod._EXT = ext
    # Coexist safely with a warm L1 engine on a single 24 GiB GPU!
    max_v = 248320 if (free_gib >= 5.0 and not memcheck_mode) else (16384 if memcheck_mode else 65536)
    w, wkey = _load_real_weight(model_path, ["lm_head.weight", "model.language_model.embed_tokens.weight"], max_rows=max_v)
    if w is None:
        K = int(mcfg.get("hidden_size", 2048))
        K = (K // 256) * 256 or 2048
        w = (torch.randn((max_v, K), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        wkey = f"synthetic_fallback[{max_v},{K}]"
    V, K = int(w.shape[0]), int(w.shape[1])
    blk = next((b for b in (2560, 2048, 1024, 512, 256) if K % b == 0), 256)
    zf_ext = load_zip_mega_ext()
    zf_lm = zf_ext.zf_encode(w, blk)
    head = certlod_mod.CertLODZipFloatLMHead(w, zf_lm, blk)
    head._ext = ext
    mismatches = {}
    for B in (1, 4, 16):
        x = (torch.randn((B, K), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        ref = F.linear(x, w).float().argmax(dim=-1)
        got = head.argmax_exact_gpu(x)
        mismatches[f"B{B}"] = int((got != ref).sum().item())
    # Benchmark on realistic spiked hidden states (matches real LLM logit distribution!)
    x4 = (torch.randn((4, K), device=dev, dtype=torch.bfloat16) * 0.25 + 1.5 * w[42:46]).contiguous()
    ms_new = _bench_ms(lambda: head.argmax_exact_gpu(x4))
    ms_ref = _bench_ms(lambda: F.linear(x4, w).argmax(dim=-1))
    tot_mm = sum(mismatches.values())
    l0_out.update(
        real_weight_key=f"{wkey} [{V}x{K}]",
        ok=(tot_mm == 0),
        l0_ms=round(ms_new, 4),
        baseline_ms=round(ms_ref, 4),
        l0_speedup=round(ms_ref / max(ms_new, 1e-6), 3) if ms_new > 0 else 0.0,
        l0_max_err=float(tot_mm),
        details={"mismatches": mismatches},
    )

elif spec.key == "zipscale":
    import freetoken.kernel.zipscale as zs_mod
    from freetoken.models.qwen4_exp.zip_mega_q38 import load_zip_mega_ext

    zs_mod._EXT = ext
    w, wkey = _load_real_weight(
        model_path,
        [
            "layers.0.mlp.down_proj.weight",
            "layers.0.mlp.shared_expert.down_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.linear_attn.out_proj.weight",
        ],
        max_rows=4096 if memcheck_mode else 0,
    )
    if w is None:
        w = (torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        wkey = "synthetic_fallback[2048,2048]"
    N, K = int(w.shape[0]), int(w.shape[1])
    blk = next((b for b in (2560, 2048, 640, 512, 256) if K % b == 0), 256)
    zf_ext = load_zip_mega_ext()
    zf = zf_ext.zf_encode(w, blk)
    min_cos = 1.0
    test_ms = (1, 4, 32, 64) if memcheck_mode else (1, 4, 32, 64, 1024)
    for M in test_ms:
        x = (torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
        y_ref = F.linear(x, w).float()
        y_got = zs_mod.zipscale_linear_from_zf(x, zf, N, K, blk).float()
        cos = float(F.cosine_similarity(y_got.reshape(-1), y_ref.reshape(-1), dim=0).item())
        min_cos = min(min_cos, cos)
    x_bench = (torch.randn((1024, K), device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
    w_tmp = torch.empty((N, K), device=dev, dtype=torch.bfloat16)
    ms_new = _bench_ms(lambda: zs_mod.zipscale_linear_from_zf(x_bench, zf, N, K, blk))
    ms_ref = _bench_ms(lambda: (zf_ext.zf_decode_to_bf16(zf, w_tmp, blk), F.linear(x_bench, w_tmp)))
    l0_out.update(
        real_weight_key=f"{wkey} [{N}x{K}]",
        ok=(min_cos >= 0.9995),
        l0_ms=round(ms_new, 4),
        baseline_ms=round(ms_ref, 4),
        l0_speedup=round(ms_ref / max(ms_new, 1e-6), 3) if ms_new > 0 else 0.0,
        l0_max_err=round(1.0 - min_cos, 7),
        details={"min_cos": round(min_cos, 7), "tested_M": list(test_ms)},
    )

elif spec.key == "zipmega":
    w, wkey = _load_real_weight(
        model_path,
        [
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ],
        max_rows=4096,
    )
    if w is None:
        w = (torch.randn((4096, 2048), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        wkey = "synthetic_fallback[4096,2048]"
    N, K = int(w.shape[0]), int(w.shape[1])
    blk = next((b for b in (2560, 2048, 640, 512, 256) if K % b == 0), 256)
    zf = ext.zf_encode(w, blk)
    w_dec = torch.empty_like(w)
    ext.zf_decode_to_bf16(zf, w_dec, blk)
    bit_diff = int((w_dec.view(torch.uint16) != w.view(torch.uint16)).sum().item())
    x1 = (torch.randn((1, K), device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
    y1 = torch.empty((N,), device=dev, dtype=torch.bfloat16)
    ext.zf_gemv_out(x1.view(-1), zf, y1, N, blk)
    ref1 = F.linear(x1, w).view(-1).float()
    cos1 = float(F.cosine_similarity(y1.float(), ref1, dim=0).item())
    ms_new = _bench_ms(lambda: ext.zf_gemv_out(x1.view(-1), zf, y1, N, blk))
    ms_ref = _bench_ms(lambda: F.linear(x1, w))
    l0_out.update(
        real_weight_key=f"{wkey} [{N}x{K}]",
        ok=(bit_diff == 0 and cos1 >= 0.9999),
        l0_ms=round(ms_new, 4),
        baseline_ms=round(ms_ref, 4),
        l0_speedup=round(ms_ref / max(ms_new, 1e-6), 3) if ms_new > 0 else 0.0,
        l0_max_err=round(1.0 - cos1, 7),
        details={"bit_diff": bit_diff, "cos_m1": round(cos1, 7)},
    )

elif spec.key == "zipgdn":
    import freetoken.kernel.gdn_horizon as gdn_mod

    gdn_mod._EXT = ext
    Hk = int(mcfg.get("linear_num_key_heads", 16))
    Hv = int(mcfg.get("linear_num_value_heads", 32))
    D = 128
    S = 128 if memcheck_mode else 512
    q = (torch.randn((1, S, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    k = (torch.randn((1, S, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    v = (torch.randn((1, S, Hv, D), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    g = (-torch.rand((1, S, Hv), device=dev, dtype=torch.float32) * 0.15).contiguous()
    beta = (torch.rand((1, S, Hv), device=dev, dtype=torch.float32) * 0.3 + 0.05).contiguous()
    pool = torch.randn((3, Hv, D, D), device=dev, dtype=torch.float32) * 0.05
    pool_ref = pool.clone()
    idx_t = torch.tensor([1], device=dev, dtype=torch.int32)
    cu = torch.tensor([0, S], device=dev, dtype=torch.int32)
    scale = D ** -0.5

    out = gdn_mod.gdn_sm89_prefill(q, k, v, g, beta, scale, pool, idx_t, cu, use_qk_l2norm_in_kernel=True, has_nonzero_init=True)
    untouched = float((pool[0] - pool_ref[0]).abs().max().item())

    # Exact FP32 sequential reference on head 0 to verify mathematical correctness
    qf = F.normalize(q[0, :, 0, :].float(), p=2, dim=-1) * scale
    kf = F.normalize(k[0, :, 0, :].float(), p=2, dim=-1)
    vf = v[0, :, 0, :].float()
    S_st = pool_ref[1, 0].clone()  # [V, K]
    ref_o = torch.empty((S, D), device=dev, dtype=torch.float32)
    for t in range(S):
        S_st = S_st * math.exp(float(g[0, t, 0].item()))
        pred = S_st @ kf[t]
        delta = (vf[t] - pred) * float(beta[0, t, 0].item())
        S_st = S_st + torch.outer(delta, kf[t])
        ref_o[t] = S_st @ qf[t]
    max_err = float((out[0, :, 0, :].float() - ref_o).abs().max().item())
    ms_new = _bench_ms(lambda: gdn_mod.gdn_sm89_prefill(q, k, v, g, beta, scale, pool.clone(), idx_t, cu))
    l0_out.update(
        real_weight_key=f"GDN config(Hk={Hk},Hv={Hv},D=128,S={S})",
        ok=(max_err < 5e-3 and untouched == 0.0),
        l0_ms=round(ms_new, 4),
        baseline_ms=0.0,
        l0_speedup=0.0,
        l0_max_err=round(max_err, 6),
        details={"untouched_slot0": untouched},
    )

elif spec.key == "zipkv":
    NQ = int(mcfg.get("num_attention_heads", 16))
    NKV = 2
    HD = 256
    # 1. Bit-exact ZipKV4 roundtrip
    x_kv = (torch.randn((8, 4, HD), device=dev, dtype=torch.bfloat16) * 0.4).contiguous()
    ov_buf = torch.zeros((64, 1024), device=dev, dtype=torch.uint16)
    ov_cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    z_out = torch.empty((8, ext.ZIPKV4_STRIDE), device=dev, dtype=torch.uint8)
    raw_out = torch.empty_like(x_kv)
    ext.zipkv4_encode(x_kv, z_out, ov_buf, ov_cnt)
    ext.zipkv4_decode(z_out, ov_buf, raw_out)
    bit_diff = int((raw_out.view(torch.uint16) != x_kv.view(torch.uint16)).sum().item())

    # 2. Batched non-contiguous req_slots=[3, 1, 4, 0] QSA decode append test
    B = 4
    R = 5
    k_new = torch.randn((B, NKV, HD), device=dev, dtype=torch.bfloat16)
    v_new = torch.randn((B, NKV, HD), device=dev, dtype=torch.bfloat16)
    out_locs = torch.tensor([0, 4, 8, 12], device=dev, dtype=torch.int32)
    rslots = torch.tensor([3, 1, 4, 0], device=dev, dtype=torch.int32)
    tail_k = torch.zeros((R, 4, NKV, HD), device=dev, dtype=torch.bfloat16)
    tail_v = torch.zeros((R, 4, NKV, HD), device=dev, dtype=torch.bfloat16)
    tail_len = torch.zeros((R,), device=dev, dtype=torch.int32)
    k_pool = torch.zeros((64, NKV, ext.ZIPKV4_STRIDE), device=dev, dtype=torch.uint8)
    v_pool = torch.zeros((64, NKV, ext.ZIPKV4_STRIDE), device=dev, dtype=torch.uint8)
    kov = torch.zeros((64, 1024), device=dev, dtype=torch.uint16)
    vov = torch.zeros((64, 1024), device=dev, dtype=torch.uint16)
    koc = torch.zeros((1,), device=dev, dtype=torch.int32)
    voc = torch.zeros((1,), device=dev, dtype=torch.int32)
    ext.zipkv4_append_decode_batched(k_new, v_new, out_locs, rslots, tail_k, tail_v, tail_len, k_pool, v_pool, kov, vov, koc, voc)
    # Check each non-contiguous slot received its exact K row!
    slot_err = 0
    for bi, rs in enumerate([3, 1, 4, 0]):
        slot_err += int((tail_k[rs, 0].view(torch.uint16) != k_new[bi].view(torch.uint16)).sum().item())
    ms_new = _bench_ms(lambda: ext.zipkv4_encode(x_kv, z_out, ov_buf, ov_cnt))
    l0_out.update(
        real_weight_key=f"ZipKV4+BatchedQSA(NQ={NQ},NKV={NKV},HD={HD})",
        ok=(bit_diff == 0 and slot_err == 0),
        l0_ms=round(ms_new, 4),
        baseline_ms=0.0,
        l0_speedup=0.0,
        l0_max_err=float(bit_diff + slot_err),
        details={"bit_diff": bit_diff, "noncontig_slot_err": slot_err},
    )

print("L0_RESULT_JSON:" + json.dumps(l0_out), flush=True)
'''


def _run_l0_sandbox(
    target: str,
    *,
    gpu: int,
    model_path: str,
    rev: int,
    allow_spill: bool,
    memcheck: bool,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(_PY_ROOT)
    # Clean L0 subprocess: never open L1 hot-reload sockets inside L0!
    env.pop("ZIPINFER_DEV_HOTRELOAD", None)

    cfg = {"target": target, "model_path": model_path, "rev": rev, "memcheck_mode": False}
    proc = subprocess.run(
        [sys.executable, "-c", _L0_SANDBOX_SCRIPT, json.dumps(cfg)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    l0_res: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("L0_RESULT_JSON:"):
            l0_res = json.loads(line[len("L0_RESULT_JSON:") :])
    if proc.returncode != 0 or l0_res is None:
        return {
            "ok": False,
            "stage": "L0_COMPILE_OR_VERIFY",
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-1500:],
            "stdout_tail": proc.stdout[-500:],
        }

    # 1. cuobjdump resource audit (STACK:0, LOCAL:0)
    so_path = Path(l0_res["so_path"])
    cuobj = audit_cuobjdump_resources(so_path)
    l0_res["cuobjdump"] = cuobj
    if not cuobj.get("ok", False) and not allow_spill:
        l0_res["ok"] = False
        l0_res["reject_reason"] = (
            f"Register spill detected (STACK={cuobj.get('max_stack')}, LOCAL={cuobj.get('max_local')})"
        )
        return l0_res

    # 2. Optional compute-sanitizer --tool memcheck pass (reuses prebuilt .so!)
    if memcheck:
        cs_tool = _find_cuda_tool("compute-sanitizer")
        if not cs_tool:
            l0_res["memcheck"] = "SKIPPED_NO_TOOL"
        else:
            mc_cfg = {
                "target": target,
                "model_path": model_path,
                "rev": rev,
                "memcheck_mode": True,
                "prebuilt_so_path": str(so_path),
                "module_name": l0_res["module_name"],
            }
            t_mc = time.perf_counter()
            mc_proc = subprocess.run(
                [cs_tool, "--tool", "memcheck", "--error-exitcode", "99", sys.executable, "-c", _L0_SANDBOX_SCRIPT, json.dumps(mc_cfg)],
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            mc_s = round(time.perf_counter() - t_mc, 2)
            if mc_proc.returncode != 0:
                l0_res["memcheck"] = f"FAILED_RC_{mc_proc.returncode}"
                l0_res["memcheck_s"] = mc_s
                l0_res["memcheck_tail"] = (mc_proc.stdout + "\n" + mc_proc.stderr)[-1500:]
                l0_res["ok"] = False
                l0_res["reject_reason"] = f"compute-sanitizer memcheck failed (rc={mc_proc.returncode})"
                return l0_res
            l0_res["memcheck"] = "PASS"
            l0_res["memcheck_s"] = mc_s
    else:
        l0_res["memcheck"] = "SKIPPED"

    return l0_res


def _append_ledger(ledger_path: Path, entry: dict[str, Any]) -> int:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    next_iter = 1
    if ledger_path.is_file():
        try:
            lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                next_iter = int(last.get("iter", len(lines))) + 1
        except Exception:
            next_iter = 1
    record = {"iter": next_iter, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return next_iter


# ---------------------------------------------------------------------------
# Subcommand: serve (Warm Persistent Dev Engine on Dedicated Idle GPU)
# ---------------------------------------------------------------------------
def cmd_serve(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ZIPINFER_DEV_HOTRELOAD"] = "1"
    os.environ["ZIPINFER_DEV_SOCK"] = str(args.sock)
    if args.cache_dir:
        os.environ["ZIPINFER_CACHE_DIR"] = str(args.cache_dir)

    from freetoken.dev_hotreload import DevHotReloadController
    from freetoken.engine.config import MultimodalConfig
    from freetoken.llm.llm import LLM

    mpath = Path(args.model)
    cfg_raw = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw) if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
    is_moe = int(tcfg.get("num_experts", 0) or tcfg.get("num_local_experts", 0) or 0) > 1
    has_ple = bool(tcfg.get("ple_vocab_size") or tcfg.get("per_layer_embedding_dim"))

    dev_bs = [int(x) for x in args.dev_graph_bs.split(",") if x.strip()]
    kw: dict[str, Any] = {
        "embed_weights": "host",
        "cache_type": args.cache_type,
        "memory_ratio": float(args.memory_ratio),
        "max_running_req": max(int(args.max_running_req), max(dev_bs) if dev_bs else 1),
        "kv_reserve_tokens": int(args.kv_reserve_tokens),
        "cuda_graph_max_bs": max(dev_bs) if (is_moe and dev_bs) else 0,
    }
    if is_moe:
        kw["moe_strategy"] = args.moe_strategy
        kw["moe_cache_auto"] = True
        kw["moe_cpu_threads"] = int(args.cpu_threads)
    if has_ple:
        kw["ple_backend"] = "disk"
    if args.text_only:
        kw["mm"] = MultimodalConfig(disabled_encoders=frozenset({"vision", "audio"}))

    t0 = time.perf_counter()
    print(f"[serve] Booting persistent ZipInfer dev engine on GPU {args.gpu}: {mpath.name} (dev_bs={dev_bs})", flush=True)
    llm = LLM(model_path=str(mpath), **kw)
    boot_s = time.perf_counter() - t0
    print(f"[serve] Engine booted ONCE in {boot_s:.2f}s (0 future weight reloads!)", flush=True)

    ctrl = DevHotReloadController(
        llm.engine,
        llm=llm,
        sock_path=str(args.sock),
        dev_graph_bs=dev_bs,
        smoke_decode_tokens=int(args.smoke_tokens),
        smoke_prefill_len=int(args.smoke_prefill_len),
        measure_b4=not bool(args.no_b4),
    )
    golden = ctrl.capture_golden()
    if golden is not None:
        print(
            f"[serve] Locked Golden Baseline: TTFT={golden.ttft_ms:.2f}ms | "
            f"B1 TPOT={golden.tpot_ms:.3f}ms ({golden.decode_b1_tps:.2f} tok/s) | "
            f"B4={golden.decode_b4_tps} tok/s | tokens={len(golden.greedy_token_ids)}",
            flush=True,
        )
    print(f"[serve] Ready on Unix socket {args.sock} (mode 0600)", flush=True)
    try:
        ctrl.serve_forever()
    finally:
        llm.shutdown()


# ---------------------------------------------------------------------------
# Subcommand: eval (L0 Sandbox -> L1 Hot-Reload -> RSI Ledger)
# ---------------------------------------------------------------------------
def cmd_eval(args: argparse.Namespace) -> None:
    from freetoken.dev_hotreload import send_hotreload_rpc

    model_path = args.model or ""
    if not model_path and not args.skip_l1 and os.path.exists(args.sock):
        try:
            st = send_hotreload_rpc(args.sock, {"cmd": "status"}, timeout_s=15.0)
            model_path = str(st.get("model_path", ""))
        except Exception:
            pass

    rev = int(time.time_ns() // 1_000_000) % 10_000_000
    l0_res: dict[str, Any] = {"ok": True}
    if args.target:
        print(f"[L0] Compiling & auditing {args.target} on GPU {args.gpu} (memcheck={args.memcheck})...", flush=True)
        l0_res = _run_l0_sandbox(
            args.target,
            gpu=int(args.gpu),
            model_path=model_path,
            rev=rev,
            allow_spill=bool(args.allow_spill),
            memcheck=bool(args.memcheck),
        )
        cu = l0_res.get("cuobjdump", {})
        print(
            f"[L0] ok={l0_res.get('ok')} | compile={l0_res.get('compile_s')}s | "
            f"REG={cu.get('max_regs')} STACK={cu.get('max_stack')} LOCAL={cu.get('max_local')} | "
            f"memcheck={l0_res.get('memcheck')} | l0_ms={l0_res.get('l0_ms')} ({l0_res.get('l0_speedup')}x) | "
            f"err={l0_res.get('l0_max_err')} | weight={l0_res.get('real_weight_key')}",
            flush=True,
        )
        if not l0_res.get("ok"):
            print(f"[L0] REJECTED: {l0_res.get('reject_reason') or l0_res.get('stderr_tail', '')[:400]}", flush=True)
            it = _append_ledger(
                Path(args.ledger),
                {
                    "target": args.target,
                    "hypothesis": args.hypothesis,
                    "regs": cu.get("max_regs", -1),
                    "stack": cu.get("max_stack", -1),
                    "local": cu.get("max_local", -1),
                    "memcheck": l0_res.get("memcheck", "FAIL"),
                    "l0_ms": l0_res.get("l0_ms", 0.0),
                    "l0_speedup": l0_res.get("l0_speedup", 0.0),
                    "l0_max_err": l0_res.get("l0_max_err", -1.0),
                    "decision": "REJECTED_L0",
                    "reason": l0_res.get("reject_reason") or l0_res.get("stage", "L0_FAIL"),
                },
            )
            print(f"[ledger] Logged iter #{it} (REJECTED_L0) -> {args.ledger}", flush=True)
            sys.exit(2)

    if args.skip_l1:
        cu = l0_res.get("cuobjdump", {})
        it = _append_ledger(
            Path(args.ledger),
            {
                "target": args.target or ",".join(args.py_module or []),
                "hypothesis": args.hypothesis,
                "regs": cu.get("max_regs", 0),
                "stack": cu.get("max_stack", 0),
                "local": cu.get("max_local", 0),
                "memcheck": l0_res.get("memcheck", "SKIPPED"),
                "l0_ms": l0_res.get("l0_ms", 0.0),
                "l0_speedup": l0_res.get("l0_speedup", 0.0),
                "l0_max_err": l0_res.get("l0_max_err", 0.0),
                "decision": "L0_PASS_ONLY",
            },
        )
        print(f"[ledger] Logged iter #{it} (L0_PASS_ONLY) -> {args.ledger}", flush=True)
        return

    # L1 Zero-Restart In-Process Hot-Reload over Unix Domain Socket
    dev_bs = [int(x) for x in args.dev_graph_bs.split(",") if x.strip()] if args.dev_graph_bs else None
    rpc_req: dict[str, Any] = {
        "cmd": "reload",
        "target": args.target,
        "py_modules": list(args.py_module or []),
        "prebuilt_so_path": l0_res.get("so_path"),
        "module_name": l0_res.get("module_name"),
        "dev_graph_bs": dev_bs,
        "run_smoke": True,
        "max_regression_pct": args.max_regression_pct,
    }
    print(f"[L1] Hot-reloading into warm dev engine via {args.sock} (0 weight reload)...", flush=True)
    l1_res = send_hotreload_rpc(str(args.sock), rpc_req, timeout_s=300.0)
    m = l1_res.get("metrics") or {}
    g = l1_res.get("golden") or {}
    print(
        f"[L1] status={l1_res.get('status')} decision={l1_res.get('decision')} | "
        f"total={l1_res.get('total_reload_s')}s (dlopen={l1_res.get('dlopen_s')}s, "
        f"rebind={l1_res.get('rebind_s')}s [{l1_res.get('rebound_refs')} refs], "
        f"graph={l1_res.get('graph_recapture_s')}s bs={l1_res.get('captured_graph_bs')}, "
        f"smoke={l1_res.get('smoke_s')}s) | "
        f"weight_reloaded={l1_res.get('weight_reloaded')} ptrs_unchanged={l1_res.get('weight_ptrs_unchanged')} | "
        f"greedy_match={l1_res.get('greedy_match')}",
        flush=True,
    )
    if m:
        print(
            f"[L1] E2E: TTFT={m.get('ttft_ms')}ms (golden={g.get('ttft_ms')}ms) | "
            f"B1 TPOT={m.get('tpot_ms')}ms [{m.get('decode_b1_tps')} tok/s] "
            f"(golden={g.get('tpot_ms')}ms [{g.get('decode_b1_tps')} tok/s]) | "
            f"B4={m.get('decode_b4_tps')} tok/s (golden={g.get('decode_b4_tps')} tok/s)",
            flush=True,
        )
    if l1_res.get("reason"):
        print(f"[L1] Reason: {l1_res.get('reason')}", flush=True)

    cu = l0_res.get("cuobjdump", {})
    it = _append_ledger(
        Path(args.ledger),
        {
            "target": args.target or ",".join(args.py_module or []),
            "py_modules": list(args.py_module or []),
            "hypothesis": args.hypothesis,
            "regs": cu.get("max_regs", 0),
            "stack": cu.get("max_stack", 0),
            "local": cu.get("max_local", 0),
            "memcheck": l0_res.get("memcheck", "SKIPPED"),
            "l0_ms": l0_res.get("l0_ms", 0.0),
            "l0_speedup": l0_res.get("l0_speedup", 0.0),
            "l0_max_err": l0_res.get("l0_max_err", 0.0),
            "l1_reload_s": l1_res.get("total_reload_s", 0.0),
            "l1_dlopen_s": l1_res.get("dlopen_s", 0.0),
            "l1_graph_s": l1_res.get("graph_recapture_s", 0.0),
            "l1_ttft_ms": m.get("ttft_ms"),
            "l1_tpot_ms": m.get("tpot_ms"),
            "l1_b4_tps": m.get("decode_b4_tps"),
            "greedy_match": l1_res.get("greedy_match"),
            "weight_ptrs_unchanged": l1_res.get("weight_ptrs_unchanged"),
            "decision": l1_res.get("decision", "REJECTED"),
            "reason": l1_res.get("reason", ""),
        },
    )
    print(f"[ledger] Logged iter #{it} ({l1_res.get('decision')}) -> {args.ledger}", flush=True)
    if l1_res.get("decision") != "ACCEPTED":
        sys.exit(3)


def cmd_rpc(args: argparse.Namespace) -> None:
    from freetoken.dev_hotreload import send_hotreload_rpc

    res = send_hotreload_rpc(str(args.sock), {"cmd": args.cmd_name}, timeout_s=180.0)
    print(json.dumps(res, indent=2))


def main() -> None:
    from freetoken.dev_hotreload import default_dev_sock_path

    default_sock = default_dev_sock_path()
    default_ledger = os.path.join(tempfile.gettempdir(), "zipinfer_rsi_ledger.jsonl")

    p = argparse.ArgumentParser(description="ZipInfer RSI Zero-Weight-Reload Hot-Iteration CLI")
    sub = p.add_subparsers(dest="subcmd", required=True)

    ps = sub.add_parser("serve", help="Start warm persistent dev engine listening on 0600 Unix socket")
    ps.add_argument("--model", required=True, help="Path to local HF checkpoint directory")
    ps.add_argument("--gpu", type=int, required=True, help="Dedicated idle GPU index")
    ps.add_argument("--sock", default=default_sock, help="Unix socket path (0600 permissions)")
    ps.add_argument("--dev-graph-bs", default="1,4", help="Minimal dev CUDA Graph batch sizes (default: 1,4)")
    ps.add_argument("--moe-strategy", default="hybrid", choices=["hybrid", "offload", "none"])
    ps.add_argument("--cpu-threads", type=int, default=40)
    ps.add_argument("--cache-type", default="hybrid_radix", choices=["naive", "radix", "hybrid_radix"])
    ps.add_argument("--kv-reserve-tokens", type=int, default=24576)
    ps.add_argument("--max-running-req", type=int, default=4)
    ps.add_argument("--cache-dir", default=None, help="Optional ZIPINFER_CACHE_DIR (or 'memory')")
    ps.add_argument("--memory-ratio", type=float, default=0.90)
    ps.add_argument("--text-only", action=argparse.BooleanOptionalAction, default=True)
    ps.add_argument("--smoke-tokens", type=int, default=32)
    ps.add_argument("--smoke-prefill-len", type=int, default=512)
    ps.add_argument("--no-b4", action="store_true")
    ps.set_defaults(func=cmd_serve)

    pe = sub.add_parser("eval", help="Run L0 sandbox (+cuobjdump/+memcheck) -> L1 hot-reload -> ledger")
    pe.add_argument("--target", default=None, help="CUDA target: zipscale|zipcert|zipgdn|zipmega|zipkv (or .cu filename)")
    pe.add_argument("--py-module", action="append", default=[], help="Python/Triton module to reload via importlib.reload")
    pe.add_argument("--gpu", type=int, required=True, help="Dedicated idle GPU index (same GPU as dev engine)")
    pe.add_argument("--sock", default=default_sock, help="Warm dev engine Unix socket path")
    pe.add_argument("--model", default="", help="Optional checkpoint path for L0 real weights (auto-queried from L1 if omitted)")
    pe.add_argument("--hypothesis", default="kernel iteration", help="Short hypothesis logged to rsi_ledger.jsonl")
    pe.add_argument("--ledger", default=default_ledger, help="Path to append-only rsi_ledger.jsonl")
    pe.add_argument("--dev-graph-bs", default="", help="Override dev CUDA Graph recapture batch sizes")
    pe.add_argument("--memcheck", action="store_true", help="Run compute-sanitizer --tool memcheck in L0")
    pe.add_argument("--allow-spill", action="store_true", help="Allow STACK>0 or LOCAL>0 in cuobjdump audit")
    pe.add_argument("--max-regression-pct", type=float, default=None, help="Auto-rollback if L1 TTFT/TPOT regresses > pct")
    pe.add_argument("--skip-l1", action="store_true", help="Run L0 sandbox only without contacting L1 daemon")
    pe.set_defaults(func=cmd_eval)

    for cname in ("status", "smoke", "bench_agent", "stop"):
        pr = sub.add_parser(cname, help=f"Send '{cname}' RPC to warm dev engine")
        pr.add_argument("--sock", default=default_sock)
        pr.set_defaults(func=cmd_rpc, cmd_name=cname)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
