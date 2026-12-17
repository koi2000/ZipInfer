"""Unit & Integration Tests for ZipInfer RSI Zero-Weight-Reload Infrastructure.

Covers:
  - Phase 1 (`freetoken.dev_hotreload`): opt-in gating (`ZIPINFER_DEV_HOTRELOAD=1`,
    default OFF), all 5 CUDA target resolutions, in-place `_EXT` + closure rebinding,
    atomic rollback snapshot, and `0600` local Unix Domain Socket security.
  - Phase 2 (`freetoken.weight_holder`): checkpoint fingerprint guard, POSIX `memfd`
    shared memory host slabs, CUDA VMM/IPC zero-copy VRAM slabs (multi-process),
    and `SIGKILL` crash-recovery invariance (gated on `CUDA_VISIBLE_DEVICES` when GPU
    tests run).
"""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch

from freetoken.dev_hotreload import (
    CUDA_TARGETS,
    DevHotReloadController,
    dev_hotreload_enabled,
    rebind_cuda_ext_in_place,
    resolve_cuda_target,
    send_hotreload_rpc,
)
from freetoken.weight_holder import (
    WeightHolderClient,
    WeightHolderDaemon,
    compute_checkpoint_fingerprint,
    stop_weight_holder,
)


def test_dev_hotreload_opt_in_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZIPINFER_DEV_HOTRELOAD", raising=False)
    assert dev_hotreload_enabled() is False
    monkeypatch.setenv("ZIPINFER_DEV_HOTRELOAD", "0")
    assert dev_hotreload_enabled() is False
    monkeypatch.setenv("ZIPINFER_DEV_HOTRELOAD", "1")
    assert dev_hotreload_enabled() is True


def test_all_five_cuda_targets_resolve() -> None:
    expected = {"zipscale", "zipcert", "zipgdn", "zipmega", "zipkv"}
    assert set(CUDA_TARGETS.keys()) == expected
    for alias, canon in [
        ("zipscale_sm89.cu", "zipscale"),
        ("zipcert_kernels.cu", "zipcert"),
        ("gdn_horizon_sm89.cu", "zipgdn"),
        ("zip_q38_megakernel.cu", "zipmega"),
        ("zip_kv_qsa.cu", "zipkv"),
    ]:
        spec = resolve_cuda_target(alias)
        assert spec.key == canon
        assert (Path(__file__).resolve().parents[1] / "python" / "freetoken" / spec.csrc_rel).is_file()


def test_rebind_ext_closure_and_atomic_rollback() -> None:
    import types
    import freetoken.kernel.certlod as certlod_mod

    old_ext = types.SimpleNamespace(tag="old_v1")
    new_ext = types.SimpleNamespace(tag="new_v2")
    orig_ext = certlod_mod._EXT
    certlod_mod._EXT = old_ext
    try:
        def _make_op(captured_ext):
            class _FakeOp:
                prefix = "lm_head"

                def __init__(self) -> None:
                    self._ext = captured_ext
                    self._zf_lm = [torch.zeros(4, dtype=torch.uint8)]

                def forward(self, x):
                    return captured_ext.tag

                def named_children(self):
                    return []

            return _FakeOp()

        op = _make_op(old_ext)

        class _FakeModel:
            def named_children(self):
                return [("lm_head", op)]

        class _FakeEngine:
            model = _FakeModel()
            _lm_head_certlod = op
            _lm_head_op = op
            attn_backend = None
            linear_backend = None
            kv_cache = None
            moe_offload_cache = None
            dense_swapper = None
            spec = None

        eng = _FakeEngine()
        assert op.forward(None) == "old_v1"

        spec = resolve_cuda_target("zipcert")
        snap, n_rebound = rebind_cuda_ext_in_place(eng, spec, new_ext)
        assert n_rebound >= 2
        assert certlod_mod._EXT is new_ext
        assert op._ext is new_ext
        assert op.forward(None) == "new_v2"

        # Atomic rollback restores every module global, attribute, and closure cell
        snap.restore()
        assert certlod_mod._EXT is old_ext
        assert op._ext is old_ext
        assert op.forward(None) == "old_v1"
    finally:
        certlod_mod._EXT = orig_ext


def test_dev_socket_permissions_0600_and_status_rpc(tmp_path: Path) -> None:
    class _FakeCfg:
        model_path = str(tmp_path)
        cuda_graph_max_bs = 0
        max_running_req = 4

    class _FakeModel:
        def named_children(self):
            return []

    class _FakeEngine:
        config = _FakeCfg()
        device = torch.device("cpu")
        model = _FakeModel()
        graph_runner = None
        _lm_head_certlod = None
        moe_offload_cache = None
        dense_swapper = None
        kv_cache = None

    sock_path = str(tmp_path / "dev_test.sock")
    ctrl = DevHotReloadController(_FakeEngine(), sock_path=sock_path)
    ctrl.start_socket_listener()
    try:
        mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode == 0o600, f"Unix socket must be 0600, got {oct(mode)}"

        import threading

        reply_box: list[dict] = []

        def _client() -> None:
            reply_box.append(send_hotreload_rpc(sock_path, {"cmd": "status"}, timeout_s=5.0))

        t = threading.Thread(target=_client)
        t.start()
        deadline = time.time() + 5.0
        while t.is_alive() and time.time() < deadline:
            ctrl.poll_once(timeout_s=0.05)
        t.join(timeout=2.0)
        assert reply_box and reply_box[0]["status"] == "OK"
        assert reply_box[0]["weight_ptrs_unchanged"] is True
    finally:
        ctrl.close()
        assert not os.path.exists(sock_path)


def test_checkpoint_fingerprint_detects_change(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"hidden_size": 2048}', encoding="utf-8")
    (tmp_path / "shard.safetensors").write_bytes(b"abc123")
    fp1 = compute_checkpoint_fingerprint(tmp_path)
    (tmp_path / "config.json").write_text('{"hidden_size": 4096}', encoding="utf-8")
    fp2 = compute_checkpoint_fingerprint(tmp_path)
    assert fp1 != fp2


def test_weight_holder_host_memfd_multiprocess(tmp_path: Path) -> None:
    sock = str(tmp_path / "wh_host.sock")
    daemon = WeightHolderDaemon(fingerprint="fp_host_test", sock_path=sock, dev_idx=0)
    t_a = torch.arange(4096, dtype=torch.int32).reshape(64, 64)
    t_b = torch.linspace(-1.0, 1.0, 2048, dtype=torch.float32)
    daemon.pack_host_tensors({"a": t_a, "b": t_b})
    daemon.start(background=True)
    try:
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600
        cli = WeightHolderClient.connect(
            sock,
            expected_fingerprint="fp_host_test",
            register_host_pinned=False,
            verify_digests=True,
        )
        try:
            assert torch.equal(cli.tensors["a"], t_a)
            assert torch.equal(cli.tensors["b"], t_b)
        finally:
            cli.close()
        with pytest.raises(RuntimeError, match="Stale WeightHolder fingerprint"):
            WeightHolderClient.connect(sock, expected_fingerprint="wrong_fp", register_host_pinned=False)
    finally:
        stop_weight_holder(sock)
        daemon.close()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != ""),
    reason="GPU IPC/VMM test requires explicit CUDA_VISIBLE_DEVICES pointing to an idle GPU",
)
@pytest.mark.parametrize("vram_mode", ["vmm", "ipc"])
def test_weight_holder_gpu_vmm_and_ipc_sigkill_recovery(tmp_path: Path, vram_mode: str) -> None:
    sock = str(tmp_path / f"wh_{vram_mode}.sock")
    daemon_code = r"""
import sys, torch
from freetoken.weight_holder import WeightHolderDaemon
sock, mode = sys.argv[1], sys.argv[2]
torch.manual_seed(7)
g = (torch.randn((256, 256), device="cuda:0", dtype=torch.bfloat16) * 0.25).contiguous()
h = torch.arange(1024, dtype=torch.int32)
d = WeightHolderDaemon(fingerprint="fp_gpu_" + mode, sock_path=sock, dev_idx=0, vram_mode=mode)
d.pack_gpu_tensors({"w": g})
d.pack_host_tensors({"h": h})
print("READY", flush=True)
d.start(background=False)
"""
    worker_code = r"""
import json, os, signal, sys, torch
from freetoken.weight_holder import WeightHolderClient
sock, mode, crash = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
cli = WeightHolderClient.connect(sock, expected_fingerprint="fp_gpu_" + mode, dev_idx=0, verify_digests=True)
s_gpu = float(cli.tensors["w"].float().sum().item())
s_host = int(cli.tensors["h"].sum().item())
print("WRES:" + json.dumps({"mode": cli.gpu_slabs[0].mode, "s_gpu": round(s_gpu, 4), "s_host": s_host}), flush=True)
if crash:
    os.kill(os.getpid(), signal.SIGKILL)
cli.close()
"""
    env = os.environ.copy()
    dp = subprocess.Popen(
        [sys.executable, "-c", daemon_code, sock, vram_mode],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(80):
            if dp.poll() is not None:
                raise RuntimeError(f"Daemon exited early: {dp.stderr.read()}")
            if os.path.exists(sock):
                break
            time.sleep(0.1)
        assert os.path.exists(sock)
        p1 = subprocess.run([sys.executable, "-c", worker_code, sock, vram_mode, "1"], env=env, capture_output=True, text=True)
        assert p1.returncode == -signal.SIGKILL
        r1 = json.loads([ln for ln in p1.stdout.splitlines() if ln.startswith("WRES:")][0][5:])

        p2 = subprocess.run([sys.executable, "-c", worker_code, sock, vram_mode, "0"], env=env, capture_output=True, text=True)
        assert p2.returncode == 0, p2.stderr
        r2 = json.loads([ln for ln in p2.stdout.splitlines() if ln.startswith("WRES:")][0][5:])
        assert r1 == r2
        assert r2["mode"] == vram_mode
    finally:
        try:
            stop_weight_holder(sock)
        except Exception:
            pass
        dp.terminate()
        dp.wait(timeout=5)
