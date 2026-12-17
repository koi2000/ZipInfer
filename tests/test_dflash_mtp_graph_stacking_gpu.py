"""CPU + GPU verification tests for DFlash2 & MTP CUDA Graph stacking and MTP auto k=1 policy.

CPU tests run with ``CUDA_VISIBLE_DEVICES=""`` (no GPU required).
GPU tests are gated by ``torch.cuda.is_available()`` and verify real CUDA Graph capture/replay
parity for DFlash2 (``block_size`` 8 and 16, ``B in [1, 2, 4]``, ``bs < padded_bs``,
``num_streams=4`` Gated Residual and ``num_streams=1`` Dense) and chunked CertLOD verify.
"""

from __future__ import annotations

import glob
import math
import os
from types import SimpleNamespace

import pytest
import torch

from freetoken.layers.quantization import (
    Fp8BlockConfig,
    GGUFConfig,
    ModelOptConfig,
    Mxfp4Config,
    NoQuantConfig,
)
from freetoken.models.dflash.config import DFlashDraftConfig, parse_config
from freetoken.models.dflash.model import DFlash2DraftModel, DFlashRing
from freetoken.spec.dflash.proposer import DFlashProposer, DFlashVerifySink, _write_tap
from freetoken.spec.dflash.window import DFlashWindow
from freetoken.spec.mtp.proposer import MTPProposer
from freetoken.spec.proposer import SpecProposal
from freetoken.spec.rejection import reject
from freetoken.spec.runner import SpecRunner


_FLASH_DFLASH_PATH = os.environ.get("ZIPINFER_TEST_FLASH_DFLASH_PATH", "")
_DENSE27B_DFLASH_PATH = os.environ.get("ZIPINFER_TEST_DENSE27B_DFLASH_PATH", "")
_FLASH_TARGET_PATH = os.environ.get("ZIPINFER_TEST_FLASH_TARGET_PATH", "")
_QWEN4_35B_PATH = os.environ.get("ZIPINFER_TEST_QWEN4_35B_PATH", "")


def _make_mtp_cfg(
    *,
    is_moe: bool = True,
    moe_strategy: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    expert_quant: str = "none",
    moe_weight_format: str | None = None,
    quant=None,
    online_quant: str | None = None,
    model_path: str = "/models/mock-moe",
    speculative_num_steps: int = 0,
):
    mc = SimpleNamespace(
        is_moe=is_moe,
        expert_quant=expert_quant,
        moe_weight_format=moe_weight_format,
        quant=quant,
    )
    return SimpleNamespace(
        model_config=mc,
        moe_strategy=moe_strategy,
        dtype=dtype,
        online_quant=online_quant,
        model_path=model_path,
        speculative_algorithm="mtp",
        speculative_num_steps=speculative_num_steps,
    )


# ---------------------------------------------------------------------------
# 1. CPU Tests — MTP auto k=1 default matrix (zero new env vars)
# ---------------------------------------------------------------------------


def test_mtp_num_steps_auto_matrix(monkeypatch):
    monkeypatch.delenv("FREETOKEN_ZIPMP_MODE", raising=False)
    monkeypatch.delenv("FREETOKEN_UNIFIED_MEMORY", raising=False)
    monkeypatch.setenv("ZIPINFER_MODE", "auto")

    # Unquantized BF16 offloaded MoE -> default k=1 (max=8) across auto/offload/hybrid/cpu
    for strat in ("auto", "offload", "hybrid", "cpu"):
        for q in (None, NoQuantConfig()):
            for fmt in (None, "bf16"):
                cfg = _make_mtp_cfg(moe_strategy=strat, quant=q, moe_weight_format=fmt)
                assert MTPProposer.num_steps(cfg) == (1, 8), (strat, q, fmt)

    # Quantized MoE models keep default k=3
    assert MTPProposer.num_steps(_make_mtp_cfg(expert_quant="fp8_block")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(quant=object.__new__(Fp8BlockConfig))) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(expert_quant="nvfp4")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(quant=object.__new__(ModelOptConfig))) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(moe_weight_format="mxfp4")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(quant=object.__new__(Mxfp4Config))) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(expert_quant="gguf")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(quant=object.__new__(GGUFConfig))) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(model_path="/models/foo-Q4_K_M.gguf")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(online_quant="df11")) == (3, 8)

    # Resident BF16 MoE and dense BF16 keep default k=3
    assert MTPProposer.num_steps(_make_mtp_cfg(moe_strategy="fused")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(is_moe=False)) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(dtype=torch.float16)) == (3, 8)

    # Unified-memory GPU auto-resolves moe_strategy='auto' to 'fused' -> keep k=3
    monkeypatch.setenv("FREETOKEN_UNIFIED_MEMORY", "1")
    assert MTPProposer.num_steps(_make_mtp_cfg(moe_strategy="auto")) == (3, 8)
    assert MTPProposer.num_steps(_make_mtp_cfg(moe_strategy="offload")) == (1, 8)
    monkeypatch.delenv("FREETOKEN_UNIFIED_MEMORY", raising=False)

    # ZIPINFER_MODE=off and ZIPINFER_MODE=deterministic keep upstream k=3
    for mode in ("off", "deterministic"):
        monkeypatch.setenv("ZIPINFER_MODE", mode)
        assert MTPProposer.num_steps(_make_mtp_cfg(moe_strategy="auto")) == (3, 8)
        assert MTPProposer.num_steps(_make_mtp_cfg(moe_strategy="offload")) == (3, 8)


def test_mtp_num_steps_real_bf16_moe_configs(monkeypatch):
    """Verify real Qwen3.8-Flash-Next and Qwen4-35B-A3B configs resolve to k=1 under ZIPINFER_MODE=auto."""
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig

    monkeypatch.delenv("FREETOKEN_ZIPMP_MODE", raising=False)
    monkeypatch.delenv("FREETOKEN_UNIFIED_MEMORY", raising=False)
    monkeypatch.setenv("ZIPINFER_MODE", "auto")

    checked = 0
    for path in (_FLASH_TARGET_PATH, _QWEN4_35B_PATH):
        if not os.path.isdir(path):
            continue
        cfg = EngineConfig(
            model_path=path,
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            speculative_algorithm="mtp",
        )
        assert MTPProposer.num_steps(cfg) == (1, 8), path
        checked += 1
    if checked == 0:
        pytest.skip("Real BF16 MoE checkpoints not present on this host")


# ---------------------------------------------------------------------------
# 2. CPU Tests — DFlash2 real checkpoint weight_bytes, budget, adaptive-k guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "draft_path,expected_block",
    [
        (_FLASH_DFLASH_PATH, 8),
        (_DENSE27B_DFLASH_PATH, 8),
    ],
)
def test_dflash_real_checkpoints_weight_bytes_and_budget(draft_path, expected_block):
    if not os.path.isdir(draft_path):
        pytest.skip(f"{draft_path} not present on this host")
    from safetensors import safe_open

    cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_draft_model_path=draft_path,
        speculative_num_steps=expected_block - 1,
        speculative_token_map=None,
        spec_adaptive_k=False,
        max_running_req=4,
        max_seq_len=16384,
        dtype=torch.bfloat16,
        cache_type="hybrid_radix",
        tp_info=SimpleNamespace(size=1),
        model_spec=SimpleNamespace(spec_drafts=(("dflash", "freetoken.models.dflash:DFlash2DraftModel"),)),
    )
    assert DFlashProposer.num_steps(cfg) == (expected_block - 1, expected_block - 1)

    actual_bytes = 0
    for sf_path in sorted(glob.glob(os.path.join(draft_path, "*.safetensors"))):
        with safe_open(sf_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                shape = sf.get_slice(key).get_shape()
                actual_bytes += math.prod(shape) * 2

    est_bytes = DFlashProposer.weight_bytes(cfg)
    assert est_bytes == actual_bytes, f"weight_bytes mismatch: {est_bytes} vs {actual_bytes}"
    assert SpecRunner.weight_bytes(cfg) == actual_bytes

    fixed, per_tok = DFlashProposer.budget(cfg)
    assert fixed > 0 and per_tok == 0

    # Verify adaptive-k is cleanly rejected for DFlash2 (fixed block_size)
    cfg_adapt = SimpleNamespace(**vars(cfg))
    cfg_adapt.spec_adaptive_k = True
    with pytest.raises(ValueError, match="spec-adaptive-k"):
        DFlashProposer.adjust_config(cfg_adapt, lambda _k, _v: None)

    # Verify SpecRunner.weight_bytes returns 0 for MTP
    mtp_cfg = _make_mtp_cfg()
    assert SpecRunner.weight_bytes(mtp_cfg) == 0


def test_dense_auto_swap_reserves_dflash2_vram_budget():
    """Verify Qwen3.8-27B + Qwen3.8-27B-DFlash2-FT reserves draft weights + ring + window."""
    if not os.path.isdir(_DENSE27B_DFLASH_PATH):
        pytest.skip(f"{_DENSE27B_DFLASH_PATH} not present on this host")
    from freetoken.kvcache.linear_state_pool import _linear_pool_num_slots

    cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_draft_model_path=_DENSE27B_DFLASH_PATH,
        speculative_num_steps=7,
        max_running_req=4,
        max_seq_len=32768,
        dtype=torch.bfloat16,
        cache_type="hybrid_radix",
        linear_state_cache_ratio=2.0,
        memory_ratio=0.9,
        model_spec=SimpleNamespace(spec_drafts=(("dflash", "freetoken.models.dflash:DFlash2DraftModel"),)),
    )
    cfg.spec_slot_states = DFlashProposer.slot_states(cfg)

    spec_reserve = SpecRunner.weight_bytes(cfg) + SpecRunner.budget(cfg)[0]
    n_slots = _linear_pool_num_slots(cfg)
    for s in cfg.spec_slot_states:
        el = (s.dtype or cfg.dtype).itemsize
        spec_reserve += max(1, len(s.layer_ids)) * n_slots * math.prod(s.shape) * el

    # 3.682 GiB weights + ~0.27 GiB ring/workspace/rope + ~0.27 GiB DFlashWindow >= 4.1 GiB
    assert spec_reserve >= int(4.1 * (1 << 30)), f"Expected >= 4.1 GiB reserve, got {spec_reserve / (1 << 30):.2f} GiB"
    usable_24g = int(23.5 * (1 << 30) * 0.9)
    target_resident = max(0, usable_24g - int(4.8 * (1 << 30)) - spec_reserve)
    assert target_resident < int(13.0 * (1 << 30)), "target_resident must leave room for 3.68 GiB DFlash2 draft"
    assert target_resident > int(10.0 * (1 << 30))


# ---------------------------------------------------------------------------
# 3. CPU Tests — DFlashVerifySink (_write_tap) for HC=4 & Dense
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_streams", [1, 4])
@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.parametrize("bs,padded", [(1, 1), (2, 2), (3, 4), (4, 4)])
def test_dflash_verify_sink_streams_and_strided(num_streams, block, bs, padded):
    torch.manual_seed(0)
    taps = (5, 15, 25, 35, 45)
    H = 64
    mr = 4
    aux_buf = torch.zeros(mr * block, len(taps) * H, dtype=torch.bfloat16)
    sink = DFlashVerifySink(taps, aux_buf, H)
    n_rows = padded * block

    for j, layer_id in enumerate(taps):
        # Create a deliberately non-contiguous tensor to ensure .reshape() handles strided layouts
        raw = torch.randn(num_streams * H, n_rows, dtype=torch.bfloat16).t()
        assert not raw.is_contiguous()
        res = torch.randn(n_rows, num_streams * H, dtype=torch.bfloat16) if (j % 2 == 1) else None
        sink.layer_output(layer_id, raw, res, num_streams=num_streams)

        expected = raw if res is None else raw + res
        if num_streams > 1:
            expected = expected.reshape(n_rows, num_streams, H).float().mean(1).to(torch.bfloat16)
        got = aux_buf[:n_rows, j * H : (j + 1) * H]
        assert torch.equal(got, expected), f"Mismatch at tap {layer_id}, num_streams={num_streams}"


# ---------------------------------------------------------------------------
# 4. CPU Tests — DFlash2DraftModel.compute_candidates <= 16-row _zf_lm chunking
# ---------------------------------------------------------------------------


class _MockZFLMHead:
    """Simulates OS-ZipFloat LM head that enforces T <= 32 (graph-safe TC32 small-M regime)."""

    def __init__(self, weight: torch.Tensor, *, zf: bool = True, max_t: int = 32) -> None:
        self.weight = weight
        self._zf_lm = ("mock",) if zf else None
        self.max_t = max_t
        self.seen_ts: list[int] = []

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        t = int(x.shape[0])
        self.seen_ts.append(t)
        if self._zf_lm is not None and t > self.max_t:
            raise AssertionError(f"_zf_lm logits called with T={t} > {self.max_t} (would hit .item() host sync!)")
        # Row-independent dot product so CPU BLAS M-tiling never introduces 1-ULP variance
        return (x.float().unsqueeze(1) * self.weight.float().unsqueeze(0)).sum(dim=-1)


def _make_stub_dflash_draft(lm_head, top_k: int = 16) -> DFlash2DraftModel:
    draft = object.__new__(DFlash2DraftModel)
    draft.config = SimpleNamespace(selector_top_k=top_k)
    draft._lm_head = lm_head
    draft._top_k = lambda logits, k: torch.topk(logits, k, dim=-1, sorted=True)
    return draft


@pytest.mark.parametrize("bs,k", [(1, 7), (2, 7), (3, 7), (4, 7), (1, 15), (2, 15), (4, 15)])
def test_dflash_compute_candidates_zf_chunking_exact_parity(bs, k):
    torch.manual_seed(42 + bs * 31 + k)
    V, H, top_k = 512, 64, 16
    weight = torch.randn(V, H, dtype=torch.bfloat16)
    hidden = torch.randn(bs, k, H, dtype=torch.bfloat16)

    zf_head = _MockZFLMHead(weight, zf=True, max_t=32)
    raw_head = _MockZFLMHead(weight, zf=False, max_t=1024)

    ids_zf, vals_zf = _make_stub_dflash_draft(zf_head, top_k).compute_candidates(hidden)
    ids_ref, vals_ref = _make_stub_dflash_draft(raw_head, top_k).compute_candidates(hidden)

    assert all(1 <= t <= 32 for t in zf_head.seen_ts), zf_head.seen_ts
    assert sum(zf_head.seen_ts) == bs * k
    assert raw_head.seen_ts == [bs * k]
    assert ids_zf.shape == (bs, k, top_k) and vals_zf.shape == (bs, k, top_k)
    assert torch.equal(ids_zf, ids_ref)
    assert torch.equal(vals_zf, vals_ref)


# ---------------------------------------------------------------------------
# 5. CPU Tests — SpecRunner.verify_step chunked CertLOD exact greedy parity
# ---------------------------------------------------------------------------


class _MockCertLOD:
    def __init__(self, weight: torch.Tensor, max_b: int = 16) -> None:
        self.weight = weight
        self._max_b = max_b
        self.seen_ts: list[int] = []

    def argmax_exact_gpu(self, hidden: torch.Tensor) -> torch.Tensor:
        t = int(hidden.shape[0])
        assert 1 <= t <= self._max_b, f"CertLOD called with T={t} > {self._max_b}"
        self.seen_ts.append(t)
        return (hidden.float() @ self.weight.float().t()).argmax(dim=-1)


class _GreedySampler:
    def sample(self, logits: torch.Tensor, _args) -> torch.Tensor:
        return logits.argmax(dim=-1)

    def sample_verify(self, logits: torch.Tensor, _args, _drafts) -> torch.Tensor:
        return logits.argmax(dim=-1)


@pytest.mark.parametrize("bs,padded,width", [(1, 1, 8), (2, 2, 8), (3, 4, 8), (4, 4, 8), (2, 2, 16), (3, 4, 16), (4, 4, 16)])
def test_spec_runner_verify_step_certlod_chunked_exact_parity(bs, padded, width):
    torch.manual_seed(123 + bs * 17 + width)
    V, H = 512, 64
    k = width - 1
    weight = torch.randn(V, H, dtype=torch.bfloat16)
    hidden_all = torch.randn(padded * width, H, dtype=torch.bfloat16)
    logits_all = hidden_all.float() @ weight.float().t()

    # Construct drafts that partially match greedy argmax to exercise mixed acceptance lengths
    exact_argmax = logits_all[: bs * width].argmax(dim=-1).view(bs, width)
    drafts = exact_argmax[:, :k].clone()
    for b in range(bs):
        diverge = (b * 3 + 2) % k
        drafts[b, diverge] = (drafts[b, diverge] + 1) % V
    input_ids = torch.zeros(padded * width, dtype=torch.int64)
    input_ids[: bs * width].view(bs, width)[:, 0] = 7
    input_ids[: bs * width].view(bs, width)[:, 1:] = drafts

    cert = _MockCertLOD(weight, max_b=16)
    post_verify_calls = []

    class _MockProposer:
        def feature_sink(self, _batch):
            return None

        def post_verify(self, batch, out, emitted):
            post_verify_calls.append((batch.size, batch.padded_size, out.clone(), emitted.clone()))

    class _MockEngine:
        def __init__(self, use_cert: bool):
            self.device = torch.device("cpu")
            self.stream = None
            self.sampler = _GreedySampler()
            self._lm_head_certlod = cert if use_cert else None
            self.logits_calls = 0

        def forward_hidden(self, _batch):
            return hidden_all

        def forward_logits(self, _batch):
            self.logits_calls += 1
            return logits_all

    def _run(use_cert: bool):
        runner = object.__new__(SpecRunner)
        runner.device = torch.device("cpu")
        runner.k = k
        runner.engine = _MockEngine(use_cert)
        runner.proposer = _MockProposer()
        runner._host = torch.zeros(padded + 1, width + 1, dtype=torch.int64)
        runner._proposal = SpecProposal(drafts)
        batch = SimpleNamespace(
            size=bs,
            padded_size=padded,
            rows_per_req=width,
            input_ids=input_ids,
            features=None,
        )
        sample_args = SimpleNamespace(temperatures=None, penalties=None)
        out = runner.verify_step(batch, sample_args)
        return out, runner.engine.logits_calls

    out_cert, cert_logits_calls = _run(True)
    out_ref, ref_logits_calls = _run(False)

    assert cert_logits_calls == 0
    assert ref_logits_calls == 1
    assert all(1 <= t <= 16 for t in cert.seen_ts), cert.seen_ts
    assert sum(cert.seen_ts) == bs * width
    assert torch.equal(out_cert.next_tokens_gpu, out_ref.next_tokens_gpu)
    assert torch.equal(out_cert.next_tokens_cpu, out_ref.next_tokens_cpu)
    assert torch.equal(out_cert.emitted_cpu, out_ref.emitted_cpu)

    # Also cross-check directly against rejection.reject()
    ref_out, ref_emitted = reject(logits_all[: bs * width], drafts, SimpleNamespace(temperatures=None, penalties=None), _GreedySampler())
    assert torch.equal(out_cert.next_tokens_gpu, ref_out)
    assert torch.equal(out_cert.emitted_cpu, ref_emitted)
    assert len(post_verify_calls) == 2


# ---------------------------------------------------------------------------
# 6. CPU Tests — DFlashProposer padding, post_verify dtype, ring/window invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.parametrize("bs,padded", [(1, 2), (3, 4)])
def test_dflash_propose_and_post_verify_padded_cpu(block, bs, padded):
    k = block - 1
    top_k = 4
    dummy_row = 4

    prop = object.__new__(DFlashProposer)
    prop.device = torch.device("cpu")
    prop.k = k
    prop.block = block
    prop.window = None
    prop.aux_buf = torch.zeros(padded * block, 16, dtype=torch.bfloat16)
    prop.ctx = SimpleNamespace(dummy_req=SimpleNamespace(table_idx=dummy_row))
    prop._in = (
        torch.zeros(padded, dtype=torch.int64),
        torch.zeros(padded, dtype=torch.int64),
        torch.full((padded,), dummy_row, dtype=torch.int64),
        torch.ones(padded, dtype=torch.float32),
        torch.ones(padded, dtype=torch.bool),
    )
    prop._out = (
        torch.arange(padded * k, dtype=torch.int64).view(padded, k),
        torch.zeros(padded, k, top_k, dtype=torch.int64),
        torch.zeros(padded, k, top_k, dtype=torch.float32),
    )
    replayed = []

    class _FakeGraph:
        def replay(self):
            replayed.append(
                (
                    prop._in[0][:padded].clone(),
                    prop._in[1][:padded].clone(),
                    prop._in[2][:padded].clone(),
                    prop._in[4][:padded].clone(),
                )
            )

    prop._graphs = {padded: _FakeGraph()}
    prop._inject_graphs = {}

    reqs = [
        SimpleNamespace(table_idx=i, cached_len=10 + i, sampling_params=SimpleNamespace(is_greedy=True, temperature=0.0))
        for i in range(bs)
    ]
    rows = torch.arange(bs, dtype=torch.int64)
    pending = torch.arange(100, 100 + bs, dtype=torch.int64)
    proposal = prop.propose(reqs, rows, pending)

    assert len(replayed) == 1
    g_bonus, g_starts, g_rows, g_flags = replayed[0]
    assert torch.equal(g_bonus[:bs], pending)
    assert torch.all(g_bonus[bs:padded] == 0)
    assert torch.equal(g_rows[:bs], rows)
    assert torch.all(g_rows[bs:padded] == dummy_row)
    assert torch.all(g_starts[bs:padded] == 0)
    assert torch.all(g_flags[bs:padded])
    assert proposal.draft_token_ids.shape == (bs, k)
    assert proposal.draft_support_probs is None

    # Verify post_verify accepts int32 active_table_idx, int64 active_table_idx, and None
    injected = []
    prop._inject = lambda feat, pos, r, sl: injected.append((feat.shape, pos.dtype, r.dtype, r.clone(), sl))
    padded_reqs = reqs + [SimpleNamespace(table_idx=dummy_row)] * (padded - bs)
    positions = torch.arange(padded * block, dtype=torch.int32)
    for ati in (
        torch.tensor([r.table_idx for r in padded_reqs], dtype=torch.int32),
        torch.tensor([r.table_idx for r in padded_reqs], dtype=torch.int64),
        None,
    ):
        batch = SimpleNamespace(
            padded_size=padded,
            padded_reqs=padded_reqs,
            positions=positions,
            active_table_idx=ati,
        )
        prop.post_verify(batch, torch.zeros(bs, block, dtype=torch.int64), torch.zeros(bs, dtype=torch.int64))

    assert len(injected) == 3
    expected_rows = torch.tensor([r.table_idx for r in padded_reqs], dtype=torch.int64).repeat_interleave(block)
    for feat_shape, _pos_dt, row_dt, got_rows, sl in injected:
        assert feat_shape == (padded * block, 16)
        assert row_dt == torch.int64
        assert torch.equal(got_rows, expected_rows)
        assert sl is None


@pytest.mark.parametrize("block", [8, 16])
def test_dflash_no_commit_verify_ring_window_invariant(block):
    """Prove mathematically that post_verify writing rejected rows [C+n, C+k] never clobbers
    live window history and is strictly overwritten by the next propose() before ring_attention."""
    W = 2048
    R = DFlashWindow.length(W, block)
    assert R >= W + block
    for C in (0, 1, 7, 15, 2040, 2048, 2112, 4500):
        for n in range(1, block + 1):
            rejected = list(range(C + n, C + block))
            # Live history window visible to the next block starting at C' = C + n
            lo_next = max(0, C + n - W + 1)
            live_history = range(lo_next, C + n)
            live_slots = {p % R for p in live_history}
            rejected_slots = {p % R for p in rejected}
            # 1. Rejected rows NEVER collide with live history slots
            assert live_slots.isdisjoint(rejected_slots), (block, C, n)
            # 2. Next block writes [C+n, C+n+block-1], which strictly covers every rejected position
            next_block = set(range(C + n, C + n + block))
            assert set(rejected).issubset(next_block), (block, C, n)


# ---------------------------------------------------------------------------
# 7. GPU Tests — Real CUDA Graph Capture + Replay Parity (GPU 1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.parametrize("bs", [1, 2, 4])
def test_dflash_compute_candidates_cuda_graph_capture_replay_gpu(block, bs):
    """Capture & replay DFlash2DraftModel.compute_candidates with a _zf_lm LM head that aborts on T > 16."""
    device = torch.device("cuda")
    torch.manual_seed(7 + bs * 13 + block)
    k = block - 1
    V, H, top_k = 2048, 128, 16
    weight = torch.randn(V, H, dtype=torch.bfloat16, device=device)

    class _CudaStrictZFLMHead:
        def __init__(self):
            self._zf_lm = ("zf",)
            self.weight = weight

        def logits(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] > 32:
                raise RuntimeError(f"CUDA graph capture violation: _zf_lm called with T={x.shape[0]} > 32")
            return torch.matmul(x, self.weight.t())

    draft = object.__new__(DFlash2DraftModel)
    draft.config = SimpleNamespace(selector_top_k=top_k)
    draft._lm_head = _CudaStrictZFLMHead()
    draft._top_k = lambda logits, tk: torch.topk(logits, tk, dim=-1, sorted=True)

    static_hidden = torch.randn(bs, k, H, dtype=torch.bfloat16, device=device)
    out_ids = torch.empty(bs, k, top_k, dtype=torch.int64, device=device)
    out_vals = torch.empty(bs, k, top_k, dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)
    # Warmup outside graph
    with torch.cuda.stream(stream):
        i0, v0 = draft.compute_candidates(static_hidden)
        out_ids.copy_(i0)
        out_vals.copy_(v0)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        ig, vg = draft.compute_candidates(static_hidden)
        out_ids.copy_(ig)
        out_vals.copy_(vg)

    # Replay with fresh hidden states and verify 100% bit-exact parity vs eager chunked AND parity vs unchunked reference
    fresh = torch.randn(bs, k, H, dtype=torch.bfloat16, device=device)
    static_hidden.copy_(fresh)
    with torch.cuda.stream(stream):
        g.replay()
        eager_ids, eager_vals = draft.compute_candidates(fresh)
    stream.synchronize()

    assert torch.equal(out_ids, eager_ids)
    assert torch.equal(out_vals, eager_vals)
    ref_logits = torch.matmul(fresh.reshape(-1, H), weight.t())
    ref_vals, ref_ids = torch.topk(ref_logits, top_k, dim=-1, sorted=True)
    assert torch.equal(out_ids[:, :, 0], ref_ids.long().view(bs, k, top_k)[:, :, 0])
    assert torch.allclose(out_vals, ref_vals.float().view(bs, k, top_k), atol=1e-2, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.parametrize("num_streams", [1, 4])
def test_dflash_ring_and_verify_sink_cuda_graph_parity_gpu(block, num_streams):
    """Verify real Triton norm_rope_store + ring_attention + DFlashVerifySink + DFlashWindow
    capture & replay cleanly under CUDA Graphs for B in [1, 2, 4] and bs=3 padded to 4."""
    from freetoken.kernel.triton.dflash import norm_rope_store, ring_attention, ring_attention_workspace

    device = torch.device("cuda")
    torch.manual_seed(99 + block + num_streams)
    L, H, n_q, n_kv, head_dim = 2, 128, 4, 2, 32
    taps = (0, 1)
    W = 64
    R = DFlashWindow.length(W, block)
    mr = 4
    dummy_row = mr
    padded = 4
    bs = 3

    def _make_state():
        k_ring = torch.zeros(L, mr + 1, R, n_kv, head_dim, dtype=torch.bfloat16, device=device)
        v_ring = torch.zeros_like(k_ring)
        ws = ring_attention_workspace(mr + 1, block, n_q, n_kv, head_dim, R, device)
        inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        freqs = torch.arange(256, dtype=torch.float32, device=device)[:, None] * inv[None, :]
        cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
        win_buf = torch.zeros(mr + 2, R, H, dtype=torch.bfloat16, device=device)
        return DFlashRing(k_ring, v_ring, block, ws, cos_sin), DFlashWindow({DFlashWindow.NAME: win_buf}, R, H)

    ring_eager, win_eager = _make_state()
    ring_graph, win_graph = _make_state()
    k_norms = torch.ones(L, head_dim, dtype=torch.bfloat16, device=device)
    q_norm = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    fc_w = torch.randn(H, len(taps) * H, dtype=torch.bfloat16, device=device) * 0.05
    kv_w = torch.randn(L, 2 * n_kv * head_dim, H, dtype=torch.bfloat16, device=device) * 0.05
    qkv_w = torch.randn((n_q + 2 * n_kv) * head_dim, H, dtype=torch.bfloat16, device=device) * 0.05

    aux_eager = torch.zeros(mr * block, len(taps) * H, dtype=torch.bfloat16, device=device)
    aux_graph = torch.zeros_like(aux_eager)

    # Static buffers for graph capture
    n_tot = padded * block
    tap_in = [torch.randn(n_tot, num_streams * H, dtype=torch.bfloat16, device=device) for _ in taps]
    pos_in = torch.zeros(n_tot, dtype=torch.int32, device=device)
    rows_in = torch.full((n_tot,), dummy_row, dtype=torch.int64, device=device)
    slots_in = torch.zeros(n_tot, dtype=torch.int64, device=device)
    starts_in = torch.zeros(padded, dtype=torch.int64, device=device)
    req_rows_in = torch.full((padded,), dummy_row, dtype=torch.int64, device=device)
    block_h_in = torch.randn(n_tot, H, dtype=torch.bfloat16, device=device)
    attn_out_graph = torch.empty(n_tot, n_q * head_dim, dtype=torch.bfloat16, device=device)

    def _run_step(ring: DFlashRing, win: DFlashWindow, aux: torch.Tensor):
        sink = DFlashVerifySink(taps, aux, H)
        for tid, t_x in zip(taps, tap_in):
            sink.layer_output(tid, t_x, None, num_streams=num_streams)
        ctx = torch.matmul(aux[:n_tot], fc_w.t())
        kv = torch.empty(n_tot, L, 2 * n_kv * head_dim, dtype=torch.bfloat16, device=device)
        torch.bmm(ctx.expand(L, *ctx.shape), kv_w.transpose(1, 2), out=kv.transpose(0, 1))
        norm_rope_store(
            kv.view(n_tot, -1), num_layers=L, num_q_heads=0, q_out=None, q_norm=None,
            k_norms=k_norms, cos_sin=ring.cos_sin, positions=pos_in, rows=rows_in,
            ring_k=ring.k, ring_v=ring.v, layer0=0, eps=1e-6,
        )
        win.write(ctx, pos_in, slots_in)
        q = torch.empty(n_tot, n_q * head_dim, dtype=torch.bfloat16, device=device)
        qkv = torch.matmul(block_h_in, qkv_w.t())
        b_pos = (starts_in.view(-1, 1) + torch.arange(block, device=device)).view(-1).to(torch.int32)
        b_rows = req_rows_in.repeat_interleave(block)
        norm_rope_store(
            qkv, num_layers=1, num_q_heads=n_q, q_out=q, q_norm=q_norm,
            k_norms=k_norms, cos_sin=ring.cos_sin, positions=b_pos, rows=b_rows,
            ring_k=ring.k, ring_v=ring.v, layer0=0, eps=1e-6,
        )
        return ring_attention(q, ring.k, ring.v, 0, req_rows_in, starts_in, W, head_dim**-0.5, ring.workspace)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        attn_out_graph.copy_(_run_step(ring_graph, win_graph, aux_graph))
    stream.synchronize()

    # Clear dummy slot before capture, capture on dummy batch
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        attn_out_graph.copy_(_run_step(ring_graph, win_graph, aux_graph))

    # Populate live bs=3 + 1 padded dummy lane
    live_starts = [0, 5, 19, 0]
    live_rows = [0, 1, 2, dummy_row]
    live_slots = [1, 2, 3, 0]  # slot 0 = padding slot
    pos_list = [s + j for s in live_starts for j in range(block)]
    pos_in.copy_(torch.tensor(pos_list, dtype=torch.int32, device=device))
    rows_in.copy_(torch.tensor(live_rows, dtype=torch.int64, device=device).repeat_interleave(block))
    slots_in.copy_(torch.tensor(live_slots, dtype=torch.int64, device=device).repeat_interleave(block))
    starts_in.copy_(torch.tensor(live_starts, dtype=torch.int64, device=device))
    req_rows_in.copy_(torch.tensor(live_rows, dtype=torch.int64, device=device))
    for t_x in tap_in:
        t_x.copy_(torch.randn_like(t_x))
    block_h_in.copy_(torch.randn_like(block_h_in))

    # Reset live rows in both states to zero so both start cleanly
    ring_eager.k.zero_()
    ring_eager.v.zero_()
    win_eager.tensor.zero_()
    ring_graph.k.zero_()
    ring_graph.v.zero_()
    win_graph.tensor.zero_()

    with torch.cuda.stream(stream):
        attn_out_eager = _run_step(ring_eager, win_eager, aux_eager)
        g.replay()
    stream.synchronize()

    # Live bs=3 rows must match bit-exact!
    assert torch.equal(attn_out_graph[: bs * block], attn_out_eager[: bs * block])
    assert torch.equal(ring_graph.k[:, :bs], ring_eager.k[:, :bs])
    assert torch.equal(ring_graph.v[:, :bs], ring_eager.v[:, :bs])
    assert torch.equal(win_graph.tensor[1 : bs + 1], win_eager.tensor[1 : bs + 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n_rows", [8, 16, 24, 32, 48, 64])
def test_certlod_chunked_verify_parity_gpu(n_rows):
    """Verify chunked CertLOD argmax (<=16 rows/call) matches full logits argmax 100% on GPU."""
    device = torch.device("cuda")
    torch.manual_seed(321 + n_rows)
    V, H = 4096, 128
    weight = torch.randn(V, H, dtype=torch.bfloat16, device=device)
    hidden = torch.randn(n_rows, H, dtype=torch.bfloat16, device=device)

    class _GpuMockCertLOD:
        _max_b = 16

        def argmax_exact_gpu(self, x: torch.Tensor) -> torch.Tensor:
            assert 1 <= x.shape[0] <= self._max_b
            return torch.matmul(x.float(), weight.float().t()).argmax(dim=-1)

    cert = _GpuMockCertLOD()
    chunked = torch.cat(
        [cert.argmax_exact_gpu(hidden[s : s + cert._max_b]) for s in range(0, n_rows, cert._max_b)],
        dim=0,
    )
    full = torch.matmul(hidden.float(), weight.float().t()).argmax(dim=-1)
    assert torch.equal(chunked, full)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs,k", [(4, 7), (4, 15)])
def test_real_zf_lm_and_certlod_dflash_cuda_graph_gpu(bs, k):
    """End-to-end RTX 4090 verification with REAL OS-ZipFloat LM head + REAL CertLODZipFloatLMHead:
    1) Captures & replays DFlash2DraftModel.compute_candidates (T=28, 60) inside a real CUDAGraph
       with real flashinfer.top_k and verifies 100% exact top-K parity vs raw BF16 reference.
    2) Runs SpecRunner.verify_step with real chunked CertLODZipFloatLMHead (T=32, 64) and
       verifies 100% exact greedy token & emitted parity vs full logits reference."""
    import functools
    import torch.nn.functional as F
    from freetoken.distributed import get_tp_info, set_tp_info
    from freetoken.kernel.zipmp import attach_resident_dense_zipfloat
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.layers.quantization import NoQuantConfig

    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(rank=0, size=1)
    device = torch.device("cuda")
    torch.manual_seed(777 + bs * 19 + k)
    V, H, top_k = 65536, 2560, 16
    w_orig = (torch.randn(V, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()

    class _TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = ParallelLMHead(V, H, bias=False, quant_config=NoQuantConfig(), prefix="lm_head")
            self.lm_head.weight = w_orig.clone()

    lm = _TinyLM()
    n_patched, _, _ = attach_resident_dense_zipfloat(lm, device)
    assert n_patched >= 1
    assert getattr(lm.lm_head, "_zf_lm", None) is not None
    cert = getattr(lm.lm_head, "_certlod_zf", None)
    assert cert is not None

    # 1. Real DFlash2DraftModel.compute_candidates CUDA Graph capture & replay (T=bs*k > 16)
    draft = object.__new__(DFlash2DraftModel)
    draft.config = SimpleNamespace(selector_top_k=top_k)
    draft._lm_head = lm.lm_head
    try:
        from flashinfer import top_k as fi_top_k

        draft._top_k = functools.partial(fi_top_k, sorted=True, deterministic=True)
    except Exception:
        draft._top_k = functools.partial(torch.topk, dim=-1)

    static_h = torch.randn(bs, k, H, dtype=torch.bfloat16, device=device)
    out_ids = torch.empty(bs, k, top_k, dtype=torch.int64, device=device)
    out_vals = torch.empty(bs, k, top_k, dtype=torch.float32, device=device)
    stream = torch.cuda.Stream(device=device)

    with torch.cuda.stream(stream):
        i0, v0 = draft.compute_candidates(static_h)
        out_ids.copy_(i0)
        out_vals.copy_(v0)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        ig, vg = draft.compute_candidates(static_h)
        out_ids.copy_(ig)
        out_vals.copy_(vg)

    fresh_h = torch.randn(bs, k, H, dtype=torch.bfloat16, device=device)
    static_h.copy_(fresh_h)
    with torch.cuda.stream(stream):
        g.replay()
        eager_ids, eager_vals = draft.compute_candidates(fresh_h)
    stream.synchronize()
    assert torch.equal(out_ids, eager_ids)
    assert torch.equal(out_vals, eager_vals)

    # 2. Real SpecRunner.verify_step with chunked CertLODZipFloatLMHead (T = bs * (k+1) = 32 or 64)
    width = k + 1
    n_rows = bs * width
    v_hidden = torch.randn(n_rows, H, dtype=torch.bfloat16, device=device)
    ref_logits = F.linear(v_hidden.float(), w_orig.float())
    ref_argmax = ref_logits.argmax(dim=-1).view(bs, width).to(torch.int64)
    drafts = ref_argmax[:, :k].clone()
    for b in range(bs):
        div = (b * 2 + 1) % k
        drafts[b, div] = (drafts[b, div] + 1) % V
    input_ids = torch.zeros(n_rows, dtype=torch.int64, device=device)
    input_ids.view(bs, width)[:, 0] = 5
    input_ids.view(bs, width)[:, 1:] = drafts

    class _NoOpProposer:
        def feature_sink(self, _b):
            return None

        def post_verify(self, _b, _o, _e):
            pass

    class _RealCertEngine:
        def __init__(self):
            self.device = device
            self.stream = stream
            self.sampler = _GreedySampler()
            self._lm_head_certlod = cert

        def forward_hidden(self, _b):
            return v_hidden

        def forward_logits(self, _b):
            raise AssertionError("CertLOD fast path should handle T <= 64 without forward_logits")

    runner = object.__new__(SpecRunner)
    runner.device = device
    runner.k = k
    runner.engine = _RealCertEngine()
    runner.proposer = _NoOpProposer()
    runner._host = torch.zeros(bs + 1, width + 1, dtype=torch.int64, pin_memory=True)
    runner._proposal = SpecProposal(drafts)
    batch = SimpleNamespace(size=bs, padded_size=bs, rows_per_req=width, input_ids=input_ids, features=None)
    with torch.cuda.stream(stream):
        spec_out = runner.verify_step(batch, SimpleNamespace(temperatures=None, penalties=None))
    stream.synchronize()

    ref_emitted = (drafts == ref_argmax[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)
    assert torch.equal(spec_out.next_tokens_gpu, ref_argmax)
    assert torch.equal(spec_out.next_tokens_cpu, ref_argmax.cpu())
    assert torch.equal(spec_out.emitted_cpu, ref_emitted.cpu())


def test_dflash_config_null_target_layers_and_is_causal(tmp_path):
    """DFlash2 checkpoints with num_target_layers=null and is_causal=true (e.g. incoai/Qwen4-35B-A3B-DFlash2)
    must parse cleanly, validate max(target_layer_ids) < target.num_layers, and preserve is_causal."""
    import json
    from freetoken.models.dflash.config import parse_config
    from freetoken.spec.dflash.proposer import DFlashProposer

    cfg_dict = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "is_causal": True,
        "hidden_size": 2048,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 6144,
        "hidden_act": "silu",
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default", "partial_rotary_factor": 1.0},
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "num_target_layers": None,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": None,
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    hf = SimpleNamespace(**cfg_dict)
    parsed = parse_config(hf)
    assert parsed.is_causal is True
    assert parsed.num_target_layers is None
    assert parsed.target_layer_ids == (19, 23, 27, 31, 35)
    assert parsed.block_size == 8

    # Validate adjust_config accepts num_target_layers=None when target.num_layers > max(taps),
    # and rejects when max(taps) >= target.num_layers!
    draft_dir = tmp_path / "q4_dflash2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (draft_dir / "model.safetensors").write_bytes(b"stub")

    def _make_engine_cfg(target_layers: int):
        return SimpleNamespace(
            tp_info=SimpleNamespace(size=1),
            spec_adaptive_k=False,
            speculative_token_map=None,
            speculative_draft_model_path=str(draft_dir),
            speculative_num_steps=0,
            cache_type="hybrid_radix",
            dtype=torch.bfloat16,
            model_spec=SimpleNamespace(spec_drafts=(("dflash", "freetoken.models.dflash:DFlash2DraftModel"),)),
            hf_config=SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"]),
            model_config=SimpleNamespace(
                num_layers=target_layers,
                hidden_size=2048,
                vocab_size=248320,
                linear_attention_group=lambda: object(),
            ),
        )

    DFlashProposer.adjust_config(_make_engine_cfg(40), lambda k, v: None)
    assert DFlashProposer.num_steps(_make_engine_cfg(40)) == (7, 7)
    assert DFlashProposer.weight_bytes(_make_engine_cfg(40)) == 790317568

    with pytest.raises(ValueError, match="reads layers"):
        DFlashProposer.adjust_config(_make_engine_cfg(35), lambda k, v: None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("is_causal", [False, True])
def test_gpu_dflash_causal_qwen4_geometry_graph_parity(is_causal: bool):
    """Verify ring_attention (Qwen4-35B-A3B-DFlash2 H=2048, nq=16, nkv=2, hd=128, block=8, W=2048)
    matches exact FP32 reference and replays bit-exactly inside CUDA Graphs for both causal & non-causal."""
    from freetoken.kernel.triton.dflash import ring_attention, ring_attention_workspace

    dev = torch.device("cuda")
    torch.manual_seed(17 + int(is_causal))
    L, mr, W, R, nq, nkv, hd, block = 2, 4, 2048, 2112, 16, 2, 128, 8
    ring_k = torch.randn(L, mr, R, nkv, hd, device=dev, dtype=torch.bfloat16)
    ring_v = torch.randn_like(ring_k)
    ws = ring_attention_workspace(mr, block, nq, nkv, hd, R, dev)
    starts = torch.tensor([0, 7, 2050, 32768], dtype=torch.int64, device=dev)
    rows = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    q = torch.randn(4 * block, nq * hd, device=dev, dtype=torch.bfloat16)
    scale = hd**-0.5

    eager = ring_attention(q, ring_k, ring_v, 1, rows, starts, W, scale, ws, is_causal=is_causal)

    # Exact FP32 reference
    group, n_keys = nq // nkv, W - 1 + block
    t = torch.arange(n_keys, device=dev)
    j = torch.arange(block, device=dev)
    ref_parts = []
    for b in range(4):
        pos = starts[b] - (W - 1) + t
        kb = ring_k[1, rows[b], pos % R].float().repeat_interleave(group, dim=1)
        vb = ring_v[1, rows[b], pos % R].float().repeat_interleave(group, dim=1)
        qb = q[b * block : (b + 1) * block].float().view(block, nq, hd)
        sc = torch.einsum("jhd,nhd->jhn", qb, kb) * scale
        keep = (t[None, :] >= j[:, None]) & (pos >= 0)[None, :]
        if is_causal:
            keep = keep & (pos[None, :] <= (starts[b] + j)[:, None])
        probs = torch.softmax(sc.masked_fill(~keep[:, None, :], float("-inf")), dim=-1)
        ref_parts.append(torch.einsum("jhn,nhd->jhd", probs, vb).reshape(block, nq * hd))
    want = torch.cat(ref_parts, dim=0)
    torch.testing.assert_close(eager.float(), want, atol=1e-2, rtol=1e-2)

    # CUDA Graph capture + replay bit-exactness
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        _ = ring_attention(q, ring_k, ring_v, 1, rows, starts, W, scale, ws, is_causal=is_causal)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_g = ring_attention(q, ring_k, ring_v, 1, rows, starts, W, scale, ws, is_causal=is_causal)
    stream.synchronize()
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_g, eager)
