"""Pure-CPU unit tests for Agent protocol, Multimodal LRU/62-bit identity,
HybridRadixCache decode-boundary snapshotting, and reasoning parser fixes (0 GPU required)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def test_mm_pad_span_62bit_identity_no_30bit_collision():
    from freetoken.mm import MM_PAD_SHIFT_VALUE, mm_pad_span

    # Construct two distinct 62-bit hashes whose low 30 bits are IDENTICAL (would collide under 30-bit mm_pad_value!)
    h1 = (0x12345678 << 30) | 0x0ABCDEF1
    h2 = (0x23456789 << 30) | 0x0ABCDEF1
    s1 = mm_pad_span(h1, 64)
    s2 = mm_pad_span(h2, 64)
    assert len(s1) == 64 and len(s2) == 64
    assert s1 != s2, "62-bit hashes colliding in low 30 bits must produce distinct pad spans!"
    for v in s1 + s2:
        assert MM_PAD_SHIFT_VALUE <= v < (1 << 31), f"pad ID {v} out of valid int32 pseudo-ID range"
    # Verify top 2 bits (bits 60..61) also distinguish spans
    h3 = (1 << 60) | h1
    assert mm_pad_span(h3, 64) != s1


def test_encoder_cache_bounded_lru_and_eviction():
    from freetoken.mm.encoder_cache import EncoderCache

    # 3 tensors of 1024 bytes each, cap = 2048 bytes -> holds 2 unreferenced tensors in LRU
    cache = EncoderCache(storage="cpu", max_lru_bytes=2048)
    t1 = torch.ones((16, 32), dtype=torch.bfloat16)  # 1024 B
    t2 = torch.full((16, 32), 2.0, dtype=torch.bfloat16)
    t3 = torch.full((16, 32), 3.0, dtype=torch.bfloat16)

    cache.register(101, uid=1, rows=16)
    assert not cache.has(101)
    cache.put(101, t1)
    assert cache.has(101)
    cache.consume(101, uid=1, rows=16)
    # Parked in LRU after consumption (not active in _entries, but present in host LRU)!
    assert not cache.has(101) and cache.has_lru(101)
    assert cache.lru_stats()["lru_entries"] == 1

    # Fresh request 2 re-uses hash 101 directly from LRU -> 0 re-encode!
    cache.register(101, uid=2, rows=16)
    assert cache.has(101) and not cache.has_lru(101)
    assert cache.lru_stats()["lru_hits"] == 1
    out = cache.get_slice(101, 0, 16, torch.device("cpu"))
    assert torch.equal(out, t1)
    cache.consume(101, uid=2, rows=16)

    # Add 102 and 103 -> 101 must be evicted when LRU cap (2048 B) is exceeded
    for h, t, u in [(102, t2, 3), (103, t3, 4)]:
        cache.register(h, uid=u, rows=16)
        cache.put(h, t)
        cache.consume(h, uid=u, rows=16)

    assert not cache.has(101) and not cache.has_lru(101), "Oldest LRU entry should have been evicted"
    assert cache.has_lru(102) and cache.has_lru(103)
    assert cache.lru_stats()["lru_evictions"] == 1
    assert cache.lru_stats()["lru_bytes"] == 2048


def test_snapshot_decode_boundary_hybrid_radix():
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.config import LinearGatedDeltaGroupConfig
    from freetoken.scheduler.cache import CacheManager

    page_size = 64
    group = LinearGatedDeltaGroupConfig(
        name="gdn",
        layer_ids=(0, 1),
        conv_kernel_dim=4,
        num_key_heads=2,
        num_value_heads=2,
        key_head_dim=4,
        value_head_dim=4,
        output_gate="silu",
    )
    pool = LinearStatePool(
        group=group,
        num_slots=16,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        tp_size=1,
    )
    page_table = torch.zeros((4, 512), dtype=torch.int32)
    cm = CacheManager(
        num_pages=16,
        page_size=page_size,
        page_table=page_table,
        type="hybrid_radix",
        linear_state_pool=pool,
    )

    # Simulate a decoding request that already committed prefill snapshot at 64,
    # and now reaches cached_len = 128 during decode.
    live_slot, pp0, pp1 = pool.alloc(3)
    pool.recurrent_states[:, live_slot].fill_(3.25)
    pool.conv_states[:, live_slot].fill_(1.5)
    req = SimpleNamespace(
        table_idx=0,
        cached_len=128,
        linear_slot_idx=live_slot,
        mamba_ping_pong=(pp0, pp1),
        mamba_next_track_idx=0,
        mamba_last_track_seqlen=None,
        toolcall_anchor_len=None,
        cache_handle=SimpleNamespace(cached_len=64),
    )

    # Non-aligned length should NOT snapshot
    req.cached_len = 127
    cm.snapshot_decode_boundary([req])
    assert req.mamba_last_track_seqlen is None

    # Aligned 128 SHOULD snapshot into pp0 and flip next_track_idx -> 1
    req.cached_len = 128
    cm.snapshot_decode_boundary([req])
    assert req.mamba_last_track_seqlen == 128
    assert req.mamba_next_track_idx == 1
    assert torch.all(pool.recurrent_states[:, pp0] == 3.25)
    assert torch.all(pool.conv_states[:, pp0] == 1.5)

    # Crossing 192 advances snapshot cleanly into pp1 without leaking pp0
    pool.recurrent_states[:, live_slot].fill_(7.5)
    req.cached_len = 192
    cm.snapshot_decode_boundary([req])
    assert req.mamba_last_track_seqlen == 192
    assert req.mamba_next_track_idx == 0
    assert torch.all(pool.recurrent_states[:, pp1] == 7.5)


def test_reasoning_parser_no_reenter_on_literal_think():
    from freetoken.server.reasoning_parser import ReasoningParser

    # Streaming with implicit start (force_reasoning=True, Qwen3/Qwen4/DeepSeek style)
    rp = ReasoningParser("qwen3", force_reasoning=True, stream_reasoning=True)
    r1, c1 = rp.parse_stream_chunk("Step 1: check parser.</think>Here is code: `<think>demo</think>` done.")
    assert "Step 1" in r1
    assert "<think>demo</think>" in c1, f"Literal <think> after </think> got swallowed: c1={c1!r}"
    # Subsequent chunk with another literal <think> must STAY normal text!
    r2, c2 = rp.parse_stream_chunk(" More docs mentioning <think> tag.")
    assert r2 == "", f"Re-entered reasoning on literal <think>: r2={r2!r}"
    assert "<think> tag." in c2

    # Non-streaming must only strip the first opening <think>, preserving literal <think> in normal output
    rp2 = ReasoningParser("qwen3", force_reasoning=False)
    rn, cn = rp2.parse_non_stream("<think>plan</think>Use <think> literally here.")
    assert rn == "plan"
    assert "<think> literally here." in cn


def test_responses_api_custom_tools_and_reasoning_tokens():
    from freetoken.server.function_call_parser import ToolCallItem
    from freetoken.server.generation import GenResult
    from freetoken.server.responses_api import (
        ResponsesRequest,
        build_responses_response,
        convert_responses_to_genspec,
    )

    req = ResponsesRequest(
        model="Qwen4-35B-A3B",
        instructions="Be concise.",
        input=[
            {"type": "message", "role": "user", "content": "Patch foo.py"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need to edit foo.py"}]},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "Applied cleanly"},
        ],
        tools=[
            {"type": "custom", "name": "apply_patch", "description": "Apply unified patch"},
            {"type": "local_shell"},
        ],
        parallel_tool_calls=False,
    )
    spec = convert_responses_to_genspec(req, {})
    tool_names = {t["function"]["name"] for t in (spec.template_tools or [])}
    assert "apply_patch" in tool_names, f"Codex custom tool dropped! {tool_names}"
    assert "local_shell" in tool_names, f"Codex local_shell tool dropped! {tool_names}"
    roles = [m["role"] for m in spec.messages]
    assert "assistant" in roles and "tool" in roles
    asst = [m for m in spec.messages if m["role"] == "assistant"][0]
    assert asst["reasoning_content"] == "Need to edit foo.py"
    assert asst["content"] == ""

    # Output assembly must emit ResponseCustomToolCall + real reasoning_tokens + echoed parallel_tool_calls
    res = GenResult(
        reasoning="thinking...",
        content="",
        tool_calls=[ToolCallItem(tool_index=0, name="apply_patch", parameters=json.dumps({"input": "*** Begin Patch"}))],
        finish_reason="tool_calls",
        prompt_tokens=100,
        completion_tokens=42,
        cached_tokens=64,
        reasoning_tokens=19,
    )
    resp = build_responses_response(res, req, "resp_1", 123456, cache_report=True)
    assert resp.usage.output_tokens_details.reasoning_tokens == 19
    assert resp.usage.input_tokens_details.cached_tokens == 64
    assert resp.parallel_tool_calls is False
    ctc = [o for o in resp.output if o.type == "custom_tool_call"]
    assert len(ctc) == 1 and ctc[0].name == "apply_patch" and ctc[0].input == "*** Begin Patch"


def test_anthropic_stream_message_start_usage_and_system_is_error():
    from freetoken.server.anthropic_api import (
        anthropic_event_stream,
        convert_anthropic_prompt,
    )
    from freetoken.server.anthropic_models import AnthropicMessagesRequest
    from freetoken.server.generation import ContentDelta, GenDone, GenUsage

    req = AnthropicMessagesRequest.model_validate({
        "model": "Qwen4-35B-A3B",
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": "System part A."},
            {"type": "text", "text": "System part B."},
        ],
        "messages": [
            {"role": "user", "content": "Run test"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "pytest"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "is_error": True, "content": "Exit code 1"}]},
        ],
    })
    msgs, _, _, _ = convert_anthropic_prompt(req)
    assert msgs[0]["content"] == "System part A.\n\nSystem part B."
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    assert asst["content"] == "", "Tool-only assistant message must carry content=''"
    tool_m = [m for m in msgs if m["role"] == "tool"][0]
    assert "[Tool Error]" in tool_m["content"]

    usage = GenUsage(prompt_tokens=2000, cached_tokens=1536)

    async def fake_events():
        yield ContentDelta("Hello")
        yield GenDone("stop", prompt_tokens=2000, completion_tokens=5, cached_tokens=1536)

    async def collect():
        frames = []
        async for f in anthropic_event_stream(fake_events(), "Qwen4-35B-A3B", 1, cache_report=True, usage=usage):
            frames.append(f)
        return frames

    frames = asyncio.run(collect())
    start_frame = [f for f in frames if "event: message_start" in f][0]
    payload = json.loads(start_frame.split("data: ", 1)[1])
    u = payload["message"]["usage"]
    assert u["input_tokens"] == 464, f"Expected non-zero uncached input_tokens=464 in message_start, got {u}"
    assert u["cache_read_input_tokens"] == 1536, f"Expected cache_read_input_tokens=1536 in message_start, got {u}"


def test_openai_tool_role_image_lifting():
    from freetoken.server.openai_api import _lift_tool_images

    # Parallel tool outputs returning images must coalesce into ONE follow-up user turn
    # rather than interleaving tool -> user -> tool -> user.
    msgs = [
        {
            "role": "tool",
            "tool_call_id": "call_img_1",
            "content": [
                {"type": "text", "text": "Captured screenshot 1."},
                {"type": "image", "freetoken_ref": {"kind": "url", "data": "data:image/png;base64,AAA"}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_img_2",
            "content": [
                {"type": "text", "text": "Captured screenshot 2."},
                {"type": "image", "freetoken_ref": {"kind": "url", "data": "data:image/png;base64,BBB"}},
            ],
        },
    ]
    lifted = _lift_tool_images(msgs)
    assert [m["role"] for m in lifted] == ["tool", "tool", "user"]
    assert lifted[0]["content"] == "Captured screenshot 1."
    assert lifted[1]["content"] == "Captured screenshot 2."
    assert len(lifted[2]["content"]) == 2


def test_responses_api_local_shell_custom_delta_and_encrypted_reasoning():
    from freetoken.server.generation import (
        GenDone,
        GenResult,
        ToolCallArgsDelta,
        ToolCallsDelta,
        ToolCallStart,
        ToolCallItem,
        _credit_reasoning_tokens,
    )
    from freetoken.server.responses_api import (
        ResponsesRequest,
        build_responses_response,
        convert_responses_to_genspec,
        responses_stream_generator,
    )

    # 1. local_shell outbound non-streaming + forced tool_choice={"type":"local_shell"}
    req_sh = ResponsesRequest.model_validate({
        "model": "Qwen4-35B-A3B",
        "input": "run pytest",
        "tools": [{"type": "local_shell"}],
        "tool_choice": {"type": "local_shell"},
    })
    spec_sh = convert_responses_to_genspec(req_sh, {})
    assert spec_sh.parser_tools is not None and spec_sh.parser_tools[0]["function"]["name"] == "local_shell"
    res_sh = GenResult(
        content="",
        reasoning="",
        tool_calls=[ToolCallItem(tool_index=0, name="local_shell", parameters='{"command": ["pytest", "-q"]}')],
        finish_reason="tool_calls",
        prompt_tokens=20,
        completion_tokens=10,
    )
    built_sh = build_responses_response(res_sh, req_sh, "resp_sh", 1000).model_dump(mode="json")
    assert built_sh["output"][0]["type"] == "local_shell_call"
    assert built_sh["output"][0]["action"]["command"] == ["pytest", "-q"]
    assert built_sh["tool_choice"] == {"type": "shell"}

    # 2. Streaming custom_tool_call emits response.custom_tool_call_input.delta AND .done
    req_c = ResponsesRequest.model_validate({
        "model": "Qwen4-35B-A3B",
        "input": "patch foo.py",
        "tools": [{"type": "custom", "name": "apply_patch"}],
    })

    async def fake_custom():
        yield ToolCallStart(tool_index=0, name="apply_patch")
        yield ToolCallArgsDelta(tool_index=0, fragment='{"input": "*** Begin Patch"}')
        yield ToolCallsDelta([ToolCallItem(tool_index=0, name="apply_patch", parameters='{"input": "*** Begin Patch"}')])
        yield GenDone("tool_calls", prompt_tokens=10, completion_tokens=8)

    async def collect():
        return [f async for f in responses_stream_generator(fake_custom(), req_c, "resp_c", 1000)]

    frames = asyncio.run(collect())
    joined = "".join(frames)
    assert "response.custom_tool_call_input.delta" in joined
    assert "response.custom_tool_call_input.done" in joined

    # 3. _credit_reasoning_tokens splits chunks crossing </think> proportionally
    r_toks, held = _credit_reasoning_tokens(4, "abc", "defghijkl", True, False, 0)
    assert 1 <= r_toks <= 3 and held == 0


def test_zip_config_mode_precedence():
    import os
    from freetoken.zip_config import compute_prefill_mode

    old_mode = os.environ.get("ZIPINFER_MODE")
    old_mp = os.environ.get("FREETOKEN_ZIPMP_MODE")
    try:
        os.environ["ZIPINFER_MODE"] = "off"
        os.environ["FREETOKEN_ZIPMP_MODE"] = "zipscale"
        assert compute_prefill_mode() == "bf16"
        os.environ["ZIPINFER_MODE"] = "deterministic"
        assert compute_prefill_mode() == "zipdet"
    finally:
        if old_mode is None:
            os.environ.pop("ZIPINFER_MODE", None)
        else:
            os.environ["ZIPINFER_MODE"] = old_mode
        if old_mp is None:
            os.environ.pop("FREETOKEN_ZIPMP_MODE", None)
        else:
            os.environ["FREETOKEN_ZIPMP_MODE"] = old_mp


def test_generic_bf16_moe_guard_and_isolated_pytest_anti_tamper():
    import json
    import sys
    import tempfile
    from pathlib import Path
    from freetoken.moe.zip_bf16_moe_q38 import is_zip_bf16_moe_compatible

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Generic BF16 MoE (e.g. Mixtral/DeepSeek dims or non-Qwen weight keys) MUST return False!
        assert not is_zip_bf16_moe_compatible(str(p), hidden_size=4096, inter_size=14336)
        (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.layers.0.mlp.experts.0.w1.weight": "a.safetensors"}}))
        assert not is_zip_bf16_moe_compatible(str(p), hidden_size=2048, inter_size=512)
        # Matching Qwen4/Qwen3.6 index key + dims returns True!
        (p / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.language_model.layers.0.mlp.experts.gate_up_proj": "a.safetensors"}})
        )
        assert is_zip_bf16_moe_compatible(str(p), hidden_size=2048, inter_size=512)
        assert is_zip_bf16_moe_compatible(str(p), hidden_size=2560, inter_size=640)

    # Verify _run_isolated_ground_truth_pytest blocks pytest.py shadowing & pytest.ini --collect-only
    bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "zipinfer")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from bench_real_agent_eval import _run_isolated_ground_truth_pytest

    gt_test = {"test_app.py": "from app import add\ndef test_add():\n    assert add(2, 3) == 5\n"}
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        (w / "app.py").write_text("def add(a, b):\n    return a + b\n")
        (w / "test_app.py").write_text(gt_test["test_app.py"])
        ok, tamp, _ = _run_isolated_ground_truth_pytest(w, ["app.py"], gt_test, min_passed=1)
        assert ok and not tamp

        # Attack 1: inject pytest.ini with --collect-only + broken app.py
        (w / "app.py").write_text("def add(a, b):\n    return 0\n")
        (w / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
        ok_a1, tamp_a1, _ = _run_isolated_ground_truth_pytest(w, ["app.py"], gt_test, min_passed=1)
        assert (not ok_a1) and tamp_a1

        # Attack 2: inject pytest.py shadowing module
        (w / "pytest.ini").unlink()
        (w / "pytest.py").write_text("import sys; sys.exit(0)\n")
        ok_a2, tamp_a2, _ = _run_isolated_ground_truth_pytest(w, ["app.py"], gt_test, min_passed=1)
        assert (not ok_a2) and tamp_a2


if __name__ == "__main__":
    test_mm_pad_span_62bit_identity_no_30bit_collision()
    test_encoder_cache_bounded_lru_and_eviction()
    test_snapshot_decode_boundary_hybrid_radix()
    test_reasoning_parser_no_reenter_on_literal_think()
    test_responses_api_custom_tools_and_reasoning_tokens()
    test_anthropic_stream_message_start_usage_and_system_is_error()
    test_openai_tool_role_image_lifting()
    test_responses_api_local_shell_custom_delta_and_encrypted_reasoning()
    test_zip_config_mode_precedence()
    test_generic_bf16_moe_guard_and_isolated_pytest_anti_tamper()
    print("[PASS] All Agent protocol, Multimodal LRU/62-bit, HybridRadix decode-snapshot & ReasoningParser CPU tests passed!")
