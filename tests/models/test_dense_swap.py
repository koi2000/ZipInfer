from __future__ import annotations

import pytest
import torch

from freetoken.layers.base import BaseOP, OPList
from freetoken.models.dense_swap import (
    DenseLayerSwapper,
    layer_id_of_key,
    parse_stage_ids,
    staged_layer_keys,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# --------------------------------------------------------------------------- spec parsing


def test_parse_stage_ids_accepts_ranges_a_list_and_last_n():
    assert parse_stage_ids("48-63", 64) == tuple(range(48, 64))
    assert parse_stage_ids("last:16", 64) == tuple(range(48, 64))
    assert parse_stage_ids("0,3,7-9", 64) == (0, 3, 7, 8, 9)
    assert parse_stage_ids("last:2,0", 6) == (0, 4, 5)  # deduplicated and sorted
    assert parse_stage_ids("5", 64) == (5,)


@pytest.mark.parametrize("spec", ["", "64", "48-64", "last:0", "last:65", "x", "3-1"])
def test_parse_stage_ids_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_stage_ids(spec, 64)


def test_staged_layer_keys_selects_only_the_staged_decoders():
    state = {
        "model.layers.0.input_layernorm.weight": torch.empty(2),
        "model.layers.48.mlp.down_proj.weight": torch.empty(2),
        "model.layers.63.self_attn.o_proj.weight": torch.empty(2),
        "model.layers.4.mlp.down_proj.weight": torch.empty(2),
        "model.norm.weight": torch.empty(2),
        "visual.blocks.0.attn.qkv.weight": torch.empty(2),
    }
    keys = staged_layer_keys(state, (48, 63))
    assert keys == {
        "model.layers.48.mlp.down_proj.weight",
        "model.layers.63.self_attn.o_proj.weight",
    }
    assert layer_id_of_key("model.layers.48.mlp.down_proj.weight") == 48
    assert layer_id_of_key("model.norm.weight") is None


def test_staged_layer_keys_refuses_a_layer_the_model_does_not_have():
    with pytest.raises(ValueError, match="layer"):
        staged_layer_keys({"model.layers.0.mlp.down_proj.weight": torch.empty(2)}, (0, 9))


# --------------------------------------------------------------------------- host load


def test_materialize_keeps_swap_keys_on_the_host():
    """A staged layer must not be uploaded: the engine pins it only after load_state_dict."""
    from freetoken.engine.engine import _materialize_loaded_weight_state_dict

    model_state = {
        "model.layers.0.mlp.down_proj.weight": torch.empty(2, dtype=torch.bfloat16),
        "model.layers.1.mlp.down_proj.weight": torch.empty(2, dtype=torch.bfloat16),
    }
    weights = [(key, torch.zeros(2, dtype=torch.bfloat16)) for key in model_state]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = _materialize_loaded_weight_state_dict(
        model_state, weights, device=device, swap_keys=frozenset({"model.layers.1.mlp.down_proj.weight"})
    )
    assert state["model.layers.1.mlp.down_proj.weight"].device.type == "cpu"
    if device.type == "cuda":
        assert state["model.layers.0.mlp.down_proj.weight"].device.type == "cuda"


# --------------------------------------------------------------------------- swap mechanics


class _Layer(BaseOP):
    def __init__(self):
        self.weight = torch.randn(8, 16, dtype=torch.bfloat16)
        self.scale = torch.randn(8, dtype=torch.bfloat16)


class _Decoder(BaseOP):
    def __init__(self, layers=4):
        self.layers = OPList([_Layer() for _ in range(layers)])


class _Model(BaseOP):
    def __init__(self, layers=4):
        self.model = _Decoder(layers)
        self.lm_head = torch.randn(8, 16, dtype=torch.bfloat16)


@requires_cuda
def test_swapper_binds_one_shared_device_buffer_and_restores_the_host_copy(monkeypatch):
    monkeypatch.setenv("FREETOKEN_DENSE_SWAP_TRACE", "1")
    model = _Model(4)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    swapper = DenseLayerSwapper(model, (2, 3))
    layer_bytes = 1024  # 256-byte weight, 512-byte aligned 16-byte scale, total rounded to 512
    assert swapper.staged_bytes == 2 * layer_bytes
    assert not any(swapper.has_layer(lid) for lid in (0, 1))

    scratch = swapper.allocate_device(torch.device("cuda"))
    assert scratch == swapper.gpu_bytes == layer_bytes  # the largest layer, not the sum
    verified = swapper.verify_copy()
    assert verified["ok"] and verified["bytes"] == 2 * (8 * 16 * 2 + 8 * 2)  # tensor bytes, not aligned blob bytes

    layers = model.model.layers.op_list
    swapper.begin_forward("decode")
    with swapper.layer(2):
        assert layers[2].weight.device.type == "cuda"
        assert torch.equal(layers[2].weight.cpu(), before["model.layers.2.weight"])
        assert abs(layers[2].scale.data_ptr() - layers[2].weight.data_ptr()) < layer_bytes
    assert layers[2].weight.device.type == "cpu"
    assert torch.equal(layers[2].weight, before["model.layers.2.weight"])
    swapper.end_forward()

    # both staged layers read the same buffer: a second layer's copy overwrites the first
    swapper.begin_forward("decode")
    with swapper.layer(3):
        assert layers[3].weight.device.type == "cuda"
        assert torch.equal(layers[3].weight.cpu(), before["model.layers.3.weight"])
    swapper.end_forward()
    summary = swapper.summarize()
    assert summary["staged_bytes"] == swapper.staged_bytes
    assert summary["forward_calls"] == 2
    assert len(summary["per_layer"]) == 2
