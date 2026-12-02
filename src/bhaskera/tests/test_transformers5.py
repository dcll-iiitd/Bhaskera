"""CPU tests for the transformers-5 paths: stacked experts, checkpoint-name revert, remote-code compat."""
from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("transformers>=5 paths", allow_module_level=True)

from bhaskera.introspect import introspect_model


class _StackedExperts(nn.Module):
    def __init__(self, E=4, H=8, I=16):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H))
        self.down_proj = nn.Parameter(torch.randn(E, H, I))


class _Block(nn.Module):
    def __init__(self, E=4, H=8):
        super().__init__()
        self.gate = nn.Linear(H, E, bias=False)                 # router
        self.experts = _StackedExperts(E, H)
        self.shared_expert = nn.Sequential(nn.Linear(H, H))
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)  # NOT a router


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.mlp = _Block()


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(model_type="toy", num_hidden_layers=2, num_experts=4,
                                            num_experts_per_tok=2, hidden_size=8)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(), _Layer()])


def test_introspect_stacked_experts_and_router_shape_filter():
    prof = introspect_model(_Toy())
    assert prof.is_moe and prof.stacked_expert_containers == 2
    assert prof.expert_modules == []                       # no per-expert modules; shared expert excluded
    assert prof.router_module_names == ["model.layers.0.mlp.gate", "model.layers.1.mlp.gate"]


@pytest.fixture(scope="module")
def tiny_olmoe(tmp_path_factory):
    from transformers import OlmoeConfig, OlmoeForCausalLM
    d = tmp_path_factory.mktemp("olmoe")
    cfg = OlmoeConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                      max_position_embeddings=32)
    torch.manual_seed(0)
    OlmoeForCausalLM(cfg).save_pretrained(d)            # saved in the original per-expert layout
    return str(d)


def test_weight_stream_reverts_load_time_conversion(tiny_olmoe):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from bhaskera.serving import hf_weight_metadata, iter_hf_weights

    m = AutoModelForCausalLM.from_pretrained(tiny_olmoe, dtype=torch.float32)
    assert any(p.dim() == 3 for p in m.parameters())    # stacked in memory
    ckpt = {}
    for f in Path(tiny_olmoe).glob("*.safetensors"):
        ckpt.update(load_file(str(f)))
    metas = {x.name: x for x in hf_weight_metadata(m)}
    got = dict(iter_hf_weights(m))
    assert set(metas) == set(got) == set(ckpt), set(got) ^ set(ckpt)
    for k, v in ckpt.items():
        assert tuple(metas[k].shape) == tuple(v.shape)
        assert torch.equal(got[k], v), k


def test_lora_leaves_stacked_experts_alone(tiny_olmoe):
    from transformers import AutoModelForCausalLM

    from bhaskera.config import _dict_to_config
    from bhaskera.models.lora import apply_lora

    m = AutoModelForCausalLM.from_pretrained(tiny_olmoe, dtype=torch.float32)
    prof = introspect_model(m)
    cfg = _dict_to_config({"lora": {"enabled": True, "r": 2, "alpha": 4, "dropout": 0.05,
                                    "target_modules": ["auto"], "include_experts": False},
                           "training": {"distributed": {"strategy": "ddp"}}})
    pm = apply_lora(m, cfg, prof)
    wrapped = [n for n, mod in pm.named_modules() if type(mod).__name__ == "ParamWrapper"]
    assert wrapped == []
    assert all(not p.requires_grad for n, p in pm.named_parameters() if ".experts." in n)


def test_remote_compat_restores_and_maps():
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    from bhaskera.models.remote_compat import _tied_keys_property, restore_removed_helpers

    restore_removed_helpers()
    restore_removed_helpers()                            # idempotent
    cfg = types.SimpleNamespace(rope_theta=10000.0, hidden_size=16, num_attention_heads=2)
    inv, scale = ROPE_INIT_FUNCTIONS["default"](cfg, "cpu")
    assert inv.shape == (4,) and scale == 1.0 and torch.isclose(inv[0], torch.tensor(1.0))

    class M(nn.Module):
        _tied_weights_keys = _tied_keys_property(["lm_head.weight"])

        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(10, 4)
            self.lm_head = nn.Linear(4, 10, bias=False)

        def get_input_embeddings(self):
            return self.model.embed

    assert M()._tied_weights_keys == {"lm_head.weight": "model.embed.weight"}


@pytest.mark.parametrize("freeze", [False, True])
def test_full_finetune_router_freezing_follows_moe_freeze_router(tiny_olmoe, freeze):
    """moe.freeze_router controls routers in full fine-tuning (default: trainable)."""
    from bhaskera.config import _dict_to_config
    from bhaskera.models import build_model

    raw = {"model": {"name": tiny_olmoe, "dtype": "float32", "attn_impl": "sdpa",
                     "use_liger_kernel": False},
           "lora": {"enabled": False},
           "training": {"distributed": {"strategy": "ddp"}}}
    if freeze:
        raw["moe"] = {"freeze_router": True}
    cfg = _dict_to_config(raw)
    model, prof = build_model(cfg, torch.device("cpu"))
    routers = [p for n, p in model.named_parameters()
               if any(n.startswith(r + ".") for r in prof.router_module_names)]
    assert routers
    assert all(p.requires_grad != freeze for p in routers)
    others = [p for n, p in model.named_parameters()
              if not any(n.startswith(r + ".") for r in prof.router_module_names)]
    assert all(p.requires_grad for p in others)
