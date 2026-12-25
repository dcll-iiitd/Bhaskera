"""Hybrid layer stacks (several layer classes in one container) and nn.Linear-subclass heads."""
from __future__ import annotations

import types

import torch.nn as nn

from bhaskera.introspect import _find_decoder_layer_cls, _find_lora_targets, layer_cls_name


class MixerLayer(nn.Module):          # stands in for a Mamba / SSM layer
    def __init__(self):
        super().__init__()
        self.in_proj, self.out_proj = nn.Linear(8, 16), nn.Linear(16, 8)


class AttnLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = nn.Linear(8, 8), nn.Linear(8, 8)


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.decoder = nn.Module()
        self.model.decoder.layers = nn.ModuleList([MixerLayer(), AttnLayer(), MixerLayer(), AttnLayer()])


def test_hybrid_stack_is_detected_as_a_tuple_of_layer_classes():
    m = Hybrid()
    cls = _find_decoder_layer_cls(m, expected_count=4)
    assert cls == (MixerLayer, AttnLayer)
    assert layer_cls_name(cls) == "MixerLayer/AttnLayer"
    assert sum(isinstance(x, cls) for x in m.modules()) == 4      # what FSDP / AC wrap


def test_lora_targets_cover_every_layer_kind():
    m = Hybrid()
    cls = _find_decoder_layer_cls(m, expected_count=4)
    assert _find_lora_targets(m, cls, []) == ["in_proj", "o_proj", "out_proj", "q_proj"]


def test_homogeneous_stack_still_returns_one_class():
    m = Hybrid()
    m.model.decoder.layers = nn.ModuleList([AttnLayer() for _ in range(3)])
    assert _find_decoder_layer_cls(m, expected_count=3) is AttnLayer


def test_fused_ce_accepts_linear_subclasses_with_the_standard_forward():
    from bhaskera.models.fused_ce import fused_ce_blocker

    class ColumnParallelLinear(nn.Linear):       # Megatron-style stand-in: only repr differs
        def extra_repr(self):
            return "TP=1"

    class Scaled(nn.Linear):                     # changes the computation: not eligible
        def forward(self, x):
            return super().forward(x) * 2

    def lm(head):
        m = nn.Module()
        m.lm_head = head
        m.config = types.SimpleNamespace()
        m.get_output_embeddings = lambda: m.lm_head
        return m

    cfg = types.SimpleNamespace(model=types.SimpleNamespace(fused_linear_ce=True))
    assert fused_ce_blocker(lm(ColumnParallelLinear(4, 8)), cfg) is None
    assert fused_ce_blocker(lm(Scaled(4, 8)), cfg) is not None
    assert fused_ce_blocker(lm(nn.Linear(4, 8)), cfg) is None
