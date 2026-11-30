"""CPU tests for models/moe_fused.py — no GPU, no real checkpoints.

Two toy MoE layouts that differ in every axis the fuser has to infer:
  * SoftmaxMoE — Linear router, softmax→top-k (no renorm), sigmoid-gated
    shared expert, returns (hidden, router_logits)   [Qwen2-MoE-like]
  * TupleMoE   — custom gate returning (idx, weight, logits) with sigmoid
    scores + expert bias + scaling, ungated shared expert, I == H, returns
    (hidden, (logits_3d, idx_3d))                     [DeepSeek/Param2-like]
"""
from __future__ import annotations

import copy
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from bhaskera.introspect import ModelProfile
from bhaskera.models.moe_fused import FusedExperts, apply_fused_moe, to_native_state_dict

H = 32


class MLP(nn.Module):
    def __init__(self, inter):
        super().__init__()
        self.gate_proj = nn.Linear(H, inter, bias=False)
        self.up_proj = nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SoftmaxMoE(nn.Module):
    def __init__(self, E=8, k=2):
        super().__init__()
        self.k = k
        self.gate = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList([MLP(48) for _ in range(E)])
        self.shared_expert = MLP(64)
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)

    def forward(self, h):
        b, s, d = h.shape
        x = h.view(-1, d)
        logits = self.gate(x)
        w = F.softmax(logits, dim=1, dtype=torch.float)
        w, idx = torch.topk(w, self.k, dim=-1)
        w = w.to(x.dtype)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = torch.where(idx == e)
            if tok.numel():
                out.index_add_(0, tok, expert(x[tok]) * w[tok, slot, None])
        out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return out.view(b, s, d), logits


class TupleGate(nn.Module):
    def __init__(self, E, k):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(E, H) * 0.2)
        self.register_buffer("expert_bias", torch.randn(E) * 0.1)
        self.routed_scaling_factor = 2.5

    def forward(self, h):
        x = h.view(-1, h.shape[-1])
        logits = F.linear(x.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        _, idx = torch.topk(scores + self.expert_bias, self.k, dim=-1)
        w = torch.gather(scores, 1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        return idx, w, logits


class TupleMoE(nn.Module):
    def __init__(self, E=8, k=3):
        super().__init__()
        self.k = k
        self.experts = nn.ModuleList([MLP(H) for _ in range(E)])   # I == H on purpose
        self.gate = TupleGate(E, k)
        self.shared_experts = MLP(2 * H)

    def forward(self, h):
        b, s, d = h.shape
        idx, w, logits = self.gate(h)
        x = h.view(-1, d)
        y = torch.zeros(x.shape[0], self.k, d, dtype=x.dtype)
        for e, expert in enumerate(self.experts):
            m = idx == e
            if m.any():
                y[m] = expert(x[m.nonzero()[:, 0]])
        y = (y * w.unsqueeze(-1)).sum(1).to(x.dtype)
        y = y.view(b, s, d) + self.shared_experts(h)
        return y, (logits.view(b, s, -1), idx.view(b, s, -1))


class Layer(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.mlp = moe


class Toy(nn.Module):
    def __init__(self, moe_cls, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([Layer(moe_cls()) for _ in range(n_layers)])

    def forward(self, h):
        logits = []
        for layer in self.layers:
            h, r = layer.mlp(h)
            logits.append(r)
        return h, logits


def _cfg(backend="auto"):
    return types.SimpleNamespace(
        moe=types.SimpleNamespace(expert_backend=backend, router_dtype="auto"),
        lora=types.SimpleNamespace(enabled=False, include_experts=False),
    )


def _profile(k):
    return ModelProfile(is_moe=True, experts_per_token=k)


@pytest.mark.parametrize("moe_cls,k", [(SoftmaxMoE, 2), (TupleMoE, 3)])
def test_fused_matches_native_forward_backward_and_export(moe_cls, k):
    torch.manual_seed(0)
    native = Toy(moe_cls)
    sd_native = copy.deepcopy(native.state_dict())
    fused = copy.deepcopy(native)
    n = apply_fused_moe(fused, _cfg(), _profile(k))
    assert n == 2
    assert all(isinstance(layer.mlp.experts, FusedExperts) for layer in fused.layers)
    assert all(isinstance(layer.mlp, moe_cls) for layer in fused.layers)  # isinstance preserved

    x = torch.randn(2, 16, H, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    y_n, r_n = native(x)
    y_f, r_f = fused(x2)
    torch.testing.assert_close(y_f, y_n, rtol=1e-4, atol=1e-5)
    # router outputs are reproduced with identical structure
    assert type(r_f[0]) is type(r_n[0])
    for a, b in zip(torch.utils._pytree.tree_leaves(r_f), torch.utils._pytree.tree_leaves(r_n)):
        assert a.shape == b.shape
        torch.testing.assert_close(a, b)

    (y_n.square().mean()).backward()
    (y_f.square().mean()).backward()
    torch.testing.assert_close(x2.grad, x.grad, rtol=1e-4, atol=1e-6)
    blk_n, blk_f = native.layers[0].mlp, fused.layers[0].mlp
    g_in = torch.stack([torch.cat([e.gate_proj.weight.grad, e.up_proj.weight.grad])
                        for e in blk_n.experts])
    torch.testing.assert_close(blk_f.experts.w_in.grad, g_in, rtol=1e-4, atol=1e-6)

    sd_back = to_native_state_dict(fused, fused.state_dict())
    assert set(sd_back) == set(sd_native)
    for key, v in sd_native.items():
        torch.testing.assert_close(sd_back[key], v)


def test_unverifiable_block_is_left_native():
    class OddMoE(SoftmaxMoE):
        def forward(self, h):  # routing rule outside the candidate space
            y, logits = super().forward(h)
            return y * 0.37 + 1.0, logits

    torch.manual_seed(0)
    model = Toy(OddMoE)
    prof = _profile(2)
    assert apply_fused_moe(model, _cfg(), prof) == 0
    assert all(isinstance(layer.mlp.experts, nn.ModuleList) for layer in model.layers)
    assert len(prof.expert_modules) == 2 * 8   # native experts still visible downstream
    assert not prof.fused_moe


def test_native_backend_is_noop():
    model = Toy(SoftmaxMoE)
    assert apply_fused_moe(model, _cfg("native"), _profile(2)) == 0


@pytest.mark.parametrize("fuse", [False, True])
def test_router_collector_captures_once_per_forward(fuse):
    """Hooks must see every router exactly once per forward — including fused
    blocks — and must not re-record during activation-checkpoint recompute."""
    from torch.utils.checkpoint import checkpoint

    from bhaskera.trainer.moe import RouterLogitsCollector, extract_aux_loss

    torch.manual_seed(0)
    model = Toy(SoftmaxMoE, n_layers=3)
    prof = ModelProfile(is_moe=True, num_experts=8, experts_per_token=2,
                        router_module_names=[f"layers.{i}.mlp.gate" for i in range(3)])
    if fuse:
        assert apply_fused_moe(model, _cfg(), prof) == 3
    col = RouterLogitsCollector(model, prof)
    assert col.num_routers == 3

    x = torch.randn(2, 5, H, requires_grad=True)
    with col.capture():
        h = x
        for layer in model.layers:  # checkpointed like per-layer AC
            h = checkpoint(lambda t, m=layer.mlp: m(t)[0], h, use_reentrant=False)
    assert len(col.logits) == 3 and all(t.shape == (10, 8) for t in col.logits)
    h.sum().backward()               # recompute runs the routers again…
    assert len(col.logits) == 3      # …but the collector is disarmed

    mask = torch.ones(2, 5, dtype=torch.long)
    mask[1, 3:] = 0
    aux_all = extract_aux_loss(col.as_output(), prof)
    aux_masked = extract_aux_loss(col.as_output(), prof, token_mask=mask)
    assert aux_all is not None and aux_masked is not None
    assert not torch.allclose(aux_all, aux_masked)   # padding rows were dropped
