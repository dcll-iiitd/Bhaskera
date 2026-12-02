"""MoE load-balancing auxiliary loss: meaningful values and gradients for every routing format."""
from __future__ import annotations

import types

import torch
import torch.nn as nn

from bhaskera.trainer.moe import (
    RouterLogitsCollector,
    _load_balancing_loss_from_logits,
    extract_aux_loss,
)

E, K, T = 8, 2, 64


def _profile():
    return types.SimpleNamespace(is_moe=True, num_experts=E, num_shared_experts=0,
                                 experts_per_token=K, router_module_names=["router"])


def _ids(balanced: bool):
    if balanced:                                  # every expert used equally
        return torch.arange(T * K).reshape(T, K) % E
    return torch.zeros(T, K, dtype=torch.long) + torch.tensor([0, 1])   # experts 0 and 1 only


def test_full_logits_loss_distinguishes_balanced_from_imbalanced():
    torch.manual_seed(0)
    neutral = torch.randn(T, E) * 0.1                   # router spreads tokens evenly
    skewed = neutral.clone()
    skewed[:, :2] += 3.0                                 # router prefers experts 0 and 1
    bal = _load_balancing_loss_from_logits([neutral], _profile(), router_indices=[_ids(True)])
    imb = _load_balancing_loss_from_logits([skewed], _profile(), router_indices=[_ids(False)])
    assert imb > bal * 2                                 # collapse onto 2 of 8 experts is penalised


def test_topk_only_scores_with_ids_have_a_real_gradient():
    scores = torch.randn(T, K, requires_grad=True)          # [T, k] — no full logits
    loss = _load_balancing_loss_from_logits([scores], _profile(), router_indices=[_ids(False)])
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert scores.grad is not None and scores.grad.abs().sum() > 0


def test_topk_only_balanced_vs_imbalanced_differ():
    scores = torch.randn(T, K)
    bal = _load_balancing_loss_from_logits([scores], _profile(), router_indices=[_ids(True)])
    imb = _load_balancing_loss_from_logits([scores], _profile(), router_indices=[_ids(False)])
    assert not torch.isclose(bal, imb)


def test_topk_only_scores_without_ids_are_skipped_not_constant():
    # The old formula reduced to sum(softmax) == 1: a constant with zero gradient.
    scores = torch.randn(T, K, requires_grad=True)
    assert _load_balancing_loss_from_logits([scores], _profile()) is None


def test_gradient_direction_finite_difference():
    """Moving probability mass toward the overloaded expert must raise the loss."""
    ids = _ids(False)                                  # expert 0 is overloaded
    logits = torch.zeros(T, E, requires_grad=True)
    loss = _load_balancing_loss_from_logits([logits], _profile(), router_indices=[ids])
    loss.backward()
    eps = 1e-3
    bumped = logits.detach().clone()
    bumped[:, 0] += eps
    loss2 = _load_balancing_loss_from_logits([bumped], _profile(), router_indices=[ids])
    fd = (loss2 - loss.detach()) / eps
    assert fd > 0                                        # loss grows with more weight on expert 0
    assert torch.isclose(fd, logits.grad[:, 0].sum(), rtol=1e-2, atol=1e-4)


def test_collector_keeps_the_experts_a_tuple_router_selected():
    class Gate(nn.Module):                               # DeepSeek / Sarvam-style tuple router
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(4, E, bias=False)

        def forward(self, x):
            logits = self.w(x)
            idx = (logits + torch.arange(E)).topk(K, dim=-1).indices   # biased selection
            return idx, torch.ones_like(idx, dtype=x.dtype), logits

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = Gate()

        def forward(self, x):
            return self.router(x)

    model, prof = Block(), _profile()
    col = RouterLogitsCollector(model, prof)
    with col.capture():
        idx, _, _ = model(torch.randn(T, 4))
    out = col.as_output()
    assert torch.equal(out.router_indices[0], idx)
    assert extract_aux_loss(out, prof) is not None
