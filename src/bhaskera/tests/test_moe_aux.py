"""MoE load-balancing auxiliary loss: meaningful values and gradients for every routing format."""
from __future__ import annotations

import types

import pytest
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


class _TopKOnlyRouter(nn.Module):
    """Sigmoid router with a score-correction bias that returns only (ids, weights)."""

    def __init__(self, inference_only: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(E, 4) * 0.1)
        self.register_buffer("bias", torch.zeros(E))
        self.inference_only = inference_only

    def forward(self, x):
        if self.inference_only:
            assert not self.training                 # released for inference only
        scores = torch.sigmoid(x.reshape(-1, x.shape[-1]) @ self.weight.t())
        idx = (scores + self.bias).topk(K, dim=-1).indices
        w = scores.gather(1, idx)
        return idx, w / w.sum(-1, keepdim=True)


class _RouterBlock(nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router

    def forward(self, x):
        return self.router(x)


def test_collector_captures_topk_only_routers():
    # Routers with no full logits used to be dropped by the hook (it wanted a
    # [.., num_experts] tensor), so the aux loss was silently zero for them.
    model, prof = _RouterBlock(_TopKOnlyRouter()), _profile()
    col = RouterLogitsCollector(model, prof)
    with col.capture():
        idx, w = model(torch.randn(T, 4))
    out = col.as_output()
    assert torch.equal(out.router_indices[0], idx)
    loss = extract_aux_loss(out, prof)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.router.weight.grad is not None and model.router.weight.grad.abs().sum() > 0


def test_eval_only_router_trains_with_unchanged_outputs_and_gradients():
    from bhaskera.models.remote_compat import allow_training_of_eval_only_routers

    torch.manual_seed(0)
    model = _RouterBlock(_TopKOnlyRouter(inference_only=True))
    ref = _RouterBlock(_TopKOnlyRouter())
    ref.load_state_dict(model.state_dict())
    model.train()
    x = torch.randn(T, 4)
    with pytest.raises(AssertionError):                     # refuses train mode as released
        model(x)

    assert allow_training_of_eval_only_routers(model, ["router"]) == ["router"]
    assert model.training and model.router.training          # module mode is untouched
    idx, w = model(x)
    ridx, rw = ref(x)
    assert torch.equal(idx, ridx) and torch.allclose(w, rw)
    w.sum().backward()
    rw.sum().backward()
    assert torch.allclose(model.router.weight.grad, ref.router.weight.grad)
    # Idempotent, and routers that already train are left alone.
    assert allow_training_of_eval_only_routers(model, ["router"]) == []
    assert allow_training_of_eval_only_routers(ref, ["router"]) == []


def test_eval_only_router_with_dropout_is_not_adapted():
    from bhaskera.models.remote_compat import allow_training_of_eval_only_routers

    router = _TopKOnlyRouter(inference_only=True)
    router.drop = nn.Dropout(0.1)                  # train/eval differ: forcing eval would change it
    assert allow_training_of_eval_only_routers(_RouterBlock(router), ["router"]) == []
