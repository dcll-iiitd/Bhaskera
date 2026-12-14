"""
bhaskera.reranker.losses
========================
Ranking losses and metrics for a cross-encoder.

``scores`` is a ``(B, G)`` tensor: B queries, each with G candidate passages.
``labels`` is ``(B, G)`` with 1.0 for the positive.  Training groups put
exactly one positive at index 0.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn.functional as F

LOSSES = ("listwise", "pairwise", "pointwise")


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0):
    """Softmax cross-entropy over each group (InfoNCE with hard negatives)."""
    target = labels.argmax(dim=1)
    return F.cross_entropy(scores.float() / temperature, target)


def pairwise_loss(scores: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0):
    """RankNet / logistic loss over every (positive, negative) pair in a group."""
    s = scores.float() / temperature
    pos = labels > 0.5
    diff = s.unsqueeze(2) - s.unsqueeze(1)          # diff[b,i,j] = s_i - s_j
    pair = pos.unsqueeze(2) & (~pos).unsqueeze(1)   # i positive, j negative
    return F.softplus(-diff)[pair].mean()


def pointwise_loss(scores: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0):
    """Binary cross-entropy on each (query, passage) score."""
    return F.binary_cross_entropy_with_logits(scores.float() / temperature, labels.float())


def get_loss(name: str):
    table = {"listwise": listwise_loss, "pairwise": pairwise_loss, "pointwise": pointwise_loss}
    if name not in table:
        raise ValueError(f"Unknown reranker.loss '{name}'. Expected one of {LOSSES}.")
    return table[name]


# ---------------------------------------------------------------------------
# Metrics (one query at a time)
# ---------------------------------------------------------------------------

def query_metrics(
    scores: torch.Tensor, is_pos: Sequence[int], ks: Sequence[int],
) -> Dict[str, float]:
    """
    mrr@k, ndcg@k (binary gain) and recall@k for one query.

    ``scores`` / ``is_pos`` must list negatives before positives: the sort is
    stable, so tied scores keep that order and positives lose ties.
    """
    labels = torch.as_tensor(is_pos, dtype=torch.float32)
    order = torch.argsort(scores.float().cpu(), descending=True, stable=True)
    ranked = labels[order]
    n_pos = int(labels.sum().item())
    out: Dict[str, float] = {}
    for k in ks:
        top = ranked[:k]
        hit_positions = torch.nonzero(top, as_tuple=False).flatten()
        out[f"mrr@{k}"] = 1.0 / (int(hit_positions[0]) + 1) if len(hit_positions) else 0.0
        out[f"recall@{k}"] = float(top.sum().item()) / max(n_pos, 1)
        gains = top / torch.log2(torch.arange(2, 2 + len(top), dtype=torch.float32))
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_pos, k)))
        out[f"ndcg@{k}"] = float(gains.sum().item()) / ideal if ideal > 0 else 0.0
    return out
