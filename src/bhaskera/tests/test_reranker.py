"""CPU-only tests for the re-ranker data layouts, losses, metrics and epoch planning."""
from __future__ import annotations

import json

import pytest
import torch

from bhaskera.distributed.checkpoint import normalize_adapter_key
from bhaskera.reranker.data import TrainGroups, eval_candidates, load_groups, plan_epoch
from bhaskera.reranker.losses import listwise_loss, pairwise_loss, pointwise_loss, query_metrics


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def test_grouped_layout_and_aliases(tmp_path):
    p = _write(tmp_path / "a.jsonl", [
        {"query": "q1", "positives": ["p1", {"title": "T", "text": "p2"}], "negatives": ["n1"]},
        {"query": "q2", "positive": "p3", "neg": ["n2", "n3"]},
    ])
    g = load_groups(p)
    assert [x.query for x in g] == ["q1", "q2"]
    assert g[0].positives == ["p1", "T p2"] and g[1].negatives == ["n2", "n3"]


def test_pointwise_layout_groups_by_query_and_threshold(tmp_path):
    p = _write(tmp_path / "b.jsonl", [
        {"query": "q", "passage": "a", "label": 1},
        {"query": "q", "passage": "b", "label": 0},
        {"query": "q", "document": "c", "relevance": 3},
        {"query": "nopos", "passage": "z", "label": 0},
    ])
    g = load_groups(p)
    assert len(g) == 1                     # query without a positive is dropped
    assert g[0].positives == ["a", "c"] and g[0].negatives == ["b"]


def test_mixed_layouts_and_bad_row(tmp_path):
    p = _write(tmp_path / "c.jsonl", [
        {"query": "q", "positives": ["p"], "negatives": ["n"]},
        {"query": "q", "passage": "m", "label": 0},
    ])
    assert load_groups(p)[0].negatives == ["n", "m"]
    bad = _write(tmp_path / "d.jsonl", [{"query": "q", "foo": 1}])
    with pytest.raises(ValueError, match="neither layout"):
        load_groups(bad)


def test_train_groups_pad_with_random_negatives_and_are_deterministic(tmp_path):
    p = _write(tmp_path / "e.jsonl", [
        {"query": f"q{i}", "positives": [f"pos{i}"], "negatives": [f"neg{i}"]} for i in range(6)
    ])
    tg = TrainGroups(load_groups(p), group_size=4, seed=1)
    q, passages = tg.sample(0, epoch=0)
    assert passages[0] == "pos0" and len(passages) == 4 and "neg0" in passages
    assert "pos0" not in passages[1:]
    assert tg.sample(0, 0) == tg.sample(0, 0)


def test_plan_epoch_equal_batches_and_resume():
    W, B, n = 2, 3, 20
    per_rank = [plan_epoch(n, 0, 7, W, r, B)[0] for r in range(W)]
    assert len(per_rank[0]) == len(per_rank[1]) == 3        # 20 // 6 rounds
    flat = [i for r in per_rank for b in r for i in b]
    assert len(set(flat)) == len(flat) == 18
    resumed = [plan_epoch(n, 0, 7, W, r, B, skip_samples=6)[0] for r in range(W)]
    assert len(resumed[0]) == 2
    # a different epoch reshuffles
    assert plan_epoch(n, 1, 7, W, 0, B)[0] != per_rank[0]


def test_losses_prefer_correct_ranking():
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    good, bad = torch.tensor([[5.0, 0.0, -1.0]]), torch.tensor([[-1.0, 0.0, 5.0]])
    for fn in (listwise_loss, pairwise_loss, pointwise_loss):
        assert fn(good, labels) < fn(bad, labels)


def test_metrics_and_pessimistic_ties():
    # negatives listed first, positive last; scores tie at the top.
    m = query_metrics(torch.tensor([1.0, 1.0, 1.0]), [0, 0, 1], [1, 3])
    assert m["mrr@1"] == 0.0 and m["mrr@3"] == pytest.approx(1 / 3)
    m = query_metrics(torch.tensor([0.1, 0.2, 0.9]), [0, 0, 1], [1, 3])
    assert m["mrr@1"] == 1.0 and m["ndcg@3"] == pytest.approx(1.0) and m["recall@1"] == 1.0
    m = query_metrics(torch.tensor([0.0, 0.9, 0.8]), [0, 1, 1], [1, 3])
    assert m["recall@1"] == 0.5 and m["ndcg@3"] == pytest.approx(1.0)


def test_eval_candidates_never_drop_positives(tmp_path):
    p = _write(tmp_path / "f.jsonl", [{"query": "q", "positives": ["a", "b"], "negatives": list("nopqrs")}])
    cands, lab = eval_candidates(load_groups(p)[0], 5)
    assert len(cands) == 5 and sum(lab) == 2 and lab[-2:] == [1, 1]


def test_normalize_adapter_key():
    assert normalize_adapter_key("module.base_model.model.x.lora_A.default.weight") == \
        "base_model.model.x.lora_A.weight"
    assert normalize_adapter_key("base_model.model.classifier.modules_to_save.default.weight") == \
        "base_model.model.classifier.weight"
