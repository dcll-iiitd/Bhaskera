"""Trainable tensors that never get a gradient (a module the forward never calls, or one whose
weight the parent reads directly) are reported after the first step, and checkpoints of such
models resume exactly — the optimizer holds no state for them, which is what was saved."""
from __future__ import annotations

import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from bhaskera.tests.test_resume_equivalence import H, ToyLM


class _Bypassed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(H, H)

    def forward(self, x):                     # reads .weight; self.proj.forward never runs
        return F.linear(x, self.proj.weight.detach())


class DeadToyLM(ToyLM):
    def __init__(self):
        super().__init__()
        self.inference_only_head = nn.Linear(H, H)   # never called in forward
        self.bypassed = _Bypassed()

    def forward(self, input_ids, labels=None, **_):
        h = torch.tanh(self.emb(input_ids))
        h = h + 0.0 * self.bypassed(h)
        return types.SimpleNamespace(logits=self.head(self.drop(h)), loss=None)


def _run(model, save_dir, stop_after=None, monkeypatch=None):
    from bhaskera.tests.test_graceful_stop import _train
    if stop_after is None:
        return _train(model, save_dir)
    return _train(model, save_dir, after_step=stop_after,
                  action=lambda: (save_dir / "STOP").touch(), monkeypatch=monkeypatch)


def test_params_without_grad_are_reported(tmp_path, caplog):
    torch.manual_seed(42)
    with caplog.at_level(logging.WARNING):
        _run(DeadToyLM(), tmp_path / "run")
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "received no gradient in the first step" in msg
    assert "inference_only_head.weight" in msg and "bypassed.proj.weight" in msg
    assert "emb.weight" not in msg.split("received no gradient")[1]


def test_report_lists_exactly_the_dead_tensors():
    from bhaskera.trainer.loop import _report_params_without_grad
    m = DeadToyLM()
    ids = torch.randint(0, 8, (2, 5))
    m(ids).logits.sum().backward()
    dead = _report_params_without_grad(m, types.SimpleNamespace(expert_modules=[]), rank=0)
    assert sorted(dead) == ["bypassed.proj.bias", "bypassed.proj.weight",
                            "inference_only_head.bias", "inference_only_head.weight"]


def test_resume_with_never_stepped_params_matches_uninterrupted(tmp_path, monkeypatch):
    torch.manual_seed(42)
    ref = DeadToyLM()
    _run(ref, tmp_path / "ref")
    want = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    torch.manual_seed(42)
    _run(DeadToyLM(), tmp_path / "run", stop_after=5, monkeypatch=monkeypatch)
    torch.manual_seed(999)
    resumed = DeadToyLM()
    _run(resumed, tmp_path / "run")                       # used to fail: "Missing key in checkpoint"
    for k, v in resumed.state_dict().items():
        torch.testing.assert_close(v, want[k], rtol=0, atol=0, msg=f"{k} differs after resume")
