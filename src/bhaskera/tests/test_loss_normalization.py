"""
The optimizer step is the token-mean CE over every supervised target of the step.

Drives the real training loop (``trainer.loop._run_epoch``) with a tiny causal LM and
checks the update against a single-process reference computed over the concatenated
global batch: gradient accumulation, a partial final accumulation group, and
two-process DDP (gloo, CPU) with unequal target-token counts per rank.
"""
from __future__ import annotations

import os
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

V, H, S = 32, 8, 12


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, H)
        self.head = nn.Linear(H, V)

    def forward(self, input_ids, labels=None, **_):
        return types.SimpleNamespace(logits=self.head(torch.tanh(self.emb(input_ids))), loss=None)


def _batch(seed: int, n_rows: int, n_targets_per_row: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (n_rows, S), generator=g)
    labels = torch.full_like(ids, -100)
    labels[:, S - n_targets_per_row:] = ids[:, S - n_targets_per_row:]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _reference_grads(batches: list[dict]) -> dict:
    """Gradient of the token-mean CE over all batches concatenated (no accumulation)."""
    m = ToyLM()
    total, n = 0.0, 0
    for b in batches:
        logits = m(b["input_ids"]).logits
        y = b["labels"][:, 1:].reshape(-1)
        total = total + F.cross_entropy(logits[:, :-1].reshape(-1, V), y, ignore_index=-100,
                                        reduction="sum")
        n += int((y != -100).sum())
    (total / n).backward()
    return {k: p.grad.clone() for k, p in m.named_parameters()}


class _Data:
    def __init__(self, batches):
        self.batches = batches

    def iter_torch_batches(self, **_):
        return list(self.batches)


def _run(model, batches, grad_accum, world_size=1, rank=0, max_steps=10):
    from bhaskera.config import _dict_to_config
    from bhaskera.trainer.loop import _run_epoch

    cfg = _dict_to_config({
        "model": {"name": "toy", "dtype": "float32"},
        "training": {"batch_size": 1, "grad_accum": grad_accum, "max_steps": max_steps,
                     "max_grad_norm": 1e9, "distributed": {"strategy": "ddp"}},
        "checkpoint": {"enabled": False},
        "monitoring": {"metrics": {"enabled": False, "throughput": False}},
    })
    profile = types.SimpleNamespace(fused_ce=False, is_moe=False, has_aux_loss=False,
                                    router_module_names=[], model_dtype=torch.float32,
                                    liger_applied=False)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    evaluator = types.SimpleNamespace(should_run_validation=lambda s: False,
                                      should_run_benchmark=lambda s: False)
    step, *_ = _run_epoch(model=model, dataset=_Data(batches), val_dataset=None,
                          evaluator=evaluator, optimizer=opt, scheduler=sched, cfg=cfg,
                          profile=profile, rank=rank, local_rank=0, device=torch.device("cpu"),
                          epoch=0, step=0, tracker=None, best_ckpts=[], throughput=None,
                          world_size=world_size)
    return step


def _delta(model) -> dict:
    ref = ToyLM()
    # SGD with lr=1: new = old - grad  ->  grad = old - new
    return {k: (p0.detach() - p.detach()) for (k, p0), p in
            zip(ref.named_parameters(), model.parameters())}


def test_accumulation_matches_global_token_mean():
    batches = [_batch(1, 2, 2), _batch(2, 2, 10)]          # 2 vs 10 targets per row
    model = ToyLM()
    assert _run(model, batches, grad_accum=2, max_steps=1) == 1
    ref = _reference_grads(batches)
    for k, d in _delta(model).items():
        torch.testing.assert_close(d, ref[k], rtol=1e-4, atol=1e-6)
    # Sensitivity: the previous rule (mean of per-micro-batch means) is clearly different here.
    old = ToyLM()
    for b in batches:
        logits = old(b["input_ids"]).logits
        (F.cross_entropy(logits[:, :-1].reshape(-1, V), b["labels"][:, 1:].reshape(-1),
                         ignore_index=-100) / len(batches)).backward()
    diff = max((p.grad - ref[k]).abs().max().item() for k, p in old.named_parameters())
    assert diff > 1e-3


def test_partial_final_group_is_trained_not_dropped():
    batches = [_batch(1, 2, 3), _batch(2, 2, 7), _batch(3, 2, 5)]   # 3 micro-batches, accum 2
    model = ToyLM()
    assert _run(model, batches, grad_accum=2) == 2              # second step uses 1 micro-batch


def _ddp_worker(rank, world, port, out):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        per_rank = [[_batch(10, 2, 2), _batch(11, 2, 3)],       # rank 0: few targets
                    [_batch(20, 2, 11), _batch(21, 2, 9)]]      # rank 1: many targets
        model = DDP(ToyLM())
        _run(model, per_rank[rank], grad_accum=2, world_size=world, rank=rank, max_steps=1)
        if rank == 0:
            torch.save({k: v for k, v in _delta(model.module).items()}, out)
    finally:
        # Both ranks finish (rank 0 may still be writing its result) before the
        # group is torn down; gloo aborts if a peer disappears mid-operation.
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()


def test_two_process_ddp_matches_global_batch_reference(tmp_path):
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "delta.pt")
    mp.start_processes(_ddp_worker, args=(2, port, out), nprocs=2, join=True,
                       start_method="spawn")
    got = torch.load(out)
    ref = _reference_grads([_batch(10, 2, 2), _batch(11, 2, 3), _batch(20, 2, 11),
                            _batch(21, 2, 9)])
    for k, d in got.items():
        torch.testing.assert_close(d, ref[k], rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_fused_linear_ce_reductions_match_plain_cross_entropy(reduction, monkeypatch):
    import builtins
    from bhaskera.models import fused_ce
    real_import = builtins.__import__

    def no_liger(name, *a, **k):          # exercise the pure-PyTorch chunked path on CPU
        if name.startswith("liger_kernel"):
            raise ImportError
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_liger)
    torch.manual_seed(0)
    h = torch.randn(50, H, requires_grad=True)
    w = torch.randn(V, H, requires_grad=True)
    y = torch.randint(0, V, (50,))
    y[::3] = -100
    got = fused_ce._linear_ce(h, w, None, y, reduction)
    want = F.cross_entropy(h @ w.T, y, ignore_index=-100, reduction=reduction)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
