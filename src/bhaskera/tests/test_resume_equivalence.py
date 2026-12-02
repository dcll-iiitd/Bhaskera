"""
Interrupted-then-resumed training equals uninterrupted training.

Runs the real ``trainer.loop.train`` on CPU (toy causal LM with dropout, so the
result depends on RNG continuity; several epochs, so the epoch cursor matters;
real DCP checkpoints, scheduler and data skipping). A run is interrupted by an
optimizer step that raises, then restarted with the same config.
"""
from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

V, H, S, N_BATCHES = 32, 8, 10, 5


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, H)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(H, V)

    def forward(self, input_ids, labels=None, **_):
        return types.SimpleNamespace(logits=self.head(self.drop(torch.tanh(self.emb(input_ids)))),
                                     loss=None)


def _batches():
    g = torch.Generator().manual_seed(123)
    out = []
    for _ in range(N_BATCHES):
        ids = torch.randint(0, V, (2, S), generator=g)
        out.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()})
    return out


class _Data:                      # same order every epoch, like a fixed-seed shard
    def iter_torch_batches(self, **_):
        return list(_batches())


class _Stop(Exception):
    pass


def _cfg(save_dir):
    from bhaskera.config import _dict_to_config
    return _dict_to_config({
        "model": {"name": "toy", "dtype": "float32"},
        "training": {"batch_size": 2, "grad_accum": 1, "max_steps": 12, "num_epochs": 3,
                     "warmup_steps": 2, "lr": 1e-2, "distributed": {"strategy": "ddp"}},
        "checkpoint": {"enabled": True, "save_dir": str(save_dir), "save_interval": 2,
                       "save_interval_unit": "steps", "keep_last_n": 0},
        "evaluation": {"enabled": False},
        "monitoring": {"metrics": {"enabled": False, "throughput": False}},
    })


def _profile():
    return types.SimpleNamespace(fused_ce=False, is_moe=False, has_aux_loss=False,
                                 router_module_names=[], model_dtype=torch.float32,
                                 liger_applied=False)


def _train(model, save_dir, stop_after=None, monkeypatch=None):
    from bhaskera.trainer import loop
    if stop_after is not None:
        real = loop.build_optimizer

        def interrupting(model_, train_cfg):
            opt = real(model_, train_cfg)
            orig, calls = opt.step, {"n": 0}

            def step(self, *a, **k):
                calls["n"] += 1
                if calls["n"] > stop_after:
                    raise _Stop
                return orig(*a, **k)
            opt.step = types.MethodType(step, opt)   # schedulers expect a bound method
            return opt
        monkeypatch.setattr(loop, "build_optimizer", interrupting)
    try:
        loop.train(model=model, dataset=_Data(), cfg=_cfg(save_dir), profile=_profile(),
                   rank=0, local_rank=0, world_size=1, ray_dataset_shard=_Data())
    except _Stop:
        pass
    finally:
        if monkeypatch is not None:
            monkeypatch.undo()


@pytest.mark.parametrize("stop_after", [7, 11])   # mid-epoch (resume from step 6) / epoch boundary (step 10)
def test_resumed_run_matches_uninterrupted(tmp_path, monkeypatch, stop_after):
    torch.manual_seed(42)
    ref = ToyLM()
    _train(ref, tmp_path / "ref")
    want = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    torch.manual_seed(42)
    _train(ToyLM(), tmp_path / "run", stop_after=stop_after, monkeypatch=monkeypatch)
    torch.manual_seed(999)                                 # a restart does not share the old process's RNG
    resumed = ToyLM()
    _train(resumed, tmp_path / "run")
    for k, v in resumed.state_dict().items():
        torch.testing.assert_close(v, want[k], rtol=0, atol=0, msg=f"{k} differs after resume")


def test_without_rng_restore_the_runs_diverge(tmp_path, monkeypatch):
    """Sensitivity: the dropout stream really matters here, so the check above is meaningful."""
    from bhaskera.distributed import checkpoint as ck
    torch.manual_seed(42)
    ref = ToyLM()
    _train(ref, tmp_path / "ref")
    torch.manual_seed(42)
    _train(ToyLM(), tmp_path / "run", stop_after=7, monkeypatch=monkeypatch)
    monkeypatch.setattr(ck, "_restore_rng", lambda path: False)
    torch.manual_seed(999)
    resumed = ToyLM()
    _train(resumed, tmp_path / "run")
    assert any(not torch.equal(v, ref.state_dict()[k]) for k, v in resumed.state_dict().items())


class _RankData:
    def __init__(self, rank):
        self.rank = rank

    def iter_torch_batches(self, **_):
        g = torch.Generator().manual_seed(1000 + self.rank)
        out = []
        for _ in range(N_BATCHES):
            ids = torch.randint(0, V, (2, S), generator=g)
            out.append({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                        "labels": ids.clone()})
        return out


def _ddp_resume_worker(rank, world, port, save_dir, stop_after, out):
    import os as _os

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from bhaskera.trainer import loop
    _os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        def run(interrupt):
            torch.manual_seed(42 + rank)                  # per-rank dropout streams
            model = DDP(ToyLM())
            if interrupt:
                real = loop.build_optimizer

                def interrupting(m, tc):
                    opt = real(m, tc)
                    orig, calls = opt.step, {"n": 0}

                    def step(self, *a, **k):
                        calls["n"] += 1
                        if calls["n"] > stop_after:
                            raise _Stop
                        return orig(*a, **k)
                    opt.step = types.MethodType(step, opt)
                    return opt
                loop.build_optimizer = interrupting
            try:
                loop.train(model=model, dataset=_RankData(rank), cfg=_cfg(save_dir),
                           profile=_profile(), rank=rank, local_rank=0, world_size=world,
                           ray_dataset_shard=_RankData(rank))
            except _Stop:
                pass
            finally:
                if interrupt:
                    loop.build_optimizer = real
            return model

        if stop_after is None:
            model = run(False)
        else:
            run(True)
            torch.manual_seed(777)                        # fresh process state
            model = run(False)
        if rank == 0:
            torch.save(model.module.state_dict(), out)
    finally:
        # Both ranks finish (rank 0 may still be writing its result) before the
        # group is torn down; gloo aborts if a peer disappears mid-operation.
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()


def test_two_rank_resume_matches_uninterrupted(tmp_path):
    import socket

    import torch.multiprocessing as mp

    def launch(save_dir, stop_after, out):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.start_processes(_ddp_resume_worker, args=(2, port, str(save_dir), stop_after, str(out)),
                           nprocs=2, join=True, start_method="spawn")
        return torch.load(out)

    want = launch(tmp_path / "ref", None, tmp_path / "ref.pt")
    got = launch(tmp_path / "run", 7, tmp_path / "run.pt")
    for k, v in got.items():
        torch.testing.assert_close(v, want[k], rtol=0, atol=0, msg=f"{k} differs after resume")
