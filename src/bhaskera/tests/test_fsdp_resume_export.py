"""
Checkpoint / resume and export under every FSDP2 variant (four gloo processes, real loop):

* interrupted-then-resumed equals uninterrupted, bit for bit, under the same variant;
* a checkpoint written under one variant resumes under another (DCP reshards: 1-D <-> 2-D mesh,
  GPU-resident <-> CPU-offloaded) to the same weights;
* ``serving.iter_hf_weights`` streams every parameter's full value under each variant.
"""
from __future__ import annotations

import os
import socket
import types

import pytest
import torch

from bhaskera.tests.test_fsdp_variants import WORLD, StackLM, _cfg, _full_state, _train_inner, _wrap

RESUME_VARIANTS = {
    "full_shard": {"sharding_strategy": "FULL_SHARD"},
    "shard_grad_op": {"sharding_strategy": "SHARD_GRAD_OP"},
    "hybrid_shard": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2},
    "full_shard_offload": {"sharding_strategy": "FULL_SHARD", "cpu_offload": True},
    "hybrid_offload": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2,
                       "cpu_offload": True},
}
CROSS = [("full_shard", "hybrid_offload"), ("hybrid_offload", "shard_grad_op")]


class _Stop(Exception):
    pass


def _run(rank, fsdp, save_dir, stop_after=None):
    """Returns (model, optimizer steps taken in this run)."""
    from bhaskera.trainer import loop
    real = loop.build_optimizer
    calls = {"n": 0}

    def counting(m, tc):
        opt = real(m, tc)
        orig = opt.step

        def step(self, *a, **k):
            # DCP's get_optimizer_state_dict initialises state with one zero-gradient step on
            # resume; count only steps that carry a gradient.
            real_step = any(p.grad is not None and bool(p.grad.detach().abs().sum() > 0)
                            for g in self.param_groups for p in g["params"])
            if real_step:
                if stop_after is not None and calls["n"] >= stop_after:
                    raise _Stop
                calls["n"] += 1
            return orig(*a, **k)
        opt.step = types.MethodType(step, opt)
        return opt
    loop.build_optimizer = counting
    model = _wrap(StackLM(), "fsdp", fsdp, False)
    try:
        _train_inner(model, rank, _cfg("fsdp", fsdp, save_dir=save_dir, max_steps=6, ckpt=True), False)
    except _Stop:
        pass
    finally:
        loop.build_optimizer = real
    return model, calls["n"]


def _worker(rank, port, out):
    import torch.distributed as dist

    from bhaskera.serving import iter_hf_weights
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), LOCAL_WORLD_SIZE=str(WORLD))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        def save(name, obj):
            if rank == 0:
                torch.save(obj, os.path.join(out, name + ".pt"))
            dist.barrier()

        for name, fsdp in RESUME_VARIANTS.items():
            ref, _ = _run(rank, fsdp, os.path.join(out, f"{name}_ref"))
            save(f"{name}_ref", _full_state(ref))
            save(f"{name}_export", {n: t.float().clone() for n, t in iter_hf_weights(ref)})
            _run(rank, fsdp, os.path.join(out, f"{name}_run"), stop_after=3)
            resumed, n = _run(rank, fsdp, os.path.join(out, f"{name}_run"))
            save(f"{name}_resumed", {**_full_state(resumed), "__steps__": torch.tensor(n)})
        for a, b in CROSS:
            d = os.path.join(out, f"cross_{a}_{b}")
            _run(rank, RESUME_VARIANTS[a], d, stop_after=3)
            resumed, n = _run(rank, RESUME_VARIANTS[b], d)
            save(f"cross_{a}_{b}", {**_full_state(resumed), "__steps__": torch.tensor(n)})
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    import torch.multiprocessing as mp
    out = tmp_path_factory.mktemp("fsdp_resume")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU-only test (see test_fsdp_variants)
    try:
        mp.start_processes(_worker, args=(port, str(out)), nprocs=WORLD, join=True,
                           start_method="spawn")
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev
    return out


def _load(results, name):
    return torch.load(results / f"{name}.pt")


@pytest.mark.parametrize("name", list(RESUME_VARIANTS))
def test_resume_is_exact_under_each_variant(results, name):
    want, got = _load(results, f"{name}_ref"), _load(results, f"{name}_resumed")
    # Checkpoint at step 2 (interval 2, stopped during step 4): the rerun takes steps 3-6 only —
    # a silent restart from 0 would take 6 and, the toy being deterministic, match too.
    assert int(got.pop("__steps__")) == 4
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, msg=f"{name}: {k}")


@pytest.mark.parametrize("a,b", CROSS)
def test_resume_across_variants(results, a, b):
    # Steps 1-3 under `a`, 4-6 under `b`, vs all six under `a` (fp32 reduction order differs).
    want, got = _load(results, f"{a}_ref"), _load(results, f"cross_{a}_{b}")
    assert int(got.pop("__steps__")) == 4
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=1e-5, msg=f"{a}->{b}: {k}")


@pytest.mark.parametrize("name", list(RESUME_VARIANTS))
def test_export_streams_full_weights_under_each_variant(results, name):
    want, got = _load(results, f"{name}_ref"), _load(results, f"{name}_export")
    assert set(got) == set(want)
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, msg=f"{name}: {k}")
