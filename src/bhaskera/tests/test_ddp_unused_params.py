"""DDP with trainable tensors that never get a gradient: the pre-wrap probe finds them, and DDP
with find_unused_parameters (what wrap_ddp then sets) trains past step 2 — without it, DDP's
reducer fails at the second step."""
from __future__ import annotations

import socket
import types

import pytest
import torch

from bhaskera.tests.test_params_without_grad import DeadToyLM


class _HFish(DeadToyLM):
    """Returns a ``ModelOutput`` (a dict) like HF models: DDP's unused-parameter scan cannot see
    tensors inside a SimpleNamespace."""

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, labels=None, **kw):
        from transformers.modeling_outputs import CausalLMOutput
        return CausalLMOutput(logits=super().forward(input_ids, labels=labels, **kw).logits)


def test_probe_finds_unused_and_leaves_rng_and_grads():
    from bhaskera.distributed.ddp import params_without_grad
    m = _HFish()
    torch.manual_seed(5)
    state = torch.get_rng_state()
    unused = params_without_grad(m, types.SimpleNamespace(expert_modules=[]), torch.device("cpu"))
    assert sorted(unused) == ["bypassed.proj.bias", "bypassed.proj.weight",
                              "inference_only_head.bias", "inference_only_head.weight"]
    assert torch.equal(torch.get_rng_state(), state)
    assert all(p.grad is None for p in m.parameters())


def _worker(rank, world, port, find_unused, out):
    import os

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        m = DDP(_HFish(), find_unused_parameters=find_unused)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        ok, err = True, ""
        try:
            for _ in range(3):
                ids = torch.randint(0, 8, (2, 6))
                m(ids).logits.float().mean().backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
        except RuntimeError as e:
            ok, err = False, str(e)
        if rank == 0:
            torch.save((ok, err), out)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("find_unused,expect_ok", [(True, True), (False, False)])
def test_ddp_trains_only_with_find_unused(tmp_path, find_unused, expect_ok):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "ok.pt"
    mp.start_processes(_worker, args=(2, port, find_unused, str(out)), nprocs=2, join=True,
                       start_method="spawn")
    ok, err = torch.load(out)
    assert ok is expect_ok, err
    if not expect_ok:
        assert "not used in producing loss" in err or "finished reduction" in err
