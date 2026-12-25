"""
Every FSDP2 variant trains exactly like DDP.

Four gloo processes run the real ``trainer.loop.train`` (gradient accumulation, global token-mean
loss, LR schedule) on a toy causal LM with per-layer units, for each variant: FULL_SHARD,
SHARD_GRAD_OP, HYBRID_SHARD / HYBRID_SHARD_ZERO2 on a 2 x 2 mesh, CPU offload (with 1-D and 2-D
meshes), activation checkpointing off, bf16 parameters, bf16 gradient reduction, adapter-style
training (frozen base, a never-used tensor) and an MoE whose native per-expert loop leaves
different experts unused on different ranks. Under HSDP every replica must hold identical shards. Final weights are
compared with DDP on the same data (DDP itself equals one process over the global batch:
``test_loss_normalization``). fp32 variants must agree to fp32 rounding; bf16 ones loosely.
For the MoE, the DDP reference zero-fills missing expert gradients: an expert no rank used in a
step gets a zero gradient under FSDP2 (as with grouped-GEMM experts) but none under DDP, where
AdamW then skips it — a documented difference, not a sharding error.
"""
from __future__ import annotations

import os
import socket
import types

import pytest
import torch
import torch.nn as nn

pytest.importorskip("torch.distributed.fsdp")

V, H, S, E = 32, 16, 10, 8
WORLD = 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(H, H)

    def forward(self, h):
        return h + torch.tanh(self.fc(h))


class MoEBlock(nn.Module):
    """Top-1 routing over a ModuleList of experts — each rank uses only some experts."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList(nn.Linear(H, H) for _ in range(E))

    def forward(self, h):
        flat = h.reshape(-1, H)
        probs = torch.softmax(self.gate(flat), dim=-1)
        w, idx = probs.max(dim=-1)
        out = torch.zeros_like(flat)
        for e in range(E):
            sel = idx == e
            if sel.any():
                out[sel] = self.experts[e](flat[sel]) * w[sel, None]
        return h + out.reshape(h.shape)


class StackLM(nn.Module):
    def __init__(self, moe=False, frozen=False):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, H)
        self.layers = nn.ModuleList([Block(), MoEBlock() if moe else Block(), Block()])
        self.head = nn.Linear(H, V)
        if frozen:      # adapter-style: frozen base weights, trainable biases + head, one dead tensor
            self.emb.requires_grad_(False)
            for layer in self.layers:
                layer.fc.weight.requires_grad_(False)
            self.dead = nn.Parameter(torch.zeros(4))

    def forward(self, input_ids, labels=None, **_):
        from transformers.modeling_outputs import CausalLMOutput
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return CausalLMOutput(logits=self.head(h))


def _profile(model, moe):
    experts = [e for layer in model.layers if isinstance(layer, MoEBlock) for e in layer.experts]
    return types.SimpleNamespace(
        decoder_layer_cls=(Block, MoEBlock) if moe else Block, is_moe=moe,
        expert_modules=experts, expert_module_cls=nn.Linear if moe else None,
        router_module_names=[], model_dtype=torch.float32, fused_ce=False,
        has_aux_loss=False, liger_applied=False, stacked_expert_containers=0)


def _cfg(strategy, fsdp=None, save_dir="unused", max_steps=6, ckpt=False):
    from bhaskera.config import _dict_to_config
    return _dict_to_config({
        "model": {"name": "toy", "dtype": "float32"},
        "training": {"batch_size": 2, "grad_accum": 2, "max_steps": max_steps, "num_epochs": 3,
                     "warmup_steps": 1, "lr": 1e-2,
                     "distributed": {"strategy": strategy, "fsdp": {
                         "param_dtype": "float32", "reduce_dtype": "float32",
                         "buffer_dtype": "float32", **(fsdp or {})}}},
        "checkpoint": {"enabled": ckpt, "save_dir": str(save_dir), "save_interval": 2,
                       "save_interval_unit": "steps", "keep_last_n": 0},
        "evaluation": {"enabled": False},
        "monitoring": {"metrics": {"enabled": False, "throughput": False}},
    })


class _RankData:
    def __init__(self, rank):
        self.rank = rank

    def iter_torch_batches(self, **_):
        g = torch.Generator().manual_seed(1000 + self.rank)
        out = []
        for _ in range(5):
            ids = torch.randint(0, V, (2, S), generator=g)
            out.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()})
        return out


def _full_state(model):
    out = {}
    for n, p in model.named_parameters():
        t = p.detach()
        t = t.full_tensor() if hasattr(t, "full_tensor") else t
        out[n.removeprefix("module.")] = t.float().clone()
    return out


def _replica_spread(model) -> float:
    """Largest difference between replicas' copies of the same shard (2-D meshes; 0 otherwise).
    ``full_tensor()`` reads one replica only, so diverging replicas would pass `_full_state`."""
    import torch.distributed as dist
    worst = torch.zeros(())
    for p in model.parameters():
        mesh = getattr(p, "device_mesh", None)
        if mesh is None or mesh.ndim < 2:
            continue
        group = mesh.get_group("replicate")
        local = p.detach().to_local().float().contiguous()
        copies = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
        dist.all_gather(copies, local, group=group)
        for c in copies[1:]:
            worst = torch.maximum(worst, (c - copies[0]).abs().max())
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    return float(worst)


def _wrap(model, strategy, fsdp, moe):
    from torch.nn.parallel import DistributedDataParallel as DDP

    from bhaskera.distributed.fsdp import wrap_fsdp2
    if strategy == "ddp":
        return DDP(model, find_unused_parameters=moe or hasattr(model, "dead"))
    return wrap_fsdp2(model, _cfg("fsdp", fsdp), 0, _profile(model, moe))


def _train(model, rank, cfg, moe, zero_fill_unused=False):
    """``zero_fill_unused``: give tensors without a gradient a zero one before each step — what
    FSDP2 does for native experts (set_reduce_scatter_unused_params), and what grouped-GEMM experts
    get anyway. Plain DDP leaves them without a gradient, so AdamW skips them for that step."""
    from bhaskera.trainer import loop
    real = loop.build_optimizer
    if zero_fill_unused:
        def zero_filling(m, tc):
            opt = real(m, tc)
            orig = opt.step

            def step(self, *a, **k):
                for g in self.param_groups:
                    for p in g["params"]:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                return orig(*a, **k)
            opt.step = types.MethodType(step, opt)   # LR schedulers expect a bound method
            return opt
        loop.build_optimizer = zero_filling
    try:
        _train_inner(model, rank, cfg, moe)
    finally:
        loop.build_optimizer = real


def _train_inner(model, rank, cfg, moe):
    from bhaskera.trainer import loop
    loop.train(model=model, dataset=_RankData(rank), cfg=cfg, profile=_profile(
        model.module if hasattr(model, "module") else model, moe), rank=rank, local_rank=0,
        world_size=WORLD, ray_dataset_shard=_RankData(rank))


VARIANTS = {
    "full_shard": {"sharding_strategy": "FULL_SHARD"},
    "shard_grad_op": {"sharding_strategy": "SHARD_GRAD_OP"},
    "hybrid_shard": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2},
    "hybrid_shard_zero2": {"sharding_strategy": "HYBRID_SHARD_ZERO2", "hybrid_shard_size": 2},
    "full_shard_offload": {"sharding_strategy": "FULL_SHARD", "cpu_offload": True},
    "hybrid_offload": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2,
                       "cpu_offload": True},
    "no_activation_ckpt": {"sharding_strategy": "FULL_SHARD", "activation_checkpointing": False},
    "bf16_params": {"sharding_strategy": "FULL_SHARD", "param_dtype": "bfloat16",
                    "buffer_dtype": "bfloat16"},
    "bf16_reduce": {"sharding_strategy": "FULL_SHARD", "reduce_dtype": "bfloat16"},
}
FROZEN_VARIANTS = {       # adapter-style training (LoRA shape): frozen base, never-used tensor
    "frozen_full_shard": {"sharding_strategy": "FULL_SHARD"},
    "frozen_hybrid_shard": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2},
}
# Freshly initialised weights that differ per rank (ranks seeded differently, as LoRA init was):
# FSDP2 must train rank 0's copy, like DDP (which broadcasts it) — under HSDP the replicas
# otherwise train different models.
DIVERGENT_VARIANTS = {
    "divergent_full_shard": {"sharding_strategy": "FULL_SHARD"},
    "divergent_hybrid_shard": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2},
}
MOE_VARIANTS = {
    "moe_full_shard": {"sharding_strategy": "FULL_SHARD"},
    "moe_hybrid_offload": {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 2,
                           "cpu_offload": True},
}


def _worker(rank, port, out_dir):
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), LOCAL_WORLD_SIZE=str(WORLD))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        for kind, variants in (("", VARIANTS), ("frozen_", FROZEN_VARIANTS),
                               ("divergent_", DIVERGENT_VARIANTS), ("moe_", MOE_VARIANTS)):
            moe, frozen = kind == "moe_", kind == "frozen_"
            runs = {"ddp": None, **{k.removeprefix(kind): v for k, v in variants.items()}}
            for name, fsdp in runs.items():
                strategy = "ddp" if name == "ddp" else "fsdp"
                net = StackLM(moe=moe, frozen=frozen)
                if kind == "divergent_":
                    with torch.no_grad():
                        net.head.weight.add_(0.1 * rank)      # rank 0 keeps the shared init
                model = _wrap(net, strategy, fsdp, moe)
                _train(model, rank, _cfg(strategy, fsdp), moe,
                       zero_fill_unused=moe and strategy == "ddp")
                state = _full_state(model)
                spread = _replica_spread(model) if strategy == "fsdp" else 0.0
                if rank == 0:
                    torch.save({**state, "__replica_spread__": torch.tensor(spread)},
                               os.path.join(out_dir, f"{kind}{name}.pt"))
                dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    import torch.multiprocessing as mp
    out = tmp_path_factory.mktemp("fsdp_variants")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # CPU-only test: on a machine with GPUs, FSDP2 would build CUDA meshes (and
    # touch GPUs other jobs may be using) while the process group is gloo.
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        mp.start_processes(_worker, args=(port, str(out)), nprocs=WORLD, join=True,
                           start_method="spawn")
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev
    return out


def _compare(results, ref, name, atol):
    want = torch.load(results / f"{ref}.pt")
    got = torch.load(results / f"{name}.pt")
    want.pop("__replica_spread__")
    assert float(got.pop("__replica_spread__")) == 0.0, f"{name}: HSDP replicas diverged"
    assert set(got) == set(want)
    start = StackLM(moe=ref.startswith("moe"), frozen=ref.startswith("frozen")).state_dict()
    moved = max((want[k] - start[k]).abs().max().item() for k in want)
    assert moved > 1e-3                               # training really changed the weights
    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=atol, msg=f"{name}: {k}")


@pytest.mark.parametrize("name", [n for n in VARIANTS if not n.startswith("bf16")])
def test_fsdp_variant_matches_ddp(results, name):
    _compare(results, "ddp", name, atol=1e-5)


@pytest.mark.parametrize("name", ["bf16_params", "bf16_reduce"])
def test_bf16_fsdp_variant_close_to_ddp(results, name):
    _compare(results, "ddp", name, atol=3e-2)


@pytest.mark.parametrize("name", list(FROZEN_VARIANTS))
def test_fsdp_frozen_base_matches_ddp(results, name):
    _compare(results, "frozen_ddp", name, atol=1e-5)


@pytest.mark.parametrize("name", list(DIVERGENT_VARIANTS))
def test_fsdp_trains_rank0_copy_of_divergent_init(results, name):
    _compare(results, "divergent_ddp", name, atol=1e-5)


@pytest.mark.parametrize("name", list(MOE_VARIANTS))
def test_fsdp_moe_native_experts_match_ddp(results, name):
    _compare(results, "moe_ddp", name, atol=1e-5)


def test_per_expert_units_are_refused_with_native_experts():
    # Ranks routing to different experts would all-gather different units (collective mismatch).
    from bhaskera.distributed.fsdp import wrap_fsdp2
    m = StackLM(moe=True)
    with pytest.raises(ValueError, match="shard_experts_individually"):
        wrap_fsdp2(m, _cfg("fsdp", {"shard_experts_individually": True}), 0, _profile(m, True))
