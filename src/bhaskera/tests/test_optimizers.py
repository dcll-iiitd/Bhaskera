"""CPU tests for the optimizer plugins (Muon, AdEMAMix, Adan) and the optimizer config paths."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from bhaskera.plugins.optimizers import ademamix, adan, muon  # noqa: F401  (registers plugins)
from bhaskera.plugins.optimizers.ademamix import AdEMAMix
from bhaskera.plugins.optimizers.adan import Adan
from bhaskera.plugins.optimizers.muon import Muon, zeropower_via_newton_schulz


def _grads(p, seed):
    g = torch.Generator().manual_seed(seed)
    p.grad = torch.randn(p.shape, generator=g)


# ------------------------------------------------------------------ Muon
def test_muon_matrix_step_matches_torch_muon():
    torch.manual_seed(0)
    w0 = torch.randn(32, 48)
    a, b = nn.Parameter(w0.clone()), nn.Parameter(w0.clone())
    ours = Muon([{"params": [a], "use_muon": True}], lr=0.02, weight_decay=0.1,
                momentum=0.95, nesterov=True, adjust_lr="match_adamw")
    ref = torch.optim.Muon([b], lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True,
                           adjust_lr_fn="match_rms_adamw")
    for s in range(4):
        _grads(a, s)
        _grads(b, s)
        ours.step()
        ref.step()
    assert torch.allclose(a, b, atol=2e-3, rtol=0), (a - b).abs().max()


def test_muon_adamw_part_matches_torch_adamw():
    torch.manual_seed(0)
    w0 = torch.randn(10)
    a, b = nn.Parameter(w0.clone()), nn.Parameter(w0.clone())
    ours = Muon([{"params": [a]}], lr=1e-2, weight_decay=0.1, adamw_betas=(0.9, 0.95), adamw_eps=1e-8)
    ref = torch.optim.AdamW([b], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for s in range(5):
        _grads(a, s)
        _grads(b, s)
        ours.step()
        ref.step()
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_newton_schulz_orthogonalises_and_batches_experts():
    torch.manual_seed(0)
    g = torch.randn(4, 64, 32)                               # MoE stack [E, out, in]
    o = zeropower_via_newton_schulz(g).float()
    sv = torch.linalg.svdvals(o)
    assert sv.min() > 0.5 and sv.max() < 1.3                 # singular values pushed towards 1
    per_expert = torch.stack([zeropower_via_newton_schulz(g[e]).float() for e in range(4)])
    assert torch.allclose(o, per_expert, atol=1e-2)


def _cpu_mesh():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    if not dist.is_initialized():
        import tempfile
        dist.init_process_group("gloo", init_method=f"file://{tempfile.mkstemp()[1]}", rank=0, world_size=1)
    return init_device_mesh("cpu", (1,))


@pytest.mark.parametrize("cls,kw", [(AdEMAMix, {"alpha": 5.0, "weight_decay": 0.1}),
                                    (Adan, {"weight_decay": 0.02}),
                                    (Muon, {"weight_decay": 0.1})])          # Muon here = its AdamW part
def test_elementwise_dtensor_path_updates_params_and_keeps_sharded_state(cls, kw):
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    mesh = _cpu_mesh()
    torch.manual_seed(0)
    w0 = torch.randn(16, 8)
    plain = nn.Parameter(w0.clone())
    sharded = nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
    o1, o2 = cls([plain], lr=1e-2, **kw), cls([sharded], lr=1e-2, **kw)
    for s in range(3):
        _grads(plain, s)
        sharded.grad = distribute_tensor(plain.grad.clone(), mesh, [Shard(0)])
        o1.step()
        o2.step()
    assert not torch.equal(plain.detach(), w0)                       # it moved
    assert torch.allclose(sharded.full_tensor(), plain, atol=1e-6)   # local-shard updates wrote through
    state = o2.state[sharded]
    assert all(isinstance(v, DTensor) for v in state.values() if torch.is_tensor(v) and v.dim())


def test_muon_dtensor_path_equals_plain_path():
    from torch.distributed.tensor import Shard, distribute_tensor
    mesh = _cpu_mesh()
    torch.manual_seed(0)
    w0 = torch.randn(24, 40)
    plain = nn.Parameter(w0.clone())
    sharded = nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
    o1 = Muon([{"params": [plain], "use_muon": True}], lr=0.02, weight_decay=0.0)
    o2 = Muon([{"params": [sharded], "use_muon": True}], lr=0.02, weight_decay=0.0)
    for s in range(3):
        _grads(plain, s)
        sharded.grad = distribute_tensor(plain.grad.clone(), mesh, [Shard(0)])
        o1.step()
        o2.step()
    assert torch.allclose(sharded.full_tensor(), plain, atol=1e-6)


# --------------------------------------------------------------- AdEMAMix
def test_ademamix_matches_paper_update():
    p = nn.Parameter(torch.tensor([1.0, -2.0]))
    lr, (b1, b2, b3), alpha, eps, wd = 0.1, (0.9, 0.999, 0.9999), 5.0, 1e-8, 0.01
    opt = AdEMAMix([p], lr=lr, betas=(b1, b2, b3), alpha=alpha, eps=eps, weight_decay=wd)
    theta = torch.tensor([1.0, -2.0])
    m1 = m2 = nu = torch.zeros(2)
    for t, g in enumerate([torch.tensor([0.5, 1.0]), torch.tensor([-0.3, 2.0])], start=1):
        p.grad = g.clone()
        opt.step()
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b3 * m2 + (1 - b3) * g
        nu = b2 * nu + (1 - b2) * g * g
        upd = (m1 / (1 - b1 ** t) + alpha * m2) / ((nu / (1 - b2 ** t)).sqrt() + eps)
        theta = theta * (1 - lr * wd) - lr * upd
    assert torch.allclose(p.detach(), theta, atol=1e-6)


def test_ademamix_warmup_schedules():
    from bhaskera.plugins.optimizers.ademamix import _alpha_at, _beta3_at
    assert _alpha_at(0, 5.0, 100) == 0.0 and _alpha_at(50, 5.0, 100) == 2.5 and _alpha_at(500, 5.0, 100) == 5.0
    assert math.isclose(_beta3_at(0, 0.9, 0.9999, 100), 0.9)
    assert math.isclose(_beta3_at(100, 0.9, 0.9999, 100), 0.9999)
    mid = _beta3_at(50, 0.9, 0.9999, 100)
    assert 0.9 < mid < 0.9999


# -------------------------------------------------------------------- Adan
def test_adan_matches_reference_update():
    p = nn.Parameter(torch.tensor([1.0, -2.0]))
    lr, (b1, b2, b3), eps, wd = 0.1, (0.98, 0.92, 0.99), 1e-8, 0.02
    opt = Adan([p], lr=lr, betas=(b1, b2, b3), eps=eps, weight_decay=wd)
    theta = torch.tensor([1.0, -2.0])
    m = v = n = torch.zeros(2)
    prev = None
    for t, g in enumerate([torch.tensor([0.5, 1.0]), torch.tensor([-0.3, 2.0]), torch.tensor([0.1, -1.0])], start=1):
        p.grad = g.clone()
        opt.step()
        d = torch.zeros(2) if prev is None else g - prev
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * d
        n = b3 * n + (1 - b3) * (g + b2 * d) ** 2
        upd = (m / (1 - b1 ** t) + b2 * v / (1 - b2 ** t)) / (n.sqrt() / math.sqrt(1 - b3 ** t) + eps)
        theta = (theta - lr * upd) / (1 + lr * wd)
        prev = g
    assert torch.allclose(p.detach(), theta, atol=1e-6)


# --------------------------------------------------- convergence + builders
def _tiny_lm():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2))


def _cfg(backend, name=None, class_name=None, **kwargs):
    from bhaskera.config import _dict_to_config
    return _dict_to_config({"training": {"lr": 3e-3, "weight_decay": 0.01, "optimizer": {
        "backend": backend, "name": name, "class_name": class_name, "kwargs": kwargs}}})


@pytest.mark.parametrize("name,kwargs", [("muon", {}), ("ademamix", {}), ("adan", {}), ("lion", {"lr": 3e-3})])
def test_plugins_train_a_tiny_lm(name, kwargs):
    from bhaskera.plugins.optimizers import lion  # noqa: F401
    from bhaskera.trainer.optim import build_optimizer
    model = _tiny_lm()
    opt = build_optimizer(model, _cfg("plugin", name=name, **kwargs).training)
    x = torch.randint(0, 64, (4, 16), generator=torch.Generator().manual_seed(1))
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], (name, losses[0], losses[-1])


def test_muon_groups_are_structural():
    from bhaskera.trainer.optim import build_optimizer
    model = _tiny_lm()
    opt = build_optimizer(model, _cfg("plugin", name="muon").training)
    emb = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
    for g in opt.param_groups:
        ids = {id(p) for p in g["params"]}
        if g["use_muon"]:
            assert not ids & emb and all(p.ndim >= 2 for p in g["params"])
        elif all(p.ndim == 1 for p in g["params"]):
            assert g["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in opt.param_groups) == sum(1 for _ in model.parameters())


NATIVE_OK = ["ASGD", "Adadelta", "Adafactor", "Adagrad", "Adam", "AdamW", "Adamax", "NAdam",
             "RAdam", "RMSprop", "Rprop", "SGD"]


@pytest.mark.parametrize("cls", NATIVE_OK)
def test_every_native_torch_optimizer_builds_and_steps(cls):
    from bhaskera.trainer.optim import build_optimizer
    if not hasattr(torch.optim, cls):
        pytest.skip(f"torch.optim.{cls} not in this torch")
    model = _tiny_lm()
    opt = build_optimizer(model, _cfg("torch", class_name=cls).training)
    x = torch.randint(0, 64, (2, 8))
    model(input_ids=x, labels=x).loss.backward()
    opt.step()


def test_default_adamw_honours_optimizer_kwargs():
    """training.optimizer.kwargs reach the default fused-AdamW backend (betas, eps, weight decay)."""
    import types
    from bhaskera.trainer.optim import build_optimizer
    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    cfg = types.SimpleNamespace(lr=1e-3, weight_decay=0.0, optimizer=types.SimpleNamespace(
        backend="default", kwargs={"betas": [0.8, 0.99], "eps": 1e-6, "weight_decay": 0.1}))
    opt = build_optimizer(m, cfg)
    g_decay, g_nodecay = opt.param_groups
    assert g_decay["betas"] == (0.8, 0.99) and g_decay["eps"] == 1e-6 and g_decay["lr"] == 1e-3
    assert g_decay["weight_decay"] == 0.1 and g_nodecay["weight_decay"] == 0.0
    cfg.optimizer.kwargs = {}
    assert build_optimizer(m, cfg).param_groups[0]["betas"] == (0.9, 0.95)   # unchanged default
