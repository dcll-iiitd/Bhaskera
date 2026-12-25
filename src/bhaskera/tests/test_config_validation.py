"""Central config validation, and the options that used to be parsed but ignored."""
from __future__ import annotations

import glob
import os
import types

import pytest
import torch

from bhaskera.config import ConfigError, _dict_to_config, load_config, validate_config

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _cfg(**sections):
    base = {"model": {"name": "m"}, "data": {"name": "ultrachat"}}
    for k, v in sections.items():
        base.setdefault(k, {}).update(v)
    return _dict_to_config(base)


@pytest.mark.parametrize("path", sorted(
    glob.glob(os.path.join(REPO, "configs", "examples", "**", "*.yaml"), recursive=True)
    + glob.glob(os.path.join(REPO, "configs", "benchmarks", "train_*.yaml"))
    + [os.path.join(REPO, "configs", "reference.yaml")]))
def test_every_shipped_training_config_is_valid(path, monkeypatch):
    monkeypatch.chdir(REPO)
    validate_config(load_config(path))


@pytest.mark.parametrize("sections, needle", [
    ({"model": {"dtype": "float16"}}, "loss scaling"),
    ({"training": {"distributed": {"strategy": "fsdp", "fsdp": {"sharding_strategy": "HYBRID"}}}},
     "sharding_strategy"),
    ({"training": {"distributed": {"strategy": "fsdp", "fsdp": {"hybrid_shard_size": -1}}}},
     "hybrid_shard_size"),
    ({"training": {"distributed": {"strategy": "fsdp", "fsdp": {"reduce_dtype": "float16"}}}}, "reduce_dtype"),
    ({"training": {"distributed": {"strategy": "deepspeed"}}}, "strategy"),
    ({"model": {"quantization": "qlora"}, "lora": {"enabled": True}}, "qlora"),
    ({"data": {"is_cpt": True, "pack_sequences": True}}, "pack_sequences"),
    ({"data": {"name": "local"}}, "train_path"),
    ({"moe": {"expert_backend": "magic"}}, "expert_backend"),
    ({"training": {"grad_accum": 0}}, "grad_accum"),
    ({"training": {"max_steps": 40, "warmup_steps": 100}}, "warmup_steps"),
    ({"checkpoint": {"save_interval_unit": "minutes"}}, "save_interval_unit"),
])
def test_unsupported_settings_fail_before_launch(sections, needle):
    with pytest.raises(ConfigError, match=needle):
        validate_config(_cfg(**sections))


@pytest.mark.parametrize("fsdp", [
    {"sharding_strategy": "HYBRID_SHARD"}, {"sharding_strategy": "HYBRID_SHARD_ZERO2"},
    {"sharding_strategy": "SHARD_GRAD_OP", "cpu_offload": True},
    {"sharding_strategy": "HYBRID_SHARD", "hybrid_shard_size": 4, "cpu_offload": True},
])
def test_every_fsdp_variant_is_accepted(fsdp):
    validate_config(_cfg(training={"distributed": {"strategy": "fsdp", "fsdp": fsdp}}))


def test_reduce_dtype_default_and_auto_resolution():
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from bhaskera.distributed.fsdp import _build_mp_policy
    assert _cfg().training.distributed.fsdp.reduce_dtype == "float32"
    f = _cfg(training={"distributed": {"fsdp": {"reduce_dtype": "auto"}}}).training.distributed.fsdp
    dense = types.SimpleNamespace(is_moe=False, model_dtype=torch.bfloat16)
    moe = types.SimpleNamespace(is_moe=True, model_dtype=torch.bfloat16)
    assert _build_mp_policy(f, dense, MixedPrecisionPolicy).reduce_dtype == torch.bfloat16
    assert _build_mp_policy(f, moe, MixedPrecisionPolicy).reduce_dtype == torch.float32
    default = _cfg().training.distributed.fsdp
    assert _build_mp_policy(default, dense, MixedPrecisionPolicy).reduce_dtype == torch.float32


def test_router_z_loss_penalises_large_logits_and_has_a_gradient():
    from bhaskera.trainer.moe import router_z_loss
    prof = types.SimpleNamespace(is_moe=True, num_experts=8)
    small = torch.randn(32, 8, requires_grad=True)
    large = (small.detach() * 10).requires_grad_()
    z_small = router_z_loss(types.SimpleNamespace(router_logits=[small]), prof)
    z_large = router_z_loss(types.SimpleNamespace(router_logits=[large]), prof)
    assert z_large > z_small
    z_large.backward()
    assert large.grad.abs().sum() > 0


def test_max_grad_skip_steps_stops_a_diverging_run():
    from bhaskera.tests.test_loss_normalization import ToyLM, _batch, _run

    model = ToyLM()
    with torch.no_grad():
        model.head.weight.fill_(float("nan"))           # every step: non-finite gradient norm
    cfg_steps = 3
    import bhaskera.config as C
    real = C._dict_to_config

    def with_limit(raw):
        raw.setdefault("training", {})["max_grad_skip_steps"] = cfg_steps
        return real(raw)
    C._dict_to_config = with_limit
    try:
        with pytest.raises(RuntimeError, match="consecutive optimizer steps"):
            _run(model, [_batch(i, 2, 4) for i in range(6)], grad_accum=1)
    finally:
        C._dict_to_config = real
