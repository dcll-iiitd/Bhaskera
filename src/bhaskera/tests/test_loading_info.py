"""Weights missing from a checkpoint are reported, and non-finite ones stop the run before training."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from bhaskera.models.loader import _check_loading_info


def _model():
    m = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    return m


def test_complete_checkpoint_passes():
    _check_loading_info(_model(), {"missing_keys": [], "unexpected_keys": []}, "m")


def test_missing_but_initialised_weights_only_warn(caplog):
    _check_loading_info(_model(), {"missing_keys": ["1.weight"]}, "m")
    assert "not in the checkpoint" in caplog.text


def test_missing_uninitialised_weights_raise():
    m = _model()
    with torch.no_grad():
        m[1].weight.fill_(float("nan"))           # what torch.empty can leave behind
    with pytest.raises(RuntimeError, match="non-finite"):
        _check_loading_info(m, {"missing_keys": ["1.weight"]}, "m")


def test_non_finite_weights_that_were_loaded_are_not_this_checks_business():
    m = _model()
    with torch.no_grad():
        m[0].weight.fill_(float("nan"))
    _check_loading_info(m, {"missing_keys": ["1.weight"]}, "m")


def test_full_scan_catches_non_finite_weights():
    from bhaskera.models.loader import _check_finite_weights
    m = _model()
    _check_finite_weights(m, "m")
    with torch.no_grad():
        m[0].bias[0] = float("inf")
    with pytest.raises(RuntimeError, match="non-finite"):
        _check_finite_weights(m, "m")


def test_overriding_from_pretrained_is_detected():
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    from bhaskera.models import loader

    cfg = LlamaConfig()
    assert loader._overrides_from_pretrained(cfg, trust_remote_code=False) is False

    class Custom(LlamaForCausalLM):
        @classmethod
        def from_pretrained(cls, *a, **k):          # remote code that returns only the model
            return super().from_pretrained(*a, **k)

    import transformers.models.auto.modeling_auto as auto
    orig = auto.MODEL_FOR_CAUSAL_LM_MAPPING
    try:
        auto.MODEL_FOR_CAUSAL_LM_MAPPING = {LlamaConfig: Custom}
        assert loader._overrides_from_pretrained(cfg, trust_remote_code=False) is True
    finally:
        auto.MODEL_FOR_CAUSAL_LM_MAPPING = orig


def test_finite_check_runs_after_nonpersistent_buffers_are_restored():
    # Non-persistent buffers (RoPE inv_freq) are uninitialised memory until
    # remote_compat.restore_nonpersistent_buffers recomputes them; checking
    # before that failed at random on some ranks.
    import inspect

    from bhaskera.models import loader
    src = inspect.getsource(loader.build_model)
    assert src.index("restore_nonpersistent_buffers(model)") < src.index("_check_finite_weights(model")
    assert src.index("restore_nonpersistent_buffers(model)") < src.index("_check_loading_info(model")
