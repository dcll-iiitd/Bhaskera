"""Non-persistent buffers of remote-code models (a custom RoPE class transformers' ``_init_weights``
does not know) are restored to exactly what the model's own constructor computes, after a real
transformers-5 ``from_pretrained`` (meta-device build: the buffer is otherwise uninitialised)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

transformers = pytest.importorskip("transformers")
from transformers import PretrainedConfig, PreTrainedModel  # noqa: E402


class _RopeCfg(PretrainedConfig):
    model_type = "bhaskera_rope_toy"

    def __init__(self, hidden=16, base=10000.0, **kw):
        self.hidden, self.base = hidden, base
        super().__init__(**kw)


class _CustomRotary(nn.Module):              # not a transformers class: _init_weights cannot know it
    def __init__(self, dim, base):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)


class _RopeModel(PreTrainedModel):
    config_class = _RopeCfg

    def __init__(self, config):
        super().__init__(config)
        self.proj = nn.Linear(config.hidden, config.hidden)
        self.rope = _CustomRotary(config.hidden, config.base)
        self.post_init()

    def _init_weights(self, module):         # 4.x style: does not delegate to the base class
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(0, 0.02)


def _expected(cfg):
    return 1.0 / (cfg.base ** (torch.arange(0, cfg.hidden, 2).float() / cfg.hidden))


def test_custom_rope_buffer_restored_after_from_pretrained(tmp_path):
    from bhaskera.models.remote_compat import restore_nonpersistent_buffers
    cfg = _RopeCfg(hidden=16, base=5000.0)
    _RopeModel(cfg).save_pretrained(tmp_path)
    m = _RopeModel.from_pretrained(tmp_path)
    m.rope.inv_freq.fill_(float("nan"))      # whatever the load left there, it must be replaced
    assert restore_nonpersistent_buffers(m) >= 1
    torch.testing.assert_close(m.rope.inv_freq, _expected(cfg), rtol=0, atol=0)


def test_weights_untouched(tmp_path):
    from bhaskera.models.remote_compat import restore_nonpersistent_buffers
    cfg = _RopeCfg()
    _RopeModel(cfg).save_pretrained(tmp_path)
    m = _RopeModel.from_pretrained(tmp_path)
    w = m.proj.weight.detach().clone()
    restore_nonpersistent_buffers(m)
    assert torch.equal(m.proj.weight, w)
