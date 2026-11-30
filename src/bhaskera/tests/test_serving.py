"""CPU tests for bhaskera.serving — HF-named weight stream and export."""
from __future__ import annotations

import copy
import json
import types

import pytest
import torch
import torch.nn as nn

from bhaskera.introspect import ModelProfile
from bhaskera.models.moe_fused import apply_fused_moe
from bhaskera.serving import export_hf, hf_weight_metadata, iter_hf_weights
from bhaskera.tests.test_moe_fused import H, SoftmaxMoE

peft = pytest.importorskip("peft")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(H, H, bias=False)
        self.mlp = SoftmaxMoE()
        self.register_buffer("rot_cache", torch.randn(4), persistent=False)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, H)
        self.layers = nn.ModuleList([Block() for _ in range(2)])
        self.lm_head = nn.Linear(H, 50, bias=False)
        self.lm_head.weight = self.embed.weight          # tied, like many LMs
        self.register_buffer("scale", torch.tensor([1.5]))  # persistent buffer

    def forward(self, ids):
        h = self.embed(ids)
        for b in self.layers:
            h = b.q_proj(h)
            h, _ = b.mlp(h)
        return self.lm_head(h)


def _lora(model):
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_dropout=0.0)
    pm = peft.get_peft_model(model, cfg)
    with torch.no_grad():                       # non-zero B so merging matters
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
    return pm


def _expected(native_lora):
    merged = copy.deepcopy(native_lora).merge_and_unload()
    sd = merged.state_dict()
    sd.pop("lm_head.weight")                    # tied: emitted once, like save_pretrained
    return sd


def _fused_cfg():
    return types.SimpleNamespace(
        moe=types.SimpleNamespace(expert_backend="auto", router_dtype="auto"),
        lora=types.SimpleNamespace(enabled=True, include_experts=False),
    )


def test_stream_equals_peft_merge_of_unfused_model():
    torch.manual_seed(0)
    base = TinyLM()
    fused = copy.deepcopy(base)
    assert apply_fused_moe(fused, _fused_cfg(), ModelProfile(is_moe=True, experts_per_token=2)) == 2
    torch.manual_seed(1); native_lora = _lora(base)
    torch.manual_seed(1); fused_lora = _lora(fused)

    expected = _expected(native_lora)
    got = dict(iter_hf_weights(fused_lora))
    assert list(got) == [m.name for m in hf_weight_metadata(fused_lora)]
    assert set(got) == set(expected), (set(got) ^ set(expected))
    for k, v in expected.items():
        torch.testing.assert_close(got[k], v, rtol=0, atol=1e-6, msg=k)
    assert "layers.0.rot_cache" not in got        # non-persistent buffers skipped
    assert "scale" in got


def test_only_changed_is_lora_merged_weights_when_base_frozen():
    torch.manual_seed(0)
    m = _lora(TinyLM())
    names = [x.name for x in hf_weight_metadata(m, only_changed=True)]
    assert names == ["layers.0.q_proj.weight", "layers.1.q_proj.weight"]
    full = dict(iter_hf_weights(m))
    for n, t in iter_hf_weights(m, only_changed=True):
        torch.testing.assert_close(t, full[n])


def test_export_writes_loadable_dir(tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(0)
    m = _lora(TinyLM())
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "tiny"}))
    (src / "tokenizer.json").write_text("{}")
    (src / "model.safetensors").write_bytes(b"stale")   # must NOT be copied
    out = tmp_path / "out"
    export_hf(m, str(out), source=str(src), max_shard_bytes=4096)

    idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({f for f in idx.values()})
    assert len(shards) > 1 and all(f.endswith(f"-of-{len(shards):05d}.safetensors") for f in shards)
    loaded = {}
    for f in shards:
        loaded.update(load_file(str(out / f)))
    ref = dict(iter_hf_weights(m))
    assert set(loaded) == set(ref) == set(idx)
    for k in ref:
        assert torch.equal(loaded[k], ref[k])
    assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
    assert not (out / "model.safetensors").exists()
    assert not (tmp_path / "out.tmp").exists()
