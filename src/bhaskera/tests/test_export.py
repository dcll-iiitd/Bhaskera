"""CPU end-to-end test of bhaskera-export: DCP checkpoints -> HF model / PEFT adapter, --latest / --all."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A tiny local base model, a LoRA training config, and two saved checkpoints."""
    import torch.distributed.checkpoint as dcp
    from transformers import LlamaConfig, LlamaForCausalLM

    from bhaskera.config import load_config
    from bhaskera.models import build_model

    d = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2)).save_pretrained(d / "base")
    cfg_file = d / "run.yaml"
    cfg_file.write_text(f"""
model: {{name: {d / 'base'}, dtype: float32, use_liger_kernel: false, attn_impl: sdpa, fused_linear_ce: false}}
lora: {{enabled: true, r: 4, alpha: 8, dropout: 0.0}}
training: {{distributed: {{strategy: ddp}}}}
checkpoint: {{save_dir: {d / 'ckpt'}}}
""")
    cfg = load_config(str(cfg_file))
    model, _ = build_model(cfg, torch.device("cpu"))
    trained = {}
    for step in (10, 20):                           # "training": move the LoRA weights, save like the trainer
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.add_(torch.randn_like(p) * 0.05)
        out = d / "ckpt" / f"step_{step:07d}"
        dcp.save({"model": model.state_dict()}, storage_writer=dcp.FileSystemWriter(str(out / "model")), no_dist=True)
        (out / ".complete").touch()
        x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(1))
        model.eval()
        trained[step] = (x, model(input_ids=x).logits.detach().clone())
    (d / "ckpt" / "step_0000030").mkdir()          # partial checkpoint: must be ignored
    return d, cfg_file, trained


def test_latest_merged_and_adapter_match_trained_model(run):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from bhaskera.launcher.export import main
    d, cfg_file, trained = run
    out = d / "export_latest"
    main(["--config", str(cfg_file), "--latest", "--out", str(out), "--lora", "both"])
    x, ref = trained[20]                            # newest complete checkpoint, not the partial step_30

    merged = AutoModelForCausalLM.from_pretrained(out / "merged", dtype=torch.float32).eval()
    assert torch.allclose(merged(input_ids=x).logits, ref, atol=1e-4)
    assert (out / "merged" / "config.json").exists()

    assert (out / "adapter" / "adapter_config.json").exists()
    assert (out / "adapter" / "adapter_model.safetensors").exists()
    base = AutoModelForCausalLM.from_pretrained(d / "base", dtype=torch.float32)
    adapted = PeftModel.from_pretrained(base, str(out / "adapter")).eval()
    assert torch.allclose(adapted(input_ids=x).logits, ref, atol=1e-4)


def test_all_exports_every_complete_checkpoint(run):
    from transformers import AutoModelForCausalLM

    from bhaskera.launcher.export import complete_checkpoints, main
    d, cfg_file, trained = run
    assert [Path(c).name for c in complete_checkpoints(str(d / "ckpt"))] == ["step_0000010", "step_0000020"]
    out = d / "export_all"
    main(["--config", str(cfg_file), "--all", "--out", str(out)])
    assert sorted(os.listdir(out)) == ["step_0000010", "step_0000020"]
    for step in (10, 20):
        m = AutoModelForCausalLM.from_pretrained(out / f"step_{step:07d}", dtype=torch.float32).eval()
        x, ref = trained[step]
        assert torch.allclose(m(input_ids=x).logits, ref, atol=1e-4), step


def test_partial_checkpoint_is_refused(run):
    from bhaskera.launcher.export import main
    d, cfg_file, _ = run
    with pytest.raises(SystemExit):
        main(["--config", str(cfg_file), "--checkpoint", str(d / "ckpt" / "step_0000030"), "--out", str(d / "x")])
