"""CPU tests for bhaskera.inference (HF fallback backend + backend-independent text handling)."""
from __future__ import annotations

import json

import pytest
import torch

from bhaskera.config import _dict_to_config
from bhaskera.inference import InferenceEngine
from bhaskera.inference.text import render_prompt_ids, split_reasoning, think_tags

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """A random 2-layer Llama + a word-level tokenizer with a chat template and think tags."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    words = [f"w{i}" for i in range(200)]
    special = ["<pad>", "<s>", "</s>", "<|user|>", "<|system|>", "<|assistant|>", "<|end|>"]
    vocab = {t: i for i, t in enumerate(special + ["<think>", "</think>"] + words + ["[UNK]"])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                  pad_token="<pad>", unk_token="[UNK]",
                                  additional_special_tokens=special[3:])
    tok.add_tokens(["<think>", "</think>"])
    tok.chat_template = _TEMPLATE
    tok.save_pretrained(d)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    LlamaForCausalLM(cfg).save_pretrained(d)
    return str(d)


def _cfg(model_dir, **inf):
    raw = {"model": {"name": model_dir, "dtype": "float32"},
           "inference": {"backend": "hf", "device": "cpu", "max_new_tokens": 6,
                         "do_sample": False, "batch_size": 2, **inf}}
    return _dict_to_config(raw)


def test_split_reasoning_closing_tag_only():
    tags = ("<think>", "</think>")
    assert split_reasoning("<think> plan </think> answer", tags) == ("answer", "plan")
    assert split_reasoning(" plan </think> answer", tags) == ("answer", "plan")      # opener in prompt
    assert split_reasoning("<think> cut off", tags) == ("", "cut off")
    assert split_reasoning("plain", tags) == ("plain", None)
    assert split_reasoning("plain", None) == ("plain", None)


def test_think_tags_and_prompt_rendering(tiny_model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    assert think_tags(tok) == ("<think>", "</think>")
    ids = render_prompt_ids(tok, "w1 w2", use_chat_template=True, system_prompt="w3")
    assert tok.convert_ids_to_tokens(ids) == ["<|system|>", "w3", "<|end|>", "<|user|>", "w1", "w2",
                                              "<|end|>", "<|assistant|>"]
    assert ids.count(tok.bos_token_id) == 0                    # no BOS injected twice
    raw = render_prompt_ids(tok, "w1 w2", use_chat_template=False, system_prompt=None)
    assert tok.convert_ids_to_tokens(raw)[-2:] == ["w1", "w2"]


def test_hf_backend_greedy_matches_manual_generate(tiny_model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    eng = InferenceEngine(_cfg(tiny_model_dir)).load()
    assert eng.backend_name == "hf"
    prompts = ["w1 w2 w3", "w4", [{"role": "user", "content": "w5 w6"}]]
    gens = eng.generate(prompts)
    assert len(gens) == 3

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    m = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32).eval()
    for p, g in zip(prompts, gens):            # batched + left-padded == one-by-one
        ids = render_prompt_ids(tok, p, use_chat_template=True, system_prompt=None)
        out = m.generate(torch.tensor([ids]), max_new_tokens=6, do_sample=False, pad_token_id=0)
        new = out[0, len(ids):].tolist()
        if 2 in new:
            new = new[:new.index(2)]
        assert g.completion_tokens == len(new) and g.prompt_tokens == len(ids)
        assert g.raw == tok.decode(new, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "")


def test_auto_without_vllm_uses_hf(tiny_model_dir, monkeypatch):
    import bhaskera.inference.engine as e
    monkeypatch.setattr(e, "_vllm_available", lambda: False)
    eng = InferenceEngine(_cfg(tiny_model_dir, backend="auto")).load()
    assert eng.backend_name == "hf"


def test_cli_writes_jsonl(tiny_model_dir, tmp_path):
    from bhaskera.launcher import infer
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(json.dumps({"model": {"name": tiny_model_dir, "dtype": "float32"},
                                "inference": {"backend": "hf", "device": "cpu",
                                              "max_new_tokens": 4, "do_sample": False}}))
    out = tmp_path / "o.jsonl"
    infer.main(["--config", str(cfgp), "--prompt", "w1 w2", "--output-file", str(out)])
    row = json.loads(out.read_text().splitlines()[0])
    assert set(row) >= {"text", "reasoning", "prompt_tokens", "completion_tokens", "finish_reason"}
