# tests/test_data_pipeline.py
import os

import pytest
import numpy as np
from unittest.mock import patch
from bhaskera.data.tokenize import TokenizerActor, _cache_version_hash

class MockTokenizer:
    def __init__(self):
        self.pad_token_id = 99
        self.eos_token_id = 100
        self.chat_template = "mock"
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.bos_token_id = None
        self.is_fast = False

    def encode(self, text, add_special_tokens=True):
        if add_special_tokens:
            return [98] + [ord(c) for c in text] + [self.eos_token_id]
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize=False, return_dict=False, return_assistant_tokens_mask=False, **kwargs):
        if not tokenize:
            return "".join(m["role"] + m["content"] for m in messages)

        ids = []
        mask = []
        for m in messages:
            content = m["content"]
            c_ids = [ord(c) for c in content]
            ids.extend(c_ids + [self.eos_token_id])
            if m["role"] == "assistant":
                mask.extend([1] * len(c_ids) + [1])
            else:
                mask.extend([0] * len(c_ids) + [0])

        if return_dict and return_assistant_tokens_mask:
            return {"input_ids": ids, "assistant_masks": mask}

        return ids

@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_sft_multi_turn_padding(mock_load):
    actor = TokenizerActor("mock-model", seq_len=16, format_name="chatml")
    batch = {"messages": [[
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]]}

    # Expected content (ascii): 'hi' -> [104, 105], 'u' -> [117], 'a' -> [97]
    # Total with EOS: [104, 105, 100, 117, 100, 97, 100] = 7 tokens. Pad to 16.
    out = actor(batch)

    assert len(out["input_ids"][0]) == 16
    assert out["labels"][0][0] == -100 # system 'h'
    assert out["labels"][0][1] == -100 # system 'i'
    assert out["labels"][0][2] == -100 # system eos
    assert out["labels"][0][3] == -100 # user 'u'
    assert out["labels"][0][4] == -100 # user eos
    assert out["labels"][0][5] == 97   # assistant 'a'
    assert out["labels"][0][6] == 100  # assistant eos
    assert out["labels"][0][7] == -100 # padded

    # Verify standard position_ids and seq_idx alignment
    assert list(out["position_ids"][0]) == [0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert list(out["seq_idx"][0]) == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_sft_truncation(mock_load):
    actor = TokenizerActor("mock-model", seq_len=4, format_name="chatml")
    batch = {"messages": [[
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]]}
    out = actor(batch)
    # Truncation cuts before the assistant answer: no supervised token is
    # left, so the row is dropped (only the all-masked placeholder remains,
    # which the dataset filter removes).
    assert len(out["input_ids"]) == 1
    assert int(out["attention_mask"].sum()) == 0
    assert (out["labels"] == -100).all()


@pytest.mark.parametrize("seq_len, kept_labels", [
    (5, None),          # cut just before the answer: dropped
    (6, [ord("a")]),    # cut inside the answer: the visible part is supervised
    (8, [ord("a"), ord("b"), ord("c")]),   # cut before the answer's EOS
    (9, [ord("a"), ord("b"), ord("c"), 100]),  # whole answer fits
])
@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_truncation_keeps_only_rows_with_supervision(mock_load, seq_len, kept_labels):
    actor = TokenizerActor("mock-model", seq_len=seq_len, format_name="chatml")
    batch = {"messages": [[
        {"role": "system", "content": "hi"},       # h i <eos>
        {"role": "user", "content": "u"},          # u <eos>
        {"role": "assistant", "content": "abc"},   # a b c <eos>
    ]]}
    out = actor(batch)
    labels = [int(x) for x in out["labels"][0] if x != -100]
    if kept_labels is None:
        assert int(out["attention_mask"].sum()) == 0 and labels == []
    else:
        assert labels == kept_labels

@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_conversation_without_assistant(mock_load):
    actor = TokenizerActor("mock-model", seq_len=16, format_name="chatml")
    batch = {"messages": [[
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "u"},
    ]]}
    out = actor(batch)

    # Dummy returned as filter excludes rows where all labels == -100
    assert np.all(out["attention_mask"] == 0)
    assert np.all(out["labels"] == -100)
    assert np.all(out["position_ids"] == 0)
    assert np.all(out["seq_idx"] == 0)

@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_cpt_chunks_and_eos(mock_load):
    actor = TokenizerActor("mock-model", seq_len=5, text_col="text", is_cpt=True, train_on_inputs=True)
    batch = {"text": ["123", "45"]}

    # '123' -> [49, 50, 51] + EOS -> 4 tokens
    # '45' -> [52, 53] + EOS -> 3 tokens
    # Total = 7 tokens -> 1 chunk of 5, 2 remainder
    out = actor(batch)
    assert out["input_ids"].shape == (1, 5)
    assert np.array_equal(out["labels"], out["input_ids"])
    assert np.all(out["attention_mask"] == 1)

    assert list(out["input_ids"][0]) == [49, 50, 51, 100, 52]
    assert len(actor._remainder_ids) == 2
    assert actor._remainder_ids == [53, 100]

    # CPT acts as one continuous timeline
    assert list(out["position_ids"][0]) == [0, 1, 2, 3, 4]
    assert list(out["seq_idx"][0]) == [1, 1, 1, 1, 1]

@patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
def test_sft_multipack_ffd_logic(mock_load):
    """Test that First-Fit Decreasing packing respects document boundaries and position IDs."""
    actor = TokenizerActor("mock-model", seq_len=8, format_name="chatml", pack_sequences=True, train_on_inputs=False)

    # Document 1: 4 tokens -> 'u'+eos, 'a'+eos
    # Document 2: 2 tokens -> 'v'+eos (no assistant, all -100 label but still takes space)
    batch = {"messages": [
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
        [
            {"role": "user", "content": "v"}
        ]
    ]}

    out = actor(batch)

    # They should both pack into the single 8-token sequence bucket, leaving 2 pad tokens
    assert out["input_ids"].shape == (1, 8)

    # Expected Document 1: 'u'=117, eos=100, 'a'=97, eos=100
    # Expected Document 2: 'v'=118, eos=100
    # Pad = 99
    assert list(out["input_ids"][0]) == [117, 100, 97, 100, 118, 100, 99, 99]

    # Doc 1 Assistant is index 2, 3. Rest are -100.
    assert list(out["labels"][0]) == [-100, -100, 97, 100, -100, -100, -100, -100]

    # IMPORTANT: positions must reset for Document 2!
    assert list(out["position_ids"][0]) == [0, 1, 2, 3, 0, 1, 0, 0]

    # IMPORTANT: Sequence index must increment for Document 2!
    assert list(out["seq_idx"][0]) == [1, 1, 1, 1, 2, 2, 0, 0]

def test_cache_invalidation():
    # Ensure all hash parameters are provided explicitly to avoid signature mismatches
    hash_sft_default = _cache_version_hash("falcon", 2048, "local", train_on_inputs=False, pack_sequences=False)
    hash_sft_packed  = _cache_version_hash("falcon", 2048, "local", train_on_inputs=False, pack_sequences=True)
    hash_cpt         = _cache_version_hash("falcon", 2048, "local", is_cpt=True)

    assert hash_sft_default != hash_sft_packed
    assert hash_sft_packed != hash_cpt


def test_manual_chatml_fallback_matches_single_pass_tokenization():
    """The template-less ChatML fallback must equal tokenizing the whole string once
    (BPE merges across role/content seams) and label only assistant content."""
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    from bhaskera.data.formats.builtins import _manual_chatml_tokenize

    tk = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="[UNK]"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=300, special_tokens=["[UNK]"],
                                             initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet())
    corpus = ["<|im_start|>user\nhello there<|im_end|>\n<|im_start|>assistant\nhi friend<|im_end|>\n"] * 50
    tk.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk)

    msgs = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi friend"}]
    ids, labels = _manual_chatml_tokenize(tok, msgs)
    full = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    assert ids == tok.encode(full, add_special_tokens=False)
    supervised = tok.decode([i for i, lab in zip(ids, labels) if lab != -100])
    assert "hi friend" in supervised and "hello" not in supervised


def test_load_config_resolves_relative_paths(tmp_path, monkeypatch):
    """Ray Train workers run in their own directory: relative paths must be made absolute on load."""
    from bhaskera.config import load_config
    (tmp_path / "local-model").mkdir()
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "model: {name: local-model}\n"
        "data: {train_path: data/train.jsonl, cache_dir: cache, tokenized_path: s3://bucket/x}\n"
        "checkpoint: {save_dir: ckpt}\n")
    monkeypatch.chdir(tmp_path)
    cfg = load_config(str(cfg_file))
    assert cfg.model.name == str(tmp_path / "local-model")
    assert cfg.data.train_path == str(tmp_path / "data/train.jsonl")
    assert cfg.data.cache_dir == str(tmp_path / "cache")
    assert cfg.data.tokenized_path == "s3://bucket/x"
    assert cfg.checkpoint.save_dir == str(tmp_path / "ckpt")
    hub = tmp_path / "h.yaml"
    hub.write_text("model: {name: Qwen/Qwen3-8B}\n")
    assert load_config(str(hub)).model.name == "Qwen/Qwen3-8B"


def test_reference_config_matches_code_defaults():
    """configs/reference.yaml documents every key with its default — it must not drift from config.py."""
    from pathlib import Path

    from bhaskera.config import Config, load_config
    ref = Path(__file__).resolve().parents[3] / "configs" / "reference.yaml"
    loaded, default = load_config(str(ref)).as_dict(), Config().as_dict()
    loaded["checkpoint"]["save_dir"] = default["checkpoint"]["save_dir"]   # paths are made absolute on load
    loaded["data"]["cache_dir"] = default["data"]["cache_dir"]
    def keys(d, p=""):
        return {f"{p}{k}" for k, v in d.items() for k in ([k] if not isinstance(v, dict) or not v else [])} | {
            kk for k, v in d.items() if isinstance(v, dict) and v for kk in keys(v, f"{p}{k}.")}
    assert keys(loaded) == keys(default)
    assert loaded == default


def test_shipped_configs_load_and_example_data_exists(monkeypatch):
    """Every config in configs/examples, configs/benchmarks and the reference parses; example data exists."""
    from pathlib import Path

    from bhaskera.config import load_config
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)                                    # examples use repo-relative paths
    files = sorted((root / "configs").glob("examples/**/*.yaml")) + sorted((root / "configs").glob("benchmarks/*.yaml"))
    assert len(files) > 20
    for f in files:
        cfg = load_config(str(f))
        if "examples" in f.parts:
            for p in (cfg.data.train_path, cfg.data.path, cfg.data.val_path):
                assert p is None or Path(p).exists(), (f.name, p)


def test_every_yaml_value_reaches_the_config(tmp_path):
    """Non-default values must survive parsing (evaluation.offload_optimizer used to be dropped)."""
    from bhaskera.config import load_config
    f = tmp_path / "c.yaml"
    f.write_text("evaluation: {enabled: true, offload_optimizer: false}\n"
                 "monitoring: {dashboard: false, metrics: {gpu: false}}\n"
                 "lora: {freeze_router: false}\n")
    cfg = load_config(str(f))
    assert cfg.evaluation.offload_optimizer is False
    assert cfg.monitoring.dashboard is False and cfg.monitoring.metrics.gpu is False
    assert cfg.lora.freeze_router is False


def test_parser_applies_every_config_field(tmp_path, monkeypatch):
    """Write every field of the schema with a non-default value: each must arrive in the parsed
    config (path fields are compared after they are made absolute)."""
    import dataclasses
    import os

    import yaml

    from bhaskera.config import Config, load_config

    def mutate(f, v):
        t = str(f.type)
        if v is None:
            return 7 if "int" in t else 0.25 if "float" in t else "set_value"
        if isinstance(v, bool):
            return not v
        if isinstance(v, int):
            return v + 3
        if isinstance(v, float):
            return v * 2 + 0.5
        if isinstance(v, str):
            return v + "_x"
        if isinstance(v, list):
            return ["a_x", "b_x"]
        if isinstance(v, dict):
            return {"k_x": 1}
        return v

    def build(dc):
        return {f.name: build(getattr(dc, f.name)) if dataclasses.is_dataclass(getattr(dc, f.name))
                else mutate(f, getattr(dc, f.name)) for f in dataclasses.fields(dc)}

    raw = build(Config())
    raw["training"]["distributed"]["strategy"] = "ddp"
    raw["model"]["quantization"] = "none"
    raw["logging"]["tracker"] = "none"
    raw["model"]["use_liger_kernel"] = True          # enum field: true | false | auto (default auto)
    f = tmp_path / "all.yaml"
    f.write_text(yaml.safe_dump(raw))
    monkeypatch.chdir(tmp_path)
    got = load_config(str(f)).as_dict()
    paths = {("data", k) for k in ("path", "train_path", "val_path", "tokenized_path",
                                    "val_tokenized_path", "cache_dir")} | {("checkpoint", "save_dir"), ("checkpoint", "export_hf_dir")}

    missing = []
    def walk(a, b, trail):
        for k, v in a.items():
            if isinstance(v, dict) and k not in ("format_options", "engine_kwargs", "kwargs"):
                walk(v, b[k], trail + (k,))
            elif (trail[-1:] + (k,)) in paths:
                assert b[k] == os.path.abspath(os.path.expanduser(v)), (trail, k)
            elif b.get(k) != v:
                missing.append(".".join(trail + (k,)))
    walk(raw, got, ())
    assert not missing, f"fields not read from YAML: {missing}"


def _cache_env(tmp_path, monkeypatch, fail=False, also_publish=None):
    import types
    from bhaskera.data import tokenize as T
    writes = []

    class _FakeDs:
        def write_parquet(self, path, **_):
            if fail:
                open(os.path.join(path, "part-0.parquet"), "wb").write(b"half")
                raise KeyboardInterrupt("killed mid-build")
            open(os.path.join(path, "part-0.parquet"), "wb").write(b"x")
            writes.append(path)
            if also_publish:
                also_publish()

    monkeypatch.setattr(T, "_apply_map_batches", lambda ds, cfg, col: _FakeDs())
    data = types.SimpleNamespace(cache_dir=str(tmp_path / "cache"), seq_len=128, format=None,
                                 format_options=None, is_cpt=True, pack_sequences=False,
                                 train_on_inputs=None, overwrite_cache=False,
                                 tokenize_compression=None)
    cfg = types.SimpleNamespace(model=types.SimpleNamespace(name="m"), data=data)
    return T, cfg, writes


def test_different_local_files_never_share_a_cache(tmp_path, monkeypatch):
    """Same model/settings: a different corpus gets its own cache; the same corpus hits."""
    T, cfg, writes = _cache_env(tmp_path, monkeypatch)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = tmp_path / "a" / "data.jsonl", tmp_path / "b" / "data.jsonl"
    a.write_text('{"text": "one"}\n')
    b.write_text('{"text": "two"}\n')                 # same basename, same size, other content
    pa = T.persist_tokenized(None, cfg, "text", "local_cpt", source=T.source_fingerprint([str(a)]))
    pb = T.persist_tokenized(None, cfg, "text", "local_cpt", source=T.source_fingerprint([str(b)]))
    pa2 = T.persist_tokenized(None, cfg, "text", "local_cpt", source=T.source_fingerprint([str(a)]))
    assert pa != pb
    assert pa2 == pa and len(writes) == 2                # unchanged source -> cache hit
    a.write_text('{"text": "One"}\n')                  # edited in place, same size
    pa3 = T.persist_tokenized(None, cfg, "text", "local_cpt", source=T.source_fingerprint([str(a)]))
    assert pa3 != pa and len(writes) == 3
    assert not [p for p in os.listdir(cfg.data.cache_dir) if ".tmp-" in p]


def test_interrupted_cache_build_publishes_nothing(tmp_path, monkeypatch):
    T, cfg, _ = _cache_env(tmp_path, monkeypatch, fail=True)
    with pytest.raises(KeyboardInterrupt):
        T.persist_tokenized(None, cfg, "text", "local_cpt")
    assert os.listdir(cfg.data.cache_dir) == []        # no partial cache, no temp left
    T, cfg, writes = _cache_env(tmp_path, monkeypatch)
    path = T.persist_tokenized(None, cfg, "text", "local_cpt")
    assert os.path.isfile(os.path.join(path, "metadata.json")) and len(writes) == 1


def test_concurrent_builder_that_finishes_first_wins(tmp_path, monkeypatch):
    from bhaskera.data import tokenize as T0

    def other_builder_publishes():                       # another process completes meanwhile
        version = T0._cache_version_hash("m", 128, "local_cpt", None, {}, True, False, True)
        other = os.path.join(str(tmp_path / "cache"), f"local_cpt_{version}")
        os.makedirs(other, exist_ok=True)
        open(os.path.join(other, "part-0.parquet"), "wb").write(b"theirs")
        T0._write_metadata(other, "m", 128, "local_cpt", 1, None, {}, True, False, True, None)

    T, cfg, _ = _cache_env(tmp_path, monkeypatch, also_publish=other_builder_publishes)
    path = T.persist_tokenized(None, cfg, "text", "local_cpt")
    assert open(os.path.join(path, "part-0.parquet"), "rb").read() == b"theirs"
    assert not [p for p in os.listdir(cfg.data.cache_dir) if ".tmp-" in p]

def test_use_liger_kernel_accepts_true_false_auto(tmp_path):
    from bhaskera.config import load_config
    for raw, want in (("true", True), ("false", False), ("auto", "auto"), ("", "auto")):
        p = tmp_path / f"c{want}.yaml"
        p.write_text("model:\n  name: m\n" + (f"  use_liger_kernel: {raw}\n" if raw else ""))
        assert load_config(str(p)).model.use_liger_kernel == want
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  name: m\n  use_liger_kernel: maybe\n")
    with pytest.raises(ValueError):
        load_config(str(bad))
