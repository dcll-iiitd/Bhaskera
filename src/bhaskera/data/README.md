# src/bhaskera/data/

Ray Data dataset pipeline with persistent tokenisation cache and pluggable chat-format renderers.

## Module layout

```
data/
├── __init__.py          # re-exports REGISTRY, register, build_ray_dataset
├── registry.py          # decorator registries for raw + tokenised builders
├── tokenize.py          # TokenizerActor, persistent Parquet cache
├── datasets/
│   ├── __init__.py      # imports trigger @register side-effects
│   ├── ultrachat.py     # HuggingFaceH4/ultrachat_200k
│   ├── openassistant.py # timdettmers/openassistant-guanaco
│   ├── redpajama.py     # togethercomputer/RedPajama-Data-1T-Sample
│   ├── local_chat.py    # generic JSONL / JSON / Parquet loader (chat / SFT)
│   └── local_cpt.py     # same file discovery, raw-text corpora for CPT
└── formats/
    ├── __init__.py      # FORMAT_REGISTRY, @register_format, render_with_format
    └── builtins.py      # chatml, alpaca, sharegpt renderers
```

## How datasets are registered

Two decorators in `registry.py`:

- `@register_raw(name, text_col="...")` — registers an un-tokenised builder that returns a `ray.data.Dataset`. The `text_col` argument is recorded in the `TEXT_COL` dict so the tokenise CLI knows which column carries the text.
- `@register(name)` — registers the tokenised builder that the training launcher calls. Typically composes `@register_raw` + `tokenize_dataset`.

Importing `bhaskera.data.datasets` triggers the decorators for all built-ins. Adding a new dataset means dropping a module that imports both decorators and applying them — no registry edits required.

`build_ray_dataset(cfg, world_size)` is the single entry point used by `launcher/train.py`. It dispatches by `cfg.data.name` and forwards `world_size` to the builder so partitioning is cluster-aware.

`call_raw_builder(name, cfg, split=None)` is used by the tokenise CLI. It inspects the builder signature and only forwards `split` if the builder accepts it (so generic HF builders that don't know about splits keep working).

## Built-in datasets

| Name | Source | Text column | Notes |
|---|---|---|---|
| `ultrachat` | `HuggingFaceH4/ultrachat_200k`, `train_sft` split | `prompt` | |
| `openassistant` | `timdettmers/openassistant-guanaco`, `train` | `text` | |
| `redpajama` | `togethercomputer/RedPajama-Data-1T-Sample`, `train` | `text` | |
| `local` | Local JSONL / JSON / Parquet | `text` (via format renderer) | Accepts file, directory, or glob; train/val split via `train_path`/`val_path` |
| `local_cpt` | Local JSONL / JSON / Parquet with a `text` column | `text` | For `data.is_cpt: true` |

For `local`, `_resolve_files()` handles three input shapes:
- a single file → returned as-is
- a directory → recursive `rglob` for `.jsonl`, `.json`, `.parquet`
- otherwise treated as a glob pattern relative to its parent

Mixed JSON and Parquet under one path raises rather than guessing.

## Tokenisation pipeline (`tokenize.py`)

Stateful Ray Data tokeniser with persistent on-disk cache.

### Cache layout

```
<cache_dir>/<dataset_name>_<16-char-hash>/        # cache_dir defaults to ~/.cache/bhaskera/tokenized
├── part-0.parquet
├── part-1.parquet
├── ...
└── metadata.json
```

`metadata.json` records `model_name`, `seq_len`, `dataset_name`, `num_rows`, schema, creation timestamp, Bhaskera version, format name, and format options.

### Cache key

`_cache_version_hash()` is a SHA-256 over `model_name | seq_len | dataset_name` plus, when set, the format name, format options (sorted JSON), `is_cpt`, `pack_sequences` and `train_on_inputs`, truncated to 16 hex chars — stable across processes and machines (not Python `hash()`), and packed / unpacked / CPT caches never collide.

### Cache verification

`_verify_cache()` requires `metadata.json` to be present and parseable, `model_name` / `seq_len` / `dataset_name` / format / `is_cpt` / `pack_sequences` to match, and at least one `.parquet` file.

### Public functions

- `persist_tokenized(ds, cfg, text_col, dataset_name)` — write the cache. Reads `cfg.data.cache_dir`, `cfg.model.name`, `cfg.data.seq_len`, `cfg.data.format`, `cfg.data.format_options`. Skips work on cache hit unless `cfg.data.overwrite_cache=True`. Returns the absolute cache path.
- `load_tokenized(path, cfg, world_size)` — load a pre-tokenised cache as a `ray.data.Dataset`.
- `tokenize_dataset(ds, cfg, text_col, world_size)` — dispatch: load cache if `cfg.data.tokenized_path` is set, else tokenise on the fly via `_apply_map_batches`.

### `TokenizerActor`

Loaded once per Ray worker via `_TokenizerActorFactory` (Ray pickles a small factory, not a live tokenizer). Rows rendered by a format are message lists; labels are **assistant-only** unless `data.train_on_inputs: true`:

1. the chat template's `{% generation %}` assistant mask when the template has one;
2. otherwise `template_assistant_labels` derives assistant spans from the template itself (so Qwen / Llama-3 / Gemma templates without generation tags work);
3. otherwise a manual ChatML fallback tokenises the full string once and labels assistant content by character offsets.

Three output modes:

| Mode | Flag | Output |
|---|---|---|
| Padded SFT | default | one conversation per row, truncated / padded to `seq_len`; `attention_mask` marks real tokens |
| Packed SFT | `data.pack_sequences: true` | conversations packed into `seq_len` bins (first-fit decreasing), whole conversations only; per-document `position_ids` and `seq_idx` (0 = padding) so training can isolate documents; over-long conversations truncated and dropped if no answer token survives |
| CPT | `data.is_cpt: true` | token stream (EOS between documents) cut into full `seq_len` chunks, no padding; remainder carried to the next batch |

`pad_token` is set to `eos_token` when the tokenizer has none.

## Format renderers (`formats/`)

A format renderer maps one raw row to a list of chat messages; the tokenizer actor then applies the model's chat template and builds assistant-only labels (see above):

```python
fn(row: dict, tokenizer, options: dict) -> list[dict]     # [{"role": ..., "content": ...}, ...]
```

`register_format(name)` adds the function to `FORMAT_REGISTRY`; built-ins load lazily (`_ensure_builtins_loaded()`) so Ray never pickles HF objects.

### Built-ins (`formats/builtins.py`)

- **`chatml`** — rows with `messages: [{role, content}, ...]` (option `messages_field`).
- **`alpaca`** — `instruction`, optional `input`, `output` → one user turn + one assistant turn.
- **`sharegpt`** — `conversations: [{from, value}, ...]`; `from` mapped to roles via `_SHAREGPT_ROLE_MAP` (override with `role_map`; option `conversations_field`).

### Adding a custom format

```python
from bhaskera.data.formats import register_format

@register_format("qa")
def render(row, tokenizer, options):
    return [{"role": "user", "content": row["question"]},
            {"role": "assistant", "content": row["answer"]}]
```

Then set `data.format: qa`.

## Partitioning

`_compute_num_partitions(cfg, world_size)` rounds up to the nearest multiple of `world_size` with a floor of `max(world_size * 4, num_workers * 4, 16)`. This prevents empty or unequal shards on small datasets.

## Public API

Re-exported from `bhaskera.data`:

- `REGISTRY` — name → tokenised builder
- `register(name)` — decorator
- `build_ray_dataset(cfg, world_size=1)` — returns the tokenised dataset for `cfg.data.name`
