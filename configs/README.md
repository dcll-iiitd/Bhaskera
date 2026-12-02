# Configs

One YAML file describes one run. Write only what differs from the defaults — every other key falls back to the value in [`reference.yaml`](reference.yaml), which lists every option with its default and meaning.

```bash
bhaskera-train    --config configs/examples/sft_full.yaml --num-workers 8   # tokenises on the fly
bhaskera-tokenize --config configs/examples/sft_full.yaml --split train     # optional: cache once, then set data.tokenized_path
```

## Examples

Each example runs as-is on the sample data in [`examples/data/`](../examples/data); point `train_path` at your own files to use them for real.

| Config | What it does |
|---|---|
| [`examples/sft_full.yaml`](examples/sft_full.yaml) | Full fine-tuning on local chat data (`{"messages": [...]}` per line) |
| [`examples/sft_lora.yaml`](examples/sft_lora.yaml) | LoRA on local Alpaca-style data (`instruction` / `input` / `output`) |
| [`examples/lora_hyperparameters.yaml`](examples/lora_hyperparameters.yaml) | Every LoRA and optimizer hyperparameter set and annotated: rank, alpha, dropout, explicit target modules, `modules_to_save`, betas |
| [`examples/sft_sharegpt_ddp.yaml`](examples/sft_sharegpt_ddp.yaml) | LoRA on ShareGPT conversations with DDP |
| [`examples/sft_hub_dataset.yaml`](examples/sft_hub_dataset.yaml) | Fine-tuning on a Hub dataset (UltraChat 200k) |
| [`examples/long_context.yaml`](examples/long_context.yaml) | 32k-token packed SFT, padding-free and document-isolated |
| [`examples/moe_lora.yaml`](examples/moe_lora.yaml) | LoRA on a Mixture-of-Experts model |
| [`examples/qlora.yaml`](examples/qlora.yaml) | QLoRA: 4-bit base model + LoRA (DDP, needs `bitsandbytes`) |
| [`examples/cpt.yaml`](examples/cpt.yaml) | Continual pre-training on raw text (`{"text": ...}` per line) |
| [`examples/eval.yaml`](examples/eval.yaml) | Fine-tuning with validation metrics and a benchmark during training |
| [`examples/inference.yaml`](examples/inference.yaml) | `bhaskera-infer` / `InferenceEngine` |
| [`examples/optimizers/`](examples/optimizers) | `torch_native` (any `torch.optim` class), `muon`, `ademamix`, `adan`, `lion` |

Also here: [`benchmarks/`](benchmarks) — the exact configs behind [docs/BENCHMARKS.md](../docs/BENCHMARKS.md); [`legacy/`](legacy) — configs from earlier releases, kept for reference.

## Writing your own

Start from the closest example and change four things:

1. **Model** — `model.name`: a Hub id (`meta-llama/Llama-3.1-8B-Instruct`) or a local directory with a Hugging Face checkpoint (`/models/my-model`). Add `trust_remote_code: true` for models that ship their own code, and `attn_impl: flash_attention_2` for long sequences.
2. **Data** — local files: `name: local`, `train_path:` (a file, directory or glob of `.jsonl` / `.json` / `.parquet`), and `format:`

   | `format` | One line of your file |
   |---|---|
   | `chatml` | `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` |
   | `alpaca` | `{"instruction": "...", "input": "...", "output": "..."}` |
   | `sharegpt` | `{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}` |
   | raw text (CPT) | `{"text": "..."}` with `name: local_cpt`, `is_cpt: true` |

   Losses cover assistant turns only, read from the model's own chat template. Set `pack_sequences: true` to pack conversations into rows without padding, and `seq_len` for the row length.
3. **Method** — full fine-tuning (default), `lora: {enabled: true}`, or QLoRA (`model.quantization: qlora` + `training.distributed.strategy: ddp`).
4. **Schedule** — `training.lr`, `max_steps`, `batch_size` (rows per GPU) and `grad_accum`.

Distributed defaults are FSDP2 with one shard unit and one activation checkpoint per decoder layer, BF16 — usually right; see `training.distributed` in the reference to change them.

## Optimizers

`training.optimizer.backend` selects where the optimizer comes from:

```yaml
training:
  optimizer:
    backend: default          # fused AdamW, betas (0.9, 0.95) — no other keys needed
```

```yaml
training:
  optimizer:
    backend: torch            # any class in torch.optim
    class_name: NAdam
    kwargs: {betas: [0.9, 0.999], decoupled_weight_decay: true}
```

```yaml
plugins:
  optimizers: ["bhaskera.plugins.optimizers.muon"]   # module that registers the plugin
training:
  optimizer:
    backend: plugin
    name: muon
    kwargs: {momentum: 0.95}
```

`kwargs` go to the optimizer's constructor; `lr` and `weight_decay` default to `training.lr` / `training.weight_decay`. Weight decay is applied to ≥ 2-D tensors only.

**Native PyTorch optimizers** (`backend: torch`, torch 2.14): `Adam`, `AdamW`, `Adamax`, `NAdam`, `RAdam`, `Adagrad`, `Adadelta`, `Adafactor`, `RMSprop`, `Rprop`, `SGD`, `ASGD`. Not usable through this path: `LBFGS` (needs a closure), `SparseAdam` (sparse gradients only), `Muon` (accepts 2-D tensors only — use the `muon` plugin).

**Plugins shipped with Bhaskera** (`backend: plugin`):

| `name` | Method | Notes |
|---|---|---|
| `muon` | Muon — orthogonalised momentum for hidden matrices, AdamW for embeddings / head / 1-D (Jordan et al. 2024; Liu et al. 2025) | FSDP2- and MoE-aware; with the default `adjust_lr: match_adamw` use your AdamW lr and weight decay |
| `ademamix` | AdEMAMix — mixture of a fast and a slow gradient EMA (Pagliardini et al. 2024) | one extra state vs AdamW; `alpha`, `betas: [b1, b2, b3]`, `warmup_steps` |
| `adan` | Adan — adaptive Nesterov momentum (Xie et al., TPAMI 2024) | two extra states vs AdamW; `betas: [0.98, 0.92, 0.99]` |
| `lion` | Lion — sign momentum (Chen et al. 2023) | half the state of AdamW; use a 3–10× smaller lr |
| `galore` | GaLore — low-rank gradient projection (Zhao et al. 2024) | experimental; not validated under FSDP2 in this release |

**Your own optimizer** — a module that registers a builder:

```python
# my_pkg/my_opt.py
from bhaskera.trainer.optimizer_registry import register_optimizer
from bhaskera.plugins.optimizers._common import kwarg, split_params

@register_optimizer("my_opt")
def build(model, train_cfg):
    groups = split_params(model, kwarg(train_cfg, "weight_decay", 0.0))   # matrix / embed / vector
    return MyOptimizer(groups["matrix"] + groups["embed"] + groups["vector"],
                       lr=kwarg(train_cfg, "lr", 1e-3))
```

```yaml
plugins: {optimizers: ["my_pkg.my_opt"]}
training: {optimizer: {backend: plugin, name: my_opt}}
```

Under FSDP2 parameters and gradients are DTensors: element-wise updates work unchanged; updates that need the whole matrix (orthogonalisation, low-rank projection) must gather it — see `plugins/optimizers/muon.py`.
