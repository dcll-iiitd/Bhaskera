# Bhaskera Code Flow and Options

This document maps the executable entry points in `pyproject.toml`, their downstream
code paths, and the configuration and registry choices currently implemented in the
repository. Paths are relative to the repository root.

## Entry-Point Tree

```text
Bhaskera
├── bash setup.sh [--cpu --no-vllm --no-flash-attn --dev --venv --cuda]
│   ├── detect CUDA: override → CUDA_HOME → nvcc → nvidia-smi → Spack → SLURM probe
│   ├── create a Python 3.12 environment with uv (re-runs update it in place)
│   ├── install vLLM (pins torch) or plain torch → editable package
│   ├── flash-attn: cached wheel → prebuilt wheel → source build with a CUDA toolkit matching torch
│   └── smoke test → print next steps → generate bhaskera-activate.sh
├── bhaskera-tokenize → bhaskera.launcher.tokenize:main
│   ├── load YAML → apply CLI overrides → resolve split(s)
│   ├── prefetch Hugging Face tokenizer → private Ray instance (or join RAY_ADDRESS)
│   ├── RAW_REGISTRY[data.name] → raw Ray Dataset
│   ├── optional format renderer → tokenize/pack → Parquet cache
│   └── print tokenized_path / val_tokenized_path YAML snippet
├── bhaskera-train → bhaskera.launcher.train:main
│   ├── load YAML → load optimizer plugins → configure monitoring
│   ├── join RAY_ADDRESS or start a private Ray instance (launcher/ray_utils.py)
│   ├── REGISTRY[data.name] → cached/tokenized training Dataset
│   ├── optional validation Dataset
│   └── Ray TorchTrainer → one worker_fn per GPU
│       ├── rebuild Config → load plugins → seed rank
│       ├── build_model
│       │   ├── registered loader or Hugging Face AutoModelForCausalLM
│       │   ├── quantization: none | qlora (QLoRA requires DDP)
│       │   ├── introspect model → ModelProfile
│       │   ├── optional Liger kernels
│       │   ├── MoE: verified grouped-GEMM experts · fused linear + CE head
│       │   └── optional LoRA
│       ├── wrap_model: fsdp | ddp
│       ├── logger fan-out: ray | mlflow | wandb | disabled
│       └── trainer.train
│           ├── optimizer: default AdamW | torch.optim class | plugin
│           ├── checkpoint resume → verify packed-document isolation → epoch/micro-batch loop
│           ├── forward → optional MoE aux loss → backward → grad sync/clip
│           ├── optimizer step → warmup/cosine scheduler → metrics
│           ├── optional validation/benchmarks with optimizer offload
│           └── DCP checkpoint save/prune → finish loggers
├── bhaskera-infer → bhaskera.launcher.infer:main
│   ├── prompt or prompt file → YAML/default Config → CLI overrides
│   ├── InferenceEngine.load (inference.backend: auto | vllm | hf)
│   │   ├── vLLM when importable + GPU (falls back to HF if the engine cannot be built)
│   │   └── otherwise Hugging Face generate (left-padded micro-batches, HF's own cache)
│   ├── prompts → chat template → token ids (identical for both backends)
│   ├── generate → strip special tokens → split reasoning / answer (think tags from vocab)
│   └── print completions + throughput → optional JSONL output file
├── bhaskera-diag → bhaskera.launcher.diagnostics:main
│   └── Ray TorchTrainer → per-GPU bf16 all-reduce and NCCL bandwidth test
├── bhaskera-dashboard → bhaskera.launcher.dashboard:main
│   ├── start → detached MLflow UI and saved PID/config
│   ├── stop → stop the MLflow UI it started (checked: same user, mlflow process)
│   ├── status → report process/store/port
│   └── tunnel → print ssh -L command
├── bhaskera-export → bhaskera.launcher.export:main
│   ├── rebuild the model on CPU from the training config
│   ├── --checkpoint DIR | --latest | --all → load DCP shards (no process group)
│   └── --lora merged | adapter | both → HF directory and/or PEFT adapter
└── sbatch [--nodes --gres --partition ...] scripts/submit.sh --config ... [training options]
    ├── activate environment → NCCL: AWS EFA plugin / InfiniBand auto / TCP interface
    ├── GPUs per node from the allocation → Ray head address and worker count
    └── ray symmetric-run → python -m bhaskera.launcher.train
```

Installed commands can also be run as modules, for example
`python -m bhaskera.launcher.train`.

## Command-Line Options

### `bhaskera-train`

| Option                  | Default               | Effect                                              |
| ----------------------- | --------------------- | --------------------------------------------------- |
| `--config PATH`         | required              | YAML configuration file.                            |
| `--num-workers N`       | detected GPUs         | One Ray training worker per GPU.                    |
| `--max-failures N`      | `2`                   | Ray Train restart tolerance.                        |
| `--storage-path PATH`   | `checkpoint.save_dir` | Ray Train result/checkpoint root.                   |
| `--no-dashboard`        | false                 | Disable Ray Dashboard and its automatic Ray logger. |
| `--dashboard-port PORT` | YAML / `8265`         | Override the Ray Dashboard port.                    |

`RAY_ADDRESS` selects an existing cluster (token authentication is handled when a Ray
token is available). Without it, the launcher starts a private Ray instance — it never
attaches to, stops or kills other Ray processes on the machine, and picks a free port when
the configured dashboard / metrics port is taken. `SLURM_NNODES` and `SLURM_GPUS_PER_NODE`
override local GPU counting when both are present.

### `bhaskera-tokenize`

| Option                          | Default            | Effect                                                    |
| ------------------------------- | ------------------ | --------------------------------------------------------- |
| `--config PATH`                 | required           | YAML configuration file.                                  |
| `--dataset NAME`                | `data.name`        | Dataset registry key.                                     |
| `--storage-path PATH`           | `data.cache_dir`   | Parquet cache root; one must be set.                      |
| `--overwrite`                   | false              | Ignore an existing valid cache.                           |
| `--num-workers N`               | `data.num_workers` | Ray CPU tokenizer workers.                                |
| `--split {train,val,both,none}` | `train`            | Split handling; only `local` supports separate train/val. |
| `--format NAME`                 | `data.format`      | `chatml`, `alpaca`, `sharegpt`, or a registered renderer. |
| `--train-path PATH`             | `data.train_path`  | Local training file, directory, or glob.                  |
| `--val-path PATH`               | `data.val_path`    | Local validation file, directory, or glob.                |

### `bhaskera-infer`

Exactly one of `--prompt TEXT` and `--prompt-file FILE` is required.

| Group          | Options                                                                                        |
| -------------- | ---------------------------------------------------------------------------------------------- |
| Model/config   | `--config PATH`, `--model ID`, `--trust-remote-code`, `--backend auto\|vllm\|hf`, `--device` (HF), `--tp N` (vLLM) |
| Generation     | `--max-new-tokens N`, `--temperature F`, `--top-p F`, `--top-k N`, `--greedy` / `--no-sample`, `--seed N` |
| Prompting      | `--system-prompt TEXT`, `--no-chat-template`                                                   |
| Output/runtime | `--show-reasoning` / `--show-thinking`, `--output-file FILE` (JSONL), `-v` / `--verbose`       |

CLI values override YAML only when given (unset flags leave the config untouched).
`--backend hf` (or `inference.backend: hf`) disables vLLM.

### `bhaskera-export`

| Option | Default | Effect |
| --- | --- | --- |
| `--config PATH` | required | The training YAML the checkpoints came from. |
| `--checkpoint DIR` / `--latest` / `--all` | model as built | One checkpoint, the newest, or every complete one under `checkpoint.save_dir` (`--all` writes `<out>/step_XXXXXXX/`). |
| `--save-dir DIR` | `checkpoint.save_dir` | Where `--latest` / `--all` look. |
| `--out DIR` | required | Output directory (written atomically). |
| `--lora merged\|adapter\|both` | `merged` | LoRA runs: merged model, PEFT adapter, or both (`<out>/merged`, `<out>/adapter`). |
| `--dtype bfloat16\|float16\|float32` | source dtypes | Cast the merged weights. |
| `--shard-gb N` | `5` | Safetensors shard size. |

### `bhaskera-diag`

`--num-workers N` defaults to `torch.cuda.device_count()`. Each worker gets one GPU.

### `bhaskera-dashboard`

Usage: `bhaskera-dashboard [start|stop|status|tunnel] [options]`; action defaults to
`start`.

| Option              | Default          | Effect                                           |
| ------------------- | ---------------- | ------------------------------------------------ |
| `--store DIR`       | `~/mlflow-runs`  | MLflow store directory (`mlflow.db` + `artifacts/`). |
| `--host ADDR`       | `127.0.0.1`      | Interface to bind; reach it via the printed tunnel. |
| `--port N`          | `5000`           | UI and SSH tunnel port.                          |
| `--login-node HOST` | current hostname | Tunnel destination shown to the user.            |
| `--user USER`       | omitted          | SSH username in the tunnel command.              |
| `--no-save`         | false            | Do not save start settings under `~/.bhaskera/`. |
| `-v`, `--verbose`   | false            | Debug logging.                                   |

`MLFLOW_TRACKING_URI` and `MLFLOW_PORT` are environment overrides; explicit CLI values
win. An existing old-style MLflow file store is still served, with a migration hint. State is persisted in `~/.bhaskera/mlflow-ui.json`.

### Shell Entrypoints

- `setup.sh --help` lists its flags (`--venv`, `--cuda`, `--cpu`, `--no-vllm`,
  `--no-flash-attn`, `--dev`); each also works as an environment variable
  (`BHASKERA_VENV`, `BHASKERA_CUDA`, `BHASKERA_NO_VLLM`, `BHASKERA_NO_FLASH_ATTN`), plus
  `BHASKERA_WHEEL_CACHE`, `BHASKERA_FLASH_ATTN_WHEEL`, `BHASKERA_SPACK_SETUP`, `MAX_JOBS`.
- `scripts/submit.sh` forwards every argument to the training parser (`--config` is
  required; `--num-workers` defaults to nodes × GPUs per node read from the allocation).
  Its SBATCH defaults (2 nodes, 8 GPUs/node, 32 CPUs/task, 24 h, no partition) are
  overridable on the `sbatch` command line.

## YAML Configuration Options

Every key, its default and its meaning is in [`configs/reference.yaml`](../configs/reference.yaml) — kept equal to `src/bhaskera/config.py` by a test, so it is the one place to look. Two keys are parsed but not used yet: `moe.router_z_loss_weight` and `training.max_grad_skip_steps`; `moe.freeze_router` freezes routers in full fine-tuning (LoRA runs use `lora.freeze_router`). `fsdp.sharding_strategy: HYBRID_SHARD` and `fsdp.cpu_offload` warn that they are not implemented.

## Built-In Registries and Extension Options

```text
Datasets
├── ultrachat       (HF UltraChat; raw text column: prompt)
├── openassistant   (HF OpenAssistant Guanaco; text)
├── redpajama       (HF RedPajama sample; text)
├── local           (JSONL/JSON/Parquet train and validation files)
└── local_cpt       (local files with continual sequence packing)

Formats
├── chatml          options: messages_field
├── alpaca          fields: instruction, input, output
└── sharegpt        options: conversations_field, role_map

Optimizer plugins (backend: plugin; list the module under plugins.optimizers)
├── muon            module: bhaskera.plugins.optimizers.muon      (hybrid Muon + AdamW; FSDP2/MoE-aware)
├── ademamix        module: bhaskera.plugins.optimizers.ademamix
├── adan            module: bhaskera.plugins.optimizers.adan
├── lion            module: bhaskera.plugins.optimizers.lion
└── galore          module: bhaskera.plugins.optimizers.galore    (experimental)

Validation metrics
├── loss
├── perplexity
└── token_accuracy

Benchmarks
├── hellaswag
├── arc_easy
└── arc_challenge
```

The `torch` optimizer backend also accepts any optimizer class exposed by
`torch.optim`. Custom integrations use `@register`, `@register_raw`,
`@register_format`, `@register_optimizer`, `@register_metric`,
`@register_benchmark`, or `@register_model`. Dataset modules must be imported from
`src/bhaskera/data/datasets/__init__.py`; optimizer plugin modules must be listed in
`plugins.optimizers` so registration runs in both the Ray driver and workers.

## Example Config Catalog

`configs/` contains ready-made paths through the tree:

- `configs/examples/`: minimal configs per task; `configs/reference.yaml`: every key with its default; `configs/benchmarks/`: the benchmark runs; `configs/legacy/`: earlier configs.