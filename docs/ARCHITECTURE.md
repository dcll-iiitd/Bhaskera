# Bhaskera — Architecture & Technical Reference

> **Audience.** This document is written for engineers who will operate, debug, or extend Bhaskera. It assumes familiarity with PyTorch distributed training, Ray, transformer architecture, and HPC/SLURM. Per-module behaviour is documented in each sub-package's `README.md`; this document covers the **system-level architecture, the design decisions behind it, and the contracts between subsystems**.

---

## Table of contents

1. [What Bhaskera is](#1-what-bhaskera-is)
2. [System architecture](#2-system-architecture)
3. [Process model & control flow](#3-process-model--control-flow)
4. [Module-by-module deep dive](#4-module-by-module-deep-dive)
   - 4.1 [`config`](#41-config--single-source-of-truth)
   - 4.2 [`introspect`](#42-introspect--structural-model-detection)
   - 4.3 [`data`](#43-data--ray-data-pipeline-and-persistent-tokenization)
   - 4.4 [`models`](#44-models--hf-loader-liger-kernel-lora-qlora)
   - 4.5 [`distributed`](#45-distributed--fsdp2-ddp-and-dcp-checkpointing)
   - 4.6 [`trainer`](#46-trainer--the-pure-training-loop)
   - 4.7 [`launcher`](#47-launcher--cli-entry-points)
   - 4.8 [`utils`](#48-utils--telemetry-throughput-loggers)
   - 4.9 [`evaluation`](#49-evaluation--distributed-validation-and-benchmarks)
   - 4.10 [`plugins`](#410-plugins--optimizer-metric-and-benchmark-extensions)
   - 4.11 [`serving`](#411-serving--handing-weights-to-vllm-export-and-rl-weight-sync)
   - 4.12 [`inference`](#412-inference--vllm-first-hf-fallback)
   - 4.13 [transformers 5 and legacy remote code](#413-transformers-5-and-legacy-remote-code)
5. [Cross-cutting design decisions](#5-cross-cutting-design-decisions)
6. [Data flow](#6-data-flow)
7. [Extension guide](#7-extension-guide)
8. [Operational concerns](#8-operational-concerns)
9. [Repository layout](#9-repository-layout)

---

## 1. What Bhaskera is

Bhaskera is a **Ray-native distributed LLM training and inference framework** built on top of PyTorch, Ray ≥ 2.10, HuggingFace Transformers 5 and (for inference / RL rollouts) vLLM. It targets the operating regime between a single-node toy script (`torchrun`-style) and a heavyweight in-house platform (Megatron / NeMo). Concretely it provides:

- **Distributed training** with FSDP2 (composable `fully_shard`) or DDP, chosen via config.
- **MoE support** for any model whose architecture is structurally describable — per-expert `experts: nn.ModuleList` blocks (remote code such as Param2 / Sarvam; fused by Bhaskera into grouped GEMM) and transformers-5 stacked-expert blocks (Qwen-MoE, OLMoE, DeepSeek, …; run by transformers' own `grouped_mm` experts).
- **LoRA / PEFT** with auto-discovered target modules (no model-specific hardcoding).
- **QLoRA** via BitsAndBytes NF4 4-bit quantization, constrained to the DDP strategy (FSDP2 is incompatible with `Params4bit` tensors and is rejected at config validation time).
- **Ray Data**-driven dataset pipeline with a **persistent tokenization cache** keyed on `(model_name, seq_len, dataset_name, format)`.
- **Continual Pre-Training (CPT)** via a continuous sequence-packing mode (`is_cpt: true`) for local JSONL corpora.
- **Long-context SFT** — FFD packing (`pack_sequences: true`) with padding-free, document-isolated flash-attention varlen, verified per model at startup (§4.6.1).
- **Pluggable chat-data renderers** (ChatML / Alpaca / ShareGPT / custom) via a decorator-based registry.
- **Sharded checkpointing** using `torch.distributed.checkpoint` (DCP) with atomic write semantics.
- **Push-based observability** via MLflow over a shared `$HOME` filesystem (no Prometheus / Grafana / auth required) plus the Ray Dashboard, with optional W&B fan-out.
- **Inference** through vLLM (preferred) with a plain HF `generate()` fallback (§4.12), and RL-ready weight export / in-place vLLM weight sync (§4.11).
- **Pluggable evaluation subsystem** — in-training distributed validation (loss, perplexity, token accuracy) and LM benchmarks (HellaSwag, ARC-Easy, ARC-Challenge) with a `@register_benchmark` / `@register_metric` decorator API.
- **Pluggable optimizer system** — built-in PyTorch optimizers selectable by class name, and fully custom optimizers registered via `@register_optimizer` plugins.
- **SLURM-aware launch** with NCCL auto-tuning for InfiniBand / RoCE / TCP.

The design ethos is **"zero hardcoded model names anywhere"**: every architecture-dependent decision is delegated to a single introspection pass that produces a `ModelProfile`, and every downstream subsystem consumes that profile. This is the property that makes the framework extensible to a new architecture without touching the trainer, distributed wrap, LoRA, MoE loss, or checkpointing code.

---

## 2. System architecture

### 2.1 Layered view

```
┌──────────────────────────────────────────────────────────────────┐
│                       Launcher (CLI entrypoints)                 │
│    bhaskera-train  bhaskera-tokenize  bhaskera-infer             │
│    bhaskera-dashboard  bhaskera-diag                             │
└──────────────────────────────────────────────────────────────────┘
                              │
                              │  load YAML → Config dataclass
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                         Ray Cluster (head + workers)             │
│                  ╔══════════════════════════════════╗            │
│                  ║      Ray Train TorchTrainer      ║            │
│                  ╚══════════════════════════════════╝            │
│                              │                                   │
│              ┌───────────────┼───────────────┐                   │
│              ▼               ▼               ▼                   │
│         worker_fn       worker_fn       worker_fn   (one per GPU)│
└──────────────────────────────────────────────────────────────────┘
                              │
                              │   each worker:
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  build_model ──► introspect_model ──► (optional) apply_lora      │
│         │                                                        │
│         ▼                                                        │
│  wrap_model (FSDP2 | DDP)  ◄── consumes ModelProfile             │
│         │                                                        │
│         ▼                                                        │
│  trainer.train ──► gradient accumulation loop ──► DCP checkpoint │
│         │         ▲             │                                │
│         │         │             ▼                                │
│         │         │   EvaluationLifecycle                        │
│         │         │   (validation + benchmarks mid-training)     │
│         │         │                                              │
│         │       ray.train.get_dataset_shard("train")             │
│         │                ▲                                       │
│         │                │                                       │
│         └────────► MultiLogger (MLflow + W&B + Ray)              │
└──────────────────────────────────────────────────────────────────┘
                              ▲
                              │  pre-tokenized parquet on shared FS
                              │
┌──────────────────────────────────────────────────────────────────┐
│  bhaskera-tokenize  (one-shot, runs on CPUs before training)     │
│  ↳ Ray Data → format renderer → TokenizerActor → parquet cache   │
└──────────────────────────────────────────────────────────────────┘
```

### 2.2 Subsystem responsibilities

| Subsystem              | Responsibility                                                                                | Key contract                                                                  |
| ---------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `bhaskera.config`      | Parse YAML → typed dataclasses; defaults; round-trip via `.as_dict()` / `Config.from_dict()`. | Frozen dataclass tree; immutable shape; field names match YAML keys.          |
| `bhaskera.introspect`  | One-shot structural detection of the model: layer classes, expert modules, routers, dtype.    | Returns `ModelProfile`; no model-name checks; pure structural inference.      |
| `bhaskera.data`        | Build a `ray.data.Dataset` from a registered dataset name; cache tokenization on disk.        | `build_ray_dataset(cfg, world_size)` returns a tokenized, partitioned dataset.|
| `bhaskera.models`      | Instantiate the HF model, apply Liger Kernel, attach LoRA/QLoRA.                             | `build_model(cfg, device)` returns `(model, profile)`.                        |
| `bhaskera.distributed` | Wrap the model for FSDP2 or DDP; save/load DCP checkpoints; per-expert sharding.             | `wrap_model(model, cfg, local_rank, profile)`; `save_checkpoint`, `load_checkpoint`. |
| `bhaskera.trainer`     | Forward / backward / step loop; grad accumulation; MoE aux loss; throughput; checkpoint cadence; in-loop evaluation lifecycle. | `train(model, dataset, cfg, profile, rank, local_rank, tracker, world_size)`. |
| `bhaskera.launcher`    | CLI parsing, Ray cluster init, SLURM-aware GPU counting, `TorchTrainer.fit()`.                | Stdlib `argparse` entrypoints; exit codes preserved.                          |
| `bhaskera.utils`       | pynvml/psutil telemetry, throughput tracker, MLflow/W&B/Ray loggers.                             | `BaseLogger.log(metrics, step)`; never raises into the training loop.         |
| `bhaskera.evaluation`  | Distributed validation loop + benchmark execution; lazy tokenizer load; `Evaluator` facade.  | `Evaluator.run_validation(val_dataset)`, `Evaluator.run_benchmarks()`.        |
| `bhaskera.plugins`     | Dynamically loaded metric, benchmark, and optimizer extensions registered via decorators.     | `@register_metric`, `@register_benchmark`, `@register_optimizer`; lazy import on first use. |

---

## 3. Process model & control flow

Bhaskera runs as a Ray cluster. The two relevant process types are:

**Driver (one process).** Started by `bhaskera-train` on the head node. Responsible for: parsing config, loading plugins (`load_plugins(cfg)`), initialising Ray, building the tokenized `ray.data.Dataset` (a lazy reference — no I/O until consumed), instantiating `TorchTrainer`, calling `.fit()`. On SLURM the driver lives inside the `srun ray symmetric-run` invocation.

**Training workers (one process per GPU).** Spawned by Ray Train's `TorchTrainer`. Each runs `bhaskera.launcher.worker.worker_fn`. Each worker has its own `torch.distributed` rank, its own GPU, and its own dataset shard via `ray.train.get_dataset_shard("train")`. Workers communicate via NCCL collectives — Ray itself is *not* on the hot path during a training step.

The handoff from Ray to the training loop is deliberate: Ray handles cluster orchestration, placement groups, failure recovery, and dataset sharding; PyTorch handles everything inside a step (forward, backward, all-reduce, optimizer step). This separation means a step is governed by NCCL latency only — Ray's actor/RPC layer is bypassed once training has started.

### 3.1 Worker startup sequence

```
1.  Config.from_dict(cfg_dict)          # deserialise from Ray Train's train_loop_config
2.  load_plugins(cfg)                   # import optimizer plugins declared in cfg.plugins
3.  Ray Train context → rank, local_rank, world_size
4.  torch.cuda.set_device(local_rank)
5.  Seed (base_seed + rank) so each rank shuffles differently but reproducibly
6.  Get dataset shard for THIS rank (Ray Data handles partitioning)
7.  build_model(cfg, load_device)
    ├─ build_quantization_config(cfg)    → BitsAndBytesConfig (QLoRA) or None
    ├─ AutoModelForCausalLM.from_pretrained(..., quantization_config=...)
    ├─ introspect_model(model)           → ModelProfile
    ├─ _maybe_apply_liger_kernel(model)  → Triton-fused kernels (no-op if unsupported)
    ├─ apply_fused_moe(model, cfg, profile) → grouped-GEMM experts, verified per block (MoE)
    ├─ maybe_enable_fused_ce(model, cfg)  → LM head returns chunked CE when armed
    └─ apply_lora(model, cfg, profile)   → PEFT, with dtype cast under FSDP
8.  wrap_model(model, cfg, local_rank, profile)
    ├─ FSDP path: [opt-in per-expert fully_shard] → per-layer fully_shard → root
    │             fully_shard, then per-decoder-layer activation checkpointing
    └─ DDP path:  activation checkpointing (pre-wrap) → DDP(...)
9.  build_logger(cfg, rank, world_size)  → MultiLogger (per-rank policy)
10. trainer.train(model, dataset, cfg, profile, rank, local_rank, tracker, world_size)
```

Step 2 (`load_plugins`) fires the `@register_optimizer` side effects for any plugins listed in `cfg.plugins.optimizers` before the optimizer is built in step 10.

### 3.2 Per-step control flow (inside `_run_epoch`)

```
for each optimizer step:
    micro_losses = []
    for micro_step in range(grad_accum):
        batch = next(loader_iter)
        is_last = (micro_step == grad_accum - 1)
        _set_grad_sync(model, enabled=is_last)   # FSDP2 set_requires_gradient_sync
                                                  # or DDP require_backward_grad_sync
        with autocast_ctx:                        # DDP only; FSDP uses MixedPrecisionPolicy
            out = model(**forward_kwargs)              # labels=None for MoE / fused CE
            ce = out.logits if profile.fused_ce else causal_ce(out.logits, labels)
            loss = (ce + aux_weight * extract_aux_loss(out, profile)) / grad_accum
            loss.backward()
        micro_losses.append(out.loss.detach())

    grad_norm = model.clip_grad_norm_(grad_clip)  # FSDP-aware when available

    if not isfinite(grad_norm):
        optimizer.zero_grad(); continue           # skip non-finite step

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    log(window_loss, lr, grad_norm, throughput, expert_utilization)

    # ── In-loop evaluation ───────────────────────────────────────────
    if evaluator.should_run_validation(step):
        with eval_lifecycle.pause_for_evaluation():
            metrics = evaluator.run_validation(val_dataset)
            logger.log(metrics, step)

    if evaluator.should_run_benchmark(step):
        with eval_lifecycle.pause_for_evaluation():
            metrics = evaluator.run_benchmarks()
            logger.log(metrics, step)
```

Two non-obvious properties of this loop:

1. **Single-precision-policy mixed precision under FSDP.** When `strategy=fsdp`, the autocast context is a no-op (`contextlib.nullcontext()`). FSDP2's `MixedPrecisionPolicy(param_dtype, reduce_dtype, output_dtype)` is the *single source of truth* for mixed precision — wrapping the forward in `torch.autocast` on top of FSDP2 produces double-casting and breaks gradient reduction. Under `strategy=ddp` autocast is the only mixed-precision mechanism, so it is enabled.

2. **The grad-sync toggle is the only thing that makes gradient accumulation efficient.** Without it, every micro-step triggers a full all-reduce; with it, the all-reduce fires once per optimizer step. `_set_grad_sync` dispatches by wrapper type — FSDP2's composable `set_requires_gradient_sync(model, enabled)`, DDP's `require_backward_grad_sync`, or no-op for single-GPU. DDP's `static_graph=True` mode is incompatible with mid-run toggling and is detected via a stable attribute `_bhaskera_static_graph` set in `ddp.py`.

---

## 4. Module-by-module deep dive

### 4.1 `config` — single source of truth

The config system is a tree of `@dataclass` types:

```
Config
├── PluginsConfig          (plugins.optimizers: list of import paths)
├── ModelConfig            (name, dtype, attn_impl, trust_remote_code, use_liger_kernel, quantization)
├── DataConfig             (name, seq_len, is_cpt, tokenized_path, format, path, ...)
├── LoraConfig
├── MoEConfig
├── OptimizerConfig        (backend: "default"|"torch"|"plugin", class_name, name, kwargs)
├── TrainingConfig         (batch_size, grad_accum, lr, ..., optimizer: OptimizerConfig)
│   └── DistributedConfig
│       ├── FSDPConfig
│       └── DDPConfig
├── CheckpointConfig
├── LoggingConfig
├── EvaluationConfig       (enabled, offload_optimizer, validation, benchmarks)
│   ├── ValidationConfig   (dataset, every_n_steps, every_n_epochs, metrics: list[str])
│   └── BenchmarksConfig   (every_n_steps, every_n_epochs, tasks: list[str])
├── InferenceConfig        (backend, sampling, chat_template, …)
│   └── VLLMConfig         (tensor_parallel_size, memory, prefix caching, kv dtype, engine_kwargs)
└── MonitoringConfig
    └── MetricsConfig
```

**Design.** Every field has an explicit default; YAML is parsed via `yaml.safe_load` and the resulting dict is fed through `_dict_to_config`, which calls each leaf constructor explicitly rather than `**unpack`. This is intentional: an unknown YAML key (typo) is silently ignored at the leaf level, but the entire shape of the config tree is invariant — downstream code reading `cfg.training.distributed.fsdp.sharding_strategy` cannot ever see `AttributeError`. The trade-off is verbosity in `_dict_to_config`; the win is that every consumer codepath is statically typed and discoverable.

`Config.as_dict()` and `Config.from_dict()` provide a round-trip. This matters because Ray Train serialises `train_loop_config` (the config) and ships it to each worker — the dataclass tree must reconstruct identically on the worker side. The driver hands `cfg.as_dict()` to `TorchTrainer(train_loop_config=...)` and each worker calls `Config.from_dict(cfg_dict)` at the start of `worker_fn`.

### 4.2 `introspect` — structural model detection

This is the keystone of the framework. `introspect_model(model) -> ModelProfile` walks the loaded HuggingFace model exactly once and returns:

```python
@dataclass
class ModelProfile:
    is_moe: bool
    num_experts: int
    num_shared_experts: int
    experts_per_token: int
    decoder_layer_cls: Optional[type]      # e.g. LlamaDecoderLayer
    expert_module_cls: Optional[type]      # e.g. Qwen2MoeMLP
    expert_modules: list[nn.Module]        # experts still on the native forward (empty once fused)
    router_module_names: list[str]         # dotted names — used by LoRA to exclude
    has_aux_loss: bool
    aux_loss_attr: str
    lora_targets: list[str]                # short names: q_proj, k_proj, ...
    fused_moe: bool                        # set by models/moe_fused.py
    fused_ce: bool                         # set by models/fused_ce.py
    model_dtype: torch.dtype
    num_hidden_layers: int
    model_type: str
```

**No model-name checks anywhere.** Detection is purely structural:

- **Decoder layer class.** Walks known attribute paths (`model.layers`, `transformer.h`, `gpt_neox.layers`, `model.decoder.layers`) looking for a `nn.ModuleList` whose `len` equals `config.num_hidden_layers` and whose children share a class. Falls back to a brute-force walk if no path matches.

- **MoE expert modules.** Finds every `nn.ModuleList` whose leaf attribute name is in `_EXPERT_LEAF_NAMES` with `len >= 2`, and every *stacked* experts container (same leaf names, holding 3-D `[E, out, in]` parameters — the transformers-5 layout; counted in `profile.stacked_expert_containers`, with `expert_modules` left empty because there are no per-expert modules). Records the parent path of each container. Shared experts run on every token and are only listed next to a per-expert ModuleList.

- **Routers.** The historical bug here was substring matching: looking for `"gate" | "router" | "switch"` in module names finds `gate_proj` in every SwiGLU model (Llama, Mistral, Qwen, Gemma) and incorrectly flags it as a router. The current implementation **restricts router search to modules whose parent is the parent of an experts container**. SwiGLU's `gate_proj` lives under `MLP`, never under a parent of `experts`, so it is correctly classified as a regular projection and included in LoRA targets. A router also scores every expert, so when its weight is 2-D it must have `num_experts` rows — this drops look-alikes such as a shared-expert gate (`Linear(H, 1)`).

- **LoRA targets.** Walks one sample decoder layer, collects every `nn.Linear` short name, removes any that appear in `router_module_names`. Returns a sorted list of short names suitable for `peft.LoraConfig(target_modules=...)`.

The contract for `ModelProfile` is consumed by `models.moe_fused` (which MoE blocks to fuse), `distributed.fsdp` (for per-layer sharding), `distributed.ddp` (to force `find_unused_parameters=True` while native MoE experts remain), `models.lora` (for target discovery and router freezing), and `trainer.moe` (for aux loss extraction with shape inference).

**Adding support for a new architecture** generally requires zero changes here — if the new model uses a `nn.ModuleList` of layers and (for MoE) an `experts` container, introspection just works. If a model has a completely novel layout, extend `_LAYER_CONTAINER_ATTRS` or `_EXPERT_LEAF_NAMES` rather than special-casing downstream code.

### 4.3 `data` — Ray Data pipeline and persistent tokenization

The data layer has three pieces that compose: a **dataset registry**, a **format registry**, and a **tokenizer with a persistent on-disk cache**. It also supports a **Continual Pre-Training (CPT)** mode for packing raw text corpora.

**Dataset registry (`data.registry`).** Two parallel registries:
- `REGISTRY` — `name -> (cfg, world_size) -> tokenized ray.data.Dataset`
- `RAW_REGISTRY` — `name -> (cfg, split=None) -> raw ray.data.Dataset`
- `TEXT_COL` — `name -> column name to tokenize`

`@register("ultrachat")` registers the tokenized builder; `@register_raw("ultrachat", text_col="prompt")` registers the raw builder used by `bhaskera-tokenize`. Keeping them separate lets new datasets opt into either or both modes.

Built-in datasets: `ultrachat`, `openassistant`, `redpajama`, `local_chat` (generic JSONL/JSON/Parquet loader), `local_cpt` (CPT continuous packing).

**Continual Pre-Training (`data/datasets/local_cpt.py`).** When `data.is_cpt: true` is set, the tokenizer pipeline reads raw JSONL text documents and **continuously packs** tokens into fixed-length chunks of `seq_len` tokens, discarding no context across document boundaries. This matches the pre-training objective and eliminates padding waste. The CPT path is entirely self-contained: the rest of the data pipeline (cache key, parquet output, Ray partitioning) is unchanged.

**Format registry (`data.formats`).** A renderer is a function `(row, tokenizer, options) -> str`. Built-ins:
- `chatml` — `messages: [{role, content}, ...]` → `tokenizer.apply_chat_template(...)` with manual fallback for tokenizers that have no template.
- `alpaca` — `instruction` / `input` / `output` columns with the classic Alpaca prose template; `use_chat_template: true` option switches to a two-turn chat rendering.
- `sharegpt` — `conversations: [{from, value}, ...]` with a configurable `role_map`.

Renderers are imported lazily (`_ensure_builtins_loaded`) because Ray pickles the `_TokenizerActorFactory` and ships it to every worker — importing HuggingFace at registry-import time would bloat the pickle.

**Tokenization & cache (`data.tokenize`).**

The cache key is `sha256(model_name | seq_len | dataset_name | format_name | format_options)[:16]` — deterministic across runs and machines, unlike Python's `hash()` which is randomised per-process (PEP 456).

The cache directory contains parquet shards and a `metadata.json`:

```json
{
  "model_name": "bharatgenai/Param2-17B-A2.4B-Thinking",
  "seq_len": 2048,
  "dataset_name": "ultrachat",
  "num_rows": 207866,
  "schema": ["input_ids", "attention_mask", "labels"],
  "created_at": "2025-11-12T03:18:42.193Z",
  "bhaskera_version": "3.0.0",
  "format_name": "chatml",
  "format_options": {}
}
```

`_verify_cache` checks all of: file exists, metadata fields match, at least one `.parquet` file present. Older caches (without `format_name`) keep validating when the caller requests "no format" — backwards compatible.

The tokenizer itself is a stateful Ray actor (`TokenizerActor`) loaded once per worker. It pads to `seq_len`, sets `labels[attention_mask == 0] = -100` so the LM loss ignores pad positions, filters empty rows, and emits `input_ids / attention_mask / labels` as numpy arrays.

`_compute_num_partitions` rounds the partition count up to a multiple of `world_size` (minimum 16) so every rank sees an equal number of shards — preventing the empty-shard hang that would otherwise occur when `num_partitions < world_size`.

### 4.4 `models` — HF loader, Liger Kernel, LoRA, QLoRA

**Loader (`models.loader.build_model`).** Four responsibilities:

1. **Quantization config.** `build_quantization_config(cfg)` returns a `BitsAndBytesConfig` for QLoRA mode, or `None` for the default path. When `model.quantization: qlora` and `strategy: fsdp`, a `ValueError` is raised immediately with a clear message — FSDP2 cannot shard `Params4bit` tensors.

2. **Load.** `AutoModelForCausalLM.from_pretrained(name, torch_dtype=..., attn_implementation=..., quantization_config=...)` with `low_cpu_mem_usage=True` and `trust_remote_code=cfg.model.trust_remote_code`. For FSDP the model is loaded onto CPU (FSDP handles GPU migration during sharding); for DDP it is moved to the target GPU immediately.

3. **Introspect.** Calls `introspect_model` and stores the resulting `ModelProfile`.

4. **Liger Kernel.** `_maybe_apply_liger_kernel` calls `liger_kernel.transformers._apply_liger_kernel_to_instance(model=model)`, which dispatches on `model.config.model_type` and replaces RMSNorm / RoPE / SwiGLU / CrossEntropy with Triton-fused versions for supported architectures. Any failure (package missing, unsupported architecture, runtime error) is downgraded to a warning. **Order matters.** Liger is applied *before* LoRA so PEFT wraps the already-fused modules (LoRA adapters attach to Linear children, which Liger does not touch), and *before* FSDP wrap so sharding sees the final module classes.

**Quantization (`models.quantization`).** The `build_quantization_config(cfg)` helper:
- Returns `None` when `model.quantization` is `"none"` (the default) — the existing load path is bit-for-bit identical.
- Returns a `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)` when `model.quantization: qlora`.
- Raises `ValueError` when `model.quantization: qlora` and `strategy: fsdp`.
- Imports are deferred so environments without `bitsandbytes` installed are unaffected when quantization is disabled.

**LoRA (`models.lora.apply_lora`).** The whole file is annotated because of a subtle FSDP2-vs-DDP dtype interaction:

- PEFT initialises LoRA A/B in float32 for numerical stability.
- FSDP2's `_init_mp_dtypes()` requires every parameter inside a shard group to share the same **original** dtype. If the base model is bf16 and LoRA is fp32, FSDP raises `AssertionError: FSDP expects uniform original parameter dtype`.
- **FSDP path:** cast LoRA params to base dtype after `get_peft_model`. AdamW moments are then stored in bf16, which is slightly noisier; this is mitigated by `reduce_dtype=float32` in the `MixedPrecisionPolicy`.
- **DDP / QLoRA path:** keep PEFT's fp32 default. Casting under DDP is actively harmful — AdamW state is allocated to match param dtype, and at β₂=0.95 with bf16 params the second-moment update quantises most LoRA gradients to zero at typical LRs (~2e-4), starving the optimiser. DDP's autocast already handles the bf16 forward.

Router freezing for MoE LoRA is gated by `cfg.lora.freeze_router=True`; full fine-tuning uses `cfg.moe.freeze_router` (default `False`). It freezes only parameters of the modules in `profile.router_module_names` (structural detection). The former keyword fallback (`"gate" in name`) also froze every `gate_proj` LoRA adapter and was removed.

Auto-discovered LoRA targets are short names read from one decoder layer; because PEFT matches by suffix anywhere in the tree, `gate_proj` / `up_proj` / `down_proj` would also hit every per-expert Linear. When native experts remain and `lora.include_experts` is false, `apply_lora` passes `exclude_modules=r".*\.(experts|local_experts|routed_experts)\.\d+\..*"`.

**Fused MoE experts (`models.moe_fused.apply_fused_moe`).** HF and remote-code MoE blocks run experts in a Python loop (often with a boolean-mask `nonzero` sync per expert). After Liger and before LoRA, every MoE block — the parent of an experts container — is given a *plan* inferred numerically and then verified against the block's own forward on a random probe:

- expert MLP form: which direct `nn.Linear` children are gate / up / down and which activation (candidates tried; shapes alone are ambiguous when intermediate == hidden);
- routing: a bare `[T, E]` router output is matched against softmax/sigmoid × renorm × scaling-factor candidates; a tuple router output (DeepSeek/Param2-style gates with expert bias, grouped top-k, ...) is reused verbatim — its `[T, k]` index and weight tensors are picked out by dtype and shape;
- shared experts: absent / added / sigmoid-gated;
- output structure: every non-hidden tensor in the block output is matched by value to a router output, so decoder layers and `router_logits` plumbing receive exactly what they expect.

Accepted blocks get a `FusedExperts` module (`w_in [E, n_in·I, H]`, `w_out [E, H, I]`) and a subclass of their own class whose forward sorts token→expert assignments once and runs one `torch._grouped_mm` per projection (sm90+, bf16; otherwise a sorted per-expert matmul with one host sync per block). Blocks that do not verify keep their native forward with a warning. `moe.expert_backend: native` disables fusion; `lora.include_experts: true` also disables it (PEFT needs per-expert Linears). Checkpoints store the stacked names; `to_native_state_dict(model, full_sd)` maps a full state dict back to the original per-expert keys for HF export.

**Fused linear + CE (`models.fused_ce`).** The output embedding (`get_output_embeddings()`, must be a plain `nn.Linear`) is class-swapped to a subclass that, only while the loop arms it via `labels_for(model, labels)`, returns the mean next-token CE (Liger's fused kernel, or a chunked + checkpointed PyTorch fallback) instead of `[B, T, vocab]` logits. The loop calls the model with `labels=None` and reads the loss from `out.logits`. Skipped automatically when the config post-processes logits (softcapping, logit scaling). `model.fused_linear_ce: false` disables it.

### 4.5 `distributed` — FSDP2, DDP, and DCP checkpointing

**Composability is the strategy.** Bhaskera uses FSDP2 (the new `torch.distributed._composable.fsdp.fully_shard` API), not FSDP1 (`FullyShardedDataParallel`). FSDP2 is **composable** with other PyTorch features (TP, PP, AC) and does not introduce a wrapper class — `fully_shard(module)` mutates the module in place and the wrapped model is still accessible by its original references.

**The three-step shard plan** (`distributed.fsdp.wrap_fsdp2`):

0. **fp32 units** for small modules the checkpoint keeps in fp32 (found by dtype — `high_precision_modules`; typically routers from `_keep_in_fp32_modules`): their own `fully_shard` with `param_dtype=float32`, so they are not all-gathered in bf16 inside the layer unit and route like vLLM. A model stored in fp32 overall has none.
   While per-expert loops remain (`profile.expert_modules` non-empty), the root gets `set_reduce_scatter_unused_params(True)`: each rank only has gradients for the experts its tokens reached, and FSDP2 otherwise reduce-scatters only parameters with a gradient — ranks then issue collectives of different sizes, which misalign and corrupt later all-gathers (measured on a 128-expert model: recomputed layers read weights assembled from 5 of 8 ranks) or hang. This is the FSDP2 counterpart of DDP's forced `find_unused_parameters`.
1. **Per-expert units are refused** (`shard_experts_individually=True` raises while per-expert loops remain). FSDP2 all-gathers a unit when its module is called; a per-expert loop calls only the experts its tokens reached, so ranks routing differently issue different all-gathers and the collectives misalign (found by `tests/test_fsdp_variants.py`: gloo "collective mismatch"; NCCL would hang). Experts are sharded with their decoder layer — also faster (one all-gather per layer instead of one per expert).
2. **Per-decoder-layer sharding.** Each instance of `profile.decoder_layer_cls` is shard-wrapped. `SHARD_GRAD_OP` / `HYBRID_SHARD_ZERO2` map to `reshard_after_forward=False` (ZeRO-2: one all-gather per layer per step instead of two, holding unsharded layers between forward and backward); `FULL_SHARD` / `HYBRID_SHARD` reshard (ZeRO-3). `HYBRID_*` use a 2-D `(replicate, shard)` mesh (`build_mesh`, shard groups of `hybrid_shard_size` ranks, default one node); `cpu_offload` adds `CPUOffloadPolicy`. Every unit — fp32 units, layers, root — gets the same mesh and offload policy.
3. **Root sharding.** The model itself is shard-wrapped, which finalises the FSDP state and enables `model.clip_grad_norm_(...)` for sharded grads.

`MixedPrecisionPolicy` is constructed from `fsdp.param_dtype / reduce_dtype / buffer_dtype`. For MoE, `reduce_dtype="auto"` becomes `float32` because gradients are sparse and low-precision reductions amplify routing noise.

**DDP (`distributed.ddp.wrap_ddp`).** Two MoE-specific resolutions:
- `find_unused_parameters=True` is **forced on** when `profile.is_moe` and native experts remain (`profile.expert_modules` non-empty), because expert routing then touches a different subset of params every forward. Fused experts use every expert weight every step (zero-row groups included), so a fully fused model keeps the configured value and may use `static_graph`.
- `static_graph` is **forced off** when `find_unused_parameters=True`, because DDP itself rejects the combination. The effective value is stashed on the wrapper as `_bhaskera_static_graph` so the training loop's `_set_grad_sync` can detect it without re-reading the config.

Activation checkpointing wraps each decoder layer for dense and MoE models alike (per-expert checkpointing — thousands of tiny regions that left attention un-checkpointed — is only the fallback when no decoder layer class is known). Under DDP it is applied **before** the DDP wrap (so DDP's parameter-graph snapshot sees the checkpoint-wrapped modules). The mechanism is shared with FSDP (`distributed.activation_ckpt.apply_activation_checkpointing`), which dispatches between the composable API (torch ≥ 2.4) and the legacy NO_REENTRANT wrapper.

**Checkpointing (`distributed.checkpoint`).** All checkpoints use `torch.distributed.checkpoint` (DCP) — every rank writes its shard, no rank gathers the full state dict. The on-disk layout for one checkpoint is:

```
<path>/
    model/...           # DCP shard files for model state
    optim/...           # DCP shard files for optimizer state
    meta.json           # {"step": int, "avg_loss": float}
    .complete           # sentinel — written last, only by rank 0
```

**Atomic save flow:**
1. All ranks write shards to `<path>.tmp` (DCP is a collective).
2. `dist.barrier()` waits for everyone.
3. Rank 0 renames `<path>.tmp` → `<path>`.
4. Rank 0 writes `meta.json`.
5. Rank 0 writes `.complete` last.
6. Rank 0 prunes old checkpoints.
7. `dist.barrier()` releases everyone.

`maybe_resume` only considers directories with a `.complete` sentinel — a crashed save leaves an incomplete directory but never produces a half-loaded model. The `_dcp_save` / `_dcp_load` helpers shim across the PyTorch 2.4 → 2.5 API change (the `checkpoint_id=` kwarg was removed in 2.5 in favour of `storage_writer=FileSystemWriter(path)`).

### 4.6 `trainer` — the pure training loop

The trainer has **no Ray dependency, no SLURM logic, no distributed init.** It assumes `torch.distributed` is already initialised and that the model is already wrapped. This is what makes it usable outside Ray (e.g. for unit tests with a fake `dist` group, or for raw `torchrun` from a script).

**Public entry point.** `trainer.train(model, dataset, cfg, profile, rank, local_rank, tracker, world_size)`.

Inside, `_run_epoch` is the workhorse described in §3.2. A few subtleties worth surfacing:

- **Loss EMA & spike ratio.** A running EMA of the loss (`loss_ema_alpha=0.05`) and the ratio `window_loss / loss_ema` are logged every step. The spike ratio is a cheap leading indicator of divergence — values consistently above 2× usually mean LR is too high or aux loss is fighting the main loss.
- **Non-finite grad protection.** If `clip_grad_norm_` returns NaN/Inf, the optimizer step is skipped, `optimizer.zero_grad(set_to_none=True)` is called, and the step counter does **not** advance. After `cfg.training.max_grad_skip_steps` consecutive skips the run aborts.
- **Newest-N checkpoint retention.** `save_and_prune` keeps the newest `cfg.checkpoint.keep_last_n` complete checkpoints, so a resume always continues from the latest step (pick the best checkpoint afterwards with `bhaskera-export --all`). Resume loads the newest checkpoint that has the `.complete` sentinel.

**Pluggable optimizer (`trainer.optim` + `trainer.optimizer_registry`).** `build_optimizer(model, cfg)` dispatches on `cfg.training.optimizer.backend`:

- `"default"` — AdamW (fused when available) with the standard 1-D / 2-D weight decay split. This is the backward-compatible path when no `optimizer` block is present.
- `"torch"` — any class in `torch.optim` by `class_name`, e.g. `class_name: "Adadelta"`. kwargs are forwarded from `optimizer.kwargs`.
- `"plugin"` — looks up `name` in `OPTIMIZER_REGISTRY` (populated by `@register_optimizer`), calls the registered builder function `(model, train_cfg) -> Optimizer`.

`optimizer_registry.py` owns `OPTIMIZER_REGISTRY: Dict[str, Callable]` and the `@register_optimizer(name)` decorator. Plugins are loaded before optimizer construction by `load_plugins(cfg)` in `worker_fn`.

**Eval lifecycle (`trainer.eval_lifecycle`).** `EvaluationLifecycle` is a context manager used inside `_run_epoch`:

- **Teardown phase:** destroys the active dataloader and prefetch buffers, offloads optimizer CUDA state to CPU (`_offload_optimizer_to_cpu`), and records the dataset cursor position.
- **Evaluation phase:** model stays in its distributed wrapper; caller runs validation / benchmarks inside the `with` block.
- **Restore phase:** restores the optimizer to GPU (`_restore_optimizer_to_gpu`), rebuilds the dataloader from the cursor position (Ray Data `dataset.skip()` — a metadata-only operation), and triggers `gc.collect()` + `torch.cuda.empty_cache()`.

The `_bhaskera_offloaded` flag on the optimizer prevents double-offload if `run_distributed_validation` is called from inside a lifecycle block that already offloaded the optimizer.

**MoE auxiliary loss (`trainer.moe`).** Three layers:

1. `extract_aux_loss(out, profile)` tries well-known attribute names (`aux_loss`, `router_aux_loss`, `moe_loss`, `load_balancing_loss`) first. Falls back to computing it from `out.router_logits`.
2. `_normalize_router_logits` unwraps `tuple/list of Tensor` or `tuple/list of (logits, indices)` shapes and flattens each to `(T, E)` (models that emit `(B, S, E)` previously had the loss inflated by `S`).

`moe.aux_loss_weight` is the **only** aux coefficient. HF MoE heads add `router_aux_loss_coef * aux_loss` into `out.loss` when `labels` are passed, so the loop never passes labels when router logits are requested — it computes pure CE itself (or reads it from the fused head) and adds the aux term once.
3. `_infer_logit_kind` classifies by last-dim: `_KIND_GATE` (scalar), `_KIND_FULL` (softmax over all experts), `_KIND_TOPK` (Param2-style — only the selected k).

`compute_expert_utilization` produces `expert/load_max`, `expert/load_min`, `expert/load_std`, `expert/imbalance_ratio` for the logger. A healthy run shows `load_max / load_min ≤ ~3×`; values above 10× indicate routing collapse.

#### 4.6.1 Long-context packing (padding-free varlen attention)

`data.pack_sequences: true` packs conversations into `seq_len` bins (first-fit decreasing per tokenisation batch) with per-document `position_ids` resets and `seq_idx`. Conversations longer than `seq_len` are truncated; if truncation removed every assistant token the conversation is dropped instead of wasting a bin.

At training time each packed micro-batch is flattened into **one** `[1, N]` row with padding removed and `cu_seqlens` per document — transformers' padding-free FA2 path: no attention mask exists, attention costs Σ lenᵢ² instead of S², and memory is linear in tokens. The old path (a dense `[B,1,S,S]` block-diagonal mask, 0.5 GB per 16k row, SDPA only) remains only for non-flash attention. Each document's first label is masked so the causal shift never trains one document to predict the next.

Whether a model honours varlen is **verified, never assumed** (`trainer/packing.verify_packed_attention`, once per run, collective under FSDP). In a packed row `[doc1 | doc2]` the gradient of a loss on doc 2's logits with respect to doc 1's input embeddings must be **exactly zero** (and non-zero for doc 2's own). This holds structurally under isolation — block-diagonal attention, per-token MoE routing, row-wise expert GEMMs — so unlike comparing values it is immune to bf16 noise (in MoE, doc 1's content changes per-expert token counts and therefore GEMM tiling), and the backward pass exercises activation-checkpoint recompute. Only the input gradient is computed (`autograd.grad`), so parameters and optimizer state are untouched. Three conventions are tried in order:

| mode | mechanism | needed by |
|---|---|---|
| `kwargs` | `cu_seq_lens_q/k`, `max_length_q/k` forward kwargs | transformers-native models (Llama, Qwen3, Gemma-2, Qwen1.5-MoE) |
| `position_ids` | boundaries inferred from position resets | models whose layers drop the kwargs but forward positions |
| `kernel` | while a packed micro-step runs (`varlen_context`, held through backward because AC recomputes attention there), route the model's own flash-attention entry points to the varlen kernel: module-level `flash_attn_func` bindings, module-level `_flash_attention_forward` bindings, and transformers' registered `flash_attention_2` interface function | remote code that calls flash-attn directly (Param2, Sarvam) or transformers modules that drop the kwargs (OLMoE) |

If no mode passes, FA2 runs abort with an explanation (SDPA runs use the 4-D mask). Fused linear-CE is what makes long sequences fit: without it the `[T, vocab]` fp32 logits alone take 15–19 GB per GPU at 32k tokens. Measured throughput and memory (Llama-3.1-8B up to 64k tokens per GPU, Qwen3-8B, Gemma-2-9B, Sarvam-30B): `docs/BENCHMARKS.md`.

**Context parallelism** is not implemented: with documents isolated, packing into longer bins gains nothing, so CP is only needed when a *single* document exceeds what one GPU's activations hold (~100k tokens for an 8B model with per-layer AC). The fitting design for this stack is Ulysses-style all-to-all at the same attention chokepoints used by `kernel` mode (sequence-sharded → head-sharded around the unchanged varlen kernel), which keeps packing and remote-code models working; torch's experimental ring `context_parallel` only covers SDPA without document masks.

### 4.7 `launcher` — CLI entry points

Each entry point in `bhaskera.launcher.*` is wired to a console script in `pyproject.toml`:

| Command              | Module                         | Purpose                                                      |
| -------------------- | ------------------------------ | ------------------------------------------------------------ |
| `bhaskera-train`     | `launcher.train:main`          | Train via Ray Train `TorchTrainer`.                          |
| `bhaskera-tokenize`  | `launcher.tokenize:main`       | One-shot tokenization to a parquet cache.                    |
| `bhaskera-infer`     | `launcher.infer:main`          | Generation via vLLM, HF `generate()` fallback (§4.12).       |
| `bhaskera-diag`      | `launcher.diagnostics:main`    | NCCL all-reduce + bandwidth test for the cluster.            |
| `bhaskera-dashboard` | `launcher.dashboard:main`      | Manage the MLflow UI lifecycle on the login node.            |

**`launcher.train`** is the most architecturally important. It does:

1. Parse args, load config.
2. `load_plugins(cfg)` — import optimizer plugins (driver-side; workers also call this in `worker_fn`).
3. `setup_monitoring(cfg)` → `MonitoringContext` (Ray Dashboard kwargs + MLflow UI URL discovery).
4. `_init_ray(monitoring)` — through `launcher/ray_utils.start_or_join_ray`: joins `RAY_ADDRESS` if set (multi-node / SLURM; Ray token authentication handled), else starts a **private** Ray instance (`address="local"`) that never attaches to, stops or kills other Ray processes on the machine, with dashboard / metrics ports moved to free ones if taken. `bhaskera-tokenize` and `bhaskera-diag` use the same helper.
5. `_count_gpus()` — returns `SLURM_NNODES × SLURM_GPUS_PER_NODE` if both are set (multi-node SLURM), else `torch.cuda.device_count()`.
6. `build_ray_dataset(cfg, world_size=num_workers)` — builds the lazy `ray.data.Dataset` reference.
7. `TorchTrainer(train_loop_per_worker=worker_fn, train_loop_config=cfg.as_dict(), datasets={"train": ray_dataset}, ...).fit()`.

**`launcher.tokenize`** runs entirely on CPUs — no GPU is required. It prefetches the tokenizer in the driver process before `ray.init`, then for each requested split builds the raw dataset and pipes it through `persist_tokenized`. It prints a copy-pasteable YAML snippet at the end with the resulting `tokenized_path` / `val_tokenized_path` keys.

**`launcher.export`** (`bhaskera-export`) rebuilds the model on CPU from the training config, loads one (`--checkpoint`), the newest (`--latest`) or every (`--all`) complete DCP checkpoint without a process group, and writes a merged HF directory and/or the PEFT adapter (`--lora merged|adapter|both`) — see §4.11.

**`launcher.dashboard`** manages the MLflow UI as a detached subprocess on the login node, bound to `127.0.0.1` (reach it through the printed `ssh -L` tunnel; `--host` to change) and serving the same SQLite store the training-side logger writes (`utils/loggers/mlflow_store.py`); `stop` only signals a process that is the user's own MLflow UI. Persisted config at `~/.bhaskera/mlflow-ui.json`; PID at `~/.bhaskera/mlflow-ui.pid`; log at `~/.bhaskera/mlflow-ui.log`. Subcommands: `start | stop | status | tunnel`. The `tunnel` subcommand prints the exact `ssh -L 5000:localhost:5000 user@login-node` command for the user's laptop.

### 4.8 `utils` — telemetry, throughput, loggers

**`utils.system_stats`** is the production telemetry path. Per-GPU (via pynvml) it collects utilisation, memory, temperature, power, fan, clock (SM/mem), PCIe Tx/Rx, NVLink Tx/Rx, ECC error counts, throttle reasons, and performance state. Per-host (via psutil) it collects per-process CPU%, per-core CPU%, load average, memory, swap, disk I/O B/s, network I/O B/s, and open file descriptors. Rate-derived counters (disk/net) are computed from a delta against the previous call; the first call returns 0 to avoid spurious initial spikes. All metric keys are flat and slash-separated (`gpu/0/util_pct`, `cpu/mem_used_mb`) for clean tag extraction in Prometheus / MLflow.

`utils.gpu_stats` is a stripped-down predecessor preserved for backwards compatibility. New code should call `utils.system_stats.system_stats(gpu=..., cpu=...)`.

**`utils.throughput.ThroughputTracker`** reports step time and **real-token throughput**: `tok/s` counts positions that hold data (padding excluded; prompt tokens included — they run forward and backward), summed over all ranks with one small all-reduce per step and divided by the step's wall time (data loading, forward, backward, gradient reduction, optimizer). It also reports per-GPU tok/s, samples/s and the padding share. The first `throughput_warmup` steps are excluded from the moving average. Bhaskera does not report MFU: it depends on a FLOP-counting convention and an assumed peak, while tok/s is measured directly.

**Loggers (`utils.loggers`).** `build_logger(cfg, rank, world_size) -> Optional[BaseLogger]` returns a `MultiLogger` that fans out to each enabled backend:

- **Ray** (`RayMetricsLogger`) — every rank, via `ray.train.report`. That call is a collective across all workers and the Train controller (~1 s on Ray 2.5x+), so it fires only every `logging.ray_report_every_n_steps` (default 50) plus whenever evaluation/benchmark metrics are present; reporting every step had made it longer than the training step itself. The loop sends system metrics in the same report rather than a second one.
- **MLflow** — rank 0 by default (set `mlflow_log_all_ranks: true` for per-rank breakdowns). Push-based, SQLite store at `~/mlflow-runs/mlflow.db` (artifacts alongside). Uses a bounded queue + daemon thread to absorb store jitter.
- **W&B** — rank 0 only when `wandb` is in the tracker list.

`MultiLogger.log` swallows per-child exceptions and continues — one flaky tracker never breaks training.

### 4.9 `evaluation` — distributed validation and benchmarks

The evaluation subsystem provides in-training model evaluation without model reload or distributed teardown. It is opt-in via `evaluation.enabled: true` in YAML.

**`evaluation.evaluator.Evaluator`** is the facade consumed by the training loop. It is constructed once in `worker_fn` and passed into `trainer.train`. Key methods:

- `should_run_validation(step)` — returns True when `step % cfg.evaluation.validation.every_n_steps == 0`.
- `should_run_benchmark(step)` — returns True when `step % cfg.evaluation.benchmarks.every_n_steps == 0`.
- `run_validation(val_dataset, optimizer=None)` — delegates to `run_distributed_validation`. Accepts an optional optimizer reference for GPU memory reclamation.
- `run_benchmarks(tokenizer=None)` — delegates to `run_benchmarks`. The tokenizer is lazy-loaded on first use (`AutoTokenizer.from_pretrained` is deferred until the first benchmark call).

**`evaluation.validation.run_distributed_validation`** is the core validation loop:

- Optimizer state is optionally offloaded to CPU before the eval pass and restored after, freeing GPU memory. Self-sufficient: it applies its own offload if no enclosing `EvaluationLifecycle` already did (`_bhaskera_offloaded` flag prevents double-offload).
- Loss is computed in **sequence chunks** (`LOSS_CHUNK_SEQ_LEN = 512`) to bound peak memory regardless of vocab size or whether Liger's fused CE kernel is active in eval mode.
- Distributed aggregation: per-rank losses are `all_reduce`'d; metric results are computed on rank 0 and `broadcast_object_list`'d to all ranks.
- Memory is reclaimed every `MEMORY_CLEANUP_EVERY_N_BATCHES` batches via `gc.collect()` + `cuda.empty_cache()`.

**`evaluation.benchmark_runner.run_benchmarks`** runs tasks registered in `BENCHMARK_REGISTRY`. Each benchmark class implements `run(model, tokenizer, cfg) -> dict[str, float]`. Results are broadcast from rank 0 to all ranks after the run.

**`evaluation.registry`** holds `METRIC_REGISTRY` and `BENCHMARK_REGISTRY`. Both support lazy import: if a name is not already in the registry, `get_metric("loss")` imports `bhaskera.plugins.metrics.loss` and the `@register_metric` side effect fires. Similarly for benchmarks. This means plugins do not need to be pre-imported — the registry imports them on demand.

### 4.10 `plugins` — optimizer, metric, and benchmark extensions

The plugin system is the extension point for user-supplied components. All plugin types follow the same pattern: a decorator registers a class or builder function by name; the framework looks up the name in the registry at runtime; dynamic import handles first-use loading.

**Optimizer plugins (`plugins/optimizers/`, `trainer/optimizer_registry.py`).**

```python
from bhaskera.trainer.optimizer_registry import register_optimizer

@register_optimizer("lion")
def build_lion(model, train_cfg):
    from bhaskera.trainer.optim import _get_default_param_groups
    opt_cfg = train_cfg.optimizer
    param_groups = _get_default_param_groups(model, opt_cfg.kwargs.get("weight_decay", 0.0))
    return Lion(param_groups, lr=opt_cfg.kwargs.get("lr", train_cfg.lr), ...)
```

YAML declaration:
```yaml
plugins:
  optimizers:
    - "bhaskera.plugins.optimizers.lion"

training:
  optimizer:
    backend: "plugin"
    name: "lion"
    kwargs:
      lr: 5.0e-6
      betas: [0.9, 0.99]
```

Built-in plugins: `muon` (hybrid Muon + AdamW, FSDP2- and MoE-aware — hidden matrices are orthogonalised, gathering DTensor shards for the Newton–Schulz step), `ademamix`, `adan`, `lion`, and the experimental `galore`. Element-wise plugins update local DTensor shards directly while keeping their state sharded, so DCP checkpoints save it like torch's own optimizers. Parameter roles (hidden matrix / embedding-or-head / 1-D) come from `plugins/optimizers/_common.split_params`, structurally. Every native `torch.optim` class except `LBFGS`, `SparseAdam` and `Muon` works through `backend: torch`; see `configs/README.md` for the list.

**Metric plugins (`plugins/metrics/`, `evaluation/registry.py`).**

```python
from bhaskera.evaluation.registry import register_metric

@register_metric("my_metric")
class MyMetric:
    def compute(self, predictions, labels, losses) -> dict:
        return {"validation/my_metric": ...}
```

Enabled in YAML: `evaluation.validation.metrics: [loss, perplexity, token_accuracy, my_metric]`

Built-ins: `loss`, `perplexity`, `token_accuracy`.

**Benchmark plugins (`plugins/benchmarks/`, `evaluation/registry.py`).**

```python
from bhaskera.evaluation.registry import register_benchmark

@register_benchmark("my_bench")
class MyBenchmark:
    def run(self, model, tokenizer, cfg) -> dict:
        return {"benchmark/my_bench_accuracy": ...}
```

Enabled in YAML: `evaluation.benchmarks.tasks: [hellaswag, arc_easy, arc_challenge, my_bench]`

Built-ins: `hellaswag` (full batched, distributed all-gather), `arc_easy` (full batched, distributed all-gather), `arc_challenge` (placeholder).

**`plugins/loader.py`.** `load_plugins(cfg)` iterates `cfg.plugins.optimizers`, imports each module path, and surfaces failures as `ImportError`. Called in both the driver (before `TorchTrainer.fit()`) and each worker (at the start of `worker_fn`) to ensure the registry is populated in both processes.

---

### 4.11 `serving` — handing weights to vLLM (export and RL weight sync)

Everything an inference engine needs is one primitive: `iter_hf_weights(model, only_changed=False)` yields `(hf_name, full_tensor)` in the **exact naming, layout and set of the model's original HF checkpoint**, from the live training model — plain, PEFT, FSDP2 or DDP. It undoes, structurally and without model names: FSDP2 sharding (`DTensor.full_tensor()`, one tensor at a time — a collective, so every rank iterates in the same order), PEFT wrapping (LoRA **merged**: `W + scaling·B@A` in fp32, `modules_to_save` copies win), fused MoE experts (split back per expert from each block's plan) and wrapper prefixes. Tied weights appear once, non-persistent buffers are skipped. `hf_weight_metadata` returns names/dtypes/shapes without communicating.

`only_changed=True` restricts the stream to tensors training can modify — trainable params and LoRA-merged weights (Param2 LoRA: 105 tensors / 0.78 B params instead of 17 B). This is the RL sync payload: a vLLM engine already holding the base weights only needs these.

Consumers:
- **`export_hf(model, out_dir, source=...)`** — sharded safetensors + index + every non-weight file of the source model (config, tokenizer, chat template, remote code). Atomic via `<out>.tmp`. Tensors are written in the source checkpoint's dtype per tensor (lossless upcast, e.g. fp32 router biases). Collective; rank 0 writes. Exposed as `checkpoint.export_hf: true` (end of training) and `bhaskera-export --config … --checkpoint step_N --out DIR` (rebuilds the model on CPU exactly as training did, loads DCP with `no_dist`).
- **`make_vllm_weight_source(model, only_changed=…)`** — the stream as vLLM's trainer-side `WeightSource` (`vllm.distributed.weight_transfer`, imported lazily), for vLLM's NCCL / CUDA-IPC weight-transfer engines. All tensors are declared owned by every rank (`iter_full` mode).

Validated on Param2-17B (8×H100, FSDP2 + LoRA): untrained stream bit-exact to the HF checkpoint for Param2 / Qwen1.5-MoE / OLMoE; `vllm serve` of an export reproduces trainer logprobs within bf16 kernel noise (fp32-truth error: trainer 0.080, vLLM 0.095, HF-native 0.215 mean |Δ logprob|); pushing only the `only_changed` tensors into a running base-model vLLM engine via `model.load_weights` makes it identical (max |Δ| = 0) to vLLM loading the full trained export.

Router buffers: `from_pretrained(torch_dtype=bf16)` casts persistent buffers too; `build_model` restores the checkpoint dtype/values of persistent floating buffers **inside detected routers** (e.g. Param2's fp32 `expert_bias`), keeping training routing identical to the reference model and to vLLM.

transformers 5 converts some checkpoints at load time (per-expert tensors stacked into `[E, …]` parameters, gate/up fused, legacy renames). The stream maps every group back through transformers' own `revert_weight_conversion` — the function `save_pretrained` uses — so names, shapes and dtypes equal the source checkpoint. Metadata is derived on meta tensors (still communication-free); load-time conversions are many-to-one, so their inverses are one-to-many and each group is self-contained. Verified on seven models (Param2, Sarvam-30B, Qwen1.5-MoE, OLMoE, Qwen3-8B, Gemma-2-9B, Llama-3.1-8B, with and without LoRA / fused experts): the streamed name/shape set equals the checkpoint's safetensors headers exactly. DoRA merging is not implemented (raises).

### 4.12 `inference` — vLLM first, HF fallback

`InferenceEngine(cfg).generate(prompts)` returns `Generation(text, reasoning, raw, prompt_tokens, completion_tokens, finish_reason)` per prompt. `inference.backend: auto` uses vLLM when it is importable and a GPU is present (paged KV, continuous batching, CUDA graphs, prefix caching, TP; anything else via `inference.vllm.engine_kwargs`, e.g. `speculative_config`), and falls back to plain `transformers` `generate()` — with the reason logged — on CPU / MPS, without vLLM, or when vLLM cannot build the architecture. Both backends render prompts identically (tokenizer chat template → token ids, no doubled BOS); validated on seven models with identical prompt token counts. Reasoning is split from the answer at the closing tag of a think-style tag pair found in the tokenizer's own vocabulary — no model names. The former TurboQuant/static KV caches, custom speculative decoder and Param2-specific helpers were removed in favour of vLLM's native features.

### 4.13 transformers 5 and legacy remote code

Bhaskera targets transformers 5 (the version vLLM requires; one environment serves training, export and vLLM). transformers 5 runs its own MoE classes with stacked experts and a `grouped_mm` experts implementation (`moe.expert_backend: native` maps to `experts_implementation="eager"`); Bhaskera's fusion (`models/moe_fused.py`) still covers per-expert `ModuleList` blocks, i.e. remote-code MoE. LoRA without `include_experts` targets Linear modules by exact path when stacked experts exist, because PEFT otherwise rewrites bare names such as `down_proj` into parameter targets on the 3-D expert tensors.

`models/remote_compat.py` keeps `trust_remote_code` models written for transformers 4 loading — generically, keyed off what the installed library lacks and what the class declares: removed helpers are restored only if absent (`is_torch_fx_available`, `ROPE_INIT_FUNCTIONS["default"]`); the legacy `_supports_flash_attn_2` flag is honoured; the list form of `_tied_weights_keys` is mapped to `{target: input-embedding weight}`; and non-persistent buffers (RoPE `inv_freq`) are recomputed with transformers' own base `_init_weights` on parameter-less modules, since 4.x code that overrides `_init_weights` leaves them uninitialised under 5's meta-device loading (Param2 produced NaN logits before this). `attn_implementation` is also set on the config, so remote FA2 classes are actually selected. Validated: fp32 logits under transformers 5.22 / torch 2.14 match transformers 4.57 / torch 2.9 to ≤ 2e-6 with identical argmax on all seven test models.

## 5. Cross-cutting design decisions

### 5.1 Ray + FSDP2 over `torchrun` + FSDP1

`torchrun` is fine for single-node and adequate for multi-node SLURM, but it provides no cluster-level introspection, no built-in dataset sharding, no actor model for failed-worker recovery, and no dashboard. Ray provides all of these and degrades gracefully to single-node mode (`ray.init()` with no address). The Ray hot path is bypassed inside a training step — NCCL is the only synchronous dependency once `train_loop_per_worker` is running — so the orchestration overhead is paid once at startup, not per step.

FSDP2's composable API was chosen over FSDP1's wrapper class because (a) it composes with Tensor Parallel and Pipeline Parallel for future scaling, (b) it does not introduce a wrapper that breaks `model.foo` attribute access, and (c) per-expert sharding is a natural three-step composition (`fully_shard(expert) → fully_shard(layer) → fully_shard(root)`) that has no clean equivalent in FSDP1.

### 5.2 Push-based observability over Prometheus / Grafana

The original observability story used Prometheus + Grafana. On a SLURM cluster this requires the user to open a port on every compute node, generate a fresh scrape config every job, SSH-tunnel into a Grafana running on a particular login node, and remember which login node that was last time. None of this requires the **training process** to do anything — but all of it requires the user to do a lot.

The push model inverts this: the training process writes to an MLflow SQLite store under `$HOME/mlflow-runs`. Login nodes share `$HOME` with compute nodes on the great majority of HPC clusters, so the UI process on the login node reads the same directory the trainer writes to. No server, no auth, no scrape config, no port collisions. The downside is that the file store is not horizontally scalable — for very large clusters (≥ 128 nodes) the metric write rate may bottleneck on filesystem metadata operations. At that scale, switching to an MLflow tracking server with a real database is straightforward (`mlflow_tracking_uri: http://...`).

### 5.3 Persistent tokenization cache

Live tokenization is fine in development; in production it wastes ~10–30 minutes of GPU time at the start of every run. The cache is keyed deterministically (`sha256` not `hash()`) so a re-run with the same config returns immediately, and a config change (different `seq_len`, different `format`, different `format_options`) invalidates automatically. The cache is shared across runs and across users — multiple training jobs can read the same cache directory concurrently because parquet reads are stateless. Writes use `<path>.tmp` semantics so a crashed tokenize run does not poison the cache.

### 5.4 Strategy-gated LoRA dtype

See §4.4. The summary is: FSDP requires uniform original parameter dtype within a shard group, so LoRA params must be cast to the base dtype. DDP has no such requirement, and casting under DDP starves AdamW's second moment at typical LoRA learning rates. The dtype handling is therefore conditional on `cfg.training.distributed.strategy`. This is the most subtle interaction in the codebase and is documented in detail inside `models/lora.py`.

### 5.5 Atomic checkpointing with `.complete` sentinel

A naive checkpoint save can be interrupted mid-write (SLURM time limit, OOM, NCCL timeout). Without a guard, `maybe_resume` happily loads the partial state dict and you train from a corrupt checkpoint without noticing. The `.complete` sentinel is the last file written by rank 0 — its presence is the only condition under which `maybe_resume` considers a checkpoint valid. The `<path>.tmp` → `<path>` rename adds belt-and-braces atomicity at the directory level.

### 5.6 Single source of truth for mixed precision (under FSDP)

FSDP2's `MixedPrecisionPolicy` controls (a) the cast applied to params on forward, (b) the dtype of gradient reductions, (c) the dtype of buffers (e.g. norm running mean/var). Wrapping the forward in `torch.autocast` on top of this produces *double casting*. The training loop therefore enables autocast **only** when `strategy == "ddp"`:

```python
use_autocast = (strategy == "ddp" and device.type == "cuda")
autocast_ctx = (
    torch.autocast("cuda", dtype=autocast_dtype)
    if use_autocast
    else contextlib.nullcontext()
)
```

### 5.7 NCCL configuration at job start, not in Python

`scripts/submit.sh` handles NCCL setup before Python is invoked, because `NCCL_*` env vars are read on `init_process_group`, which Ray Train initialises before `train_loop_per_worker` runs. It only adds what NCCL cannot find itself: the aws-ofi-nccl plugin path and `FI_PROVIDER=efa` on AWS EFA, a socket interface on plain Ethernet; on InfiniBand / RoCE NCCL discovers every HCA on its own (set `NCCL_IB_GID_INDEX` yourself for RoCE). Any `NCCL_*` value exported before `sbatch` wins.

### 5.8 QLoRA is DDP-only

BitsAndBytes loads base weights as `Params4bit` tensors. FSDP2's `fully_shard` expects standard PyTorch `nn.Parameter` objects and produces undefined behaviour (or crashes) when it attempts to shard `Params4bit`. The `build_quantization_config` function enforces this constraint early (before any model work begins) with a `ValueError` rather than letting FSDP fail internally. Each DDP rank holds a full 4-bit copy of the model; at 17B in NF4 this is ~8.5 GB/GPU, well within 24 GB headroom.

### 5.9 Evaluation memory reclamation via optimizer offload

Running a validation forward on the same GPU that holds training state can OOM when: optimizer second moments (Adam m2) are stored in fp32 (~2× model size), lm_head logits are large-vocab, and sequence length is long. `EvaluationLifecycle` and `run_distributed_validation` both implement optimizer offload-restore cycles using `_offload_optimizer_to_cpu` / `_restore_optimizer_to_gpu`. The `_bhaskera_offloaded` flag on the optimizer ensures the offload only happens once even when both call sites are active. Additionally, validation loss is chunked over sequence length (`LOSS_CHUNK_SEQ_LEN = 512`) to bound logit tensor size independent of vocab.

---

## 6. Data flow

The full lifecycle of one token, from raw JSONL on disk to an entry in MLflow:

```
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 1 — Tokenization (one-shot, CPU only)                    │
└─────────────────────────────────────────────────────────────────┘

   raw JSONL/Parquet  ──► ray.data.read_json/parquet ──► raw ray.Dataset
                                                              │
                                                              ▼
                                                  TokenizerActor (lazy)
                                                  ┌───────────────────┐
                                                  │ 1. format renderer│  (chatml | alpaca | sharegpt)
                                                  │    OR CPT packing │  (is_cpt=True: continuous pack)
                                                  │ 2. HF tokenize    │  (pad to seq_len, truncate)
                                                  │ 3. labels mask    │  (pad positions → -100)
                                                  │ 4. drop empty rows│
                                                  └───────────────────┘
                                                              │
                                                              ▼
                                            persist_tokenized → parquet shards
                                                              │
                                                              ▼
                                       <cache_dir>/<dataset>_<sha256-hash>/
                                            ├── *.parquet (50k rows each)
                                            └── metadata.json

┌─────────────────────────────────────────────────────────────────┐
│  PHASE 2 — Training (Ray Train + FSDP2/DDP)                     │
└─────────────────────────────────────────────────────────────────┘

   YAML config ──► load_config ──► Config dataclass tree
                                          │
                                          ▼
                          load_plugins(cfg)  (optimizer plugins)
                                          │
                                          ▼
                          driver: ray.init, setup_monitoring
                                          │
                                          ▼
                          build_ray_dataset(cfg, world_size)
                                          │
                              (lazy parquet read + repartition)
                                          │
                                          ▼
                  TorchTrainer(train_loop_per_worker=worker_fn, ...).fit()
                                          │
                              ┌───────────┴───────────┐
                              ▼                       ▼
                       worker (rank 0)         worker (rank N-1)
                              │
   ray.train.get_dataset_shard("train")  ◄── auto-partitioned by Ray Data
                              │
                              ▼
             build_quantization_config → build_model → introspect → apply_lora
                              │
                              ▼
                       wrap_model (FSDP2 per-expert / per-layer / root)
                              │
                              ▼
                  ┌─────────────────────────────────────────────┐
                  │       training loop (every micro-step)      │
                  │                                             │
                  │  batch ──► forward (FSDP: no autocast,      │
                  │             DDP: autocast)                  │
                  │       ──► main_loss + aux_weight*aux_loss   │
                  │       ──► backward (sync off on micro 0..k-1│
                  │                     sync on micro k)        │
                  │  every k micro-steps:                       │
                  │       ──► clip_grad_norm_                   │
                  │       ──► optimizer.step + scheduler.step   │
                  │       ──► log metrics                       │
                  │                                             │
                  │  [periodic] EvaluationLifecycle window:     │
                  │       ──► offload optimizer to CPU          │
                  │       ──► run_distributed_validation /      │
                  │           run_benchmarks                    │
                  │       ──► restore optimizer to GPU          │
                  └─────────────────────────────────────────────┘
                              │
                              ▼
                  MultiLogger (rank-aware fan-out)
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
          MLflow file     W&B (opt)     Ray Dashboard
          store on $HOME                Prometheus

┌─────────────────────────────────────────────────────────────────┐
│  PHASE 3 — Checkpointing (every save_interval epochs)           │
└─────────────────────────────────────────────────────────────────┘

   all ranks ──► DCP write to <path>.tmp/{model,optim}
                          │
                          ▼
                    dist.barrier
                          │
                          ▼
                rank 0 rename .tmp → final
                          │
                          ▼
                rank 0 write meta.json + .complete
                          │
                          ▼
                rank 0 prune to the newest keep_last_n
                          │
                          ▼
                    dist.barrier (release)
```

---

## 7. Extension guide

The framework is designed for extension by adding files, not by editing core code.

### 7.1 Add a new dataset

Create `src/bhaskera/data/datasets/my_dataset.py`:

```python
from __future__ import annotations
import ray.data
from bhaskera.data.registry import register, register_raw
from bhaskera.data.tokenize import tokenize_dataset

@register_raw("my_dataset", text_col="prompt")
def _build_raw(cfg, split=None) -> ray.data.Dataset:
    from datasets import load_dataset
    hf_ds = load_dataset("org/dataset_name", split="train")
    return ray.data.from_huggingface(hf_ds)

@register("my_dataset")
def build(cfg, world_size: int = 1) -> ray.data.Dataset:
    return tokenize_dataset(_build_raw(cfg), cfg, "prompt", world_size=world_size)
```

Then add an import to `src/bhaskera/data/datasets/__init__.py`. Use it in YAML with `data.name: my_dataset`.

### 7.2 Add a new chat-data format

```python
from bhaskera.data.formats import register_format

@register_format("my_format")
def render(row: dict, tokenizer, options: dict) -> str:
    return f"### Q: {row['question']}\n### A: {row['answer']}"
```

Then `data.format: my_format` in YAML. `format_options` is hashed into the tokenization cache key, so changing options automatically invalidates the cache.

### 7.3 Add a new model architecture

Usually you do **not** need to do anything — `introspect_model` is purely structural. If the architecture uses an unusual layer container path, add it to `_LAYER_CONTAINER_ATTRS` in `introspect.py`. If MoE experts live under a leaf name other than those in `_EXPERT_LEAF_NAMES` (`experts | local_experts | routed_experts`), add it there — `moe_fused`, LoRA expert exclusion and the MoE MFU count all read the same set. Check the `Fused MoE plan for ...` log line: if a block is reported as `kept native`, the reason names which inference step failed (expert form, router output, or output structure); extend the candidate sets in `moe_fused.py` rather than special-casing the model. If the model emits aux loss under a non-standard attribute name, add it to the tuple in `extract_aux_loss`.

For a model that is genuinely not loadable via `AutoModelForCausalLM`, register a custom loader:

```python
from bhaskera.models import register_model

@register_model("my-org/my-model")
def load(cfg, device):
    # build and return torch.nn.Module
    ...
```

### 7.4 Add a new logger

Subclass `BaseLogger`:

```python
from bhaskera.utils.loggers.base import BaseLogger

class MyLogger(BaseLogger):
    def __init__(self, cfg, *, rank=0, world_size=1): ...
    def log(self, metrics: dict, step: int) -> None: ...  # must not raise
    def finish(self) -> None: ...
```

Add it to the `build_logger` dispatch in `utils/loggers/__init__.py` and to the `_VALID` set.

### 7.5 Add a new optimizer plugin

Create `src/bhaskera/plugins/optimizers/my_opt.py`:

```python
from bhaskera.trainer.optimizer_registry import register_optimizer

@register_optimizer("my_opt")
def build_my_opt(model, train_cfg):
    from bhaskera.trainer.optim import _get_default_param_groups
    opt_cfg = train_cfg.optimizer
    param_groups = _get_default_param_groups(model, opt_cfg.kwargs.get("weight_decay", 0.0))
    return MyOptimizer(param_groups, lr=opt_cfg.kwargs.get("lr", train_cfg.lr))
```

Declare in YAML:
```yaml
plugins:
  optimizers:
    - "bhaskera.plugins.optimizers.my_opt"
training:
  optimizer:
    backend: "plugin"
    name: "my_opt"
    kwargs:
      lr: 1.0e-4
```

### 7.6 Add a new validation metric

```python
from bhaskera.evaluation.registry import register_metric

@register_metric("bleu")
class BleuMetric:
    def compute(self, predictions, labels, losses) -> dict:
        # predictions and labels are lists of CPU tensors
        return {"validation/bleu": ...}
```

Enable in YAML: `evaluation.validation.metrics: [loss, perplexity, bleu]`. No import needed — `get_metric("bleu")` will lazy-import the module when the name is first requested.

### 7.7 Add a new benchmark

```python
from bhaskera.evaluation.registry import register_benchmark

@register_benchmark("mmlu")
class MMLUBenchmark:
    def run(self, model, tokenizer, cfg) -> dict:
        # must be FSDP-safe: model is wrapped; call model(...) normally
        return {"benchmark/mmlu_accuracy": ...}
```

Enable in YAML: `evaluation.benchmarks.tasks: [hellaswag, mmlu]`.

### 7.8 Add a new distributed strategy

Implement `wrap_xxx(model, cfg, local_rank, profile) -> nn.Module` and add a branch to `distributed.wrap.wrap_model`. The wrapped model must:

- Accept `**forward_kwargs` consistent with HuggingFace `CausalLMOutput`.
- Either expose `clip_grad_norm_` (FSDP-style) or be compatible with `torch.nn.utils.clip_grad_norm_` over `parameters()`.
- Either be handled by `_set_grad_sync` or be safe to ignore for gradient-accumulation purposes.

---

## 8. Operational concerns

### 8.1 Environment setup

`setup.sh` (flags: `--cpu`, `--no-vllm`, `--no-flash-attn`, `--dev`, `--venv`, `--cuda`; `--help`) detects CUDA in layers (manual override → env vars → `CUDA_HOME` → `nvcc` → `nvidia-smi` → Spack via `SPACK_ROOT` / `BHASKERA_SPACK_SETUP` → SLURM probe job → CPU fallback), creates a Python 3.12 venv with `uv` (re-runs update it in place) and installs vLLM first — it pins the torch build training then uses. flash-attn is installed with `--no-build-isolation`: a cached wheel (`~/.cache/bhaskera/wheels/<torch build>/`, shared across machines with a shared home), else a prebuilt wheel, else a source build for the local GPU architecture with a CUDA toolkit whose major version matches torch's (torch refuses mismatched `nvcc`), with `-std=c++20` for recent torch headers. It finishes with a smoke test and prints next steps for one machine, several machines (plain Ray) and SLURM; `bhaskera-activate.sh` (CUDA + venv for SLURM jobs) is generated, machine-specific and not tracked.

For QLoRA, `bitsandbytes` must be installed (`pip install bitsandbytes`). It is not in `pyproject.toml` because it is GPU-only and environment-specific.

### 8.2 SLURM submission

`scripts/submit.sh` uses `ray symmetric-run` (Ray ≥ 2.49) for symmetric placement across nodes. GPUs per node come from the allocation (`SLURM_GPUS_ON_NODE`, else `nvidia-smi`), so any `#SBATCH` value can be overridden on the `sbatch` command line; `--num-workers` defaults to nodes × GPUs per node. The port is `6379 + (SLURM_JOB_ID % 1000)` to avoid other jobs' Ray clusters on the same head node. Networking adds only what NCCL cannot discover itself: the aws-ofi-nccl plugin path and `FI_PROVIDER=efa` on AWS EFA, nothing on InfiniBand / RoCE (NCCL uses every HCA), a socket interface on plain Ethernet; any `NCCL_*` exported before `sbatch` wins.

### 8.3 Resuming a crashed run

`bhaskera-train` calls `maybe_resume` automatically; on restart with the same `checkpoint.save_dir` the latest `.complete` checkpoint is loaded and training continues from its `step` counter. Loss curves in MLflow will show a small jump at the resume point — this is normal (the EMA buffer is empty and refills over ~50 steps) and not a sign of corruption.

If a checkpoint is suspected to be corrupt, remove its `.complete` sentinel (don't delete the whole directory). `maybe_resume` will then skip it and try the next-most-recent.

### 8.4 Debugging a hang

The most common hang is an asymmetric collective — one rank reaches `all_reduce` and others never do (a crashed rank, a different code path, a different number of micro-steps). Ray Train's process-group timeout (`TorchConfig.timeout_s`, 1800 s by default) turns such a hang into a visible error; for debugging, `TORCH_NCCL_BLOCKING_WAIT=1` makes the failing collective raise on the host immediately (it adds a host sync per collective, so it is not on by default). The `_verify_all_ranks_live` probe at the start of `wrap_model` catches the most common case before any model work begins.

Evaluation adds two new hang surfaces: (a) `dist.broadcast_object_list` at the end of both `run_distributed_validation` and `run_benchmarks` — always called symmetrically on all ranks; and (b) `dist.all_reduce` in `run_distributed_validation` on the loss tensor — must fire on all ranks if any rank enters validation. The `evaluator.should_run_validation(step)` / `should_run_benchmark(step)` predicates are identical on all ranks for the same step, so no asymmetry is possible from the step-counter logic itself.

### 8.5 Diagnosing low throughput

Throughput well below the published numbers for a similar model usually means one of:
- **Host-side stalls in the loop.** Compare step time against a bare `torchrun` run of `build_model` + `wrap_model` on random batches; anything per-step that synchronises workers (e.g. `ray.train.report`, extra `.item()` calls) shows up as the gap.
- **MoE experts not fused.** Look for `Fused MoE: N/N blocks` at startup; `kept native` means the expert loop is running.
- **GPU starved on data.** Check `data.num_workers` and `data.prefetch_batches`. Tokenization-on-the-fly is much slower than a parquet cache — always pre-tokenize for production.
- **Activation checkpointing on a model that fits without it.** AC re-runs the forward (~33% more compute) to save activation memory. If you have headroom, disable it.
- **Padding.** `pad=` in the log line is wasted compute; enable `data.pack_sequences`.
- **Small matmuls.** Fine-grained MoE experts (small `moe_intermediate_size`) and small hidden sizes have low arithmetic intensity; MoE kernels reach lower utilisation than dense ones at the same active size.
- **Inter-node bandwidth.** `bhaskera-diag` reports NCCL bandwidth in GB/s. Below ~30 GB/s on multi-node with IB indicates IB is not being used or the topology is suboptimal.

### 8.6 Reproducibility

Set `training.seed: 42` and `training.deterministic: true`. The deterministic mode sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True, warn_only=True)`. Some CUDA ops have no deterministic implementation and will warn. Determinism costs ~15–25% throughput, so it is off by default. Note that **dataset shard order is rank-dependent** — the seed is offset by rank to ensure each rank shuffles differently — and the **tokenization cache must be the same across runs** for full bit-equality (the sha256 cache key guarantees this).

---

## 9. Repository layout

```
Bhaskera/
├── bhaskera-activate.sh           # generated by setup.sh (not tracked); sourced in SLURM jobs
├── pyproject.toml                 # build, console_scripts, optional extras
├── setup.sh                       # layered CUDA detection + venv + flash-attn install
│
├── configs/                       # run configs (YAML)
│   ├── examples/                  # minimal configs per task (SFT, LoRA, MoE, long context, CPT, QLoRA, eval, optimizers)
│   ├── benchmarks/                # exact configs behind docs/BENCHMARKS.md
│   ├── legacy/                    # configs from earlier releases
│   └── reference.yaml             # every key with its default
│
├── docs/                          # GUIDE, BENCHMARKS, ARCHITECTURE (this file), CODE_FLOW, assets/
├── examples/data/                 # sample data for every local format (chat, alpaca, sharegpt, text)
│
├── scripts/
│   ├── submit.sh                  # SLURM: ray symmetric-run, NCCL on EFA / InfiniBand / Ethernet
│   └── summarize_run.py           # training log -> the numbers reported in docs/BENCHMARKS.md
│
└── src/bhaskera/
    ├── config.py                  # § 4.1  — all dataclasses incl. EvaluationConfig,
    │                              #           OptimizerConfig, PluginsConfig
    ├── introspect.py              # § 4.2
    │
    ├── data/                      # § 4.3
    │   ├── __init__.py
    │   ├── registry.py            # REGISTRY, RAW_REGISTRY, TEXT_COL
    │   ├── tokenize.py            # persistent cache + TokenizerActor
    │   ├── formats/
    │   │   ├── __init__.py        # FORMAT_REGISTRY, register_format
    │   │   └── builtins.py        # chatml, alpaca, sharegpt
    │   └── datasets/
    │       ├── __init__.py        # imports trigger @register side-effects
    │       ├── local_chat.py      # generic JSONL/JSON/Parquet loader (SFT)
    │       ├── local_cpt.py       # continuous-pack loader for CPT
    │       ├── openassistant.py
    │       ├── redpajama.py
    │       └── ultrachat.py
    │
    ├── distributed/               # § 4.5
    │   ├── __init__.py            # wrap_model, save_checkpoint, load_checkpoint
    │   ├── wrap.py                # strategy dispatcher + liveness probe
    │   ├── fsdp.py                # FSDP2 per-expert / per-layer / root
    │   ├── ddp.py                 # DDP with MoE-forced find_unused_parameters
    │   ├── activation_ckpt.py     # composable AC + legacy NO_REENTRANT fallback
    │   └── checkpoint.py          # DCP atomic save + .complete sentinel
    │
    ├── models/                    # § 4.4
    │   ├── __init__.py
    │   ├── loader.py              # build_model + Liger Kernel
    │   ├── lora.py                # strategy-gated dtype handling
    │   ├── moe_fused.py           # verified grouped-GEMM fusion of per-expert MoE blocks
    │   ├── fused_ce.py            # fused linear + cross-entropy LM head
    │   ├── remote_compat.py       # transformers-4 remote code on transformers 5 (§ 4.13)
    │   └── quantization.py        # QLoRA BitsAndBytes config builder
    │
    ├── trainer/                   # § 4.6
    │   ├── __init__.py
    │   ├── loop.py                # _run_epoch, _set_grad_sync, Evaluator integration
    │   ├── moe.py                 # extract_aux_loss, RouterLogitsCollector
    │   ├── packing.py             # varlen packing: flatten, verify, kernel routing (§ 4.6.1)
    │   ├── optim.py               # build_optimizer dispatch + warmup→cosine scheduler
    │   ├── optimizer_registry.py  # OPTIMIZER_REGISTRY, @register_optimizer
    │   ├── eval_lifecycle.py      # EvaluationLifecycle, DatasetCursor, offload helpers
    │   ├── precision.py           # resolve_autocast_dtype
    │   └── checkpointing.py       # save_and_prune by best-loss
    │
    ├── launcher/                  # § 4.7
    │   ├── train.py               # bhaskera-train
    │   ├── tokenize.py            # bhaskera-tokenize
    │   ├── infer.py               # bhaskera-infer (vLLM, HF fallback)
    │   ├── diagnostics.py         # bhaskera-diag (NCCL all-reduce + bw)
    │   ├── dashboard.py           # bhaskera-dashboard (MLflow UI manager)
    │   ├── export.py              # bhaskera-export (checkpoints -> HF directory / PEFT adapter)
    │   ├── ray_utils.py           # private Ray instance or RAY_ADDRESS join; shared-machine safety
    │   ├── monitoring.py          # MonitoringContext, MLflow UI URL discovery
    │   └── worker.py              # worker_fn — per-GPU entry point
    │
    ├── serving/                   # § 4.11
    │   ├── hf_weights.py          # iter_hf_weights / hf_weight_metadata (original checkpoint names)
    │   ├── export.py              # export_hf — servable HF directory
    │   └── vllm_source.py         # make_vllm_weight_source
    │
    ├── inference/                 # § 4.12
    │   ├── engine.py              # InferenceEngine (backend selection)
    │   ├── vllm_backend.py        # vLLM offline engine
    │   ├── hf_backend.py          # transformers generate() fallback
    │   └── text.py                # prompt rendering, reasoning split, Generation
    │
    ├── evaluation/                # § 4.9
    │   ├── __init__.py            # re-exports Evaluator, register_metric, register_benchmark
    │   ├── evaluator.py           # Evaluator facade (should_run, run_validation, run_benchmarks)
    │   ├── validation.py          # run_distributed_validation, chunked loss, optimizer offload
    │   ├── benchmark_runner.py    # run_benchmarks (symmetric, broadcast from rank 0)
    │   └── registry.py            # METRIC_REGISTRY, BENCHMARK_REGISTRY, lazy import
    │
    ├── plugins/                   # § 4.10
    │   ├── __init__.py
    │   ├── loader.py              # load_plugins(cfg) — import paths from cfg.plugins
    │   ├── benchmarks/
    │   │   ├── __init__.py
    │   │   ├── arc_challenge.py   # ARC-Challenge (placeholder)
    │   │   ├── arc_easy.py        # ARC-Easy (batched, distributed all-gather)
    │   │   └── hellaswag.py       # HellaSwag (batched, distributed all-gather)
    │   ├── metrics/
    │   │   ├── __init__.py
    │   │   ├── loss.py            # LossMetric
    │   │   ├── perplexity.py      # PerplexityMetric
    │   │   └── token_accuracy.py  # TokenAccuracyMetric
    │   └── optimizers/
    │       ├── __init__.py
    │       ├── _common.py         # structural parameter roles, kwarg lookup, local-shard helper
    │       ├── muon.py            # hybrid Muon + AdamW (FSDP2- and MoE-aware)
    │       ├── ademamix.py        # AdEMAMix
    │       ├── adan.py            # Adan
    │       ├── lion.py            # Lion
    │       └── galore.py          # GaLore (experimental)
    │
    ├── tests/                     # CPU tests (CI): data, MoE fusion, serving, export, packing,
    │                              #   transformers 5, optimizers, throughput, MLflow, Ray isolation
    │
    └── utils/                     # § 4.8
        ├── __init__.py
        ├── gpu_stats.py           # legacy pynvml-only (kept for compat)
        ├── system_stats.py        # full pynvml + psutil telemetry
        ├── throughput.py          # ThroughputTracker (real-token tok/s)
        └── loggers/
            ├── __init__.py        # build_logger dispatch + _normalize_trackers
            ├── base.py            # BaseLogger interface
            ├── multi_logger.py    # fan-out, swallow per-child failures
            ├── mlflow_logger.py   # queued, threaded; config params, metrics, training-log artifact
            ├── mlflow_store.py    # default SQLite store (~/mlflow-runs) shared with bhaskera-dashboard
            ├── ray_logger.py      # Ray Train metrics (every rank, throttled)
            └── wandb_logger.py    # rank-0 only
```

---

## Appendix A — Config field reference

Every YAML key with its default and meaning: [`configs/reference.yaml`](../configs/reference.yaml). The schema is the dataclass tree in `src/bhaskera/config.py`; tests keep the reference equal to the code defaults and check that every field is read from YAML.

---

## Appendix B — Console scripts

Defined in `pyproject.toml [project.scripts]`:

```
bhaskera-train      → bhaskera.launcher.train:main
bhaskera-tokenize   → bhaskera.launcher.tokenize:main
bhaskera-infer      → bhaskera.launcher.infer:main
bhaskera-diag       → bhaskera.launcher.diagnostics:main
bhaskera-dashboard  → bhaskera.launcher.dashboard:main
```

All entry points expect `--config <path-to-yaml>` except `bhaskera-diag` (which only needs `--num-workers`) and `bhaskera-dashboard` (which has its own argparse with `start | stop | status | tunnel`).

## Appendix C — Glossary

- **AC** — Activation Checkpointing. Trade compute for memory by re-running the forward during backward instead of storing activations.
- **CPT** — Continual Pre-Training. Training on raw text corpora with continuous sequence packing (`is_cpt: true`).
- **DCP** — Distributed Checkpoint. PyTorch's sharded checkpoint API (`torch.distributed.checkpoint`).
- **DDP** — Distributed Data Parallel. Replicate the model on every GPU, all-reduce gradients.
- **FSDP / FSDP2** — Fully Sharded Data Parallel. Shard params, gradients, and optimizer state across GPUs; gather on demand. FSDP2 is the composable rewrite shipped in PyTorch 2.4.
- **MoE** — Mixture of Experts. A subset of expert FFNs is activated per token by a router.
- **PEFT** — Parameter-Efficient Fine-Tuning. The HuggingFace library for LoRA / IA3 / prefix tuning.
- **QLoRA** — Quantized LoRA. 4-bit NF4 quantization of base weights (BitsAndBytes) with full-precision LoRA adapters trained on top. DDP-only in Bhaskera.
- **Ray Train** — Ray's distributed training abstraction; `TorchTrainer.fit()` spawns workers and orchestrates the cluster.
