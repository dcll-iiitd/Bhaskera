# Bhaskera — Technical Reference

**Distributed training framework for dense and Mixture-of-Experts causal language models**

| Document control | |
|---|---|
| Document identifier | BHK-TR-001 |
| Edition | 1.0 |
| Status | Issued for review |
| Date of issue | 2026-12-25 |
| Applies to | Bhaskera 3.0.0 and the changes listed under *Unreleased* in `CHANGELOG.md` |
| Classification | Public |
| Companion documents | `README.md` (overview), `docs/GUIDE.md` (user guide), `docs/ARCHITECTURE.md` (design reference), `docs/BENCHMARKS.md` (performance data), `docs/RELEASE_VALIDATION.md` (verification records), `configs/README.md` (configuration reference) |

---

## Contents

- Foreword
- Introduction
- 1 Scope
- 2 Normative references
- 3 Terms, definitions and abbreviated terms
- 4 Conventions used in this document
- 5 System overview
- 6 Architecture
- 7 Functional specification
- 8 Non-functional characteristics
- 9 Operation
- 10 Quality assurance and verification
- 11 Limitations and residual risks
- Annex A (normative) — Configuration summary
- Annex B (informative) — Performance data
- Annex C (informative) — FSDP2 variant verification data
- Annex D (informative) — Register of defects found during verification
- Annex E (informative) — Requirements traceability matrix
- Bibliography

---

## Foreword

This document specifies Bhaskera, an open-source framework for training causal language models on graphics processing units (GPUs), from a single device to multi-node clusters. It is written for engineers who operate, integrate, extend or audit the framework, and for decision-makers who need to know precisely what the framework guarantees and on what evidence.

The document follows the drafting conventions of European technical standards: numbered clauses, defined terms, explicit verbal forms for requirements (Clause 4), separation of normative from informative content, and traceability of every requirement to its verification evidence (Annex E). Quantitative statements are taken only from logged runs of the code; where a capability is implemented but not verified, this is stated.

Where this document and the source code disagree, the source code is authoritative and this document shall be corrected.

## Introduction

Fine-tuning large language models reliably requires more than a training loop. Sharding strategies must agree across thousands of tensors; Mixture-of-Experts (MoE) models route different tokens to different parameters on each device; checkpoints must reproduce interrupted runs exactly; model code released by third parties is frequently written for older library versions or for inference only. Errors in any of these areas often produce a run that *completes* but trains the wrong model.

Bhaskera's design answers this with one principle applied throughout: **a fast or unusual code path is enabled only after it has been verified numerically against the model's own behaviour, and every architecture-dependent decision is derived from the loaded model's structure, never from its name.** Unsupported or unsafe configurations are refused before any computation starts.

---

## 1 Scope

1.1 This document specifies the functions, interfaces, behaviour, performance characteristics, operating procedures and verification of Bhaskera.

1.2 Bhaskera covers the following workloads for causal language models loadable through Hugging Face `transformers`:

- supervised fine-tuning (SFT), including packed long-context SFT;
- continual pre-training (CPT);
- full-parameter fine-tuning, LoRA, and QLoRA;
- in-training evaluation (validation loss, perplexity, token accuracy, multiple-choice benchmarks);
- export of trained weights to Hugging Face format, serving with vLLM, and weight synchronisation into a running vLLM engine;
- inference (vLLM, with a Hugging Face `generate()` fallback).

1.3 Supported model families: dense decoder-only transformers; MoE transformers with stacked or per-expert-module experts, with or without shared experts; hybrid stacks combining state-space (Mamba-2) layers, latent-MoE layers and multi-head latent attention (MLA); models distributed as remote code (`trust_remote_code`).

1.4 Supported execution environments: a single GPU; one node with several GPUs; several nodes joined as a Ray cluster; SLURM-managed clusters.

1.5 Out of scope: tensor parallelism, pipeline parallelism, context parallelism, FP16 training, reinforcement-learning trainers, encoder-decoder and non-causal models. Clause 11 lists further limitations.

## 2 Normative references

The following documents are referred to in the text in such a way that some or all of their content constitutes requirements of this document. For versioned references, only the edition cited applies; the validated versions are given in 8.6.

- PyTorch 2.14 — *Fully Sharded Data Parallel (FSDP2, `torch.distributed.fsdp.fully_shard`)*; *Distributed Checkpoint (DCP)*; *DistributedDataParallel*.
- Hugging Face `transformers` 5.x — model loading, `PreTrainedModel`, weight conversion (`revert_weight_conversion`).
- Hugging Face PEFT 0.22 — LoRA.
- Ray 2.60 — Ray Train (`TorchTrainer`), Ray Data.
- vLLM 0.34 — offline inference and OpenAI-compatible serving.
- FlashAttention 2.8 — variable-length attention (`flash_attn_varlen_func`).
- ISO/IEC Directives, Part 2 — *Principles and rules for the structure and drafting of ISO and IEC documents* (verbal forms, Clause 4).

## 3 Terms, definitions and abbreviated terms

### 3.1 Terms and definitions

For the purposes of this document, the following terms and definitions apply.

**3.1.1 rank** — one training process, bound to one GPU; ranks are numbered 0 … *world size* − 1.

**3.1.2 world size** — number of ranks taking part in a training run.

**3.1.3 micro-batch** — the batch processed in one forward / backward pass on one rank.

**3.1.4 optimizer step** — one parameter update, consuming `grad_accum` micro-batches on every rank.

**3.1.5 supervised target token** — a label position not equal to −100 after the causal shift; only these contribute to the loss.

**3.1.6 shard** — the part of a tensor held by one rank under FSDP2.

**3.1.7 replica** — under hybrid sharding, one of the groups of ranks that each hold a complete sharded copy of the model.

**3.1.8 unit** — a module wrapped by one `fully_shard` call; its parameters are gathered and released together.

**3.1.9 model profile** — the record of a loaded model's structure produced by `introspect.py` (decoder-layer classes, expert modules, routers, LoRA targets, dtype); see 6.3.

**3.1.10 native experts** — an MoE block executing the model's own per-expert loop.

**3.1.11 grouped-GEMM experts** — an MoE block whose experts are executed as one grouped matrix multiplication per projection after verification (7.4).

**3.1.12 complete checkpoint** — a checkpoint directory containing the `.complete` sentinel, written last.

**3.1.13 graceful stop** — termination at an optimizer-step boundary, agreed by all ranks, that leaves a complete checkpoint (7.8.4).

**3.1.14 probe** — a short forward (and, where stated, backward) pass on synthetic input used to verify a property of a model before training.

**3.1.15 tokenisation cache** — the persistent Parquet dataset of token ids produced by `bhaskera-tokenize`, keyed as in 7.2.3.

### 3.2 Abbreviated terms

| Term | Meaning |
|---|---|
| AC | activation checkpointing |
| CE | cross-entropy |
| CPT | continual pre-training |
| DCP | PyTorch Distributed Checkpoint |
| DDP | PyTorch DistributedDataParallel |
| FSDP2 | PyTorch Fully Sharded Data Parallel, composable API (`fully_shard`) |
| FT | fine-tuning |
| GEMM | general matrix multiplication |
| HSDP | hybrid sharded data parallelism (shard within a group, replicate across groups) |
| LoRA / QLoRA | low-rank adaptation / LoRA on a 4-bit quantised base |
| MLA | multi-head latent attention |
| MoE | Mixture-of-Experts |
| MTP | multi-token prediction |
| SFT | supervised fine-tuning |
| ZeRO-2 / ZeRO-3 | sharding of gradients and optimizer state / additionally of parameters |

## 4 Conventions used in this document

4.1 **Verbal forms.** "Shall" indicates a requirement the framework fulfils and on which a user may rely; "shall not" a prohibition; "should" a recommendation to the operator; "may" a permission; "can" a possibility or capability.

4.2 **Requirement identifiers.** Requirements are numbered *R-⟨clause⟩.⟨n⟩* and traced to their verification in Annex E.

4.3 **Verification methods.** T — automated test on CPU, executed on every change (10.2); G — demonstration on GPUs with logged results (10.3); I — inspection of code or configuration.

4.4 **Quantities.** Throughput (tok/s) counts real (non-padding) tokens summed over all ranks. Memory is the peak allocated GPU memory per rank in GiB (2³⁰ bytes). Loss differences ("Δ") are absolute differences of per-step training loss.

---

## 5 System overview

### 5.1 Purpose

Bhaskera turns a YAML configuration and a dataset into a trained model, with checkpoints that resume exactly, exports that load in vLLM, and logged metrics that describe what happened. It wraps PyTorch FSDP2 / DDP, Hugging Face `transformers` and PEFT, Ray Train and Ray Data, FlashAttention and vLLM, without dependence on DeepSpeed or Megatron.

### 5.2 System context

| Actor / system | Interaction |
|---|---|
| Operator | writes the YAML configuration; runs the command-line tools (9.3); reads logs and the MLflow store |
| Model source | Hugging Face Hub or a local directory (weights, configuration, optional remote code) |
| Data source | Hub datasets, or local JSONL / JSON / Parquet files |
| Storage | tokenisation cache, checkpoints, exports and tracking store on a file system chosen by the operator |
| Compute | NVIDIA GPUs on one or more hosts; Ray (private instance or an existing cluster); optionally SLURM |
| Serving | vLLM loads exports, or receives weights from a running training job |

### 5.3 Validated models

| Model | Architecture | Parameters | Experts | Verified scope |
|---|---|---:|---|---|
| Llama-3.1-8B-Instruct | dense | 8.0 B | — | train, resume, export, serve |
| Qwen3-8B | dense | 8.2 B | — | train, resume, export, serve; all FSDP2 variants |
| Gemma-2-9B-it | dense, sliding-window attention | 9.2 B | — | train, resume, export, serve |
| OLMoE-1B-7B | MoE | 6.9 B | 64, top-8 | train, resume, export, serve; all FSDP2 variants, grouped and native experts |
| Qwen1.5-MoE-A2.7B | MoE + shared expert | 14.3 B | 60, top-4 | train, resume, export, serve |
| Qwen3-30B-A3B | MoE | 30.5 B | 128, top-8 | train |
| Param2-17B-A2.4B | MoE, remote code | 17.2 B | 64, top-6, 2 shared | train, resume, export, serve; all FSDP2 variants |
| Sarvam-30B | MoE, remote code, fp32 router | 32.2 B | 128, top-6, 1 shared | train, resume, export, serve |
| EKA-1 *(unreleased)* | hybrid Mamba-2 / latent MoE / MLA, remote code | 26.3 B | 128, top-6, 2 shared | LoRA and full FT, resume, graceful stop, export and reload; all FSDP2 variants |

Any other causal language model loadable with `AutoModelForCausalLM` is handled through the same structural path (6.3); it is not covered by the verification records until run.

---

## 6 Architecture

### 6.1 Layered structure

| Layer | Packages | Responsibility |
|---|---|---|
| Interface | `launcher/` | command-line tools; Ray start-up; Ray Train driver; per-GPU worker entry |
| Configuration | `config.py`, `configs/` | typed configuration tree, parsing, validation before launch |
| Data | `data/` | dataset registry, chat formats, tokenisation, packing, persistent cache, sharding across ranks |
| Model | `introspect.py`, `models/` | loading, structural profile, compatibility adaptation, MoE fast path, fused loss head, LoRA / QLoRA |
| Distribution | `distributed/` | FSDP2 / DDP wrapping, activation checkpointing, sharded checkpoints |
| Training | `trainer/` | optimizer and schedule, training loop, packing at run time, MoE auxiliary loss, evaluation pauses, graceful stop |
| Evaluation | `evaluation/` | distributed validation, benchmarks, metrics |
| Serving | `serving/`, `inference/` | weight stream to Hugging Face names, export, vLLM weight synchronisation, inference engine |
| Observability | `utils/` | throughput accounting, system telemetry, loggers (MLflow, W&B, Ray) |

### 6.2 Process model and control flow

6.2.1 `bhaskera-train` runs as the driver: it loads plug-ins, parses and validates the configuration, starts or joins Ray, builds the tokenised Ray dataset and starts a `TorchTrainer` with one worker per GPU.

6.2.2 Each worker (`launcher/worker.py`): reconstructs the configuration; seeds all random generators with the **same** seed on every rank; obtains its data shard; builds the model (`build_model`); wraps it (`wrap_model`); re-seeds with a per-rank seed; builds its logger; and enters `trainer.train`.

6.2.3 Ray is not on the hot path once training starts: a step is bounded by GPU computation and NCCL collectives.

6.2.4 The trainer package contains no Ray, SLURM or process-group set-up; it assumes `torch.distributed` is initialised and the model is wrapped, and can therefore be driven by `torchrun`.

### 6.3 Structural introspection

6.3.1 One structural pass over the loaded model produces a model profile (3.1.9). Every architecture-dependent decision — sharding units, LoRA targets, router freezing, MoE handling, auxiliary loss, export naming — consumes the profile.

6.3.2 **R-6.1** The framework shall contain no code path conditional on a model's name or class name.

6.3.3 Router detection is parent-scoped: only modules whose parent also contains an experts container are routers. Substring matching (for example on `gate`) is not used, because it would classify the `gate_proj` of every gated MLP as a router.

6.3.4 Decoder layers may be heterogeneous; the profile then holds a tuple of classes.

### 6.4 Extension mechanism

Extensions are added through registries without modifying core code:

| Registry | Declaration | Loading |
|---|---|---|
| Dataset | `@register`, `@register_raw` | import in `data/datasets/__init__.py` |
| Chat format | `@register_format` | lazily on first use |
| Optimizer | `@register_optimizer` | module listed under `plugins.optimizers`; loaded in driver and workers |
| Metric, benchmark | `@register_metric`, `@register_benchmark` | lazily on demand |
| Model loader | `@register_model` | any module imported before `build_model` |

---

## 7 Functional specification

### 7.1 Configuration

7.1.1 The configuration is a tree of dataclasses with the top-level sections `plugins`, `model`, `data`, `lora`, `moe`, `training`, `checkpoint`, `evaluation`, `logging`, `monitoring` and `inference` (Annex A).

7.1.2 **R-7.1** Every configuration field shall be read from YAML; unknown keys shall be ignored without altering the shape of the tree. (`configs/reference.yaml` lists every key with its default; a test keeps it equal to the code.)

7.1.3 **R-7.2** The configuration shall survive serialisation to every worker unchanged (`as_dict` / `from_dict` round trip).

7.1.4 **R-7.3** Unsupported or inconsistent settings shall be rejected by `config.validate_config` before Ray starts, with a message naming the setting. Examples: FP16 training (no loss scaling is implemented); QLoRA with FSDP; unknown sharding strategies; negative `hybrid_shard_size`.

### 7.2 Data and tokenisation

7.2.1 Training is two-phase: `bhaskera-tokenize` writes the tokenisation cache once and prints its path; the training configuration refers to it through `data.tokenized_path` (and `val_tokenized_path`).

7.2.2 Formats: ChatML, Alpaca, ShareGPT and registered custom formats. SFT labels are restricted to assistant turns as rendered by the model's chat template. `data.is_cpt` joins documents with the end-of-sequence token and cuts fixed-length chunks; `data.pack_sequences` packs whole conversations into rows (first-fit decreasing), retaining per-document positions.

7.2.3 **R-7.4** The cache shall be identified by a SHA-256 digest of model, sequence length, dataset, format and its options, CPT and packing flags and `train_on_inputs`; for local files also by the name and size of every source file read. A cache built from different inputs shall never be reused.

7.2.4 **R-7.5** Cache publication shall be atomic: writes go to a temporary path and are renamed on completion, so that an interrupted build cannot be mistaken for a complete one.

7.2.5 **R-7.6** Every training row shall contain at least one supervised target token after truncation; rows without one are dropped at tokenisation.

7.2.6 **R-7.7** Ray Train shall give each rank an equal, disjoint share of each epoch. Up to *world size* × *batch size* − 1 rows per epoch may be left out by the equal split.

### 7.3 Model construction

7.3.1 `build_model(cfg, device)` performs, in this order: quantisation configuration; loading; compatibility adaptation; loading checks; introspection; Liger Kernel (when applicable); MoE fast path; fused loss head; LoRA. The order is significant.

7.3.2 **Compatibility with transformers 5.** Remote code written for transformers 4 is adapted generically (`models/remote_compat.py`): removed helpers and registry entries are restored when absent; legacy capability flags are honoured; non-persistent buffers (for example rotary-embedding frequency tables) are copied from a skeleton of the model built from its own configuration, with transformers' base initialisation as fallback. `attn_implementation` is set on the configuration as well as passed as an argument.

7.3.3 **R-7.8** Loading shall not train on invalid weights: missing and unexpected keys shall be reported, and a missing tensor that is non-finite shall stop the run. The checks run only after non-persistent buffers are restored.

7.3.4 **R-7.9** A router written for inference only (asserting evaluation mode) shall be adapted for training only when training mode fails, evaluation mode succeeds, and the router holds no mode-dependent state.

7.3.5 **R-7.10** An MoE block left on its native expert loop shall be verified to propagate gradients to its routed experts (`verify_expert_gradients`); a block whose experts receive no gradient (for example, an expert loop under `torch.no_grad()`) shall stop the run with the block's name and the remedy.

7.3.6 **LoRA.** Targets are taken from the profile (`target_modules: ["auto"]`), optionally including experts. Routers are frozen by default for LoRA (`lora.freeze_router`). Under FSDP2 adapters are cast to the base dtype (uniform dtype within a unit is required); under DDP and QLoRA they remain in FP32, because BF16 optimizer moments underflow at typical LoRA learning rates.

7.3.7 **R-7.11** QLoRA shall be refused with FSDP (4-bit parameters cannot be sharded).

### 7.4 Mixture-of-Experts

7.4.1 Stacked expert tensors (transformers 5) execute transformers' grouped kernels. Per-expert module lists are candidates for Bhaskera's grouped-GEMM experts (`models/moe_fused.py`).

7.4.2 For each candidate block, a plan is inferred — expert MLP structure and activation, routing rule (softmax / sigmoid, top-*k*, renormalisation, scaling), shared experts, latent projections and nested expert linears — and verified.

7.4.3 **R-7.12** A grouped-GEMM replacement shall be adopted only if it reproduces the block's own output on probes at several input scales and, where the shared part is separable, reproduces the routed part alone. Otherwise the block shall keep its native forward and the reason shall be logged.

7.4.4 **R-7.13** The auxiliary load-balancing loss shall use the experts actually selected by the router, captured through forward hooks (not through `output_router_logits`); a router exposing no expert identities shall contribute no auxiliary loss rather than a constant. `moe.aux_loss_weight` is the only coefficient.

7.4.5 Routers whose checkpoint weights are FP32 inside a lower-precision model are computed in FP32 (separate FSDP unit, 7.5.5), matching vLLM.

### 7.5 Distributed execution

7.5.1 `training.distributed.strategy` selects `fsdp` (FSDP2) or `ddp`.

7.5.2 **FSDP2 variants.** `fsdp.sharding_strategy`:

| Value | Mesh | Parameters after forward | Use |
|---|---|---|---|
| `FULL_SHARD` (default) | 1-D, all ranks | re-sharded (ZeRO-3) | least memory without offload |
| `SHARD_GRAD_OP` | 1-D | kept unsharded until backward (ZeRO-2) | memory available; fewer all-gathers |
| `HYBRID_SHARD` | 2-D (replicate × shard) | re-sharded | multi-node: all-gathers stay inside a node |
| `HYBRID_SHARD_ZERO2` | 2-D | kept unsharded | as above, ZeRO-2 |

The shard-group size is `fsdp.hybrid_shard_size` (default: GPUs per node); it shall divide the world size. `fsdp.cpu_offload` places sharded parameters, gradients and optimizer state in pinned host memory; the optimizer step then runs on the CPU, the model is never fully resident on a GPU, and the process group is `cpu:gloo,cuda:nccl`.

7.5.3 **R-7.14** All FSDP2 variants shall train the same model: per-step losses shall agree with `FULL_SHARD` within BF16 reduction noise, and HSDP replicas shall hold identical shards.

7.5.4 **R-7.15** Before sharding, every trainable tensor shall be identical on all ranks. The worker seeds all ranks identically while the model is built, and `replicate_trainable_from_rank0` compares fingerprints of all trainable tensors in one collective and gives any differing tensor rank 0's values. (FSDP2 does not compare copies; DDP broadcasts rank 0's module. See Annex D, defect D-7.)

7.5.5 **Units.** FP32 modules (found by dtype) form their own units with FP32 parameters; each decoder layer forms a unit; the root forms a unit. Every unit of one model receives the same mesh and offload policy.

7.5.6 **R-7.16** While native experts remain, FSDP2 shall reduce-scatter gradients of unused parameters (`set_reduce_scatter_unused_params`), so that all ranks issue collectives of identical size; DDP shall run with `find_unused_parameters`. Per-expert FSDP units shall be refused while native experts remain, because ranks routing to different experts would issue different all-gathers.

7.5.7 **R-7.17** Under DDP, trainable tensors that receive no gradient (detected by a probe before wrapping, with random state and gradients restored) shall enable `find_unused_parameters`.

7.5.8 **Mixed precision.** Under FSDP2, `MixedPrecisionPolicy` is the sole owner of parameter, reduction and output dtypes; autocast is used only under DDP. Default: BF16 parameters, FP32 gradient reduction.

7.5.9 **Activation checkpointing** is applied per decoder layer (after wrapping under FSDP2, before wrapping under DDP).

### 7.6 Training loop

7.6.1 **R-7.18** The loss of each optimizer step shall be the mean cross-entropy over all supervised target tokens of the step across all micro-batches and ranks, as for one large batch. A final partial accumulation group shall be trained; all ranks take the same number of micro-batches.

7.6.2 Gradient synchronisation is disabled on all but the last micro-batch of a step.

7.6.3 The learning-rate schedule is a closed-form function of the step (linear warm-up, cosine decay to zero at `max_steps`), so that resumption continues the schedule exactly.

7.6.4 Gradients are clipped to `grad_clip` (default 1.0). A non-finite gradient norm skips the step and is logged. Under FSDP2 the norm is fully reduced before use.

7.6.5 After the first backward pass, trainable tensors that received no gradient on any rank are reported once, grouped by name pattern.

7.6.6 Optimizers: fused AdamW (default, weight decay on tensors of two or more dimensions); any `torch.optim` class by name; plug-ins (Muon, AdEMAMix, Adan, Lion; GaLore experimental).

### 7.7 Long-context packing

7.7.1 With `data.pack_sequences`, rows are flattened into one variable-length sequence with cumulative sequence lengths; padding is removed; the first label of each document is masked.

7.7.2 **R-7.19** Document isolation shall be verified at start-up: in a packed row of two documents, the gradient of the second document's loss with respect to the first document's input embeddings shall be exactly zero. Three calling conventions are tried; if none isolates, the run stops.

7.7.3 Models that mix tokens outside attention (state-space or convolution layers) cannot isolate packed documents and stop with an explanation; they train unpacked.

### 7.8 Checkpointing, resumption and graceful stop

7.8.1 Checkpoints are sharded DCP directories `step_<N>/` holding model and optimizer state, per-rank random-generator state, the epoch cursor and metadata. **R-7.20** A checkpoint shall be valid only with the `.complete` sentinel, written last by rank 0; resumption shall load the newest complete checkpoint; retention shall keep the newest `keep_last_n` complete checkpoints (0 keeps all).

7.8.2 **R-7.21** An interrupted-then-resumed run shall reproduce the uninterrupted run: weights, optimizer state, learning-rate schedule, data position, epoch and per-rank random state.

7.8.3 Trainable tensors that never received a gradient have no optimizer state; they are resumed without state, and partial state (a different optimizer) is refused. Checkpoint files are loaded with `weights_only=True`. DCP re-shards on load: a checkpoint written under one FSDP2 variant resumes under another.

7.8.4 **Graceful stop.** **R-7.22** On `SIGTERM`, `SIGUSR1` or the presence of a file `STOP` in the checkpoint directory, all ranks shall stop together at the next step boundary, write a complete checkpoint and a `STOPPED` marker, and `bhaskera-train` shall exit with code 75. The SLURM script requests `USR1` ten minutes before the time limit.

7.8.5 After an evaluation pause, the data iterator is rebuilt and advanced to the consumed position. **R-7.23** The rebuilt iterator shall replay the training iterator exactly (shared construction, `train_iter_kwargs`).

### 7.9 Evaluation

7.9.1 Validation (loss, perplexity, token accuracy) runs distributed during training at configured intervals; per-rank results are all-reduced and metrics are computed on rank 0 and broadcast.

7.9.2 Benchmarks: ARC-Easy (verified), HellaSwag and ARC-Challenge (implemented, not re-verified in this release).

7.9.3 During evaluation, training-only memory is released and the optimizer state may be offloaded to host memory (once; the offload is idempotent).

### 7.10 Export, serving and inference

7.10.1 **R-7.24** Weights shall leave the framework only through `serving.iter_hf_weights`, which maps the training layout (FSDP2 shards, CPU-offloaded shards, LoRA, grouped experts, wrapper prefixes) back to the source checkpoint's tensor names, using transformers' own weight-conversion reversal. It is collective under FSDP2.

7.10.2 `bhaskera-export` writes a servable Hugging Face directory (merged weights, LoRA adapter, or both). Exports load in vLLM (`vllm serve`).

7.10.3 Weight synchronisation streams the same tensors into a running vLLM engine, one tensor at a time.

7.10.4 `bhaskera-infer` renders prompts identically in both back-ends (chat template → token ids), uses vLLM first, and falls back to Hugging Face `generate()`.

### 7.11 Observability

7.11.1 Per step, rank 0 logs loss, learning rate, gradient norm, auxiliary loss (MoE), throughput, padding share and peak memory. **R-7.25** Throughput shall count real tokens summed over all ranks (padding excluded; not rank 0 multiplied by world size). Model FLOPs utilisation is not reported.

7.11.2 Trackers: MLflow (SQLite store by default; `bhaskera-dashboard` serves the user interface), Weights & Biases, Ray Train metrics. A logger shall never raise into the training loop.

7.11.3 The framework does not attach to, stop or terminate Ray processes it did not start (`start_or_join_ray`).

---

## 8 Non-functional characteristics

### 8.1 Performance

8.1.1 Performance figures were measured on one node with eight NVIDIA H100 80 GB SXM GPUs (Annex B; full data in `docs/BENCHMARKS.md`). Selected results:

| Workload | Model | Context | Throughput (8 GPUs) | Memory / GPU |
|---|---|---:|---:|---:|
| Full FT, packed SFT | Llama-3.1-8B | 65,536 | 28,062 tok/s | 42.2 GiB |
| Full FT, packed SFT | Param2-17B-A2.4B | 32,768 | 78,455 tok/s | 31.6 GiB |
| Full FT, packed SFT | Sarvam-30B | 32,768 | 51,881 tok/s | 56.8 GiB |
| Full FT, packed SFT | OLMoE-1B-7B | 2,048 | 128,265 tok/s | 12.4 GiB |
| LoRA, DDP, packed SFT | OLMoE-1B-7B | 2,048 | 166,838 tok/s | 15.6 GiB |

8.1.2 Grouped-GEMM experts accelerate models that ship per-expert loops by 2.3× to 7.4× (13.5× for transformers' kernel on Qwen3-30B-A3B), with loss matching the native loop step by step where batches coincide.

8.1.3 Without the fused linear + cross-entropy head, 32k-token full fine-tuning of 8B dense models exceeds 80 GB per GPU (the logits alone require 15–19 GB).

### 8.2 Scalability

Multi-node operation was verified with Llama-3.1-8B full fine-tuning at 32k context on two nodes (8 + 4 GPUs) over EFA: 94 % of single-node per-GPU throughput. Hybrid sharding is verified on one node; multi-node HSDP is implemented and not yet verified (Clause 11).

### 8.3 Memory options

Measured on 8 GPUs, full fine-tuning at 2k context (Annex C): CPU offload reduces peak GPU memory by 52 % to 63 % at a throughput cost of a factor 5 to 9; `SHARD_GRAD_OP` uses up to about twice the memory of `FULL_SHARD` for 2 % to 11 % more throughput; disabling activation checkpointing gives 12 % to 28 % more throughput.

### 8.4 Reliability and integrity

- Checkpoints are atomic (7.8.1); resumption is exact (7.8.2); graceful stop leaves a resumable state (7.8.4).
- Unsafe configurations, invalid weights, untrainable expert code, non-isolating packing and diverging ranks are refused or corrected before training (7.1.4, 7.3.3–7.3.5, 7.7.2, 7.5.4).
- Checkpoint deserialisation is restricted to tensors and numbers (`weights_only=True`).

### 8.5 Portability

The repository contains no host names, user paths or site-specific tooling; installation (`setup.sh`) probes the CUDA toolkit and builds extensions against the installed PyTorch. Execution is supported on workstations, cloud virtual machines, Ray clusters and SLURM.

### 8.6 Validated software stack

torch 2.14.0 with CUDA 13.0; transformers 5.22.2; PEFT 0.22; vLLM 0.34.0; Ray 2.60.1; flash-attn 2.8.3; liger-kernel 0.8.5; mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0 (hybrid models); Python 3.12; NVIDIA driver 580.105. Minimum requirements are stated in `pyproject.toml`.

### 8.7 Maintainability

The code is linted with `ruff` (line length 100). Each module states the reason for non-obvious behaviour, typically citing the defect that motivated it. Sub-packages carry their own README.

---

## 9 Operation

### 9.1 Installation

`bash setup.sh` creates a virtual environment, installs vLLM first (it pins PyTorch), then Bhaskera, then FlashAttention (pre-built wheel or source build). `--ssm` additionally builds `mamba-ssm` and `causal-conv1d` for hybrid models. `source bhaskera-activate.sh` activates CUDA and the environment.

### 9.2 Standard procedure

1. Write the configuration (start from `configs/examples/`; `configs/reference.yaml` lists every key).
2. Tokenise: `bhaskera-tokenize --config <cfg> --split both`; copy the printed path into the configuration.
3. Check the interconnect (multi-GPU): `bhaskera-diag --num-workers <n>`.
4. Train: `bhaskera-train --config <cfg> --num-workers <n>`.
5. Export: `bhaskera-export --config <cfg> --checkpoint <dir>/step_<N> --out <dir>`.
6. Serve: `vllm serve <export dir>`, or infer: `bhaskera-infer --config <cfg> --prompt "…"`.

### 9.3 Command-line tools

| Tool | Function |
|---|---|
| `bhaskera-tokenize` | build the tokenisation cache; print its path |
| `bhaskera-train` | validate configuration; start or join Ray; run training |
| `bhaskera-export` | convert a checkpoint into a servable Hugging Face directory |
| `bhaskera-infer` | generate with vLLM (Hugging Face fallback) |
| `bhaskera-diag` | NCCL all-reduce and bandwidth check |
| `bhaskera-dashboard` | start, stop or tunnel the MLflow user interface |

### 9.4 Exit codes of `bhaskera-train`

| Code | Meaning | Operator action |
|---|---|---|
| 0 | training completed | — |
| 75 | stopped gracefully; complete checkpoint written | resubmit; the run resumes |
| other | error | consult the log; correct and resubmit (resumes from the newest complete checkpoint) |

### 9.5 Multi-node and SLURM

`sbatch scripts/submit.sh --config <cfg>` starts Ray across the allocation (`ray symmetric-run`, Ray ≥ 2.49), traps `USR1` / `TERM` into a graceful stop, and returns the training exit code. NCCL environment variables shall be set in the submission script, not in Python (Ray Train initialises the process group before user code runs).

### 9.6 Fault handling

| Situation | Procedure |
|---|---|
| Crash or pre-emption | resubmit; the newest complete checkpoint is loaded |
| Suspect checkpoint | delete its `.complete` sentinel (not the directory); the previous complete checkpoint is used |
| Planned stop | create `STOP` in the checkpoint directory, or send `SIGTERM` / `SIGUSR1` |
| Hang at start-up | run `bhaskera-diag`; inspect NCCL transport with `NCCL_DEBUG=INFO` |
| Low throughput | compare tok/s and padding share with Annex B; check that grouped experts and the fused loss head are active (start-up log) |

---

## 10 Quality assurance and verification

### 10.1 Strategy

Verification combines (a) an automated CPU test suite, executed on every change in continuous integration, that exercises the real training loop on small random models, including multi-process distributed tests; and (b) GPU demonstrations on real models, whose logs are retained by the maintainers and summarised in `docs/RELEASE_VALIDATION.md`. Requirements are traced to evidence in Annex E.

### 10.2 Automated tests

The CPU suite (`pytest src/bhaskera/tests src/bhaskera/inference/tests`) comprised 261 passing tests and 1 skipped test at the date of issue. Principal areas:

| Area | Evidence |
|---|---|
| Loss normalisation | two-process DDP with unequal token counts equals one process over the global batch |
| Resumption | bit-identical to uninterrupted training, one and two ranks, mid-epoch and at epoch boundaries; graceful stop |
| FSDP2 variants | every variant through the real loop on four processes equals DDP (FP32: 10⁻⁵); HSDP replica consistency; adapter-style frozen base; per-rank-divergent initialisation; exact and cross-variant resumption; export under each variant |
| Data | supervised-token guarantee; disjoint, equal rank shards; cache identity and atomicity |
| MoE | auxiliary loss gradients by finite differences; grouped experts equal native forward and backward |
| Model loading | loading checks; non-persistent buffers; transformers-5 compatibility |
| Configuration | all shipped configurations validate; unsupported settings refused; every key parsed |
| Serving | weight stream equals PEFT merge; export round trip |

### 10.3 GPU demonstrations

| Demonstration | Result |
|---|---|
| Train → checkpoint → resume → export, 10 set-ups over 8 models | all pass |
| Export → vLLM 0.34, 10 exports | all load and generate; mean per-token log-probability within 0.12 of the base model |
| FSDP2 variants, 4 models × 8 variants + resumption | per-step loss within 0.0033 of `FULL_SHARD` (BF16 reduction of a dense model: 0.045); resumption within 0.0020, including across variants (Annex C) |
| Hybrid model (EKA-1) | load with adaptation and verification; LoRA and full FT; validation; export and reload; resumption and graceful stop |
| Multi-node | two nodes, 94 % per-GPU efficiency |

---

## 11 Limitations and residual risks

| Item | Status |
|---|---|
| Multi-node HSDP | implemented, verified on one node only |
| Tensor, pipeline, context parallelism | not implemented |
| FP16 training | refused (no loss scaling) |
| Packed training of state-space / convolution models | refused (isolation impossible) |
| Serving of hybrid state-space models | requires a vLLM build that supports the architecture |
| Multi-token-prediction heads | not trained (reported as receiving no gradient) |
| SLURM launch, W&B, HellaSwag, ARC-Challenge | implemented, not re-verified in this release |
| Data order | Ray Data's streaming split is not bit-deterministic across processes; occasionally one step receives different rows (visible as a different padding share). Loss comparisons in Annex C account for this |
| Native expert loops | functional under all variants, but 7× to 24× slower than grouped experts; `moe.expert_backend: auto` fuses whenever verification succeeds |

---

## Annex A (normative) — Configuration summary

Defaults as in `configs/reference.yaml`, which is authoritative and complete.

| Section | Key | Default | Meaning |
|---|---|---|---|
| model | `use_liger_kernel` | `auto` | Liger only where the fused loss head cannot be used |
| model | `fused_linear_ce` | `true` | loss computed in chunks without full logits |
| data | `pack_sequences` | `false` | packed, isolated SFT rows |
| data | `is_cpt` | `false` | continual pre-training chunking |
| lora | `freeze_router` | `true` | routers frozen under LoRA |
| moe | `expert_backend` | `auto` | `auto`, `grouped_mm`, `loop`, `native` |
| moe | `aux_loss_weight` | `0.01` | load-balancing coefficient |
| moe | `freeze_router` | `false` | routers frozen under full FT |
| training | `lr` | `2.0e-4` | peak learning rate |
| training | `warmup_steps` | `100` | linear warm-up length |
| training | `grad_clip` | `1.0` | gradient-norm limit |
| training | `seed` | `42` | build seed (all ranks); per-rank seed = seed + rank after wrapping |
| training.distributed | `strategy` | `fsdp` | `fsdp` or `ddp` |
| …fsdp | `sharding_strategy` | `FULL_SHARD` | see 7.5.2 |
| …fsdp | `param_dtype` / `reduce_dtype` | `bfloat16` / `float32` | mixed precision |
| …fsdp | `activation_checkpointing` | `true` | per decoder layer |
| …fsdp | `cpu_offload` | `false` | host-memory parameters, gradients, optimizer state |
| …fsdp | `hybrid_shard_size` | `0` | HSDP shard-group size (0 = GPUs per node) |
| checkpoint | `keep_last_n` | `2` | retained complete checkpoints (0 = all) |

## Annex B (informative) — Performance data

The complete measured data, methodology and reproduction configurations are in `docs/BENCHMARKS.md` and `configs/benchmarks/`. All figures: one node, 8× H100 80 GB SXM, BF16, FSDP2 `FULL_SHARD` unless stated.

**B.1 Long-context packed SFT (median tok/s, 8 GPUs)**

| Model | Set-up | Context | tok/s | Memory / GPU |
|---|---|---:|---:|---:|
| Llama-3.1-8B-Instruct | full FT | 65,536 | 28,062 | 42.2 GiB |
| Llama-3.1-8B-Instruct | full FT | 32,768 | 37,260 | 26.3 GiB |
| Qwen3-8B | full FT | 32,768 | 33,818 | 27.9 GiB |
| Param2-17B-A2.4B | full FT | 32,768 | 78,455 | 31.6 GiB |
| Sarvam-30B | LoRA r = 16 | 65,536 | 41,597 | 46.3 GiB |

**B.2 Grouped-GEMM vs. native experts**

| Model | Set-up | Context | Native | Grouped | Speed-up |
|---|---|---:|---:|---:|---:|
| Sarvam-30B | full FT | 2,048 | 5,128 | 37,916 | 7.4× |
| Param2-17B-A2.4B | full FT | 2,048 | 15,321 | 66,351 | 4.3× |
| Param2-17B-A2.4B | full FT | 32,768 | 34,283 | 78,455 | 2.3× |
| Qwen3-30B-A3B | full FT | 2,048 | 2,777 | 37,475 | 13.5× |

**B.3 Hybrid model (EKA-1, LoRA r = 16 unless stated; median tok/s after 5 warm-up steps)**

| Set-up | GPUs | Context | tok/s | Padding | Memory / GPU |
|---|---:|---:|---:|---:|---:|
| LoRA, DDP | 7 | 2,048 | 19,910 | 40 % | 61.6 GiB |
| LoRA, FSDP2 `FULL_SHARD` | 8 | 2,048 | 10,872 | 38 % | 13.3 GiB |
| LoRA, FSDP2 `SHARD_GRAD_OP` | 8 | 2,048 | 10,934 | 38 % | 56.0 GiB |
| full FT, FSDP2 | 8 | 2,048 | 8,140 | 40 % | 34.3 GiB |
| LoRA CPT, FSDP2 | 7 | 8,192 | 50,941 | 0 % | 16.8 GiB |
| LoRA CPT, FSDP2 | 7 | 32,768 | 57,441 | 0 % | 26.3 GiB |
| LoRA CPT, FSDP2 | 8 | 65,536 | 51,448 | 0 % | 39.4 GiB |

SFT rows cannot be packed (state-space layers; 7.7.3), hence the padding share.

## Annex C (informative) — FSDP2 variant verification data

Set-up: 8× H100, 20 steps, batch 1 × accumulation 2, 2,048 tokens, identical tokenised data; Δ = largest per-step loss difference to `FULL_SHARD` on steps receiving identical rows; HSDP mesh 2 × 4. Full table: `docs/RELEASE_VALIDATION.md`.

| Variant | Qwen3-8B (full FT) | OLMoE (full FT) | Param2 (full FT) | EKA-1 (LoRA) |
|---|---|---|---|---|
| `FULL_SHARD` | 14.7k tok/s · 14.6 GiB | 31.6k · 11.4 | 17.0k · 25.4 | 10.8k · 13.3 |
| `SHARD_GRAD_OP` | Δ 0.0017 · 25.7 GiB | Δ 0.0014 · 21.6 | Δ 0.0020 · 52.1 | Δ 0.0025 · 56.0 |
| `HYBRID_SHARD` | Δ 0.0013 · 29.3 GiB | Δ 0.0020 · 23.2 | Δ 0.0022 · 55.3 | Δ 0.0022 · 19.4 |
| `HYBRID_SHARD_ZERO2` | Δ 0.0019 · 33.5 GiB | Δ 0.0033 · 28.4 | Δ 0.0016 · 68.9 | Δ 0.0018 · 62.2 |
| CPU offload | Δ 0.0014 · 7.0 GiB | Δ 0.0023 · 5.0 | Δ 0.0019 · 9.4 | Δ 0.0017 · 7.1 |
| HSDP + CPU offload | Δ 0.0019 · 14.1 GiB | Δ 0.0019 · 10.4 | Δ 0.0020 · 23.3 | Δ 0.0015 ¹ · 7.1 |
| AC off | Δ 0.0016 · 27.8 GiB | Δ 0.0014 · 16.9 | Δ 0.0032 · 34.3 | Δ 0.0016 · 24.6 |
| BF16 reduction | Δ 0.045 · 13.5 GiB | Δ 0.0016 · 10.7 | Δ 0.0019 · 23.8 | Δ 0.0021 · 13.3 |
| Resume at step 10, same variant | Δ 0.0009 | Δ 0.0013 | Δ 0.0013 | Δ 0.0020 |
| Resume at step 10 under HSDP + offload | Δ 0.0012 | Δ 0.0008 | Δ 0.0016 | Δ 0.0020 |

¹ steps 1–19; step 20 alone differs by 0.0078 (one step with different rows).

## Annex D (informative) — Register of defects found during verification

Defects found and corrected while preparing the unreleased changes. Each correction is covered by an automated test or a logged GPU demonstration.

| Id | Defect | Effect | Root cause | Correction |
|---|---|---|---|---|
| D-1 | Resume failed for models with trainable tensors that never receive a gradient | run could not resume | optimizer state absent for never-stepped tensors | resume such tensors without state; refuse partial state |
| D-2 | DDP failed at step 2 for models with gradient-free trainable tensors | crash | DDP reducer expects every parameter to receive a gradient | probe before wrapping; enable `find_unused_parameters` |
| D-3 | Data repeated / lost after each evaluation pause | silent change of the effective dataset (up to 0.13 loss difference) | rebuilt iterator used a different shuffle configuration | single shared iterator construction (R-7.23) |
| D-4 | Rotary-embedding buffers uninitialised for remote code on transformers 5 | non-finite or wrong positions | transformers 5 no longer initialises non-persistent buffers of remote classes | buffers taken from a configuration-built skeleton (7.3.2) |
| D-5 | Per-expert FSDP units with native experts | hang or corrupted all-gathers | ranks routing differently issued different collectives | configuration refused (R-7.16) |
| D-6 | `checkpoint.keep_last_n: 0` failed at start-up | launch failure | Ray rejects `num_to_keep = 0` | mapped to "keep all" |
| D-7 | HSDP replicas trained different LoRA weights | +0.01 loss vs. `FULL_SHARD`; inconsistent model | ranks seeded differently before the model was built; FSDP2 shards each rank's own copy | identical build seed; `replicate_trainable_from_rank0` (R-7.15) |
| D-8 | Wrong latent-norm placement accepted for a latent-MoE block | 2.8 % output error | verification compared only the total output, dominated by the shared expert | multi-scale and routed-part verification (R-7.12) |

## Annex E (informative) — Requirements traceability matrix

| Requirement | Subject | Method | Evidence |
|---|---|---|---|
| R-6.1 | no model-name code paths | I | `introspect.py`; review rule in `CLAUDE.md` |
| R-7.1 | every configuration field parsed | T | `test_data_pipeline.py` (parser completeness, reference file matches code defaults) |
| R-7.2 | configuration round trip | I, G | `config.py` (`as_dict` / `from_dict`); every GPU run (the configuration reaches all workers through this path) |
| R-7.3 | unsupported settings refused | T | `test_config_validation.py` |
| R-7.4 | cache identity | T | `test_data_pipeline.py` |
| R-7.5 | atomic cache publication | T | `test_data_pipeline.py` |
| R-7.6 | supervised-token guarantee | T | `test_data_pipeline.py` |
| R-7.7 | disjoint equal rank shards | T | `test_data_partition.py` |
| R-7.8 | loading checks | T | `test_loading_info.py` |
| R-7.9 | eval-only router adaptation | T, G | `test_moe_aux.py`; EKA-1 load (`RELEASE_VALIDATION.md`) |
| R-7.10 | native-expert gradient verification | T, G | `test_moe_fused.py`; EKA-1 native backend refused |
| R-7.11 | QLoRA refused with FSDP | T | `test_config_validation.py` |
| R-7.12 | grouped-GEMM verification | T, G | `test_moe_fused.py`; Annex B.2 loss agreement |
| R-7.13 | auxiliary loss from actual routing | T | `test_moe_aux.py` |
| R-7.14 | FSDP2 variants equivalent | T, G | `test_fsdp_variants.py`; Annex C |
| R-7.15 | identical weights before sharding | T, G | `test_fsdp_variants.py::test_fsdp_trains_rank0_copy_of_divergent_init`; Annex C (EKA-1) |
| R-7.16 | unused-parameter collectives | T, G | `test_fsdp_variants.py` (native MoE); OLMoE native under all variants |
| R-7.17 | DDP unused-parameter probe | T, G | `test_ddp_unused_params.py`, `test_params_without_grad.py`; EKA-1 DDP |
| R-7.18 | global token-mean loss | T | `test_loss_normalization.py` |
| R-7.19 | packing isolation proof | T | `test_packing.py` |
| R-7.20 | complete checkpoints and retention | T | `test_checkpoint_resume.py` |
| R-7.21 | exact resumption | T, G | `test_resume_equivalence.py`, `test_fsdp_resume_export.py`; Annex C |
| R-7.22 | graceful stop | T, G | `test_graceful_stop.py`; EKA-1 stop / resume |
| R-7.23 | post-evaluation iterator replay | T, G | `test_eval_iterator.py`; EKA-1 resume runs |
| R-7.24 | single export path | T, G | `test_serving.py`, `test_export.py`, `test_fsdp_resume_export.py`; vLLM loads (10.3) |
| R-7.25 | throughput accounting | T | `test_throughput.py` |

## Bibliography

- Rajbhandari, S. et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC 2020.
- Zhao, Y. et al. *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel.* VLDB 2023.
- Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Dettmers, T. et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.
- Fedus, W., Zoph, B., Shazeer, N. *Switch Transformers.* JMLR 2022.
- Dao, T. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024.
- Gu, A., Dao, T. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* 2023; Dao, T., Gu, A. *Transformers are SSMs (Mamba-2).* ICML 2024.
- Kwon, W. et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM).* SOSP 2023.
- Moritz, P. et al. *Ray: A Distributed Framework for Emerging AI Applications.* OSDI 2018.
