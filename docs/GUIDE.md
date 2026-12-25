# Bhaskera user guide

Everything needed to install Bhaskera, train, export, serve and run inference. Design internals are in [ARCHITECTURE.md](ARCHITECTURE.md); measured performance and the MFU formula in [BENCHMARKS.md](BENCHMARKS.md).

- [Installation](#installation)
- [Running on one machine, several machines, or SLURM](#running-on-one-machine-several-machines-or-slurm)
- [Command-line tools](#command-line-tools)
- [Configuration](#configuration)
- [Workflows](#workflows): SFT · long-context SFT · continual pre-training · LoRA · QLoRA · optimizers · evaluation
- [MoE models](#moe-models)
- [Export, serving and RL weight sync](#export-serving-and-rl-weight-sync)
- [Inference](#inference)
- [Monitoring](#monitoring)
- [Scope and limits](#scope-and-limits)
- [Extending Bhaskera](#extending-bhaskera)
- [Tests](#tests)
- [Dependencies and validated versions](#dependencies-and-validated-versions)

---

## Installation

Requirements: Linux, Python ≥ 3.11 (the script installs 3.12 via `uv`), and for training an NVIDIA GPU with a recent driver. No SLURM, Spack or module system is needed.

### Option A — one command (recommended)

```bash
git clone https://github.com/dcll-iiitd/Bhaskera.git && cd Bhaskera
bash setup.sh                 # creates ./.venv and installs everything
source .venv/bin/activate
```

`setup.sh` detects CUDA (`BHASKERA_CUDA` / `CUDA_VERSION` → `CUDA_HOME` → `nvcc` → `nvidia-smi` → Spack → a SLURM probe job), installs `uv` if missing, creates a Python 3.12 venv, then installs, in order:

1. **vLLM** — it pins an exact torch build and training uses that same torch, so one environment serves training, export and inference / RL rollouts;
2. **Bhaskera** (editable) with the `wandb` and `mlflow` extras;
3. **flash-attn** — a prebuilt wheel if one matches the torch build, otherwise a source build for *this* GPU's architecture only (with `-std=c++20` when the default build fails; ~10–20 min). A failure here is non-fatal: set `model.attn_impl: sdpa`.

It finishes with a smoke test and prints the next commands for the machine it ran on.

| Option | Effect |
|---|---|
| `--venv PATH` | virtualenv location (default `./.venv`) |
| `--cpu` | CPU-only install for development, tests and HF inference (≈ 2 min) |
| `--no-vllm` | skip vLLM; plain CUDA torch, HF `generate()` for inference |
| `--no-flash-attn` | skip flash-attn (no compile); use `attn_impl: sdpa` |
| `--cuda X.Y` | skip detection |
| `--dev` | also install `pytest` and `ruff` |

Each option also works as an environment variable (`BHASKERA_VENV`, `BHASKERA_NO_VLLM=1`, `BHASKERA_NO_FLASH_ATTN=1`, `BHASKERA_CUDA`). Re-running `setup.sh` updates an existing environment in place.

**flash-attn without surprises.** torch refuses to compile extensions with a CUDA toolkit whose major version differs from torch's own (vLLM may bring a CUDA 13 torch while `/usr/local/cuda` is 12.x). `setup.sh` therefore looks for a matching toolkit in `CUDA_HOME`, `nvcc` on `PATH` and `/usr/local/cuda-*`, and says which version to install if none matches. A compiled wheel is cached in `~/.cache/bhaskera/wheels/<torch build>/` (`BHASKERA_WHEEL_CACHE`), so other machines sharing that directory install it in seconds; `BHASKERA_FLASH_ATTN_WHEEL=/path/to.whl` installs a wheel you already have. `MAX_JOBS` caps compile parallelism (default 4).

**Clusters with Spack or environment modules** are optional: if `spack` is on `PATH` (or `SPACK_ROOT` / `BHASKERA_SPACK_SETUP` points at its `setup-env.sh`) it can load a CUDA toolkit for you; otherwise nothing Spack-related runs.

### Option B — manual (pip or uv)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install vllm                                   # first: it brings its pinned CUDA torch
pip install -e ".[mlflow,dev]"
pip install flash-attn --no-build-isolation        # optional; needs a matching wheel or nvcc
pip install bitsandbytes                           # only for QLoRA
```

Without a GPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[dev]"`.

### Check the install

```bash
pytest src/bhaskera/tests src/bhaskera/inference/tests -q    # CPU-only, about a minute
bhaskera-diag --num-workers 8                                # NCCL all-reduce + bandwidth on this machine's GPUs
```

## Running on one machine, several machines, or SLURM

**One GPU machine** (workstation, cloud VM): nothing to set up. `bhaskera-train` starts a local Ray instance and one worker per GPU.

```bash
bhaskera-train --config configs/your_run.yaml --num-workers 8
```

**Several machines without SLURM**: start a Ray cluster by hand, with the same environment path on every machine (a shared filesystem is simplest), then point `bhaskera-train` at it. Dataset caches, model paths and `--storage-path` must be readable from every node.

```bash
# machine 1 (head)
ray start --head --port=6379 --num-gpus=8
# every other machine
ray start --address=<head-ip>:6379 --num-gpus=8
# from the head
RAY_ADDRESS=<head-ip>:6379 bhaskera-train --config configs/your_run.yaml \
    --num-workers 16 --storage-path /shared/ray_results
```

Recent Ray versions enable token authentication: `ray start --head` creates a token in `~/.ray/auth_token`. Make it available on every machine (a shared home directory does this; otherwise copy the file or set `RAY_AUTH_TOKEN`) and export `RAY_AUTH_MODE=token` before `ray start --address=...` on the other machines. `bhaskera-train` picks the token up by itself when it joins.

**Shared machines.** Without `RAY_ADDRESS`, every Bhaskera command starts its own private Ray instance; it never attaches to, stops or kills Ray processes it did not start (other jobs on the same node keep running), and if the configured dashboard or metrics port is taken it picks a free one and logs it.

On AWS EFA, make the OFI-NCCL plugin visible before `ray start` (e.g. `export LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH FI_PROVIDER=efa`); on InfiniBand, NCCL picks up the HCAs itself.

**SLURM**: `setup.sh` also writes `bhaskera-activate.sh` (loads CUDA through Spack or `module` if it found one, then activates the venv). `scripts/submit.sh` starts Ray across the allocation with `ray symmetric-run` (Ray ≥ 2.49) and runs `bhaskera-train`:

```bash
sbatch --nodes=2 --gres=gpu:8 --partition=<yours> scripts/submit.sh --config configs/your_run.yaml
```

The worker count defaults to nodes × GPUs per node. The script lets NCCL auto-detect the fabric and only adds what NCCL cannot find on its own (the aws-ofi-nccl plugin on AWS EFA, a socket interface on plain Ethernet); any `NCCL_*` variable you export first wins.

**Graceful stop (preemption, time limits, manual).** Create a file named `STOP` in `checkpoint.save_dir` and training finishes its current optimizer step, saves a checkpoint there (with the data position, so nothing is repeated or skipped), and exits with code **75**. Rerun the same command to resume; the file is renamed to `STOP.consumed-step<N>` so the resumed run does not stop at once. `scripts/submit.sh` does this for you: it asks SLURM for `USR1` ten minutes before the time limit (`#SBATCH --signal=B:USR1@600`) and also reacts to `TERM` (preemption, `scancel`) — but `TERM` only leaves SLURM's `KillWait` (often 30 s) to save, so large models should rely on the `USR1` warning; add `--requeue` to have SLURM restart the job. Under plain `torchrun`, `SIGTERM` / `SIGUSR1` to the training processes work directly.

**Ray temp directory.** Ray keeps Unix sockets under `$RAY_TMPDIR/ray/session_…/sockets/`, and such paths are limited to 107 bytes, so `RAY_TMPDIR` must be at most ~35 characters (Bhaskera warns when it is longer). If Ray's dashboard still fails to start, the last start-up attempt runs without it — training does not need it.

## Command-line tools

| Command | Purpose |
|---|---|
| `bhaskera-tokenize --config X.yaml [--split train\|val\|both]` | Tokenise once into a Parquet cache; prints the `tokenized_path` to paste into the training config |
| `bhaskera-train --config X.yaml --num-workers N` | Ray Train driver — one worker per GPU, FSDP2 or DDP |
| `bhaskera-export --config X.yaml --checkpoint DIR \| --latest \| --all --out DIR [--lora merged\|adapter\|both]` | Training checkpoints → Hugging Face model directory and/or PEFT adapter (CPU only) |
| `bhaskera-infer --config X.yaml \| --model ID --prompt ...` | Generation on vLLM, HF `generate()` fallback |
| `bhaskera-diag --num-workers N` | NCCL all-reduce correctness + bandwidth check |
| `bhaskera-dashboard [start\|stop\|status\|tunnel]` | MLflow UI on the login node |

On SLURM, `scripts/submit.sh` bootstraps the Ray cluster and forwards to `bhaskera-train`.

## Configuration

One YAML per run with only the keys you change; everything else takes its default. Every key, default and meaning: [`configs/reference.yaml`](../configs/reference.yaml). Ready examples and a guide to writing your own: [configs/README.md](../configs/README.md). Relative paths are resolved against the directory you run the command from.

| Section | What it controls |
|---|---|
| `model` | `name`, `dtype`, `attn_impl` (`flash_attention_2` / `sdpa` / `eager`), `trust_remote_code`, `use_liger_kernel` (`auto` = only where the fused linear-CE head cannot be used; `true` / `false`), `quantization` (`none` / `qlora`), `fused_linear_ce` (default `true`) |
| `data` | dataset `name` / `format` / paths, `seq_len`, `pack_sequences`, `is_cpt`, `tokenized_path`, `val_tokenized_path` |
| `lora` | `enabled`, `r`, `alpha`, `dropout`, `target_modules` (`["auto"]` = introspected), `include_experts`, `freeze_router`, `modules_to_save` |
| `moe` | `aux_loss_weight`, `expert_backend` (`auto` / `grouped_mm` / `loop` / `native`), `router_dtype`, `log_expert_utilization` |
| `training` | batch size, `grad_accum`, LR schedule, `max_steps`, `max_grad_norm`, `optimizer`, `distributed` (`strategy: fsdp\|ddp` + `fsdp` / `ddp` blocks) |
| `checkpoint` | DCP checkpoints, `keep_last_n` (newest N complete checkpoints kept), `export_hf` (write a servable HF dir at the end). Restarting a run with the same `save_dir` resumes from the newest complete checkpoint — weights, optimizer state and data position |
| `logging` | `tracker` (`ray` / `mlflow` / `wandb` / list / `none`), `ray_report_every_n_steps` |
| `evaluation` | validation metrics and LM benchmarks, `offload_optimizer` |
| `monitoring` | Ray Dashboard, metric cadences, throughput window / warm-up |
| `inference` | backend, sampling, chat template, `vllm` engine block |

## Workflows

### Supervised fine-tuning (SFT)

1. **Tokenise once** (optional — training also tokenises on the fly). `bhaskera-tokenize --config configs/examples/sft_full.yaml --split train`. For chat data set `data.format: chatml`: assistant-only labels are taken from the tokenizer's chat template (`{% generation %}` masks when present, otherwise derived from the template itself), so Qwen / Llama-3 / Gemma templates work. Tokenise once per tokenizer family.
2. **Point the training config at the cache** (`data.tokenized_path`, optionally `data.val_tokenized_path`).
3. **Train.** `bhaskera-train --config configs/your_run.yaml --num-workers 8`.
4. **Monitor** with `bhaskera-dashboard` (MLflow) or the Ray Dashboard (`monitoring.dashboard_port`, default 8265).
5. **Use the model**: export and `vllm serve`, or `bhaskera-infer`.

### Long-context SFT (packed, padding-free)

```yaml
data:   {name: local, format: chatml, train_path: long.jsonl, seq_len: 32768, pack_sequences: true}
model:  {attn_impl: flash_attention_2, fused_linear_ce: true}
training:
  batch_size: 1
  distributed: {strategy: fsdp, fsdp: {activation_checkpointing: true}}
```

Conversations are packed into `seq_len` bins (first-fit decreasing) with per-document positions; conversations longer than `seq_len` are truncated, and dropped if no answer token survives. Each packed micro-batch is trained as **one flattened row with per-document `cu_seqlens`** — FlashAttention's varlen path: no attention mask, no compute on padding, attention cost Σ lenᵢ² instead of S².

Whether the model honours document isolation is **verified at startup**, not assumed: in a packed row `[doc1 | doc2]`, the gradient of doc 2's loss with respect to doc 1's input embeddings must be exactly zero. Three calling conventions are tried (varlen kwargs, position-id resets, routing the model's own flash-attention entry points to the varlen kernel — needed for remote code that calls `flash_attn_func` directly). The log shows `Packing: padding-free varlen flash-attention verified (mode=…)`; if nothing isolates, the run stops instead of silently training across documents. SDPA / eager runs fall back to an explicit 4-D block mask (O(S²) memory).

Fused linear-CE is what makes long sequences fit: without it, `[T, vocab]` fp32 logits alone take 15–19 GB per GPU at 32k tokens.

**Context parallelism** is not implemented. With document isolation, a bin longer than the longest document adds nothing, and one H100 holds a single ~100k-token document for an 8B model (≈ 16 GB per extra 32k tokens). For longer single documents, the planned design is Ulysses-style all-to-all at the same attention entry points the varlen routing uses (compatible with packing and remote code) — see ARCHITECTURE §4.6.1.

### Continual pre-training (CPT)

Raw text, one `{"text": ...}` per line — documents are joined with EOS and cut into full `seq_len` chunks, so every token is trained on. Example: [`configs/examples/cpt.yaml`](../configs/examples/cpt.yaml).

### LoRA

`lora.enabled: true` with `r` (rank), `alpha` (the update is scaled by `alpha / r`; `alpha = 2r` is a common choice), `dropout`, and `target_modules` — `["auto"]` finds the attention and MLP projections structurally, or list module names (`[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` for Llama / Qwen / Mistral). `modules_to_save` trains whole modules alongside the adapters (e.g. `embed_tokens` and `lm_head` when adding tokens). LoRA usually wants ~10× the full fine-tuning learning rate (1e-4 – 3e-4). Every option, annotated: [`configs/examples/lora_hyperparameters.yaml`](../configs/examples/lora_hyperparameters.yaml).

After the first step, Bhaskera lists any trainable tensor that received no gradient (`… received no gradient in the first step and will not be trained`). With LoRA this usually means the model's own code reads a Linear's `.weight` directly instead of calling the module — common in remote code that fuses gate and up projections into one matmul — so an adapter there is bypassed; or the module sits in a part of the model the training forward never runs, such as a multi-token-prediction head. Leave those modules out of `target_modules`. Training and resume still work if you don't; the adapters just stay at their initial values.

### QLoRA

`model.quantization: qlora` + `training.distributed.strategy: ddp` (NF4 base from BitsAndBytes, full-precision adapters; `pip install bitsandbytes`). FSDP2 cannot shard 4-bit weights, so the combination with FSDP fails fast. Example: [`configs/examples/qlora.yaml`](../configs/examples/qlora.yaml).

### Optimizers

Default: fused AdamW (betas 0.9 / 0.95 unless set in `training.optimizer.kwargs`, weight decay on ≥ 2-D tensors), linear warm-up then cosine decay. Any `torch.optim` class works by name (`backend: torch`), and Bhaskera ships research optimizers as plugins (`backend: plugin`): **Muon** (FSDP2- and MoE-aware hybrid Muon + AdamW), **AdEMAMix**, **Adan**, **Lion** and (experimental) **GaLore**. The full list of native optimizers, plugin options and how to write your own: [configs/README.md § Optimizers](../configs/README.md#optimizers); ready configs in [`configs/examples/optimizers/`](../configs/examples/optimizers).

### In-training evaluation

```yaml
evaluation:
  enabled: true
  offload_optimizer: true          # optimizer state to CPU during eval
  validation: {dataset: validation, every_n_steps: 40, metrics: [loss, perplexity, token_accuracy]}
  benchmarks: {every_n_steps: 200, tasks: [hellaswag, arc_easy, arc_challenge]}
```

Validation needs `data.val_tokenized_path`; benchmarks load from HF `datasets`. All metrics are distributed-safe.

## MoE models

- **Per-expert `nn.ModuleList` blocks** (common in remote code: Param2, Sarvam, …) are replaced at load time, block by block, with sorted token dispatch + one grouped GEMM per projection (`torch._grouped_mm`) — only after the inferred plan (expert MLP form, routing rule incl. scaling factors, shared experts) reproduces the block's own output on a probe. Blocks that do not verify keep their native forward and the log says why.
- **Stacked-expert blocks** (transformers 5: Qwen-MoE, OLMoE, DeepSeek, …) run transformers' own `grouped_mm` experts.
- **Routers** are found structurally (weight rows == `num_experts`), frozen under LoRA by default (`lora.freeze_router`; for full fine-tuning `moe.freeze_router`, default off), and kept in fp32 under FSDP2 when the checkpoint stores them in fp32 — training routes exactly like vLLM.
- **Aux loss**: router logits are captured by hooks; the Switch-style load-balancing loss is added once with `moe.aux_loss_weight`. The logged `loss` is pure cross-entropy.
- **LoRA**: auto targets exclude experts unless `lora.include_experts: true`.
- `moe.expert_backend: native` disables both fast paths.
- **Inference-only remote code** is common for new MoE releases. Bhaskera adapts it generically and verifies every step: routers that refuse train mode (`assert not self.training`) run in eval mode during training when nothing in them depends on the mode; latent MoE blocks (the block projects to a narrower width before the experts and back after) and experts whose gate/up projections sit in a child module are fused like any other block; and a block that stays on its own expert loop must let gradients reach its experts — remote code that runs that loop under `torch.no_grad()` would otherwise train with zero gradient to every routed expert while the loss still falls, so Bhaskera stops with an explanation.

Checkpoints of fused models store experts stacked (`experts.w_in` / `experts.w_out`); resume with the same `expert_backend`, and use `bhaskera-export` to get original HF names.

## Export, serving and RL weight sync

`bhaskera.serving` turns the live training model — plain, PEFT, FSDP2 or DDP — into exactly the tensors of its original HF checkpoint: FSDP shards gathered one tensor at a time, LoRA merged, fused experts split back per expert, transformers-5 load-time conversions reverted (with transformers' own `revert_weight_conversion`), original names and dtypes.

**Convert checkpoints to Hugging Face format**

Training checkpoints are sharded PyTorch DCP files. `bhaskera-export` turns them into standard Hugging Face model directories on CPU — no GPUs or process group needed:

```bash
bhaskera-export --config configs/your_run.yaml --checkpoint checkpoints/run/step_0004000 --out export/my-model
bhaskera-export --config configs/your_run.yaml --latest --out export/my-model     # newest checkpoint of the run
bhaskera-export --config configs/your_run.yaml --all    --out export/my-run       # every checkpoint -> export/my-run/step_XXXXXXX/
vllm serve export/my-model
```

| Option | Effect |
|---|---|
| `--checkpoint DIR` / `--latest` / `--all` | one checkpoint, the newest, or every complete one under `checkpoint.save_dir` (`--save-dir` overrides); partially written checkpoints are skipped / refused |
| `--lora merged` (default) | LoRA runs: a standalone model with the adapters merged into the base weights |
| `--lora adapter` | LoRA runs: only the PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`, tokenizer alongside) — load with `PeftModel.from_pretrained(base, dir)` or serve with vLLM's LoRA support |
| `--lora both` | both, as `<out>/merged` and `<out>/adapter` |
| `--dtype bfloat16\|float16\|float32` | cast the merged weights (default: the source checkpoint's dtypes) |

The merged model carries the original checkpoint's tensor names, shapes and dtypes (fused MoE experts split back, transformers-5 load-time conversions reverted) plus its config, tokenizer, chat template and remote code. Set `checkpoint.export_hf: true` to write it automatically at the end of training. An adapter-only export is refused when LoRA was placed on MoE experts that Bhaskera fused for training — use the merged export there.

**Sync weights into a running vLLM engine (RL building block)**

```python
from bhaskera.serving import iter_hf_weights, hf_weight_metadata, make_vllm_weight_source

# Only what training can change: LoRA-merged weights + trainable params.
for name, tensor in iter_hf_weights(model, only_changed=True):   # call on EVERY rank (FSDP gathers)
    ...  # rank 0 ships (name, tensor) to vLLM, e.g. model_runner.model.load_weights([(name, tensor)])

source = make_vllm_weight_source(model, only_changed=True)        # for vLLM's weight-transfer engines
```

What has been validated is listed in [BENCHMARKS.md § Correctness](BENCHMARKS.md#correctness-checks). The RL loop itself (rollout workers, rewards, policy-gradient objective) is the next phase and not part of this release. The trainer ↔ vLLM log-prob gap is the usual training / inference mismatch; correct for it with importance ratios in the RL objective. DoRA merging is not supported.

## Inference

`bhaskera-infer` and `bhaskera.inference.InferenceEngine` use **vLLM** when it is installed and a GPU is present, and fall back to plain **HF `generate()`** otherwise (CPU / MPS, no vLLM, or an architecture vLLM cannot build — the reason is logged). `inference.backend: vllm | hf` forces one.

```bash
bhaskera-infer --config configs/examples/inference.yaml --prompt "Explain attention."
bhaskera-infer --model ./export/my-model --prompt-file prompts.jsonl --tp 2 --output-file out.jsonl
bhaskera-infer --model Qwen/Qwen3-8B --backend hf --greedy --prompt "..."
```

```python
from bhaskera.inference import InferenceEngine
engine = InferenceEngine(cfg)                     # cfg.model + cfg.inference
for g in engine.generate(["Explain attention.", [{"role": "user", "content": "Hi"}]]):
    print(g.text, g.reasoning, g.completion_tokens, g.finish_reason)
```

- Prompts are rendered once with the tokenizer's chat template and passed as token ids to either backend, so switching backend never changes what the model sees.
- If the tokenizer defines a think-style tag pair, completions are split into `reasoning` and `text` (`--show-reasoning`), detected from the vocabulary.
- vLLM options live under `inference.vllm` (`tensor_parallel_size`, `gpu_memory_utilization`, `max_model_len`, `enable_prefix_caching`, `kv_cache_dtype`, `enforce_eager`) and `engine_kwargs` for anything else (e.g. `speculative_config`).

## Monitoring

- **Log line** (rank 0, every step): `loss lr grad_norm [aux] tok/s [pad] peak_mem`. `tok/s` counts real (non-padding) tokens summed over all GPUs; `pad` is the padded share of the batch.
- **Trackers**: `mlflow` (rank 0; default store `~/mlflow-runs` — a SQLite database plus artifacts, or `logging.mlflow_tracking_uri` for a server; run config, tags, metrics and the training log are recorded), `wandb` (rank 0), `ray` (Ray Dashboard / Prometheus, every rank); any combination. `bhaskera-dashboard` starts the MLflow UI on the same store, bound to `127.0.0.1` — open it through the `ssh -L` tunnel it prints (`--host 0.0.0.0` to expose it on purpose).
- **System metrics**: per-GPU utilisation, memory, power, temperature, PCIe / NVLink, throttle reasons; host CPU / memory / disk / network.
- **MoE**: expert load min / max / std and imbalance ratio.

## Scope and limits

What this release implements and validates, so you know which settings are safe to use. Anything outside this list is rejected when the config is loaded (`config.validate_config`), not silently replaced.

**Implemented and validated on GPUs** (8× H100, see [docs/RELEASE_VALIDATION.md](RELEASE_VALIDATION.md)):
- Sharding: FSDP2 `FULL_SHARD` (default), `SHARD_GRAD_OP`, `HYBRID_SHARD` / `HYBRID_SHARD_ZERO2` and CPU offload, and DDP; single node and a 2-node Ray cluster. HSDP is validated on one node (2 × 4 mesh); multi-node HSDP is implemented but not validated. See [FSDP variants](#fsdp-variants).
- Precision: BF16 compute with FP32 gradient reduction (default), or FP32. FP16 is **rejected**: it needs loss scaling, which Bhaskera does not implement.
- Training: full fine-tuning, LoRA, QLoRA (DDP only), SFT with packing, continual pre-training; checkpoint → resume (weights, optimizer, LR schedule, data position, epoch, per-rank RNG) → HF export → vLLM.
- MoE: grouped-GEMM experts (verified per block) and the model's own expert loop; under FSDP2 the latter needs `set_reduce_scatter_unused_params` (PyTorch 2.14 has it; older versions fail at start-up with an explanation).

**Loss.** Each optimizer step minimises the mean cross-entropy over every supervised target token of the step — all micro-batches on all ranks — so micro-batches and ranks with more targets weigh more, exactly as in one large batch. A final partial gradient-accumulation group at the end of an epoch is trained on (all ranks take the same number of micro-batches; surplus ones on a rank are dropped with a warning). A step with no supervised token on any rank is skipped.

**Data.** Every training row has at least one supervised target after truncation (others are dropped at tokenisation). Ray Train gives each worker an equal, disjoint share of each epoch; up to `world_size × batch_size − 1` rows per epoch are left out by the equal split and `drop_last`.

**Hybrid state-space / latent-MoE / MLA stacks** (Mamba-2 layers, latent MoE layers and MLA attention in one stack, released as remote code): LoRA SFT validated on GPU in this release — training, validation, checkpoints, HF export and reload — with `mamba-ssm` and `causal-conv1d` installed (their CUDA kernels are what make the Mamba layers trainable; build them against your torch with `-std=c++20`, as `setup.sh` does for flash-attn). Such models train unpacked. Serving needs a vLLM that knows the architecture.

**Not implemented:** tensor / pipeline / context parallelism, FP16 training.

### FSDP variants

`training.distributed.fsdp` picks how FSDP2 shards (measured trade-offs on 8× H100: [RELEASE_VALIDATION.md § FSDP2 variants](RELEASE_VALIDATION.md#gpu-validation--fsdp2-variants-2026-12-24--25)):

| Setting | What it does | Use it when |
|---|---|---|
| `sharding_strategy: FULL_SHARD` (default) | ZeRO-3: parameters re-sharded after forward, all-gathered again for backward | default — least memory without offload |
| `SHARD_GRAD_OP` | ZeRO-2: layers stay unsharded between forward and backward (one all-gather per layer per step) | memory to spare; measured 2–11 % faster at up to ~2× peak memory |
| `HYBRID_SHARD` / `HYBRID_SHARD_ZERO2` | 2-D mesh: shard within groups of `hybrid_shard_size` GPUs (default: one node), replicate across groups | multi-node jobs, so all-gathers stay inside a node; on one node it only adds communication |
| `cpu_offload: true` | sharded parameters, gradients and optimizer state in pinned host memory; the optimizer step runs on the CPU | a model does not fit otherwise — measured 52–63 % less GPU memory, 5–9× slower |
| `activation_checkpointing: false` | keep activations instead of recomputing them | memory to spare; measured 12–28 % faster |

All variants train the same model (per-step loss within bf16 noise of `FULL_SHARD`), and a checkpoint written under one resumes under another. `shard_experts_individually` is refused while the model's own expert loop is used: ranks routing to different experts would all-gather different units.

**Memory notes.** Padding-free packing with FlashAttention uses `O(tokens)` attention memory. Without FlashAttention (SDPA / eager), packed rows need a dense block-diagonal mask, `O(seq_len²)` per row — fine at 2k–4k tokens, prohibitive at 32k+. Use `attn_impl: flash_attention_2` for long context. Both paths are checked at start-up; models that mix tokens outside attention (state-space / Mamba or convolution layers) cannot keep packed documents apart and stop with `pack_sequences` — train them unpacked.

## Extending Bhaskera

| What | How |
|---|---|
| Dataset | `@register("name")` / `@register_raw("name")` in `data/datasets/` |
| Chat format | `@register_format("name")` |
| Validation metric | `@register_metric("name")` |
| Benchmark | `@register_benchmark("name")` |
| Optimizer | `@register_optimizer("name")` + `plugins.optimizers` in YAML |
| Logger | subclass `BaseLogger`, add to `utils/loggers/__init__.py` |
| Custom model loader | `@register_model("org/name")` |
| New MoE layout | extend `_EXPERT_LEAF_NAMES` (introspect) or the candidate sets in `models/moe_fused.py`; check the `Fused MoE plan …` log line |
| Legacy remote code | add the removed helper to `models/remote_compat.py` tables — generic, never per model |

Code examples for each: ARCHITECTURE §7.

## Tests

```bash
pytest src/bhaskera/tests src/bhaskera/inference/tests -q      # CPU only, tiny random models
```

| File | Covers |
|---|---|
| `test_data_pipeline.py` | SFT padding / truncation, conversations without answers, CPT chunking, first-fit-decreasing packing, cache invalidation |
| `test_moe_fused.py` | fused vs native forward / backward, state-dict export, router-logit capture on toy MoE layouts |
| `test_serving.py` | weight stream vs PEFT `merge_and_unload()`, export round-trip |
| `test_packing.py` | varlen flattening, document-start label masking, isolation probe accepts isolating and rejects leaky models |
| `test_transformers5.py` | stacked-expert introspection, checkpoint-name revert on a real transformers-5 OLMoE, LoRA leaves stacked experts alone, remote-code shims |
| `test_throughput.py` | throughput tracker: global / per-GPU tok/s, padding share, warm-up exclusion |
| `inference/tests` | HF fallback (batched == one-by-one greedy), prompt rendering, reasoning split, CLI |

Distributed paths (FSDP2, DDP, Ray, vLLM) are validated by running jobs — see BENCHMARKS.md.

## Dependencies and validated versions

Core: `torch>=2.4`, `transformers>=5.0,<6.0`, `ray[train,data,default]>=2.10`, `peft>=0.18`, `accelerate`, `datasets`, `safetensors`, `liger-kernel>=0.5`, `nvidia-ml-py`, `pyyaml`, `numpy`, `psutil`, `tqdm`, `packaging`.
Extras: `flash` (`flash-attn>=2.5`), `vllm` (`vllm>=0.24`; install first — it pins torch), `wandb`, `mlflow`, `dev` (`pytest`, `ruff`). QLoRA additionally needs `bitsandbytes`; Mamba / hybrid state-space models need `mamba-ssm` and `causal-conv1d` (`bash setup.sh --ssm`).

Grouped-GEMM experts need `torch>=2.8` (`torch._grouped_mm`) on sm90+ in bf16; elsewhere Bhaskera falls back to sorted per-expert matmuls automatically.

**Validated stack** (8× H100 80 GB SXM, one node): torch 2.14.0 + CUDA 13.0, transformers 5.22.2, vLLM 0.34.0, PEFT 0.22, Ray 2.60.1, flash-attn 2.8.3 (source build, sm90), liger-kernel 0.8.5, mamba-ssm 2.3.2.post1 + causal-conv1d 1.7.0 (source builds, sm90; hybrid-model runs), Python 3.12, NVIDIA driver 580.105.
