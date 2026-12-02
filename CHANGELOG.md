# Changelog

## [3.0.0] — 2026-12-01

Groundwork for the RL phase: fast MoE and long-context training, transformers 5, and a single environment shared by training, export and vLLM. Contains **breaking changes** (marked ⚠).

### Added
- **Grouped-GEMM MoE experts** (`models/moe_fused.py`) for per-expert `ModuleList` blocks, verified per block against the model's own forward; inferred routing rules include scaling factors applied by the router or the block, and DeepSeek-style tuple routers.
- **fp32 units under FSDP2** for small modules the checkpoint keeps in fp32 (typically routers from `_keep_in_fp32_modules`) — found by dtype, never by name, so training routes with the same weights vLLM uses on any model that does this.
- **Fused linear + cross-entropy head** (`models/fused_ce.py`, `model.fused_linear_ce`, default on) — no `[B, T, vocab]` logits; any causal LM.
- **Padding-free, document-isolated packing** (`trainer/packing.py`): packed rows train as flash-attention varlen with `cu_seqlens`, with a startup gradient test that the model really isolates documents (three calling conventions, including routing remote code's own `flash_attn_func`). Document-start labels are masked.
- **Serving / RL weight path** (`bhaskera.serving`): HF-named weight stream from FSDP2 / DDP / PEFT models (LoRA merged, experts un-fused, transformers-5 conversions reverted), `only_changed` sync, vLLM `WeightSource` adapter, `checkpoint.export_hf`.
- **`bhaskera-export`**: convert training checkpoints to Hugging Face format on CPU — one (`--checkpoint`), the newest (`--latest`) or every one (`--all`); for LoRA runs a merged model, the PEFT adapter, or both (`--lora merged|adapter|both`). End-to-end CPU test in `tests/test_export.py`.
- **Inference rewrite** (`bhaskera.inference`): vLLM backend with a plain HF `generate()` fallback; identical prompt rendering on both; generic reasoning / answer split; `bhaskera-infer` CLI with JSONL input / output.
- **transformers-4 remote code on transformers 5** (`models/remote_compat.py`): generic tables for removed helpers and registry entries, legacy class flags, non-persistent buffers.
- **Throughput accounting** (`utils/throughput.py`): `tok/s` counts real (non-padding) tokens summed over all ranks; new `tokens_per_sec_per_gpu` and `padding_pct` metrics.
- `peak_mem` and `pad` in the step log line.
- **Optimizer plugins**: `muon` (hybrid Muon + AdamW, FSDP2- and MoE-aware; matrix update checked against `torch.optim.Muon`), `ademamix` (AdEMAMix) and `adan` (Adan), each unit-tested against the published update rule; every native `torch.optim` optimizer usable by name is covered by a test.
- **Configs**: minimal per-task examples in `configs/examples/` (only non-default keys), `configs/reference.yaml` with every key and its default (a test keeps it equal to the code), sample data for every local format in `examples/data/`; earlier configs moved to `configs/legacy/`.
- **Repository**: Apache-2.0 `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md` (private vulnerability reporting), `CITATION.cff`, GitHub Actions CPU tests (Python 3.11 / 3.12) with a README badge, Dependabot for workflow actions, a pre-commit config, issue and PR templates, README banner, animated illustrations and a social-preview image (`docs/assets/`).
- Docs: `docs/GUIDE.md`, `docs/BENCHMARKS.md`, benchmark configs under `configs/benchmarks/`; README benchmark charts (light / dark SVG rendered from `docs/assets/benchmarks.json` by `make_charts.py`) and illustrations in the banner's palette (`make_illustrations.py`).
- `configs/examples/lora_hyperparameters.yaml`: every LoRA and optimizer hyperparameter (rank, alpha, dropout, explicit target modules, `modules_to_save`, betas) set and annotated.
- Benchmarks for full fine-tuning and continual pre-training with grouped-GEMM experts (Param2, Sarvam), Qwen3-30B-A3B, and Liger Kernel on vs. off.
- Tests: `test_moe_fused.py`, `test_serving.py`, `test_packing.py`, `test_transformers5.py`, `test_throughput.py`, rewritten `inference/tests`.

### Changed
- ⚠ **transformers ≥ 5.0** (was < 5), **PEFT ≥ 0.18**. Stacked-expert models use transformers' `grouped_mm` experts; LoRA targets exact non-expert paths so experts are never wrapped.
- ⚠ **`InferenceConfig`** — new schema (`backend`, sampling, `chat_template`, `system_prompt`, `vllm:` block). `inference.turboquant` and `inference.speculative` are gone (use `inference.vllm.kv_cache_dtype` / `engine_kwargs.speculative_config`).
- ⚠ **Logged metrics are not comparable with earlier runs:**
  - `loss` is pure cross-entropy; the MoE aux loss is added exactly once (`moe.aux_loss_weight`);
  - `grad_norm` was under-reported under FSDP2 on torch ≤ 2.9 (a partial DTensor norm, ~√world_size too small; clipping itself was correct);
  - `tok/s` now counts real tokens only, summed over ranks (previously padding was included and rank 0's count was multiplied by the world size);
  - MFU is no longer reported (it depended on a FLOP-counting convention and an assumed GPU peak; earlier values counted recompute and used an A100 peak by default).
- `monitoring.metrics.peak_tflops_per_gpu` is removed (ignored if present).
- Auto LoRA targets exclude MoE experts unless `lora.include_experts: true`; router freezing only touches structurally detected routers.
- `attn_implementation` is also set on the model config, so legacy remote code honours FlashAttention 2 instead of silently using SDPA.
- `setup.sh`: Python 3.12, vLLM installed first (shared torch), flash-attn source build with `-std=c++20` for the local GPU architecture when no wheel matches; new flags `--cpu`, `--no-vllm`, `--no-flash-attn`, `--venv`, `--cuda`, `--dev`, `--help`; CUDA → PyTorch wheel mapping extended to cu126 / cu128 / cu130; prints next steps for single machine, multi-machine Ray and SLURM.
- Installation docs cover workstations, cloud VMs and multi-machine Ray clusters without SLURM (`docs/GUIDE.md`).
- The version recorded in tokenisation-cache metadata now comes from the installed package (it was hard-coded and stale).
- `bhaskera-activate.sh` (machine-specific, generated by `setup.sh`) is no longer tracked.
- `ARCHITECTURE.md` and `CODE_FLOW.md` moved to `docs/`; `requirements.txt` removed (`pyproject.toml` is the single source of dependencies).
- `fsdp.sharding_strategy: HYBRID_SHARD` and `fsdp.cpu_offload` now warn that they are not implemented (they were silently ignored).

- `scripts/submit.sh` is site-neutral: no hard-coded partition or node / GPU counts (GPUs per node read from the allocation), any `#SBATCH` value overridable from `sbatch`, the venv found from `bhaskera-activate.sh`, `$BHASKERA_VENV` or `./.venv`, AWS EFA support via the aws-ofi-nccl plugin.
- `setup.sh` no longer assumes a site-specific Spack location (`SPACK_ROOT` / `BHASKERA_SPACK_SETUP` instead); it picks a CUDA toolkit matching torch's CUDA major version for flash-attn and caches built wheels (`~/.cache/bhaskera/wheels`).
- Example configs use repository-relative paths (`data/raw`, `data/cache`, `checkpoints`) instead of absolute paths from the authors' machines.

- Relative paths in a config (data, cache, checkpoints, a local model directory) are resolved against the directory the command runs from; previously Ray Train workers resolved them against their own run directory.
- `data.cache_dir` defaults to `~/.cache/bhaskera/tokenized`, so `bhaskera-tokenize` works without extra settings.
- Ray on shared machines (`launcher/ray_utils.py`, used by `bhaskera-train`, `bhaskera-tokenize` and `bhaskera-diag`): without `RAY_ADDRESS` each command starts a private Ray instance; it never attaches to, stops or kills Ray processes it did not start, picks a free port when the configured dashboard / metrics port is taken, and points Ray Train's helper processes at its own instance. Joining a cluster via `RAY_ADDRESS` handles Ray's token authentication automatically. Previously `bhaskera-train` ran `ray stop --force` (killing every Ray process the user had on the machine) and `bhaskera-tokenize` / `bhaskera-diag` could attach to another user's cluster. Tested in `tests/test_ray_isolation.py`.
- ⚠ `model.use_liger_kernel` defaults to `auto`: Liger Kernel is applied only where Bhaskera's fused linear-CE head cannot be used (e.g. soft-capped logits) and a GPU is present. Measured on H100: −6 to −16% throughput on Llama-3.1-8B / Qwen3-8B / Qwen3-30B-A3B with Liger on top of the fused head, +23% and 42.5 → 15.2 GiB on Gemma-2-9B. `true` / `false` still force it. Previously it defaulted to on, and a CPU-only build crashed in Liger's Triton kernels.
- `moe.freeze_router` now does what it says for full fine-tuning (it was parsed but ignored); its default is `false`, matching the previous actual behaviour. LoRA runs keep using `lora.freeze_router` (default on).
- `bhaskera-dashboard stop` only signals a process that is the user's own MLflow UI (a stale PID file can no longer target an unrelated process).

### Removed
- ⚠ TurboQuant / static KV caches, the vLLM TurboQuant patch, the custom speculative decoder, model-specific Param2 inference helpers (`inference/{kv_cache,lloyd_max,param2,sampling,speculative,vllm_turboquant}.py`) and their configs — vLLM provides these natively.

### Fixed
- **FSDP2 + MoE experts that run as the model's own loop** (`moe.expert_backend: native`, or blocks the fused path could not verify): each rank only has gradients for the experts its tokens reached, and FSDP2 by default reduce-scatters only parameters with a gradient. Ranks then issued collectives of different sizes; they misaligned, later all-gathers returned weights mixed from different ranks, and runs crashed (`CheckpointError: different number of tensors saved` under activation checkpointing) or hung. Measured on Sarvam-30B (128 experts): recomputed layers read weights assembled from 5 of 8 ranks' shards. `wrap_fsdp2` now enables `set_reduce_scatter_unused_params` whenever per-expert loops remain (the FSDP2 counterpart of DDP's forced `find_unused_parameters`). Fused experts were not affected: every expert weight gets a gradient on every rank.
- **Checkpoint resume silently restarted from step 0.** The training loop passed the newest checkpoint directory to a function that expects the *parent* save directory, found no `step_*` folders inside it and started fresh (seen in logs as `Resuming from …/step_N` followed by `No valid checkpoints found`). Resume now loads the newest checkpoint with a `.complete` sentinel — weights, optimizer state and data cursor; covered by `tests/test_checkpoint_resume.py` and a train → resume run per architecture.
- **The learning-rate schedule restarted on resume** — warm-up and cosine began again from step 0 (the chained `LinearLR` → `CosineAnnealingLR` was never advanced, and restoring the optimizer overwrote its running value). The schedule is now a closed-form function of the step and is positioned at the resumed step; uninterrupted runs get exactly the same learning rates as before.
- ⚠ `checkpoint.keep_last_n` keeps the **newest** N complete checkpoints. It used to keep the N lowest-loss ones (by a noisy training-window average), which could delete the newest checkpoint so that a resume went back in time; a second, step-based pruning with a fixed N = 3 also ran.
- `training.optimizer.kwargs` (betas, eps, weight decay, …) were ignored by the default fused-AdamW backend; they are now applied (betas default to 0.9 / 0.95 as before).
- `bhaskera-export` failed for Gemma-2 on a CPU-only machine: it switched attention to SDPA, which Gemma-2 does not support. It now uses eager attention (weights are unaffected); the HF inference fallback lets transformers choose (SDPA where supported, else eager).
- Tokenising two different local corpora with otherwise identical settings reused the first corpus's cache. The raw files read (name and size) are now recorded in the cache metadata and a mismatch gets its own cache directory.
- `evaluation.offload_optimizer` set in YAML was ignored (the parser always kept the default). A test now checks that every config field is read from YAML.
- Starting the private Ray instance retries when several jobs start at once on a busy machine.
- **MLflow 3** (`mlflow>=3.0`, tested with 3.18): the default store is now a SQLite database in `~/mlflow-runs` (`mlflow.db` + `artifacts/`) — MLflow 3 refuses the old file store, so `tracker: mlflow` silently recorded nothing on a fresh install. Run config and tags were also never recorded (`mlflow.log_param` / `set_tag` take no `run_id` in MLflow 3 and the error was swallowed); they are now written in batches through the MLflow client. Artifacts go to the store, not `./mlruns` of the launch directory. An explicitly configured `file://` store keeps working; `bhaskera-dashboard` serves the same store and points old file stores at `mlflow migrate-filestore`.
- `bhaskera-dashboard` binds `127.0.0.1` by default (it was `0.0.0.0`, exposing experiment data to the network); `--host` opts in to other interfaces. The documented `ssh -L` tunnel works unchanged.
- A run whose data share per GPU is smaller than `batch_size x grad_accum` used to finish silently without training; it now warns with the cause and the fix.
- Hub datasets (`ultrachat`, `openassistant`, `redpajama`) downloaded the raw dataset even when a tokenised cache was configured; with `tokenized_path` set they now never touch the Hub (offline clusters work).
- `scripts/submit.sh`: InfiniBand detection never matched (it grepped file names, not port states); on IB it restricted NCCL to the first HCA (a fraction of the bandwidth on multi-rail nodes); `TORCH_NCCL_BLOCKING_WAIT=1` (a debugging option that syncs the host on every collective) was on by default; `NCCL_TIMEOUT` / `TORCH_DISTRIBUTED_TIMEOUT` were exported but read by nothing.
- MoE models crashing on ranks ≠ 0 (Qwen1.5-MoE, OLMoE) under FSDP2.
- Remote-code Sarvam / Param2 running SDPA despite `attn_impl: flash_attention_2`.
- Param2 NaN logits on transformers 5 (uninitialised RoPE buffers).
- Packed SFT training across document boundaries (attention and first-token labels).
- Truncated packed conversations with no remaining answer tokens are dropped.
- `data/formats/builtins.py` defined the ChatML helpers twice; the stale second copy shadowed the single-pass template-less fallback (commit `7e1f3c8`). The duplicate is removed and a regression test added.
