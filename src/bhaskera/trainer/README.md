# `bhaskera.trainer`

The training loop and what it directly needs. No Ray / SLURM / process-group setup here (that is `launcher/`): `train()` receives an FSDP2- or DDP-wrapped model and a Ray Data shard.

```
trainer/
├── loop.py               # train(), _run_epoch
├── packing.py            # padding-free varlen packing + document-isolation probe
├── moe.py                # router-logit capture (hooks), load-balancing loss, expert-utilisation metrics
├── optim.py              # optimizer factory (default AdamW / any torch.optim class / plugin) + warmup→cosine
├── optimizer_registry.py # @register_optimizer
├── precision.py          # autocast dtype for the DDP path
├── eval_lifecycle.py     # pause training for evaluation: free memory, offload optimizer, resume data position
├── stop.py               # graceful stop: SIGTERM / SIGUSR1 / STOP file → checkpoint at a step boundary, exit 75
└── checkpointing.py      # save_and_prune / maybe_resume (DCP, see distributed/)
```

## `train()`

```python
from bhaskera.trainer import train
train(model=..., dataset=..., val_dataset=None, cfg=cfg, profile=profile,
      rank=rank, local_rank=local_rank, tracker=tracker, world_size=world_size,
      ray_dataset_shard=shard)
```

1. Build optimizer + scheduler; resume from the latest complete checkpoint (`checkpoint.enabled`), including the dataset cursor.
2. Build the throughput tracker (real-token tok/s summed over ranks; see `utils/README.md`).
3. Resolve the packed-sequence mode once (below).
4. Epoch loop → `_run_epoch` until `training.max_steps`.

## One optimizer step (`_run_epoch`)

- **Micro-batches** (`gradient_accumulation_steps`): gradient sync is disabled on all but the last (`set_requires_gradient_sync` for FSDP2, `require_backward_grad_sync` for DDP).
- **Packed rows** are flattened to one varlen row with `cu_seqlens` (see *Packing*).
- **Loss**: with the fused CE head the model is called with `labels=None` and returns the scalar CE; otherwise HF's loss. The logged `loss` is pure cross-entropy.
- **MoE aux loss**: router logits captured by forward hooks on the detected routers (no `output_router_logits`, which makes many models compute their own aux loss). Switch-style load-balancing loss, added once with `moe.aux_loss_weight`.
- **First step**: trainable tensors that received no gradient on any rank are reported once (`_report_params_without_grad`, collective) — typically remote code that reads a Linear's `.weight` directly (LoRA there is bypassed) or an inference-only head.
- **Gradient clipping**: `clip_grad_norm_` (FSDP2 DTensor norm reduced with `full_tensor()` before logging — torch ≤ 2.9 returns it still partial). Non-finite norm → step skipped and logged.
- **Logging** (rank 0): `loss lr grad_norm [aux] tok/s [pad] peak_mem`, plus tracker metrics, system stats and expert utilisation at their cadences.
- **Checkpoint / validation / benchmarks** triggers are evaluated together so a due checkpoint folds into an evaluation pause.

## `packing.py` — long-context packing

`data.pack_sequences: true` packs conversations into `seq_len` bins with per-document `position_ids` and `seq_idx`. At train time:

- `flatten_packed_batch` → `[1, N]` row, `cu_seqlens` (int32), `max_seqlen`; padding dropped; each document's first label masked (`mask_document_starts`) so no document is trained to predict the next one.
- `verify_packed_attention(model, device)` runs once: in a packed row `[doc1 | doc2]`, `∂ loss(doc2) / ∂ embeddings(doc1)` must be **exactly zero**. It tries three calling conventions and keeps the first that isolates:
  1. `kwargs` — `cu_seq_lens_q/k`, `max_length_q/k` forwarded to transformers' flash-attention path;
  2. `position_ids` — transformers infers documents from position resets;
  3. `kernel` — `install_kernel_varlen` routes the model's own flash-attention entry points (module-level `flash_attn_func`, `_flash_attention_forward`, `ALL_ATTENTION_FUNCTIONS["flash_attention_2"]`) to `flash_attn_varlen_func` inside `varlen_context`, held through forward and backward (activation-checkpoint recompute included).
- If none isolates, the run stops with an explanation. Non-flash attention (SDPA / eager) uses an explicit 4-D block mask (O(S²) memory).

## `moe.py`

- `RouterLogitsCollector` — hooks on `profile.router_module_names`.
- `extract_aux_loss` — model-provided `aux_loss` attributes first, else the load-balancing loss from captured logits (`[T, E]` full logits, `[T, k]` top-k scores, or tuples, classified by shape against the profile).
- `compute_expert_utilization` — `expert/load_max|min|std`, `expert/imbalance_ratio`.

## `optim.py`

- `training.optimizer.backend: default` — AdamW, `betas=(0.9, 0.95)`, fused on CUDA, weight decay only on ≥ 2-D tensors.
- `backend: torch` — any `torch.optim` class by `class_name` with `kwargs`.
- `backend: plugin` — a `@register_optimizer` plugin listed in `plugins.optimizers` (built-in: `muon`, `ademamix`, `adan`, `lion`; `galore` is experimental). See `configs/README.md#optimizers`.
- Scheduler: linear warmup from 1e-3× over `warmup_steps`, then cosine to `max_steps`.

## `eval_lifecycle.py`

`pause_for_evaluation()` frees training-only allocations (iterator, prefetch, optionally optimizer state to CPU — `evaluation.offload_optimizer`), runs validation / benchmarks on the same wrapped model, restores state and resumes the data stream at the same position. The rebuilt iterator must replay the training iterator exactly (same shuffle seed, buffer, `drop_last`), so both are built from one function, `train_iter_kwargs(cfg, rank, device)`; any difference would drain *other* rows and silently repeat / drop data for the rest of the epoch.

## `stop.py` — graceful stop

A stop request — `SIGTERM` / `SIGUSR1` (SLURM sends `USR1` 10 min before the time limit via `scripts/submit.sh`) or a file named `STOP` in `checkpoint.save_dir` — is acted on at the next step boundary by **all ranks together**: `stop_requested()` all-reduces (MAX) the flag every step. The loop then writes a checkpoint, renames `STOP` to `STOP.consumed-step<N>`, writes a `STOPPED` marker and returns; `bhaskera-train` exits with code **75** (`EXIT_STOPPED`, "temporary failure") so a scheduler can requeue. The next run resumes from that checkpoint and reproduces the uninterrupted run (`tests/test_graceful_stop.py`).
