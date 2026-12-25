"""
bhaskera.trainer.loop
=====================
Pure training loop with pluggable evaluation and throughput clock protection.

Changes vs previous version
----------------------------
1. Integrated EvaluationLifecycle for production-grade GPU memory reclamation
   before evaluation. The old inline evaluator.run_validation() / run_benchmarks()
   calls are replaced by a lifecycle context manager that:
     - zeros gradients and destroys the Ray Data iterator before eval
     - offloads optimizer state to CPU (configurable via cfg.evaluation.offload_optimizer)
     - runs evaluation inside torch.inference_mode()
     - restores optimizer from CPU and rebuilds the iterator after eval
     - resumes from exactly the same sample position

2. DatasetCursor tracks samples_consumed / tokens_consumed per epoch so the
   iterator can be fast-forwarded after a checkpoint resume via dataset.skip(n).

3. maybe_resume now returns (step, meta_dict); the meta_dict carries
   eval_lifecycle/* keys that reconstruct the cursor.

4. save_and_prune now receives cursor_meta so the cursor is embedded in
   meta.json at every checkpoint.

5. Non-finite grad_norm skip now resets the throughput clock so the skipped
   step's wall-time does not inflate the next valid step's dt.

6. ray_dataset_shard param added to train() and _run_epoch() so the lifecycle
   can rebuild the Ray Data iterator independently of the epoch-level dataset arg.
"""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.introspect import ModelProfile
from bhaskera.utils import ThroughputTracker
from bhaskera.utils.system_stats import system_stats, cuda_memory_stats
from .checkpointing import maybe_resume, save_and_prune
from .stop import (
    clear_stopped_marker,
    install_signal_handlers,
    mark_stopped,
    reset_stop_signal,
    stop_requested,
)

# Set when the loop stopped early on request (trainer/stop.py); train() then
# skips the end-of-training export and returns.
_STOP_STATE = {"stopped": False}
_GRAD_COVERAGE = {"checked": False}


def _report_params_without_grad(model, profile, rank: int, device=None) -> list[str]:
    """
    After the first backward, name the trainable tensors that received no
    gradient on any rank, and warn. Collective: call on every rank.

    A trainable tensor without a gradient is never updated. The usual causes
    are structural, so they persist for the whole run: remote code that reads
    a Linear's ``.weight`` directly instead of calling it (LoRA on that Linear
    is bypassed), or a head used only at inference (e.g. multi-token
    prediction). Per-expert MoE weights are left out — an expert that gets no
    tokens in one step is not dead.
    """
    expert_params = {id(p) for m in (getattr(profile, "expert_modules", None) or [])
                     for p in m.parameters()}
    named = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad and id(p) not in expert_params]
    if not named:
        return []
    # The training device, not a parameter's: under FSDP CPU offload the
    # parameters live in host memory, but the collective runs over NCCL.
    has = torch.tensor([p.grad is not None for _, p in named], dtype=torch.float32,
                       device=device if device is not None else next(iter(model.parameters())).device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(has, op=dist.ReduceOp.MAX)
    dead = [n for (n, _), h in zip(named, has.tolist()) if h == 0]
    if dead and rank == 0:
        import re as _re
        from collections import Counter
        groups = Counter(_re.sub(r"\.\d+\.", ".N.", n) for n in dead)
        dead_numel = sum(p.numel() for n, p in named if n in set(dead))
        total = sum(p.numel() for _, p in named)
        listing = "\n".join(f"  {c:4d} × {g}" for g, c in groups.most_common(20))
        logger.warning(
            f"{len(dead)} of {len(named)} trainable tensors ({dead_numel / max(total, 1):.1%} of "
            f"trainable parameters) received no gradient in the first step and will not be "
            f"trained:\n{listing}\nTypical causes: the model's code reads these modules' weights "
            f"directly instead of calling them (LoRA there is bypassed — exclude them via "
            f"lora.target_modules), or they belong to a part of the model the training forward "
            f"does not run (e.g. an inference-only head).")
    return dead
from .eval_lifecycle import (
    DatasetCursor,
    EvaluationLifecycle,
    TrainingPipelineState,
    cursor_from_checkpoint_metadata,
    cursor_to_checkpoint_metadata,
    _skip_torch_batches,
    train_iter_kwargs,
)
from .moe import (
    RouterLogitsCollector,
    compute_expert_utilization,
    extract_aux_loss,
    router_z_loss,
)
from .optim import build_optimizer, build_scheduler
from .precision import resolve_autocast_dtype
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FSDP2 + DDP gradient-sync helper
# ---------------------------------------------------------------------------

def _causal_lm_ce(logits: torch.Tensor, labels: torch.Tensor,
                  reduction: str = "mean") -> torch.Tensor:
    """Next-token CE over non-ignored labels (same shift as HF ForCausalLMLoss)."""
    shift_logits = logits[..., :-1, :].reshape(-1, logits.shape[-1]).float()
    shift_labels = labels[..., 1:].reshape(-1).to(shift_logits.device)
    return torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100,
                                             reduction=reduction)


# Models whose forward rejected num_items_in_batch (remote code): use logits.
_MODEL_LOSS_TAKES_NUM_ITEMS: dict = {}


def _dist_on() -> bool:
    return (torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1)


def _agree_min(n: int, device: torch.device) -> int:
    """The smallest ``n`` over all ranks (every rank must take the same number of micro-steps)."""
    if not _dist_on():
        return n
    t = torch.tensor([n], device=device, dtype=torch.long)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
    return int(t.item())


def _all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if _dist_on():
        t = t.clone()
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return t


def _prepare_micro_batch(batch: dict, cfg, packed_mode, autocast_dtype) -> dict:
    """
    Model inputs and the exact labels the loss will see for one micro-batch.

    Packed rows are flattened for varlen attention (or given a 4-D
    block-diagonal mask on SDPA / eager); both rewrite the labels, so the
    step's target-token count must be taken from this result.
    """
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    position_ids = batch.get("position_ids")
    seq_idx = batch.get("seq_idx")
    token_mask = attention_mask          # 2-D; survives the packed 4-D rebuild below
    varlen_kw: dict = {}
    kernel = None
    is_packed = seq_idx is not None and getattr(cfg.data, "pack_sequences", False)
    if is_packed and packed_mode in ("kwargs", "position_ids", "kernel"):
        from bhaskera.trainer.packing import flatten_packed_batch, varlen_kwargs
        input_ids, labels, position_ids, cu, max_len = flatten_packed_batch(
            input_ids, labels, position_ids, seq_idx)
        attention_mask = None
        token_mask = torch.ones_like(input_ids)
        if packed_mode == "kwargs":
            varlen_kw = varlen_kwargs(cu, max_len)
        elif packed_mode == "kernel":
            kernel = (cu, max_len, input_ids.shape[1])
    elif is_packed:
        # Non-flash attention (SDPA/eager): an explicit 4-D block-diagonal
        # mask isolates documents whatever the modeling code does
        # internally. O(seq_len^2) memory — varlen is the long-context path.
        from bhaskera.trainer.packing import build_4d_attention_mask, mask_document_starts
        attention_mask = build_4d_attention_mask(seq_idx, autocast_dtype)
        labels = mask_document_starts(labels, seq_idx, position_ids)
    return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                position_ids=position_ids, token_mask=token_mask, varlen_kw=varlen_kw,
                kernel=kernel)


def _set_grad_sync(model: torch.nn.Module, enabled: bool) -> None:
    """
    Toggle gradient all-reduce for the wrapped model.
    Dispatches by wrapper type: FSDP2 → set_requires_gradient_sync(model, enabled)
    DDP → model.require_backward_grad_sync = enabled
    """
    # ── FSDP2 path ──────────────────────────────────────────────────
    try:
        from torch.distributed._composable.fsdp import (
            FSDPModule,
            set_requires_gradient_sync,
        )
        if isinstance(model, FSDPModule) or any(
            isinstance(m, FSDPModule) for m in model.modules()
        ):
            set_requires_gradient_sync(model, enabled)
            return
    except ImportError:
        # torch < 2.4 — FSDP2 unavailable, fall through to DDP / no-op.
        pass

    # ── DDP path ────────────────────────────────────────────────────
    if isinstance(model, DDP):
        if getattr(model, "_bhaskera_static_graph", False) or getattr(
            model, "static_graph", False
        ):
            return
        model.require_backward_grad_sync = enabled
        return

    # ── Non-distributed: nothing to do ──────────────────────────────


# ---------------------------------------------------------------------------
# Periodic checkpoint save (shared by the step-trigger and the eval-overlap
# path so there is exactly one save routine, called at most once per step)
# ---------------------------------------------------------------------------

def _save_periodic_checkpoint(
    *,
    model,
    optimizer,
    ckpt_cfg,
    rank: int,
    best_ckpts: list,
    step: int,
    epoch: int,
    samples_consumed: int,
    tokens_consumed: int,
    avg_loss: float,
) -> list:
    """
    Save + prune a step-interval checkpoint.

    Called from exactly one place in _run_epoch's per-step block, after
    validation/benchmarks (if any) have run and — on the lifecycle path —
    after torch.inference_mode() has exited. It must NOT be called from
    inside `with lifecycle.run(...):` (i.e. inside inference_mode()):
    DCP's cpu_offload state-dict path calls `.to(cpu_device)` on DTensor
    shards, which under inference_mode dispatches through
    `aten.to.dtype_layout` — an overload DTensor's sharding propagator has
    no rule for, and raises NotImplementedError.
    """
    cursor = DatasetCursor(
        samples_consumed=samples_consumed,
        tokens_consumed=tokens_consumed,
        global_step=step,
        epoch=epoch,
    )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return save_and_prune(
        model=model,
        optimizer=optimizer,
        step=step,
        avg_loss=avg_loss,
        ckpt_cfg=ckpt_cfg,
        rank=rank,
        best_ckpts=best_ckpts,
        cursor_meta=cursor_to_checkpoint_metadata(cursor),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def train(
    *,
    model: torch.nn.Module,
    dataset,
    val_dataset=None,
    cfg,
    profile: ModelProfile,
    rank: int,
    local_rank: int,
    tracker=None,
    world_size: int = 1,
    ray_dataset_shard=None,
) -> None:
    """
    Run the training loop.

    Args:
        ray_dataset_shard:  The raw Ray Dataset shard for this rank, obtained
                            via ray.train.get_dataset_shard("train") in worker.py.
                            Passed through to _run_epoch so the EvaluationLifecycle
                            can rebuild the iterator via dataset.skip(n) after eval.
                            If None (e.g. single-GPU debug without Ray), the old
                            in-line eval path is used as a fallback.
    """
    device = (torch.device(f"cuda:{local_rank}") if torch.cuda.is_available()
              else torch.device("cpu"))      # CPU: tests and debugging
    train_cfg = cfg.training
    ckpt_cfg = cfg.checkpoint

    if resolve_autocast_dtype(cfg, profile) == torch.float16:
        # model.dtype: auto on a checkpoint stored in fp16 lands here.
        raise ValueError("Training in float16 needs loss scaling, which Bhaskera does not "
                         "implement; set model.dtype: bfloat16 (or float32).")
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)

    # Instantiate the Evaluator Orchestrator. Imported here: bhaskera.evaluation
    # imports trainer.eval_lifecycle, so a module-level import is circular.
    from bhaskera.evaluation import Evaluator
    evaluator = Evaluator(cfg, model, profile, rank, world_size)

    model.train()

    # Graceful stop (trainer/stop.py): signals where possible, STOP file always.
    _STOP_STATE["stopped"] = False
    _GRAD_COVERAGE["checked"] = False
    reset_stop_signal()
    install_signal_handlers()
    clear_stopped_marker(ckpt_cfg.save_dir, rank)

    step = 0
    _resume_meta: dict = {}
    if ckpt_cfg.enabled:
        step, _resume_meta = maybe_resume(model, optimizer, ckpt_cfg.save_dir)
        model.train()
        if step:
            # Continue the learning-rate schedule at the resumed step.
            scheduler = build_scheduler(optimizer, train_cfg, start_step=step)

    # Restore dataset cursor from checkpoint so the iterator can be
    # fast-forwarded to the exact position the run was interrupted at.
    _resume_cursor = cursor_from_checkpoint_metadata(_resume_meta)
    _samples_consumed: int = _resume_cursor.samples_consumed
    _tokens_consumed: int  = _resume_cursor.tokens_consumed

    best_ckpts: list[tuple[float, str]] = []

    # ── Throughput tracker ──────────────────────────────────────────
    metrics_cfg = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    throughput_on = bool(getattr(metrics_cfg, "throughput", True)) if metrics_cfg else True
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    throughput = ThroughputTracker(
        world_size=max(1, int(world_size)),
        window=int(getattr(metrics_cfg, "throughput_window", 50)) if metrics_cfg else 50,
        warmup_steps=int(getattr(metrics_cfg, "throughput_warmup", 5)) if metrics_cfg else 5,
    ) if throughput_on else None

    if tracker:
        tracker.log({
            "model/total_params": float(total_params),
            "model/trainable_params": float(trainable_params),
            "model/world_size": float(world_size),
        }, step=0)

    # Resume in the epoch the checkpoint was taken in (its cursor), not at 0:
    # samples_consumed is a position *within* that epoch.
    start_epoch = int(_resume_cursor.epoch) if step else 0
    if start_epoch and rank == 0:
        logger.info(f"Resuming at epoch {start_epoch}, {_samples_consumed} samples into it")
    for epoch in range(start_epoch, train_cfg.num_epochs):
        step, best_ckpts, _samples_consumed, _tokens_consumed = _run_epoch(
            model=model,
            dataset=dataset,
            val_dataset=val_dataset,
            evaluator=evaluator,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            profile=profile,
            rank=rank,
            local_rank=local_rank,
            device=device,
            epoch=epoch,
            step=step,
            tracker=tracker,
            best_ckpts=best_ckpts,
            throughput=throughput,
            world_size=world_size,
            ray_dataset_shard=ray_dataset_shard,
            samples_consumed=_samples_consumed,
            tokens_consumed=_tokens_consumed,
        )
        # After each epoch the position resets to 0 (new epoch starts from
        # the beginning of the dataset). The cursor from a checkpoint only
        # applies to the first epoch after resume.
        _samples_consumed = 0
        _tokens_consumed  = 0
        if step >= train_cfg.max_steps or _STOP_STATE["stopped"]:
            break

    if _STOP_STATE["stopped"]:
        if tracker:
            tracker.finish()
        return

    if getattr(ckpt_cfg, "export_hf", False):
        # Collective (FSDP all-gathers): every rank calls, rank 0 writes.
        import os as _os

        from bhaskera.serving import export_hf
        out = ckpt_cfg.export_hf_dir or _os.path.join(ckpt_cfg.save_dir, "hf_final")
        export_hf(model, out, source=cfg.model.name)

    if tracker:
        tracker.finish()
    if rank == 0:
        if step == 0:
            logger.warning("Training finished without a single optimizer step — see the warnings above.")
        logger.info("Training complete.")


# ---------------------------------------------------------------------------
# Single epoch
# ---------------------------------------------------------------------------

def _resolve_packed_mode(model, cfg, device, profile=None) -> str:
    """Pick (and verify) how packed documents are kept apart in attention."""
    # What the model actually runs, not what was requested (they can differ).
    attn = str(getattr(getattr(model, "config", None), "_attn_implementation", None)
               or getattr(cfg.model, "attn_impl", "") or "").lower()
    if not attn.startswith("flash"):
        from bhaskera.trainer.packing import verify_mask4d_isolation
        if not verify_mask4d_isolation(model, device, resolve_autocast_dtype(cfg, profile)):
            raise RuntimeError(
                "data.pack_sequences: documents packed into one row are not isolated in this model "
                "even with a block-diagonal attention mask (the probe found a gradient from one "
                "document to the other). Models that mix tokens outside attention — state-space "
                "(Mamba) or convolution layers, linear attention — cannot be trained on packed rows. "
                "Set data.pack_sequences: false.")
        logger.info("Packing: attn_impl is not flash-attention — using the 4-D block-diagonal mask, "
                    "isolation verified (O(seq_len^2) memory; prefer flash_attention_2 for long context)")
        return "mask4d"
    from bhaskera.trainer.packing import verify_packed_attention
    mode = verify_packed_attention(model, device)
    if mode is None:
        raise RuntimeError(
            "data.pack_sequences with flash-attention: this model does not keep packed "
            "documents isolated under varlen attention (probe failed). Try model.attn_impl: sdpa "
            "(the 4-D block-mask path is verified the same way), or set data.pack_sequences: false "
            "— models with state-space / convolution layers cannot be packed at all.")
    logger.info(f"Packing: padding-free varlen flash-attention verified (mode={mode}); "
                "packed rows are flattened, no attention mask is built")
    return mode


def _run_epoch(
    *,
    model,
    dataset,
    val_dataset,
    evaluator,
    optimizer,
    scheduler,
    cfg,
    profile,
    rank,
    local_rank,
    device,
    epoch,
    step,
    tracker,
    best_ckpts,
    throughput: Optional[ThroughputTracker],
    world_size: int,
    ray_dataset_shard=None,
    samples_consumed: int = 0,
    tokens_consumed: int = 0,
):
    train_cfg = cfg.training
    ckpt_cfg = cfg.checkpoint
    grad_accum = train_cfg.grad_accum
    strategy = cfg.training.distributed.strategy.lower()

    autocast_dtype = resolve_autocast_dtype(cfg, profile)
    use_autocast = (strategy == "ddp" and device.type == "cuda")

    moe_cfg = getattr(cfg, "moe", None)
    aux_loss_weight = getattr(moe_cfg, "aux_loss_weight", 0.01) if moe_cfg else 0.01
    z_loss_weight = float(getattr(moe_cfg, "router_z_loss_weight", 0.0)) if moe_cfg else 0.0
    log_expert_util = (
        profile.is_moe
        and moe_cfg is not None
        and getattr(moe_cfg, "log_expert_utilization", True)
    )
    expert_log_every = getattr(moe_cfg, "log_every_n_steps", 10) if moe_cfg else 10
    want_aux = bool(profile.is_moe and (profile.has_aux_loss or z_loss_weight > 0))
    # One collector per model (hooks must not be re-registered each epoch).
    router_collector = getattr(model, "_bhaskera_router_collector", None)
    if router_collector is None and want_aux and profile.router_module_names:
        router_collector = RouterLogitsCollector(model, profile)
        if router_collector.num_routers == 0:
            router_collector = None
        else:
            model._bhaskera_router_collector = router_collector
            logger.info(f"MoE: capturing router logits from {router_collector.num_routers} "
                        "router modules via hooks (output_router_logits not requested)")

    # Packed batches: padding-free varlen attention when the model verifiably
    # honours it (flash-attention), else the O(S^2) 4-D block mask (SDPA).
    packed_mode = None
    if getattr(cfg.data, "pack_sequences", False):
        packed_mode = getattr(model, "_bhaskera_packed_mode", None)
        if packed_mode is None:
            packed_mode = _resolve_packed_mode(model, cfg, device, profile)
            model._bhaskera_packed_mode = packed_mode

    metrics_cfg = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    sys_every = int(getattr(metrics_cfg, "system_every_n_steps", 10)) if metrics_cfg else 10
    cuda_every = int(getattr(metrics_cfg, "cuda_every_n_steps", 10)) if metrics_cfg else 10
    sys_on = bool(getattr(metrics_cfg, "enabled", True)) if metrics_cfg else True

    # ── Data loader ─────────────────────────────────────────────────
    # On checkpoint resume, fast-forward the iterator past already-consumed
    # samples using dataset.skip(n). This is O(num_parquet_files), not
    # O(samples_consumed), so it is cheap even for large positions.
    _loader_kwargs = train_iter_kwargs(cfg, rank, device)

    if samples_consumed > 0 and ray_dataset_shard is not None:
        if rank == 0:
            logger.info(
                f"[loop] Checkpoint resume: skipping {samples_consumed} "
                f"already-consumed samples (manual drain — DataIterator has no .skip())"
            )
        loader = None
        loader_iter = _skip_torch_batches(ray_dataset_shard, samples_consumed, **_loader_kwargs)
    else:
        loader = dataset.iter_torch_batches(**_loader_kwargs)
        loader_iter = None  # set below via iter(loader), unchanged from current flow

    epoch_loss = 0.0
    epoch_aux_loss = 0.0
    epoch_steps = 0

    loss_ema: Optional[float] = None
    loss_ema_alpha = 0.05

    # Running position counters for this epoch.
    # Initialised from the checkpoint cursor (non-zero only on resume).
    _step_samples_consumed: int = samples_consumed
    _step_tokens_consumed: int  = tokens_consumed

    # Pre-declare window accumulators so they exist if the while loop
    # body never executes (e.g. dataset is empty on this rank).
    window_hardware_tokens = 0
    window_tokens = 0
    window_samples = 0

    optimizer.zero_grad(set_to_none=True)

    if throughput is not None:
        throughput.reset_step_clock()

    if loader_iter is None:
        loader_iter = iter(loader)
    _epoch_exhausted = False
    _nonfinite_in_a_row = 0
    max_skips = int(getattr(train_cfg, "max_grad_skip_steps", 100))
    while step < train_cfg.max_steps and not _epoch_exhausted:
        # Reset window accumulators at the start of each optimizer step.
        window_hardware_tokens = 0
        window_tokens = 0
        window_samples = 0

        # ── Collect this optimizer step's micro-batches ──────────────
        # Pulled up front so the step can be normalised by its true number
        # of target tokens, and so a partial final group (the loader runs
        # out inside the group) is trained on instead of discarded. Every
        # rank uses the same micro-batch count (MIN over ranks), keeping
        # collectives and optimizer steps in lock-step.
        group: list = []
        for _ in range(grad_accum):
            try:
                group.append(next(loader_iter))
            except StopIteration:
                break
        n_micro = _agree_min(len(group), device)
        if n_micro < len(group):
            logger.warning(f"[rank {rank}] end of epoch: dropping {len(group) - n_micro} "
                           "micro-batch(es) so every rank takes the same number")
        group = group[:n_micro]
        _epoch_exhausted = n_micro < grad_accum
        if n_micro == 0:
            break

        prepared = [_prepare_micro_batch(b, cfg, packed_mode, autocast_dtype) for b in group]

        # ── Token-level normalisation over the whole step ────────────
        # The step's loss is the mean cross-entropy over every supervised
        # target token of every micro-batch on every rank. Each micro-batch
        # back-propagates its *summed* CE x world_size / N_global; DDP and
        # FSDP average gradients over ranks (÷ world_size), so the step's
        # gradient is exactly that of the global token mean. (Averaging
        # per-micro-batch means instead over-weights short micro-batches
        # and ranks.) Targets are counted as the loss counts them: shifted
        # labels that are not -100, after packing transforms.
        local_targets = torch.stack(
            [(p["labels"][..., 1:] != -100).sum() for p in prepared]).sum().to(device)
        n_targets = int(_all_reduce_sum(local_targets.float()).item())
        if n_targets == 0:
            logger.warning(f"[epoch {epoch}][step {step}] no supervised target tokens in this "
                           "step on any rank — skipping it (no optimizer update)")
            optimizer.zero_grad(set_to_none=True)
            if throughput is not None:
                throughput.reset_step_clock()
            continue
        loss_scale = float(max(1, world_size)) / n_targets
        micro_loss_sums: list[torch.Tensor] = []
        micro_aux_losses: list[torch.Tensor] = []

        for micro_step, prep in enumerate(prepared):
            batch = group[micro_step]
            try:
                _bs = int(batch["input_ids"].size(0))
                _seq = int(batch["input_ids"].size(1))
                window_hardware_tokens += int(batch["input_ids"].numel())
                # Kept on device: an .item() here is a host sync on every
                # micro-step. Materialised once per optimizer step below.
                window_tokens = window_tokens + batch["attention_mask"].sum()
                window_samples += _bs
                _step_samples_consumed += _bs
                _step_tokens_consumed += _bs * _seq
            except Exception:
                pass

            is_last = (micro_step == n_micro - 1)
            _set_grad_sync(model, enabled=is_last)

            autocast_ctx = (
                torch.autocast("cuda", dtype=autocast_dtype)
                if use_autocast
                else contextlib.nullcontext()
            )
            labels = prep["labels"]
            token_mask = prep["token_mask"]
            kernel_ctx = contextlib.nullcontext()
            if prep["kernel"] is not None:
                from bhaskera.trainer.packing import varlen_context
                kernel_ctx = varlen_context(*prep["kernel"])

            with autocast_ctx:
                forward_kwargs = dict(input_ids=prep["input_ids"], use_cache=False)
                if prep["attention_mask"] is not None:
                    forward_kwargs["attention_mask"] = prep["attention_mask"]
                if prep["position_ids"] is not None:
                    forward_kwargs["position_ids"] = prep["position_ids"]
                forward_kwargs.update(prep["varlen_kw"])

                # Router logits come from hooks on the routers (see
                # RouterLogitsCollector) rather than output_router_logits,
                # which only remains the fallback when no router module was
                # detected structurally.
                if want_aux and router_collector is None:
                    forward_kwargs["output_router_logits"] = True
                capture = (router_collector.capture() if want_aux and router_collector
                           else contextlib.nullcontext())

                kernel_ctx.__enter__()      # held through backward: AC recomputes attention there
                with capture:
                    if profile.fused_ce:
                        # The model skips its own loss (labels=None) and the
                        # fused LM head returns the summed CE in place of
                        # logits; see models/fused_ce.py.
                        from bhaskera.models.fused_ce import labels_for
                        with labels_for(model, labels, reduction="sum"):
                            out = model(labels=None, **forward_kwargs)
                        loss_sum = out.logits
                    elif (getattr(profile, "liger_applied", False)
                          and not forward_kwargs.get("output_router_logits")
                          and _MODEL_LOSS_TAKES_NUM_ITEMS.get(id(model), True)):
                        # Liger's own fused loss (no [T, vocab] logits); with
                        # num_items_in_batch=1 it returns the summed CE.
                        try:
                            out = model(labels=labels, num_items_in_batch=1, **forward_kwargs)
                            loss_sum = out.loss
                        except TypeError:
                            _MODEL_LOSS_TAKES_NUM_ITEMS[id(model)] = False
                            out = model(labels=None, **forward_kwargs)
                            loss_sum = _causal_lm_ce(out.logits, labels, reduction="sum")
                    else:
                        # Pure CE from the logits (HF MoE heads would also fold
                        # their own aux term into out.loss; moe.aux_loss_weight
                        # is the only aux coefficient).
                        out = model(labels=None, **forward_kwargs)
                        loss_sum = _causal_lm_ce(out.logits, labels, reduction="sum")
                router_out = router_collector.as_output() if (want_aux and router_collector) else out
                aux_loss = (extract_aux_loss(router_out, profile, token_mask=token_mask)
                            if want_aux and profile.has_aux_loss else None)

                total_loss = loss_sum * loss_scale
                if aux_loss is not None:
                    total_loss = total_loss + aux_loss_weight * aux_loss / n_micro
                if z_loss_weight > 0 and want_aux:
                    z = router_z_loss(router_out, profile, token_mask=token_mask)
                    if z is not None:
                        total_loss = total_loss + z_loss_weight * z / n_micro

                try:
                    total_loss.backward()
                finally:
                    kernel_ctx.__exit__(None, None, None)

            micro_loss_sums.append(loss_sum.detach().float())
            if aux_loss is not None:
                micro_aux_losses.append(aux_loss.detach())

        _set_grad_sync(model, enabled=True)

        # ── Optimizer step ──────────────────────────────────────────
        grad_clip = getattr(train_cfg, "grad_clip", None) or getattr(train_cfg, "max_grad_norm", 1.0)

        if hasattr(model, "clip_grad_norm_"):
            total_norm = model.clip_grad_norm_(grad_clip)
        else:
            total_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                grad_clip,
            )
        # Under FSDP2 the norm is a DTensor. torch <= 2.9 returns it still
        # *partial* (one rank's shard of the sum of squares), so .item() read
        # a per-rank value ~sqrt(world_size) too small — and the non-finite
        # check below only saw that rank. full_tensor() reduces it (a no-op
        # on versions that already return it replicated). Clipping itself
        # was always correct: torch reduces before computing the coefficient.
        if hasattr(total_norm, "full_tensor"):
            total_norm = total_norm.full_tensor()
        grad_norm = total_norm.item()

        if not math.isfinite(grad_norm):
            logger.warning(
                f"[rank {rank}][epoch {epoch}][step {step}] "
                f"Non-finite grad_norm={grad_norm} — skipping optimizer step"
            )
            optimizer.zero_grad(set_to_none=True)
            _nonfinite_in_a_row += 1
            if _nonfinite_in_a_row >= max_skips:
                # grad_norm is reduced over all ranks, so every rank stops here together.
                raise RuntimeError(
                    f"{_nonfinite_in_a_row} consecutive optimizer steps had a non-finite gradient "
                    f"norm (training.max_grad_skip_steps={max_skips}); training is diverging. "
                    "Lower training.lr, check the data, or raise the limit.")
            if tracker:
                tracker.log({"train/non_finite_grad": 1.0}, step=step)
            # Reset the throughput clock so this skipped step's wall-time
            # (which includes the full backward) does not inflate the next
            # valid step's dt and understate throughput.
            if throughput is not None:
                throughput.reset_step_clock()
            continue

        if not _GRAD_COVERAGE["checked"]:
            _GRAD_COVERAGE["checked"] = True
            _report_params_without_grad(model, profile, rank, device)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        _nonfinite_in_a_row = 0

        # Global token-mean CE of this step (same quantity the gradient used).
        window_loss = (_all_reduce_sum(torch.stack(micro_loss_sums).sum()) / n_targets).item()
        if isinstance(window_tokens, torch.Tensor):
            window_tokens = int(window_tokens.item())
        window_aux = (
            torch.stack(micro_aux_losses).mean().item()
            if micro_aux_losses
            else 0.0
        )

        if loss_ema is None:
            loss_ema = window_loss
        else:
            loss_ema = (1 - loss_ema_alpha) * loss_ema + loss_ema_alpha * window_loss

        loss_spike = (window_loss / loss_ema) if loss_ema > 0 else 1.0
        lr = scheduler.get_last_lr()[0]

        epoch_loss += window_loss
        epoch_aux_loss += window_aux
        epoch_steps += 1
        step += 1

        # ── What's due this step? (single source of truth) ────────────
        # All three triggers are computed together, up front, BEFORE any
        # of them run. That's what makes the overlap case detectable:
        # if a checkpoint and an evaluation are due on the same step, we
        # fold the checkpoint save into the evaluation window below
        # instead of running two separate save/barrier cycles.
        _stop_now = stop_requested(ckpt_cfg.save_dir, rank, device, world_size)
        _needs_ckpt = ckpt_cfg.enabled and (
            _stop_now
            or (ckpt_cfg.save_interval_unit == "steps" and step % ckpt_cfg.save_interval == 0)
        )
        _needs_val   = evaluator.should_run_validation(step)
        _needs_bench = evaluator.should_run_benchmark(step)
        _ckpt_done_this_step = False
        _avg_loss_for_ckpt = loss_ema if loss_ema is not None else window_loss

        # ── Throughput ──────────────────────────────────────────────
        throughput_metrics: dict[str, float] = {}
        if throughput is not None:
            # Sum over ranks: each rank sees a different number of real tokens
            # (padding and packing differ per shard), so rank 0 × world_size
            # would only estimate the global rate.
            _counts = torch.tensor([int(window_tokens), window_hardware_tokens, window_samples],
                                   dtype=torch.int64, device=device)
            if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(_counts)
            _t, _p, _n = (int(x) for x in _counts.tolist())
            throughput_metrics = throughput.step(tokens=_t, padded_tokens=_p, samples=_n)


        # ── Logging ────────────────────────────────────────────────
        if rank == 0:
            msg = (
                f"[epoch {epoch}][step {step}] loss={window_loss:.4f} "
                f"lr={lr:.2e} grad_norm={grad_norm:.4f}"
            )
            if profile.is_moe:
                msg += f" aux={window_aux:.4f}"
            if "throughput/tokens_per_sec_global" in throughput_metrics:
                msg += f" tok/s={throughput_metrics['throughput/tokens_per_sec_global']:.0f}"
            if throughput_metrics.get("throughput/padding_pct", 0.0) >= 0.5:
                msg += f" pad={throughput_metrics['throughput/padding_pct']:.0f}%"
            if device.type == "cuda":   # allocator counter, no device sync
                msg += f" peak_mem={torch.cuda.max_memory_allocated(device) / 2**30:.1f}GiB"
            logger.info(msg)

        metrics: dict[str, float] = {
            "loss": window_loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "epoch": float(epoch),
            "loss_running_avg": loss_ema,
            "loss_spike_ratio": loss_spike,
        }
        if profile.is_moe:
            metrics["aux_loss"] = window_aux
            metrics["total_loss"] = window_loss + aux_loss_weight * window_aux

        metrics.update(throughput_metrics)

        if tracker:
            if log_expert_util and step % expert_log_every == 0:
                metrics.update(compute_expert_utilization(router_out, profile))

            # System metrics ride in the same report: with the Ray tracker
            # every tracker.log() is a ray.train.report(), and a second
            # report on the same step was a visible stall every
            # system_every_n_steps.
            if sys_on and sys_every > 0 and step % sys_every == 0:
                metrics.update(system_stats(
                    gpu=bool(getattr(metrics_cfg, "gpu", True)) if metrics_cfg else True,
                    cpu=bool(getattr(metrics_cfg, "cpu", True)) if metrics_cfg else True,
                ))
                if cuda_every > 0 and step % cuda_every == 0:
                    if not metrics_cfg or getattr(metrics_cfg, "cuda_memory", True):
                        metrics.update(cuda_memory_stats(device))
            tracker.log(metrics, step=step)

        # ── Evaluation & Benchmarking (+ checkpoint, if it overlaps) ──
        ran_eval = False

        if (_needs_val or _needs_bench) and ray_dataset_shard is not None:
            # ── Production path: full lifecycle teardown + rebuild ──────
            # Tears down all training-only GPU allocations before eval,
            # runs eval on the same model instance, then rebuilds the
            # training pipeline and resumes from the exact same position.
            _offload = getattr(
                getattr(cfg, "evaluation", None), "offload_optimizer", True
            )
            _cursor = DatasetCursor(
                samples_consumed=_step_samples_consumed,
                tokens_consumed=_step_tokens_consumed,
                global_step=step,
                epoch=epoch,
            )
            _pipeline_state = TrainingPipelineState(
                optimizer=optimizer,
                scheduler=scheduler,
                cursor=_cursor,
                grad_accum_steps=grad_accum,
                autocast_ctx_fn=contextlib.nullcontext,
            )
            _lifecycle = EvaluationLifecycle(
                model=model,
                pipeline_state=_pipeline_state,
                device=device,
                cfg=cfg,
                ray_dataset_shard=ray_dataset_shard,
                rank=rank,
                offload_optimizer=_offload,
                iter_kwargs=_loader_kwargs,
            )
            with _lifecycle.run(loader_iter=loader_iter, loader=loader):
                # Inside this block:
                #   - model is in eval mode inside torch.inference_mode()
                #   - optimizer state is on CPU (if offload_optimizer=True)
                #   - loader_iter has been destroyed and its memory freed
                if _needs_val:
                    val_metrics = evaluator.run_validation(val_dataset)
                    if tracker and val_metrics:
                        tracker.log(val_metrics, step=step)
                    if rank == 0 and val_metrics:
                        logger.info(f"\033[1;32m[Validation @ Step {step}] {val_metrics}\033[0m")
                if _needs_bench:
                    # Runs AFTER validation, inside the same eval window.
                    # cfg.evaluation.benchmarks.tasks (e.g. ["mmlu"]) executes
                    # here via evaluator.run_benchmarks -> benchmark_runner.run_benchmarks.
                    bench_metrics = evaluator.run_benchmarks(tokenizer=None)
                    if tracker and bench_metrics:
                        tracker.log(bench_metrics, step=step)
                    if rank == 0 and bench_metrics:
                        logger.info(f"\033[1;34m[Benchmarks @ Step {step}] {bench_metrics}\033[0m")

                # NOTE: checkpoint save deliberately does NOT happen here.
                # This block runs inside `torch.inference_mode()` (see
                # EvaluationLifecycle.run(): `with torch.inference_mode(): yield`).
                # DCP's get_model_state_dict/get_optimizer_state_dict with
                # StateDictOptions(cpu_offload=True) call `.to(cpu_device)`
                # on DTensor shards, which under inference_mode dispatches
                # through `aten.to.dtype_layout` — an overload DTensor's
                # sharding propagator has no rule for, and raises
                # NotImplementedError. The checkpoint is saved once, below,
                # after this window has closed and inference_mode has exited.

            # After the context exits: model is back in train mode, optimizer
            # is back on GPU, and the iterator has been rebuilt at the cursor
            # position. Replace the (now-destroyed) iterator reference.
            loader_iter = _lifecycle.rebuilt_iterator
            ran_eval = True

        elif _needs_val or _needs_bench:
            # ── Fallback: no Ray shard (single-GPU debug without Ray) ──
            # Uses the old in-line path without lifecycle teardown.
            if _needs_val:
                val_metrics = evaluator.run_validation(val_dataset, optimizer=optimizer)
                if tracker and val_metrics:
                    tracker.log(val_metrics, step=step)
                if rank == 0 and val_metrics:
                    logger.info(f"\033[1;32m[Validation @ Step {step}] {val_metrics}\033[0m")
            if _needs_bench:
                bench_metrics = evaluator.run_benchmarks(tokenizer=None)
                if tracker and bench_metrics:
                    tracker.log(bench_metrics, step=step)
                if rank == 0 and bench_metrics:
                    logger.info(f"\033[1;34m[Benchmarks @ Step {step}] {bench_metrics}\033[0m")
            ran_eval = True

        # ── Checkpoint (single call site, at most once per step) ───────
        # Runs here — after validation/benchmarks (if any) have finished
        # and, on the lifecycle path, after torch.inference_mode() has
        # exited — regardless of whether this step also ran an evaluation.
        # _needs_ckpt was computed once, up front, so this is the only
        # place a save can happen: no separate/duplicate save exists
        # anywhere else in the loop for a checkpoint-due step.
        if _needs_ckpt:
            best_ckpts = _save_periodic_checkpoint(
                model=model,
                optimizer=optimizer,
                ckpt_cfg=ckpt_cfg,
                rank=rank,
                best_ckpts=best_ckpts,
                step=step,
                epoch=epoch,
                samples_consumed=_step_samples_consumed,
                tokens_consumed=_step_tokens_consumed,
                avg_loss=_avg_loss_for_ckpt,
            )
            _ckpt_done_this_step = True

        if _stop_now:
            mark_stopped(ckpt_cfg.save_dir, rank, step, checkpointed=_ckpt_done_this_step)
            _STOP_STATE["stopped"] = True
            return step, best_ckpts, _step_samples_consumed, _step_tokens_consumed

        # Clock protection: Reset throughput step timers if a checkpoint
        # save and/or evaluation halted execution so that wall-time is not
        # charged to the first training step after them.
        if (ran_eval or _ckpt_done_this_step) and throughput is not None:
            throughput.reset_step_clock()

    if epoch_steps == 0:
        if rank == 0 and samples_consumed == 0:   # a resumed, fully-consumed epoch is expected
            logger.warning(
                f"[epoch {epoch}] produced no optimizer step: each GPU's share of the data "
                f"is smaller than batch_size x grad_accum ({train_cfg.batch_size} x {grad_accum} rows; "
                "packed rows count once; an incomplete last window is skipped). Use more data, a smaller "
                "batch_size / grad_accum, "
                "fewer GPUs, or more epochs.")
        return step, best_ckpts, _step_samples_consumed, _step_tokens_consumed

    avg_loss = epoch_loss / epoch_steps
    if rank == 0:
        epoch_msg = f"[epoch {epoch}] avg_loss={avg_loss:.4f}"
        epoch_metrics = {"epoch_avg_loss": avg_loss, "epoch": epoch}
        if profile.is_moe:
            avg_aux = epoch_aux_loss / epoch_steps
            epoch_msg += f" avg_aux_loss={avg_aux:.4f}"
            epoch_metrics["epoch_avg_aux_loss"] = avg_aux
        logger.info(epoch_msg)
        if tracker:
            tracker.log(epoch_metrics, step=step)

    # ── Checkpoint ──────────────────────────────────────────────────
    # ── Checkpoint (epoch-based mode only) ───────────────────────────
    if (
        ckpt_cfg.enabled
        and ckpt_cfg.save_interval_unit != "steps"
        and (epoch + 1) % ckpt_cfg.save_interval == 0
    ):
        # Saved after the epoch completed: resume starts the next epoch at
        # its beginning (not "this epoch, fully consumed").
        _ckpt_cursor = DatasetCursor(
            samples_consumed=0,
            tokens_consumed=0,
            global_step=step,
            epoch=epoch + 1,
        )
        best_ckpts = save_and_prune(
            model=model,
            optimizer=optimizer,
            step=step,
            avg_loss=avg_loss,
            ckpt_cfg=ckpt_cfg,
            rank=rank,
            best_ckpts=best_ckpts,
            cursor_meta=cursor_to_checkpoint_metadata(_ckpt_cursor),
        )

    return step, best_ckpts, _step_samples_consumed, _step_tokens_consumed
