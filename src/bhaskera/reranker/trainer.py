"""
bhaskera.reranker.trainer
=========================
DDP training loop for cross-encoder re-rankers.

Why a separate loop instead of ``trainer/loop.py``: that loop is built around
causal-LM batches (token labels, packing, MoE aux loss, FSDP, Ray Data shards).
A re-ranker scores groups of (query, passage) pairs, so it needs its own data
plan and loss.  The pieces that are task-independent are reused: optimizer and
scheduler factories, DCP checkpointing, loggers.

Contract with ``ml_engine.py`` (federated mode):
  * every optimizer step logs
    ``[epoch E][step S] loss=L lr=.. grad_norm=.. samples=N tokens=T``
    (the engine parses that line);
  * reaching the end of the data logs a sentinel with ``samples=0 tokens=0``,
    so the next round restarts from the beginning of a fresh pass;
  * a checkpoint (with ``adapter_model.safetensors`` holding LoRA + head) is
    written when the run ends.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.distributed.checkpoint import save_checkpoint
from bhaskera.trainer.optim import build_optimizer, build_scheduler

from .data import (
    QueryGroup, TrainGroups, collate_train, encode_pairs, eval_candidates,
    load_groups, plan_epoch,
)
from .losses import get_loss, query_metrics
from .model import INIT_ADAPTER_FILE, export_adapter_state

logger = logging.getLogger(__name__)

METRICS_FILE = "reranker_metrics.json"


def _autocast(cfg, device):
    if device.type != "cuda" or str(cfg.model.dtype) == "float32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _model_scores(model, enc, device) -> torch.Tensor:
    enc = {k: v.to(device) for k, v in enc.items()}
    return model(**enc).logits.squeeze(-1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(cfg, model, tokenizer, val_groups: List[QueryGroup], device, rank, world_size
             ) -> Dict[str, float]:
    """
    Rank validation queries and return MRR/NDCG/Recall at ``reranker.eval_ks``.

    ``model`` must be the *unwrapped* module: ranks hold different numbers of
    queries, and a DDP forward would run a buffer-broadcast collective that
    deadlocks on unequal counts.  Sums are all-reduced at the end.
    """
    rc = cfg.reranker
    ks = sorted(set(rc.eval_ks))
    subset = val_groups[: rc.eval_max_queries]
    mine = subset[rank::world_size]

    was_training = model.training
    model.eval()
    keys = [f"{m}@{k}" for k in ks for m in ("mrr", "ndcg", "recall")]
    sums = torch.zeros(len(keys) + 1, device=device, dtype=torch.float64)

    for g in mine:
        cands, is_pos = eval_candidates(g, rc.eval_max_candidates)
        scores = []
        for i in range(0, len(cands), rc.eval_batch_size):
            chunk = cands[i:i + rc.eval_batch_size]
            enc = encode_pairs(tokenizer, [g.query] * len(chunk), chunk, rc.max_length)
            with _autocast(cfg, device):
                scores.append(_model_scores(model, enc, device).float().cpu())
        m = query_metrics(torch.cat(scores), is_pos, ks)
        for j, key in enumerate(keys):
            sums[j] += m[key]
        sums[-1] += 1

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
    model.train(was_training)

    n = max(float(sums[-1].item()), 1.0)
    out = {key: float(sums[j].item()) / n for j, key in enumerate(keys)}
    out["queries"] = float(sums[-1].item())
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_reranker(
    *, cfg, model, tokenizer, rank: int, local_rank: int, world_size: int, tracker=None,
) -> None:
    device = torch.device(f"cuda:{local_rank}")
    tc, rc = cfg.training, cfg.reranker
    loss_fn = get_loss(rc.loss)

    train_groups = TrainGroups(
        load_groups(_require(cfg.data.train_path or cfg.data.path, "data.train_path"),
                    rc.positive_threshold),
        rc.group_size, seed=tc.seed,
    )
    val_groups: List[QueryGroup] = []
    if cfg.data.val_path:
        val_groups = load_groups(cfg.data.val_path, rc.positive_threshold)

    if rank == 0 and cfg.lora.enabled and cfg.checkpoint.enabled:
        # The adapter state this run starts from (fresh init or resumed). The federated
        # engine computes its delta against this file; without it the first round would
        # treat the whole adapter - classification head included - as the update.
        from safetensors.torch import save_file
        os.makedirs(cfg.checkpoint.save_dir, exist_ok=True)
        save_file(export_adapter_state(model),
                  os.path.join(cfg.checkpoint.save_dir, INIT_ADAPTER_FILE))

    ddp_cfg = cfg.training.distributed.ddp
    ddp_model = DDP(
        model, device_ids=[local_rank],
        find_unused_parameters=ddp_cfg.find_unused_parameters,
        broadcast_buffers=ddp_cfg.broadcast_buffers,
    )
    ddp_model.train()

    optimizer = build_optimizer(ddp_model, tc)
    scheduler = build_scheduler(optimizer, tc)

    step = 0
    last_saved_step = -1
    loss_ema: Optional[float] = None
    skip_samples = int(tc.resume_samples or 0)
    epoch = int(tc.resume_epoch or 0)
    final_metrics: Dict[str, float] = {}
    tokens_total = 0

    def run_eval(tag: str) -> None:
        nonlocal final_metrics
        if not val_groups:
            return
        m = evaluate(cfg, model, tokenizer, val_groups, device, rank, world_size)
        final_metrics = m
        if rank == 0:
            logger.info(f"[eval {tag} step {step}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
            if tracker:
                tracker.log({f"val/{k}": v for k, v in m.items()}, step=step)

    def checkpoint() -> None:
        nonlocal last_saved_step
        if not cfg.checkpoint.enabled or step == 0 or step == last_saved_step:
            return
        path = os.path.join(cfg.checkpoint.save_dir, f"step_{step:07d}")
        save_checkpoint(
            model=ddp_model, optimizer=optimizer, step=step, path=path,
            extra={"avg_loss": float(loss_ema if loss_ema is not None else 0.0)},
            rank=rank, keep_last_n=cfg.checkpoint.keep_last_n,
            save_trainable_head=bool(cfg.lora.enabled),
        )
        last_saved_step = step

    epochs_run = 0
    while epochs_run < tc.num_epochs and step < tc.max_steps:
        batches, round_size = plan_epoch(
            len(train_groups), epoch, tc.seed, world_size, rank, tc.batch_size, skip_samples,
        )
        if not batches:
            raise ValueError(
                f"Not enough queries ({len(train_groups)}, {skip_samples} skipped) for "
                f"world_size={world_size} x batch_size={tc.batch_size}."
            )
        consumed = skip_samples
        exhausted = True

        for w in range(0, len(batches), tc.grad_accum):
            window = batches[w:w + tc.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            micro_losses = []
            for mi, idxs in enumerate(window):
                samples = [train_groups.sample(i, epoch) for i in idxs]
                enc, labels = collate_train(tokenizer, samples, rc.max_length)
                tokens_total += int(enc["input_ids"].numel())
                last = mi == len(window) - 1
                sync = contextlib.nullcontext() if last else ddp_model.no_sync()
                with sync:
                    with _autocast(cfg, device):
                        scores = _model_scores(ddp_model, enc, device).view(len(idxs), -1)
                    loss = loss_fn(scores, labels.to(device), rc.temperature)
                    (loss / len(window)).backward()
                micro_losses.append(loss.detach())
                consumed += round_size

            grad_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in ddp_model.parameters() if p.requires_grad),
                tc.grad_clip or tc.max_grad_norm,
            ).item()
            if not math.isfinite(grad_norm):
                logger.warning(f"[rank {rank}][step {step}] non-finite grad_norm — skipping step")
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.step()
            scheduler.step()
            step += 1
            wl = torch.stack(micro_losses).mean().item()
            loss_ema = wl if loss_ema is None else 0.95 * loss_ema + 0.05 * wl

            if rank == 0:
                lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"[epoch {epoch}][step {step}] loss={wl:.4f} lr={lr:.2e} "
                    f"grad_norm={grad_norm:.4f} samples={consumed} tokens={tokens_total * world_size}"
                )
                if tracker:
                    tracker.log({"train/loss": wl, "train/lr": lr, "train/grad_norm": grad_norm},
                                step=step)

            if (cfg.evaluation.enabled and val_groups
                    and step % max(1, cfg.evaluation.validation.every_n_steps) == 0):
                run_eval("periodic")

            if step >= tc.max_steps:
                exhausted = w + tc.grad_accum >= len(batches)
                break

        if exhausted:
            # End of a full pass: sentinel for ml_engine, and start the next
            # pass from the beginning with a new shuffle.
            if rank == 0:
                logger.info(
                    f"[epoch {epoch}][step {step}] loss={(loss_ema or 0.0):.4f} lr=0.00e+00 "
                    f"grad_norm=0.0000 samples=0 tokens=0"
                )
            epoch += 1
            skip_samples = 0
            if (cfg.evaluation.enabled and val_groups
                    and epoch % max(1, cfg.evaluation.validation.every_n_epochs) == 0):
                run_eval("epoch")
        epochs_run += 1
        if epochs_run % max(1, cfg.checkpoint.save_interval) == 0:
            checkpoint()

    if rc.eval_at_end and val_groups and step > 0:
        run_eval("final")
    checkpoint()

    if rank == 0:
        if final_metrics and cfg.checkpoint.enabled:
            os.makedirs(cfg.checkpoint.save_dir, exist_ok=True)
            with open(os.path.join(cfg.checkpoint.save_dir, METRICS_FILE), "w") as f:
                json.dump({"step": step, **final_metrics}, f)
        logger.info(f"Reranker training complete ({step} steps).")
    if tracker:
        tracker.finish()


def _require(value, name: str):
    if not value:
        raise ValueError(f"{name} must be set for task 'reranker'.")
    return value
