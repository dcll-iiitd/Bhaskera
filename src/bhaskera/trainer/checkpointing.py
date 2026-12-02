"""
bhaskera.trainer.checkpointing
==============================
Periodic-save and resume helpers used by the training loop. The work is done
by ``bhaskera.distributed.checkpoint`` (atomic DCP writes, ``.complete``
sentinel); this module only adapts it to the loop's call sites.

Retention: ``checkpoint.keep_last_n`` keeps the **newest** N complete
checkpoints, so a resumed run always continues from the latest step. (An
earlier version kept the N lowest-loss checkpoints, which could delete the
newest one and make a resume go back in time.)
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch.distributed as dist

from bhaskera.distributed.checkpoint import maybe_resume as _resume_latest_complete
from bhaskera.distributed.checkpoint import save_checkpoint

logger = logging.getLogger(__name__)


def save_and_prune(
    *,
    model,
    optimizer,
    step: int,
    avg_loss: float,
    ckpt_cfg,
    rank: int,
    best_ckpts: list[tuple[float, str]],
    cursor_meta: dict | None = None,
) -> list[tuple[float, str]]:
    """
    Save ``<save_dir>/step_XXXXXXX`` and prune to the newest
    ``ckpt_cfg.keep_last_n`` complete checkpoints. Collective: every rank
    must call it. Returns the ``(avg_loss, path)`` list of checkpoints that
    still exist (kept for callers that log it).
    """
    Path(ckpt_cfg.save_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = os.path.join(ckpt_cfg.save_dir, f"step_{step:07d}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=step,
        path=ckpt_path,
        extra={"avg_loss": float(avg_loss)},
        rank=rank,
        keep_last_n=ckpt_cfg.keep_last_n,
        cursor_meta=cursor_meta,
    )

    kept = [(loss, p) for loss, p in best_ckpts + [(float(avg_loss), ckpt_path)]
            if os.path.isdir(p)]
    if rank == 0:
        logger.info(f"Checkpoint → {ckpt_path} | kept: "
                    f"{sorted(os.path.basename(p) for _, p in kept)}")
    return kept


def maybe_resume(model, optimizer, save_dir: str) -> tuple[int, dict]:
    """
    Load the newest complete checkpoint (``.complete`` sentinel) under
    ``save_dir`` into ``model`` / ``optimizer``. Returns ``(step, meta)``,
    or ``(0, {})`` for a fresh start.
    """
    return _resume_latest_complete(model, optimizer, save_dir)
