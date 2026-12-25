"""
bhaskera.trainer.stop
=====================
Graceful stop: finish the current optimizer step, save a checkpoint, exit.

A preempted or cancelled job otherwise loses everything since its last
periodic checkpoint. Two triggers, both checked once per optimizer step:

* a file named ``STOP`` in ``checkpoint.save_dir`` (rank 0 looks) — the
  portable route. Ray Train runs the training function off the main thread,
  where Python cannot install signal handlers, so a scheduler's warning
  signal is turned into this file by the job script (``scripts/submit.sh``
  traps ``--signal=B:USR1@<seconds>``); a person can create it by hand.
* SIGTERM / SIGUSR1 delivered to the training process, when it runs the
  loop on its main thread (plain ``torchrun``).

Ranks agree with one scalar all-reduce, so every rank stops on the same
step. The step's checkpoint carries the data cursor, so rerunning the same
command resumes exactly there. The ``STOP`` file is renamed (not deleted)
so the resumed run does not stop at once, and a ``STOPPED`` marker tells
the launcher to exit with ``EXIT_STOPPED`` (75, "temporary failure") for
requeue logic.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

STOP_FILE = "STOP"
STOPPED_MARKER = "STOPPED"
EXIT_STOPPED = 75          # EX_TEMPFAIL: stopped early on request, rerun to resume

_signal_received = threading.Event()


def _on_signal(signum, _frame) -> None:
    if not _signal_received.is_set():
        logger.warning(f"Received {signal.Signals(signum).name}: stopping after this step "
                       "(checkpoint first)")
    _signal_received.set()


def reset_stop_signal() -> None:
    """Forget a signal from an earlier run in this process (handlers are (re)installed per run)."""
    _signal_received.clear()


def install_signal_handlers() -> bool:
    """SIGTERM / SIGUSR1 → graceful stop. Only possible on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        return False
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            return False
    return True


def _is_local(path: str) -> bool:
    return bool(path) and "://" not in path


def stop_requested(save_dir: str, rank: int, device: torch.device, world_size: int) -> bool:
    """True on every rank iff any rank got a signal or rank 0 sees ``<save_dir>/STOP``."""
    local = _signal_received.is_set()
    if rank == 0 and _is_local(save_dir):
        local = local or os.path.exists(os.path.join(save_dir, STOP_FILE))
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        t = torch.tensor([1 if local else 0], dtype=torch.int32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())
    return local


def mark_stopped(save_dir: str, rank: int, step: int, checkpointed: bool) -> None:
    """Rank 0: consume the STOP file and leave a marker for the launcher."""
    if rank != 0 or not _is_local(save_dir):
        return
    os.makedirs(save_dir, exist_ok=True)
    stop = os.path.join(save_dir, STOP_FILE)
    if os.path.exists(stop):
        os.replace(stop, os.path.join(save_dir, f"{STOP_FILE}.consumed-step{step}"))
    with open(os.path.join(save_dir, STOPPED_MARKER), "w") as f:
        json.dump({"step": step, "checkpointed": checkpointed, "time": time.time()}, f)
    logger.warning(f"Stopped at step {step}" + (" — checkpoint saved; rerun the same command to "
                   "resume." if checkpointed else " — checkpointing is disabled, progress since "
                   "the last checkpoint is lost."))


def clear_stopped_marker(save_dir: str, rank: int) -> None:
    if rank == 0 and _is_local(save_dir):
        try:
            os.remove(os.path.join(save_dir, STOPPED_MARKER))
        except FileNotFoundError:
            pass


def read_stopped_marker(save_dir: str):
    """Launcher side: the marker's contents, or None."""
    if not _is_local(save_dir):
        return None
    try:
        with open(os.path.join(save_dir, STOPPED_MARKER)) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return None
