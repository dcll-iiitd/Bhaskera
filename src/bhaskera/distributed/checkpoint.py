"""
bhaskera.distributed.checkpoint
================================
Sharded checkpointing via torch.distributed.checkpoint (DCP).


On-disk layout for one checkpoint:
    <path>/
        model/...            # DCP shard files for model state
        optim/...            # DCP shard files for optimizer state
        meta.json            # {"step": int, "avg_loss": float}
        .complete            # sentinel — written last by rank-0
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PyTorch version detection (fix #12)
# ---------------------------------------------------------------------------

_TORCH_VER = tuple(int(x) for x in torch.__version__.split(".")[:2] if x.isdigit())

_STEP_RE = re.compile(r"step_(\d+)$")


# ---------------------------------------------------------------------------
# DCP compatibility shim (fix #12)
# ---------------------------------------------------------------------------

def _dcp_save(state_dict: dict, path: str) -> None:
    """
    Save via DCP, using the correct API for the installed PyTorch version.

    PyTorch < 2.5:  dcp.save(..., checkpoint_id=path)  [deprecated]
    PyTorch ≥ 2.5:  dcp.save(..., storage_writer=FileSystemWriter(path))
    """
    import torch.distributed.checkpoint as dcp
    Path(path).mkdir(parents=True, exist_ok=True)
    writer = dcp.FileSystemWriter(path)
    if _TORCH_VER >= (2, 5):
        dcp.save(state_dict, storage_writer=writer)
    else:
        # checkpoint_id= was deprecated in 2.4 and removed in 2.5
        dcp.save(state_dict, checkpoint_id=path)  # type: ignore[call-arg]


def _dcp_load(state_dict: dict, path: str) -> None:
    """
    Load via DCP, using the correct API for the installed PyTorch version.
    """
    import torch.distributed.checkpoint as dcp
    if _TORCH_VER >= (2, 5):
        dcp.load(state_dict, storage_reader=dcp.FileSystemReader(path))
    else:
        dcp.load(state_dict, checkpoint_id=path)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Per-rank RNG state
# ---------------------------------------------------------------------------

def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _rng_state() -> dict:
    import random

    import numpy as np
    # Stored as tensors / ints / strings only, so it loads with
    # torch.load(weights_only=True): a checkpoint directory must never be a
    # way to run code (weights_only=False unpickles arbitrary objects).
    ver, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"format": 2,
             "python": {"version": int(ver), "state": torch.tensor(internal, dtype=torch.int64),
                        "gauss": gauss},
             "numpy": {"name": str(name), "keys": torch.from_numpy(keys.astype(np.int64)),
                       "pos": int(pos), "has_gauss": int(has_gauss), "cached": float(cached)},
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state(torch.cuda.current_device())
    return state


def _save_rng(ckpt_dir: str) -> None:
    """Each rank writes its own RNG state (dropout, sampling, shuffling continue exactly)."""
    d = os.path.join(ckpt_dir, "rng")
    os.makedirs(d, exist_ok=True)
    torch.save(_rng_state(), os.path.join(d, f"rank_{_rank()}.pt"))


def _load_rng_file(path: str):
    """
    torch.load with weights_only=True. Older Bhaskera checkpoints pickled
    numpy's RNG tuple; those load only if every non-tensor global they need is
    a numpy array/dtype constructor (allow-listed by name, never arbitrary).
    """
    try:
        return torch.load(path, weights_only=True)
    except Exception:
        pass
    import importlib
    import re

    from torch.serialization import get_unsafe_globals_in_checkpoint, safe_globals

    def _resolve(name: str):
        if name.split(".")[0] != "numpy":
            raise ValueError(f"refusing non-numpy global {name!r}")
        mod, _, attr = name.rpartition(".")
        return getattr(importlib.import_module(mod), attr)

    try:
        objs = [_resolve(n) for n in get_unsafe_globals_in_checkpoint(path)]
        # dtype classes (numpy.dtypes.UInt32DType, ...) are only named when hit.
        for _ in range(8):
            try:
                with safe_globals(objs):
                    return torch.load(path, weights_only=True)
            except Exception as e:
                m = re.search(r"got <class '([\w.]+)'>", str(e))
                if m is None:
                    raise
                objs.append(_resolve(m.group(1)))
        raise ValueError("too many globals")
    except Exception as e:
        msg = str(e).splitlines()[0][:160]
        logger.warning(f"{path}: RNG state not loaded ({msg}); random streams restart from the seed")
        return None


def _restore_rng(ckpt_dir: str) -> bool:
    import random

    import numpy as np
    path = os.path.join(ckpt_dir, "rng", f"rank_{_rank()}.pt")
    if not os.path.exists(path):
        logger.warning(f"{ckpt_dir} has no RNG state for rank {_rank()} (older checkpoint or a "
                       "different number of ranks): random streams restart from the seed")
        return False
    state = _load_rng_file(path)
    if state is None:
        return False
    if state.get("format") != 2:                 # written by Bhaskera <= 3.0 (tuples + ndarray)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"], torch.cuda.current_device())
        return True
    py, npst = state["python"], state["numpy"]
    random.setstate((py["version"], tuple(int(v) for v in py["state"].tolist()), py["gauss"]))
    np.random.set_state((npst["name"], npst["keys"].numpy().astype(np.uint32), npst["pos"],
                         npst["has_gauss"], npst["cached"]))
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"], torch.cuda.current_device())
    return True


# ---------------------------------------------------------------------------
# Checkpoint path helpers
# ---------------------------------------------------------------------------

def _checkpoint_path(save_dir: str, step: int) -> str:
    return os.path.join(save_dir, f"step_{step:07d}")


def _cleanup_old_checkpoints(save_dir: str, keep_last_n: int) -> None:
    """Remove all but the most recent keep_last_n completed checkpoints."""
    if keep_last_n <= 0:
        return
    candidates = sorted([
        p for p in Path(save_dir).iterdir()
        if p.is_dir()
        and _STEP_RE.search(p.name)
        and (p / ".complete").exists()
    ], key=lambda p: int(_STEP_RE.search(p.name).group(1)))
    for old in candidates[:-keep_last_n]:
        shutil.rmtree(str(old), ignore_errors=True)
        logger.info(f"Pruned old checkpoint: {old}")


# ---------------------------------------------------------------------------
# Save (fix #13 — atomic write)
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    path: str,
    extra: dict | None = None,
    rank: int = 0,
    keep_last_n: int = 3,
    cursor_meta: dict | None = None,
) -> None:
    """
    Save a sharded checkpoint atomically.

    Write flow:
      1. All ranks write shards to <path>.tmp  (DCP is collective)
      2. dist.barrier() — wait for all ranks to finish writing
      3. rank-0 renames <path>.tmp → <path>
      4. rank-0 writes .complete sentinel
      5. rank-0 prunes old checkpoints
      6. dist.barrier() — unblock all ranks

    The .complete sentinel ensures maybe_resume() only considers fully
    written checkpoints. A directory without .complete was interrupted.

    Args:
        model:       Distributed-wrapped model (FSDP2 or DDP).
        optimizer:   Optimizer whose state to save.
        step:        Current training step.
        path:        Target directory (will be written atomically).
        extra:       Optional metadata dict merged into meta.json.
        rank:        Global rank of this worker.
        keep_last_n: Number of completed checkpoints to retain.
    """
    tmp_path = path + ".tmp"

    # Clean up any leftover .tmp from a prior interrupted save
    if _is_rank_zero(rank) and os.path.exists(tmp_path):
        shutil.rmtree(tmp_path,ignore_errors=True)
        logger.warning(f"Removed incomplete checkpoint: {tmp_path}")

    if _is_rank_zero(rank):
        Path(tmp_path).mkdir(parents=True, exist_ok=True)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    options = StateDictOptions(full_state_dict=False, cpu_offload=True)
    model_sd = get_model_state_dict(model, options=options)
    optim_sd = get_optimizer_state_dict(model, optimizer, options=options)

    _dcp_save({"model": model_sd}, os.path.join(tmp_path, "model"))
    _dcp_save({"optim": optim_sd}, os.path.join(tmp_path, "optim"))
    _save_rng(tmp_path)

    # All ranks must finish writing before rank-0 renames
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if _is_rank_zero(rank):
        # Atomically replace target with the fully-written tmp
        if os.path.exists(path):
            shutil.rmtree(path)
        os.rename(tmp_path, path)

        # Write meta
        meta: dict = {"step": int(step)}
        if extra:
            meta.update(extra)
        if cursor_meta:
            meta.update(cursor_meta)
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)

        # Write sentinel — this is the last thing written
        open(os.path.join(path, ".complete"), "w").close()

        save_dir = str(Path(path).parent)
        _cleanup_old_checkpoints(save_dir, keep_last_n)
        logger.info(f"Checkpoint saved → {path} (step={step})")

    # Unblock all ranks after rank-0 finishes the rename
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Resume (fix #13 — .complete guard)
# ---------------------------------------------------------------------------

def _drop_unsaved_optimizer_state(optim_sd: dict, optim_path: str) -> set:
    """
    Remove from ``optim_sd`` the parameters the checkpoint holds no optimizer
    state for, and return their names.

    PyTorch optimizers create a parameter's state at its first gradient, so a
    trainable parameter that never received one (a module the forward never
    calls — e.g. an inference-only head, or LoRA on a Linear whose parent reads
    ``.weight`` directly) is absent from the saved state. ``get_optimizer_state_dict``
    on the fresh optimizer initialises state for *every* parameter, and DCP
    then fails on the missing keys. "No state" is the exact saved condition, so
    those parameters resume with no state (``_clear_optimizer_state``).
    """
    import torch.distributed.checkpoint as dcp
    saved = dcp.FileSystemReader(optim_path).read_metadata().state_dict_metadata
    state = optim_sd.get("state", {})
    missing = {fqn for fqn, st in state.items()
               if isinstance(st, dict) and st
               and not any(f"optim.state.{fqn}.{k}" in saved for k in st)}
    partial = {fqn for fqn, st in state.items()
               if fqn not in missing and isinstance(st, dict)
               and not all(f"optim.state.{fqn}.{k}" in saved for k in st)}
    if partial:   # some state keys saved, others not: a different optimizer, not "never stepped"
        raise RuntimeError(
            f"{optim_path}: optimizer state of {len(partial)} parameters has different fields "
            f"than this optimizer expects (e.g. {sorted(partial)[:3]}) — was the checkpoint "
            f"written with another optimizer?")
    for fqn in missing:
        del state[fqn]
    if missing and _rank() == 0:
        logger.warning(
            f"{len(missing)} trainable tensors have no optimizer state in the checkpoint (they "
            f"never received a gradient before it was saved, e.g. {sorted(missing)[:3]}); they "
            f"resume with fresh state, exactly as saved.")
    return missing


def _clear_optimizer_state(model: nn.Module, optimizer: torch.optim.Optimizer, fqns: set) -> None:
    """Undo the zero-step state ``get_optimizer_state_dict`` gave parameters listed in ``fqns``."""
    try:
        from torch.distributed.checkpoint.state_dict import _get_fqns
    except ImportError:  # pragma: no cover — private helper; fall back to wrapper-prefix stripping
        _get_fqns = None
    for name, param in model.named_parameters():
        if _get_fqns is not None:
            names = _get_fqns(model, name)
        else:
            names = {".".join(x for x in name.split(".")
                              if x not in ("module", "_orig_mod", "_checkpoint_wrapped_module",
                                           "_fsdp_wrapped_module"))}
        if names & fqns:
            optimizer.state.pop(param, None)


def maybe_resume(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    save_dir: str,
) -> int:
    """
    Scan save_dir for the latest checkpoint that has a .complete sentinel.
    Load it in-place and return the step to resume from.

     Returns (0, {}) if no valid checkpoint is found (fresh start).
    Returns (step, meta_dict) where meta_dict contains all keys from
    meta.json, including eval_lifecycle/* cursor keys when present.
    """
    if not os.path.isdir(save_dir):
        logger.info("No checkpoint directory found. Starting from step 0.")
        return 0, {}

    candidates = sorted([
        p for p in Path(save_dir).iterdir()
        if p.is_dir()
        and _STEP_RE.search(p.name)
        and (p / ".complete").exists()      # skip partially-written checkpoints
    ], key=lambda p: int(_STEP_RE.search(p.name).group(1)))

    if not candidates:
        logger.info("No valid checkpoints found (missing .complete sentinel). Starting from step 0.")
        return 0,{}

    ckpt_path  = str(candidates[-1])
    start_step = int(_STEP_RE.search(ckpt_path).group(1))
    logger.info(f"Resuming from {ckpt_path} (step {start_step})")

    options  = StateDictOptions(full_state_dict=False, cpu_offload=True)
    model_sd = get_model_state_dict(model, options=options)
    optim_sd = get_optimizer_state_dict(model, optimizer, options=options)

    _dcp_load({"model": model_sd}, os.path.join(ckpt_path, "model"))
    stateless = _drop_unsaved_optimizer_state(optim_sd, os.path.join(ckpt_path, "optim"))
    _dcp_load({"optim": optim_sd}, os.path.join(ckpt_path, "optim"))

    set_model_state_dict(model, model_state_dict=model_sd, options=options)
    # strict=False only for the exactly identified never-stepped parameters:
    # every other parameter's state was checked field by field above, and DCP
    # itself fails on any key the checkpoint lacks.
    set_optimizer_state_dict(
        model,
        optimizers=optimizer,
        optim_state_dict=optim_sd,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True, strict=False)
        if stateless else options,
    )
    if stateless:
        _clear_optimizer_state(model, optimizer, stateless)

    # Read step from meta.json (ground truth)
    meta_path = os.path.join(ckpt_path, "meta.json")
    meta: dict = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        start_step = int(meta.get("step", start_step))

    _restore_rng(ckpt_path)
    logger.info(f"Resume complete — starting from step {start_step}")
    return start_step,meta


# ---------------------------------------------------------------------------
# Legacy save_and_prune wrapper (used by trainer/checkpointing.py)
# ---------------------------------------------------------------------------

def save_and_prune(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    avg_loss: float,
    ckpt_cfg,
    rank: int,
    best_ckpts: list,
) -> list:
    """
    Compatibility wrapper around save_checkpoint used by the training loop.
    Maintains the list of best checkpoints by loss.
    """
    path = _checkpoint_path(ckpt_cfg.save_dir, step)
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=step,
        path=path,
        extra={"avg_loss": float(avg_loss)},
        rank=rank,
        keep_last_n=ckpt_cfg.keep_last_n,
    )

    best_ckpts = best_ckpts + [(avg_loss, path)]
    best_ckpts.sort(key=lambda x: x[0])
    return best_ckpts[:ckpt_cfg.keep_last_n]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_rank_zero(rank: int = 0) -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0
