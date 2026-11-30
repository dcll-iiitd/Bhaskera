"""
Shared helpers for the optimizer plugins.

Parameter roles are found structurally (``get_input_embeddings`` /
``get_output_embeddings`` and tensor rank), never by parameter name, so the
same plugin works for every architecture Bhaskera loads — dense, MoE with
stacked experts, PEFT-wrapped or not.
"""
from __future__ import annotations

from typing import Any

import torch


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "module", model)          # DDP


def embedding_param_ids(model: torch.nn.Module) -> set[int]:
    """ids of the input-embedding and output-head parameters (tied or not)."""
    base = _unwrap(model)
    ids: set[int] = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            mod = getattr(base, getter)()
        except Exception:
            mod = None
        if mod is not None:
            ids.update(id(p) for p in mod.parameters())
    return ids


def split_params(model: torch.nn.Module, weight_decay: float) -> dict[str, list[dict[str, Any]]]:
    """
    Trainable parameters by role:

    * ``matrix``  — ≥ 2-D hidden-layer weights (attention / MLP projections,
      MoE expert stacks [E, out, in]); weight decay applies.
    * ``embed``   — input embedding and LM head; weight decay applies.
    * ``vector``  — 1-D parameters (norm gains, biases, router biases); no decay.
    """
    emb = embedding_param_ids(model)
    matrix, embed, vector = [], [], []
    for p in _unwrap(model).parameters():
        if not p.requires_grad:
            continue
        if id(p) in emb:
            embed.append(p)
        elif p.ndim >= 2:
            matrix.append(p)
        else:
            vector.append(p)
    return {
        "matrix": [{"params": matrix, "weight_decay": weight_decay}] if matrix else [],
        "embed": [{"params": embed, "weight_decay": weight_decay}] if embed else [],
        "vector": [{"params": vector, "weight_decay": 0.0}] if vector else [],
    }


def kwarg(train_cfg, name: str, default: Any) -> Any:
    """Plugin kwargs from ``training.optimizer.kwargs``, falling back to ``training.<name>``."""
    kw = getattr(getattr(train_cfg, "optimizer", None), "kwargs", None) or {}
    if name in kw:
        return kw[name]
    return getattr(train_cfg, name, default) if name in ("lr", "weight_decay") else default


def local(t: torch.Tensor) -> torch.Tensor:
    """
    The local shard of a DTensor (a view: in-place updates write through),
    or the tensor itself. Element-wise optimizer math on local shards avoids
    DTensor's per-operation dispatch overhead; keep optimizer *state* created
    with ``zeros_like(param)`` so it stays a DTensor and checkpoints (DCP)
    save it sharded like torch's own optimizers do.
    """
    to_local = getattr(t, "to_local", None)
    return to_local() if callable(to_local) else t
