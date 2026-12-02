"""
bhaskera.trainer.optim
======================
Optimizer and LR-scheduler factories.
Changes vs v1:
  * Pluggable Optimizer System (Registry, Torch Native, or Default)
  * Parameter grouping: weight_decay applied only to 2-D+ tensors
    (i.e. not to bias / LayerNorm / embeddings), following the standard
    GPT training recipe.
"""
from __future__ import annotations

import logging
import math

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from .optimizer_registry import OPTIMIZER_REGISTRY

logger = logging.getLogger(__name__)


def _get_default_param_groups(model: torch.nn.Module, weight_decay: float):
    """Heuristic: 2-D+ params -> decay; 1-D (bias, LN gain, etc.) -> no decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: torch.nn.Module, train_cfg) -> torch.optim.Optimizer:
    """
    Builds the optimizer based on the specified backend (default, torch, plugin).
    """
    opt_cfg = getattr(train_cfg, "optimizer", None)
    
    # Backward compatibility safeguard
    if opt_cfg is None or opt_cfg.backend == "default":
        param_groups = _get_default_param_groups(model, train_cfg.weight_decay)
        fused = torch.cuda.is_available()
        
        if dist.is_initialized() and dist.get_rank() == 0:
            logger.info("Optimizer: AdamW (Default) | Source: bhaskera.trainer.optim")
            
        # training.optimizer.kwargs (betas, eps, lr, weight_decay, ...) apply to
        # the default AdamW too; they were silently ignored before.
        kw = dict(getattr(opt_cfg, "kwargs", None) or {}) if opt_cfg is not None else {}
        if "weight_decay" in kw:
            param_groups[0]["weight_decay"] = float(kw.pop("weight_decay"))   # the >= 2-D group
        if "betas" in kw:
            kw["betas"] = tuple(kw["betas"])
        kw.setdefault("lr", train_cfg.lr)
        kw.setdefault("betas", (0.9, 0.95))
        kw.setdefault("fused", fused)
        return AdamW(param_groups, **kw)

    elif opt_cfg.backend == "torch":
        cls_name = opt_cfg.class_name
        if not cls_name or not hasattr(torch.optim, cls_name):
            available = [n for n in dir(torch.optim) if isinstance(getattr(torch.optim, n), type) and issubclass(getattr(torch.optim, n), torch.optim.Optimizer)]
            raise ValueError(
                f"Unknown torch optimizer '{cls_name}'.\nAvailable optimizers:\n  " + 
                "\n  ".join(available)
            )
            
        opt_cls = getattr(torch.optim, cls_name)
        weight_decay = opt_cfg.kwargs.get("weight_decay", train_cfg.weight_decay)
        param_groups = _get_default_param_groups(model, weight_decay)
        
        if dist.is_initialized() and dist.get_rank() == 0:
            logger.info(f"Optimizer: {cls_name} | Source: torch.optim")
            
        # Filter out weight_decay from kwargs to prevent double-passing
        kwargs = {k: v for k, v in opt_cfg.kwargs.items() if k != "weight_decay"}
        
        # Fallback to train_cfg.lr if not strictly defined in kwargs
        if "lr" not in kwargs:
            kwargs["lr"] = train_cfg.lr
            
        return opt_cls(param_groups, **kwargs)

    elif opt_cfg.backend == "plugin":
        name = opt_cfg.name
        if not name or name not in OPTIMIZER_REGISTRY:
            available = list(OPTIMIZER_REGISTRY.keys())
            raise ValueError(
                f"Unknown plugin optimizer '{name}'.\nAvailable optimizers:\n  " + 
                "\n  ".join(available)
            )
            
        builder_fn = OPTIMIZER_REGISTRY[name]
        # In case the plugin builder needs the full train_cfg context
        result = builder_fn(model, train_cfg)
        
        if dist.is_initialized() and dist.get_rank() == 0:
            module_source = builder_fn.__module__
            logger.info(f"Optimizer: {name} | Source: plugin | Module: {module_source}")

        # Support returning (param_groups, optimizer) if users implement advanced grouping
        if isinstance(result, tuple) and len(result) == 2:
            return result[1]
        return result

    else:
        raise ValueError(f"Unknown optimizer backend: {opt_cfg.backend}")


def _lr_factor(step: int, warmup_steps: int, max_steps: int) -> float:
    """Linear warm-up from 0.1% to 100% over ``warmup_steps``, then cosine to 0 at ``max_steps``."""
    if warmup_steps > 0 and step < warmup_steps:
        return 1e-3 + (1.0 - 1e-3) * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg, start_step: int = 0) -> LRScheduler:
    """
    Linear warm-up -> cosine decay, as a closed-form function of the step.

    ``start_step`` positions the schedule after a checkpoint resume, so step N
    gets the same learning rate whether or not the run was interrupted. (The
    previous chained LinearLR -> CosineAnnealingLR restarted at step 0 on
    resume — re-warming and replaying the whole schedule.)
    """
    warmup = max(0, int(train_cfg.warmup_steps))
    total = int(train_cfg.max_steps)
    factor = lambda s: _lr_factor(s, warmup, total)   # noqa: E731
    sched = LambdaLR(optimizer, factor)
    if start_step:
        sched.last_epoch = int(start_step)
        for group, base in zip(optimizer.param_groups, sched.base_lrs):
            group["lr"] = base * factor(int(start_step))
        sched._last_lr = [g["lr"] for g in optimizer.param_groups]
    return sched