"""
AdEMAMix optimizer plugin.

Pagliardini, Ablin & Grangier, "The AdEMAMix Optimizer: Better, Faster,
Older" (2024, arXiv:2409.03137). Adam keeps one EMA of gradients, which
cannot both react to recent gradients (small β₁) and keep using old ones
(large β). AdEMAMix keeps two: a fast EMA (β₁) and a slow EMA (β₃ ≈ 0.9999)
and steps along their mixture::

    m1 = β₁·m1 + (1−β₁)·g          (bias-corrected)
    m2 = β₃·m2 + (1−β₃)·g          (not bias-corrected)
    ν  = β₂·ν  + (1−β₂)·g²         (bias-corrected)
    θ ← θ − lr·[(m̂1 + α·m2) / (√ν̂ + ε) + λ·θ]

The paper reports that models trained with it forget the training data more
slowly and reach a given loss with substantially fewer tokens. α and β₃ are
warmed up over ``warmup_steps`` (α linearly, β₃ via the paper's schedule on
the half-life) to keep early training stable. Element-wise only, so it works
unchanged on FSDP2's sharded DTensors and under DDP. Memory: one more
optimizer state than AdamW.

Config::

    plugins:
      optimizers: ["bhaskera.plugins.optimizers.ademamix"]
    training:
      optimizer:
        backend: plugin
        name: ademamix
        kwargs:
          lr: 2.0e-4
          betas: [0.9, 0.999, 0.9999]
          alpha: 5.0
          warmup_steps: 0              # α / β₃ warm-up; the paper uses the full run length
          weight_decay: 0.1
"""
from __future__ import annotations

import math

import torch
from torch.optim.optimizer import Optimizer

from bhaskera.trainer.optimizer_registry import register_optimizer

from ._common import kwarg, local, split_params


def _alpha_at(step: int, alpha: float, warmup: int) -> float:
    return alpha if not warmup else min(step * alpha / warmup, alpha)


def _beta3_at(step: int, beta_start: float, beta3: float, warmup: int) -> float:
    """Half-life-linear schedule from β_start (= β₁) to β₃ (paper, Appendix A)."""
    if not warmup:
        return beta3
    frac = min(step / warmup, 1.0)
    log_s, log_e = math.log(beta_start), math.log(beta3)
    return min(math.exp(log_s * log_e / ((1 - frac) * log_e + frac * log_s)), beta3)


class AdEMAMix(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999, 0.9999), alpha: float = 5.0,
                 warmup_steps: int = 0, eps: float = 1e-8, weight_decay: float = 0.0):
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0 or not 0.0 <= betas[2] < 1.0:
            raise ValueError(f"invalid betas {betas}")
        defaults = dict(lr=lr, betas=tuple(betas), alpha=alpha, warmup_steps=warmup_steps,
                        eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3_final = group["betas"]
            lr, wd, eps, warm = group["lr"], group["weight_decay"], group["eps"], group["warmup_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["m1"] = torch.zeros_like(p)
                    state["m2"] = torch.zeros_like(p)
                    state["nu"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                alpha = _alpha_at(t, group["alpha"], warm)
                b3 = _beta3_at(t, b1, b3_final, warm)
                # element-wise: work on local shards (FSDP2 DTensors) directly
                g, w = local(p.grad), local(p)
                m1, m2, nu = local(state["m1"]), local(state["m2"]), local(state["nu"])
                m1.lerp_(g, 1 - b1)
                m2.lerp_(g, 1 - b3)
                nu.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (nu / (1 - b2 ** t)).sqrt_().add_(eps)
                update = (m1 / (1 - b1 ** t)).add_(m2, alpha=alpha).div_(denom)
                if wd:
                    w.mul_(1 - lr * wd)
                w.add_(update, alpha=-lr)
        return loss


@register_optimizer("ademamix")
def build_ademamix(model, train_cfg):
    wd = kwarg(train_cfg, "weight_decay", 0.0)
    g = split_params(model, wd)
    return AdEMAMix(
        g["matrix"] + g["embed"] + g["vector"],
        lr=kwarg(train_cfg, "lr", 1e-3),
        betas=tuple(kwarg(train_cfg, "betas", (0.9, 0.999, 0.9999))),
        alpha=kwarg(train_cfg, "alpha", 5.0),
        warmup_steps=kwarg(train_cfg, "warmup_steps", 0),      # optimizer.kwargs only, not training.warmup_steps
        eps=kwarg(train_cfg, "eps", 1e-8),
        weight_decay=wd,
    )
