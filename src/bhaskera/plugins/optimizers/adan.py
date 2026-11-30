"""
Adan optimizer plugin.

Xie, Zhou, Li, Lin & Yan, "Adan: Adaptive Nesterov Momentum Algorithm for
Faster Optimizing Deep Models" (IEEE TPAMI 2024, arXiv:2208.06677). Adan
estimates Nesterov momentum without the extra gradient evaluation at an
extrapolated point, by tracking the *difference* between consecutive
gradients::

    d  = g_k − g_{k−1}
    m  = β₁·m + (1−β₁)·g
    v  = β₂·v + (1−β₂)·d
    n  = β₃·n + (1−β₃)·(g + β₂·d)²
    θ ← θ − lr · (m̂ + β₂·v̂) / (√n̂ + ε)      then decoupled weight decay

The update rule follows the authors' reference implementation
(github.com/sail-sg/Adan), including its β convention: ``betas`` are the
EMA *retention* factors (default 0.98, 0.92, 0.99). The paper reports
strong results across vision and language models and tolerance to large
learning rates. Element-wise only, so it works unchanged on FSDP2's sharded
DTensors and under DDP. Memory: two more optimizer states than AdamW (the
previous gradient and the gradient-difference EMA).

Config::

    plugins:
      optimizers: ["bhaskera.plugins.optimizers.adan"]
    training:
      optimizer:
        backend: plugin
        name: adan
        kwargs:
          lr: 2.0e-4
          betas: [0.98, 0.92, 0.99]
          weight_decay: 0.02
          no_prox: false               # false: proximal weight decay as in the paper
"""
from __future__ import annotations

import math

import torch
from torch.optim.optimizer import Optimizer

from bhaskera.trainer.optimizer_registry import register_optimizer

from ._common import kwarg, local, split_params


class Adan(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.98, 0.92, 0.99), eps: float = 1e-8,
                 weight_decay: float = 0.0, no_prox: bool = False):
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"invalid betas {betas}")
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, no_prox=no_prox)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3 = group["betas"]
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_diff"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["pre_grad"] = p.grad.clone()     # first step: d = 0
                state["step"] += 1
                t = state["step"]
                # element-wise: work on local shards (FSDP2 DTensors) directly
                g, w = local(p.grad), local(p)
                m, v, n = local(state["exp_avg"]), local(state["exp_avg_diff"]), local(state["exp_avg_sq"])
                pre = local(state["pre_grad"])
                diff = g - pre
                corr = g + b2 * diff
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).add_(diff, alpha=1 - b2)
                n.mul_(b3).addcmul_(corr, corr, value=1 - b3)
                denom = (n.sqrt() / math.sqrt(1 - b3 ** t)).add_(eps)
                update = (m / (1 - b1 ** t)).add_(v, alpha=b2 / (1 - b2 ** t)).div_(denom)
                if group["no_prox"]:
                    w.mul_(1 - lr * wd)
                    w.add_(update, alpha=-lr)
                else:
                    w.add_(update, alpha=-lr)
                    w.div_(1 + lr * wd)
                pre.copy_(g)
        return loss


@register_optimizer("adan")
def build_adan(model, train_cfg):
    wd = kwarg(train_cfg, "weight_decay", 0.02)
    g = split_params(model, wd)
    return Adan(
        g["matrix"] + g["embed"] + g["vector"],
        lr=kwarg(train_cfg, "lr", 1e-3),
        betas=tuple(kwarg(train_cfg, "betas", (0.98, 0.92, 0.99))),
        eps=kwarg(train_cfg, "eps", 1e-8),
        weight_decay=wd,
        no_prox=kwarg(train_cfg, "no_prox", False),
    )
