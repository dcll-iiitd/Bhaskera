"""
Muon optimizer plugin (hybrid Muon + AdamW), FSDP2- and MoE-aware.

Muon — MomentUm Orthogonalized by Newton-Schulz (K. Jordan et al., 2024,
https://kellerjordan.github.io/posts/muon/) — updates each weight *matrix*
with the orthogonalised momentum: the momentum's singular values are pushed
towards 1 by a quintic Newton-Schulz iteration, so every direction in the
update gets a similar step. Liu et al., "Muon is Scalable for LLM Training"
(Moonlight, 2025, arXiv:2502.16982) made it a drop-in for AdamW at scale by
(a) adding decoupled weight decay and (b) scaling each update to the RMS an
AdamW update would have (0.2·√max(rows, cols)), so AdamW's learning rate and
weight decay carry over unchanged. That is the default here.

What this plugin adds over ``torch.optim.Muon``:

* **Hybrid**: Muon only for hidden-layer matrices; embeddings, the LM head
  and 1-D parameters (norms, biases) use AdamW in the same optimizer, as
  in both papers. ``torch.optim.Muon`` rejects anything that is not 2-D.
* **MoE expert stacks** ``[E, out, in]`` are orthogonalised per expert
  (batched Newton-Schulz), not as one flattened matrix.
* **FSDP2**: parameters and gradients are DTensors sharded on dim 0, but
  orthogonalisation needs the whole matrix. Each rank keeps its momentum
  shard, gathers the full momentum-updated matrix, runs Newton-Schulz and
  keeps its own shard of the result (``distribute_tensor(...,
  src_data_rank=None)`` — no extra communication). The gather adds one
  all-gather of the trainable matrices per step, and the Newton-Schulz
  work is repeated on every rank; that is the price of exactness without
  re-sharding. Under DDP / single GPU no gather is needed.

Config::

    plugins:
      optimizers: ["bhaskera.plugins.optimizers.muon"]
    training:
      lr: 2.0e-4                       # same as you would use for AdamW
      weight_decay: 0.1
      optimizer:
        backend: plugin
        name: muon
        kwargs:
          momentum: 0.95               # Muon (matrices)
          nesterov: true
          ns_steps: 5
          adjust_lr: match_adamw       # or "original": lr·√max(1, rows/cols), use lr≈0.02
          adamw_betas: [0.9, 0.95]     # AdamW part (embeddings, head, 1-D)
          adamw_eps: 1.0e-8
"""
from __future__ import annotations

import math

import torch
from torch.optim.optimizer import Optimizer

from bhaskera.trainer.optimizer_registry import register_optimizer

from ._common import kwarg, local, split_params

_NS_COEFFS = (3.4445, -4.7750, 2.0315)   # quintic iteration from Jordan et al.


def zeropower_via_newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Approximate U·Vᵀ of g = U·S·Vᵀ (orthogonalise) for a matrix or a batch of
    matrices ``[..., m, n]``. Runs in bf16 like the reference implementation.
    """
    a, b, c = _NS_COEFFS
    x = g.to(torch.bfloat16)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = x @ x.mT
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if transposed:
        x = x.mT
    return x


def _full(t: torch.Tensor):
    """(full tensor, mesh, placements) — mesh is None for ordinary tensors."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:                     # very old torch
        DTensor = ()
    if DTensor and isinstance(t, DTensor):
        return t.full_tensor(), t.device_mesh, t.placements
    return t, None, None


def _like(full: torch.Tensor, mesh, placements) -> torch.Tensor:
    if mesh is None:
        return full
    from torch.distributed.tensor import distribute_tensor
    # Every rank holds the identical full result: slice locally, no comms.
    return distribute_tensor(full, mesh, placements, src_data_rank=None)


class Muon(Optimizer):
    """Hybrid Muon (``use_muon=True`` groups) + AdamW (other groups)."""

    def __init__(self, param_groups, lr: float = 2e-4, weight_decay: float = 0.1,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 adjust_lr: str = "match_adamw", adamw_betas=(0.9, 0.95), adamw_eps: float = 1e-8):
        if adjust_lr not in ("match_adamw", "original"):
            raise ValueError("adjust_lr must be 'match_adamw' or 'original'")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, adjust_lr=adjust_lr, betas=tuple(adamw_betas),
                        eps=adamw_eps, use_muon=False)
        super().__init__(param_groups, defaults)

    @staticmethod
    def _scale(shape, mode: str) -> float:
        rows, cols = shape[-2], shape[-1]
        if mode == "match_adamw":
            return 0.2 * math.sqrt(max(rows, cols))
        return math.sqrt(max(1.0, rows / cols))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["use_muon"]:
                mu = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(p.grad)
                    u = p.grad.add(buf, alpha=mu) if group["nesterov"] else buf
                    full, mesh, placements = _full(u)
                    o = zeropower_via_newton_schulz(full.float(), steps=group["ns_steps"]).to(p.dtype)
                    o = _like(o, mesh, placements)
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(o, alpha=-lr * self._scale(full.shape, group["adjust_lr"]))
            else:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    g, w = local(p.grad), local(p)
                    m, v = local(state["exp_avg"]), local(state["exp_avg_sq"])
                    m.lerp_(g, 1 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    denom = (v / (1 - beta2 ** t)).sqrt_().add_(group["eps"])
                    if wd:
                        w.mul_(1.0 - lr * wd)
                    w.addcdiv_(m, denom, value=-lr / (1 - beta1 ** t))
        return loss


@register_optimizer("muon")
def build_muon(model, train_cfg):
    wd = kwarg(train_cfg, "weight_decay", 0.1)
    groups = split_params(model, wd)
    param_groups = [dict(g, use_muon=True) for g in groups["matrix"]] + groups["embed"] + groups["vector"]
    return Muon(
        param_groups,
        lr=kwarg(train_cfg, "lr", 2e-4),
        weight_decay=wd,
        momentum=kwarg(train_cfg, "momentum", 0.95),
        nesterov=kwarg(train_cfg, "nesterov", True),
        ns_steps=kwarg(train_cfg, "ns_steps", 5),
        adjust_lr=kwarg(train_cfg, "adjust_lr", "match_adamw"),
        adamw_betas=kwarg(train_cfg, "adamw_betas", (0.9, 0.95)),
        adamw_eps=kwarg(train_cfg, "adamw_eps", 1e-8),
    )
