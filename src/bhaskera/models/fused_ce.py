"""
bhaskera.models.fused_ce
========================
Fused linear + cross-entropy for any HF causal LM, without touching the
model's own forward.

Why: a causal LM's forward materialises ``logits = lm_head(h)`` as a
``[B, T, vocab]`` tensor (often upcast to fp32 — e.g. 4 GB for B=4,
T=2048, V=128k) before computing CE.  For MoE models the backbone is
cheap per token, so this head is a large share of activation memory and
step time.  Liger's model-specific patches fix it only for model types
Liger knows; remote-code models get nothing.

How (architecture-agnostic): the output embedding found via the standard
HF ``get_output_embeddings()`` API gets a subclass whose ``forward``,
*only while the training loop has armed it with labels*, returns the
scalar mean CE computed chunk-wise (Liger's fused kernel when available,
otherwise a chunked + checkpointed pure-PyTorch path).  The loop calls the
model with ``labels=None`` so the model skips its own loss, and reads the
loss from ``out.logits``.  Everywhere else (validation, generation) the
head behaves exactly like the original ``nn.Linear``.

Because the head runs inside the model's forward, FSDP2 has its weight
unsharded exactly as for the native path — no wrapper changes needed.
"""
from __future__ import annotations

import contextlib
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Config attributes that post-process logits between lm_head and the loss.
# If any is set, returning a loss from lm_head would skip that step.
_LOGIT_POSTPROCESS_ATTRS = (
    "final_logit_softcapping", "logit_scale", "logits_scaling", "output_multiplier_scale",
)
_CHUNK_TOKENS = 4096


class _FusedCEHead(nn.Linear):
    """nn.Linear whose forward returns a CE loss while labels are armed."""

    _bhaskera_labels: Optional[torch.Tensor] = None
    _bhaskera_reduction: str = "mean"

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        labels = self._bhaskera_labels
        if labels is None:
            return super().forward(hidden)
        # Causal shift identical to HF ForCausalLMLoss: predict t+1 from t.
        h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        y = labels[..., 1:].reshape(-1).to(h.device)
        return _linear_ce(h, self.weight, self.bias, y, self._bhaskera_reduction)


def _linear_ce(h, weight, bias, y, reduction: str = "mean") -> torch.Tensor:
    """CE of ``h @ weight.T (+ bias)`` against ``y`` without materialising all logits;
    ``reduction`` "mean" (over non-ignored targets) or "sum"."""
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (
            LigerFusedLinearCrossEntropyLoss,
        )
        return LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction=reduction)(
            weight, h, y, bias,
        )
    except ImportError:
        pass
    # Pure-PyTorch fallback: per-chunk logits are recomputed in backward, so
    # only one chunk of [chunk, vocab] fp32 logits is ever alive.
    from torch.utils.checkpoint import checkpoint

    def _chunk_loss(hc, yc):
        logits = F.linear(hc, weight, bias).float()
        return F.cross_entropy(logits, yc, ignore_index=-100, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for hc, yc in zip(h.split(_CHUNK_TOKENS), y.split(_CHUNK_TOKENS)):
        total = total + checkpoint(_chunk_loss, hc, yc, use_reentrant=False)
    if reduction == "sum":
        return total
    return total / (y != -100).sum().clamp_min(1)


def _unwrap(model: nn.Module) -> nn.Module:
    # DDP keeps the real model under .module; PEFT exposes HF API passthrough.
    return getattr(model, "module", model)


def find_head(model: nn.Module) -> Optional[nn.Module]:
    m = _unwrap(model)
    getter = getattr(m, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def fused_ce_blocker(model: nn.Module, cfg) -> Optional[str]:
    """Why Bhaskera's fused linear-CE head cannot be used on this model (None if it can)."""
    if not getattr(cfg.model, "fused_linear_ce", True):
        return "model.fused_linear_ce is false"
    head = find_head(model)
    # nn.Linear or a subclass that keeps nn.Linear's forward (e.g. Megatron-
    # style ColumnParallelLinear stand-ins that only change extra_repr).
    if not (isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward):
        return (f"output embedding is {type(head).__name__ if head is not None else None}, "
                "not an nn.Linear with the standard forward")
    config = getattr(_unwrap(model), "config", None)
    for attr in _LOGIT_POSTPROCESS_ATTRS:
        v = getattr(config, attr, None)
        if v not in (None, 0, 1, 1.0, False):
            return f"config.{attr}={v} post-processes logits"
    return None


def maybe_enable_fused_ce(model: nn.Module, cfg) -> bool:
    """Swap the LM head to the fused-CE subclass when it is safe to do so."""
    reason = fused_ce_blocker(model, cfg)
    if reason is not None:
        if getattr(cfg.model, "fused_linear_ce", True):
            logger.info(f"Fused linear-CE skipped: {reason}.")
        return False
    head = find_head(model)
    head.__class__ = _FusedCEHead
    logger.info("Fused linear-CE enabled on the LM head (no [B, T, vocab] logits in training).")
    return True


@contextlib.contextmanager
def labels_for(model: nn.Module, labels: torch.Tensor, reduction: str = "mean"):
    """Arm the fused head with ``labels`` (and the loss reduction) for exactly one forward."""
    # PEFT's modules_to_save wraps the head in a container holding copies;
    # arm every fused head underneath so whichever copy is active sees it.
    heads = [m for m in find_head(model).modules() if isinstance(m, _FusedCEHead)]
    for h in heads:
        h._bhaskera_labels = labels
        h._bhaskera_reduction = reduction
    try:
        yield
    finally:
        for h in heads:
            h._bhaskera_labels = None
            h._bhaskera_reduction = "mean"
