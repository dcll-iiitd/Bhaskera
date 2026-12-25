"""
bhaskera.trainer.moe
====================
MoE auxiliary loss extraction, load balancing, and expert utilisation
metrics.

Design — fully architecture-agnostic:
  All routing decisions are driven by the ModelProfile populated by
  introspect.py (num_experts, num_shared_experts, experts_per_token).
  No model name or class name is ever checked here.

  The one non-trivial inference is router logit shape.  Different
  architectures emit different tensors in out.router_logits:

    Shape (T, E_total)  — full-vocabulary logits (Mixtral, Qwen2MoE, …)
                          T = tokens, E_total = num_experts (routed only,
                          shared experts have their own paths and are not
                          included in router logits)

    Shape (T, k)        — top-k selected scores only (e.g. Param2)
                          k = experts_per_token

    Shape (T, 1)        — scalar gate (rare; binary MoE)

  Additionally some models wrap each per-layer entry as a tuple
  (logits, indices) instead of a bare tensor.

  _normalize_router_logits() unwraps tuples.
  _infer_logit_kind()        classifies the shape using profile fields.
  _load_balancing_loss_from_logits() picks the right loss formula.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch

from bhaskera.introspect import ModelProfile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal constants — readable labels for logit shape kinds
# ---------------------------------------------------------------------------

_KIND_FULL  = "full"   # (T, num_experts)  — softmax over all experts
_KIND_TOPK  = "topk"   # (T, k)            — scores for selected experts only
_KIND_GATE  = "gate"   # (T, 1)            — scalar gate weight


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WARNED: set = set()


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        logger.warning(msg)


def _normalize_router_logits(router_logits) -> list[torch.Tensor]:
    """
    Return a flat list of Tensors from whatever router_logits contains.

    Handles:
      - tuple/list of Tensors           (standard HF: one tensor per layer)
      - tuple/list of (Tensor, Tensor)  (some models return (logits, indices))
      - a single bare Tensor            (single-layer or already-stacked)
    """
    if isinstance(router_logits, torch.Tensor):
        # Already a single tensor — wrap so callers can always iterate
        return [router_logits.reshape(-1, router_logits.shape[-1])]

    out: list[torch.Tensor] = []
    for item in router_logits:
        if isinstance(item, torch.Tensor):
            out.append(item)
        elif isinstance(item, (tuple, list)) and len(item) > 0:
            # (logits_tensor, indices_tensor) — take logits (first element)
            if isinstance(item[0], torch.Tensor):
                out.append(item[0])
            # else: unrecognised structure, skip silently
    # Flatten to (T, E): some models emit (B, S, E). The loss below averages
    # over dim 0, so leaving S in place inflated the loss by a factor of S.
    return [t.reshape(-1, t.shape[-1]) for t in out]


def _infer_logit_kind(logits: torch.Tensor, profile: ModelProfile) -> str:
    """
    Classify a single per-layer router logit tensor by its last dimension.

    Uses only profile fields (num_experts, num_shared_experts,
    experts_per_token) — no model-name checks.

    Priority:
      1. If last dim == 1                         → _KIND_GATE
      2. If last dim == num_experts (routed only) → _KIND_FULL
      3. If last dim == num_experts + num_shared  → _KIND_FULL
         (some architectures include shared in the gate)
      4. If last dim == experts_per_token         → _KIND_TOPK
      5. Fallback heuristic: small last dim
         (≤ max(experts_per_token * 2, 8))        → _KIND_TOPK
      6. Otherwise                                → _KIND_FULL
         (assume full-vocab; loss func will handle it)
    """
    n = logits.shape[-1]

    if n == 1:
        return _KIND_GATE

    total_routed = profile.num_experts                              # e.g. 64
    total_with_shared = total_routed + profile.num_shared_experts   # e.g. 66
    k = profile.experts_per_token                                   # e.g. 6

    if total_routed > 0 and n == total_routed:
        return _KIND_FULL
    if total_with_shared > 0 and n == total_with_shared:
        return _KIND_FULL
    if k > 0 and n == k:
        return _KIND_TOPK

    # Heuristic for architectures whose profile.experts_per_token was not
    # reliably detected (defaults to 2 in introspect.py).  A small last dim
    # that is clearly not the full expert count → treat as top-k.
    topk_threshold = max(k * 2, 8)
    if total_routed > 0 and n < total_routed and n <= topk_threshold:
        return _KIND_TOPK

    return _KIND_FULL  # safe default for unknown architectures


# ---------------------------------------------------------------------------
# Aux loss extraction (public entry point)
# ---------------------------------------------------------------------------

def extract_aux_loss(
    out, profile: ModelProfile, token_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """
    Pull the auxiliary loss out of the model output.

    Tries well-known attribute names first (so models that compute the loss
    themselves are zero-overhead), then falls back to computing it from
    router logits.  Returns None for dense models.
    """
    if not profile.is_moe:
        return None

    for attr in ("aux_loss", "router_aux_loss", "moe_loss", "load_balancing_loss"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val

    router_logits = getattr(out, "router_logits", None)
    if router_logits is not None:
        return _load_balancing_loss_from_logits(
            router_logits, profile, token_mask,
            router_indices=getattr(out, "router_indices", None))

    return None


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def _load_balancing_loss_from_logits(
    router_logits,
    profile: ModelProfile,
    token_mask: Optional[torch.Tensor] = None,
    router_indices: Optional[list] = None,
) -> Optional[torch.Tensor]:
    """
    Switch-Transformer-style load-balancing loss, averaged across layers.

    For each layer:
        loss_layer = N * sum_i( f_i * P_i )
    where
        f_i = fraction of tokens dispatched to expert i  (no grad)
        P_i = mean routing probability for expert i      (grad)
        N   = number of experts considered in this layer

    f_i comes from the experts the router actually selected when those ids
    are available (``router_indices``, captured from routers that return
    them — sigmoid routers with a correction bias or group limits do not
    select by softmax top-k); otherwise from a top-k of the full logits.

    Top-k-only router outputs ([T, k] scores, no full logits) need the
    selected ids: P_i is then the mean routing weight assigned to expert i.
    Without ids that layer is skipped — a loss built from [T, k] scores
    alone is a constant with zero gradient.
    """
    normalized = _normalize_router_logits(router_logits)
    if not normalized:
        return None

    try:
        per_layer: list[torch.Tensor] = []

        flat_mask = None
        if token_mask is not None:
            flat_mask = token_mask.reshape(-1).to(torch.bool)
        indices = list(router_indices) if router_indices else [None] * len(normalized)
        indices += [None] * (len(normalized) - len(indices))
        for logits, idx in zip(normalized, indices):
            kind = _infer_logit_kind(logits, profile)
            if idx is not None:
                idx = idx.reshape(-1, idx.shape[-1])
                if idx.shape[0] != logits.shape[0]:
                    idx = None
            # Padding tokens are routed too; leaving them in skews both the
            # dispatch fractions and the mean probabilities.
            if flat_mask is not None and logits.shape[0] == flat_mask.numel():
                m = flat_mask.to(logits.device)
                logits = logits[m]
                if idx is not None:
                    idx = idx[m.to(idx.device)]
            logits = logits.float()

            if kind == _KIND_GATE:
                # Scalar gate: single expert per token, nothing to balance
                # across experts — skip contributing to the loss.
                continue

            elif kind == _KIND_FULL:
                # Standard case: softmax over all expert logits, then compute
                # token fractions via a hard top-k mask.
                probs = torch.softmax(logits, dim=-1)           # (T, E)
                n_experts = logits.shape[-1]
                if idx is not None:                             # what the router chose
                    top_idx = idx.to(probs.device).long()
                else:
                    k = min(profile.experts_per_token or 1, n_experts)
                    top_idx = probs.topk(k, dim=-1).indices     # (T, k)
                mask = torch.zeros_like(probs)
                mask.scatter_(1, top_idx, 1.0)                  # (T, E)
                f = mask.mean(dim=0)                            # (E,) no grad
                p = probs.mean(dim=0)                           # (E,) grad
                per_layer.append((f * p).sum() * n_experts)

            elif kind == _KIND_TOPK:
                # Scores for the k selected experts only. The expert each
                # column belongs to is needed: without it every column is
                # "1/k of the dispatch" and the loss is a constant.
                if idx is None:
                    _warn_once("MoE aux loss: router returns only top-k scores and no expert ids; "
                               "load balancing is skipped for those layers.")
                    continue
                n_experts = profile.num_experts or int(idx.max().item()) + 1
                idx = idx.to(logits.device).long()
                # Gate weights the router already turned into probabilities
                # (sigmoid / normalised, all >= 0) are renormalised; raw
                # scores that can be negative are logits → softmax.
                if bool((logits.detach() >= 0).all()):
                    weights = logits / logits.sum(dim=-1, keepdim=True).clamp_min(1e-20)
                else:
                    weights = torch.softmax(logits, dim=-1)                   # (T, k) grad
                P = torch.zeros(logits.shape[0], n_experts, dtype=weights.dtype,
                                device=weights.device).scatter_add(1, idx, weights)
                f = torch.zeros(n_experts, dtype=weights.dtype, device=weights.device)
                f = f.scatter_add(0, idx.reshape(-1),
                                  torch.ones(idx.numel(), dtype=weights.dtype, device=weights.device))
                f = f / max(1, idx.numel())                                   # no grad
                per_layer.append((f * P.mean(dim=0)).sum() * n_experts)

        if not per_layer:
            return None
        return torch.stack(per_layer).mean()

    except Exception as e:
        logger.warning(f"Failed to compute load-balancing loss: {e}")
        return None


def router_z_loss(out, profile: ModelProfile, token_mask: Optional[torch.Tensor] = None
                  ) -> Optional[torch.Tensor]:
    """
    ST-MoE router z-loss: mean over layers of mean_t(logsumexp(router_logits_t)^2).

    Keeps router logits small (fp32/bf16 routing stays numerically stable).
    Needs full router logits ([T, num_experts]); returns None otherwise.
    """
    if not profile.is_moe:
        return None
    logits_list = _normalize_router_logits(getattr(out, "router_logits", None) or [])
    flat_mask = token_mask.reshape(-1).to(torch.bool) if token_mask is not None else None
    per_layer = []
    for logits in logits_list:
        if profile.num_experts and logits.shape[-1] != profile.num_experts:
            continue
        if flat_mask is not None and logits.shape[0] == flat_mask.numel():
            logits = logits[flat_mask.to(logits.device)]
        if logits.numel():
            per_layer.append(torch.logsumexp(logits.float(), dim=-1).pow(2).mean())
    return torch.stack(per_layer).mean() if per_layer else None


# ---------------------------------------------------------------------------
# Expert utilisation metrics (for W&B / MLflow logging)
# ---------------------------------------------------------------------------

def compute_expert_utilization(out, profile: ModelProfile) -> dict:
    """
    Compute per-expert load metrics from router logits.

    Returns a dict of scalars ready to pass to a logger:
        expert/load_max, expert/load_min, expert/load_std,
        expert/imbalance_ratio  (max/min, omitted when min == 0)

    Architecture-agnostic: uses _normalize_router_logits and
    _infer_logit_kind so it works for any model in ModelProfile.
    """
    metrics: dict = {}
    router_logits = getattr(out, "router_logits", None)
    if router_logits is None:
        return metrics

    try:
        normalized = _normalize_router_logits(router_logits)
        all_loads: list[torch.Tensor] = []

        for logits in normalized:
            kind = _infer_logit_kind(logits, profile)
            if kind == _KIND_GATE:
                continue

            probs = torch.softmax(logits.float(), dim=-1)       # (T, E or k)
            n_cols = logits.shape[-1]
            k = min(profile.experts_per_token or 1, n_cols)

            if kind == _KIND_FULL:
                top_idx = probs.topk(k, dim=-1).indices
                mask = torch.zeros_like(probs)
                mask.scatter_(1, top_idx, 1.0)
                all_loads.append(mask.sum(dim=0))               # (E,)
            else:  # _KIND_TOPK
                # Every token activates all k columns equally
                all_loads.append(
                    torch.ones(n_cols, dtype=probs.dtype, device=probs.device)
                    * probs.shape[0]                            # count = T
                )

        if not all_loads:
            return metrics

        avg_load = torch.stack(all_loads).mean(dim=0)
        total = avg_load.sum()
        if total <= 0:
            return metrics

        util = avg_load / total
        metrics["expert/load_max"] = util.max().item()
        metrics["expert/load_min"] = util.min().item()
        metrics["expert/load_std"] = util.std().item()
        min_val = util.min().item()
        if min_val > 0:
            metrics["expert/imbalance_ratio"] = util.max().item() / min_val

    except Exception as e:
        logger.debug(f"Expert utilisation computation failed: {e}")

    return metrics


# ---------------------------------------------------------------------------
# Router-logit capture (replaces output_router_logits=True)
# ---------------------------------------------------------------------------

class RouterLogitsCollector:
    """
    Capture per-layer router logits with forward hooks on the router modules
    that introspect.py identified structurally (``profile.router_module_names``).

    Why not ``output_router_logits=True``: that flag makes the HF model
    compute its own load-balancing loss inside forward, and the shared HF
    implementation (copied into Mixtral / Qwen2-MoE / OLMoE / ...) slices
    ``tokens_per_expert[:, E * device_index : ...]`` when an attention mask
    is given — an empty slice, and a crash, on every GPU except cuda:0. It
    also duplicates the aux computation Bhaskera does anyway. Capturing the
    router outputs directly works for every architecture (bare ``[T, E]``
    logits or tuple-returning gates) and lets Bhaskera mask padding.

    Hooks only record while armed (``with collector.capture():``), which the
    loop wraps around the forward call only — activation-checkpoint
    recompute during backward re-runs the routers and must not append.
    """

    def __init__(self, model: torch.nn.Module, profile: ModelProfile) -> None:
        self.profile = profile
        self.logits: list[torch.Tensor] = []
        self.indices: list = []          # selected expert ids per layer (None if not exposed)
        self._armed = False
        self._handles = []
        routers = tuple(profile.router_module_names)
        for name, mod in model.named_modules():
            if any(name == r or name.endswith("." + r) for r in routers):
                self._handles.append(mod.register_forward_hook(self._hook))
                mod._bhaskera_router_hook = self._hook  # for fused fp32 routing
        self.num_routers = len(self._handles)

    def _hook(self, module, args, output) -> None:
        if not self._armed:
            return
        E = self.profile.num_experts
        cands = [output] if isinstance(output, torch.Tensor) else [
            t for t in (output if isinstance(output, (tuple, list)) else ())
            if isinstance(t, torch.Tensor)
        ]
        logits = next((t for t in cands if t.is_floating_point() and t.dim() >= 2
                       and (E == 0 or t.shape[-1] == E)), None)
        idx = None
        if logits is None:
            # Top-k-only routers return (ids, weights) for the experts they
            # chose and no full logits (sigmoid routers with a correction
            # bias, group-limited top-k). Keep the weights only when ids of
            # the same shape come with them — the loss needs both.
            ints = [t for t in cands if not t.is_floating_point() and t.dim() >= 1 and t.numel()]
            for w in (t for t in cands if t.is_floating_point() and t.dim() >= 1 and t.numel()):
                idx = next((t for t in ints if t.shape == w.shape), None)
                if idx is not None and w.shape[-1] < max(E, 2):
                    logits = w if w.dim() >= 2 else w.unsqueeze(-1)
                    idx = idx if idx.dim() >= 2 else idx.unsqueeze(-1)
                    break
                idx = None
            if logits is None:
                return
        rows = logits.reshape(-1, logits.shape[-1]).shape[0]
        # Routers that return the experts they chose (tuple outputs): keep the
        # ids so the load-balancing loss counts real dispatch.
        if idx is None:
            idx = next((t for t in cands if not t.is_floating_point() and t.dim() >= 1
                        and t.numel() and t.numel() % rows == 0
                        and t.numel() // rows <= max(E, 1)
                        and t.numel() // rows >= 1), None)
        self.logits.append(logits.reshape(-1, logits.shape[-1]))
        self.indices.append(None if idx is None else idx.reshape(rows, -1).detach())

    def capture(self):
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            self.logits = []
            self.indices = []
            self._armed = True
            try:
                yield self
            finally:
                self._armed = False
        return _ctx()

    def as_output(self):
        """Duck-typed stand-in for a model output carrying router_logits."""
        import types
        return types.SimpleNamespace(router_logits=list(self.logits),
                                     router_indices=list(self.indices))
