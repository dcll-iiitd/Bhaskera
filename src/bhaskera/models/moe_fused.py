"""
bhaskera.models.moe_fused
=========================
Architecture-agnostic grouped-GEMM execution for MoE blocks.

Why this exists
---------------
Every HF / remote-code MoE block we have looked at runs its experts in a
Python loop: ``for e in experts: y[mask_e] = expert(x[mask_e])``.  With 64
experts x 20+ layers that is >1000 tiny GEMMs per forward, each preceded
by a boolean-mask ``nonzero`` (a GPU->host sync), and FSDP / activation
checkpointing were additionally applied per expert.  GPU utilisation is
dominated by launch latency and syncs, not math.

The fix (same idea as Megatron's ``moe_grouped_gemm`` + ``moe_permute_fusion``)
is to sort the (token, expert) assignments by expert once, then run ONE
grouped GEMM per projection over all experts (``torch._grouped_mm``, sm90+),
then un-permute.  Zero host syncs, three kernels instead of thousands.

How it stays model-agnostic
---------------------------
Nothing here knows any model, class, or attribute name.  For each MoE block
(the parent of an experts container found by ``introspect.py``) we infer a
*plan* empirically and then VERIFY it:

  1. Expert MLP form — structural: direct ``nn.Linear`` children that read
     ``hidden`` (1 = plain MLP, 2 = gated) and one that writes ``hidden``.
     The activation and which in-projection is the gate are found by trying
     candidates against ``expert(x)`` on a random probe.
  2. Router — the sibling the introspector already flagged as router.  If it
     returns a bare ``[T, E]`` tensor we search a small space of routing
     rules (softmax / sigmoid, top-k, renormalise, scaling factor).  If it
     returns a tuple (DeepSeek-style gates that already did top-k, expert
     bias, grouped routing, ...) we pick the ``[T, k]`` index / weight
     tensors out of it by dtype and shape and reuse them verbatim — the
     model's own routing semantics are preserved exactly.
  3. Shared experts — any other parameter-bearing sibling; composition
     (absent / added / sigmoid-gated) is searched.
  4. Output structure — the original output is walked and every non-hidden
     tensor leaf is matched (by value) to one of the router outputs, so the
     fused forward returns exactly what the decoder layer and the HF
     ``router_logits`` plumbing expect.

The candidate plan is accepted only if the fused forward reproduces the
original block's output on a random probe.  Anything that does not match is
left on its native forward with a warning — correctness never depends on a
guess.

State-dict note
---------------
The experts ``nn.ModuleList`` is replaced by a ``FusedExperts`` module with
stacked ``w_in`` / ``w_out`` parameters.  Bhaskera's DCP checkpoints round-
trip as long as the run that resumes uses the same ``moe.expert_backend``.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bhaskera.introspect import (
    _EXPERT_LEAF_NAMES,
    ModelProfile,
    _looks_like_router,
)

logger = logging.getLogger(__name__)

_PROBE_TOKENS = 64
_REL_TOL = 3e-2
# Probe input scales. Real block inputs are normalised activations whose
# scale is set by the preceding norm's weights; at one fixed scale a large
# shared expert can swamp the routed part below bf16 resolution, leaving it
# unverifiable. Every scale must match in total; the routed part is checked
# where it is best resolved.
_PROBE_SCALES = (1.0, 0.1, 0.01)
# Below this share of the block output the routed part is not resolvable.
_MIN_ROUTED_SHARE = 0.02

# original block class -> its fused subclass (one per class, so isinstance
# checks against the original class keep working everywhere).
_FUSED_CLASSES: dict[type, type] = {}


# ──────────────────────────────────────────────────────────────────────
# Grouped expert execution
# ──────────────────────────────────────────────────────────────────────

def _grouped_mm_available(x: torch.Tensor, *weights: torch.Tensor) -> bool:
    if not hasattr(torch, "_grouped_mm") or not x.is_cuda:
        return False
    if x.dtype != torch.bfloat16:
        return False
    if torch.cuda.get_device_capability(x.device) < (9, 0):
        return False
    # cuBLAS grouped GEMM needs 16-byte aligned row strides.
    return all(w.shape[-1] % 8 == 0 and w.shape[-2] % 8 == 0 for w in weights)


class FusedExperts(nn.Module):
    """
    All experts of one MoE block as two stacked parameters.

    w_in  : [E, n_in * I, H]   (n_in = 2 for gated MLPs: gate rows then up rows)
    w_out : [E, H, I]

    Layout is nn.Linear-native ([out, in] per expert) so stacking from the
    original modules is a plain ``torch.stack`` and per-expert slices can be
    exported back to HF names without a transpose.
    """

    def __init__(
        self,
        w_in: torch.Tensor,
        w_out: torch.Tensor,
        act: Callable[[torch.Tensor], torch.Tensor],
        gated: bool,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.w_in = nn.Parameter(w_in, requires_grad=w_in.requires_grad)
        self.w_out = nn.Parameter(w_out, requires_grad=w_out.requires_grad)
        self.act = act
        self.gated = gated
        self.backend = backend
        self.num_experts = w_in.shape[0]

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, w_in={tuple(self.w_in.shape)}, "
            f"w_out={tuple(self.w_out.shape)}, gated={self.gated}, backend={self.backend}"
        )

    def _mlp_tail(self, h: torch.Tensor) -> torch.Tensor:
        if self.gated:
            g, u = h.chunk(2, dim=-1)
            return self.act(g) * u
        return self.act(h)

    def forward(self, xs: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """xs: tokens sorted by expert [N, H]; counts: tokens per expert [E]."""
        w_in, w_out = self.w_in, self.w_out
        if xs.dtype != w_in.dtype:
            xs = xs.to(w_in.dtype)
        use_gmm = self.backend in ("auto", "grouped_mm") and _grouped_mm_available(
            xs, w_in, w_out
        )
        if use_gmm:
            offs = counts.cumsum(0).to(torch.int32)
            h = torch._grouped_mm(xs, w_in.transpose(-2, -1), offs=offs)
            a = self._mlp_tail(h)
            return torch._grouped_mm(a, w_out.transpose(-2, -1), offs=offs)

        # Portable fallback: one sync per block (not per expert), dense
        # matmuls on contiguous slices of the expert-sorted buffer.
        outs = []
        for e, xe in enumerate(xs.split(counts.tolist(), dim=0)):
            if xe.numel() == 0:
                continue
            outs.append(F.linear(self._mlp_tail(F.linear(xe, w_in[e])), w_out[e]))
        if not outs:
            return xs.new_zeros(0, w_out.shape[1])
        return torch.cat(outs, dim=0)


def _dispatch_combine(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    experts: FusedExperts,
) -> torch.Tensor:
    """Permute -> grouped expert MLP -> un-permute -> weighted sum over k."""
    T, k = topk_idx.shape
    flat = topk_idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=experts.num_experts)
    xs = x.index_select(0, order // k)
    ys = experts(xs, counts)
    # Inverse permutation instead of index_add_: deterministic (no atomics)
    # and the weighted k-sum is a single fused reduction.
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    ys = ys.index_select(0, inv).view(T, k, -1)
    out = (ys * topk_w.unsqueeze(-1).to(ys.dtype)).sum(dim=1)
    return out.to(x.dtype)


# ──────────────────────────────────────────────────────────────────────
# Plan inference
# ──────────────────────────────────────────────────────────────────────

_ACT_CANDIDATES: list[tuple[str, Callable]] = [
    ("silu", F.silu),
    ("gelu", F.gelu),
    ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh")),
    ("relu", F.relu),
]


@dataclass
class _ExpertForm:
    in_names: tuple[str, ...]      # (gate, up) for gated, (up,) otherwise
    out_name: str
    act: Callable
    act_name: str

    @property
    def gated(self) -> bool:
        return len(self.in_names) == 2


@dataclass
class _Plan:
    experts_attr: str
    router_attr: str
    form: _ExpertForm
    num_experts: int
    top_k: int
    # routing
    router_kind: str = "logits"            # "logits" | "tuple"
    score_fn: str = "softmax"              # logits kind only
    renorm: bool = False
    scale: float = 1.0
    tuple_idx_pos: int = -1                # tuple kind only
    tuple_w_pos: int = -1
    router_fp32: bool = False
    # shared experts
    shared_attrs: list[str] = field(default_factory=list)
    shared_gate_attr: Optional[str] = None
    shared_mode: str = "none"              # "none" | "add" | "sigmoid_gate"
    # output template (see _build_template)
    template: Any = None
    template_leaves: dict = field(default_factory=dict)
    flat_input: bool = False
    # router that only accepts the block's [B, T, H] input
    router_nd: bool = False
    # latent experts: the block projects H -> L before dispatch and L -> H
    # after the weighted combine (optional norms on the L side)
    latent_in: Optional[str] = None
    latent_in_norm: Optional[str] = None
    latent_out_norm: Optional[str] = None
    latent_out: Optional[str] = None


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def _expert_linears(expert: nn.Module) -> dict:
    """Every Linear inside the expert by dotted path (gate/up may sit in a child module)."""
    return {n: m for n, m in expert.named_modules() if n and isinstance(m, nn.Linear)}


def _infer_expert_form(expert: nn.Module, hidden: int) -> Optional[_ExpertForm]:
    linears = _expert_linears(expert)
    if any(m.bias is not None for m in linears.values()) or len(linears) not in (2, 3):
        return None

    # Enumerate structural candidates rather than classifying by shape alone:
    # when intermediate == hidden every Linear is hidden->hidden and shapes
    # cannot tell the down-projection apart. The numeric check below decides.
    layouts: list[tuple[tuple[str, ...], str]] = []
    for out_name, out_m in linears.items():
        if out_m.out_features != hidden:
            continue
        rest = [n for n in linears if n != out_name]
        if all(linears[n].in_features == hidden and linears[n].out_features == out_m.in_features
               for n in rest):
            if len(rest) == 2:
                layouts += [((rest[0], rest[1]), out_name), ((rest[1], rest[0]), out_name)]
            else:
                layouts.append(((rest[0],), out_name))
    if not layouts:
        return None

    p = next(expert.parameters())
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(8, hidden, generator=gen).to(p.device, p.dtype)
    with torch.no_grad():
        ref = expert(x)

    acts = list(_ACT_CANDIDATES)
    own = getattr(expert, "act_fn", None) or next(
        (m for m in expert.children() if not isinstance(m, nn.Linear)
         and not list(m.parameters())), None,
    )
    if callable(own):
        acts.insert(0, ("module_act", own))

    for in_names, out_name in layouts:
        for act_name, act in acts:
            with torch.no_grad():
                if len(in_names) == 2:
                    h = act(linears[in_names[0]](x)) * linears[in_names[1]](x)
                else:
                    h = act(linears[in_names[0]](x))
                y = linears[out_name](h)
            if _rel_err(y, ref) < 1e-2:
                return _ExpertForm(in_names, out_name, act, act_name)
    return None


def _flatten(obj, path=()):
    """Yield (path, leaf) for every leaf in nested tuples/lists."""
    if isinstance(obj, (tuple, list)):
        for i, o in enumerate(obj):
            yield from _flatten(o, path + (i,))
    else:
        yield path, obj


def _rebuild(template, leaves: dict):
    if isinstance(template, tuple) and template and template[0] == "__seq__":
        _, kind, items = template
        built = [_rebuild(t, leaves) for t in items]
        return tuple(built) if kind is tuple else list(built)
    return leaves[template]


def _make_template(obj, path=()):
    if isinstance(obj, (tuple, list)):
        return ("__seq__", type(obj), [_make_template(o, path + (i,)) for i, o in enumerate(obj)])
    return path


def _route(block: nn.Module, plan: _Plan, x2d: torch.Tensor, x_nd: Optional[torch.Tensor] = None):
    """Returns (topk_idx [T,k], topk_w [T,k], router_outputs tuple)."""
    router = getattr(block, plan.router_attr)
    if plan.router_kind == "tuple":
        outs = router(x_nd if plan.router_nd and x_nd is not None else x2d)
        topk_w = outs[plan.tuple_w_pos].reshape(x2d.shape[0], -1)
        if plan.scale != 1.0:   # block-level routed scaling applied after the router
            topk_w = topk_w * plan.scale
        return outs[plan.tuple_idx_pos].reshape(x2d.shape[0], -1), topk_w, tuple(outs)

    if plan.router_fp32 and getattr(router, "_bhaskera_fp32_unit", False):
        # Its own fp32 FSDP unit: must go through __call__ so it is unsharded.
        logits = router(x2d.float())
    elif plan.router_fp32 and isinstance(router, nn.Linear):
        logits = F.linear(x2d.float(), router.weight.float(),
                          None if router.bias is None else router.bias.float())
        # Bypassing router.__call__ skips its forward hooks; feed the
        # trainer's RouterLogitsCollector explicitly.
        hook = getattr(router, "_bhaskera_router_hook", None)
        if hook is not None:
            hook(router, (x2d,), logits)
    else:
        logits = router(x2d)
    scores = (torch.softmax(logits, dim=-1, dtype=torch.float) if plan.score_fn == "softmax"
              else torch.sigmoid(logits.float()))
    topk_w, topk_idx = torch.topk(scores, plan.top_k, dim=-1)
    if plan.renorm:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    if plan.scale != 1.0:
        topk_w = topk_w * plan.scale
    return topk_idx, topk_w, (logits,)


def _shared_out(block: nn.Module, plan: _Plan, x2d: torch.Tensor) -> Optional[torch.Tensor]:
    if plan.shared_mode == "none" or not plan.shared_attrs:
        return None
    s = None
    for a in plan.shared_attrs:
        o = getattr(block, a)(x2d)
        s = o if s is None else s + o
    if plan.shared_mode == "sigmoid_gate":
        s = torch.sigmoid(getattr(block, plan.shared_gate_attr)(x2d)) * s
    return s


def _routed_out(block: nn.Module, plan: _Plan, x2d, topk_idx, topk_w, experts) -> torch.Tensor:
    """Routed-expert output in the block's width (latent projections applied around dispatch)."""
    xr = x2d
    if plan.latent_in:
        xr = getattr(block, plan.latent_in)(xr)
        if plan.latent_in_norm:
            xr = getattr(block, plan.latent_in_norm)(xr)
    y = _dispatch_combine(xr, topk_idx, topk_w, experts)
    if plan.latent_out:
        if plan.latent_out_norm:
            y = getattr(block, plan.latent_out_norm)(y)
        y = getattr(block, plan.latent_out)(y)
    return y


def _fused_block_forward(self, hidden_states, *args, **kwargs):
    plan: _Plan = self._bhaskera_moe_plan
    shape = hidden_states.shape
    x2d = hidden_states.reshape(-1, shape[-1])
    topk_idx, topk_w, router_outs = _route(self, plan, x2d, hidden_states)
    y = _routed_out(self, plan, x2d, topk_idx, topk_w, getattr(self, plan.experts_attr))
    s = _shared_out(self, plan, x2d)
    if s is not None:
        y = y + s.to(y.dtype)
    return _emit(plan, y, router_outs, shape)


def _emit(plan: _Plan, y2d: torch.Tensor, router_outs: tuple, in_shape):
    if plan.template is None:
        return y2d.view(in_shape)
    lead = tuple(in_shape[:-1])
    leaves = {}
    for path, spec in plan.template_leaves.items():
        kind = spec[0]
        if kind == "hidden":
            leaves[path] = y2d.view(in_shape) if spec[1] == "nd" else y2d
        elif kind == "router":
            t = router_outs[spec[1]]
            leaves[path] = t.view(*lead, -1) if spec[2] == "nd" else t.reshape(-1, t.shape[-1])
        else:  # constant (None etc.)
            leaves[path] = spec[1]
    return _rebuild(plan.template, leaves)


def _children_with_params(block: nn.Module):
    return [(n, m) for n, m in block.named_children() if list(m.parameters())]


def _build_plan(
    block: nn.Module, profile: ModelProfile, cfg, hint: Optional[tuple] = None,
) -> tuple[Optional[_Plan], str]:
    moe_cfg = getattr(cfg, "moe", None)
    router_fp32 = str(getattr(moe_cfg, "router_dtype", "auto")).lower() in ("float32", "fp32")

    experts_attr = next(
        (n for n, m in block.named_children()
         if n.lower() in _EXPERT_LEAF_NAMES and isinstance(m, nn.ModuleList)), None,
    )
    if experts_attr is None:
        return None, "no experts ModuleList child"
    experts = list(getattr(block, experts_attr))
    if len({type(e) for e in experts}) != 1:
        return None, "heterogeneous experts"

    router_attr = next(
        (n for n, m in _children_with_params(block) if _looks_like_router(n.lower())), None,
    )
    if router_attr is None:
        return None, "no router sibling"

    p = next(block.parameters())
    hidden = None
    router = getattr(block, router_attr)
    w = getattr(router, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2:
        hidden = w.shape[1]
    if hidden is None:
        return None, "cannot infer hidden size from router"

    # Experts usually read the block's width; latent MoE experts read a
    # narrower L the block projects to first.
    form = _infer_expert_form(experts[0], hidden)
    expert_hidden = hidden
    if form is None:
        for L in sorted({m.in_features for m in _expert_linears(experts[0]).values()} - {hidden}):
            form = _infer_expert_form(experts[0], L)
            if form is not None:
                expert_hidden = L
                break
    if form is None:
        return None, "expert MLP form not recognised"

    others = [n for n, _ in _children_with_params(block) if n not in (experts_attr, router_attr)]
    latent_cands: list[dict] = [{}]
    if expert_hidden != hidden:
        def _lin(n, i, o):
            m = getattr(block, n)
            return isinstance(m, nn.Linear) and m.in_features == i and m.out_features == o
        ins = [n for n in others if _lin(n, hidden, expert_hidden)]
        outs_ = [n for n in others if _lin(n, expert_hidden, hidden)]
        norms = [n for n in others
                 if not isinstance(getattr(block, n), nn.Linear)
                 and all(p_.dim() == 1 and p_.numel() == expert_hidden
                         for p_ in getattr(block, n).parameters())]
        if len(ins) != 1 or len(outs_) != 1:
            return None, (f"experts read width {expert_hidden} != {hidden} but the block has no "
                          "unique H->L / L->H projection pair")
        latent_cands = []
        for n_in in [None] + norms:
            for n_out in [None] + [n for n in norms if n != n_in]:
                latent_cands.append(dict(latent_in=ins[0], latent_in_norm=n_in,
                                         latent_out_norm=n_out, latent_out=outs_[0]))
        others = [n for n in others if n not in set(ins + outs_ + norms)]
    shared_gate = next(
        (n for n in others if isinstance(getattr(block, n), nn.Linear)
         and getattr(block, n).out_features == 1), None,
    )
    shared_attrs = [n for n in others if n != shared_gate]

    # ── Probe the original block ──────────────────────────────────────
    gen = torch.Generator(device="cpu").manual_seed(1234)
    x3d = torch.randn(1, _PROBE_TOKENS, hidden, generator=gen).to(p.device, p.dtype)
    with torch.no_grad():
        try:
            ref = block(x3d)
            flat_input = False
        except Exception:
            ref = block(x3d.view(-1, hidden))
            flat_input = True
        ref_leaves = dict(_flatten(ref))
        x2d = x3d.view(-1, hidden)
        router_nd = False
        try:
            r_out = router(x2d)
        except Exception:
            r_out = router(x3d)              # router written for [B, T, H] input only
            router_nd = True

    hidden_path = next(
        (pth for pth, leaf in ref_leaves.items()
         if isinstance(leaf, torch.Tensor) and leaf.is_floating_point()
         and leaf.shape[-1] == hidden and leaf.numel() == x2d.numel()), None,
    )
    if hidden_path is None:
        return None, "could not locate hidden-state output"
    ref_y = ref_leaves[hidden_path]
    probes = [(x3d, x2d, ref_y.reshape(x2d.shape))]
    with torch.no_grad():
        for sc in _PROBE_SCALES[1:]:
            xs3 = x3d * sc
            out = block(xs3.view(-1, hidden) if flat_input else xs3)
            leaf = dict(_flatten(out))[hidden_path]
            probes.append((xs3, xs3.view(-1, hidden), leaf.reshape(x2d.shape)))

    E = len(experts)
    k = profile.experts_per_token or 2

    # Routing candidates
    route_cands: list[dict] = []
    # Any positive numeric "*scal*" attribute on the block, router or model
    # config (block.config included) is a candidate routed-expert scaling
    # factor — whether the router applies it or the block does afterwards.
    scales = [1.0]
    for src in (block, router, getattr(block, "config", None), getattr(profile, "_hf_config", None)):
        for an in (dir(src) if src is not None else []):
            if "scal" not in an.lower() or an.startswith("_"):
                continue
            try:
                v = getattr(src, an, None)
            except Exception:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                if float(v) not in scales:
                    scales.append(float(v))
    if isinstance(r_out, torch.Tensor):
        if router_nd:
            return None, "router needs [B, T, H] input and returns logits (unsupported)"
        if r_out.shape[-1] != E:
            return None, f"router output last dim {r_out.shape[-1]} != num experts {E}"
        for sf in ("softmax", "sigmoid"):
            for rn in (False, True):
                for sc in scales:
                    route_cands.append(dict(router_kind="logits", score_fn=sf, renorm=rn,
                                            scale=sc, router_fp32=False))
    elif isinstance(r_out, (tuple, list)):
        def _rows(t):
            return t.reshape(-1, t.shape[-1]).shape[0] if t.dim() >= 2 else -1
        idx_pos = [i for i, t in enumerate(r_out) if isinstance(t, torch.Tensor)
                   and not t.is_floating_point() and t.dim() >= 2 and _rows(t) == x2d.shape[0]]
        w_pos = [i for i, t in enumerate(r_out) if isinstance(t, torch.Tensor)
                 and t.is_floating_point() and t.dim() >= 2 and _rows(t) == x2d.shape[0]
                 and t.shape[-1] != E]
        if len(idx_pos) != 1 or len(w_pos) != 1:
            return None, "router tuple has no unique (top-k index, top-k weight) pair"
        k = r_out[idx_pos[0]].shape[-1]
        for sc in scales:
            route_cands.append(dict(router_kind="tuple", tuple_idx_pos=idx_pos[0],
                                    tuple_w_pos=w_pos[0], scale=sc, router_nd=router_nd))
    else:
        return None, f"unsupported router output type {type(r_out).__name__}"

    shared_modes = ["none"]
    if shared_attrs:
        shared_modes = ["sigmoid_gate", "add"] if shared_gate else ["add"]

    # Blocks of one class almost always share a plan: try the winner of
    # the previous block first so probing stays O(1) per block.
    if hint is not None:
        route_cands.sort(key=lambda rc: rc != hint[0])
        shared_modes.sort(key=lambda m: m != hint[1])
        latent_cands.sort(key=lambda lc: lc != hint[2])

    # Stack expert weights once for probing (and later for real).
    w_in, w_out = _stack_expert_weights(experts, form)
    fused = FusedExperts(w_in, w_out, form.act, form.gated, backend="loop")

    for rc, sm, lc in itertools.product(route_cands, shared_modes, latent_cands):
        plan = _Plan(
            experts_attr=experts_attr, router_attr=router_attr, form=form,
            num_experts=E, top_k=k, shared_attrs=shared_attrs,
            shared_gate_attr=shared_gate, shared_mode=sm, flat_input=flat_input,
            **rc, **lc,
        )
        ok, routs, y, ref2d = _check_candidate(block, plan, fused, probes)
        if not ok:
            continue
        ok = _attach_template(plan, ref, hidden_path, routs, x3d.shape, flat_input)
        if not ok:
            return None, "block output contains tensors not traceable to the router"
        plan.router_fp32 = router_fp32 and plan.router_kind == "logits"
        plan._hint = (rc, sm, lc)
        plan._probe_err = _rel_err(y, ref_y.reshape(y.shape))
        plan._stacked = (w_in, w_out)
        return plan, "ok"
    return None, "no routing/shared-expert candidate reproduced the block output"


def _check_candidate(block, plan: _Plan, fused, probes):
    """
    Accept a plan only if, at every probe scale, the fused block output
    matches the original, and the routed part alone matches where it is best
    resolved. Total-only checks are not enough: when shared experts dominate
    the output, a wrong routed path still fits the total (seen on a latent
    MoE: wrong norm placement, 2.8% total error, garbage model).
    """
    best = None                       # (share, routed_err) at the best-resolved scale
    first = None
    for xs3, xs2, ref2d in probes:
        with torch.no_grad():
            ti, tw, routs = _route(block, plan, xs2, xs3)
            y_routed = _routed_out(block, plan, xs2, ti, tw, fused)
            s = _shared_out(block, plan, xs2)
            y = y_routed if s is None else y_routed + s.to(y_routed.dtype)
        if first is None:
            first = (routs, y, ref2d)
        if _rel_err(y, ref2d) >= _REL_TOL:
            return False, None, None, None
        if s is None:
            continue
        share = (y_routed.float().abs().max() / ref2d.float().abs().max().clamp_min(1e-6)).item()
        if best is None or share > best[0]:
            best = (share, _rel_err(y_routed, ref2d - s.to(ref2d.dtype)))
    if best is not None and (best[0] < _MIN_ROUTED_SHARE or best[1] >= _REL_TOL):
        return False, None, None, None
    return True, first[0], first[1], first[2]


def _attach_template(plan: _Plan, ref, hidden_path, router_outs, in_shape, flat_input) -> bool:
    leaves: dict = {}
    for path, leaf in _flatten(ref):
        if path == hidden_path:
            leaves[path] = ("hidden", "flat" if (flat_input or leaf.dim() == 2) else "nd")
            continue
        if not isinstance(leaf, torch.Tensor):
            leaves[path] = ("const", leaf)
            continue
        match = None
        for j, r in enumerate(router_outs):
            if (isinstance(r, torch.Tensor) and r.numel() == leaf.numel()
                    and r.dtype == leaf.dtype and torch.equal(r.reshape(-1), leaf.reshape(-1))):
                match = j
                break
        if match is None:
            return False
        leaves[path] = ("router", match, "nd" if leaf.dim() == len(in_shape) else "flat")
    plan.template = _make_template(ref) if isinstance(ref, (tuple, list)) else hidden_path
    plan.template_leaves = leaves
    if not isinstance(ref, (tuple, list)):
        plan.template = None  # bare tensor output
    return True


def _stack_expert_weights(experts: list[nn.Module], form: _ExpertForm):
    w_in = torch.stack([
        torch.cat([e.get_submodule(n).weight.data for n in form.in_names], dim=0) for e in experts
    ])
    w_out = torch.stack([e.get_submodule(form.out_name).weight.data for e in experts])
    trainable = any(p.requires_grad for e in experts for p in e.parameters())
    w_in.requires_grad_(trainable)
    w_out.requires_grad_(trainable)
    return w_in, w_out


# ──────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────

def apply_fused_moe(model: nn.Module, cfg, profile: ModelProfile) -> int:
    """
    Replace the expert loop of every verifiable MoE block with grouped GEMM.
    Returns the number of blocks fused.  Never raises on unsupported
    architectures — they keep their native forward.
    """
    backend = str(getattr(getattr(cfg, "moe", None), "expert_backend", "auto")).lower()
    if not profile.is_moe or backend == "native":
        return 0
    if getattr(cfg.lora, "enabled", False) and getattr(cfg.lora, "include_experts", False):
        logger.warning("Fused MoE disabled: lora.include_experts=true needs per-expert Linears.")
        return 0

    profile._hf_config = getattr(model, "config", None)
    # Drop the profile's references to per-expert modules up front so each
    # block's original experts are freed as soon as it is fused (keeps peak
    # host memory at one extra block, not a second copy of every expert).
    profile.expert_modules = []
    blocks = []
    for name, module in model.named_modules():
        for cname, child in module.named_children():
            if cname.lower() in _EXPERT_LEAF_NAMES and isinstance(child, nn.ModuleList):
                blocks.append((name, module))
                break

    fused, cached, hints = 0, {}, {}
    for name, block in blocks:
        cls = type(block)
        plan, why = _build_plan(block, profile, cfg, hint=hints.get(cls))
        if plan is None:
            if cls not in cached:
                logger.warning(f"Fused MoE: {cls.__name__} ({name}) kept native — {why}")
            cached[cls] = why
            for cname, child in block.named_children():
                if cname.lower() in _EXPERT_LEAF_NAMES and isinstance(child, nn.ModuleList):
                    profile.expert_modules.extend(child.children())
            continue
        hints[cls] = plan._hint
        w_in, w_out = plan._stacked
        del plan._stacked
        setattr(block, plan.experts_attr,
                FusedExperts(w_in, w_out, plan.form.act, plan.form.gated, backend=backend))
        block._bhaskera_moe_plan = plan
        if cls not in _FUSED_CLASSES:
            _FUSED_CLASSES[cls] = type(
                f"Fused{cls.__name__}", (cls,), {"forward": _fused_block_forward},
            )
        block.__class__ = _FUSED_CLASSES[cls]
        if cls not in cached:
            logger.info(
                f"Fused MoE plan for {cls.__name__}: experts={plan.num_experts} top_k={plan.top_k} "
                f"form={'gated' if plan.form.gated else 'plain'}/{plan.form.act_name} "
                f"router={plan.router_kind}"
                + (f"/{plan.score_fn} renorm={plan.renorm} scale={plan.scale}"
                   if plan.router_kind == "logits" else f" scale={plan.scale}")
                + f" router_fp32={plan.router_fp32} shared={plan.shared_mode}{plan.shared_attrs} "
                f"probe_rel_err={plan._probe_err:.2e}"
            )
            cached[cls] = "ok"
        fused += 1

    if fused:
        profile.fused_moe = True
        logger.info(f"Fused MoE: {fused}/{len(blocks)} blocks use grouped expert GEMM "
                    f"(backend={backend})")
    return fused


def to_native_state_dict(model: nn.Module, state_dict: dict) -> dict:
    """
    Expand fused expert weights back to the model's original per-expert keys.

    ``state_dict`` must be a full (unsharded) state dict of ``model`` — e.g.
    ``get_model_state_dict(model, options=StateDictOptions(full_state_dict=True))``
    — so the result loads into a plain ``from_pretrained`` model or can be
    written with ``save_pretrained(state_dict=...)``.
    """
    out = dict(state_dict)
    for name, block in model.named_modules():
        plan = getattr(block, "_bhaskera_moe_plan", None)
        if plan is None:
            continue
        base = f"{name}.{plan.experts_attr}" if name else plan.experts_attr
        k_in, k_out = f"{base}.w_in", f"{base}.w_out"
        if k_in not in out:
            continue
        w_in, w_out = out.pop(k_in), out.pop(k_out)
        n_in = len(plan.form.in_names)
        for e in range(w_in.shape[0]):
            for j, chunk in enumerate(w_in[e].chunk(n_in, dim=0)):
                out[f"{base}.{e}.{plan.form.in_names[j]}.weight"] = chunk.clone()
            out[f"{base}.{e}.{plan.form.out_name}.weight"] = w_out[e].clone()
    return out


def _block_probe_input(block: nn.Module, hidden: int) -> torch.Tensor:
    p = next(block.parameters())
    gen = torch.Generator(device="cpu").manual_seed(4321)
    return torch.randn(1, _PROBE_TOKENS, hidden, generator=gen).to(p.device, p.dtype)


def verify_expert_gradients(model: nn.Module, profile: ModelProfile) -> None:
    """
    Every MoE block still running its own expert loop must let autograd
    reach its experts. Remote code released for inference often runs that
    loop under ``torch.no_grad()``: training then "works" — the loss falls
    through the shared experts and residual stream — while routed experts,
    routing weights and every gradient through the routed path are silently
    zero. One block per class is probed (one forward + backward on random
    tokens); a block whose expert weights receive no gradient stops the run.
    """
    seen: set[type] = set()
    for name, block in model.named_modules():
        experts = next((c for n, c in block.named_children()
                        if n.lower() in _EXPERT_LEAF_NAMES and isinstance(c, nn.ModuleList)), None)
        if experts is None or type(block) in seen or hasattr(block, "_bhaskera_moe_plan"):
            continue
        seen.add(type(block))
        router = next((m for n, m in _children_with_params(block) if _looks_like_router(n.lower())),
                      None)
        w = getattr(router, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.device.type == "meta":
            continue
        params = [p for p in experts.parameters()]
        flags = [p.requires_grad for p in params]
        grads = [p.grad for p in params]
        try:
            for p in params:
                p.requires_grad_(True)
                p.grad = None
            x = _block_probe_input(block, int(w.shape[1])).requires_grad_(True)
            try:
                out = block(x)
            except Exception:
                out = block(x.view(-1, x.shape[-1]))
            y = next((t for _, t in _flatten(out) if isinstance(t, torch.Tensor)
                      and t.is_floating_point() and t.numel() == x.numel()), None)
            if y is None or not y.requires_grad:
                reached = False
            else:
                y.float().sum().backward()
                reached = any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)
        finally:
            for p, f, g in zip(params, flags, grads):
                p.grad = g
                p.requires_grad_(f)
        if not reached:
            raise RuntimeError(
                f"MoE block {type(block).__name__} ({name}) runs its experts without autograd "
                "(inference-only code, e.g. an expert loop under torch.no_grad()): expert weights, "
                "routing weights and gradients through the routed path would all be zero. "
                "Bhaskera's fused expert path could not take this block over "
                "(see the 'Fused MoE ... kept native' warning above); with "
                "moe.expert_backend: native, switch to auto.")
