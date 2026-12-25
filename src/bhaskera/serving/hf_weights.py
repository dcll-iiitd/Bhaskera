"""
bhaskera.serving.hf_weights
===========================
Stream a training model's weights as ``(hf_name, full_tensor)`` pairs, in
exactly the naming and layout of the model's original Hugging Face
checkpoint — the format vLLM's ``load_weights`` / weight-transfer engines and
``from_pretrained`` consume.

Why this is not just ``model.state_dict()``: by the time a model is training
in Bhaskera, its parameter names and layout have drifted from the checkpoint
in four architecture-independent ways, each undone here structurally:

  1. **FSDP2 sharding** — parameters are ``DTensor`` shards. Each one is
     gathered with ``full_tensor()`` (a collective), one at a time, so peak
     extra memory is a single tensor (largest: one MoE layer's stacked
     experts), never the model.
  2. **PEFT LoRA** — ``base_model.model.`` prefixes, ``.base_layer`` wrappers,
     separate ``lora_A`` / ``lora_B``. LoRA is *merged* into the base weight
     (``W + scaling · B @ A``, computed in fp32, cast back), which is what an
     inference engine serves. ``modules_to_save`` copies replace originals.
  3. **Fused MoE experts** (models/moe_fused.py) — stacked ``w_in``/``w_out``
     are split back into the per-expert names recorded in each block's plan.
  4. **Wrapper prefixes** — DDP ``module.``, legacy activation-checkpoint
     ``_checkpoint_wrapped_module.``, ``torch.compile`` ``_orig_mod.``.

Tied weights are emitted once (first occurrence, as ``save_pretrained``
does); non-persistent buffers (rotary caches) are skipped; persistent
buffers (e.g. router expert-bias) are included.

Collective contract: every rank must iterate the same stream in the same
order (FSDP all-gathers line up); only the caller decides which rank ships
or writes the tensors. ``only_changed=True`` restricts the stream to tensors
training can modify (LoRA-merged weights + trainable parameters) — the cheap
path for RL weight syncs, where the inference engine already holds the rest.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import nn

logger = logging.getLogger(__name__)

_STRIP_PREFIXES = ("base_model.model.", "module.")
_STRIP_INFIXES = ("._checkpoint_wrapped_module", "._orig_mod", "._fsdp_wrapped_module")


@dataclass(frozen=True)
class HFTensorMeta:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]


@dataclass
class _Group:
    """One or more HF tensors produced from one gather (e.g. a stacked expert
    parameter fans out into 3·E per-expert tensors)."""
    metas: list[HFTensorMeta]
    produce: Callable[[], list[torch.Tensor]]
    changed: bool


def _full(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    full = getattr(t, "full_tensor", None)
    if not callable(full):
        return t
    # FSDP2 CPU offload: the shard lives in host memory. Gather on the GPU
    # over NCCL (the CPU backend would carry the whole model through gloo);
    # the result is on the GPU, like every other tensor of the stream.
    if t.device.type == "cpu" and t.device_mesh.device_type == "cuda" and torch.cuda.is_available():
        from torch.distributed.tensor import DTensor
        dev = torch.device("cuda", torch.cuda.current_device())
        t = DTensor.from_local(t.to_local().to(dev), t.device_mesh, t.placements,
                               shape=t.shape, stride=t.stride(), run_check=False)
    return t.full_tensor()


def _clean(name: str) -> str:
    for p in _STRIP_PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
    for inf in _STRIP_INFIXES:
        name = name.replace(inf, "")
    return name


def _unwrap(model: nn.Module) -> nn.Module:
    # DDP keeps the model under .module; FSDP2 / PEFT modify in place.
    return getattr(model, "module", model) if isinstance(
        model, nn.parallel.DistributedDataParallel) else model


def _is_lora_layer(m: nn.Module) -> bool:
    return all(hasattr(m, a) for a in ("base_layer", "lora_A", "lora_B", "scaling"))


def _active_adapter(m: nn.Module) -> str | None:
    act = getattr(m, "active_adapters", None) or getattr(m, "active_adapter", None)
    if isinstance(act, str):
        act = [act]
    for a in act or []:
        if a in m.lora_A:
            return a
    return None


def _lora_merged(m: nn.Module, base_w: torch.Tensor) -> torch.Tensor:
    a = _active_adapter(m)
    if a is None or getattr(m, "merged", False):
        return base_w
    if getattr(m, "use_dora", {}).get(a, False):
        raise NotImplementedError("DoRA merge is not supported by the HF weight stream")
    A = _full(m.lora_A[a].weight).float()
    B = _full(m.lora_B[a].weight).float()
    delta = (B @ A) * float(m.scaling[a])
    if getattr(m, "fan_in_fan_out", False):
        delta = delta.T
    return (base_w.float() + delta).to(base_w.dtype)


def _persistent_buffers(root: nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for mname, mod in root.named_modules():
        skip = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, buf in mod.named_buffers(recurse=False):
            if buf is not None and bname not in skip:
                out[f"{mname}.{bname}" if mname else bname] = buf
    return out


def _build_groups(model: nn.Module) -> list[_Group]:
    root = _unwrap(model)
    modules = dict(root.named_modules())

    # LoRA layers by FQN, and every tensor that belongs to a LoRA adapter.
    lora_layers = {n: m for n, m in modules.items() if _is_lora_layer(m)}
    lora_owned: set[int] = set()
    for m in lora_layers.values():
        for sub in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B",
                    "lora_magnitude_vector"):
            c = getattr(m, sub, None)
            if isinstance(c, nn.Module):
                lora_owned.update(id(p) for p in c.parameters())

    # Fused expert containers by FQN -> (plan of the parent block).
    fused = {}
    for n, m in modules.items():
        if type(m).__name__ == "FusedExperts":
            parent = modules.get(n.rsplit(".", 1)[0] if "." in n else "")
            plan = getattr(parent, "_bhaskera_moe_plan", None)
            if plan is not None:
                fused[n] = plan

    # PEFT modules_to_save: the trained copy replaces the original.
    mts_original: set[int] = set()
    for n, m in modules.items():
        if hasattr(m, "original_module") and hasattr(m, "modules_to_save"):
            mts_original.update(id(p) for p in m.original_module.parameters())

    groups: list[_Group] = []
    seen: set[int] = set()
    tensors = list(root.named_parameters(remove_duplicate=False))
    pbufs = _persistent_buffers(root)
    tensors += list(pbufs.items())

    for fqn, t in tensors:
        if id(t) in seen or id(t) in lora_owned or id(t) in mts_original:
            continue
        seen.add(id(t))
        owner_fqn, _, leaf = fqn.rpartition(".")
        changed = bool(getattr(t, "requires_grad", False))

        # (3) fused experts -> per-expert HF names, one gather per stacked tensor.
        if owner_fqn in fused and leaf in ("w_in", "w_out"):
            plan = fused[owner_fqn]
            base = _clean(owner_fqn)
            E = t.shape[0]
            if leaf == "w_in":
                n_in = len(plan.form.in_names)
                rows = t.shape[1] // n_in
                metas = [HFTensorMeta(f"{base}.{e}.{plan.form.in_names[j]}.weight", t.dtype,
                                      (rows, t.shape[2]))
                         for e in range(E) for j in range(n_in)]

                def produce(t=t, n_in=n_in, E=E):
                    full = _full(t)
                    return [c.contiguous() for e in range(E) for c in full[e].chunk(n_in, 0)]
            else:
                metas = [HFTensorMeta(f"{base}.{e}.{plan.form.out_name}.weight", t.dtype,
                                      tuple(t.shape[1:])) for e in range(E)]

                def produce(t=t, E=E):
                    full = _full(t)
                    return [full[e].contiguous() for e in range(E)]
            groups.append(_Group(metas, produce, changed))
            continue

        # (2) LoRA base weight -> merged weight under the un-wrapped name.
        name = fqn
        lora_parent = None
        if ".base_layer." in fqn:
            lora_fqn = fqn.split(".base_layer.")[0]
            lora_parent = lora_layers.get(lora_fqn)
            name = fqn.replace(".base_layer.", ".")
        name = name.replace(".modules_to_save.default.", ".")
        name = _clean(name)

        if lora_parent is not None and leaf == "weight" and _active_adapter(lora_parent):
            def produce(t=t, m=lora_parent):
                return [_lora_merged(m, _full(t))]
            groups.append(_Group([HFTensorMeta(name, t.dtype, tuple(t.shape))], produce, True))
            continue

        def produce(t=t):
            return [_full(t)]
        groups.append(_Group([HFTensorMeta(name, t.dtype, tuple(t.shape))], produce, changed))

    return groups


def _pretrained_root(root: nn.Module) -> nn.Module | None:
    """The outermost transformers PreTrainedModel (under PEFT / DDP wrappers)."""
    try:
        from transformers import PreTrainedModel
    except Exception:
        return None
    return next((m for m in root.modules() if isinstance(m, PreTrainedModel)), None)


def _revert_fn():
    """transformers>=5 load-time weight conversions (stacked experts, fused
    gate/up, legacy renames) and their inverse; None on transformers 4."""
    try:
        from transformers.core_model_loading import revert_weight_conversion
        return revert_weight_conversion
    except Exception:
        return None


def _reverted(g: _Group, hfm: nn.Module, revert) -> _Group:
    """Map a group from the in-memory layout to the source checkpoint layout,
    exactly as ``save_pretrained`` does. Metadata is derived on meta tensors
    (no data, no communication); the inverse ops are one-to-many (load fuses
    many checkpoint tensors into one parameter), so a group is self-contained."""
    probe = {m.name: torch.empty(m.shape, dtype=m.dtype, device="meta") for m in g.metas}
    out = revert(hfm, dict(probe))
    if list(out) == list(probe) and all(tuple(out[k].shape) == tuple(probe[k].shape) for k in out):
        return g
    metas = [HFTensorMeta(k, v.dtype, tuple(v.shape)) for k, v in out.items()]
    order = [m.name for m in metas]

    def produce(g=g):
        real = dict(zip([m.name for m in g.metas], g.produce()))
        r = revert(hfm, real)
        return [r[k].contiguous() for k in order]
    return _Group(metas, produce, g.changed)


def _final_groups(model: nn.Module) -> list[_Group]:
    groups = _build_groups(model)
    revert = _revert_fn()
    hfm = _pretrained_root(_unwrap(model)) if revert is not None else None
    if hfm is None:
        return groups
    return [_reverted(g, hfm, revert) for g in groups]


def hf_weight_metadata(model: nn.Module, *, only_changed: bool = False) -> list[HFTensorMeta]:
    """Names, dtypes and full shapes of the stream — no communication."""
    return [m for g in _final_groups(model) if g.changed or not only_changed for m in g.metas]


def iter_hf_weights(
    model: nn.Module, *, only_changed: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """
    Yield ``(hf_name, full_tensor)`` in metadata order. Collective under FSDP:
    call on every rank. Tensors are on the parameter's device (GPU under
    FSDP2/DDP); consume or copy each before advancing — they may be freed.
    """
    for g in _final_groups(model):
        if only_changed and not g.changed:
            continue
        for meta, tensor in zip(g.metas, g.produce()):
            yield meta.name, tensor
