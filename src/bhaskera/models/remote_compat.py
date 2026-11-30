"""
bhaskera.models.remote_compat
=============================
Keep ``trust_remote_code`` models written against transformers 4 loading on
transformers 5 — without touching their code and without knowing which
model they are.

Two generic gaps account for the breakage seen in practice:

1. **Removed helpers.** transformers 5 dropped a few ``transformers.utils``
   helpers that modeling files commonly import at module level; one missing
   name makes the whole file unimportable. Each is restored only if absent,
   with its transformers-4 semantics.
2. **Legacy class declarations.** transformers 5 checks ``_supports_flash_attn``;
   files written for 4.x declare ``_supports_flash_attn_2``. A model that
   ships its own FA2 attention class is then rejected (or, on late 4.x,
   silently downgraded to SDPA). The flag the class itself declares is
   honoured — nothing is asserted on the model's behalf. Likewise the 4.x list
   form of ``_tied_weights_keys`` is mapped to 5.x's ``{target: source}``
   form, the source being the model's own input-embedding weight.

Nothing here branches on a model name; both fixes key off what the
installed transformers lacks and what the model class declares.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _is_torch_fx_available() -> bool:
    try:
        import torch.fx  # noqa: F401
        return True
    except Exception:
        return False


# (module path, attribute, transformers-4 implementation)
_REMOVED_HELPERS = (
    ("transformers.utils.import_utils", "is_torch_fx_available", _is_torch_fx_available),
    ("transformers.utils", "is_torch_fx_available", _is_torch_fx_available),
)


def _compute_default_rope_parameters(config=None, device=None, seq_len=None, **_):
    """transformers-4 ``ROPE_INIT_FUNCTIONS["default"]``: plain RoPE inverse frequencies."""
    import torch

    rp = getattr(config, "rope_parameters", None) or {}
    base = getattr(config, "rope_theta", None) or rp.get("rope_theta", 10000.0)
    partial = getattr(config, "partial_rotary_factor", None) or rp.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


# (module path, dict attribute, key, transformers-4 value)
_REMOVED_REGISTRY_ENTRIES = (
    ("transformers.modeling_rope_utils", "ROPE_INIT_FUNCTIONS", "default", _compute_default_rope_parameters),
)


def restore_removed_helpers() -> list[str]:
    """Re-export transformers-4 helpers that transformers 5 removed (only if absent)."""
    import importlib

    restored = []
    for mod_path, attr, key, impl in _REMOVED_REGISTRY_ENTRIES:
        try:
            reg = getattr(importlib.import_module(mod_path), attr)
        except Exception:
            continue
        if key not in reg:
            reg[key] = impl
            restored.append(f"{mod_path}.{attr}[{key!r}]")
    for mod_path, attr, impl in _REMOVED_HELPERS:
        try:
            mod = importlib.import_module(mod_path)
        except Exception:
            continue
        if not hasattr(mod, attr):
            setattr(mod, attr, impl)
            restored.append(f"{mod_path}.{attr}")
    if restored:
        logger.debug(f"remote-code compat: restored {restored}")
    return restored


_LEGACY_FLAGS = (("_supports_flash_attn_2", "_supports_flash_attn"),)


def _tied_keys_property(targets: list[str]) -> property:
    """
    transformers 4 declared ``_tied_weights_keys = ["lm_head.weight"]`` (tied
    to the input embeddings implicitly); 5 needs ``{target: source}`` with
    full parameter paths. The source is the model's own input-embedding
    weight, located by identity once the module tree exists.
    """
    def get(self):
        if "_tied_weights_keys" in self.__dict__:
            return self.__dict__["_tied_weights_keys"]
        try:
            w = self.get_input_embeddings().weight
            src = next(n for n, p in self.named_parameters(remove_duplicate=False) if p is w)
        except Exception:
            return {}
        return {t: src for t in targets if t != src}

    def set_(self, value):
        self.__dict__["_tied_weights_keys"] = value

    return property(get, set_)


def honour_legacy_flags(model_config, trust_remote_code: bool) -> list[str]:
    """
    For a remote-code causal LM, copy legacy capability flags onto their
    current names when the class declares the legacy one and not the new one.
    """
    if not trust_remote_code:
        return []
    ref = (getattr(model_config, "auto_map", None) or {}).get("AutoModelForCausalLM")
    if not ref:
        return []
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        src = getattr(model_config, "_name_or_path", None)
        cls = get_class_from_dynamic_module(ref, src)
    except Exception as e:
        logger.debug(f"remote-code compat: class resolution skipped: {e}")
        return []
    fixed = []
    for klass in cls.__mro__:
        for legacy, current in _LEGACY_FLAGS:
            if klass.__dict__.get(legacy) is True and not getattr(klass, current, False):
                setattr(klass, current, True)
                fixed.append(f"{klass.__name__}.{current}")
        tied = klass.__dict__.get("_tied_weights_keys")
        if isinstance(tied, (list, tuple)):
            klass._tied_weights_keys = _tied_keys_property(list(tied))
            fixed.append(f"{klass.__name__}._tied_weights_keys")
    if fixed:
        logger.info(f"remote-code compat: honouring legacy capability flags {fixed}")
    return fixed


def restore_nonpersistent_buffers(model) -> int:
    """
    transformers 5 builds models on the meta device and loads only checkpoint
    tensors; non-persistent buffers (RoPE ``inv_freq`` and the like) are
    recomputed by ``_init_weights``. Remote code written for 4.x overrides
    ``_init_weights`` without delegating, so those buffers stay uninitialised
    (garbage → NaN logits). Re-run transformers' *own* base initialiser on
    the modules that own non-persistent buffers and no parameters of their
    own — buffers only; loaded weights cannot be touched. Returns the number
    of modules re-initialised.
    """
    import torch
    try:
        from transformers import PreTrainedModel
    except Exception:
        return 0
    if not isinstance(model, PreTrainedModel):
        return 0
    n = 0
    for mod in model.modules():
        if not getattr(mod, "_non_persistent_buffers_set", None):
            continue
        if any(True for _ in mod.parameters(recurse=False)):
            continue
        before = {k: b.clone() for k, b in mod.named_buffers(recurse=False) if b is not None}
        try:
            with torch.no_grad():
                PreTrainedModel._init_weights(model, mod)
        except Exception as e:
            logger.debug(f"buffer re-init skipped for {type(mod).__name__}: {e}")
            continue
        if any(not torch.equal(before[k], b) for k, b in mod.named_buffers(recurse=False) if k in before):
            n += 1
    if n:
        logger.info(f"remote-code compat: recomputed non-persistent buffers of {n} modules")
    return n
