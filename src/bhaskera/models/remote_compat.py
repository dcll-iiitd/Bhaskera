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


def _skeleton_nonpersistent_buffers(model) -> dict:
    """
    Non-persistent buffers exactly as the model's own ``__init__`` computes
    them: build the class from its config with parameters on the meta device
    (no memory) and buffers real, under the model's dtype as default (what
    transformers 4 did while building). Returns ``{qualified name: tensor}``,
    or ``{}`` if the class cannot be built this way.
    """
    import copy

    import torch
    try:
        from accelerate import init_empty_weights
    except Exception:
        return {}
    dtype = getattr(model, "dtype", None)
    prev = torch.get_default_dtype()
    try:
        if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
            torch.set_default_dtype(dtype)
        with init_empty_weights(include_buffers=False):
            skel = type(model)(copy.deepcopy(model.config))
    except Exception as e:
        logger.debug(f"buffer skeleton for {type(model).__name__} failed: {e}")
        return {}
    finally:
        torch.set_default_dtype(prev)
    out = {}
    for mname, mod in skel.named_modules():
        for b in getattr(mod, "_non_persistent_buffers_set", ()) or ():
            t = mod._buffers.get(b)
            if t is not None and t.device.type != "meta":
                out[f"{mname}.{b}" if mname else b] = t
    return out


def restore_nonpersistent_buffers(model) -> int:
    """
    transformers 5 builds models on the meta device and loads only checkpoint
    tensors; non-persistent buffers (RoPE ``inv_freq`` and the like) are
    recomputed by ``_init_weights`` — which knows transformers' own module
    types only. Remote code (its own RoPE classes, or a 4.x ``_init_weights``
    that does not delegate) is left with uninitialised memory: sometimes NaN,
    sometimes finite garbage that silently corrupts attention.

    Source of truth: the model's own constructor (``_skeleton_nonpersistent_buffers``),
    copied by name. Fallback, for buffers the skeleton cannot provide:
    transformers' base initialiser on modules that own non-persistent buffers
    and no parameters. Loaded weights are never touched. Returns the number of
    buffers set.
    """
    import torch
    try:
        from transformers import PreTrainedModel
    except Exception:
        return 0
    if not isinstance(model, PreTrainedModel):
        return 0
    skel = _skeleton_nonpersistent_buffers(model)
    n = 0
    for mname, mod in model.named_modules():
        names = getattr(mod, "_non_persistent_buffers_set", None)
        if not names:
            continue
        pending = []
        for b in names:
            cur = mod._buffers.get(b)
            ref = skel.get(f"{mname}.{b}" if mname else b)
            if cur is not None and ref is not None and ref.shape == cur.shape:
                mod._buffers[b] = ref.to(device=cur.device)
                n += 1
            elif cur is not None:
                pending.append(b)
        if not pending or any(True for _ in mod.parameters(recurse=False)):
            continue
        before = {k: mod._buffers[k].clone() for k in pending}
        try:
            with torch.no_grad():
                PreTrainedModel._init_weights(model, mod)
        except Exception as e:
            logger.debug(f"buffer re-init skipped for {type(mod).__name__}: {e}")
            continue
        n += sum(1 for k in pending if not torch.equal(before[k], mod._buffers[k]))
    if n:
        logger.info(f"remote-code compat: recomputed {n} non-persistent buffers")
    return n


# Modules whose forward does not depend on ``self.training``; a router built
# only from these (plus its own parameters / buffers) computes the same thing
# in train and eval mode.
_MODE_INDEPENDENT = ("Linear", "Identity", "RMSNorm", "LayerNorm", "Embedding")


def _mode_independent(module) -> bool:
    import torch.nn as nn
    for sub in module.modules():
        if sub is module:
            continue
        if isinstance(sub, (nn.Dropout, nn.modules.batchnorm._BatchNorm)):
            return False
        if not any(type(sub).__name__.endswith(s) for s in _MODE_INDEPENDENT):
            return False
    return True


def _router_probe_input(module):
    import torch
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.device.type == "meta":
        return None
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(1, 4, int(w.shape[1]), generator=g)
    return x.to(device=w.device, dtype=w.dtype)


def allow_training_of_eval_only_routers(model, router_names: list[str]) -> list[str]:
    """
    Remote MoE code is often released for inference only: its router guards
    the routing rule with ``assert not self.training`` (sigmoid scores with a
    score-correction bias / group-limited top-k), although the computation is
    the same in both modes and differentiable through the selected scores.

    A router is run in eval mode during training only when that is verified
    to change nothing but the guard: calling it in train mode fails, calling
    it in eval mode succeeds on the same input, and it contains no module
    whose forward depends on the mode (dropout, batch-norm, unknown classes).
    Autograd is untouched — gradients still reach the router weight through
    the scores it returns. Returns the names of the routers adapted.
    """
    import torch
    named = dict(model.named_modules())
    adapted: list[str] = []
    for name in router_names:
        mod = named.get(name)
        if mod is None or getattr(mod, "_bhaskera_eval_only_router", False):
            continue
        x = _router_probe_input(mod)
        if x is None or not _mode_independent(mod):
            continue
        was = mod.training
        # Probing must leave no trace (some routers update load statistics).
        saved = {k: b.detach().clone() for k, b in mod.named_buffers() if b is not None}
        try:
            mod.train(True)
            with torch.no_grad():
                mod(x)
            continue                         # trains as released
        except Exception as train_err:
            try:
                mod.train(False)
                with torch.no_grad():
                    mod(x)
            except Exception:
                continue                     # broken in both modes: not ours to fix
            reason = f"{type(train_err).__name__}: {train_err}".strip()
        finally:
            mod.train(was)
            with torch.no_grad():
                for k, b in mod.named_buffers():
                    if k in saved:
                        b.copy_(saved[k])
        orig = mod.forward

        def _forward(*args, __orig=orig, __mod=mod, **kwargs):
            mode = __mod.training
            __mod.training = False
            try:
                return __orig(*args, **kwargs)
            finally:
                __mod.training = mode

        mod.forward = _forward
        mod._bhaskera_eval_only_router = True
        adapted.append(name)
        if len(adapted) == 1:
            logger.info(f"remote-code compat: router {type(mod).__name__} refuses train mode "
                        f"({reason[:80] or 'assertion'}); it has no mode-dependent parts, so it "
                        "runs in eval mode during training (gradients unchanged)")
    if adapted:
        logger.info(f"remote-code compat: {len(adapted)} eval-only routers enabled for training")
    return adapted
