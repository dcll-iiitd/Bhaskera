"""
bhaskera.models.loader
======================
Load an HF `AutoModelForCausalLM` (or a registered custom loader), run
introspection, and optionally attach LoRA.


"""
from __future__ import annotations

import logging
from typing import Callable, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from bhaskera.introspect import ModelProfile, introspect_model
from bhaskera.models.quantization import build_quantization_config
logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}

_CUSTOM_REGISTRY: dict[str, Callable] = {}


def register_model(name: str):
    """Register a custom non-HF model loader under `name`."""
    def _wrap(fn: Callable):
        _CUSTOM_REGISTRY[name] = fn
        return fn
    return _wrap


def _maybe_apply_liger_kernel(model: torch.nn.Module, cfg) -> bool:
    """
    Apply Liger Kernel's Triton-fused RMSNorm / RoPE / SwiGLU / CrossEntropy
    kernels to an already-instantiated model.

    This is the generalized integration path: `_apply_liger_kernel_to_instance`
    dispatches on `model.config.model_type`, so it transparently supports every
    architecture Liger ships (Llama, Mistral, Mixtral, Qwen2/2.5/3, Gemma 1/2/3,
    Phi3, Granite, Olmo2, and more), and is a safe no-op for anything else.
    Compatible with FSDP2, DDP, gradient checkpointing, and flash-attn.

    Returns True iff kernels were actually applied. Never raises — a missing
    package, unsupported architecture, or internal Liger error is downgraded
    to a warning so training continues on the vanilla HF implementation.
    """
    mode = getattr(cfg.model, "use_liger_kernel", "auto")
    if mode is False or str(mode).lower() == "false":
        return False
    if not torch.cuda.is_available():
        # Liger's kernels are Triton (GPU-only); patching a CPU build breaks its forward.
        if mode is True or str(mode).lower() == "true":
            logger.warning("model.use_liger_kernel=true but no GPU is available — Liger not applied.")
        return False
    if str(mode).lower() == "auto":
        # Measured on H100 (docs/BENCHMARKS.md): with Bhaskera's fused linear-CE head
        # in place, Liger's kernels cost 6-16% throughput; where that head cannot be
        # used (e.g. soft-capped logits), Liger's own fused loss saves most of the
        # logits memory and is faster. So: Liger only where the fused head is blocked.
        from .fused_ce import fused_ce_blocker
        reason = fused_ce_blocker(model, cfg)
        if reason is None:
            logger.info("Liger Kernel not applied (use_liger_kernel=auto): Bhaskera's fused "
                        "linear-CE head covers the loss.")
            return False
        logger.info(f"Liger Kernel requested by use_liger_kernel=auto: fused linear-CE "
                    f"unavailable ({reason}).")

    try:
        from liger_kernel.transformers import _apply_liger_kernel_to_instance
    except ImportError:
        logger.warning(
            "liger-kernel is not installed — falling back to the standard "
            "HuggingFace kernels. Install with `pip install liger-kernel` "
            "(or re-run setup.sh) to enable Triton-fused RMSNorm/RoPE/SwiGLU/"
            "CrossEntropy kernels."
        )
        return False

    model_type = getattr(getattr(model, "config", None), "model_type", "") or "<unknown>"
    try:
        _apply_liger_kernel_to_instance(model=model)
    except Exception as e:
        # Liger raises for model types it doesn't patch. This is expected for
        # custom / research architectures and must NOT abort training.
        logger.warning(
            f"Liger Kernel could not patch model_type={model_type!r} "
            f"({type(e).__name__}: {e}). Continuing with standard HF kernels."
        )
        return False

    logger.info(f"Liger Kernel applied (model_type={model_type}).")
    return True


def _restore_buffer_precision(model: torch.nn.Module, name: str, under: list[str]) -> int:
    """
    Give persistent floating-point router buffers back their checkpoint dtype.

    ``from_pretrained(dtype=bf16)`` casts every floating tensor,
    buffers included, unless the model class lists them in
    ``_keep_in_fp32_modules`` — remote-code models often don't. That
    silently rounds state the model was trained to keep in fp32 (e.g. an
    MoE router's expert-bias, which then flips near-tied top-k choices),
    and makes exported checkpoints differ from the source. Buffers are
    small and never FSDP-sharded, so restoring them is cheap and does not
    touch FSDP2's uniform-param-dtype requirement. Scoped to modules under
    ``under`` (the structurally detected routers): routing math is fp32 by
    design, whereas an fp32 buffer elsewhere could promote bf16 activations
    and break the next bf16 matmul. Returns the count fixed.
    """
    import json
    import os

    try:
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        src = name if os.path.isdir(name) else snapshot_download(
            name, allow_patterns=["*.safetensors.index.json"])
        idx_path = os.path.join(src, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                weight_map = json.load(f)["weight_map"]
        elif os.path.exists(os.path.join(src, "model.safetensors")):
            weight_map = None
        else:
            return 0
    except Exception as e:  # offline / non-safetensors checkpoints: keep as loaded
        logger.debug(f"buffer precision restore skipped: {e}")
        return 0

    fixed = 0
    handles: dict = {}
    roots = tuple(under)
    for mname, mod in model.named_modules():
        if not any(mname == r or mname.startswith(r + ".") for r in roots):
            continue
        skip = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is None or bname in skip or not buf.is_floating_point():
                continue
            key = f"{mname}.{bname}" if mname else bname
            fname = (weight_map or {}).get(key, "model.safetensors" if weight_map is None else None)
            if fname is None:
                continue
            try:
                path = os.path.join(src, fname)
                if not os.path.exists(path):
                    path = snapshot_download(name, allow_patterns=[fname])
                    path = os.path.join(path, fname)
                h = handles.get(path) or handles.setdefault(path, safe_open(path, "pt"))
                ref = h.get_tensor(key)
            except Exception:
                continue
            if ref.dtype != buf.dtype and ref.shape == buf.shape:
                mod._buffers[bname] = ref.to(buf.device)
                fixed += 1
    if fixed:
        logger.info(f"Restored checkpoint dtype for {fixed} persistent buffers "
                    "(cast by from_pretrained dtype)")
    return fixed


def _overrides_from_pretrained(model_config, trust_remote_code: bool) -> bool:
    """True when the causal-LM class (or a base below PreTrainedModel) defines its own from_pretrained."""
    klass = None
    try:
        ref = (getattr(model_config, "auto_map", None) or {}).get("AutoModelForCausalLM")
        if trust_remote_code and ref:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            klass = get_class_from_dynamic_module(ref, getattr(model_config, "_name_or_path", None))
        else:
            from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
            klass = MODEL_FOR_CAUSAL_LM_MAPPING[type(model_config)]
    except Exception as e:
        logger.debug(f"model class not resolved before loading: {e}")
        return True                    # unknown: take the path that works for every class
    from transformers import PreTrainedModel
    for k in klass.__mro__:
        if k is PreTrainedModel:
            return False
        if "from_pretrained" in k.__dict__:
            return True
    return False


def _check_finite_weights(model: torch.nn.Module, name: str) -> None:
    """Every floating parameter / buffer must be finite (one pass, per tensor)."""
    bad = []
    with torch.no_grad():
        for k, t in list(model.named_parameters()) + list(model.named_buffers()):
            if (isinstance(t, torch.Tensor) and t.is_floating_point() and t.device.type != "meta"
                    and not bool(torch.isfinite(t).all())):
                bad.append(k)
    if bad:
        raise RuntimeError(
            f"{name}: {len(bad)} weights are non-finite after loading (e.g. {bad[:5]}) — missing "
            "from the checkpoint and left uninitialised, or a corrupt checkpoint. Training would "
            "produce NaN.")


def _check_loading_info(model: torch.nn.Module, info: dict, name: str) -> None:
    """
    Report weights the checkpoint did not provide, and refuse to train on
    garbage. A parameter missing from the checkpoint is whatever the model's
    initialiser made of it; remote code written for older transformers often
    initialises only the module types it knows, leaving custom parameters as
    raw ``torch.empty`` memory (NaN/inf) that surfaces as a NaN loss hours
    later. Only the missing tensors are scanned, so this costs nothing on a
    complete checkpoint.
    """
    info = info or {}
    missing = list(info.get("missing_keys") or [])
    unexpected = list(info.get("unexpected_keys") or [])
    mismatched = list(info.get("mismatched_keys") or [])
    if unexpected:
        logger.warning(f"{name}: {len(unexpected)} checkpoint tensors are not used by the model "
                       f"(e.g. {unexpected[:3]})")
    if mismatched:
        logger.warning(f"{name}: {len(mismatched)} tensors had a different shape and were "
                       f"re-initialised (e.g. {mismatched[:3]})")
    if not missing:
        return
    logger.warning(f"{name}: {len(missing)} model tensors are not in the checkpoint and come from "
                   f"the model's initialiser (e.g. {missing[:3]})")
    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    bad = [k for k in missing
           if isinstance(tensors.get(k), torch.Tensor) and tensors[k].is_floating_point()
           and tensors[k].device.type != "meta" and not bool(torch.isfinite(tensors[k]).all())]
    if bad:
        raise RuntimeError(
            f"{name}: {len(bad)} tensors missing from the checkpoint were left non-finite by the "
            f"model's initialiser (e.g. {bad[:5]}). Training would produce NaN. Use a checkpoint "
            "that contains them, or a model class whose _init_weights covers them.")


def build_model(cfg, device: torch.device) -> Tuple[torch.nn.Module, ModelProfile]:
    """
    Load model, introspect it, optionally apply LoRA.

    For FSDP2, callers should pass device=torch.device("cpu") — the FSDP
    wrap step will shard and migrate the params to the correct GPU.
    For DDP, pass the target CUDA device directly.
    """
    name = cfg.model.name
    trust_remote_code = getattr(cfg.model, "trust_remote_code", False)

    raw_dtype = getattr(cfg.model, "dtype", "bfloat16")
    if raw_dtype == "auto":
        load_dtype: "str | torch.dtype" = "auto"
    else:
        load_dtype = _DTYPE_MAP.get(raw_dtype, torch.bfloat16)

    kwargs: dict = dict(
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        dtype=load_dtype,
    )
    if cfg.model.attn_impl:
        kwargs["attn_implementation"] = cfg.model.attn_impl

    # ── Load model ──────────────────────────────────────────────────
    if name in _CUSTOM_REGISTRY:
        model = _CUSTOM_REGISTRY[name](cfg, device)
    else:
        # attn_implementation goes on the config as well as the kwarg:
        # remote modeling code that declares only the legacy
        # ``_supports_flash_attn_2`` is otherwise silently downgraded to SDPA
        # by transformers' support check, while its own classes are picked
        # from ``config._attn_implementation``.
        cfg_kwargs = {"attn_implementation": cfg.model.attn_impl} if cfg.model.attn_impl else {}
        # moe.expert_backend: native → transformers' per-expert eager loop for
        # stacked-expert MoE (default there is its grouped_mm kernel).
        if str(getattr(getattr(cfg, "moe", None), "expert_backend", "auto")).lower() == "native":
            cfg_kwargs["experts_implementation"] = "eager"
        from .remote_compat import honour_legacy_flags, restore_removed_helpers
        if trust_remote_code:
            restore_removed_helpers()
        model_config = AutoConfig.from_pretrained(
            name, trust_remote_code=trust_remote_code, **cfg_kwargs
        )
        honour_legacy_flags(model_config, trust_remote_code)
        # NOTE: we deliberately do NOT set max_position_embeddings nor
        # output_router_logits here.  Truncation to seq_len is the
        # tokenizer's job, and router logits are requested per-forward
        # by the training loop when MoE aux loss is needed.
        quant_cfg = build_quantization_config(cfg)
        if quant_cfg is not None:
            strategy = getattr(getattr(cfg, "training", None) and cfg.training.distributed,"strategy","fsdp",)
            if strategy == "fsdp":
                raise ValueError("QLoRA (model.quantization=qlora) is not compatible with FSDP2. "
                        "Set training.distributed.strategy: ddp, or disable quantization.")
            kwargs["quantization_config"] = quant_cfg
        # Loading info (missing / unexpected keys) only when the class uses
        # transformers' own from_pretrained: remote classes that override it
        # often return just the model. Those get a full non-finite scan.
        loading_info = None
        if _overrides_from_pretrained(model_config, trust_remote_code):
            model = AutoModelForCausalLM.from_pretrained(name, config=model_config, **kwargs)
        else:
            model, loading_info = AutoModelForCausalLM.from_pretrained(
                name, config=model_config, output_loading_info=True, **kwargs
            )
        if trust_remote_code:
            from .remote_compat import restore_nonpersistent_buffers
            restore_nonpersistent_buffers(model)
        # Checked only now: non-persistent buffers (RoPE inv_freq, ...) hold
        # uninitialised memory until restored above — NaN on some ranks only.
        if loading_info is None:
            _check_finite_weights(model, name)
        else:
            _check_loading_info(model, loading_info, name)
        # FSDP2 with CPU offload: keep the model in host memory; fully_shard
        # moves one unit at a time to the GPU, shards it and offloads the
        # shard, so the whole model never has to fit in GPU memory.
        fsdp_offload = (str(cfg.training.distributed.strategy).lower() == "fsdp"
                        and bool(getattr(cfg.training.distributed.fsdp, "cpu_offload", False)))
        if device.type != "cpu" and not fsdp_offload:
            model = model.to(device)

    want_attn = getattr(cfg.model, "attn_impl", None)
    got_attn = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if want_attn and got_attn and got_attn != want_attn:
        logger.warning(f"model.attn_impl={want_attn!r} requested but the model runs {got_attn!r}")

    # ── Introspect (never hardcode layer classes) ───────────────────
    profile = introspect_model(model)
    if profile.router_module_names and name not in _CUSTOM_REGISTRY:
        _restore_buffer_precision(model, name, profile.router_module_names)
    if profile.router_module_names:
        from .remote_compat import allow_training_of_eval_only_routers
        allow_training_of_eval_only_routers(model, profile.router_module_names)
    if raw_dtype != "auto":
        profile.model_dtype = _DTYPE_MAP.get(raw_dtype, torch.bfloat16)

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Loaded {name} | params={param_count:,} | "
        f"dtype={profile.model_dtype} | moe={profile.is_moe}"
    )

    # ── Liger Kernel patching ───────────────────────────────────────
    # Done BEFORE LoRA so PEFT wraps the already-fused modules (LoRA
    # adapters attach to Linear children, which Liger does not touch).
    # Done BEFORE FSDP wrap (handled later by distributed.wrap_model)
    # so that sharding sees the final module classes.
    profile.liger_applied = bool(_maybe_apply_liger_kernel(model, cfg))

    # ── Kernel substitution (architecture-agnostic, verified) ───────
    # After Liger so the probe sees final module classes; before LoRA so
    # PEFT never targets per-expert Linears that are about to be stacked.
    if profile.is_moe:
        from .moe_fused import apply_fused_moe, verify_expert_gradients
        apply_fused_moe(model, cfg, profile)
        if profile.expert_modules:
            verify_expert_gradients(model, profile)
    from .fused_ce import maybe_enable_fused_ce
    profile.fused_ce = maybe_enable_fused_ce(model, cfg)

    # ── LoRA ────────────────────────────────────────────────────────
    if cfg.lora.enabled:
        from .lora import apply_lora
        model = apply_lora(model, cfg, profile)
    elif profile.is_moe and getattr(cfg.moe, "freeze_router", False):
        # Full fine-tuning with frozen routers (LoRA has lora.freeze_router).
        from .lora import _freeze_router_weights
        _freeze_router_weights(model, profile)

    return model, profile
