"""
bhaskera.distributed.fsdp
=========================
FSDP2 (torch.distributed._composable.fsdp.fully_shard) wrap + mixed precision.

Design notes:
  * fully_shard is applied layers → root (plus, opt-in, per expert first).
    Per-expert units do NOT save communication: FSDP2 unshards a unit when
    its module is called, and the expert loop calls every expert that got
    tokens — i.e. nearly all of them — so per-expert units only turn one
    large all-gather per layer into dozens of latency-bound small ones.
    With fused experts (models/moe_fused.py) each layer's experts are two
    stacked parameters and the layer is a single, bandwidth-efficient unit.
  * sharding_strategy maps onto FSDP2's reshard_after_forward:
      FULL_SHARD    → True   (ZeRO-3: params re-gathered for backward)
      SHARD_GRAD_OP → False  (ZeRO-2: params stay gathered from forward to
                              backward; one all-gather per layer per step
                              instead of two, at the cost of holding one
                              micro-batch's worth of unsharded layers)
  * MixedPrecisionPolicy is the SINGLE source of mixed-precision truth.
    The training loop no longer wraps forward in torch.autocast.
  * "auto" dtype resolution reads from the ModelProfile produced by
    introspect.py, so no layer-name hardcoding is required.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from bhaskera.introspect import ModelProfile
from .activation_ckpt import apply_activation_checkpointing

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}


def wrap_fsdp2(
    model: nn.Module,
    cfg,
    local_rank: int,
    profile: ModelProfile,
) -> nn.Module:
    try:
        from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
    except ImportError as e:
        raise ImportError(
            "FSDP2 requires PyTorch >= 2.4. "
            "Either upgrade PyTorch or set training.distributed.strategy: ddp."
        ) from e

    fsdp_cfg = cfg.training.distributed.fsdp
    mp_policy = _build_mp_policy(fsdp_cfg, profile, MixedPrecisionPolicy)
    decoder_cls = _resolve_decoder_cls(model, fsdp_cfg, profile)
    strategy = str(fsdp_cfg.sharding_strategy).upper()
    reshard = strategy not in ("SHARD_GRAD_OP", "ZERO2")
    # Backstop for callers that skip config.validate_config(): never run a
    # different strategy than the one requested.
    if getattr(fsdp_cfg, "cpu_offload", False):
        raise ValueError("fsdp.cpu_offload is not implemented; remove it from the config")
    if strategy not in ("FULL_SHARD", "SHARD_GRAD_OP", "ZERO2", "ZERO3"):
        raise ValueError(f"fsdp.sharding_strategy {strategy!r} is not implemented "
                         "(no hybrid / 2-D mesh); use FULL_SHARD or SHARD_GRAD_OP")

    # Step 0 — small modules the checkpoint keeps in fp32 get fp32 units.
    _shard_high_precision_modules(model, profile, mp_policy, fully_shard, MixedPrecisionPolicy)

    # Step 1 — per-expert sharding (MoE only).
    if profile.is_moe and fsdp_cfg.shard_experts_individually and profile.expert_modules:
        for expert in profile.expert_modules:
            fully_shard(expert, mp_policy=mp_policy)
        logger.info(
            "FSDP2: per-expert sharding applied to "
            f"{len(profile.expert_modules)} expert modules "
            f"(class={profile.expert_module_cls.__name__ if profile.expert_module_cls else 'N/A'})"
        )

    # Step 2 — per-decoder-layer sharding.
    if decoder_cls is not None:
        layer_count = 0
        for module in model.modules():
            if isinstance(module, decoder_cls):
                fully_shard(module, mp_policy=mp_policy, reshard_after_forward=reshard)
                layer_count += 1
        logger.info(
            f"FSDP2: per-layer sharding applied to {layer_count} "
            f"{decoder_cls.__name__} layers (reshard_after_forward={reshard})"
        )
    else:
        logger.warning(
            "No decoder layer class found — applying fully_shard to root only. "
            "Memory use will be suboptimal."
        )

    # Step 3 — root.
    fully_shard(model, mp_policy=mp_policy)

    # Experts still running as the model's own per-expert loop: a rank only
    # computes gradients for the experts its tokens were routed to, and FSDP2
    # by default reduce-scatters only parameters that got a gradient — so
    # ranks issue reduce-scatters of different sizes, the collectives
    # misalign, and later all-gathers return mixed-up weights (measured:
    # recomputed layers saw weights assembled from 5 of 8 ranks' shards) or
    # the job hangs. Zero gradients for unused parameters keep every rank's
    # collectives identical — FSDP2's equivalent of DDP's
    # find_unused_parameters, keyed on the same structural condition.
    if profile.is_moe and profile.expert_modules:
        if hasattr(model, "set_reduce_scatter_unused_params"):
            model.set_reduce_scatter_unused_params(True)
            logger.info("FSDP2: per-expert loops remain — reduce-scattering zero gradients for "
                        "unused experts so every rank's collectives match")
        else:
            raise RuntimeError(
                "FSDP2 with MoE experts running as the model's own per-expert loop needs "
                "FSDPModule.set_reduce_scatter_unused_params (not in this PyTorch): ranks use "
                "different experts, and without it their gradient reduce-scatters differ in size "
                "and hang or corrupt weights. Fix: upgrade PyTorch, use moe.expert_backend: auto "
                "(grouped-GEMM experts, every expert gets a gradient on every rank), or "
                "training.distributed.strategy: ddp.")

    # Activation checkpointing.
    if fsdp_cfg.activation_checkpointing:
        apply_activation_checkpointing(model, profile, decoder_cls)

    logger.info(
        f"FSDP2 wrap complete | param_dtype={mp_policy.param_dtype} | "
        f"reduce_dtype={mp_policy.reduce_dtype} | moe={profile.is_moe} | "
        f"ac={fsdp_cfg.activation_checkpointing}"
    )
    return model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Largest module (in elements) given its own fp32 unit. Routers are
# experts x hidden (~0.5 M for 128 x 4096); a large fp32 module stays in its
# decoder layer's unit (gathered in param_dtype) instead.
_MAX_REPLICATED_NUMEL = 16 * 1024 * 1024


def high_precision_modules(model: nn.Module, param_dtype) -> tuple[list, list]:
    """
    Modules whose own parameters the checkpoint keeps in fp32 while training
    computes in a lower precision — found by dtype, not by name or role.

    Typical sources: ``_keep_in_fp32_modules`` (sigmoid routers with a
    correction bias, some norms / gates). Returns ``(kept, too_large)``:
    lists of ``(name, module)``; nested matches are folded into their
    outermost matching module.
    """
    if param_dtype in (None, torch.float32):
        return [], []
    # Only exceptions count: a model stored in fp32 overall (fp32 master
    # weights with a bf16 compute policy) has nothing "kept" in fp32.
    total = fp32 = 0
    for p in model.parameters():
        total += p.numel()
        fp32 += p.numel() if p.dtype == torch.float32 else 0
    if not total or fp32 * 2 >= total:
        return [], []
    kept, large, taken = [], [], []
    for name, mod in model.named_modules():
        if not name or any(name.startswith(t + ".") for t in taken):
            continue
        own = list(mod.parameters(recurse=False))
        allp = list(mod.parameters(recurse=True))
        if not own or not allp or not all(p.dtype == torch.float32 for p in allp):
            continue
        if not all(p.is_floating_point() for p in allp):
            continue
        numel = sum(p.numel() for p in allp)
        (kept if numel <= _MAX_REPLICATED_NUMEL else large).append((name, mod))
        taken.append(name)
    return kept, large


def _shard_high_precision_modules(model, profile: ModelProfile, mp_policy, fully_shard,
                                  MixedPrecisionPolicy) -> int:
    """
    Give modules the checkpoint keeps in fp32 their own fp32 FSDP unit.

    A model that keeps e.g. its router in fp32 (``_keep_in_fp32_modules``)
    would otherwise be all-gathered as ``param_dtype`` inside the decoder
    layer's unit; bf16-rounded router weights flip near-tied top-k choices
    and route differently from the inference engine (vLLM keeps them fp32),
    which matters for RL rollouts. A separate unit with
    ``param_dtype=float32`` keeps the weights exact; ``cast_forward_inputs=
    False`` / ``output_dtype=None`` leave the model's own casting untouched.
    Detection is by dtype (``high_precision_modules``), never by name.
    """
    kept, large = high_precision_modules(model, mp_policy.param_dtype)
    for name, _ in large:
        logger.warning(f"FSDP2: {name} is kept in fp32 by the checkpoint but is large; it is "
                       f"sharded with its decoder layer and gathered as {mp_policy.param_dtype}")
    if not kept:
        return 0
    policy = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32,
                                  output_dtype=None, cast_forward_inputs=False)
    routers = set(profile.router_module_names)
    n_r = 0
    for name, mod in kept:
        fully_shard(mod, mp_policy=policy)
        mod._bhaskera_fp32_unit = True
        n_r += any(name == r or name.endswith("." + r) for r in routers)
    logger.info(f"FSDP2: {len(kept)} modules kept in fp32 by the checkpoint ({n_r} routers) "
                "sharded as their own fp32 units")
    return len(kept)


def _build_mp_policy(fsdp_cfg, profile: ModelProfile, MixedPrecisionPolicy):
    if fsdp_cfg.param_dtype == "auto":
        param_dtype = profile.model_dtype
    else:
        param_dtype = _DTYPE_MAP.get(fsdp_cfg.param_dtype, torch.bfloat16)

    # reduce_dtype=float32 is safer for MoE because gradients are sparse
    # and low-precision reductions amplify routing noise.
    if fsdp_cfg.reduce_dtype == "auto":
        reduce_dtype = torch.float32 if profile.is_moe else param_dtype
    else:
        reduce_dtype = _DTYPE_MAP.get(fsdp_cfg.reduce_dtype, torch.bfloat16)

    if fsdp_cfg.buffer_dtype == "auto":
        output_dtype = param_dtype
    else:
        output_dtype = _DTYPE_MAP.get(fsdp_cfg.buffer_dtype, torch.bfloat16)

    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
    )


def _resolve_decoder_cls(model: nn.Module, fsdp_cfg, profile: ModelProfile) -> Optional[type]:
    """
    Priority:
        1. explicit names in fsdp_cfg.transformer_layer_cls (back-compat)
        2. auto-detected class from introspection profile
    """
    if fsdp_cfg.transformer_layer_cls:
        found = _find_layer_classes_by_name(model, fsdp_cfg.transformer_layer_cls)
        if found:
            return found[0]
        logger.warning(
            f"Manual transformer_layer_cls {fsdp_cfg.transformer_layer_cls} "
            "not found in model — falling back to auto-detection"
        )
    return profile.decoder_layer_cls


def _find_layer_classes_by_name(model: nn.Module, names: list[str]) -> list[type]:
    found: dict[str, type] = {}
    for module in model.modules():
        cls_name = module.__class__.__name__
        if cls_name in names and cls_name not in found:
            found[cls_name] = module.__class__
    missing = set(names) - set(found)
    if missing:
        logger.warning(f"FSDP2: layer classes not found in model: {missing}")
    return list(found.values())