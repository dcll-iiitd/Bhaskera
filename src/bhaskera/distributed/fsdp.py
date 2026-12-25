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
  * sharding_strategy maps onto FSDP2's mesh and reshard_after_forward:
      FULL_SHARD         → 1-D mesh, True  (ZeRO-3: params re-gathered for backward)
      SHARD_GRAD_OP      → 1-D mesh, False (ZeRO-2: params stay gathered from
                           forward to backward; one all-gather per layer per
                           step instead of two, at the cost of holding one
                           micro-batch's worth of unsharded layers)
      HYBRID_SHARD       → 2-D mesh (replicate × shard), True: shard within
                           groups of fsdp.hybrid_shard_size GPUs (default: one
                           node), replicate across groups — all-gathers stay
                           on the fast intra-node links, only gradients cross
                           nodes (all-reduce over the replicate dimension)
      HYBRID_SHARD_ZERO2 → the same mesh, False
  * fsdp.cpu_offload: CPUOffloadPolicy on every unit. Sharded parameters,
    gradients and optimizer state live in (pinned) host memory; FSDP2 copies
    a layer to the GPU for its forward / backward and the optimizer steps on
    the CPU. The model is loaded in host memory and moved layer by layer by
    fully_shard, so GPU memory never holds the whole model.
  * MixedPrecisionPolicy is the SINGLE source of mixed-precision truth.
    The training loop no longer wraps forward in torch.autocast.
  * "auto" dtype resolution reads from the ModelProfile produced by
    introspect.py, so no layer-name hardcoding is required.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from bhaskera.introspect import ModelProfile, layer_cls_name
from .activation_ckpt import apply_activation_checkpointing

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}


def replicate_trainable_from_rank0(model: nn.Module, samples: int = 4096) -> int:
    """
    Make every trainable tensor identical on all ranks before sharding; returns how many were
    replaced by rank 0's copy. Collective.

    ``fully_shard`` keeps each rank's slice of *its own* copy and never compares them. Weights
    loaded from a checkpoint agree, but freshly initialised ones (LoRA matrices, new heads,
    resized embeddings) differ when ranks are seeded differently: under ``FULL_SHARD`` the model
    becomes a patchwork of the ranks' inits, under HSDP the replicas of one slice hold different
    values and train different models for the whole run (measured: EKA-1 LoRA, +0.01 loss,
    gradients uncorrelated with ``FULL_SHARD``'s). DDP avoids this by broadcasting rank 0's
    module at construction; this is the FSDP2 counterpart, limited to tensors that differ.
    Fingerprints (a strided sample of each tensor) find them in one small all-reduce.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return 0
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not params:
        return 0
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() \
        else torch.device("cpu")
    fp = torch.empty(len(params), 2, dtype=torch.float64)
    with torch.no_grad():
        for i, (_, p) in enumerate(params):
            flat = p.detach().reshape(-1)
            x = flat[:: max(1, flat.numel() // samples)].double()
            fp[i, 0], fp[i, 1] = x.sum(), x.abs().sum()
    hi, lo = fp.to(dev), -fp.to(dev)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    dist.all_reduce(lo, op=dist.ReduceOp.MAX)
    differ = ((hi + lo) != 0).any(dim=1).tolist()       # max != min on some rank
    fixed = [n for (n, _), d in zip(params, differ) if d]
    with torch.no_grad():
        for (n, p), d in zip(params, differ):
            if d:
                t = p.detach().to(dev).contiguous()
                dist.broadcast(t, src=0)
                p.data.copy_(t.to(p.device))
    if fixed and dist.get_rank() == 0:
        logger.warning(
            f"{len(fixed)} trainable tensors differed across ranks before sharding (e.g. "
            f"{', '.join(fixed[:3])}) and now hold rank 0's values. Freshly initialised weights "
            f"must be identical on all ranks: seed every rank the same before building the model.")
    return len(fixed)


def wrap_fsdp2(
    model: nn.Module,
    cfg,
    local_rank: int,
    profile: ModelProfile,
) -> nn.Module:
    try:
        from torch.distributed._composable.fsdp import (
            CPUOffloadPolicy,
            MixedPrecisionPolicy,
            OffloadPolicy,
            fully_shard,
        )
    except ImportError as e:
        raise ImportError(
            "FSDP2 requires PyTorch >= 2.4. "
            "Either upgrade PyTorch or set training.distributed.strategy: ddp."
        ) from e

    fsdp_cfg = cfg.training.distributed.fsdp
    replicate_trainable_from_rank0(model)
    mp_policy = _build_mp_policy(fsdp_cfg, profile, MixedPrecisionPolicy)
    decoder_cls = _resolve_decoder_cls(model, fsdp_cfg, profile)
    strategy = str(fsdp_cfg.sharding_strategy).upper()
    # Backstop for callers that skip config.validate_config(): never run a
    # different strategy than the one requested.
    if strategy not in _STRATEGIES:
        raise ValueError(f"fsdp.sharding_strategy {strategy!r}: use one of {sorted(_STRATEGIES)}")
    reshard = _STRATEGIES[strategy]
    offload = bool(getattr(fsdp_cfg, "cpu_offload", False))
    # Every unit gets the same mesh and offload policy: units of one model
    # must agree on both, or their DTensors and gradients cannot meet.
    common = dict(mesh=build_mesh(strategy, fsdp_cfg),
                  offload_policy=CPUOffloadPolicy(pin_memory=torch.cuda.is_available())
                  if offload else OffloadPolicy())

    # Step 0 — small modules the checkpoint keeps in fp32 get fp32 units.
    _shard_high_precision_modules(model, profile, mp_policy, fully_shard, MixedPrecisionPolicy,
                                  **common)

    # Step 1 — per-expert units are refused. FSDP2 all-gathers a unit when
    # its module is called; a per-expert loop calls only the experts its
    # tokens were routed to, so ranks that route differently issue different
    # all-gathers and the collectives misalign (gloo: "collective mismatch";
    # NCCL: hang or mixed-up weights) — intermittently, since real batches
    # usually reach every expert on every rank. Gradients are covered by
    # set_reduce_scatter_unused_params; forward all-gathers cannot be.
    if fsdp_cfg.shard_experts_individually and profile.expert_modules:
        raise ValueError(
            "training.distributed.fsdp.shard_experts_individually: per-expert FSDP units break "
            "when ranks route tokens to different experts (each rank all-gathers only the experts "
            "it calls, so collectives misalign). Remove the option: experts are then sharded with "
            "their decoder layer, which is also faster (one all-gather per layer instead of one "
            "per expert).")

    # Step 2 — per-decoder-layer sharding.
    if decoder_cls is not None:
        layer_count = 0
        for module in model.modules():
            if isinstance(module, decoder_cls):
                fully_shard(module, mp_policy=mp_policy, reshard_after_forward=reshard, **common)
                layer_count += 1
        logger.info(
            f"FSDP2: per-layer sharding applied to {layer_count} "
            f"{layer_cls_name(decoder_cls)} layers (reshard_after_forward={reshard})"
        )
    else:
        logger.warning(
            "No decoder layer class found — applying fully_shard to root only. "
            "Memory use will be suboptimal."
        )

    # Step 3 — root.
    fully_shard(model, mp_policy=mp_policy, **common)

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

    mesh = common["mesh"]
    logger.info(
        f"FSDP2 wrap complete | strategy={strategy} | "
        f"mesh={tuple(mesh.shape) if mesh is not None else 'world'} | "
        f"reshard_after_forward={reshard} | cpu_offload={offload} | "
        f"param_dtype={mp_policy.param_dtype} | "
        f"reduce_dtype={mp_policy.reduce_dtype} | moe={profile.is_moe} | "
        f"ac={fsdp_cfg.activation_checkpointing}"
    )
    return model


# Strategy → reshard_after_forward. HYBRID_* additionally use a 2-D mesh.
_STRATEGIES = {
    "FULL_SHARD": True, "ZERO3": True,
    "SHARD_GRAD_OP": False, "ZERO2": False,
    "HYBRID_SHARD": True, "HYBRID_SHARD_ZERO2": False,
}


def _gpus_per_node() -> int:
    # Ray Train and torchrun both export LOCAL_WORLD_SIZE (workers on this node).
    v = os.environ.get("LOCAL_WORLD_SIZE")
    if v and v.isdigit() and int(v) > 0:
        return int(v)
    return torch.cuda.device_count() or dist.get_world_size()


def build_mesh(strategy: str, fsdp_cfg):
    """
    ``None`` (FSDP2's default 1-D mesh over all ranks) for FULL_SHARD /
    SHARD_GRAD_OP; a ``(replicate, shard)`` mesh for HYBRID_*: shard groups
    of ``fsdp.hybrid_shard_size`` consecutive ranks (default: one node).
    """
    if not strategy.startswith("HYBRID"):
        return None
    from torch.distributed.device_mesh import init_device_mesh
    world = dist.get_world_size()
    shard = int(getattr(fsdp_cfg, "hybrid_shard_size", 0) or 0) or _gpus_per_node()
    if shard < 1 or world % shard:
        raise ValueError(
            f"fsdp.sharding_strategy {strategy}: hybrid_shard_size={shard} must divide the "
            f"number of workers ({world}); set training.distributed.fsdp.hybrid_shard_size")
    if shard == world:
        logger.warning(f"FSDP2 {strategy}: one shard group spans all {world} workers — this is "
                       f"{'FULL_SHARD' if _STRATEGIES[strategy] else 'SHARD_GRAD_OP'} with extra "
                       f"bookkeeping; set hybrid_shard_size smaller to replicate across groups")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return init_device_mesh(device, (world // shard, shard), mesh_dim_names=("replicate", "shard"))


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
                                  MixedPrecisionPolicy, **common) -> int:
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
        fully_shard(mod, mp_policy=policy, **common)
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
            return found[0] if len(found) == 1 else tuple(found)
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