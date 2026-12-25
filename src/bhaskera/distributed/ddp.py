"""
bhaskera.distributed.ddp
========================
DDP wrap. MoE-aware: forces find_unused_parameters=True for MoE so routing
to a subset of experts per forward pass doesn't crash DDP.


"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.introspect import ModelProfile
from .activation_ckpt import apply_activation_checkpointing

logger = logging.getLogger(__name__)


def params_without_grad(model: nn.Module, profile: ModelProfile, device) -> list[str]:
    """
    Trainable tensors (per-expert MoE weights excluded) that get no gradient
    from one tiny forward / backward — modules the forward never calls, e.g.
    LoRA on a Linear whose parent reads ``.weight`` directly, or an
    inference-only head. DDP's reducer waits for every parameter's gradient
    and fails at the next step unless ``find_unused_parameters`` is on.

    Leaves the global RNG streams and gradients as they were. Returns ``[]``
    when the probe cannot run (the training loop reports such tensors after
    the first step anyway).
    """
    expert = {id(p) for m in (getattr(profile, "expert_modules", None) or []) for p in m.parameters()}
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in expert]
    if not named:
        return []
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    vocab = getattr(emb, "num_embeddings", None) or getattr(getattr(model, "config", None), "vocab_size", None)
    if not vocab:
        return []
    was_training = model.training
    devices = [device] if torch.device(device).type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            g = torch.Generator().manual_seed(0)
            ids = torch.randint(0, int(vocab), (1, 16), generator=g).to(device)
            model.train()
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
            logits = getattr(out, "logits", None)
            loss = logits.float().mean() if logits is not None else getattr(out, "loss", None)
            if loss is None:
                return []
            loss.backward()
        return [n for n, p in named if p.grad is None]
    except Exception as e:
        logger.debug(f"DDP unused-parameter probe skipped: {type(e).__name__}: {e}")
        return []
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def wrap_ddp(model: nn.Module, cfg, local_rank: int, profile: ModelProfile) -> nn.Module:
    ddp_cfg = cfg.training.distributed.ddp

    # ── Resolve find_unused_parameters ──────────────────────────────
    # MoE forces this on because expert routing means a different
    # subset of params is touched on every forward pass. Dense models
    # use the configured value (default False).
    find_unused = ddp_cfg.find_unused_parameters
    # Fused experts (models/moe_fused.py) touch every expert weight on
    # every step (grouped GEMM over all groups, zero-row groups included),
    # so the unused-parameter scan — and the static_graph ban it implies —
    # is only needed while some MoE block is still on its native forward
    # (its per-expert modules are then listed in profile.expert_modules).
    if profile.is_moe and profile.expert_modules and not find_unused:
        logger.warning(
            "MoE detected: forcing find_unused_parameters=True for DDP "
            "(not all expert params are used every forward pass)."
        )
        find_unused = True

    # ── Resolve static_graph ────────────────────────────────────────
    # DDP requires find_unused_parameters=False for static_graph=True.
    # Don't crash — log and disable.
    static_graph = ddp_cfg.static_graph
    if static_graph and find_unused:
        logger.warning(
            "DDP: static_graph=True is incompatible with "
            "find_unused_parameters=True (MoE forces the latter). "
            "Disabling static_graph for this run."
        )
        static_graph = False

    # ── Activation checkpointing (BEFORE the DDP wrap) ──────────────
    # apply_activation_checkpointing dispatches to:
    #   * MoE  → per-expert checkpointing (profile.expert_modules)
    #   * Dense → per-decoder-layer checkpointing
    # using torch's composable AC (>=2.4) with a legacy NO_REENTRANT
    # fallback. Both paths are safe with DDP because non-reentrant
    # checkpointing is gradient-correct under collective communications.
    if ddp_cfg.activation_checkpointing:
        apply_activation_checkpointing(
            model, profile, profile.decoder_layer_cls
        )
        logger.info(
            "DDP: activation checkpointing applied "
            "(per-decoder-layer)"
        )

    # ── Move and wrap ───────────────────────────────────────────────
    # NB: split the .to(local_rank) and DDP() onto separate statements
    # so AC's hook installation has already completed on the CPU/GPU
    # module before DDP snapshots the param graph.
    model = model.to(local_rank)

    # Parameters that never get a gradient (structurally unused) make DDP
    # fail at the second step; find them before wrapping.
    if not find_unused:
        unused = params_without_grad(model, profile, torch.device("cuda", local_rank)
                                     if torch.cuda.is_available() else torch.device("cpu"))
        if unused:
            logger.warning(
                f"DDP: {len(unused)} trainable tensors get no gradient (e.g. {unused[:3]}); "
                f"enabling find_unused_parameters. The training loop lists them after step 1.")
            find_unused = True
            if static_graph:
                logger.warning("DDP: disabling static_graph (incompatible with find_unused_parameters).")
                static_graph = False

    wrapped = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=find_unused,
        gradient_as_bucket_view=ddp_cfg.gradient_as_bucket_view,
        broadcast_buffers=ddp_cfg.broadcast_buffers,
        static_graph=static_graph,
    )

    # Stash the effective static_graph flag on the wrapper so the
    # training loop can detect it without re-reading cfg. PyTorch's
    # DDP exposes this via .static_graph in recent versions, but we
    # set a stable attribute name for cross-version compatibility.
    try:
        wrapped._bhaskera_static_graph = static_graph
    except Exception:
        pass

    logger.info(
        f"DDP wrap complete | find_unused={find_unused} "
        f"| ac={ddp_cfg.activation_checkpointing} "
        f"| static_graph={static_graph} "
        f"| moe={profile.is_moe}"
    )
    return wrapped
