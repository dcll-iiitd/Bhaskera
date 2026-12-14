"""
bhaskera.reranker.model
=======================
Build a cross-encoder: ``AutoModelForSequenceClassification`` with one output
logit (the relevance score), optionally wrapped in LoRA.

Federated-training notes
------------------------
* The classification head is part of the federated state.  A freshly created
  head is initialised under ``torch.manual_seed(training.seed)`` so every node
  starts from the *same* head; PEFT keeps it trainable (``modules_to_save``)
  and ``save_checkpoint(save_trainable_head=True)`` exports it next to the LoRA
  tensors, using the same key normalisation as :func:`load_adapter_state`.
* If the base checkpoint's head has a different shape (e.g. a 2-label
  cross-encoder) it is re-initialised to one label (``ignore_mismatched_sizes``).
"""
from __future__ import annotations

import logging
import os
from typing import Tuple

import torch
import torch.nn as nn

from bhaskera.distributed.checkpoint import normalize_adapter_key

logger = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_HEAD_HINTS = ("classifier", "score", "pooler", "lm_head", "embed")


def build_reranker(cfg, device: torch.device) -> Tuple[nn.Module, object]:
    """Return ``(model, tokenizer)`` on ``device``."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = cfg.model.name
    trust = bool(getattr(cfg.model, "trust_remote_code", False))

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    if tokenizer.pad_token is None:
        raise ValueError(f"Tokenizer for '{name}' has no pad/eos/sep token to pad with.")

    # With LoRA the base is frozen, so a low-precision load is safe; full
    # fine-tuning needs fp32 master weights (autocast does the bf16 compute).
    if cfg.lora.enabled:
        dtype = _DTYPES.get(str(cfg.model.dtype), torch.bfloat16)
    else:
        dtype = torch.float32

    torch.manual_seed(int(cfg.training.seed))      # identical fresh head on every node
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=1,
        torch_dtype=dtype,
        trust_remote_code=trust,
        ignore_mismatched_sizes=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if cfg.lora.enabled:
        model = _apply_lora(model, cfg)
        resume = getattr(cfg.lora, "resume_path", None)
        if resume and os.path.exists(resume):
            sd = torch.load(resume, map_location="cpu", weights_only=True)
            load_adapter_state(model, sd)

    # Trainable params stay fp32 (AdamW master weights); autocast handles compute.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Reranker {name} | params={total:,} trainable={trainable:,} "
        f"({100 * trainable / max(total, 1):.2f}%) | lora={cfg.lora.enabled}"
    )
    return model, tokenizer


def _lora_targets(model: nn.Module, configured) -> list[str]:
    if configured not in (["auto"], "auto", None, []):
        return list(configured)
    names = [
        n for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and not any(h in n for h in _HEAD_HINTS)
    ]
    if not names:
        raise ValueError("Could not find Linear layers to attach LoRA to; set lora.target_modules.")
    return names


def _apply_lora(model: nn.Module, cfg) -> nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model

    kwargs = dict(
        task_type=TaskType.SEQ_CLS,        # also keeps the classifier head trainable
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias="none",
        target_modules=_lora_targets(model, cfg.lora.target_modules),
    )
    if cfg.lora.modules_to_save:
        kwargs["modules_to_save"] = list(cfg.lora.modules_to_save)
    return get_peft_model(model, LoraConfig(**kwargs))


def load_adapter_state(model: nn.Module, sd: dict) -> int:
    """
    Copy federated adapter tensors (LoRA + head) into ``model``.

    Keys are matched after :func:`normalize_adapter_key`.  Raises if nothing
    matches — silently continuing would train from a random init and corrupt
    the federation.  Returns the number of tensors loaded.
    """
    params = {normalize_adapter_key(n): p for n, p in model.named_parameters() if p.requires_grad}
    matched = 0
    with torch.no_grad():
        for k, v in sd.items():
            p = params.get(normalize_adapter_key(k))
            if p is not None and p.shape == v.shape:
                p.copy_(v.to(device=p.device, dtype=p.dtype))
                matched += 1
    if matched == 0:
        raise RuntimeError(
            f"None of the {len(sd)} resume tensors matched a trainable parameter "
            f"(e.g. {next(iter(sd), None)!r} vs {next(iter(params), None)!r})."
        )
    if matched < len(params) or matched < len(sd):
        logger.warning(
            f"Adapter resume: loaded {matched} tensors "
            f"(file has {len(sd)}, model has {len(params)} trainable)"
        )
    else:
        logger.info(f"Adapter resume: loaded {matched} tensors")
    return matched


INIT_ADAPTER_FILE = "adapter_init.safetensors"


def export_adapter_state(model: nn.Module) -> dict:
    """Trainable tensors (LoRA + head) under their canonical on-disk keys, as fp32 CPU."""
    return {
        normalize_adapter_key(n): p.detach().cpu().float().contiguous()
        for n, p in model.named_parameters() if p.requires_grad
    }
