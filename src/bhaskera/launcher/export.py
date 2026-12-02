"""
bhaskera-export
===============
Convert Bhaskera training checkpoints (sharded DCP) into standard Hugging Face
model directories — for ``from_pretrained``, ``vllm serve`` or the Hub.

    # one checkpoint
    bhaskera-export --config run.yaml --checkpoint checkpoints/run/step_0004000 --out export/run
    # the newest checkpoint of the run (checkpoint.save_dir in the config)
    bhaskera-export --config run.yaml --latest --out export/run
    # every complete checkpoint -> export/run/step_XXXXXXX/
    bhaskera-export --config run.yaml --all --out export/run
    # LoRA runs: merged model (default), adapter only, or both
    bhaskera-export --config run.yaml --latest --out export/run --lora adapter

The model is rebuilt on CPU exactly as training built it (same config: fused
MoE experts, LoRA targets, dtypes) so the checkpoint's names line up; the DCP
shards are loaded without a process group. No GPU is needed.

* ``merged`` — the weights go through the same stream the RL weight sync
  uses: LoRA merged into the base weights, fused experts split back,
  original checkpoint names and dtypes, plus the source model's config,
  tokenizer, chat template and remote code. A complete standalone model.
* ``adapter`` — the PEFT adapter only (``adapter_config.json`` +
  ``adapter_model.safetensors``, tokenizer files alongside). Load it with
  ``PeftModel.from_pretrained(base, dir)`` or serve it with vLLM's LoRA
  support on top of the original base model.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys

logger = logging.getLogger("bhaskera.export")

_STEP_DIR = re.compile(r"^step_\d+$")


def complete_checkpoints(save_dir: str) -> list[str]:
    """Complete checkpoints (with the ``.complete`` sentinel) under ``save_dir``, oldest first."""
    if not save_dir or not os.path.isdir(save_dir):
        return []
    steps = [d for d in os.listdir(save_dir)
             if _STEP_DIR.match(d) and os.path.exists(os.path.join(save_dir, d, ".complete"))]
    return [os.path.join(save_dir, d) for d in sorted(steps, key=lambda d: int(d.split("_")[1]))]


def _load_checkpoint(model, ckpt_dir: str) -> None:
    import torch.distributed.checkpoint as dcp
    if not os.path.exists(os.path.join(ckpt_dir, ".complete")):
        raise SystemExit(f"{ckpt_dir} has no .complete sentinel — refusing a partial checkpoint")
    sd = {"model": model.state_dict()}
    dcp.load(sd, storage_reader=dcp.FileSystemReader(os.path.join(ckpt_dir, "model")), no_dist=True)
    model.load_state_dict(sd["model"])
    logger.info(f"Loaded checkpoint {ckpt_dir}")


def _is_peft(model) -> bool:
    try:
        from peft import PeftModel
    except ImportError:
        return False
    return isinstance(model, PeftModel)


def save_adapter(model, out_dir: str, source: str) -> None:
    """Write the PEFT adapter (plus tokenizer files) to ``out_dir`` atomically."""
    names = [n for n, _ in model.named_parameters() if "lora_" in n]
    fused = [n for n in names if ".experts.w_in" in n or ".experts.w_out" in n]
    if fused:
        raise SystemExit(
            "This run put LoRA on MoE experts that Bhaskera fused for training "
            f"(e.g. {fused[0]}); an adapter-only export would not match the original "
            "model's modules. Use --lora merged.")
    tmp = out_dir.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    try:                                   # tokenizer / chat template next to the adapter
        from bhaskera.serving.export import resolve_source_dir
        src = resolve_source_dir(source)
        for f in os.listdir(src):
            if f.startswith(("tokenizer", "special_tokens", "chat_template")) or f.endswith((".model", ".jinja", ".tiktoken")):
                shutil.copy2(os.path.join(src, f), os.path.join(tmp, f))
    except Exception as e:                 # adapter is still valid without tokenizer files
        logger.warning(f"tokenizer files not copied: {e}")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    logger.info(f"Wrote LoRA adapter to {out_dir}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Convert Bhaskera checkpoints into Hugging Face model directories")
    p.add_argument("--config", required=True, help="the training YAML the checkpoints came from")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--checkpoint", default=None,
                       help="one checkpoint dir (step_XXXXXXX); omit all three to export the model as built")
    which.add_argument("--latest", action="store_true",
                       help="the newest complete checkpoint under checkpoint.save_dir")
    which.add_argument("--all", action="store_true",
                       help="every complete checkpoint under checkpoint.save_dir -> <out>/step_XXXXXXX")
    p.add_argument("--save-dir", default=None,
                   help="checkpoint folder for --latest / --all (default: checkpoint.save_dir from the config)")
    p.add_argument("--out", required=True, help="output directory (replaced atomically)")
    p.add_argument("--lora", choices=["merged", "adapter", "both"], default="merged",
                   help="LoRA runs: merged standalone model (default), PEFT adapter only, or both "
                        "(both -> <out>/merged and <out>/adapter)")
    p.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"],
                   help="cast floating tensors of the merged model (default: source dtypes)")
    p.add_argument("--shard-gb", type=float, default=5.0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s] %(levelname)s %(message)s")

    import torch

    from bhaskera.config import load_config
    from bhaskera.models import build_model
    from bhaskera.plugins.loader import load_plugins
    from bhaskera.serving import export_hf

    cfg = load_config(args.config)
    load_plugins(cfg)

    if args.all or args.latest:
        save_dir = os.path.abspath(args.save_dir) if args.save_dir else cfg.checkpoint.save_dir
        found = complete_checkpoints(save_dir)
        if not found:
            raise SystemExit(f"no complete checkpoints (step_*/.complete) under {save_dir}")
        jobs = [(c, os.path.join(args.out, os.path.basename(c))) for c in found] if args.all \
            else [(found[-1], args.out)]
    else:
        jobs = [(args.checkpoint, args.out)]

    # No GPU needed: flash-attn refuses to initialise without CUDA, and the
    # attention kernel choice does not affect parameter names or values.
    # "eager" rather than "sdpa": every architecture implements it (Gemma-2,
    # for one, rejects SDPA because of its attention soft-capping).
    if not torch.cuda.is_available():
        cfg.model.attn_impl = "eager"
    model, _ = build_model(cfg, torch.device("cpu"))
    peft = _is_peft(model)
    if args.lora != "merged" and not peft:
        raise SystemExit("--lora adapter/both needs a LoRA run (lora.enabled: true in the config)")
    dtype = getattr(torch, args.dtype) if args.dtype else None

    for ckpt, out in jobs:
        if ckpt:
            _load_checkpoint(model, ckpt)
        targets = {"merged": [("merged", out)], "adapter": [("adapter", out)],
                   "both": [("merged", os.path.join(out, "merged")), ("adapter", os.path.join(out, "adapter"))]}
        for kind, dst in targets[args.lora if peft else "merged"]:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if kind == "merged":
                export_hf(model, dst, source=cfg.model.name, dtype=dtype,
                          max_shard_bytes=int(args.shard_gb * 1024**3))
            else:
                save_adapter(model, dst, cfg.model.name)
    logger.info(f"Exported {len(jobs)} checkpoint(s) to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
