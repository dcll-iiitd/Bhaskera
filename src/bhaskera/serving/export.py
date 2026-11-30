"""
bhaskera.serving.export
=======================
Write a training model as a self-contained Hugging Face model directory —
sharded ``*.safetensors`` + index + every non-weight file of the source
model (config, generation config, tokenizer, chat template, remote modeling
code) — so ``vllm serve <dir>``, ``LLM(model=<dir>)`` and
``AutoModelForCausalLM.from_pretrained(<dir>)`` load it with no conversion.

Collective under FSDP (all ranks call, rank 0 writes). Writes go to
``<out_dir>.tmp`` and are renamed into place, so a half-written export is
never mistaken for a servable model (mirrors the checkpoint sentinel rule).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from .hf_weights import iter_hf_weights

logger = logging.getLogger(__name__)

# Everything a serving stack needs besides weights. Weight files and their
# indexes are excluded — the export writes its own.
_AUX_PATTERNS = [
    "*.json", "*.py", "*.model", "*.txt", "*.jinja", "*.tiktoken", "*.vocab",
    "tokenizer*", "LICENSE*", "NOTICE*", "README*",
]
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def resolve_source_dir(model_name: str) -> str:
    """Local directory holding the source model's non-weight files."""
    if os.path.isdir(model_name):
        return model_name
    from huggingface_hub import snapshot_download
    return snapshot_download(model_name, allow_patterns=_AUX_PATTERNS)


_ST_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16,
              "F64": torch.float64, "F8_E4M3": getattr(torch, "float8_e4m3fn", None)}


def _source_dtypes(source: str) -> dict[str, torch.dtype]:
    """Per-tensor dtypes of the source safetensors checkpoint (headers only)."""
    try:
        import struct
        if os.path.isdir(source):
            src = source
        else:
            from huggingface_hub import snapshot_download
            src = snapshot_download(source, allow_patterns=["*.safetensors", "*.json"])
        out: dict[str, torch.dtype] = {}
        for f in Path(src).glob("*.safetensors"):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for k, v in header.items():
                if k != "__metadata__" and _ST_DTYPES.get(v.get("dtype")) is not None:
                    out[k] = _ST_DTYPES[v["dtype"]]
        return out
    except Exception as e:
        logger.debug(f"source dtype lookup skipped: {e}")
        return {}


def _copy_aux_files(src: str, dst: str) -> None:
    for p in Path(src).iterdir():
        if not p.is_file() or p.name in _WEIGHT_INDEXES or p.name.endswith(_WEIGHT_SUFFIXES):
            continue
        shutil.copy2(p, Path(dst) / p.name)


def export_hf(
    model: nn.Module,
    out_dir: str,
    *,
    source: str,
    max_shard_bytes: int = 5 * 1024**3,
    dtype: torch.dtype | None = None,
    match_source_dtypes: bool = True,
) -> str | None:
    """
    Export ``model`` to ``out_dir`` as a HF model directory.

    Args:
        model:  the training model — plain, PEFT-wrapped, FSDP2 or DDP.
        out_dir: destination directory (replaced atomically).
        source: HF repo id or local path of the model it was loaded from;
                supplies config/tokenizer/remote-code files.
        max_shard_bytes: safetensors shard size.
        dtype:  optional cast for every floating tensor (default: as trained).
        match_source_dtypes: when ``dtype`` is None, write each tensor in the
                dtype the source checkpoint stores it in (e.g. fp32 router
                biases next to bf16 weights). Only ever an upcast of what
                training held, so values are preserved exactly, and loaders
                see the same layout as the original checkpoint.

    Returns ``out_dir`` on rank 0, ``None`` elsewhere.
    """
    from safetensors.torch import save_file

    rank = _rank()
    src_dtypes = _source_dtypes(source) if (rank == 0 and dtype is None and match_source_dtypes) else {}
    tmp = out_dir.rstrip("/") + ".tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        Path(tmp).mkdir(parents=True)

    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shards: list[dict[str, torch.Tensor]] = []
    weight_map: dict[str, int] = {}
    total = 0

    def flush():
        nonlocal shard, shard_bytes
        if shard:
            shards.append(shard)
            # Written immediately so host memory holds at most one shard.
            idx = len(shards)
            save_file(shard, os.path.join(tmp, f"_shard_{idx:05d}.safetensors"),
                      metadata={"format": "pt"})
            shards[-1] = {k: None for k in shard}  # keep names only
            shard, shard_bytes = {}, 0

    for name, t in iter_hf_weights(model):        # collective: every rank iterates
        if rank != 0:
            continue
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        elif name in src_dtypes and t.is_floating_point() and src_dtypes[name] != t.dtype:
            t = t.to(src_dtypes[name])
        t = t.to("cpu", copy=True).contiguous()
        nbytes = t.numel() * t.element_size()
        if shard and shard_bytes + nbytes > max_shard_bytes:
            flush()
        shard[name] = t
        shard_bytes += nbytes
        total += nbytes
        weight_map[name] = len(shards) + 1
    if rank == 0:
        flush()

    if rank == 0:
        n = len(shards)
        final_map = {}
        for i in range(1, n + 1):
            final = f"model-{i:05d}-of-{n:05d}.safetensors"
            os.rename(os.path.join(tmp, f"_shard_{i:05d}.safetensors"), os.path.join(tmp, final))
            for k, v in weight_map.items():
                if v == i:
                    final_map[k] = final
        with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": final_map}, f, indent=2)
        _copy_aux_files(resolve_source_dir(source), tmp)
        if dtype is not None:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path) as f:
                c = json.load(f)
            name = str(dtype).replace("torch.", "")
            c["torch_dtype"] = c["dtype"] = name
            with open(cfg_path, "w") as f:
                json.dump(c, f, indent=2)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.rename(tmp, out_dir)
        logger.info(f"HF export → {out_dir} ({len(final_map)} tensors, "
                    f"{total / 1024**3:.1f} GiB, {n} shards)")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return out_dir if rank == 0 else None
