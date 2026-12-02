"""
bhaskera.inference.hf_backend
=============================
Fallback: plain ``transformers`` ``generate()`` with the library's own KV
cache. Runs anywhere transformers does (CPU, MPS, any GPU, architectures
vLLM does not implement). Prompts are left-padded and generated in
micro-batches of ``inference.batch_size``.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import torch

from .text import Generation, Prompt, render_prompt_ids, split_reasoning, strip_special, think_tags

logger = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _device_map(device: str):
    if device == "auto":
        return "auto" if torch.cuda.is_available() else None
    return {"": device}


class HFBackend:
    name = "hf"

    def __init__(self, cfg, model_name: str):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        from bhaskera.models.remote_compat import honour_legacy_flags, restore_removed_helpers

        trust = bool(getattr(cfg.model, "trust_remote_code", False))
        attn = getattr(cfg.model, "attn_impl", None)
        if not torch.cuda.is_available() and attn and attn.startswith("flash"):
            # No FlashAttention without CUDA: let transformers pick its default
            # (SDPA where the model supports it, eager otherwise — e.g. Gemma-2).
            attn = None
        if trust:
            restore_removed_helpers()
        mcfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust,
                                          **({"attn_implementation": attn} if attn else {}))
        honour_legacy_flags(mcfg, trust)
        dtype = _DTYPES.get(getattr(cfg.model, "dtype", "auto"), "auto")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, config=mcfg, dtype=dtype, trust_remote_code=trust,
            device_map=_device_map(cfg.inference.device),
            **({"attn_implementation": attn} if attn else {}),
        ).eval()
        if trust:
            from bhaskera.models.remote_compat import restore_nonpersistent_buffers
            restore_nonpersistent_buffers(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.batch_size = max(1, int(cfg.inference.batch_size))
        self.tags = think_tags(self.tokenizer)
        self.device = next(self.model.parameters()).device
        logger.info(f"HF backend: {model_name} on {self.device} "
                    f"(attn={self.model.config._attn_implementation}, dtype={self.model.dtype})")

    @torch.inference_mode()
    def generate(self, prompts: Sequence[Prompt], *, max_new_tokens: int, temperature: float,
                 top_p: float, top_k: int, do_sample: bool, repetition_penalty: float,
                 stop: Optional[list[str]], seed: Optional[int], use_chat_template: bool,
                 system_prompt: Optional[str]) -> list[Generation]:
        if seed is not None:
            torch.manual_seed(seed)
        tok = self.tokenizer
        ids = [render_prompt_ids(tok, p, use_chat_template=use_chat_template,
                                 system_prompt=system_prompt) for p in prompts]
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                          repetition_penalty=repetition_penalty, pad_token_id=tok.pad_token_id)
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p)
            if top_k and top_k > 0:
                gen_kwargs["top_k"] = top_k
        if stop:
            gen_kwargs.update(stop_strings=list(stop), tokenizer=tok)
        gc_eos = self.model.generation_config.eos_token_id
        eos = ({tok.eos_token_id} | set(gc_eos if isinstance(gc_eos, list) else [gc_eos])) - {None}

        out: list[Generation] = []
        keep = self.tags or ()
        for s in range(0, len(ids), self.batch_size):
            chunk = ids[s:s + self.batch_size]
            enc = tok.pad({"input_ids": chunk}, return_tensors="pt").to(self.device)
            seqs = self.model.generate(**enc, **gen_kwargs)
            plen = enc["input_ids"].shape[1]
            for row, p_ids in zip(seqs, chunk):
                new = row[plen:].tolist()
                n, finish = len(new), "length"
                for j, t in enumerate(new):
                    if t in eos:
                        n, finish = j, "stop"
                        break
                if finish == "length":
                    while n and new[n - 1] == tok.pad_token_id:
                        n -= 1
                raw = strip_special(tok.decode(new[:n], skip_special_tokens=False), tok, keep)
                if stop:
                    for st in stop:
                        if st in raw:
                            raw, finish = raw.split(st, 1)[0], "stop"
                answer, reasoning = split_reasoning(raw, self.tags)
                out.append(Generation(text=answer, reasoning=reasoning, raw=raw,
                                      prompt_tokens=len(p_ids), completion_tokens=n,
                                      finish_reason=finish))
        return out
