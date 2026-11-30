"""
bhaskera.inference.vllm_backend
===============================
vLLM offline engine: paged KV cache, continuous batching, CUDA graphs,
prefix caching, tensor parallelism. All prompts of a call are submitted at
once and vLLM schedules them.

Anything vLLM's ``LLM(...)`` accepts that Bhaskera does not name (e.g.
``speculative_config``, ``quantization``, ``max_num_seqs``) passes through
``inference.vllm.engine_kwargs``.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

from .text import Generation, Prompt, render_prompt_ids, split_reasoning, strip_special, think_tags

logger = logging.getLogger(__name__)


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg, model_name: str):
        from vllm import LLM

        icfg, vcfg = cfg.inference, cfg.inference.vllm
        dtype = getattr(cfg.model, "dtype", "auto") or "auto"
        kwargs = dict(
            model=model_name,
            trust_remote_code=bool(getattr(cfg.model, "trust_remote_code", False)),
            dtype=dtype,
            tensor_parallel_size=int(vcfg.tensor_parallel_size),
            gpu_memory_utilization=float(vcfg.gpu_memory_utilization),
            enable_prefix_caching=bool(vcfg.enable_prefix_caching),
            kv_cache_dtype=str(vcfg.kv_cache_dtype),
            enforce_eager=bool(vcfg.enforce_eager),
        )
        if vcfg.max_model_len:
            kwargs["max_model_len"] = int(vcfg.max_model_len)
        if icfg.seed is not None:
            kwargs["seed"] = int(icfg.seed)
        kwargs.update(dict(vcfg.engine_kwargs or {}))
        logger.info(f"vLLM engine: {', '.join(f'{k}={v}' for k, v in kwargs.items() if k != 'model')}")
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.tags = think_tags(self.tokenizer)

    def generate(self, prompts: Sequence[Prompt], *, max_new_tokens: int, temperature: float,
                 top_p: float, top_k: int, do_sample: bool, repetition_penalty: float,
                 stop: Optional[list[str]], seed: Optional[int], use_chat_template: bool,
                 system_prompt: Optional[str]) -> list[Generation]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        ids = [render_prompt_ids(self.tokenizer, p, use_chat_template=use_chat_template,
                                 system_prompt=system_prompt) for p in prompts]
        sp = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature if do_sample else 0.0,
            top_p=top_p if do_sample else 1.0,
            top_k=top_k if (do_sample and top_k and top_k > 0) else -1,
            repetition_penalty=repetition_penalty,
            stop=stop or None,
            seed=seed,
            # Decoded with special tokens so think tags that are special
            # survive; other special tokens are stripped below.
            skip_special_tokens=False,
        )
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], sp, use_tqdm=False)
        keep = self.tags or ()
        result = []
        for o in outs:
            c = o.outputs[0]
            raw = strip_special(c.text, self.tokenizer, keep)
            answer, reasoning = split_reasoning(raw, self.tags)
            result.append(Generation(text=answer, reasoning=reasoning, raw=raw,
                                     prompt_tokens=len(o.prompt_token_ids or []),
                                     completion_tokens=len(c.token_ids),
                                     finish_reason=c.finish_reason))
        return result
