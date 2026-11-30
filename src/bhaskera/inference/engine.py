"""
bhaskera.inference.engine
=========================
``InferenceEngine`` — one generation API over two backends:

  * ``vllm`` (preferred): paged attention, continuous batching, CUDA graphs,
    prefix caching, tensor parallelism; speculative decoding, quantized KV
    and the rest of vLLM's options pass through ``inference.vllm``.
  * ``hf`` (fallback): plain ``transformers`` ``generate()`` — CPU / MPS,
    no vLLM installed, or an architecture vLLM does not implement.

``inference.backend: auto`` (default) uses vLLM when it is importable and a
GPU is present, and falls back to HF — with the reason logged — if the vLLM
engine cannot be built for this model. Both backends render prompts
identically (tokenizer chat template → token ids), so switching backend
never changes what the model sees.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence, Union

from .text import Generation, Prompt

logger = logging.getLogger(__name__)


def _vllm_available() -> bool:
    try:
        import torch
        import vllm  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


class InferenceEngine:
    def __init__(self, cfg, model_name: Optional[str] = None):
        self.cfg = cfg
        self.icfg = cfg.inference
        self.model_name = model_name or cfg.model.name
        self.backend = None

    @property
    def backend_name(self) -> Optional[str]:
        return getattr(self.backend, "name", None)

    @property
    def tokenizer(self):
        return getattr(self.backend, "tokenizer", None)

    def load(self) -> "InferenceEngine":
        if self.backend is not None:
            return self
        want = str(self.icfg.backend).lower()
        if want not in ("auto", "vllm", "hf"):
            raise ValueError(f"inference.backend must be auto | vllm | hf, got {want!r}")
        if want == "vllm" or (want == "auto" and _vllm_available()):
            try:
                from .vllm_backend import VLLMBackend
                self.backend = VLLMBackend(self.cfg, self.model_name)
                return self
            except Exception as e:
                if want == "vllm":
                    raise
                logger.warning(f"vLLM backend unavailable for {self.model_name} "
                               f"({type(e).__name__}: {e}) — falling back to HF generate")
        elif want == "auto":
            logger.info("vLLM not importable or no GPU — using HF generate")
        from .hf_backend import HFBackend
        self.backend = HFBackend(self.cfg, self.model_name)
        return self

    def generate(
        self,
        prompts: Union[Prompt, Sequence[Prompt]],
        *,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        do_sample: Optional[bool] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        use_chat_template: Optional[bool] = None,
        system_prompt: Optional[str] = None,
    ) -> list[Generation]:
        """
        Generate one completion per prompt. A prompt is a string (wrapped as
        a user turn when the tokenizer has a chat template) or a list of
        ``{"role", "content"}`` messages. Unset arguments come from
        ``inference:`` in the config.
        """
        self.load()
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], dict)):
            prompts = [prompts]
        g = self.icfg
        def pick(v, d):
            return d if v is None else v
        return self.backend.generate(
            list(prompts),
            max_new_tokens=pick(max_new_tokens, g.max_new_tokens),
            temperature=pick(temperature, g.temperature),
            top_p=pick(top_p, g.top_p),
            top_k=pick(top_k, g.top_k),
            do_sample=pick(do_sample, g.do_sample),
            repetition_penalty=pick(repetition_penalty, g.repetition_penalty),
            stop=pick(stop, g.stop),
            seed=pick(seed, g.seed),
            use_chat_template=pick(use_chat_template, g.chat_template),
            system_prompt=pick(system_prompt, g.system_prompt),
        )

    def generate_text(self, prompts, **kwargs) -> list[str]:
        return [g.text for g in self.generate(prompts, **kwargs)]

    def __repr__(self) -> str:
        return f"InferenceEngine(model={self.model_name!r}, backend={self.backend_name or 'not loaded'})"
