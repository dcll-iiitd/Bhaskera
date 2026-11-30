"""
bhaskera.inference
==================
Generation for any causal LM Bhaskera can train (or an exported checkpoint).

    from bhaskera.config import load_config
    from bhaskera.inference import InferenceEngine

    engine = InferenceEngine(load_config("configs/examples/inference.yaml"))
    for g in engine.generate(["Explain attention in one paragraph."]):
        print(g.text, g.completion_tokens)

Backends: vLLM (preferred) and plain HF ``generate()`` (fallback); see
``engine.py`` and ``Inference.md``.
"""
from __future__ import annotations

from .engine import InferenceEngine
from .text import Generation, split_reasoning, think_tags

__all__ = ["Generation", "InferenceEngine", "split_reasoning", "think_tags"]
