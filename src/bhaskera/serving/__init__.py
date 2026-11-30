"""
bhaskera.serving
================
Hand trained weights to inference engines (vLLM) without format drift.

  * ``iter_hf_weights`` / ``hf_weight_metadata`` — the model's weights as
    HF-checkpoint-named full tensors (FSDP-gathered, LoRA-merged, MoE
    experts un-fused). The primitive for RL weight syncs.
  * ``export_hf`` — the same stream written as a servable HF directory.
  * ``make_vllm_weight_source`` — the stream as a vLLM ``WeightSource``.
"""
from __future__ import annotations

from .export import export_hf
from .hf_weights import HFTensorMeta, hf_weight_metadata, iter_hf_weights
from .vllm_source import make_vllm_weight_source

__all__ = [
    "HFTensorMeta", "export_hf", "hf_weight_metadata", "iter_hf_weights",
    "make_vllm_weight_source",
]
