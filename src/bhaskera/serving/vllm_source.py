"""
bhaskera.serving.vllm_source
============================
Adapter from Bhaskera's HF weight stream to vLLM's trainer-side
``WeightSource`` (vllm.distributed.weight_transfer), the interface every
vLLM weight-transfer engine (NCCL broadcast, CUDA IPC, ...) consumes for RL
weight syncs.

vLLM is imported lazily so the training stack never depends on it.

    from bhaskera.serving import make_vllm_weight_source
    source = make_vllm_weight_source(model, only_changed=True)
    # hand `source` to vLLM's trainer-side transfer engine; every trainer rank
    # iterates (FSDP all-gathers line up), rank 0 ships.

Every tensor is declared owned by every rank (``owners=None``): the stream
yields full, merged, un-fused tensors, so the engine's ``iter_full`` mode is
the one that applies. Names/shapes match the HF checkpoint, which is what
vLLM's model ``load_weights`` expects.
"""
from __future__ import annotations

from functools import cached_property

from torch import nn

from .hf_weights import hf_weight_metadata, iter_hf_weights


def make_vllm_weight_source(model: nn.Module, *, only_changed: bool = False):
    try:
        from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
    except ImportError as e:
        raise ImportError(
            "make_vllm_weight_source needs vLLM with weight_transfer "
            "(vllm.distributed.weight_transfer) importable in this process."
        ) from e

    class BhaskeraHFWeightSource(WeightSource):
        def __init__(self) -> None:
            self._model = model
            self._only_changed = only_changed

        @cached_property
        def metadata(self) -> list[ParamMeta]:
            return [ParamMeta(m.name, m.dtype, m.shape)
                    for m in hf_weight_metadata(self._model, only_changed=self._only_changed)]

        def iter_full(self):
            yield from iter_hf_weights(self._model, only_changed=self._only_changed)

    return BhaskeraHFWeightSource()
