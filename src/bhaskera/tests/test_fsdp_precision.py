"""Detection of modules the checkpoint keeps in fp32 (generic: by dtype, not by name)."""
from __future__ import annotations

import torch
import torch.nn as nn

from bhaskera.distributed import fsdp as F


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(8, 8)
        self.router = nn.Linear(8, 4, bias=False)     # kept in fp32 by the "checkpoint"
        self.router.bias_corr = nn.Parameter(torch.zeros(4), requires_grad=False)
        self.norm = nn.LayerNorm(8)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.big = nn.Linear(1024, 1024 + 1)          # fp32, above the (lowered) cap below
        self.body = nn.Linear(2048, 2048)             # the bf16 bulk of the model


def _toy():
    m = _Toy().to(torch.bfloat16)
    for b in m.layers:
        b.router.float()
    m.big.float()
    return m


def test_fp32_modules_found_by_dtype():
    m = _toy()
    old = F._MAX_REPLICATED_NUMEL
    F._MAX_REPLICATED_NUMEL = 1024 * 1024
    try:
        kept, large = F.high_precision_modules(m, torch.bfloat16)
    finally:
        F._MAX_REPLICATED_NUMEL = old
    assert [n for n, _ in kept] == ["layers.0.router", "layers.1.router"]
    assert [n for n, _ in large] == ["big"]


def test_nothing_to_do_when_training_in_fp32():
    assert F.high_precision_modules(_toy(), torch.float32) == ([], [])
    assert F.high_precision_modules(_toy(), None) == ([], [])


def test_model_stored_in_fp32_has_no_exceptions():
    # fp32 master weights with a bf16 compute policy: nothing is "kept" in fp32,
    # so nothing may be pulled out of FSDP.
    class _Small(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(64, 64), nn.Linear(64, 64)
    assert F.high_precision_modules(_Small(), torch.bfloat16) == ([], [])
