"""CPU tests for padding-free varlen packing (trainer/packing.py)."""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from bhaskera.trainer.packing import (
    flatten_packed_batch, mask_document_starts, verify_packed_attention,
)


def _batch():
    # row 0: doc A (3 tok) + doc B (2 tok) + 1 pad; row 1: doc C (4 tok) + 2 pad
    ids = torch.tensor([[11, 12, 13, 21, 22, 0], [31, 32, 33, 34, 0, 0]])
    lab = torch.tensor([[-100, 12, 13, 21, 22, -100], [31, 32, 33, 34, -100, -100]])
    pos = torch.tensor([[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 0, 0]])
    seq = torch.tensor([[1, 1, 1, 2, 2, 0], [1, 1, 1, 1, 0, 0]])
    return ids, lab, pos, seq


def test_mask_document_starts_blocks_cross_document_targets():
    ids, lab, pos, seq = _batch()
    out = mask_document_starts(lab, seq, pos)
    assert out[0, 3] == -100            # doc B's first token is never predicted from doc A
    assert out[0, 4] == 22 and out[0, 1] == 12
    assert out[1, 0] == -100


def test_flatten_drops_padding_and_builds_cu_seqlens():
    ids, lab, pos, seq = _batch()
    fi, fl, fp, cu, mx = flatten_packed_batch(ids, lab, pos, seq)
    assert fi.tolist() == [[11, 12, 13, 21, 22, 31, 32, 33, 34]]
    assert fp.tolist() == [[0, 1, 2, 0, 1, 0, 1, 2, 3]]
    assert cu.tolist() == [0, 3, 5, 9] and cu.dtype == torch.int32
    assert mx == 4
    assert fl.tolist() == [[-100, 12, 13, -100, 22, -100, 32, 33, 34]]


class _ToyLM(nn.Module):
    """One attention layer. ``mode`` picks what it honours for packing."""

    def __init__(self, mode):
        super().__init__()
        torch.manual_seed(0)
        self.mode = mode
        self.emb = nn.Embedding(1000, 16)
        self.qkv = nn.Linear(16, 48)
        self.head = nn.Linear(16, 1000)

    def forward(self, input_ids, position_ids=None, use_cache=False, cu_seq_lens_q=None, **kw):
        h = self.emb(input_ids) * (1 + 0.1 * position_ids.unsqueeze(-1).float())
        q, k, v = self.qkv(h).chunk(3, -1)
        n = input_ids.shape[1]
        if self.mode == "kwargs" and cu_seq_lens_q is not None:
            bounds = cu_seq_lens_q.tolist()
        elif self.mode == "posids":
            starts = [i for i in range(n) if position_ids[0, i] == 0] + [n]
            bounds = starts
        else:  # leaky: ignores packing entirely
            bounds = [0, n]
        outs = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            outs.append(F.scaled_dot_product_attention(q[:, s:e], k[:, s:e], v[:, s:e], is_causal=True))
        return types.SimpleNamespace(logits=self.head(torch.cat(outs, 1)))

    def get_input_embeddings(self):
        return self.emb


def test_probe_detects_supported_and_leaky_models():
    dev = torch.device("cpu")
    assert verify_packed_attention(_ToyLM("kwargs"), dev) == "kwargs"
    # honours position resets only: the kwargs probe passes too (kwargs are ignored)
    assert verify_packed_attention(_ToyLM("posids"), dev) in ("kwargs", "position_ids")
    assert verify_packed_attention(_ToyLM("leaky"), dev) is None


class _MaskOnlyLM(torch.nn.Module):
    """Tokens interact only through attention under the given 4-D mask (optionally + a running sum)."""

    def __init__(self, ssm: bool):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.ssm = torch.nn.Embedding(1100, 8), ssm
        self.q, self.k, self.head = (torch.nn.Linear(8, 8), torch.nn.Linear(8, 8),
                                     torch.nn.Linear(8, 1100))

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **_):
        import types as _t
        h = self.emb(input_ids)
        if self.ssm:                              # state carried token to token, ignoring the mask
            h = h + 0.1 * torch.cumsum(h, dim=1)
        att = (self.q(h) @ self.k(h).transpose(1, 2)).unsqueeze(1) + attention_mask
        h = (att.softmax(-1).squeeze(1)) @ h
        return _t.SimpleNamespace(logits=self.head(h))


def test_mask4d_probe_accepts_attention_only_models():
    from bhaskera.trainer.packing import verify_mask4d_isolation
    assert verify_mask4d_isolation(_MaskOnlyLM(ssm=False), torch.device("cpu"), torch.float32)


def test_mask4d_probe_rejects_models_that_mix_tokens_outside_attention():
    from bhaskera.trainer.packing import verify_mask4d_isolation
    assert not verify_mask4d_isolation(_MaskOnlyLM(ssm=True), torch.device("cpu"), torch.float32)
