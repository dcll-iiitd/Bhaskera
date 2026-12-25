"""
bhaskera.trainer.packing
========================
Utilities for First-Fit Decreasing (FFD) sequence packing,
including 4D block-diagonal mask generation and Flash Attention 2 helpers.
"""
from __future__ import annotations

import sys

import torch

def build_4d_attention_mask(seq_idx: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Builds a 4D block-diagonal causal attention mask from sequence IDs.

    Returns:
        Tensor of shape (batch_size, 1, seq_len, seq_len) with 0.0 for valid
        attention and -inf for masked attention.
    """
    batch_size, seq_len = seq_idx.shape
    device = seq_idx.device

    # 1. Base Causal Mask: (seq_len, seq_len)
    causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

    # 2. Document Boundaries: (batch_size, seq_len, seq_len)
    seq_idx_exp = seq_idx.unsqueeze(2)   # (batch_size, seq_len, 1)
    seq_idx_trans = seq_idx.unsqueeze(1) # (batch_size, 1, seq_len)
    doc_mask = (seq_idx_exp == seq_idx_trans) & (seq_idx_exp != 0)

    # 3. Combine masks
    valid_mask = doc_mask & causal_mask.unsqueeze(0)

    # 3b. Unmask fully-masked rows (padding positions, whose seq_idx == 0,
    # have no valid key to attend to under doc_mask). Mirrors HF's
    # AttentionMaskConverter._unmask_unattended: a row that is entirely
    # False would leave softmax over an empty set, which SDPA's fused
    # kernels can turn into NaN. These rows' outputs are discarded via the
    # -100 labels anyway, so it's safe to let them attend to everything.
    fully_masked_rows = valid_mask.sum(dim=-1, keepdim=True) == 0
    valid_mask = valid_mask | fully_masked_rows

    # 4. Convert to HF Additive Mask
    attn_mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device)
    attn_mask.masked_fill_(~valid_mask.unsqueeze(1), torch.finfo(dtype).min)

    return attn_mask


def prepare_flash_attention_varlen(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    position_ids: torch.Tensor,
    seq_idx: torch.Tensor
):
    """
    Optional helper: Flattens a packed batch and computes cu_seqlens
    for direct usage with flash_attn_varlen_func in custom architectures.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    valid_mask = (seq_idx != 0)

    flat_input_ids = input_ids[valid_mask]
    flat_labels = labels[valid_mask]
    flat_position_ids = position_ids[valid_mask]

    flat_seq_idx = seq_idx[valid_mask]
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, seq_len)
    flat_batch_indices = batch_indices[valid_mask]

    # Boundary triggering
    boundaries = torch.zeros(flat_seq_idx.size(0), dtype=torch.bool, device=device)
    boundaries[0] = True
    boundaries[1:] = (flat_batch_indices[1:] != flat_batch_indices[:-1]) | \
                     (flat_seq_idx[1:] != flat_seq_idx[:-1])

    boundary_indices = torch.nonzero(boundaries).squeeze(-1).to(torch.int32)
    total_tokens = torch.tensor([flat_input_ids.size(0)], dtype=torch.int32, device=device)
    cu_seqlens = torch.cat([boundary_indices, total_tokens])

    max_seqlen_in_batch = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()

    return flat_input_ids, flat_labels, flat_position_ids, cu_seqlens, max_seqlen_in_batch


# ---------------------------------------------------------------------------
# Padding-free varlen packing (long context)
# ---------------------------------------------------------------------------
# The 4-D mask above is O(S^2) per row (0.5 GB at S=16k in bf16) and only
# works with SDPA. For flash-attention models the packed rows are instead
# flattened into ONE row with per-document boundaries (cu_seqlens), which is
# the padding-free path of transformers' FA2 integration: no mask at all,
# no compute spent on padding, attention cost sum(len_i^2) instead of S^2.
# Whether a model honours it is verified, never assumed (remote modeling
# code may route attention through its own kernel) — see
# verify_packed_attention.

def _doc_boundaries(seq_idx: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Bool [B, S]: True where a new document segment starts."""
    b = torch.zeros_like(seq_idx, dtype=torch.bool)
    b[:, 0] = True
    b[:, 1:] = (seq_idx[:, 1:] != seq_idx[:, :-1]) | (position_ids[:, 1:] == 0)
    return b


def mask_document_starts(labels: torch.Tensor, seq_idx: torch.Tensor,
                         position_ids: torch.Tensor) -> torch.Tensor:
    """
    The causal shift (logit t predicts label t+1) would otherwise train the
    last token of one packed document to predict the first token of the
    next. Masking each document's first label removes that cross-document
    target; in-document targets are untouched.
    """
    return labels.masked_fill(_doc_boundaries(seq_idx, position_ids), -100)


def flatten_packed_batch(input_ids, labels, position_ids, seq_idx):
    """
    [B, S] packed rows → one [1, N] varlen row (padding dropped).

    Returns (input_ids, labels, position_ids, cu_seqlens int32, max_seqlen int).
    ``labels`` already have document starts masked.
    """
    labels = mask_document_starts(labels, seq_idx, position_ids)
    starts = _doc_boundaries(seq_idx, position_ids)
    valid = seq_idx != 0
    ids, lab, pos = input_ids[valid], labels[valid], position_ids[valid]
    st = starts[valid]
    st[0] = True
    n = ids.numel()
    cu = torch.cat([torch.nonzero(st).squeeze(-1),
                    torch.tensor([n], device=ids.device)]).to(torch.int32)
    max_len = int((cu[1:] - cu[:-1]).max().item())
    return ids.unsqueeze(0), lab.unsqueeze(0), pos.unsqueeze(0), cu, max_len


def varlen_kwargs(cu: torch.Tensor, max_len: int) -> dict:
    return dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len)


_PROBE_A, _PROBE_B = 48, 40


def verify_packed_attention(model: torch.nn.Module, device: torch.device) -> str | None:
    """
    Find a varlen calling convention under which this model keeps packed
    documents isolated.

    Test: in a packed row [doc 1 | doc 2], the gradient of a loss on doc 2's
    logits with respect to doc 1's input embeddings must be EXACTLY zero
    (and non-zero with respect to doc 2's own). That holds structurally
    under isolation — attention is block-diagonal, MoE routing is a
    per-token argmax, expert GEMMs act row by row — so it is immune to the
    bf16 noise that defeats value comparisons (for MoE, doc 1's content
    changes per-expert token counts, hence GEMM tiling, hence doc 2's
    rounding). The backward pass also exercises activation-checkpoint
    recompute, which must see the same document boundaries.

    Only the input gradient is computed (``torch.autograd.grad``), so
    parameter ``.grad`` and optimizer state are untouched. Collective under
    FSDP: every rank runs the same probe.

    Returns "kwargs" (explicit cu_seq_lens / max_length kwargs), "position_ids"
    (boundaries inferred from position resets), "kernel" (direct flash_attn_func
    calls routed to the varlen kernel; requires ``varlen_context``), or None.
    """
    import logging

    log = logging.getLogger(__name__)
    net = getattr(model, "module", None) if type(model).__name__ == "DistributedDataParallel" else None
    net = net or model
    a, b = _PROBE_A, _PROBE_B
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(100, 1000, (1, a + b), generator=g).to(device)
    pos = torch.cat([torch.arange(a), torch.arange(b)]).unsqueeze(0).to(device)
    cu = torch.tensor([0, a, a + b], dtype=torch.int32, device=device)

    captured: list = []

    def leaf(_mod, _inp, out):
        out = out.detach().requires_grad_(True)
        captured.append(out)
        return out

    emb_mod = net.get_input_embeddings()
    handle = emb_mod.register_forward_hook(leaf)
    was_training = net.training
    net.eval()
    try:
        for mode in ("kwargs", "position_ids", "kernel"):
            kw: dict = {}
            undo: list = []
            if mode == "kwargs":
                kw = varlen_kwargs(cu, a)
            if mode == "kernel":
                undo = install_kernel_varlen(net)
                if not undo:
                    continue
            captured.clear()
            ctx = varlen_context(cu, a, a + b) if mode == "kernel" else _null()
            try:
                with ctx:
                    out = net(input_ids=ids, position_ids=pos, use_cache=False, **kw).logits
                    loss = out[:, -b:].float().logsumexp(-1).sum()
                    (grad,) = torch.autograd.grad(loss, captured[0])
            except Exception as e:  # signature does not accept the kwargs, etc.
                log.info(f"packed attention probe ({mode}): {type(e).__name__}: {e}")
                uninstall_kernel_varlen(undo)
                continue
            cross = grad[0, :a].abs().max().item()
            own = grad[0, a:].abs().max().item()
            log.info(f"packed attention probe ({mode}): max|d doc2 / d doc1| = {cross:.2e} "
                     f"(doc2 self {own:.2e})")
            if cross == 0.0 and own > 0.0:
                return mode             # "kernel" keeps its routing installed
            uninstall_kernel_varlen(undo)
    finally:
        handle.remove()
        net.train(was_training)
    return None


def verify_mask4d_isolation(model: torch.nn.Module, device: torch.device,
                            dtype: torch.dtype) -> bool:
    """
    Same exact-zero gradient test as ``verify_packed_attention`` for the
    4-D block-diagonal mask path (SDPA / eager). The mask isolates
    *attention* only: a model that also mixes tokens elsewhere — state-space
    (Mamba) or convolution layers, linear attention — carries document 1
    into document 2 regardless, and must not be trained on packed rows.
    """
    import logging

    log = logging.getLogger(__name__)
    net = getattr(model, "module", None) if type(model).__name__ == "DistributedDataParallel" else None
    net = net or model
    a, b = _PROBE_A, _PROBE_B
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(100, 1000, (1, a + b), generator=g).to(device)
    pos = torch.cat([torch.arange(a), torch.arange(b)]).unsqueeze(0).to(device)
    seq_idx = torch.cat([torch.ones(a), torch.full((b,), 2)]).long().unsqueeze(0).to(device)
    captured: list = []

    def leaf(_mod, _inp, out):
        out = out.detach().requires_grad_(True)
        captured.append(out)
        return out

    handle = net.get_input_embeddings().register_forward_hook(leaf)
    was_training = net.training
    net.eval()
    try:
        mask = build_4d_attention_mask(seq_idx, dtype)
        out = net(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        loss = out[:, -b:].float().logsumexp(-1).sum()
        (grad,) = torch.autograd.grad(loss, captured[0])
    except Exception as e:
        log.info(f"packed 4-D mask probe: {type(e).__name__}: {e}")
        return False
    finally:
        handle.remove()
        net.train(was_training)
    cross = grad[0, :a].abs().max().item()
    own = grad[0, a:].abs().max().item()
    log.info(f"packed 4-D mask probe: max|d doc2 / d doc1| = {cross:.2e} (doc2 self {own:.2e})")
    return cross == 0.0 and own > 0.0


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# Kernel-level varlen (remote code that calls flash_attn_func directly)
# ---------------------------------------------------------------------------
# Some remote modeling files import ``flash_attn_func`` from the flash-attn
# package and call it on the whole row, bypassing transformers' FA2 helper —
# varlen kwargs and position resets are then ignored and packed documents
# attend to each other. For those models the module-level ``flash_attn_func``
# binding is routed to ``flash_attn_varlen_func`` with the current batch's
# cu_seqlens. Active only inside ``varlen_context`` (which the loop holds
# across forward AND backward, since activation checkpointing recomputes
# attention in backward), only for batch-1 inputs whose length matches the
# packed row, and only after verify_packed_attention proved it isolates docs.

_ACTIVE: list = [None]          # (cu_seqlens, max_len, total_tokens) or None
_FLASH_ARGS = ("dropout_p", "softmax_scale", "causal", "window_size", "softcap",
               "alibi_slopes", "deterministic", "return_attn_probs")


class varlen_context:
    def __init__(self, cu: torch.Tensor, max_len: int, total: int | None = None):
        self.state = (cu, int(max_len), int(cu[-1].item()) if total is None else int(total))

    def __enter__(self):
        _ACTIVE[0] = self.state
        return self

    def __exit__(self, *exc):
        _ACTIVE[0] = None
        return False


def _make_router(orig):
    def flash_attn_func(q, k, v, *args, **kwargs):
        st = _ACTIVE[0]
        if st is None or q.shape[0] != 1 or q.shape[1] != st[2]:
            return orig(q, k, v, *args, **kwargs)
        kw = dict(zip(_FLASH_ARGS, args))
        kw.update(kwargs)
        if kw.get("return_attn_probs"):
            return orig(q, k, v, *args, **kwargs)
        from flash_attn import flash_attn_varlen_func
        cu, mx, _ = st
        out = flash_attn_varlen_func(q[0], k[0], v[0], cu_seqlens_q=cu, cu_seqlens_k=cu,
                                     max_seqlen_q=mx, max_seqlen_k=mx, **kw)
        return out.unsqueeze(0)
    flash_attn_func._bhaskera_orig = orig
    return flash_attn_func


def _make_interface_router(orig):
    """Wrap transformers' registered flash_attention_2 function: inject the
    active cu_seqlens for models whose layers drop the varlen kwargs before
    reaching the attention interface."""
    def flash_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        st = _ACTIVE[0]
        if st is not None and query.shape[0] == 1 and query.shape[2] == st[2]:
            cu, mx, _ = st
            kwargs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=mx, max_length_k=mx)
            attention_mask = None
        return orig(module, query, key, value, attention_mask, *args, **kwargs)
    flash_attention_forward._bhaskera_orig = orig
    return flash_attention_forward


def install_kernel_varlen(model: torch.nn.Module) -> list:
    """
    Route a model's flash-attention calls through the active varlen context:
    module-level ``flash_attn_func`` bindings in the model's own modules, and
    transformers' registered ``flash_attention_2`` interface function.
    Returns an undo list for uninstall_kernel_varlen.
    """
    undo: list = []
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        cur = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
        if not hasattr(cur, "_bhaskera_orig"):
            ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = _make_interface_router(cur)
            undo.append((ALL_ATTENTION_FUNCTIONS, cur))
    except Exception:
        pass
    sites = []                                    # (binding name, originals, router factory)
    try:
        import flash_attn
        fa = {flash_attn.flash_attn_func}
        try:
            from flash_attn import flash_attn_interface
            fa.add(flash_attn_interface.flash_attn_func)
        except Exception:
            pass
        sites.append(("flash_attn_func", fa, _make_router))
    except Exception:
        pass
    try:
        from transformers import modeling_flash_attention_utils as mfa
        sites.append(("_flash_attention_forward", {mfa._flash_attention_forward}, _make_helper_router))
    except Exception:
        pass
    seen: set = set()
    for m in model.modules():
        mod = sys.modules.get(type(m).__module__)
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        for attr, originals, factory in sites:
            f = getattr(mod, attr, None)
            if f is not None and f in originals:
                setattr(mod, attr, factory(f))
                undo.append((mod, attr, f))
    return undo


def _make_helper_router(orig):
    """Wrap a module-level binding of transformers' _flash_attention_forward
    (query is [B, L, H, D]; attention_mask is the 4th argument)."""
    def _flash_attention_forward(query_states, key_states, value_states, attention_mask, *args, **kwargs):
        st = _ACTIVE[0]
        if st is not None and query_states.shape[0] == 1 and query_states.shape[1] == st[2]:
            cu, mx, _ = st
            kwargs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=mx, max_length_k=mx)
            attention_mask = None
        return orig(query_states, key_states, value_states, attention_mask, *args, **kwargs)
    _flash_attention_forward._bhaskera_orig = orig
    return _flash_attention_forward


def uninstall_kernel_varlen(undo: list) -> None:
    for rec in reversed(undo):
        if len(rec) == 3:                        # module-level binding
            setattr(rec[0], rec[1], rec[2])
        else:                                    # transformers AttentionInterface
            rec[0]["flash_attention_2"] = rec[1]
