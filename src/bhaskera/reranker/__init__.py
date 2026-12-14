"""
bhaskera.reranker
=================
Cross-encoder re-ranker training (``task: reranker``).

    data     — JSONL loading (grouped and pointwise layouts), group sampling
    losses   — listwise / pairwise / pointwise losses, MRR / NDCG / Recall
    model    — AutoModelForSequenceClassification (+ LoRA with trainable head)
    trainer  — DDP training loop, evaluation, checkpointing
"""
from __future__ import annotations
