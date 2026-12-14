"""
bhaskera.reranker.data
======================
Data loading for cross-encoder re-ranker training.

Two JSONL row layouts are accepted (also ``.json`` arrays and ``.parquet``);
the layout is detected per row, so a file may even mix them.

1. Grouped — one row per query::

       {"query": "...", "positives": ["...", ...], "negatives": ["...", ...]}

   Accepted aliases: ``positive|pos|pos_passages`` and
   ``negative|neg|negs|hard_negatives``.  Either side may be a single string.
   A passage is a string or an object ``{"text": "...", "title": "..."}``.

2. Pointwise — one row per (query, passage) pair::

       {"query": "...", "passage": "...", "label": 1}

   Accepted aliases: ``document|text`` for the passage and ``score|relevance``
   for the label.  Rows are grouped by query text; ``label > positive_threshold``
   is a positive (so graded 0-3 relevance labels work too).

Queries without a positive are dropped (nothing to rank against) and counted
in a warning.
"""
from __future__ import annotations

import glob as _glob
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, List, Sequence

logger = logging.getLogger(__name__)

_POS_KEYS = ("positives", "positive", "pos", "pos_passages")
_NEG_KEYS = ("negatives", "negative", "neg", "negs", "hard_negatives")
_PASSAGE_KEYS = ("passage", "document", "text")
_LABEL_KEYS = ("label", "score", "relevance")
_SUFFIXES = (".jsonl", ".json", ".parquet")


@dataclass
class QueryGroup:
    query: str
    positives: List[str] = field(default_factory=list)
    negatives: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _resolve_files(path: str) -> List[str]:
    """Expand a file, directory or glob into a sorted list of data files."""
    p = Path(path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        found = sorted(f for f in p.rglob("*") if f.suffix.lower() in _SUFFIXES)
        return [str(f) for f in found]
    matches = sorted(_glob.glob(path))
    if not matches:
        raise FileNotFoundError(
            f"reranker data path '{path}' matched no files. "
            "Give a .jsonl/.json/.parquet file, a directory, or a glob."
        )
    return matches


def _iter_rows(file: str) -> Iterator[dict]:
    lower = file.lower()
    if lower.endswith(".parquet"):
        import pyarrow.parquet as pq
        yield from pq.read_table(file).to_pylist()
        return
    with open(file, "r", encoding="utf-8") as f:
        if lower.endswith(".json"):
            text = f.read()
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = [json.loads(line) for line in text.splitlines() if line.strip()]
            if isinstance(data, dict):
                data = [data]
            yield from data
            return
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{file}:{lineno}: invalid JSON ({e})") from e


def _first(row: dict, keys: Sequence[str]) -> Any:
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def _text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        body = x.get("text") or x.get("passage") or x.get("contents") or ""
        title = x.get("title")
        return f"{title} {body}".strip() if title else str(body)
    return str(x)


def _as_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (str, dict)):
        return [_text(x)]
    return [_text(i) for i in x]


def load_groups(path: str, positive_threshold: float = 0.5) -> List[QueryGroup]:
    """Load ``path`` into one :class:`QueryGroup` per distinct query."""
    files = _resolve_files(path)
    groups: dict[str, QueryGroup] = {}
    n_rows = 0

    for file in files:
        for i, row in enumerate(_iter_rows(file), 1):
            n_rows += 1
            if not isinstance(row, dict) or "query" not in row:
                raise ValueError(f"{file}: row {i} has no 'query' field: {str(row)[:120]}")
            query = _text(row["query"])
            g = groups.setdefault(query, QueryGroup(query=query))

            pos = _first(row, _POS_KEYS)
            neg = _first(row, _NEG_KEYS)
            if pos is not None or neg is not None:           # layout 1: grouped
                g.positives.extend(_as_list(pos))
                g.negatives.extend(_as_list(neg))
                continue

            passage = _first(row, _PASSAGE_KEYS)
            label = _first(row, _LABEL_KEYS)
            if passage is None or label is None:             # layout 2 needs both
                raise ValueError(
                    f"{file}: row {i} matches neither layout. Expected "
                    f"query + positives/negatives, or query + passage + label. "
                    f"Got keys: {sorted(row)}"
                )
            (g.positives if float(label) > positive_threshold else g.negatives).append(
                _text(passage)
            )

    out = [g for g in groups.values() if g.positives]
    dropped = len(groups) - len(out)
    if dropped:
        logger.warning(f"reranker data: dropped {dropped} queries with no positive passage")
    if not out:
        raise ValueError(f"reranker data: no usable queries found in {path!r} ({n_rows} rows read)")
    logger.info(
        f"reranker data: {len(out)} queries from {len(files)} file(s) "
        f"({sum(len(g.positives) for g in out)} positives, "
        f"{sum(len(g.negatives) for g in out)} negatives)"
    )
    return out


# ---------------------------------------------------------------------------
# Training groups
# ---------------------------------------------------------------------------

class TrainGroups:
    """
    Deterministic sampler of fixed-size training groups.

    ``sample(i, epoch)`` returns ``(query, passages)`` with the positive at
    index 0 followed by ``group_size - 1`` negatives.  When a query has fewer
    hard negatives than needed, the rest are drawn at random from the passages
    of other queries (never one of this query's positives).
    """

    def __init__(self, groups: List[QueryGroup], group_size: int, seed: int = 0):
        if group_size < 2:
            raise ValueError("reranker.group_size must be >= 2 (1 positive + >=1 negative)")
        self.groups = groups
        self.group_size = group_size
        self.seed = seed
        pool = set()
        for g in groups:
            pool.update(g.positives)
            pool.update(g.negatives)
        self._pool = sorted(pool)
        if any(len(g.negatives) == 0 for g in groups) and len(self._pool) < 2:
            raise ValueError("reranker data: need at least 2 distinct passages to form negatives")

    def __len__(self) -> int:
        return len(self.groups)

    def sample(self, idx: int, epoch: int = 0) -> tuple[str, List[str]]:
        g = self.groups[idx]
        rng = random.Random(f"{self.seed}-{epoch}-{idx}")
        pos = g.positives[rng.randrange(len(g.positives))]
        need = self.group_size - 1

        negs = rng.sample(g.negatives, min(need, len(g.negatives)))
        if len(negs) < need:
            banned = set(g.positives)
            tries = 0
            while len(negs) < need and tries < 50 * need:
                cand = self._pool[rng.randrange(len(self._pool))]
                tries += 1
                if cand not in banned:
                    negs.append(cand)
            while len(negs) < need:               # degenerate tiny pool: repeat
                negs.append(negs[-1] if negs else self._pool[0])
        return g.query, [pos] + negs


def plan_epoch(
    n: int, epoch: int, seed: int, world_size: int, rank: int,
    batch_size: int, skip_samples: int = 0,
) -> tuple[List[List[int]], int]:
    """
    Split one shuffled pass over ``n`` queries into this rank's micro-batches.

    Every rank gets the same number of micro-batches (a DDP requirement); the
    remainder that does not fill a full ``world_size * batch_size`` round is
    dropped.  ``skip_samples`` skips that many queries *globally* from the start
    of the pass (resume).  Returns ``(batches, consumed_after_first_batch)``
    where the second item is the global sample count one micro-batch advances.
    """
    order = list(range(n))
    random.Random(f"{seed}-perm-{epoch}").shuffle(order)
    order = order[max(0, skip_samples):]
    round_size = world_size * batch_size
    usable = (len(order) // round_size) * round_size
    mine = order[:usable][rank::world_size]
    batches = [mine[i:i + batch_size] for i in range(0, len(mine), batch_size)]
    return batches, round_size


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

def encode_pairs(tokenizer, queries: Sequence[str], passages: Sequence[str], max_length: int):
    """Tokenize (query, passage) pairs into one padded batch of tensors."""
    return tokenizer(
        list(queries), list(passages),
        truncation=True, max_length=max_length,
        padding=True, return_tensors="pt",
    )


def collate_train(tokenizer, samples: Sequence[tuple[str, List[str]]], max_length: int):
    """
    ``samples``: list of (query, [pos, neg, ...]) with equal group sizes.
    Returns (encoding, labels) where encoding has B*G rows and
    labels is a float (B, G) tensor with 1.0 at the positive (index 0).
    """
    import torch
    G = len(samples[0][1])
    qs, ps = [], []
    for q, passages in samples:
        if len(passages) != G:
            raise ValueError("all groups in a batch must have the same size")
        qs.extend([q] * G)
        ps.extend(passages)
    enc = encode_pairs(tokenizer, qs, ps, max_length)
    labels = torch.zeros(len(samples), G)
    labels[:, 0] = 1.0
    return enc, labels


def eval_candidates(
    g: QueryGroup, max_candidates: int,
) -> tuple[List[str], List[int]]:
    """
    Candidates for ranking one validation query.  Negatives come first, then
    positives, so that a *stable* descending sort breaks score ties
    pessimistically (positives lose ties).  Negatives are truncated, never
    positives, to ``max_candidates``.
    """
    pos = list(g.positives)[:max_candidates]
    negs = list(g.negatives)[: max(0, max_candidates - len(pos))]
    return negs + pos, [0] * len(negs) + [1] * len(pos)
