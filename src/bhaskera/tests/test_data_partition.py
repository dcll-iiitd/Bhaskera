"""
Worker data partitioning: no sample is duplicated across ranks, and every rank
gets the same number of batches.

Bhaskera passes its datasets to Ray Train's TorchTrainer with the default
DataConfig, which splits each epoch with ``streaming_split(n, equal=True)``;
workers read their shard with ``iter_torch_batches(batch_size, drop_last=True)``
(trainer/loop.py). This test runs that exact path on a uniquely numbered dataset.

Documented policy: ``equal=True`` gives every rank the same number of rows (up to
``world_size - 1`` rows are dropped), and ``drop_last`` drops each rank's final
incomplete batch, so at most ``world_size * batch_size - 1`` rows per epoch go unused.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

ray = pytest.importorskip("ray")


@pytest.fixture(scope="module")
def ray_local():
    ray.init(address="local", num_cpus=4, include_dashboard=False,
             ignore_reinit_error=True, log_to_driver=False)
    yield
    ray.shutdown()


@pytest.mark.parametrize("n_rows, world, batch", [(100, 2, 4), (103, 3, 5), (7, 4, 2)])
def test_shards_are_disjoint_equal_and_cover_the_data(ray_local, n_rows, world, batch):
    ds = ray.data.from_items([{"input_ids": np.full(4, i, dtype=np.int64)} for i in range(n_rows)])
    shards = ds.streaming_split(world, equal=True)
    seen: list[list[int]] = [[] for _ in range(world)]
    batches = [0] * world

    def consume(r):          # streaming_split needs every shard consumed concurrently
        for b in shards[r].iter_torch_batches(batch_size=batch, drop_last=True):
            seen[r].extend(int(x) for x in b["input_ids"][:, 0])
            batches[r] += 1

    threads = [threading.Thread(target=consume, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a shard reader hung"

    flat = [i for s in seen for i in s]
    assert len(flat) == len(set(flat)), "a sample was given to more than one rank"
    assert set(flat) <= set(range(n_rows))
    assert len(set(batches)) == 1, f"ranks got different batch counts: {batches}"
    assert n_rows - len(flat) <= world * batch - 1   # documented drop bound


def test_validation_iterates_caches_with_packing_columns(ray_local):
    # The validation loader used a fixed dtypes dict; Ray raises KeyError for
    # any column missing from it, so caches with position_ids crashed it.
    import torch

    from bhaskera.evaluation.validation import _integer_dtypes
    row = {k: np.arange(6, dtype=np.int64)
           for k in ("input_ids", "attention_mask", "labels", "position_ids", "seq_idx")}
    ds = ray.data.from_items([row] * 4)
    dtypes = _integer_dtypes(ds)
    assert set(dtypes) == set(row)
    batch = next(iter(ds.iter_torch_batches(batch_size=2, dtypes=dtypes)))
    assert batch["position_ids"].dtype == torch.long
