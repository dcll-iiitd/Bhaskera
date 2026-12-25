"""After in-training evaluation the data iterator continues the epoch exactly: the rebuilt
iterator replays the shard with the training loop's own kwargs, so skipping the consumed rows
skips exactly the rows already trained on."""
from __future__ import annotations

import random
import types

import torch

from bhaskera.trainer.eval_lifecycle import DatasetCursor, EvaluationLifecycle


class _Shard:
    """Seeded local shuffle like Ray Data's: order depends on the seed and the buffer size."""

    def __init__(self, n=40):
        self.rows = list(range(n))
        self.calls = []

    def iter_torch_batches(self, batch_size, local_shuffle_seed=None,
                           local_shuffle_buffer_size=None, **kw):
        self.calls.append(dict(batch_size=batch_size, local_shuffle_seed=local_shuffle_seed,
                               local_shuffle_buffer_size=local_shuffle_buffer_size, **kw))
        rng = random.Random(local_shuffle_seed)
        buf, out = [], []
        for r in self.rows:                            # buffer-based local shuffle
            buf.append(r)
            if len(buf) >= (local_shuffle_buffer_size or 1):
                out.append(buf.pop(rng.randrange(len(buf))))
        while buf:
            out.append(buf.pop(rng.randrange(len(buf))))
        for i in range(0, len(out) - batch_size + 1, batch_size):
            yield {"input_ids": torch.tensor(out[i:i + batch_size]).unsqueeze(-1)}


def _lifecycle(shard, iter_kwargs, consumed):
    cfg = types.SimpleNamespace(
        training=types.SimpleNamespace(batch_size=2),
        data=types.SimpleNamespace(prefetch_batches=2, local_shuffle_buffer_multiplier=3))
    lc = EvaluationLifecycle(model=torch.nn.Linear(1, 1), pipeline_state=types.SimpleNamespace(
        cursor=DatasetCursor(samples_consumed=consumed)), device=torch.device("cpu"), cfg=cfg,
        ray_dataset_shard=shard, rank=0, iter_kwargs=iter_kwargs)
    return lc


def test_rebuilt_iterator_continues_the_epoch_exactly():
    kwargs = dict(batch_size=2, local_shuffle_buffer_size=16, local_shuffle_seed=11, drop_last=True)
    shard = _Shard()
    full = [int(x) for b in shard.iter_torch_batches(**kwargs) for x in b["input_ids"].flatten()]
    consumed = 10
    rest = _lifecycle(shard, kwargs, consumed)._reconstruct_ray_iterator()
    got = [int(x) for b in rest for x in b["input_ids"].flatten()]
    assert got == full[consumed:]                       # nothing repeated, nothing skipped
    assert shard.calls[-1] == kwargs


def test_default_rebuild_uses_the_training_definition():
    from bhaskera.config import _dict_to_config
    from bhaskera.trainer.eval_lifecycle import train_iter_kwargs
    cfg = _dict_to_config({"training": {"batch_size": 2}})
    shard = _Shard()
    lc = EvaluationLifecycle(model=torch.nn.Linear(1, 1), pipeline_state=types.SimpleNamespace(
        cursor=DatasetCursor(samples_consumed=0)), device=torch.device("cpu"), cfg=cfg,
        ray_dataset_shard=shard, rank=1)
    next(iter(lc._reconstruct_ray_iterator()), None)
    want = train_iter_kwargs(cfg, 1, torch.device("cpu"))
    assert {k: shard.calls[-1][k] for k in ("local_shuffle_seed", "local_shuffle_buffer_size",
                                            "drop_last")} == \
        {k: want[k] for k in ("local_shuffle_seed", "local_shuffle_buffer_size", "drop_last")}
