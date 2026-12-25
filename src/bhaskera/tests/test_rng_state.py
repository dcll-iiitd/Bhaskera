"""Per-rank RNG state: exact round trip, loads with weights_only=True, legacy files, no code execution."""
from __future__ import annotations

import os
import random

import numpy as np
import torch

from bhaskera.distributed import checkpoint as ck


def _draw():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_round_trip_continues_every_stream(tmp_path):
    random.seed(1); np.random.seed(2); torch.manual_seed(3)
    ck._save_rng(str(tmp_path))
    expected = _draw()
    random.seed(9); np.random.seed(9); torch.manual_seed(9)
    assert ck._restore_rng(str(tmp_path))
    assert _draw() == expected
    # The file is plain tensors / ints: loadable without unpickling objects.
    torch.load(os.path.join(tmp_path, "rng", "rank_0.pt"), weights_only=True)


def test_legacy_pickled_numpy_state_still_restores(tmp_path):
    random.seed(4); np.random.seed(5); torch.manual_seed(6)
    os.makedirs(tmp_path / "rng")
    legacy = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state()}
    torch.save(legacy, tmp_path / "rng" / "rank_0.pt")
    expected = _draw()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    assert ck._restore_rng(str(tmp_path))
    assert _draw() == expected


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned > /dev/null",))


def test_file_that_would_run_code_is_refused(tmp_path):
    os.makedirs(tmp_path / "rng")
    torch.save({"python": _Evil()}, tmp_path / "rng" / "rank_0.pt")
    assert ck._restore_rng(str(tmp_path)) is False
