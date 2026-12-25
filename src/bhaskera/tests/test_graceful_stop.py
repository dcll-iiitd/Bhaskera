"""Graceful stop: a STOP file or signal makes the real loop checkpoint at the current step and
return; rerunning resumes to exactly the uninterrupted result."""
from __future__ import annotations

import json
import os
import signal
import types

import torch

from bhaskera.tests.test_resume_equivalence import ToyLM, _cfg, _Data, _profile


def _train(model, save_dir, after_step=None, action=None, monkeypatch=None):
    from bhaskera.trainer import loop
    if after_step is not None:
        real = loop.build_optimizer

        def wrapped(model_, train_cfg):
            opt = real(model_, train_cfg)
            orig, calls = opt.step, {"n": 0}

            def step(self, *a, **k):
                out = orig(*a, **k)
                calls["n"] += 1
                if calls["n"] == after_step:
                    action()
                return out
            opt.step = types.MethodType(step, opt)
            return opt
        monkeypatch.setattr(loop, "build_optimizer", wrapped)
    try:
        loop.train(model=model, dataset=_Data(), cfg=_cfg(save_dir), profile=_profile(),
                   rank=0, local_rank=0, world_size=1, ray_dataset_shard=_Data())
    finally:
        if monkeypatch is not None:
            monkeypatch.undo()


def _reference(tmp_path):
    torch.manual_seed(42)
    ref = ToyLM()
    _train(ref, tmp_path / "ref")
    return {k: v.detach().clone() for k, v in ref.state_dict().items()}


def _assert_resumes_exactly(tmp_path, run_dir, want):
    torch.manual_seed(999)
    resumed = ToyLM()
    _train(resumed, run_dir)
    for k, v in resumed.state_dict().items():
        torch.testing.assert_close(v, want[k], rtol=0, atol=0, msg=f"{k} differs after stop+resume")


def test_stop_file_checkpoints_and_resumes_exactly(tmp_path, monkeypatch):
    from bhaskera.trainer.stop import read_stopped_marker
    want = _reference(tmp_path)
    run = tmp_path / "run"
    torch.manual_seed(42)
    _train(ToyLM(), run, after_step=5, action=lambda: (run / "STOP").touch(),
           monkeypatch=monkeypatch)
    # Step 5 is not a periodic checkpoint step (interval 2): the stop forced one.
    assert (run / "step_0000005" / ".complete").exists()
    assert not (run / "STOP").exists() and (run / "STOP.consumed-step5").exists()
    assert read_stopped_marker(str(run))["step"] == 5
    _assert_resumes_exactly(tmp_path, run, want)
    assert read_stopped_marker(str(run)) is None             # cleared by the finished run


def test_signal_stops_after_the_step(tmp_path, monkeypatch):
    from bhaskera.trainer import stop
    want = _reference(tmp_path)
    run = tmp_path / "run"
    torch.manual_seed(42)
    _train(ToyLM(), run, after_step=3, action=lambda: stop._on_signal(signal.SIGTERM, None),
           monkeypatch=monkeypatch)
    assert json.load(open(os.path.join(run, "STOPPED")))["checkpointed"] is True
    assert (run / "step_0000003" / ".complete").exists()
    _assert_resumes_exactly(tmp_path, run, want)
