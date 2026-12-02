"""Checkpoint save -> prune -> resume, single process on CPU (DCP without a process group)."""
from __future__ import annotations

import os
import types

import torch
import torch.nn as nn

from bhaskera.trainer.checkpointing import maybe_resume, save_and_prune


def _model_and_opt(seed: int):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    return m, opt


def _train_step(m, opt):
    loss = m(torch.randn(4, 8)).pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()


def test_resume_continues_from_the_newest_complete_checkpoint(tmp_path):
    cfg = types.SimpleNamespace(save_dir=str(tmp_path / "ckpt"), keep_last_n=2)
    m, opt = _model_and_opt(0)
    kept = []
    # Losses deliberately rise: the newest checkpoint must survive anyway.
    for step, loss in ((6, 1.0), (12, 2.0), (18, 3.0)):
        _train_step(m, opt)
        kept = save_and_prune(model=m, optimizer=opt, step=step, avg_loss=loss, ckpt_cfg=cfg,
                              rank=0, best_ckpts=kept, cursor_meta={"samples_consumed": step * 4})
    want = {k: v.clone() for k, v in m.state_dict().items()}
    want_exp_avg = [opt.state[p]["exp_avg"].clone() for p in m.parameters()]

    names = sorted(os.listdir(cfg.save_dir))
    assert names == ["step_0000012", "step_0000018"]          # newest two, by step

    # A half-written newer checkpoint (no .complete sentinel) must be ignored.
    os.makedirs(os.path.join(cfg.save_dir, "step_0000024"))

    m2, opt2 = _model_and_opt(1)                                # different init
    step, meta = maybe_resume(m2, opt2, cfg.save_dir)
    assert step == 18
    assert meta.get("samples_consumed") == 72
    for k, v in m2.state_dict().items():
        assert torch.equal(v, want[k]), k
    for p, ea in zip(m2.parameters(), want_exp_avg):
        assert torch.equal(opt2.state[p]["exp_avg"], ea)


def test_fresh_start_without_checkpoints(tmp_path):
    m, opt = _model_and_opt(0)
    assert maybe_resume(m, opt, str(tmp_path / "missing")) == (0, {})


def test_lr_schedule_continues_after_resume():
    """Step N gets the same learning rate whether or not the run was interrupted."""
    from bhaskera.trainer.optim import build_scheduler
    cfg = types.SimpleNamespace(warmup_steps=2, max_steps=18)
    m, opt = _model_and_opt(0)
    for g in opt.param_groups:
        g["lr"] = 1e-3
    sched = build_scheduler(opt, cfg)
    uninterrupted = []
    for _ in range(18):
        opt.step(); sched.step(); uninterrupted.append(sched.get_last_lr()[0])
    m2, opt2 = _model_and_opt(0)
    for g in opt2.param_groups:
        g["lr"] = 1e-3
    build_scheduler(opt2, cfg)                              # as the loop does before resuming
    opt2.param_groups[0]["lr"] = 0.0                        # optimizer state restored from step 12
    sched2 = build_scheduler(opt2, cfg, start_step=12)
    resumed = []
    for _ in range(6):
        opt2.step(); sched2.step(); resumed.append(sched2.get_last_lr()[0])
    assert resumed == uninterrupted[12:]
    assert uninterrupted[1] == 1e-3 and uninterrupted[-1] == 0.0   # warm-up done at step 2, 0 at the end
