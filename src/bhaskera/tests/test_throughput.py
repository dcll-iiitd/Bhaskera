"""CPU tests for the throughput tracker (bhaskera.utils.throughput)."""
from __future__ import annotations

import types

import pytest

from bhaskera.utils.throughput import ThroughputTracker


@pytest.fixture
def clock(monkeypatch):
    c = types.SimpleNamespace(t=0.0)
    monkeypatch.setattr("bhaskera.utils.throughput.time.perf_counter", lambda: c.t)
    return c


def test_global_tokens_padding_and_per_gpu(clock):
    tr = ThroughputTracker(world_size=4, warmup_steps=0)
    tr.reset_step_clock()
    clock.t = 2.0
    # values are already summed over the 4 ranks by the training loop
    out = tr.step(tokens=3000, padded_tokens=4000, samples=12)
    assert out["throughput/step_time_s"] == pytest.approx(2.0)
    assert out["throughput/tokens_per_sec_global"] == pytest.approx(1500.0)
    assert out["throughput/tokens_per_sec_per_gpu"] == pytest.approx(375.0)
    assert out["throughput/padding_pct"] == pytest.approx(25.0)
    assert out["throughput/samples_per_sec_global"] == pytest.approx(6.0)


def test_first_step_without_clock_only_counts(clock):
    tr = ThroughputTracker(world_size=1)
    out = tr.step(tokens=10, padded_tokens=10, samples=1)
    assert out == {"throughput/total_steps": 1.0}


def test_warmup_excluded_from_average(clock):
    tr = ThroughputTracker(world_size=1, warmup_steps=1)
    tr.reset_step_clock()
    for dt in (10.0, 1.0, 1.0):                 # first step is warm-up
        clock.t += dt
        out = tr.step(tokens=100, padded_tokens=100, samples=1)
    assert out["throughput/step_time_ema_s"] == pytest.approx(1.0)
    assert out["throughput/tokens_per_sec_global_ema"] == pytest.approx(100.0)
    assert "throughput/padding_pct" in out and out["throughput/padding_pct"] == 0.0
