"""Private Ray start: a failing dashboard does not fail the job; over-long temp dirs are flagged."""
from __future__ import annotations

import types

import pytest

from bhaskera.launcher import ray_utils


@pytest.fixture
def fake_ray(monkeypatch):
    import ray
    calls = []

    def init(**kw):
        calls.append(dict(kw))
        if kw.get("include_dashboard"):
            raise RuntimeError("Module MetricsHead failed to start")
        return types.SimpleNamespace(address_info={"address": "127.0.0.1:1"}, dashboard_url=None)

    monkeypatch.setattr(ray, "init", init)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("BHASKERA_RAY_START_ATTEMPTS", "2")
    monkeypatch.setattr("time.sleep", lambda s: None)
    yield calls
    import os
    os.environ.pop("RAY_ADDRESS", None)


def test_dashboard_failure_falls_back_to_no_dashboard(fake_ray, caplog):
    ray_utils.start_or_join_ray(include_dashboard=True)
    assert [c["include_dashboard"] for c in fake_ray] == [True, False]
    assert "without the Ray dashboard" in caplog.text


def test_long_temp_dir_is_flagged(monkeypatch, caplog):
    monkeypatch.setenv("RAY_TMPDIR", "/x" * 30)
    ray_utils._warn_if_socket_paths_too_long()
    assert "too long for Ray's Unix sockets" in caplog.text
    caplog.clear()
    monkeypatch.setenv("RAY_TMPDIR", "/tmp")
    ray_utils._warn_if_socket_paths_too_long()
    assert caplog.text == ""


def test_keep_last_n_zero_means_keep_all_for_ray():
    from ray.train import CheckpointConfig

    from bhaskera.launcher.train import ray_num_to_keep
    assert ray_num_to_keep(0) is None and ray_num_to_keep(3) == 3
    CheckpointConfig(num_to_keep=ray_num_to_keep(0))      # Ray accepts it (0 itself raises)
