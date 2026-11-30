"""MLflow tracking (MLflow 3): default SQLite store, metrics + config + artifact recorded, no stray ./mlruns."""
from __future__ import annotations

import time

import pytest

mlflow = pytest.importorskip("mlflow")


def test_mlflow_logger_records_run_in_default_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    import importlib

    import bhaskera.utils.loggers.mlflow_store as store_mod
    importlib.reload(store_mod)                     # DEFAULT_STORE follows the patched HOME
    from bhaskera.config import _dict_to_config
    from bhaskera.utils.loggers import build_logger

    cfg = _dict_to_config({"logging": {"tracker": "mlflow", "project": "exp", "run_name": "r1"},
                           "monitoring": {"dashboard": False}, "model": {"name": "some/model"}})
    lg = build_logger(cfg, rank=0, world_size=1)
    for step in range(1, 4):
        lg.log({"loss": 1.0 / step, "throughput/tokens_per_sec_global": 1000.0 + step}, step=step)
    lg.finish()
    time.sleep(0.5)

    store = tmp_path / "mlflow-runs"
    assert (store / "mlflow.db").exists()
    assert not (tmp_path / "mlruns").exists()                      # nothing in the launch directory
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    exp = mlflow.get_experiment_by_name("exp")
    assert exp.artifact_location.startswith((store / "artifacts").as_uri())
    run = mlflow.search_runs([exp.experiment_id], output_format="list")[0]
    client = mlflow.tracking.MlflowClient()
    loss = [m.value for m in client.get_metric_history(run.info.run_id, "loss")]
    assert loss == pytest.approx([1.0, 0.5, 1 / 3])
    assert run.data.params.get("model.name") == "some/model"       # run config recorded
    assert run.data.tags.get("framework") == "bhaskera"
    assert any(a.path == "training.log" for a in client.list_artifacts(run.info.run_id))


def test_explicit_file_store_still_allowed(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    from bhaskera.utils.loggers.mlflow_store import resolve
    uri, root = resolve((tmp_path / "old").as_uri())
    assert uri.startswith("file:") and root is None
    import os
    assert os.environ.get("MLFLOW_ALLOW_FILE_STORE") == "true"
