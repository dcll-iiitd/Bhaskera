"""
Where Bhaskera keeps MLflow data by default — shared by the training-side
logger and ``bhaskera-dashboard`` so both always point at the same store.

MLflow 3 refuses its plain-file tracking backend unless told otherwise and
recommends a database. The default is therefore a SQLite database inside a
store directory (``~/mlflow-runs`` unless configured), with artifacts as
files next to it:

    <store>/mlflow.db       runs, params, metrics
    <store>/artifacts/      logged files (training log, …)

An explicit ``mlflow_tracking_uri`` / ``MLFLOW_TRACKING_URI`` is always used
as given; for an explicit ``file://`` store (older setups) the file backend is
re-enabled for this process, since that is the user's choice.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

DEFAULT_STORE = Path.home() / "mlflow-runs"
DB_NAME = "mlflow.db"


def sqlite_uri(store: Path) -> str:
    return f"sqlite:///{(store / DB_NAME).resolve()}"


def artifact_root(store: Path) -> str:
    return (store / "artifacts").resolve().as_uri()


def is_legacy_file_store(store: Path) -> bool:
    """An MLflow file store (experiment folders with meta.yaml) without our SQLite database."""
    if (store / DB_NAME).exists() or not store.is_dir():
        return False
    return any((p / "meta.yaml").is_file() for p in store.iterdir() if p.is_dir())


def resolve(explicit_uri: Optional[str], store: Optional[Path] = None) -> tuple[str, Optional[str]]:
    """
    (tracking URI, artifact root for new experiments or None).

    Explicit URI (config or MLFLOW_TRACKING_URI) wins; otherwise the store's
    SQLite database — or, if the store already holds an old file-store, that.
    """
    uri = explicit_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        if uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        return uri, None
    store = Path(store or DEFAULT_STORE).expanduser()
    store.mkdir(parents=True, exist_ok=True)
    if is_legacy_file_store(store):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        return store.resolve().as_uri(), None
    return sqlite_uri(store), artifact_root(store)
