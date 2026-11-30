# src/bhaskera/utils/

System telemetry, throughput tracking, and experiment-tracker backends.

## Module layout

```
utils/
├── __init__.py        # re-exports BaseLogger, build_logger, system_stats,
│                      # cuda_memory_stats, ThroughputTracker
├── gpu_stats.py       # legacy pynvml-only GPU telemetry
├── system_stats.py    # full GPU + CPU + disk + network telemetry
├── throughput.py      # ThroughputTracker (step time, real-token tok/s, padding share)
└── loggers/
    ├── __init__.py        # build_logger factory + _normalize_trackers
    ├── base.py            # BaseLogger interface
    ├── multi_logger.py    # MultiLogger fan-out wrapper
    ├── mlflow_logger.py   # push-based MLflow logger (run config, metrics, training-log artifact)
    ├── mlflow_store.py    # default SQLite store, shared with bhaskera-dashboard
    └── wandb_logger.py    # Weights & Biases logger
```

## Public API

Re-exported from `bhaskera.utils`:

- `build_logger(cfg, *, rank=0, world_size=1) -> Optional[BaseLogger]`
- `BaseLogger`
- `system_stats() -> dict[str, float]`
- `cuda_memory_stats() -> dict[str, float]`
- `ThroughputTracker`

## `system_stats.py` — primary telemetry

Production-grade single-call telemetry. Supersedes `gpu_stats.py`; new code calls `system_stats()`.

### Coverage

**GPU (per-device, via pynvml):**

- utilisation, memory used / free / total, temperature, power, fan
- SM and memory clocks
- PCIe Tx / Rx KB/s, NVLink Tx / Rx KB/s
- ECC volatile and aggregate single- and double-bit error counts
- throttle reasons (decoded from NVML bitmask via `_THROTTLE_BITS`)
- performance state

**CPU / host (via psutil):**

- per-process CPU%, system CPU% (mean and per-core)
- load average
- memory used / available, swap used
- disk I/O B/s, network I/O B/s
- open file descriptors

### Design rules (from the module header)

- **Cheap.** Initialised once. Each call is O(num_gpus + 4). No fork/exec. Safe to call every step at scale.
- **Graceful degradation.** Missing `pynvml` or `psutil` silently drops the corresponding sub-tree. Returns `{}` rather than crashing.
- **Stable keys.** Flat, slash-separated, compatible with Prometheus tag extraction. Per-GPU keys are `gpu/<idx>/...`.
- **Rate-derived counters are buffered.** Disk and network I/O are exposed as B/s computed from a delta against the previous call; the first call returns 0 to avoid a spurious spike. State lives in module-level `_PREV: dict[str, (value, t)]`.

### `cuda_memory_stats()`

Compact `torch.cuda` memory snapshot — typically allocated / reserved / max-allocated, in MiB. Cheap; called alongside `system_stats()` from the loggers.

## `gpu_stats.py` — legacy GPU-only path

Earlier, narrower implementation: per-GPU utilisation, memory used (MiB), temperature, and power, via pynvml. Kept for backward compatibility. New code uses `system_stats()`.

Both paths share the same lazy-init pattern: `_init_nvml()` runs `pynvml.nvmlInit()` once, caches the handle, and returns `False` silently if pynvml isn't installed.

## `throughput.py` — `ThroughputTracker`

Called once per optimizer step with counts **summed over all ranks** (the loop all-reduces `[real tokens, padded positions, samples]` — one tiny collective per step). Emits:

| Key | Meaning |
|---|---|
| `throughput/step_time_s`, `step_time_ema_s` | wall time of the step (data loading, forward, backward, gradient reduction, optimizer); mean over the last `throughput_window` steps after `throughput_warmup` |
| `throughput/tokens_per_sec_global` (+ `_ema`) | **real** tokens/s over all GPUs — padding excluded, prompt tokens included |
| `throughput/tokens_per_sec_per_gpu` | the same divided by the number of GPUs |
| `throughput/padding_pct` | share of tensor positions that were padding |
| `throughput/samples_per_sec_global` | rows/s over all GPUs |

MFU is not reported: it rests on a FLOP-counting convention and an assumed hardware peak, while tok/s is measured directly. Unit tests: `tests/test_throughput.py`.

## Loggers

### `BaseLogger` (`loggers/base.py`)

Minimal interface:

```python
class BaseLogger:
    def log(self, metrics: dict[str, Any], step: int) -> None: ...
    def finish(self) -> None: ...
```

Both methods are best-effort — a logger that loses connectivity must never raise into the training loop.

### `MultiLogger` (`loggers/multi_logger.py`)

Fan-out wrapper. Forwards every `log` / `finish` to a list of children and swallows per-child exceptions with a warning so one flaky tracker doesn't break training. Returned by `build_logger` whenever any backend is enabled — even with a single child.

### `WandbLogger` (`loggers/wandb_logger.py`)

Lazy-imports `wandb` so the dependency stays optional. On init: `wandb.init(project=..., name=..., config=cfg.as_dict(), tags=..., group=...)` and stores `rank` and `world_size` in `wandb.run.summary` for multi-rank slicing. Every `cfg.logging.log_gpu_every_n_steps` steps it merges in `system_stats()` and `cuda_memory_stats()` before pushing.

### `MLflowLogger` (`loggers/mlflow_logger.py`)

Push-based design — on a SLURM cluster the GPU node isn't directly reachable, so a pull-based exporter wouldn't work. The training process pushes metrics to a SQLite MLflow store under `$HOME/mlflow-runs` (`mlflow.db` + `artifacts/`) (or `cfg.logging.mlflow_tracking_uri` when set). Login nodes that share `$HOME` with compute nodes can run the MLflow UI (started via `bhaskera-dashboard`) and read live data without any network plumbing. Each run records its flattened config as params, tags (host, SLURM job, world size), every metric, and the readable training log as an artifact; writes go through `MlflowClient.log_batch`. MLflow ≥ 3 is required (its old file store is refused unless configured explicitly).

### `build_logger(cfg, *, rank, world_size)` (`loggers/__init__.py`)

The factory.

1. **Normalise.** `_normalize_trackers(cfg.logging.tracker)` accepts a string, list, set, or `None`. Recognised values: `wandb`, `mlflow`, `ray`. The off aliases (`""`, `none`, `off`, `false`, `None`) collapse to an empty list. Unknown values raise.
2. **Auto-add Ray.** When `cfg.monitoring.dashboard` is on (the default) and `"ray"` isn't already in the list, it's appended — this is how Ray Dashboard becomes the default sink when nothing else is configured.
3. **Per-rank construction.**
   - `"ray"` runs on every rank (so per-GPU stats reach Prometheus).
   - `"wandb"` and `"mlflow"` are rank-0 only.
4. **Result.** Returns `None` when every backend is disabled; otherwise wraps the children in a `MultiLogger`.

Each child constructor is wrapped in `try/except` so an init failure (missing extra, bad network) logs a warning and continues with the remaining backends.

## Metric naming conventions

- GPU per-device: `gpu/<idx>/util_pct`, `gpu/<idx>/mem_mib`, `gpu/<idx>/temp_c`, `gpu/<idx>/power_w`, `gpu/<idx>/pcie_tx_kib_s`, `gpu/<idx>/nvlink_rx_kib_s`, `gpu/<idx>/throttle/<reason>`, etc.
- CPU / host: `cpu/system_pct`, `cpu/process_pct`, `mem/used_mib`, `mem/available_mib`, `disk/read_b_s`, `net/rx_b_s`, etc.
- CUDA memory: `cuda/allocated_mib`, `cuda/reserved_mib`, `cuda/max_allocated_mib`.
- Throughput: `throughput/step_time_s`, `throughput/tokens_per_sec_global`, `throughput/tokens_per_sec_per_gpu`, `throughput/padding_pct`.
- Model: `model/total_params`, `model/trainable_params`, `model/world_size`.
- MoE: `expert/load_max`, `expert/load_min`, `expert/load_std`, `expert/imbalance_ratio`.

These keys are stable and slash-separated by convention so downstream tools (Ray Dashboard's Prometheus integration, MLflow, W&B) can extract tags without ad-hoc parsing.
