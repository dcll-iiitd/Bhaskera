from __future__ import annotations

import logging
from typing import Any

try:
    from ray import train
except ImportError:
    train = None

from .base import BaseLogger

# ── SILENCE RAY TRAIN INTERNAL SPAM ──
logging.getLogger("ray.train").setLevel(logging.WARNING)
logging.getLogger("ray.train._internal.session").setLevel(logging.WARNING)
logging.getLogger("ray.tune").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

class RayMetricsLogger(BaseLogger):
    """Pushes metrics to Ray Train's reporting mechanism cleanly."""
    
    def __init__(self, cfg, *, rank: int = 0, world_size: int = 1) -> None:
        self.rank = rank
        self.world_size = world_size
        log_cfg = getattr(cfg, "logging", None)
        self.every_n = max(1, int(getattr(log_cfg, "ray_report_every_n_steps", 50) or 1))

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if train is None:
            return

        # train.report() is a cross-worker collective that costs ~1 s, so
        # throttle it. The gate depends only on `step` and on eval metric
        # keys (identical on every rank — eval results are broadcast), so
        # all ranks still call report() the same number of times.
        has_eval = any(k.startswith(("validation/", "benchmark/")) for k in metrics)
        if not has_eval and step % self.every_n != 0:
            return
            
        # ── SMART ALLOWLIST ──
        clean_metrics = {"step": step}
        
        # 1. Allow core training metrics
        for key in ["loss", "lr"]:
            if key in metrics:
                clean_metrics[key] = metrics[key]
                
        # 2. Allow throughput metrics (renamed for cleanliness)
        if "throughput/tokens_per_sec_global" in metrics:
            clean_metrics["tok/s"] = metrics["throughput/tokens_per_sec_global"]
        if "throughput/tokens_per_sec_per_gpu" in metrics:
            clean_metrics["tok/s/gpu"] = metrics["throughput/tokens_per_sec_per_gpu"]

        # 3. Allow all Evaluation/Benchmark metrics automatically
        for k, v in metrics.items():
            if k.startswith("validation/") or k.startswith("benchmark/"):
                clean_metrics[k] = v

        try:
            train.report(clean_metrics)
        except Exception as e:
            logger.debug(f"RayMetricsLogger failed to report metrics: {e}")

    def finish(self) -> None:
        pass
