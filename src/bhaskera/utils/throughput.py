"""
bhaskera.utils.throughput
=========================
Step time and token throughput for the training loop.

Definitions
-----------
* **tokens** — real tokens: positions that hold data. Padding is excluded
  (packing pads only the tail of a bin; unpacked batches pad every row).
  Prompt tokens count — they go through forward and backward like any
  other; only the loss ignores them.
* **tok/s** — tokens processed by *all* GPUs in the optimizer step (summed
  across ranks with one all-reduce, not rank 0 × world size), divided by
  the step's wall-clock time on rank 0. Ranks finish a step together (the
  gradient reduction synchronises them), so rank 0's step time is the
  step time.
* **step time** — from the end of one optimizer step to the end of the
  next: data loading, forward, backward, gradient reduction, optimizer.
* **padding_pct** — share of tensor positions in the step that were
  padding, over all ranks.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Optional


class ThroughputTracker:
    """Call ``step()`` once per optimizer step with values summed over all ranks."""

    def __init__(self, *, world_size: int, window: int = 50, warmup_steps: int = 5) -> None:
        self._world = max(1, int(world_size))
        self._warmup = max(0, int(warmup_steps))
        self._step_times: deque[float] = deque(maxlen=max(1, int(window)))
        self._last_t: Optional[float] = None
        self._steps_seen = 0

    def reset_step_clock(self) -> None:
        """Call right before the first forward of a new step (and after pauses)."""
        self._last_t = time.perf_counter()

    def step(self, *, tokens: int, padded_tokens: int, samples: int) -> dict[str, float]:
        """
        Close one optimizer step.

        ``tokens``: real tokens over all ranks; ``padded_tokens``: tensor
        positions incl. padding over all ranks; ``samples``: rows over all ranks.
        """
        now = time.perf_counter()
        out: dict[str, float] = {}
        self._steps_seen += 1
        out["throughput/total_steps"] = float(self._steps_seen)
        if self._last_t is None:
            self._last_t = now
            return out
        dt, self._last_t = now - self._last_t, now
        if dt <= 0:
            return out
        out["throughput/step_time_s"] = dt
        if self._steps_seen > self._warmup:
            self._step_times.append(dt)
        ema_dt = sum(self._step_times) / len(self._step_times) if self._step_times else dt
        out["throughput/step_time_ema_s"] = ema_dt

        if tokens > 0:
            out["throughput/tokens_per_sec_global"] = tokens / dt
            out["throughput/tokens_per_sec_global_ema"] = tokens / ema_dt
            out["throughput/tokens_per_sec_per_gpu"] = tokens / dt / self._world
            if padded_tokens > 0:
                out["throughput/padding_pct"] = 100.0 * (1.0 - tokens / padded_tokens)
        if samples > 0:
            out["throughput/samples_per_sec_global"] = samples / dt
        return out
