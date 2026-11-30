#!/usr/bin/env python3
"""
Summarise bhaskera-train logs the way docs/BENCHMARKS.md reports them:
median real-token tok/s after the warm-up steps, min-max range, tok/s per GPU,
median padding share and peak memory per GPU.

    python scripts/summarize_run.py --gpus 8 run.log [more.log ...]
"""
from __future__ import annotations

import argparse
import re
import statistics as st

STEP = re.compile(r"\[step (\d+)\] loss=([\d.]+).*?tok/s=(\d+)(?: MFU=[\d.]+%)?(?: pad=(\d+)%)? peak_mem=([\d.]+)GiB")


def summarize(path: str, gpus: int, warmup: int) -> str:
    rows = {int(m.group(1)): m for m in STEP.finditer(open(path, errors="ignore").read())}
    steady = [rows[k] for k in sorted(rows) if k > warmup]
    if not steady:
        return f"{path}: no steps after warm-up ({len(rows)} logged)"
    tps = [float(m.group(3)) for m in steady]
    pad = st.median(float(m.group(4) or 0) for m in steady)
    mem = max(float(m.group(5)) for m in rows.values())
    return (f"{path}: {len(steady)} steps | tok/s median {st.median(tps):,.0f} "
            f"(range {min(tps):,.0f}-{max(tps):,.0f}) | per GPU {st.median(tps) / gpus:,.0f} "
            f"| padding {pad:.0f}% | peak memory {mem:.1f} GiB/GPU")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--gpus", type=int, required=True, help="total GPUs in the run")
    ap.add_argument("--warmup", type=int, default=5, help="steps excluded from statistics (default 5)")
    a = ap.parse_args()
    for f in a.logs:
        print(summarize(f, a.gpus, a.warmup))
