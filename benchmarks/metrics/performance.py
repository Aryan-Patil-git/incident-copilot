"""Latency percentiles and cost-per-investigation metrics."""

from __future__ import annotations

from typing import Dict, List
import numpy as np


def compute_performance_metrics(latencies_ms: List[float], costs_usd: List[float]) -> Dict[str, float | int]:
    if not latencies_ms:
        return {"count": 0, "p50_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_cost_usd": 0.0}
    arr = np.array(latencies_ms, dtype=float)
    return {
        "count": len(latencies_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_cost_usd": round(float(sum(costs_usd) / max(len(costs_usd), 1)), 6),
    }
