"""Structured output, severity macro-F1, and service exact-match metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


def compute_triage_metrics(
    y_true_sev: List[str],
    y_pred_sev: List[str],
    y_true_svc: List[str],
    y_pred_svc: List[str],
) -> Dict[str, float | int]:
    labels = sorted(set(y_true_sev) | set(y_pred_sev))
    tp: Dict[str, int] = defaultdict(int)
    fp: Dict[str, int] = defaultdict(int)
    fn: Dict[str, int] = defaultdict(int)
    for yt, yp in zip(y_true_sev, y_pred_sev):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    f1s = []
    for lbl in labels:
        t = tp[lbl]
        p = t / (t + fp[lbl]) if (t + fp[lbl]) > 0 else 0.0
        r = t / (t + fn[lbl]) if (t + fn[lbl]) > 0 else 0.0
        if t + fn[lbl] > 0:
            f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)

    sev_macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0
    svc_match = (
        round(sum(1 for a, b in zip(y_true_svc, y_pred_svc) if a == b) / len(y_true_svc), 4)
        if y_true_svc
        else 1.0
    )
    return {
        "severity_macro_f1": sev_macro_f1,
        "service_exact_match": svc_match,
        "evaluated_cases": len(y_true_sev),
    }
