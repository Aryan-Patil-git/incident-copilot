"""Abstention precision, recall, answerable abstention rate, selective risk, and coverage."""

from __future__ import annotations

from typing import Dict, List


def compute_abstention_metrics(records: List[Dict[str, bool]]) -> Dict[str, float | int]:
    """Each record has {'answerable': bool, 'abstained': bool, 'correct': bool}."""
    unanswerable = [r for r in records if not r["answerable"]]
    answerable = [r for r in records if r["answerable"]]
    abstained = [r for r in records if r["abstained"]]
    answered = [r for r in records if not r["abstained"]]

    correct_abstentions = sum(1 for r in unanswerable if r["abstained"])
    false_abstentions = sum(1 for r in answerable if r["abstained"])
    answered_errors = sum(1 for r in answered if not r.get("correct", True))

    abstention_precision = correct_abstentions / len(abstained) if abstained else 1.0
    abstention_recall = correct_abstentions / len(unanswerable) if unanswerable else 1.0
    answerable_abstention_rate = false_abstentions / len(answerable) if answerable else 0.0
    selective_risk = answered_errors / len(answered) if answered else 0.0
    coverage = len(answered) / len(records) if records else 0.0

    return {
        "abstention_precision": round(abstention_precision, 4),
        "abstention_recall": round(abstention_recall, 4),
        "answerable_abstention_rate": round(answerable_abstention_rate, 4),
        "selective_risk": round(selective_risk, 4),
        "coverage": round(coverage, 4),
        "unanswerable_count": len(unanswerable),
        "answerable_count": len(answerable),
    }
