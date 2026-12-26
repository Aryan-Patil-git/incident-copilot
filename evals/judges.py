"""Secondary groundedness check (calibrated against deterministic citation verification)."""

from __future__ import annotations

from typing import Dict, List


def check_claim_grounding(summary: str, quotes: List[str], prohibited: List[str]) -> Dict[str, object]:
    lower = summary.lower()
    prohibited_found = [p for p in prohibited if p.lower() in lower]
    quote_overlap = sum(1 for q in quotes if q.lower()[:24] in lower)
    return {
        "cited_quotes_reflected": quote_overlap,
        "prohibited_claims_detected": prohibited_found,
        "clean": len(prohibited_found) == 0,
    }
