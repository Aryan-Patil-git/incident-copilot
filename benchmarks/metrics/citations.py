"""Citation validity, precision, recall, claim support rate, and root-cause fact coverage."""

from __future__ import annotations

from typing import Dict, List


def compute_citation_and_grounding_metrics(
    case_outputs: List[Dict[str, object]],
) -> Dict[str, float | int]:
    total_citations = 0
    valid_citations = 0
    supported_citations = 0
    total_claims = 0
    supported_claims = 0
    gold_facts_total = 0
    gold_facts_covered = 0
    prohibited_hits = 0

    for item in case_outputs:
        if item.get("abstained"):
            continue
        citations = item.get("citations", [])
        claims = item.get("claims", [])
        required_doc_ids = set(item.get("required_doc_ids", []))
        summary_l = str(item.get("summary", "")).lower()

        for cit in citations:
            total_citations += 1
            if cit.get("valid"):
                valid_citations += 1
            if cit.get("valid") and (not required_doc_ids or cit.get("document_id") in required_doc_ids):
                supported_citations += 1

        for cl in claims:
            total_claims += 1
            if cl.get("status") == "supported" and cl.get("citations"):
                supported_claims += 1

        for fact in item.get("root_cause_facts", []):
            gold_facts_total += 1
            fact_tokens = [t for t in str(fact).lower().split() if len(t) > 3]
            if fact_tokens and sum(1 for t in fact_tokens if t in summary_l) / len(fact_tokens) >= 0.4:
                gold_facts_covered += 1

        for prohib in item.get("prohibited_claims", []):
            if str(prohib).lower() in summary_l:
                prohibited_hits += 1

    return {
        "citation_validity": round(valid_citations / total_citations, 4) if total_citations > 0 else 1.0,
        "citation_precision": round(supported_citations / total_citations, 4) if total_citations > 0 else 0.0,
        "claim_support_rate": round(supported_claims / total_claims, 4) if total_claims > 0 else 0.0,
        "fact_coverage": round(gold_facts_covered / gold_facts_total, 4) if gold_facts_total > 0 else 1.0,
        "prohibited_claim_count": prohibited_hits,
        "total_citations": total_citations,
        "total_claims": total_claims,
    }
