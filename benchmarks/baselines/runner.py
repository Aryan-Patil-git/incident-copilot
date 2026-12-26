"""Baseline runner evaluating B0..B6 on an Incident Copilot benchmark split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.metrics.abstention import compute_abstention_metrics
from benchmarks.metrics.citations import compute_citation_and_grounding_metrics
from benchmarks.metrics.classification import compute_triage_metrics
from benchmarks.metrics.performance import compute_performance_metrics
from benchmarks.metrics.retrieval import aggregate_retrieval_metrics
from incident_copilot.ingestion import load_document
from incident_copilot.pipeline import IncidentCopilotPipeline, SystemVariant


def load_split_cases(datasets_dir: Path, split: str) -> List[Dict[str, Any]]:
    path = datasets_dir / split / "cases.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_system(
    benchmarks_dir: Path,
    split: str,
    system_id: SystemVariant,
) -> Dict[str, Any]:
    cases = load_split_cases(benchmarks_dir / "datasets", split)
    pipeline = IncidentCopilotPipeline()

    retrieval_records: List[Dict[str, Any]] = []
    citation_records: List[Dict[str, Any]] = []
    abstention_records: List[Dict[str, bool]] = []
    y_true_sev: List[str] = []
    y_pred_sev: List[str] = []
    y_true_svc: List[str] = []
    y_pred_svc: List[str] = []
    latencies: List[float] = []
    costs: List[float] = []
    schema_valid = 0

    for case in cases:
        docs = [
            load_document(
                benchmarks_dir / d["content_path"],
                document_id=d["document_id"],
                incident_id=case["incident_id"],
                doc_type=d["doc_type"],
                service=d["service"],
            )
            for d in case["documents"]
        ]
        res = pipeline.investigate(
            case_id=case["case_id"],
            incident_id=case["incident_id"],
            question=case["question"],
            documents=docs,
            system_id=system_id,
        )
        res.model_validate(res.model_dump())
        schema_valid += 1
        latencies.append(res.total_latency_ms)
        costs.append(res.estimated_cost_usd)

        expected = case["expected"]
        req_docs = {e["document_id"] for e in expected["required_evidence"]}
        if expected["answerable"] and req_docs:
            retrieval_records.append(
                {
                    "retrieved": [c.document_id for c in res.retrieved_chunks],
                    "relevant": req_docs,
                }
            )

        citation_records.append(
            {
                "abstained": res.abstained,
                "citations": [c.model_dump(mode="json") for c in res.citations],
                "claims": [c.model_dump(mode="json") for c in res.claims],
                "required_doc_ids": list(req_docs),
                "summary": res.summary,
                "root_cause_facts": expected["root_cause_facts"],
                "prohibited_claims": expected["prohibited_claims"],
            }
        )

        # Answer correctness proxy for selective risk
        summary_l = res.summary.lower()
        fact_ok = True
        if expected["answerable"] and expected["root_cause_facts"]:
            fact_ok = any(
                sum(1 for t in f.lower().split() if len(t) > 3 and t in summary_l) >= 1
                for f in expected["root_cause_facts"]
            )
        abstention_records.append(
            {
                "answerable": bool(expected["answerable"]),
                "abstained": bool(res.abstained),
                "correct": bool(expected["answerable"] and fact_ok),
            }
        )

        if expected["answerable"] and expected.get("severity") and not res.abstained:
            y_true_sev.append(expected["severity"])
            y_pred_sev.append(res.severity or "NONE")
            y_true_svc.append(expected.get("service") or "NONE")
            y_pred_svc.append(res.service or "NONE")

    return {
        "system_id": system_id,
        "split": split,
        "case_count": len(cases),
        "schema_validity_rate": round(schema_valid / max(len(cases), 1), 4),
        "retrieval": aggregate_retrieval_metrics(retrieval_records),
        "grounding": compute_citation_and_grounding_metrics(citation_records) if system_id in ("B4", "B5", "B6") else None,
        "abstention": compute_abstention_metrics(abstention_records) if system_id in ("B5", "B6") else None,
        "triage": compute_triage_metrics(y_true_sev, y_pred_sev, y_true_svc, y_pred_svc) if system_id in ("B4", "B5", "B6") else None,
        "performance": compute_performance_metrics(latencies, costs),
    }
