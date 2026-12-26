"""Golden-set regression check for Incident Copilot CI."""

from __future__ import annotations

import json
from pathlib import Path

from incident_copilot.ingestion import load_document
from incident_copilot.pipeline import IncidentCopilotPipeline


def run_golden_regression() -> bool:
    root = Path(__file__).resolve().parent.parent
    golden_path = root / "evals" / "golden_set.jsonl"
    benchmarks_dir = root / "benchmarks"
    pipeline = IncidentCopilotPipeline()

    for line in golden_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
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
            system_id="B6",
        )
        expected = case["expected"]
        if expected["answerable"]:
            assert not res.abstained, f"False abstention on {case['case_id']}"
            assert all(c.valid for c in res.citations), f"Invalid citation on {case['case_id']}"
        else:
            assert res.abstained, f"Missed abstention on {case['case_id']}"
    return True


if __name__ == "__main__":
    assert run_golden_regression()
    print("Incident Copilot golden regression PASSED.")
