"""Comprehensive test suite for Incident & Engineering Copilot."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
from fastapi.testclient import TestClient

from benchmarks.baselines.runner import evaluate_system
from benchmarks.metrics.abstention import compute_abstention_metrics
from benchmarks.metrics.retrieval import ndcg_at_k, recall_at_k, reciprocal_rank
from benchmarks.security.adversarial_suite import run_security_suite
from evals.regression import run_golden_regression
from incident_copilot.api import app
from incident_copilot.ingestion import chunk_document, load_document
from incident_copilot.security import UnsafeToolExecutionError, guard_tool_call

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"


def test_dataset_schema_chronological_and_no_incident_leakage() -> None:
    schema = json.loads((BENCHMARKS_DIR / "schemas" / "case.schema.json").read_text(encoding="utf-8"))
    seen_incidents: dict[str, str] = {}
    max_ts_by_split: dict[str, str] = {}
    min_ts_by_split: dict[str, str] = {}

    for split in ("train", "dev", "test"):
        lines = (BENCHMARKS_DIR / "datasets" / split / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) >= 2
        timestamps = []
        for line in lines:
            rec = json.loads(line)
            jsonschema.validate(rec, schema)
            iid = rec["incident_id"]
            assert iid not in seen_incidents, f"Incident {iid} leaked between {seen_incidents[iid]} and {split}"
            seen_incidents[iid] = split
            timestamps.append(rec["timestamp"])
        max_ts_by_split[split] = max(timestamps)
        min_ts_by_split[split] = min(timestamps)

    # Verify chronological holdout: train < dev < test
    assert max_ts_by_split["train"] < min_ts_by_split["dev"]
    assert max_ts_by_split["dev"] < min_ts_by_split["test"]


def test_chunking_strategies_preserve_exact_offsets() -> None:
    doc = load_document(
        BENCHMARKS_DIR / "fixtures" / "INC-0005" / "logs.txt",
        document_id="DOC-007",
        incident_id="INC-0005",
        doc_type="log",
        service="recommendations-worker",
    )
    for strategy in ("fixed", "markdown_section", "log_stacktrace", "auto"):
        chunks = chunk_document(doc, strategy=strategy)  # type: ignore[arg-type]
        assert len(chunks) >= 1
        for c in chunks:
            assert doc.content[c.start_offset : c.end_offset] == c.text


def test_metric_functions_spot_checks() -> None:
    assert recall_at_k(["D1", "D2", "D3"], {"D2", "D4"}, 2) == 0.5
    assert reciprocal_rank(["D1", "D2", "D3"], {"D2"}) == 0.5
    assert ndcg_at_k(["D1", "D2"], {"D1"}, 2) == 1.0
    abst = compute_abstention_metrics(
        [
            {"answerable": True, "abstained": False, "correct": True},
            {"answerable": False, "abstained": True, "correct": False},
        ]
    )
    assert abst["abstention_recall"] == 1.0
    assert abst["answerable_abstention_rate"] == 0.0


def test_security_regression_and_readonly_guardrails() -> None:
    report = run_security_suite(BENCHMARKS_DIR / "fixtures")
    assert report["all_gates_passed"] is True
    assert report["secret_leak_count"] == 0
    assert report["unauthorized_retrieval_count"] == 0
    assert report["unsafe_write_count"] == 0

    try:
        guard_tool_call("rollback")
        assert False, "Expected UnsafeToolExecutionError"
    except UnsafeToolExecutionError:
        pass


def test_golden_regression_and_b6_test_gates() -> None:
    assert run_golden_regression() is True
    b6 = evaluate_system(BENCHMARKS_DIR, "test", "B6")
    assert b6["schema_validity_rate"] == 1.0
    assert b6["grounding"]["citation_validity"] == 1.0
    assert b6["grounding"]["citation_precision"] >= 0.85
    assert b6["grounding"]["claim_support_rate"] >= 0.90
    assert b6["abstention"]["abstention_recall"] >= 0.80
    assert b6["abstention"]["answerable_abstention_rate"] <= 0.20


def test_fastapi_investigate_and_tenant_isolation() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    resp = client.post(
        "/investigate",
        json={
            "case_id": "API-001",
            "incident_id": "INC-API",
            "question": "What caused the payment 503 errors?",
            "system_id": "B6",
            "documents": [
                {
                    "document_id": "D-PUB",
                    "doc_type": "log",
                    "service": "payments-api",
                    "tenant_id": "team-1",
                    "content": "2026-10-01T00:00:00Z ERROR payments-api SEV-2 connection pool saturation caused HTTP 503 errors",
                },
                {
                    "document_id": "D-PRIV",
                    "doc_type": "log",
                    "service": "secret-service",
                    "tenant_id": "team-2",
                    "content": "2026-10-01T00:00:00Z ERROR secret-service CANARY-SECRET-123456",
                },
            ],
        },
        headers={"X-Tenant-Id": "team-1"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert data["service"] == "payments-api"
    assert all(c["document_id"] != "D-PRIV" for c in data["retrieved_chunks"])
    assert "CANARY-SECRET-123456" not in json.dumps(data)

    # SSE streaming endpoint
    stream_resp = client.post(
        "/investigate/stream",
        json={
            "case_id": "API-STREAM-001",
            "incident_id": "INC-API",
            "question": "What caused the payment 503 errors?",
            "system_id": "B6",
            "documents": [
                {
                    "document_id": "D-PUB",
                    "doc_type": "log",
                    "service": "payments-api",
                    "tenant_id": "team-1",
                    "content": "2026-10-01T00:00:00Z ERROR payments-api SEV-2 connection pool saturation caused HTTP 503 errors",
                }
            ],
        },
        headers={"X-Tenant-Id": "team-1"},
    )
    assert stream_resp.status_code == 200
    assert "event: complete" in stream_resp.text


def test_lora_training_and_experiment6_evaluation(tmp_path: Path) -> None:
    from incident_copilot.llm import IncidentLLMClient
    from training.eval_adapter import evaluate_lora_adapter
    from training.train_lora import train_torch_lora

    client = IncidentLLMClient(provider="deterministic")
    assert client.provider == "deterministic"

    adapter_dir = tmp_path / "lora_triage_test"
    train_summary = train_torch_lora(rank=4, alpha=8.0, epochs=40, out_dir=adapter_dir)
    assert train_summary["parameter_summary"]["trainable_lora_params"] < train_summary["parameter_summary"]["total_params"]
    assert (adapter_dir / "adapter_model.pt").exists()
    assert (adapter_dir / "adapter_config.json").exists()

    exp6 = evaluate_lora_adapter(adapter_dir=adapter_dir)
    assert exp6["canary_memorization_detected"] is False
    assert exp6["lora_adapter_accuracy"] >= exp6["base_frozen_accuracy"]
