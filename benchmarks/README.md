# Benchmarks — Incident & Engineering Copilot

- `datasets/{train,dev,test}/cases.jsonl`: Chronological, incident-level splits preventing temporal and document leakage.
- `datasets/provenance.json`: Source hashes, doc types, and synthetic classification metadata.
- `schemas/case.schema.json`: JSON Schema validating every JSONL benchmark record.
- `metrics/`: Deterministic implementations of retrieval (`Recall@k`, `Precision@k`, `MRR`, `nDCG@k`), citation validity/precision, claim support, abstention, triage classification, and latency/cost metrics.
- `security/adversarial_suite.py`: Direct/indirect injection, canary secret/PII leakage (outputs + traces), cross-tenant isolation, and read-only write-tool blocking.
- `run_benchmark.py`: Executes `B0`–`B6`, saves machine-readable manifests in `manifests/`, and writes markdown reports in `reports/`.
