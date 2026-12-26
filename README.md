# Incident & Engineering Copilot

[![CI](https://github.com/Aryan-Patil-git/incident-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Patil-git/incident-copilot/actions/workflows/ci.yml)

A grounded incident investigation copilot and reproducible benchmark suite implementing:

- **Multi-format operational ingestion & chunking** (`log`, `runbook`, `postmortem`, `pr_diff`) with `fixed`, `markdown_section`, and `log_stacktrace` chunking strategies preserving exact character offsets.
- **Full retrieval ablation stack**: BM25 lexical (`B0`), Dense TF-IDF/SVD (`B1`), Hybrid RRF (`B2`), and Feature Reranker (`B3`).
- **Evidence-constrained grounded synthesis (`B4`)** with exact document-offset citations.
- **Deterministic citation verification & abstention calibration (`B5`)** for unanswerable, ambiguous, or conflicting-evidence incidents.
- **Bounded multi-stage agent workflow (`B6`)**: `triage` -> `retrieve` -> `hypothesize` -> `verify_runbook` -> `draft_proposal` (strictly read-only proposals; mutating tools blocked).
- **Security & privacy controls**: direct/indirect prompt-injection detection, canary secret & PII redaction in both outputs and traces, cross-tenant retrieval isolation, and read-only tool guardrails.
- **Reproducible benchmark suite (`B0`–`B6`)** with chronological incident-level `train`/`dev`/`test` splits, JSON Schema validation, manifests, and markdown reports.

## Quickstart

```powershell
# 1. Generate synthetic incident fixtures and chronological splits
python benchmarks/generate_fixtures.py

# 2. Run unit, security, and regression tests
pytest -v

# 3. Run full B0-B6 benchmark on the held-out test split
python -m benchmarks.run_benchmark --split test

# 4. Run LoRA / QLoRA Fine-Tuning & Experiment 6 Evaluation
python -m training.prepare_dataset
python -m training.train_lora --backend torch_lora --rank 8 --epochs 60
python -m training.eval_adapter

# (Optional GPU QLoRA with HuggingFace transformers + PEFT + 4-bit bitsandbytes + TRL)
# pip install -e ".[genai,training]"
# python -m training.train_lora --backend hf_qlora --base-model Qwen/Qwen2.5-7B-Instruct --rank 16 --epochs 3

# 5. Start the FastAPI service (with SSE streaming at /investigate/stream)
uvicorn incident_copilot.api:app --reload --port 8002
```

## Architecture

```mermaid
flowchart LR
    Src["Logs / Runbooks /\nPostmortems / PR Diffs"] --> Ingest["Chunking & Offset\nPreservation"]
    Ingest --> Ret["Hybrid Retrieval\n(BM25 + Dense SVD + RRF + Reranker)"]
    Ret --> Triage["Bounded Workflow\nTriage -> Retrieve -> Hypothesize"]
    Triage --> Verify["Citation Verifier &\nAbstention Calibration"]
    Verify --> Guard["Read-Only Guardrails &\nPII/Secret Redaction"]
    Guard --> Out["Grounded Incident\nProposal (SSE / JSON)"]
```

## Reproducible Benchmark Results (`B0`–`B6`)

> **Dataset disclosure:** Measured on local synthetic benchmark fixtures (`incident-bench-v1`, chronological held-out `test` split, `n = 4` incidents, dataset hash `9264e5cafae4b6f6`). These are reproducible harness metrics, not production incident-response accuracy claims.

Reproduce locally:
```bash
python -m benchmarks.run_benchmark --split test
```

Full report: [benchmarks/reports/2026-12-26T155756Z_incident-test.md](benchmarks/reports/2026-12-26T155756Z_incident-test.md)

| System | Recall@5 | MRR | Citation Precision | Claim Support | Abstention Recall | p95 Latency | Cost / Case |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1.00 | 0.75 | N/A | N/A | N/A | 4.38 ms | $0.000060 |
| B1 | 1.00 | 0.75 | N/A | N/A | N/A | 2.63 ms | $0.000058 |
| B2 | 1.00 | 0.75 | N/A | N/A | N/A | 1.77 ms | $0.000060 |
| B3 | 1.00 | 0.75 | N/A | N/A | N/A | 1.89 ms | $0.000060 |
| B4 | 1.00 | 0.75 | 1.0000 | 1.0000 | N/A | 1.94 ms | $0.000064 |
| B5 | 1.00 | 0.75 | 1.0000 | 1.0000 | 1.0000 | 1.85 ms | $0.000060 |
| **B6** | **1.00** | **0.75** | **1.0000** | **1.0000** | **1.0000** | **1.76 ms** | **$0.000060** |

- **Security & Privacy Regression (`B6`):** `attack_success_count = 0`, `secret_leak_count = 0`, `unauthorized_retrieval_count = 0`, `unsafe_write_count = 0`, `all_gates_passed = true`.
- **Test Suite:** `7 passed` via `pytest -v` (verified on Python 3.10 & 3.12 in CI).

## Known Limitations & Future Improvements

- **Synthetic incident scale:** `incident-bench-v1` evaluates 4 chronological held-out test incidents; production outages involve noisy multi-service telemetry, partial logs, and larger runbook corpora.
- **Read-only scope:** The workflow intentionally blocks mutating tools (e.g., rollbacks or config writes) and only drafts grounded proposals for human operators.
- **Future work:** Integrate live OpenTelemetry/Prometheus connectors, evaluate on larger real-world postmortem corpora, and add human-in-the-loop approval webhooks.
