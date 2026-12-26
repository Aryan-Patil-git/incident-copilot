# Incident & Engineering Copilot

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
