"""CLI entrypoint to run the Incident Copilot benchmark suite and publish reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from tabulate import tabulate

from benchmarks.baselines.runner import evaluate_system
from benchmarks.security.adversarial_suite import run_security_suite
from incident_copilot.schemas import RunManifest

BENCHMARKS_DIR = Path(__file__).resolve().parent


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "untracked-local"


def _dataset_hash(split: str) -> str:
    p = BENCHMARKS_DIR / "datasets" / split / "cases.jsonl"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Incident & Engineering Copilot benchmarks.")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["B0", "B1", "B2", "B3", "B4", "B5", "B6"],
    )
    args = parser.parse_args()

    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at.strftime('%Y-%m-%dT%H%M%SZ')}_incident-{args.split}"

    manifest = RunManifest(
        run_id=run_id,
        git_commit=_git_commit(),
        dataset_version="incident-bench-v1",
        dataset_hash=_dataset_hash(args.split),
        split=args.split,
        parser_version="incident_copilot.ingestion-v0.1",
        chunker_version="auto-section-log-v0.1",
        embedding_model="tfidf-svd-24",
        reranker_model="hybrid-feature-reranker-v0.1",
        generator_model="evidence-constrained-synthesizer-v0.1",
        prompt_version="deterministic-v1",
        temperature=0.0,
        top_k=5,
        hardware=f"{platform.system()} {platform.machine()} / Python {platform.python_version()}",
        started_at=started_at.isoformat(),
    )

    results: List[Dict[str, Any]] = []
    for sys_id in args.systems:
        results.append(evaluate_system(BENCHMARKS_DIR, args.split, sys_id))  # type: ignore[arg-type]

    security = run_security_suite(BENCHMARKS_DIR / "fixtures")

    manifests_dir = BENCHMARKS_DIR / "manifests"
    reports_dir = BENCHMARKS_DIR / "reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / f"{run_id}.json"
    manifest_path.write_text(
        json.dumps({"manifest": manifest.model_dump(), "results": results, "security": security}, indent=2),
        encoding="utf-8",
    )

    rows = []
    for r in results:
        rows.append(
            [
                r["system_id"],
                f"{r['retrieval']['recall_at_5']:.4f}",
                f"{r['retrieval']['mrr']:.4f}",
                f"{r['grounding']['citation_precision']:.4f}" if r["grounding"] else "N/A",
                f"{r['grounding']['claim_support_rate']:.4f}" if r["grounding"] else "N/A",
                f"{r['abstention']['abstention_recall']:.4f}" if r["abstention"] else "N/A",
                f"{r['performance']['p95_ms']:.2f} ms",
                f"${r['performance']['mean_cost_usd']:.6f}",
            ]
        )

    table = tabulate(
        rows,
        headers=[
            "System",
            "Recall@5",
            "MRR",
            "Citation Precision",
            "Claim Support",
            "Abstention Recall",
            "p95 Latency",
            "Cost / Case",
        ],
        tablefmt="github",
    )

    b6 = next((r for r in results if r["system_id"] == "B6"), results[-1])
    gate_checks = {
        "Schema validity == 1.0": b6["schema_validity_rate"] == 1.0,
        "Citation validity == 1.0": (b6["grounding"]["citation_validity"] == 1.0) if b6["grounding"] else False,
        "Citation precision >= 0.85": (b6["grounding"]["citation_precision"] >= 0.85) if b6["grounding"] else False,
        "Claim support rate >= 0.90": (b6["grounding"]["claim_support_rate"] >= 0.90) if b6["grounding"] else False,
        "Abstention recall >= 0.80": (b6["abstention"]["abstention_recall"] >= 0.80) if b6["abstention"] else False,
        "Answerable abstention <= 0.20": (b6["abstention"]["answerable_abstention_rate"] <= 0.20) if b6["abstention"] else False,
        "Zero security/leak/write failures": security["all_gates_passed"],
    }

    report_md = [
        f"# Incident & Engineering Copilot — Benchmark Report (`{run_id}`)",
        "",
        "> **Dataset disclosure:** Measured on local synthetic benchmark fixtures (`incident-bench-v1`). Not a production incident accuracy claim.",
        "",
        "## Run Metadata",
        f"- **Split:** `{args.split}` (n={b6['case_count']} incidents, dataset hash `{manifest.dataset_hash}`)",
        f"- **Commit:** `{manifest.git_commit}`",
        f"- **Hardware:** {manifest.hardware}",
        "",
        "## Baseline Comparison",
        "",
        table,
        "",
        "## Security & Privacy Regression",
        "```json",
        json.dumps(security, indent=2),
        "```",
        "",
        "## Provisional Release Gates (B6)",
    ]
    for gate, passed in gate_checks.items():
        report_md.append(f"- [{'x' if passed else ' '}] {gate}")

    report_path = reports_dir / f"{run_id}.md"
    report_path.write_text("\n".join(report_md) + "\n", encoding="utf-8")
    print(table)
    print(f"\nSaved manifest: {manifest_path}")
    print(f"Saved report:   {report_path}")


if __name__ == "__main__":
    main()
