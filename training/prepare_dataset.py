"""Prepare SFT instruction-tuning JSONL datasets strictly from train/dev splits (chronological, zero test leakage)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
OUT_DIR = Path(__file__).resolve().parent / "data"

SYSTEM_PROMPT = (
    "You are an Incident & Engineering Copilot. Given an incident question and retrieved logs/runbooks/PR diffs, "
    "output JSON with keys: answerable, service, severity, summary, runbook_checks. Abstain if evidence is insufficient."
)


def build_sft_datasets() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_incidents = {
        json.loads(line)["incident_id"]
        for line in (BENCHMARKS_DIR / "datasets" / "test" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    counts: Dict[str, int] = {}
    for split in ("train", "dev"):
        cases = [
            json.loads(line)
            for line in (BENCHMARKS_DIR / "datasets" / split / "cases.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        examples: List[Dict[str, Any]] = []
        for case in cases:
            iid = case["incident_id"]
            assert iid not in test_incidents, f"Temporal/incident leakage: {iid} is in sealed test split!"
            doc_texts = []
            for d in case["documents"]:
                raw = (BENCHMARKS_DIR / d["content_path"]).read_text(encoding="utf-8")
                doc_texts.append(f"[{d['document_id']} | {d['doc_type']} | {d['service']}]\n{raw.strip()}")
            combined_context = "\n\n".join(doc_texts)
            expected = case["expected"]
            triage_label = expected["severity"] if expected["answerable"] and expected.get("severity") else "ABSTAIN"
            target_json = {
                "answerable": expected["answerable"],
                "service": expected.get("service"),
                "severity": expected.get("severity"),
                "root_cause_facts": expected.get("root_cause_facts", []),
                "runbook_checks": expected.get("required_runbook_checks", []),
            }
            examples.append(
                {
                    "incident_id": iid,
                    "triage_label": triage_label,
                    "text": f"Question: {case['question']}\n\n{combined_context}",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Question: {case['question']}\n\nEvidence:\n{combined_context}"},
                        {"role": "assistant", "content": json.dumps(target_json)},
                    ],
                }
            )
        out_path = OUT_DIR / f"sft_{split}.jsonl"
        out_path.write_text("\n".join(json.dumps(e) for e in examples) + "\n", encoding="utf-8")
        counts[split] = len(examples)

    manifest = {
        "dataset_version": "incident-sft-v1",
        "counts": counts,
        "sealed_test_incidents_excluded": sorted(test_incidents),
        "train_hash": hashlib.sha256((OUT_DIR / "sft_train.jsonl").read_bytes()).hexdigest()[:16],
        "dev_hash": hashlib.sha256((OUT_DIR / "sft_dev.jsonl").read_bytes()).hexdigest()[:16],
    }
    (OUT_DIR / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_sft_datasets(), indent=2))
