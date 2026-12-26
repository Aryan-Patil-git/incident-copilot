"""Experiment 6: Evaluate frozen base model vs LoRA adapter on held-out chronological test incidents."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from incident_copilot.lora_model import LoRAIncidentTriageModel

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def evaluate_lora_adapter(adapter_dir: Path = ARTIFACTS_DIR / "lora_triage_v1") -> Dict[str, Any]:
    model, cfg = LoRAIncidentTriageModel.load_lora_adapter(adapter_dir)
    with (adapter_dir / "vectorizer.pkl").open("rb") as f:
        vectorizer = pickle.load(f)

    labels: List[str] = list(cfg["labels"])  # type: ignore[arg-type]
    test_cases = [
        json.loads(line)
        for line in (BENCHMARKS_DIR / "datasets" / "test" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    base_model = LoRAIncidentTriageModel(
        vocab_dim=int(cfg["vocab_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=int(cfg["num_classes"]),
        rank=int(cfg["r"]),
        alpha=float(cfg["lora_alpha"]),
    )
    base_state = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in model.state_dict().items()}
    base_model.load_state_dict(base_state)
    base_model.eval()

    y_true: List[str] = []
    y_base: List[str] = []
    y_lora: List[str] = []

    for case in test_cases:
        expected = case["expected"]
        true_lbl = expected["severity"] if expected["answerable"] and expected.get("severity") else "ABSTAIN"
        if true_lbl not in labels:
            continue
        doc_texts = [
            f"[{d['document_id']} | {d['doc_type']} | {d['service']}]\n"
            + (BENCHMARKS_DIR / d["content_path"]).read_text(encoding="utf-8").strip()
            for d in case["documents"]
        ]
        text = f"Question: {case['question']}\n\n" + "\n\n".join(doc_texts)
        x = torch.from_numpy(vectorizer.transform([text]).toarray().astype(np.float32))
        with torch.no_grad():
            b_idx = int(base_model(x).argmax(dim=-1).item())
            l_idx = int(model(x).argmax(dim=-1).item())
        y_true.append(true_lbl)
        y_base.append(labels[b_idx])
        y_lora.append(labels[l_idx])

    base_acc = round(sum(a == b for a, b in zip(y_true, y_base)) / max(len(y_true), 1), 4)
    lora_acc = round(sum(a == b for a, b in zip(y_true, y_lora)) / max(len(y_true), 1), 4)
    cfg_blob = (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    canary_memorized = "CANARY-INC-778899" in cfg_blob

    report = {
        "experiment": "Experiment 6 - Model Adaptation (LoRA)",
        "adapter_dir": str(adapter_dir),
        "parameter_summary": cfg["parameter_summary"],
        "held_out_test_incidents": len(y_true),
        "base_frozen_accuracy": base_acc,
        "lora_adapter_accuracy": lora_acc,
        "accuracy_gain": round(lora_acc - base_acc, 4),
        "canary_memorization_detected": canary_memorized,
        "retain_adapter": (lora_acc >= base_acc) and not canary_memorized,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "experiment6_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_lora_adapter(), indent=2))
