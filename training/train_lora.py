"""LoRA / QLoRA fine-tuning script for Incident Copilot (Experiment 6).

Supports:
  - torch_lora (default): Real PyTorch LoRA adapter (frozen base + trainable low-rank A/B matrices)
    for incident triage (severity + abstention classification), runs locally on CPU or GPU.
  - hf_qlora: Full HuggingFace transformers + PEFT LoraConfig + 4-bit BitsAndBytes QLoRA + TRL SFTTrainer.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

from incident_copilot.lora_model import LoRAIncidentTriageModel
from training.prepare_dataset import build_sft_datasets

TRAINING_DIR = Path(__file__).resolve().parent
DATA_DIR = TRAINING_DIR / "data"
ARTIFACTS_DIR = TRAINING_DIR / "artifacts"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_torch_lora(
    rank: int = 8,
    alpha: float = 16.0,
    epochs: int = 60,
    lr: float = 1e-2,
    out_dir: Path = ARTIFACTS_DIR / "lora_triage_v1",
) -> Dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    if not (DATA_DIR / "sft_train.jsonl").exists():
        build_sft_datasets()

    rows = _load_jsonl(DATA_DIR / "sft_train.jsonl") + _load_jsonl(DATA_DIR / "sft_dev.jsonl")
    texts = [r["text"] for r in rows]
    labels = sorted({r["triage_label"] for r in rows})
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=256)
    X_np = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    y_np = np.array([label_to_id[r["triage_label"]] for r in rows], dtype=np.int64)

    X_t = torch.from_numpy(X_np)
    y_t = torch.from_numpy(y_np)

    model = LoRAIncidentTriageModel(
        vocab_dim=X_np.shape[1],
        hidden_dim=48,
        num_classes=len(labels),
        rank=rank,
        alpha=alpha,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history: List[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()
        history.append(round(float(loss.item()), 4))

    model.eval()
    with torch.no_grad():
        acc = round(float((model(X_t).argmax(dim=-1) == y_t).float().mean().item()), 4)

    metadata = {
        "backend": "torch_lora",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "labels": labels,
        "epochs": epochs,
        "lr": lr,
        "final_loss": history[-1],
        "train_dev_accuracy": acc,
        "parameter_summary": model.parameter_summary(),
    }
    model.save_lora_adapter(out_dir, metadata=metadata)
    with (out_dir / "vectorizer.pkl").open("wb") as f:
        pickle.dump(vectorizer, f)
    return metadata


def train_hf_qlora(
    base_model: str,
    rank: int,
    alpha: int,
    epochs: int,
    lr: float,
    out_dir: Path,
) -> Dict[str, Any]:
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not (DATA_DIR / "sft_train.jsonl").exists():
        build_sft_datasets()

    use_4bit = torch.cuda.is_available()
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if use_4bit
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto" if use_4bit else None,
    )
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_cfg)
    trainable, total = model.get_nb_trainable_parameters()

    raw_ds = load_dataset(
        "json",
        data_files={"train": str(DATA_DIR / "sft_train.jsonl"), "eval": str(DATA_DIR / "sft_dev.jsonl")},
    )

    def format_example(ex: Dict[str, Any]) -> Dict[str, str]:
        msgs = ex["messages"]
        rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs)
        return {"text": rendered}

    dataset = raw_ds.map(format_example, remove_columns=raw_ds["train"].column_names)

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=lr,
            logging_steps=1,
            save_strategy="no",
            bf16=use_4bit,
            fp16=False,
            use_cpu=not use_4bit,
            report_to="none",
            dataset_text_field="text",
        ),
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        processing_class=tokenizer,
    )
    train_out = trainer.train()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return {
        "backend": "hf_qlora",
        "base_model": base_model,
        "out_dir": str(out_dir),
        "use_4bit": use_4bit,
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(100.0 * trainable / max(total, 1), 3),
        "train_loss": round(float(train_out.training_loss), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoRA / QLoRA adapter for Incident Copilot.")
    parser.add_argument("--backend", choices=["torch_lora", "hf_qlora"], default="torch_lora")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--out-dir", default=str(ARTIFACTS_DIR / "lora_triage_v1"))
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    if args.backend == "torch_lora":
        summary = train_torch_lora(rank=args.rank, alpha=float(args.alpha), epochs=args.epochs, lr=args.lr, out_dir=out_path)
    else:
        summary = train_hf_qlora(
            base_model=args.base_model,
            rank=args.rank,
            alpha=args.alpha,
            epochs=args.epochs,
            lr=args.lr,
            out_dir=out_path,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
