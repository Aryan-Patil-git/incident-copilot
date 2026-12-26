"""Real PyTorch LoRA (Low-Rank Adaptation) neural triage classifier (severity + answerability)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Frozen base linear weight W_0 plus trainable low-rank adaptation (alpha/r) * B @ A."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / max(rank, 1)
        self.base = nn.Linear(in_features, out_features)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(p=dropout)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * ((self.dropout(x) @ self.lora_A.T) @ self.lora_B.T)


class LoRAIncidentTriageModel(nn.Module):
    """Neural incident triage classifier with frozen base layers and trainable LoRA adapters."""

    def __init__(self, vocab_dim: int, hidden_dim: int, num_classes: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.vocab_dim = vocab_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.rank = rank
        self.alpha = alpha

        self.proj = LoRALinear(vocab_dim, hidden_dim, rank=rank, alpha=alpha)
        self.act = nn.GELU()
        self.head = LoRALinear(hidden_dim, num_classes, rank=rank, alpha=alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.proj(x)))

    def parameter_summary(self) -> Dict[str, int | float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_lora_params": trainable,
            "trainable_pct": round(100.0 * trainable / max(total, 1), 2),
        }

    def save_lora_adapter(self, out_dir: str | Path, metadata: Dict[str, object]) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "adapter_model.pt")
        config = {
            "peft_type": "LORA",
            "r": self.rank,
            "lora_alpha": self.alpha,
            "target_modules": ["proj", "head"],
            "vocab_dim": self.vocab_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            **metadata,
        }
        (out / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_lora_adapter(cls, adapter_dir: str | Path) -> Tuple["LoRAIncidentTriageModel", Dict[str, object]]:
        p = Path(adapter_dir)
        cfg = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
        model = cls(
            vocab_dim=int(cfg["vocab_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
            rank=int(cfg["r"]),
            alpha=float(cfg["lora_alpha"]),
        )
        state = torch.load(p / "adapter_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, cfg
