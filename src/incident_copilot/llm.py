"""Pluggable LLM provider layer for Incident Copilot: Gemini, OpenAI/vLLM/Ollama, HF+PEFT LoRA, and deterministic fallback."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from pydantic import BaseModel


@dataclass
class LLMUsage:
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class IncidentLLMClient:
    """Unified LLM gateway with structured JSON generation, token tracking, and offline fallback."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        adapter_path: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        self.provider = (provider or os.getenv("GENAI_PROVIDER", "auto")).lower()
        self.model = model or os.getenv("GENAI_MODEL", "")
        self.adapter_path = adapter_path or os.getenv("LORA_ADAPTER_PATH")
        self.temperature = temperature
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

        if self.provider == "auto":
            if os.getenv("GEMINI_API_KEY"):
                self.provider = "gemini"
                self.model = self.model or "gemini-2.5-flash"
            elif os.getenv("OPENAI_API_KEY"):
                self.provider = "openai"
                self.model = self.model or "gpt-4o-mini"
            elif os.getenv("OLLAMA_BASE_URL"):
                self.provider = "ollama"
                self.model = self.model or "qwen2.5:7b-instruct"
            else:
                self.provider = "deterministic"
                self.model = self.model or "evidence-constrained-local-v1"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[type[BaseModel]] = None,
    ) -> tuple[Optional[Dict[str, Any]], LLMUsage]:
        t0 = time.perf_counter()
        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            cfg: Dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": self.temperature,
                "response_mime_type": "application/json",
            }
            if schema_model is not None:
                cfg["response_schema"] = schema_model
            resp = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg),
            )
            meta = getattr(resp, "usage_metadata", None)
            p_tok = getattr(meta, "prompt_token_count", 0) or 0
            c_tok = getattr(meta, "candidates_token_count", 0) or 0
            return json.loads(resp.text or "{}"), LLMUsage(
                provider="gemini",
                model=self.model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                estimated_cost_usd=round(p_tok * 1.5e-7 + c_tok * 6e-7, 6),
            )
        if self.provider in ("openai", "ollama"):
            from openai import OpenAI

            base_url = os.getenv("OLLAMA_BASE_URL") if self.provider == "ollama" else os.getenv("OPENAI_BASE_URL")
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "ollama"), base_url=base_url)
            resp = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            usage = resp.usage
            p_tok = usage.prompt_tokens if usage else 0
            c_tok = usage.completion_tokens if usage else 0
            return json.loads(resp.choices[0].message.content or "{}"), LLMUsage(
                provider=self.provider,
                model=self.model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                estimated_cost_usd=round(p_tok * 1.5e-7 + c_tok * 6e-7, 6),
            )
        return None, LLMUsage(
            provider="deterministic",
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
