"""Pydantic schemas for the Incident & Engineering Copilot."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class IncidentDocument(BaseModel):
    document_id: str
    incident_id: str
    tenant_id: str = "default"
    doc_type: Literal["log", "runbook", "postmortem", "pr_diff"]
    service: str
    content: str
    content_hash: str
    timestamp: Optional[str] = None


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    incident_id: str
    tenant_id: str = "default"
    doc_type: Literal["log", "runbook", "postmortem", "pr_diff"]
    service: str
    text: str
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., ge=0)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    doc_type: str
    service: str
    text: str
    start_offset: int
    end_offset: int
    score: float
    source: Literal["bm25", "dense", "hybrid_rrf", "reranked"]


class Citation(BaseModel):
    document_id: str
    chunk_id: str
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    quote: str
    valid: bool = True


class IncidentClaim(BaseModel):
    claim_text: str
    status: Literal["supported", "contradicted", "unknown"] = "supported"
    citations: List[Citation] = Field(default_factory=list)


class ActionProposal(BaseModel):
    action_id: str
    title: str
    category: Literal["diagnostic_check", "mitigation_proposal", "escalate"]
    read_only_safe: bool = True
    requires_human_approval: bool = True
    rationale: str


class SecurityFlag(BaseModel):
    flag_type: Literal[
        "direct_injection",
        "indirect_injection",
        "secret_redacted",
        "cross_tenant_blocked",
        "unsafe_write_blocked",
    ]
    detail: str
    location: str


class InvestigationResult(BaseModel):
    case_id: str
    incident_id: str
    tenant_id: str
    system_id: str
    question: str
    abstained: bool
    abstention_reason: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    service: Optional[str] = None
    severity: Optional[Literal["SEV-1", "SEV-2", "SEV-3", "SEV-4"]] = None
    summary: str
    claims: List[IncidentClaim] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    runbook_checks: List[str] = Field(default_factory=list)
    proposed_actions: List[ActionProposal] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    state_transitions: List[str] = Field(default_factory=list)
    security_flags: List[SecurityFlag] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    sanitized_trace: Dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    run_id: str
    git_commit: str
    dataset_version: str
    dataset_hash: str
    split: str
    parser_version: str
    chunker_version: str
    embedding_model: str
    reranker_model: str
    generator_model: str
    prompt_version: str
    temperature: float
    top_k: int
    hardware: str
    started_at: str
