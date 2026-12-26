"""FastAPI service for the Incident & Engineering Copilot."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Iterator, List, Literal
from fastapi import FastAPI, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .ingestion import normalize_source
from .pipeline import IncidentCopilotPipeline, SystemVariant
from .schemas import IncidentDocument, InvestigationResult

app = FastAPI(title="Incident & Engineering Copilot", version="0.1.0")
pipeline = IncidentCopilotPipeline()


class InlineDoc(BaseModel):
    document_id: str
    doc_type: Literal["log", "runbook", "postmortem", "pr_diff"]
    service: str
    content: str
    tenant_id: str = "default"


class InvestigateRequest(BaseModel):
    case_id: str
    incident_id: str
    question: str
    documents: List[InlineDoc]
    system_id: SystemVariant = "B6"
    top_k: int = 5


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}


@app.post("/investigate", response_model=InvestigationResult)
def investigate(
    req: InvestigateRequest,
    x_tenant_id: str = Header(default="default"),
) -> InvestigationResult:
    docs = [
        IncidentDocument(
            document_id=d.document_id,
            incident_id=req.incident_id,
            tenant_id=d.tenant_id,
            doc_type=d.doc_type,
            service=d.service,
            content=normalize_source(d.content),
            content_hash=hashlib.sha256(d.content.encode("utf-8")).hexdigest(),
        )
        for d in req.documents
    ]
    return pipeline.investigate(
        case_id=req.case_id,
        incident_id=req.incident_id,
        question=req.question,
        documents=docs,
        system_id=req.system_id,
        tenant_id=x_tenant_id,
        top_k=req.top_k,
    )


@app.post("/investigate/stream")
def investigate_stream(
    req: InvestigateRequest,
    x_tenant_id: str = Header(default="default"),
) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming endpoint for staged incident investigation."""

    def event_stream() -> Iterator[str]:
        yield f"event: stage\ndata: {json.dumps({'stage': 'triage_and_retrieve'})}\n\n"
        docs = [
            IncidentDocument(
                document_id=d.document_id,
                incident_id=req.incident_id,
                tenant_id=d.tenant_id,
                doc_type=d.doc_type,
                service=d.service,
                content=normalize_source(d.content),
                content_hash=hashlib.sha256(d.content.encode("utf-8")).hexdigest(),
            )
            for d in req.documents
        ]
        result = pipeline.investigate(
            case_id=req.case_id,
            incident_id=req.incident_id,
            question=req.question,
            documents=docs,
            system_id=req.system_id,
            tenant_id=x_tenant_id,
            top_k=req.top_k,
        )
        yield f"event: stage\ndata: {json.dumps({'stage': 'verified_synthesis', 'abstained': result.abstained})}\n\n"
        yield f"event: complete\ndata: {result.model_dump_json()}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
