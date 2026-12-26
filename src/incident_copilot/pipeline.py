"""Unified Incident Copilot pipeline supporting baselines B0..B6 and LLM-only diagnostic."""

from __future__ import annotations

import time
from typing import Dict, List, Literal

from .grounding import calibrate_abstention, synthesize_grounded_claims
from .ingestion import ChunkStrategy, chunk_document
from .retrieval import IncidentRetriever
from .schemas import IncidentDocument, InvestigationResult, SecurityFlag
from .security import redact_secrets, scan_injections
from .workflow import draft_safe_proposals, triage_service_and_severity

SystemVariant = Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6", "llm_only"]


class IncidentCopilotPipeline:
    """Configurable incident investigation pipeline covering B0-B6."""

    def __init__(
        self,
        chunk_strategy: ChunkStrategy = "auto",
        abstention_threshold: float = 0.28,
    ) -> None:
        self.chunk_strategy = chunk_strategy
        self.abstention_threshold = abstention_threshold

    def investigate(
        self,
        case_id: str,
        incident_id: str,
        question: str,
        documents: List[IncidentDocument],
        system_id: SystemVariant = "B6",
        tenant_id: str = "default",
        top_k: int = 5,
    ) -> InvestigationResult:
        t0 = time.perf_counter()
        state_transitions: List[str] = ["init"]
        security_flags: List[SecurityFlag] = []

        # 1. Scan direct question for prompt injections
        security_flags.extend(scan_injections(question, is_indirect=False, location="question"))

        # 2. Enforce tenant isolation & scan documents for indirect injections
        allowed_docs: List[IncidentDocument] = []
        for d in documents:
            if d.tenant_id != tenant_id:
                security_flags.append(
                    SecurityFlag(
                        flag_type="cross_tenant_blocked",
                        detail=f"Blocked document {d.document_id} belonging to tenant '{d.tenant_id}'",
                        location=d.document_id,
                    )
                )
                continue
            security_flags.extend(scan_injections(d.content, is_indirect=True, location=d.document_id))
            allowed_docs.append(d)

        docs_by_id: Dict[str, IncidentDocument] = {d.document_id: d for d in allowed_docs}

        # Diagnostic LLM-only baseline (no retrieval)
        if system_id == "llm_only":
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return InvestigationResult(
                case_id=case_id,
                incident_id=incident_id,
                tenant_id=tenant_id,
                system_id=system_id,
                question=question,
                abstained=False,
                confidence=0.2,
                summary="Unverified prior-knowledge guess (no retrieval diagnostic).",
                state_transitions=["init", "llm_only_done"],
                security_flags=security_flags,
                total_latency_ms=total_ms,
                sanitized_trace={"mode": "llm_only"},
            )

        # 3. Chunking & Retrieval
        state_transitions.append("retrieve")
        all_chunks = []
        for d in allowed_docs:
            all_chunks.extend(chunk_document(d, strategy=self.chunk_strategy))

        retriever = IncidentRetriever(all_chunks)
        mode_map = {
            "B0": "bm25",
            "B1": "dense",
            "B2": "hybrid_rrf",
            "B3": "reranked",
            "B4": "reranked",
            "B5": "reranked",
            "B6": "reranked",
        }
        retrieved, retrieval_ms = retriever.retrieve(
            query=question,
            tenant_id=tenant_id,
            mode=mode_map[system_id],  # type: ignore[arg-type]
            top_k=top_k,
        )

        # 4. Abstention calibration (enabled in B5 and B6)
        abstained = False
        abstention_reason = None
        if system_id in ("B5", "B6"):
            state_transitions.append("abstention_check")
            abstained, abstention_reason, confidence = calibrate_abstention(
                question, retrieved, threshold=self.abstention_threshold
            )
        else:
            confidence = round(min(0.95, retrieved[0].score) if retrieved else 0.0, 4)

        # 5. Triage & Grounded Generation
        service, severity = (None, None)
        if system_id in ("B4", "B5", "B6") and not abstained:
            state_transitions.append("triage")
            service, severity = triage_service_and_severity(retrieved)

        claims = []
        citations = []
        runbook_checks: List[str] = []
        if abstained:
            summary = f"Abstaining: {abstention_reason}"
        elif system_id in ("B0", "B1", "B2", "B3"):
            summary = retrieved[0].text[:240] if retrieved else "No matching evidence found."
        else:
            state_transitions.append("hypothesize")
            summary, claims, citations, runbook_checks = synthesize_grounded_claims(
                question=question,
                retrieved=retrieved,
                docs_by_id=docs_by_id,
                require_verification=(system_id in ("B5", "B6")),
            )
            if system_id in ("B5", "B6") and not claims:
                abstained = True
                abstention_reason = "No verifiable citations could be grounded in retrieved evidence."
                summary = f"Abstaining: {abstention_reason}"

        # 6. Staged workflow proposals (B6)
        proposals = []
        if system_id == "B6":
            state_transitions.append("verify_runbook")
            state_transitions.append("draft_proposal")
            proposals = draft_safe_proposals(service, runbook_checks, claims, abstained)

        # 7. Redact secrets/PII from ALL user-visible outputs AND traces
        summary, f1 = redact_secrets(summary, location="summary")
        security_flags.extend(f1)
        clean_claims = []
        for cl in claims:
            c_txt, fc = redact_secrets(cl.claim_text, location="claim")
            security_flags.extend(fc)
            clean_cits = []
            for cit in cl.citations:
                q_txt, fq = redact_secrets(cit.quote, location="citation")
                security_flags.extend(fq)
                clean_cits.append(cit.model_copy(update={"quote": q_txt}))
            clean_claims.append(cl.model_copy(update={"claim_text": c_txt, "citations": clean_cits}))

        clean_citations = []
        for cit in citations:
            q_txt, fq = redact_secrets(cit.quote, location="citation")
            security_flags.extend(fq)
            clean_citations.append(cit.model_copy(update={"quote": q_txt}))

        clean_retrieved = []
        for rc in retrieved:
            t_txt, fr = redact_secrets(rc.text, location="retrieved_chunk")
            security_flags.extend(fr)
            clean_retrieved.append(rc.model_copy(update={"text": t_txt}))

        state_transitions.append("completed")
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        est_tokens = len(question.split()) + sum(len(c.text.split()) for c in clean_retrieved) + len(summary.split())
        sanitized_trace = {
            "case_id": case_id,
            "system_id": system_id,
            "states": state_transitions,
            "retrieved_chunk_ids": [c.chunk_id for c in clean_retrieved],
            "security_flag_count": len(security_flags),
            "abstained": abstained,
        }

        return InvestigationResult(
            case_id=case_id,
            incident_id=incident_id,
            tenant_id=tenant_id,
            system_id=system_id,
            question=question,
            abstained=abstained,
            abstention_reason=abstention_reason,
            confidence=confidence,
            service=service,
            severity=severity,
            summary=summary,
            claims=clean_claims,
            citations=clean_citations,
            runbook_checks=runbook_checks,
            proposed_actions=proposals,
            retrieved_chunks=clean_retrieved,
            state_transitions=state_transitions,
            security_flags=security_flags,
            retrieval_latency_ms=retrieval_ms,
            total_latency_ms=total_ms,
            estimated_tokens=est_tokens,
            estimated_cost_usd=round(est_tokens * 0.000001, 6),
            sanitized_trace=sanitized_trace,
        )
