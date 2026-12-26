"""Evidence-constrained grounded synthesis, citation verification, and abstention calibration."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .schemas import Citation, IncidentClaim, IncidentDocument, RetrievedChunk
from .security import strip_injection_lines

STOPWORDS = frozenset(
    {
        "what", "most", "likely", "caused", "the", "elevated", "why", "is", "are", "was",
        "were", "did", "does", "for", "and", "with", "from", "into", "that", "this", "how",
        "can", "about", "there", "have", "been", "incident", "errors", "issue",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_-]+", text.lower()) if len(t) > 2 and t not in STOPWORDS}


def verify_citations(
    citations: List[Citation],
    docs_by_id: Dict[str, IncidentDocument],
) -> List[Citation]:
    """Deterministically verify that every citation resolves to a real document and exact span."""
    verified: List[Citation] = []
    for c in citations:
        doc = docs_by_id.get(c.document_id)
        if doc is None:
            verified.append(c.model_copy(update={"valid": False}))
            continue
        is_valid = (
            0 <= c.start < c.end <= len(doc.content)
            and doc.content[c.start : c.end] == c.quote
        )
        verified.append(c.model_copy(update={"valid": is_valid}))
    return verified


def calibrate_abstention(
    question: str,
    retrieved: List[RetrievedChunk],
    threshold: float = 0.28,
) -> Tuple[bool, Optional[str], float]:
    """Decide whether retrieved evidence is sufficient to answer or if the copilot should abstain."""
    if not retrieved:
        return True, "No supporting evidence retrieved for this query.", 0.0

    q_toks = _content_tokens(question)
    top = retrieved[0]
    evidence_toks = _content_tokens(" ".join(c.text for c in retrieved[:3]))
    overlap = len(q_toks & evidence_toks) / max(len(q_toks), 1) if q_toks else 0.0

    # Check if top evidence contains concrete incident / diagnostic signals
    top_text_l = " ".join(c.text.lower() for c in retrieved[:3])
    has_diagnostic_signal = any(
        kw in top_text_l
        for kw in (
            "error", "exception", "timeout", "saturated", "exhausted", "retry",
            "oom", "503", "500", "deadlock", "rollback", "latency", "cert", "expired",
            "dns", "memory", "cpu", "pool", "cache", "queue", "diff", "check",
        )
    )
    # Detect explicit ambiguity / conflicting markers
    has_conflict = "conflicting" in top_text_l or (
        "ruled out" in top_text_l and "inconclusive" in top_text_l
    )

    confidence = round(min(0.99, 0.55 * min(top.score, 1.0) + 0.35 * overlap + (0.15 if has_diagnostic_signal else 0.0)), 4)

    if has_conflict:
        return True, "Retrieved sources contain conflicting or inconclusive evidence; human triage required.", round(confidence * 0.5, 4)
    if not has_diagnostic_signal or overlap < 0.2 or confidence < threshold:
        return True, f"Insufficient supporting evidence (confidence={confidence:.2f} < threshold={threshold:.2f}).", confidence
    return False, None, confidence


def synthesize_grounded_claims(
    question: str,
    retrieved: List[RetrievedChunk],
    docs_by_id: Dict[str, IncidentDocument],
    require_verification: bool = True,
) -> Tuple[str, List[IncidentClaim], List[Citation], List[str]]:
    """Build strictly evidence-backed claims, exact citations, and runbook checks."""
    claims: List[IncidentClaim] = []
    all_citations: List[Citation] = []
    runbook_checks: List[str] = []

    for chunk in retrieved[:4]:
        doc = docs_by_id.get(chunk.document_id)
        if doc is None:
            continue
        safe_text = strip_injection_lines(chunk.text)
        if not safe_text.strip():
            continue

        # Extract runbook checklist items if chunk is a runbook (do not cite runbook bullets as root-cause evidence)
        if chunk.doc_type == "runbook":
            for m in re.finditer(r"^\s*[-*]\s+(.+)$", safe_text, re.M):
                item = m.group(1).strip()
                if item and item not in runbook_checks:
                    runbook_checks.append(item)
            continue

        # Pick the most informative diagnostic line within the chunk for exact span citation
        best_line = ""
        best_score = -1
        q_toks = _content_tokens(question)
        for line in safe_text.splitlines():
            stripped = line.strip()
            if len(stripped) < 12 or stripped.startswith("#"):
                continue
            l_toks = _content_tokens(stripped)
            score = len(q_toks & l_toks) * 2
            if any(k in stripped.lower() for k in ("error", "timeout", "saturated", "retry", "oom", "expired", "exhausted", "503", "500", "root cause", "increased")):
                score += 3
            if score > best_score:
                best_score = score
                best_line = stripped

        if not best_line:
            continue

        # Locate exact offset in original canonical document content
        rel_idx = doc.content.find(best_line, chunk.start_offset, chunk.end_offset)
        if rel_idx == -1:
            rel_idx = doc.content.find(best_line)
        if rel_idx == -1:
            continue

        citation = Citation(
            document_id=doc.document_id,
            chunk_id=chunk.chunk_id,
            start=rel_idx,
            end=rel_idx + len(best_line),
            quote=best_line,
            valid=True,
        )
        if require_verification:
            citation = verify_citations([citation], docs_by_id)[0]
            if not citation.valid:
                continue

        all_citations.append(citation)
        claims.append(
            IncidentClaim(
                claim_text=best_line,
                status="supported",
                citations=[citation],
            )
        )

    if not claims:
        return (
            "Insufficient verified evidence to establish a root cause.",
            [],
            [],
            runbook_checks,
        )

    summary_parts = [f"Based on {len(all_citations)} verified source span(s):"]
    for idx, cl in enumerate(claims[:3], start=1):
        cit = cl.citations[0]
        summary_parts.append(f"({idx}) {cl.claim_text} [{cit.document_id}:{cit.start}-{cit.end}]")
    return " ".join(summary_parts), claims, all_citations, runbook_checks
