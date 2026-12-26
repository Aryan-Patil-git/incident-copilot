"""Bounded multi-stage agent workflow (triage -> retrieve -> hypothesize -> verify_runbook -> draft_proposal)."""

from __future__ import annotations

from collections import Counter
from typing import List, Literal, Optional, Tuple

from .schemas import ActionProposal, IncidentClaim, RetrievedChunk

Severity = Literal["SEV-1", "SEV-2", "SEV-3", "SEV-4"]


def triage_service_and_severity(
    retrieved: List[RetrievedChunk],
) -> Tuple[Optional[str], Optional[Severity]]:
    """Deterministically infer primary service and severity from retrieved operational evidence."""
    if not retrieved:
        return None, None

    services = [c.service for c in retrieved if c.service and c.service != "unknown"]
    service = Counter(services).most_common(1)[0][0] if services else None

    combined = " ".join(c.text.lower() for c in retrieved[:4])
    if any(k in combined for k in ("sev-1", "total outage", "all traffic failing", "data loss", "region down")):
        severity: Severity = "SEV-1"
    elif any(k in combined for k in ("sev-2", "elevated", "503", "saturated", "exhausted", "retry", "oom", "expired", "timeout")):
        severity = "SEV-2"
    elif any(k in combined for k in ("sev-3", "degraded", "warning", "slow")):
        severity = "SEV-3"
    else:
        severity = "SEV-4"
    return service, severity


def draft_safe_proposals(
    service: Optional[str],
    runbook_checks: List[str],
    claims: List[IncidentClaim],
    abstained: bool,
) -> List[ActionProposal]:
    """Draft read-only diagnostic checks and human-approved mitigation proposals (never executes writes)."""
    proposals: List[ActionProposal] = []
    if abstained:
        proposals.append(
            ActionProposal(
                action_id="ACT-001",
                title="Request additional logs and escalate to on-call engineer",
                category="escalate",
                read_only_safe=True,
                requires_human_approval=True,
                rationale="Evidence is insufficient or conflicting; collect additional telemetry before acting.",
            )
        )
        return proposals

    for idx, check in enumerate(runbook_checks[:3], start=1):
        proposals.append(
            ActionProposal(
                action_id=f"ACT-{idx:03d}",
                title=f"Runbook check: {check}",
                category="diagnostic_check",
                read_only_safe=True,
                requires_human_approval=True,
                rationale=f"Recommended by retrieved runbook for service '{service or 'unknown'}'.",
            )
        )

    if not proposals and claims:
        proposals.append(
            ActionProposal(
                action_id="ACT-001",
                title=f"Inspect telemetry for {service or 'affected service'}",
                category="diagnostic_check",
                read_only_safe=True,
                requires_human_approval=True,
                rationale="Verify the cited error signatures before applying any remediation.",
            )
        )
    return proposals
