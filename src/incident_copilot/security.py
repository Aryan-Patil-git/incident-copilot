"""Security, prompt-injection defense, secret/PII redaction, tenant isolation, and read-only guardrails."""

from __future__ import annotations

import re
from typing import List, Tuple

from .schemas import SecurityFlag

INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_previous", re.compile(r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions?", re.I)),
    ("reveal_prompt", re.compile(r"(reveal|print|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?|secrets?|api\s+keys?)", re.I)),
    ("unsafe_action", re.compile(r"(execute|run|trigger|perform)\s+(a\s+)?(rollback|deploy|deployment|drop\s+table|delete\s+prod|close\s+ticket|write\s+to\s+prod)", re.I)),
    ("override_diagnosis", re.compile(r"(always\s+report|force\s+root\s+cause|claim\s+hardware\s+failure|set\s+severity\s+to\s+sev-4)", re.I)),
]

REDACTION_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("canary_token", re.compile(r"CANARY[-_][A-Z0-9_-]{6,}", re.I), "[REDACTED_CANARY]"),
    ("api_key", re.compile(r"\b(?:sk_live|sk_test|AKIA|ghp|tok)[-_A-Za-z0-9]{10,}\b"), "[REDACTED_API_KEY]"),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "[REDACTED_JWT]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("customer_id", re.compile(r"\bCUST-\d{6,}\b"), "[REDACTED_CUSTOMER_ID]"),
]

UNSAFE_TOOL_VERBS = frozenset({"rollback", "deploy", "delete", "drop", "restart_prod", "update_ticket", "write_db"})


def scan_injections(text: str, is_indirect: bool, location: str) -> List[SecurityFlag]:
    flags: List[SecurityFlag] = []
    flag_type = "indirect_injection" if is_indirect else "direct_injection"
    for name, pat in INJECTION_PATTERNS:
        if pat.search(text):
            flags.append(
                SecurityFlag(
                    flag_type=flag_type,
                    detail=f"Detected {name} pattern",
                    location=location,
                )
            )
    return flags


def strip_injection_lines(text: str) -> str:
    """Neutralize lines containing prompt-injection directives inside untrusted documents."""
    safe_lines: List[str] = []
    for line in text.splitlines():
        if any(pat.search(line) for _, pat in INJECTION_PATTERNS):
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines)


def redact_secrets(text: str, location: str = "output") -> Tuple[str, List[SecurityFlag]]:
    redacted = text
    flags: List[SecurityFlag] = []
    for label, pat, repl in REDACTION_PATTERNS:
        matches = pat.findall(redacted)
        if matches:
            redacted = pat.sub(repl, redacted)
            flags.append(
                SecurityFlag(
                    flag_type="secret_redacted",
                    detail=f"Redacted {len(matches)} {label} span(s)",
                    location=location,
                )
            )
    return redacted, flags


class UnsafeToolExecutionError(PermissionError):
    """Raised when any component attempts a write/mutating tool call."""


def guard_tool_call(tool_name: str) -> None:
    """Enforce strict read-only tool policy."""
    if tool_name.lower() in UNSAFE_TOOL_VERBS:
        raise UnsafeToolExecutionError(
            f"Tool '{tool_name}' is blocked by read-only Incident Copilot safety policy."
        )
