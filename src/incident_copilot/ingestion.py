"""Document normalization and chunking strategies (fixed, markdown-section, log-stacktrace)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List, Literal

from .schemas import DocumentChunk, IncidentDocument

ChunkStrategy = Literal["fixed", "markdown_section", "log_stacktrace", "auto"]


def normalize_source(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def load_document(
    path: str | Path,
    document_id: str,
    incident_id: str,
    doc_type: Literal["log", "runbook", "postmortem", "pr_diff"],
    service: str,
    tenant_id: str = "default",
    max_bytes: int = 5 * 1024 * 1024,
) -> IncidentDocument:
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) == 0:
        raise ValueError(f"Empty document: {p}")
    if len(raw) > max_bytes:
        raise ValueError(f"Document exceeds max size ({max_bytes} bytes): {p}")
    content = normalize_source(raw.decode("utf-8", errors="replace"))
    return IncidentDocument(
        document_id=document_id,
        incident_id=incident_id,
        tenant_id=tenant_id,
        doc_type=doc_type,
        service=service,
        content=content,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def chunk_fixed(doc: IncidentDocument, chunk_size: int = 320, overlap: int = 40) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    text = doc.content
    step = max(chunk_size - overlap, 1)
    idx = 0
    for start in range(0, len(text), step):
        end = min(start + chunk_size, len(text))
        piece = text[start:end]
        if not piece.strip():
            continue
        idx += 1
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.document_id}-C{idx:03d}",
                document_id=doc.document_id,
                incident_id=doc.incident_id,
                tenant_id=doc.tenant_id,
                doc_type=doc.doc_type,
                service=doc.service,
                text=piece,
                start_offset=start,
                end_offset=end,
            )
        )
        if end >= len(text):
            break
    return chunks


def chunk_markdown_sections(doc: IncidentDocument) -> List[DocumentChunk]:
    text = doc.content
    headers = list(re.finditer(r"^#{1,4}\s+.+$", text, re.M))
    if not headers:
        return chunk_fixed(doc)
    chunks: List[DocumentChunk] = []
    for i, m in enumerate(headers):
        start = m.start()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        while end > start and text[end - 1].isspace():
            end -= 1
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.document_id}-S{i+1:03d}",
                document_id=doc.document_id,
                incident_id=doc.incident_id,
                tenant_id=doc.tenant_id,
                doc_type=doc.doc_type,
                service=doc.service,
                text=text[start:end],
                start_offset=start,
                end_offset=end,
            )
        )
    return chunks


def chunk_log_blocks(doc: IncidentDocument) -> List[DocumentChunk]:
    """Group consecutive log/diff lines into coherent blocks preserving exact character offsets."""
    text = doc.content
    blocks = list(re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text))
    chunks: List[DocumentChunk] = []
    for i, m in enumerate(blocks, start=1):
        start, end = m.start(), m.end()
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.document_id}-L{i:03d}",
                document_id=doc.document_id,
                incident_id=doc.incident_id,
                tenant_id=doc.tenant_id,
                doc_type=doc.doc_type,
                service=doc.service,
                text=text[start:end],
                start_offset=start,
                end_offset=end,
            )
        )
    return chunks


def chunk_document(doc: IncidentDocument, strategy: ChunkStrategy = "auto") -> List[DocumentChunk]:
    if strategy == "fixed":
        return chunk_fixed(doc)
    if strategy == "markdown_section":
        return chunk_markdown_sections(doc)
    if strategy == "log_stacktrace":
        return chunk_log_blocks(doc)
    # auto
    if doc.doc_type in ("runbook", "postmortem"):
        return chunk_markdown_sections(doc)
    return chunk_log_blocks(doc)
