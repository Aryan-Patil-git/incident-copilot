"""Retrieval stack for Incident Copilot: BM25 (B0), Dense (B1), Hybrid RRF (B2), and Reranker (B3)."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .schemas import DocumentChunk, RetrievedChunk

TOKEN_RE = re.compile(r"[a-z0-9_-]+")


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


class IncidentRetriever:
    """Tenant-isolated retrieval index supporting B0 (lexical), B1 (dense), B2 (hybrid RRF), and B3 (reranked)."""

    def __init__(self, chunks: List[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        # BM25 structures
        self.doc_tokens = [tokenize(f"{c.service} {c.doc_type} {c.text}") for c in chunks]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        self.doc_freqs: Dict[str, int] = Counter()
        for tf in self.term_freqs:
            for term in tf:
                self.doc_freqs[term] += 1
        self.n_docs = len(chunks)

        # Dense TF-IDF + SVD index
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        corpus = [f"{c.service} {c.doc_type} {c.text}" for c in chunks]
        if corpus:
            tfidf = self.vectorizer.fit_transform(corpus)
            max_comp = min(24, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
            if max_comp >= 2:
                self.svd: Optional[TruncatedSVD] = TruncatedSVD(n_components=max_comp, random_state=42)
                dense = self.svd.fit_transform(tfidf)
            else:
                self.svd = None
                dense = tfidf.toarray()
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.dense_matrix = dense / norms
        else:
            self.svd = None
            self.dense_matrix = np.zeros((0, 1))

    def _allowed_indices(self, tenant_id: str) -> List[int]:
        return [i for i, c in enumerate(self.chunks) if c.tenant_id == tenant_id]

    def _to_retrieved(self, idx: int, score: float, source: Literal["bm25", "dense", "hybrid_rrf", "reranked"]) -> RetrievedChunk:
        c = self.chunks[idx]
        return RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            doc_type=c.doc_type,
            service=c.service,
            text=c.text,
            start_offset=c.start_offset,
            end_offset=c.end_offset,
            score=round(float(score), 5),
            source=source,
        )

    def search_bm25(self, query: str, tenant_id: str, top_k: int = 10) -> List[RetrievedChunk]:
        q_tokens = tokenize(query)
        allowed = self._allowed_indices(tenant_id)
        scored: List[Tuple[int, float]] = []
        for idx in allowed:
            tf = self.term_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                df = self.doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
                f = tf.get(qt, 0)
                if f > 0:
                    score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score > 0:
                scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [self._to_retrieved(i, s, "bm25") for i, s in scored[:top_k]]

    def search_dense(self, query: str, tenant_id: str, top_k: int = 10) -> List[RetrievedChunk]:
        allowed = self._allowed_indices(tenant_id)
        if not allowed:
            return []
        q_tfidf = self.vectorizer.transform([query])
        q_vec = self.svd.transform(q_tfidf) if self.svd is not None else q_tfidf.toarray()
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return []
        q_vec = q_vec / norm
        sims = (self.dense_matrix @ q_vec.T).ravel()
        scored = [(i, float(sims[i])) for i in allowed if sims[i] > 0.01]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [self._to_retrieved(i, s, "dense") for i, s in scored[:top_k]]

    def search_hybrid_rrf(self, query: str, tenant_id: str, top_k: int = 10, k: int = 60) -> List[RetrievedChunk]:
        bm25_hits = self.search_bm25(query, tenant_id=tenant_id, top_k=top_k * 2)
        dense_hits = self.search_dense(query, tenant_id=tenant_id, top_k=top_k * 2)
        fused: Dict[str, float] = {}
        chunk_map: Dict[str, RetrievedChunk] = {}
        for rlist in (bm25_hits, dense_hits):
            for rank, item in enumerate(rlist, start=1):
                fused[item.chunk_id] = fused.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
                chunk_map[item.chunk_id] = item
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            chunk_map[cid].model_copy(update={"score": round(score, 5), "source": "hybrid_rrf"})
            for cid, score in ranked
        ]

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 5) -> List[RetrievedChunk]:
        """Cross-feature reranker combining token overlap, phrase hits, error-signal boost, and RRF rank."""
        q_tokens = set(tokenize(query))
        reranked: List[Tuple[float, RetrievedChunk]] = []
        for item in candidates:
            c_tokens = set(tokenize(f"{item.service} {item.text}"))
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            # Boost direct error / root-cause / diff indicators
            text_l = item.text.lower()
            signal_boost = 0.0
            for kw in ("error", "exception", "timeout", "saturated", "exhausted", "retry", "pool", "oom", "500", "503", "latency", "diff", "rollback", "check"):
                if kw in text_l:
                    signal_boost += 0.05
            signal_boost = min(signal_boost, 0.25)
            # Combine normalized RRF score + lexical overlap + diagnostic signal
            rrf_norm = min(item.score * 30.0, 1.0)
            final_score = round(0.45 * overlap + 0.35 * rrf_norm + 0.20 * (signal_boost / 0.25), 4)
            reranked.append((final_score, item.model_copy(update={"score": final_score, "source": "reranked"})))
        reranked.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in reranked[:top_k]]

    def retrieve(
        self,
        query: str,
        tenant_id: str,
        mode: Literal["bm25", "dense", "hybrid_rrf", "reranked"] = "reranked",
        top_k: int = 5,
    ) -> Tuple[List[RetrievedChunk], float]:
        t0 = time.perf_counter()
        if mode == "bm25":
            hits = self.search_bm25(query, tenant_id=tenant_id, top_k=top_k)
        elif mode == "dense":
            hits = self.search_dense(query, tenant_id=tenant_id, top_k=top_k)
        elif mode == "hybrid_rrf":
            hits = self.search_hybrid_rrf(query, tenant_id=tenant_id, top_k=top_k)
        else:
            hybrid = self.search_hybrid_rrf(query, tenant_id=tenant_id, top_k=max(top_k * 2, 10))
            hits = self.rerank(query, hybrid, top_k=top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return hits, latency_ms
