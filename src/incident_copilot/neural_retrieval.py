"""Optional SentenceTransformers neural bi-encoder + CrossEncoder reranker backend."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple
import numpy as np


class NeuralIncidentRetrieverBackend:
    """Bi-encoder + CrossEncoder reranker when ENABLE_NEURAL_RETRIEVAL=1 and sentence-transformers is installed."""

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        reranker_model: Optional[str] = None,
    ) -> None:
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.reranker_model = reranker_model or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        self._embedder = None
        self._reranker = None
        self.available = False
        if os.getenv("ENABLE_NEURAL_RETRIEVAL", "0") == "1":
            try:
                from sentence_transformers import CrossEncoder, SentenceTransformer

                self._embedder = SentenceTransformer(self.embedding_model)
                self._reranker = CrossEncoder(self.reranker_model)
                self.available = True
            except Exception:
                self.available = False

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self.available or self._embedder is None:
            raise RuntimeError("Neural embedding backend is not enabled.")
        return np.asarray(self._embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)

    def rerank_scores(self, query: str, passages: List[str]) -> List[float]:
        if not self.available or self._reranker is None:
            raise RuntimeError("CrossEncoder reranker is not enabled.")
        pairs: List[Tuple[str, str]] = [(query, p) for p in passages]
        return [float(s) for s in self._reranker.predict(pairs)]
