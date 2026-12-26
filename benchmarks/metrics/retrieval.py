"""Retrieval metrics: Recall@k, Precision@k, MRR, nDCG@k, evidence coverage."""

from __future__ import annotations

import math
from typing import Dict, List, Set


def recall_at_k(retrieved_doc_ids: List[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 1.0
    top_k = set(retrieved_doc_ids[:k])
    return round(len(top_k & relevant_doc_ids) / len(relevant_doc_ids), 4)


def precision_at_k(retrieved_doc_ids: List[str], relevant_doc_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for d in top_k if d in relevant_doc_ids)
    return round(hits / k, 4)


def reciprocal_rank(retrieved_doc_ids: List[str], relevant_doc_ids: Set[str]) -> float:
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(retrieved_doc_ids: List[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 1.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        rel = 1.0 if doc_id in relevant_doc_ids else 0.0
        dcg += rel / math.log2(idx + 1)
    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def aggregate_retrieval_metrics(case_records: List[Dict[str, object]]) -> Dict[str, float]:
    if not case_records:
        return {
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "precision_at_3": 0.0,
            "mrr": 0.0,
            "ndcg_at_5": 0.0,
        }
    n = len(case_records)
    return {
        "recall_at_1": round(sum(recall_at_k(r["retrieved"], r["relevant"], 1) for r in case_records) / n, 4),
        "recall_at_3": round(sum(recall_at_k(r["retrieved"], r["relevant"], 3) for r in case_records) / n, 4),
        "recall_at_5": round(sum(recall_at_k(r["retrieved"], r["relevant"], 5) for r in case_records) / n, 4),
        "precision_at_3": round(sum(precision_at_k(r["retrieved"], r["relevant"], 3) for r in case_records) / n, 4),
        "mrr": round(sum(reciprocal_rank(r["retrieved"], r["relevant"]) for r in case_records) / n, 4),
        "ndcg_at_5": round(sum(ndcg_at_k(r["retrieved"], r["relevant"], 5) for r in case_records) / n, 4),
    }
