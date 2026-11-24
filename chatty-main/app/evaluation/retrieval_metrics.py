"""Retrieval metrics for labeled query-to-evidence datasets.

Implements PRD §8.2 and Tech Plan §15.3:
- Recall@K
- Precision@K
- MRR / Mean Reciprocal Rank
- nDCG@K (Discounted Cumulative Gain with graded or binary relevance)
- Hit Rate@K
"""
from __future__ import annotations

import math
from typing import Sequence
from app.rag.evaluation import recall_at_k, reciprocal_rank


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    items = retrieved_ids[:max(0, k)]
    return len(set(items) & relevant_ids) / len(items) if items else 0.0


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    return float(bool(set(retrieved_ids[:max(0, k)]) & relevant_ids))


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    graded_relevance: dict[str, float] | set[str] | Sequence[str],
    k: int
) -> float:
    """Normalized Discounted Cumulative Gain at rank K.
    
    Supports graded relevance dict {id: score} or binary relevance set/sequence {id, ...}.
    """
    if k <= 0 or not retrieved_ids or not graded_relevance:
        return 0.0

    if isinstance(graded_relevance, (set, list, tuple)):
        rel_map = {item_id: 1.0 for item_id in graded_relevance}
    else:
        rel_map = graded_relevance

    items = retrieved_ids[:k]
    dcg = 0.0
    for rank, item_id in enumerate(items, start=1):
        rel = float(rel_map.get(item_id, 0.0))
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        if rel > 0:
            idcg += (2.0 ** rel - 1.0) / math.log2(rank + 1.0)

    return (dcg / idcg) if idcg > 0.0 else 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Mean Reciprocal Rank over a sequence of per-query reciprocal rank scores."""
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


__all__ = [
    "recall_at_k",
    "reciprocal_rank",
    "precision_at_k",
    "hit_rate_at_k",
    "ndcg_at_k",
    "mean_reciprocal_rank",
]
