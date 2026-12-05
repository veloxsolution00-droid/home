"""Rank-based fusion that combines independent retrieval routes safely."""
from __future__ import annotations


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[dict]:
    """Fuse ranked result lists with reciprocal rank fusion.

    ``weights`` optionally scales each route's contribution. It defaults to equal
    weighting so every existing caller keeps identical behavior. Weighted RRF lets
    a route with a stronger precision profile (for example FTS5 on exact numeric
    or entity questions) contribute more than a noisy route without discarding the
    other route's candidates.
    """
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must match the number of result lists")
    fused: dict[str, dict] = {}
    for weight, results in zip(weights, result_lists):
        route_weight = max(0.0, float(weight or 0.0))
        if route_weight == 0.0:
            continue
        for rank, hit in enumerate(results, 1):
            key = str(hit.get("id") or ((hit.get("metadata") or {}).get("document_id"), hit.get("text")))
            if key not in fused:
                fused[key] = {**hit, "fusion_score": 0.0, "fusion_ranks": []}
            fused[key]["fusion_score"] += route_weight / (max(1, k) + rank)
            fused[key]["fusion_ranks"].append(rank)
            # Keep strongest component scores when duplicate chunk routes differ.
            for score_key in ("similarity", "semantic_similarity", "lexical_similarity"):
                if hit.get(score_key) is not None:
                    old = fused[key].get(score_key)
                    fused[key][score_key] = max(float(old or 0), float(hit[score_key]))
    return sorted(fused.values(), key=lambda h: h["fusion_score"], reverse=True)
