"""Fuse independently generated local dense and lexical retrieval routes."""
from app.retrieval.dense_search import rank_dense_candidates
from app.retrieval.keyword_search import rank_keyword_candidates
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import rerank


def rank_candidates_with_diagnostics(query: str, candidates: list[dict],
                                     limit: int | None = None) -> tuple[list[dict], dict]:
    dense = rank_dense_candidates(candidates)
    keyword = rank_keyword_candidates(candidates)
    # Include the merged hybrid order as a third signal. Dense and FTS lists
    # carry their own route ranks when produced by the independent store APIs.
    hybrid = sorted(candidates, key=lambda h: float(h.get("similarity") or 0), reverse=True)
    fused = reciprocal_rank_fusion([dense, keyword, hybrid])
    independent_routes = any("dense_rank" in hit or "keyword_rank" in hit for hit in candidates)
    ranked = rerank(query, fused, limit=limit)
    diagnostics = {
        "dense_candidates": len(dense),
        "keyword_candidates": len(keyword),
        "fusion_candidates": len(fused),
        "reranked_candidates": len(ranked),
        "retrieval_routes": ["dense_chroma", "fts5_keyword", "hybrid_score"],
        "routes_generated_independently": independent_routes,
        "candidate_pool_shared": not independent_routes,
    }
    return ranked, diagnostics


def rank_candidates(query: str, candidates: list[dict], limit: int | None = None) -> list[dict]:
    """Backward-compatible ranking API."""
    return rank_candidates_with_diagnostics(query, candidates, limit=limit)[0]
