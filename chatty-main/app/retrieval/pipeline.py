"""Fuse independently generated local dense and lexical retrieval routes."""
import time
from app.core.config import settings
from app.retrieval.dense_search import rank_dense_candidates
from app.retrieval.keyword_search import rank_keyword_candidates
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import rerank


def rank_candidates_with_diagnostics(
    query: str,
    candidates: list[dict],
    limit: int | None = None,
    pool_limit: int | None = None,
) -> tuple[list[dict], dict]:
    dense = rank_dense_candidates(candidates)
    keyword = rank_keyword_candidates(candidates)
    # Include the merged hybrid order as a third signal. Dense and FTS lists
    # carry their own route ranks when produced by the independent store APIs.
    hybrid = sorted(candidates, key=lambda h: float(h.get("similarity") or 0), reverse=True)
    weights = [
        float(getattr(settings, "rrf_dense_weight", 1.0) or 0.0),
        float(getattr(settings, "rrf_lexical_weight", 1.0) or 0.0),
        float(getattr(settings, "rrf_hybrid_weight", 1.0) or 0.0),
    ]
    t_fuse0 = time.perf_counter()
    fused = reciprocal_rank_fusion([dense, keyword, hybrid], weights=weights)
    fusion_seconds = time.perf_counter() - t_fuse0
    independent_routes = any("dense_rank" in hit or "keyword_rank" in hit for hit in candidates)
    t_rerank0 = time.perf_counter()
    # Cap cross-encoder reranking to top hybrid-fused candidates so CPU reranking
    # stays fast without dropping top-K recall (or tighter cap for narrow single-doc factual lookups).
    default_pool = 28 if pool_limit is None else max(6, int(pool_limit))
    pool_cap = max(default_pool, int(limit or 0))
    rerank_pool = fused[:pool_cap] if len(fused) > pool_cap else fused
    ranked = rerank(query, rerank_pool, limit=limit)
    reranking_seconds = time.perf_counter() - t_rerank0
    diagnostics = {
        "dense_candidates": len(dense),
        "keyword_candidates": len(keyword),
        "fusion_candidates": len(fused),
        "reranked_candidates": len(ranked),
        "fusion_seconds": round(fusion_seconds, 6),
        "reranking_seconds": round(reranking_seconds, 6),
        "retrieval_routes": ["dense_chroma", "fts5_keyword", "hybrid_score"],
        "routes_generated_independently": independent_routes,
        "candidate_pool_shared": not independent_routes,
    }
    return ranked, diagnostics


def rank_candidates(query: str, candidates: list[dict], limit: int | None = None) -> list[dict]:
    """Backward-compatible ranking API."""
    return rank_candidates_with_diagnostics(query, candidates, limit=limit)[0]
