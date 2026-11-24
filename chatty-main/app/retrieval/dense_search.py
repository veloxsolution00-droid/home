"""Independent dense candidate retrieval and dense-route ranking."""
from app.retrieval.store import search_dense as _search_dense


def rank_dense_candidates(candidates: list[dict]) -> list[dict]:
    has_route_ranks = any("dense_rank" in hit or "keyword_rank" in hit for hit in candidates)
    hits = [dict(h) for h in candidates if (
        h.get("dense_rank") is not None if has_route_ranks else h.get("semantic_similarity") is not None
    )]
    hits.sort(key=lambda h: (h.get("dense_rank") is None, h.get("dense_rank") or 0,
                             -float(h.get("semantic_similarity") or 0)))
    return hits


def search_dense(query: str, owner_id: str = "local", limit: int | None = None) -> list[dict]:
    hits = rank_dense_candidates(_search_dense(query, owner_id=owner_id, limit=limit))
    return hits
