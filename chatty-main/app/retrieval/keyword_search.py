"""Independent SQLite FTS5 candidate retrieval and keyword-route ranking."""
from app.retrieval.store import search_keyword as _search_keyword


def rank_keyword_candidates(candidates: list[dict]) -> list[dict]:
    has_route_ranks = any("dense_rank" in hit or "keyword_rank" in hit for hit in candidates)
    hits = [dict(h) for h in candidates if (
        h.get("keyword_rank") is not None if has_route_ranks else h.get("lexical_similarity") is not None
    )]
    hits.sort(key=lambda h: (h.get("keyword_rank") is None, h.get("keyword_rank") or 0,
                             -float(h.get("lexical_similarity") or 0)))
    return hits


def search_keyword(query: str, owner_id: str = "local", limit: int | None = None) -> list[dict]:
    hits = rank_keyword_candidates(_search_keyword(query, owner_id=owner_id, limit=limit))
    return hits
