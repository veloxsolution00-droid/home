"""Regression tests for route-weighted RRF and rerank window compression."""
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import _rerank_window


def _hit(hit_id, **extra):
    return {"id": hit_id, "text": f"text for {hit_id}", "metadata": {"document_id": "d1"}, **extra}


def test_equal_weight_rrf_matches_default_behavior():
    dense = [_hit("d1"), _hit("shared"), _hit("d2")]
    lexical = [_hit("shared"), _hit("l1"), _hit("l2")]
    default = reciprocal_rank_fusion([dense, lexical])
    equal = reciprocal_rank_fusion([dense, lexical], weights=[1.0, 1.0])
    assert [h["id"] for h in default] == [h["id"] for h in equal]
    assert default[0]["id"] == "shared"


def test_weighted_rrf_favors_the_stronger_route():
    # Each route has a unique top hit; the alphabetical ids make the assertion
    # independent of insertion order.
    dense = [_hit("dense_only")]
    lexical = [_hit("lexical_only")]
    fused = reciprocal_rank_fusion([dense, lexical], weights=[0.5, 1.5])
    assert fused[0]["id"] == "lexical_only"
    flipped = reciprocal_rank_fusion([dense, lexical], weights=[1.5, 0.5])
    assert flipped[0]["id"] == "dense_only"


def test_zero_weight_route_contributes_no_candidates():
    dense = [_hit("dense_only")]
    lexical = [_hit("lexical_only")]
    fused = reciprocal_rank_fusion([dense, lexical], weights=[0.0, 1.0])
    assert [h["id"] for h in fused] == ["lexical_only"]


def test_rerank_window_keeps_trailing_answer_for_long_chunk():
    filler = "Unrelated background sentence about governance. " * 40
    query = "Who is listed as the chief technology officer?"
    text = filler + "The executive officers table lists the chief technology officer."
    window = _rerank_window(query, text, max_chars=400)
    assert len(window) <= 400
    assert "chief technology officer" in window.lower()


def test_rerank_window_is_noop_when_chunk_fits():
    text = "Short chunk that already fits the window."
    assert _rerank_window("short chunk", text, max_chars=400) == text


def _route_hits(count: int) -> list[dict]:
    """Candidates carrying both route ranks so promotion is exercised."""
    hits = []
    for i in range(count):
        hits.append({
            "id": f"c{i}",
            "text": f"passage {i} about the reported metric",
            "similarity": 0.8 - i * 0.01,
            "semantic_similarity": 0.8 - i * 0.01,
            "lexical_similarity": 0.5,
            "dense_rank": i + 1,
            "keyword_rank": count - i,
            "metadata": {"document_id": "docA", "filename": "a.pdf"},
        })
    return hits


def test_max_bge_pairs_caps_cross_encoder_work(monkeypatch):
    from app.core.config import settings
    from app.retrieval import reranker as rr

    scored = []
    monkeypatch.setattr(rr, "_apply_bge", lambda query, items: scored.extend(items))
    monkeypatch.setattr(settings, "reranker_max_bge_pairs", 6)

    hits = _route_hits(30)
    ranked = rr.rerank("What is the reported metric?", hits)

    assert len(scored) <= 6, f"expected <=6 BGE pairs, got {len(scored)}"
    # Bounding the cross-encoder must not drop any candidate from the result.
    assert {h["id"] for h in ranked} == {h["id"] for h in hits}
    assert len(ranked) == len(hits)


def test_max_bge_pairs_zero_keeps_unbounded_default(monkeypatch):
    from app.core.config import settings
    from app.retrieval import reranker as rr

    scored = []
    monkeypatch.setattr(rr, "_apply_bge", lambda query, items: scored.extend(items))
    monkeypatch.setattr(settings, "reranker_max_bge_pairs", 0)

    hits = _route_hits(30)
    rr.rerank("What is the reported metric?", hits)

    # Pool + route promotion is intentionally larger than the capped case.
    assert len(scored) > 6
