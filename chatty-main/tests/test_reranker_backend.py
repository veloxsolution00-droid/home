"""Coverage for the mandatory BGE reranker: single cross-encoder seam, blending, hard dependency."""
import builtins

import pytest

import app.retrieval.reranker as reranker
from app.core.config import settings


def _chunk(text, chunk_id="c1", similarity=0.6):
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {"document_id": "d1", "filename": "book.pdf", "source_location": "Page 3"},
        "similarity": similarity,
        "semantic_similarity": similarity,
        "lexical_similarity": 0.5,
    }


@pytest.fixture(autouse=True)
def _reset_encoder(monkeypatch):
    monkeypatch.setattr(reranker, "_bge_encoder", None)


def test_reranking_always_runs_the_cross_encoder(monkeypatch):
    calls = []
    monkeypatch.setattr(
        reranker, "_bge_pair_scores",
        lambda query, ranked: (calls.append(query) or [0.5 for _ in ranked]),
    )
    ranked = reranker.rerank("what is the total revenue", [_chunk("The total revenue is 100.")])
    assert calls == ["what is the total revenue"]
    assert ranked[0]["bge_score"] == 0.5


def test_cross_encoder_scores_change_the_order(monkeypatch):
    monkeypatch.setattr(settings, "reranker_bge_weight", 1.0)
    monkeypatch.setattr(
        reranker, "_bge_pair_scores",
        lambda query, ranked: [0.05 if "money" in h["text"] else 0.95 for h in ranked],
    )
    ranked = reranker.rerank("what is the total revenue", [
        _chunk("Nothing about money here.", chunk_id="no"),
        _chunk("The total revenue is 100.", chunk_id="yes"),
    ])
    assert ranked[0]["id"] == "yes"
    assert ranked[0]["bge_score"] > ranked[1]["bge_score"]


def test_cue_fields_are_preserved_for_downstream(monkeypatch):
    ranked = reranker.rerank("list the members of the club",
                             [_chunk("The club members are Alice, Bob and Carol.")])
    assert "query_term_coverage" in ranked[0]
    assert "list_answer_cue" in ranked[0]
    assert "rerank_score" in ranked[0]
    assert "bge_score" in ranked[0]


def test_missing_dependency_raises(monkeypatch):
    real_import = builtins.__import__

    def _fail(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail)
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        reranker._load_bge()


def test_score_count_mismatch_raises(monkeypatch):
    monkeypatch.setattr(reranker, "_bge_pair_scores", lambda query, ranked: [0.5])
    with pytest.raises(RuntimeError, match="scores for"):
        reranker.rerank("q", [_chunk("a"), _chunk("b", chunk_id="c2")])
