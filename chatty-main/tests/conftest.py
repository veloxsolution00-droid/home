"""Shared test fixtures.

Reranking is a mandatory pipeline stage backed by a local BGE cross-encoder
(``sentence-transformers`` + a vendored model). That model is not installed in
this environment, so the suite stubs the single cross-encoder seam
(``app.retrieval.reranker._bge_pair_scores``) with a deterministic stand-in that
reproduces the deterministic cue ordering. Real BGE behaviour must be validated
on a machine that has the model available.
"""
import pytest


@pytest.fixture(autouse=True)
def _stub_bge_reranker(monkeypatch):
    import app.retrieval.reranker as reranker

    def _stub(query, ranked):
        return [
            max(0.0, min(1.0, float(hit.get("_rerank_base") or 0.0) / reranker._DETERMINISTIC_MAX))
            for hit in ranked
        ]

    monkeypatch.setattr(reranker, "_bge_pair_scores", _stub)
    yield
