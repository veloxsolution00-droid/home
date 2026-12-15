import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.e2e_diagnostic_framework.metrics import (
    classify_primary_failure,
    doc_ranks_from_hits,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def _hit(fn: str) -> dict:
    return {"metadata": {"filename": fn}}


def test_retrieval_metrics_calculations():
    hits = [_hit("a.pdf"), _hit("b.pdf"), _hit("a.pdf"), _hit("c.pdf")]
    ranks = doc_ranks_from_hits(hits, ["b.pdf"])
    assert ranks == [2]
    assert recall_at_k(ranks, 1) == 0.0
    assert recall_at_k(ranks, 5) == 1.0
    assert mrr(ranks) == 0.5
    assert precision_at_k(hits, ["b.pdf"], 3) == round(1 / 3, 4)
    assert ndcg_at_k(hits, ["b.pdf"], 5) == round(1.0 / 1.584962500721156, 4)


def test_primary_failure_classification():
    assert classify_primary_failure("insufficient_evidence", [], [], [], "insufficient_evidence", True, False) == "none"
    assert classify_primary_failure("insufficient_evidence", [], [], [], "success", False, True) == "abstention_failure"
    assert classify_primary_failure("answered", [], [], ["a.pdf"], "insufficient_evidence", True, False) == "retrieval_failure"
    assert classify_primary_failure("answered", [1], ["b.pdf"], ["a.pdf"], "success", False, True) == "evidence_selection_failure"
    assert classify_primary_failure("answered", [1], ["a.pdf"], ["a.pdf"], "success", False, False) == "citation_failure"
    assert classify_primary_failure("answered", [1], ["a.pdf"], ["a.pdf"], "success", False, True) == "none"
