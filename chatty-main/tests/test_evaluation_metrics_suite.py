"""Unit tests for retrieval and answer deterministic metrics suite."""
import pytest
from app.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    ndcg_at_k,
    mean_reciprocal_rank,
)
from app.evaluation.answer_metrics import (
    answer_coverage,
    citation_validity,
    abstention_accuracy,
    exact_numerical_accuracy,
    citation_precision_and_coverage,
    unsupported_claim_rate,
)


def test_ndcg_at_k_perfect_ranking():
    retrieved = ["doc1", "doc2", "doc3"]
    relevance = {"doc1": 3.0, "doc2": 2.0, "doc3": 1.0}
    score = ndcg_at_k(retrieved, relevance, k=3)
    assert score == pytest.approx(1.0, abs=1e-4)


def test_ndcg_at_k_suboptimal_ranking():
    retrieved = ["doc3", "doc2", "doc1"]
    relevance = {"doc1": 3.0, "doc2": 2.0, "doc3": 1.0}
    score = ndcg_at_k(retrieved, relevance, k=3)
    assert 0.0 < score < 1.0


def test_ndcg_at_k_binary_relevance():
    retrieved = ["doc1", "doc2", "doc3"]
    relevant = {"doc1", "doc3"}
    score = ndcg_at_k(retrieved, relevant, k=3)
    assert 0.0 < score <= 1.0


def test_mean_reciprocal_rank():
    ranks = [1.0, 0.5, 0.25, 0.0]
    assert mean_reciprocal_rank(ranks) == 0.4375
    assert mean_reciprocal_rank([]) == 0.0


def test_exact_numerical_accuracy_matching_and_tolerance():
    gt = [100.0, 250.5, 42.0]
    pred = [100.00001, 250.5, 999.0]
    acc = exact_numerical_accuracy(pred, gt, tolerance=1e-4)
    # 2 out of 3 matched
    assert acc == pytest.approx(2.0 / 3.0, abs=1e-4)


def test_exact_numerical_accuracy_empty():
    assert exact_numerical_accuracy([], [10.0]) == 0.0
    assert exact_numerical_accuracy([], []) == 1.0


def test_citation_precision_and_coverage():
    cited = ["c1", "c2", "c3"]
    gold = {"c1", "c2", "c4"}
    res = citation_precision_and_coverage(cited, gold)
    assert res["precision"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert res["coverage"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert res["f1"] == pytest.approx(2.0 / 3.0, abs=1e-4)


def test_unsupported_claim_rate():
    claims = [
        {"claim_id": "c1", "status": "supported"},
        {"claim_id": "c2", "status": "unsupported"},
        {"claim_id": "c3", "status": "supported"},
        {"claim_id": "c4", "status": "unsupported"},
    ]
    rate = unsupported_claim_rate(claims)
    assert rate == 0.5
    assert unsupported_claim_rate([]) == 0.0
