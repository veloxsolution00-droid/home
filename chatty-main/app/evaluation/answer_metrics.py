"""Metrics for answer coverage, abstention, citations, claims and numerical correctness.

Implements PRD §8.3 and Tech Plan §15.5:
- Answer coverage / requirement completion
- Citation validity, precision, coverage (recall), and F1
- Abstention accuracy / precision
- Exact numerical accuracy within tolerance
- Unsupported claim rate
"""
from __future__ import annotations

from typing import Sequence, Any


def answer_coverage(expected_requirements: int, answered_requirements: int) -> float:
    if expected_requirements <= 0:
        return 1.0
    return max(0, min(expected_requirements, answered_requirements)) / expected_requirements


def citation_validity(valid_answers: int, answers_with_citations: int) -> float:
    if answers_with_citations <= 0:
        return 1.0 if valid_answers == 0 else 0.0
    return max(0, min(valid_answers, answers_with_citations)) / answers_with_citations


def abstention_accuracy(correct_abstentions: int, unanswerable_cases: int) -> float:
    if unanswerable_cases <= 0:
        return 1.0
    return max(0, min(correct_abstentions, unanswerable_cases)) / unanswerable_cases


def exact_numerical_accuracy(
    predicted_numbers: Sequence[float | int],
    ground_truth_numbers: Sequence[float | int],
    tolerance: float = 1e-4,
) -> float:
    """Measure exact numerical accuracy against ground truth values.
    
    Returns fraction of ground truth numbers matched within tolerance.
    """
    if not ground_truth_numbers:
        return 1.0 if not predicted_numbers else 0.0
    if not predicted_numbers:
        return 0.0

    matched = 0
    unmatched_predicted = list(predicted_numbers)
    for gt in ground_truth_numbers:
        gt_val = float(gt)
        found = False
        for i, pred in enumerate(unmatched_predicted):
            if abs(float(pred) - gt_val) <= tolerance:
                matched += 1
                unmatched_predicted.pop(i)
                found = True
                break

    return matched / len(ground_truth_numbers)


def citation_precision_and_coverage(
    cited_sources: Sequence[str],
    ground_truth_sources: set[str],
) -> dict[str, float]:
    """Calculate precision, coverage (recall), and F1 score for citations against gold sources."""
    if not cited_sources and not ground_truth_sources:
        return {"precision": 1.0, "coverage": 1.0, "f1": 1.0}
    if not cited_sources or not ground_truth_sources:
        return {"precision": 0.0, "coverage": 0.0, "f1": 0.0}

    cited_set = set(cited_sources)
    true_positives = len(cited_set & ground_truth_sources)
    precision = true_positives / len(cited_set)
    coverage = true_positives / len(ground_truth_sources)
    f1 = (2 * precision * coverage) / (precision + coverage) if (precision + coverage) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "coverage": round(coverage, 4),
        "f1": round(f1, 4),
    }


def unsupported_claim_rate(claims: Sequence[dict[str, Any]]) -> float:
    """Calculate the fraction of generated claims that are unsupported or invalid."""
    if not claims:
        return 0.0
    unsupported = sum(1 for c in claims if c.get("status") != "supported")
    return round(unsupported / len(claims), 4)


__all__ = [
    "answer_coverage",
    "citation_validity",
    "abstention_accuracy",
    "exact_numerical_accuracy",
    "citation_precision_and_coverage",
    "unsupported_claim_rate",
]
