"""20-category question taxonomy and multi-label benchmark coverage reporting."""
from __future__ import annotations

import re
from typing import Any

QUESTION_CATEGORIES: tuple[str, ...] = (
    "simple_factual",
    "definition_and_terminology",
    "direct_lookup",
    "full_document_summarization",
    "section_based_summarization",
    "list_extraction",
    "technical_explanation",
    "procedural_question",
    "step_by_step_instruction",
    "comparison",
    "numerical_extraction",
    "table_extraction",
    "multi_hop_reasoning",
    "cross_section_cross_page",
    "relationship_based",
    "conditional_question",
    "scenario_based",
    "analytical_question",
    "citation_and_source_verification",
    "negative_ambiguous_unanswerable",
)


def extract_supporting_pages(expected_source_page: Any) -> list[int]:
    pages: list[int] = []
    raw_items = expected_source_page if isinstance(expected_source_page, list) else [expected_source_page]
    for entry in raw_items:
        for m in re.finditer(r"\b(\d+)\b", str(entry or "")):
            val = int(m.group(1))
            if val not in pages:
                pages.append(val)
    return pages


def infer_item_categories(item: dict[str, Any]) -> list[str]:
    """Map an existing single-category benchmark item cleanly to the 20-category taxonomy."""
    explicit = [c for c in (item.get("categories") or []) if c in QUESTION_CATEGORIES]
    if explicit:
        return explicit

    q = str(item.get("question") or "").strip()
    q_low = q.lower()
    legacy = str(item.get("category") or "").strip().lower()
    outcome = str(item.get("expected_outcome") or "ANSWER").strip().upper()
    answerability = str(item.get("answerability") or "").strip().lower()
    pages = extract_supporting_pages(item.get("expected_source_page") or item.get("supporting_pages"))
    cats: list[str] = []

    def _add(cat: str) -> None:
        if cat in QUESTION_CATEGORIES and cat not in cats:
            cats.append(cat)

    if outcome == "ABSTAIN" or answerability in {"unanswerable", "ambiguous"} or legacy in {"unanswerable", "adversarial_and_misleading"}:
        _add("negative_ambiguous_unanswerable")
    if legacy == "direct_factual":
        _add("simple_factual")
        _add("direct_lookup")
    if legacy == "citation_and_source_verification" or re.search(r"\b(?:quote|exact|page|cite)\b", q_low):
        _add("citation_and_source_verification")
    if legacy == "numerical_and_date" or re.search(r"\b(?:how much|how many|revenue|margin|eps|total|cgst|sgst|price|tax|percentage|%)\b", q_low):
        _add("numerical_extraction")
    if re.search(r"\b(?:total assets|total revenues|cash and cash equivalents|unit price|cgst|sgst|gross margin|table|specifications?)\b", q_low):
        _add("table_extraction")
    if legacy == "multi_part" or re.search(r"\b(?:list|name all|name the|what are the|certifications|spoken languages|office locations)\b", q_low):
        _add("list_extraction")
    if re.search(r"\b(?:compare|contrast|versus|vs\.?|difference between|differ)\b", q_low) or legacy == "ambiguous_and_contradictory":
        _add("comparison")
    if len(pages) >= 2 or legacy == "cross_section_reasoning" or re.search(r"\b(?:cross-referenc|combin|across|item \d+|note \d+)\b", q_low):
        _add("cross_section_cross_page")
    if legacy == "complex_reasoning":
        _add("multi_hop_reasoning")
        _add("analytical_question")
    if legacy == "semantic_understanding":
        _add("technical_explanation")
    if re.search(r"\b(?:what does .+ mean|definition|meaning of|distinguish between|pricing model)\b", q_low):
        _add("definition_and_terminology")
    if re.search(r"\b(?:summarize|summary|overview)\b", q_low):
        if re.search(r"\b(?:section|chapter|part|note|item)\b", q_low):
            _add("section_based_summarization")
        else:
            _add("full_document_summarization")
    if re.search(r"\b(?:steps?|order)\b", q_low):
        _add("step_by_step_instruction")
    if re.search(r"\b(?:how does|how do|method of|process)\b", q_low):
        _add("procedural_question")
    if re.search(r"\b(?:relate|relationship|connect|combined?|interaction|interact)\b", q_low):
        _add("relationship_based")
    if re.search(r"\b(?:if\b|when\b|given the|unless|whether)\b", q_low):
        _add("conditional_question")
    if re.search(r"\b(?:why is|why did|scenario|instead of|despite|troubleshoot|happens if)\b", q_low):
        _add("scenario_based")
    if not cats:
        _add("simple_factual")
    return cats


def compute_taxonomy_coverage(dataset: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-category coverage, execution, pass/fail, and accuracy for all 20 categories."""
    by_id = {str(r.get("test_id") or r.get("id")): r for r in results}
    per_category: dict[str, dict[str, Any]] = {}
    missing_categories: list[str] = []

    for cat in QUESTION_CATEGORIES:
        ds_items = [item for item in dataset if cat in infer_item_categories(item)]
        exec_rows = [
            by_id[str(item.get("test_id") or item.get("id"))]
            for item in ds_items
            if str(item.get("test_id") or item.get("id")) in by_id
        ]
        passed = sum(1 for row in exec_rows if row.get("accuracy_passed"))
        executed = len(exec_rows)
        failed = executed - passed
        acc = round((passed / executed) * 100.0, 2) if executed else 0.0
        per_category[cat] = {
            "dataset_total": len(ds_items),
            "executed": executed,
            "passed": passed,
            "failed": failed,
            "accuracy_pct": acc,
            "covered": len(ds_items) > 0,
        }
        if not ds_items:
            missing_categories.append(cat)

    def _ans_type(item: dict[str, Any]) -> str:
        ans = str(item.get("answerability") or "").strip().lower()
        if ans:
            return ans
        return "unanswerable" if str(item.get("expected_outcome") or "").upper() == "ABSTAIN" else "answered"

    unanswerable_total = sum(1 for it in dataset if _ans_type(it) == "unanswerable")
    ambiguous_total = sum(1 for it in dataset if _ans_type(it) == "ambiguous")
    partial_total = sum(1 for it in dataset if _ans_type(it) == "partially_answered")
    unanswerable_exec = sum(1 for r in results if str(r.get("expected_answerability") or "").lower() == "unanswerable")
    ambiguous_exec = sum(1 for r in results if str(r.get("expected_answerability") or "").lower() == "ambiguous")
    partial_exec = sum(1 for r in results if str(r.get("expected_answerability") or "").lower() == "partially_answered")

    return {
        "taxonomy_version": "20-category-v1",
        "categories": per_category,
        "covered_category_count": len(QUESTION_CATEGORIES) - len(missing_categories),
        "total_category_count": len(QUESTION_CATEGORIES),
        "missing_categories": missing_categories,
        "unanswerable_test_coverage": {"dataset": unanswerable_total, "executed": unanswerable_exec},
        "ambiguous_test_coverage": {"dataset": ambiguous_total, "executed": ambiguous_exec},
        "partial_answer_test_coverage": {"dataset": partial_total, "executed": partial_exec},
    }
