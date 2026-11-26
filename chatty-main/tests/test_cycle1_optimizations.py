"""Regression tests for Cycle 1 RAG accuracy, citation, and validation fixes."""
from app.rag.planner import classify_question, correct_query_from_vocabulary
from app.rag.answer_validator import validate_numeric_claims
from app.rag.citations import (
    _sentences,
    normalize_citation_punctuation,
    cite_supported_uncited_sentences,
    realign_entity_citations,
)
from app.retrieval.reranker import rerank


def test_planner_does_not_hijack_why_or_choice_percent_questions():
    assert classify_question("Why is CGST + SGST (9% + 9%) charged instead of IGST?") == "explanation"
    assert classify_question("What was PDF Solutions' gross margin and diluted EPS in 2024—70% / $0.10 or 74% / $0.84?") == "factual"
    assert classify_question("What is 15% of 200?") == "calculation"


def test_numeric_validator_accepts_spelled_out_numbers_and_list_ordinals():
    hits = [
        {"text": "It was continued by me about twenty-five years, vending annually near ten thousand copies."},
        {"text": "The six basic fears are: The fear of POVERTY, CRITICISM, ILL HEALTH, LOSS OF LOVE, OLD AGE, DEATH."},
    ]
    res1 = validate_numeric_claims("It ran for 25 years and sold 10,000 copies annually [1].", hits)
    assert res1["valid"] is True

    res2 = validate_numeric_claims("The six fears are:\n1. Poverty [2].\n2. Criticism [2].", hits)
    assert res2["valid"] is True


def test_sentence_splitter_keeps_numbered_lists_and_normalizes_trailing_cites():
    sents = _sentences("The steps are:\n1. Fix the amount [1]. 2. Determine the return [1].")
    assert all(not s.strip().isdigit() for s in sents)
    norm = normalize_citation_punctuation("The payment mode was UPI. [2]")
    assert norm == "The payment mode was UPI [2]."


def test_citation_alignment_and_entity_realignment():
    sources = [
        {"text": "John K. Kibarian, Chief Executive Officer.", "metadata": {"source_location": "Page 99"}},
        {"text": "John K. Kibarian, Chief Executive Officer Co-founder and stockholder.", "metadata": {"source_location": "Page 2"}},
    ]
    ans = realign_entity_citations("John K. Kibarian is CEO and co-founder [1].", sources)
    assert "[2]" in ans

    uncited = cite_supported_uncited_sentences("The payment method was UPI.", [{"text": "Mode of Payment: UPI"}])
    assert "[1]" in uncited


def test_vocabulary_correction_handles_rare_proper_nouns_and_typos():
    vocab = ["kibarian", "jadhav", "jagadish", "company", "resume", "solutions"]
    assert "Kibarian" in correct_query_from_vocabulary("Who is Jon Kibrain at PDF?", vocab)
    assert "Jadhav" in correct_query_from_vocabulary("Where does Jadav work?", vocab)
    assert "company" in correct_query_from_vocabulary("Which compny does he work at?", vocab)


def test_reranker_demotes_duplicate_visual_ocr_when_clean_page_exists(monkeypatch):
    from app.retrieval import reranker as rr
    monkeypatch.setattr(rr, "_bge_pair_scores", lambda q, r: [0.5] * len(r))
    hits = [
        {"id": "ocr", "text": "Sold By Appario Retail Logitech 8100 2236.44", "similarity": 0.75,
         "metadata": {"document_id": "d1", "source_location": "Page 1 visual OCR"}},
        {"id": "clean", "text": "Sold By Appario Retail Private Ltd Logitech B100 Wired USB Mouse ₹236.44 " + ("x" * 60),
         "similarity": 0.74, "metadata": {"document_id": "d1", "source_location": "Page 1"}},
    ]
    ranked = rerank("What is the mouse model and amount?", hits)
    assert ranked[0]["id"] == "clean"
