"""Regression tests for Optimization Cycle 3 root-cause fixes."""

from app.rag.answer_validator import validate_numeric_claims
from app.rag.chat import _complete_list_from_evidence, _drop_unsupported_sentences
from app.rag.citations import realign_numeric_citations
from app.rag.sufficiency import INSUFFICIENT, PARTIALLY_SUFFICIENT, assess_evidence_sufficiency
from app.retrieval import store


def test_validate_numeric_claims_allows_scaled_million_claims_from_thousands_table():
    evidence = [
        {"text": "Total revenues (Amounts in thousands): Analytics $169,253 in 2024 vs $152,085 in 2023 (94%)."},
    ]
    ans1 = "Analytics revenue generated $169.3 million (94% of total revenues) [1]."
    ans2 = "Analytics revenue generated $152.085 million in 2023 [1]."
    assert validate_numeric_claims(ans1, evidence, question="How much revenue came from analytics?")["valid"]
    assert validate_numeric_claims(ans2, evidence, question="How much revenue came from analytics?")["valid"]


def test_realign_numeric_citations_matches_spelled_out_word_numbers():
    evidence = [
        {"text": "She told Mina she received THREE marriage proposals in one day.", "metadata": {}},
        {"text": "Unrelated journal entry from later in the week.", "metadata": {}},
    ]
    fixed = realign_numeric_citations("Lucy received 3 marriage proposals in one day [2].", evidence)
    assert "[1]" in fixed
    assert validate_numeric_claims(fixed, evidence)["valid"]


def test_drop_unsupported_sentences_uses_attached_context_text():
    hits = [
        {
            "text": "Tracking, Ambidextrous Black | HSN:84716060.",
            "context_text": "1 Logitech B100 Wired USB Mouse, 3 yr Warranty, 800 DPI Optical Tracking, Ambidextrous Black | HSN:84716060.",
        }
    ]
    draft = "The purchased product is a Logitech B100 Wired USB Mouse [1]. Its HSN code is 84716060 [1]."
    kept = _drop_unsupported_sentences(draft, hits)
    assert "Logitech B100 Wired USB Mouse" in kept
    assert "84716060" in kept


def test_complete_list_from_evidence_ignores_numeric_noise():
    hits = [
        {
            "text": "1. Temperance. 2. Silence. 3. Order. 4. Resolution. 5. Frugality. 95",
            "list_answer_cue": True,
            "query_term_coverage": 0.6,
        }
    ]
    out = _complete_list_from_evidence(
        "Name the first five virtues.",
        "The first five virtues are Temperance, Silence, Order, Resolution, and Frugality [1].",
        hits,
    )
    assert "95" not in out


def test_get_block_context_falls_back_to_two_chunk_window(monkeypatch):
    fake_records = {
        "ids": ["c0", "c1", "c2"],
        "documents": ["A" * 1100, "B" * 1100, "C" * 1100],
        "metadatas": [
            {"chunk_ordinal": 0, "parent_evidence_id": "p0"},
            {"chunk_ordinal": 1, "parent_evidence_id": "p0"},
            {"chunk_ordinal": 2, "parent_evidence_id": "p0"},
        ],
    }

    class FakeCollection:
        def get(self, **kwargs):
            return fake_records

    monkeypatch.setattr(store, "collection", lambda: FakeCollection())
    combined = store.get_block_context("doc1", 0, chunk_ordinal=1, max_chars=2400)
    assert combined is not None
    assert "B" * 100 in combined
    assert "C" * 100 in combined


def test_sufficiency_distinguishes_partial_civic_org_vs_false_career_premise():
    franklin_hits = [
        {
            "text": "Benjamin Franklin arrived in Philadelphia eating puffy rolls past Miss Read's door and founded the Junto and Library Company.",
            "similarity": 0.72,
        }
    ]
    v_partial = assess_evidence_sufficiency(
        "How do Benjamin Franklin's early Philadelphia arrival (puffy rolls) and later civic institutions (Junto, Library Company, Union Fire Company) reflect his progression?",
        franklin_hits,
    )
    assert v_partial["state"] == PARTIALLY_SUFFICIENT
    assert v_partial["abstain"] is False

    resume_hits = [
        {
            "text": "JAGADISH JADHAV Junior AI/ML Engineer Delfine India Technologies Aug 2024 - Present. Tools: Google Cloud Platform (GCP).",
            "similarity": 0.68,
        }
    ]
    v_false = assess_evidence_sufficiency(
        "Why did Jagadish Jadhav leave Delfine India Technologies in 2023 to join Google as a Senior Staff Engineer?",
        resume_hits,
    )
    assert v_false["state"] == INSUFFICIENT
    assert v_false["abstain"] is True
