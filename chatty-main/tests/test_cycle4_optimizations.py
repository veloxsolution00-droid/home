"""Regression tests for Optimization Cycle 4 fixes."""

from app.rag.chat import _attach_adjacent_chunk_context, _complete_list_from_evidence, _is_abstention
from app.rag.sufficiency import INSUFFICIENT, assess_evidence_sufficiency
from app.retrieval import reranker, store


def test_sufficiency_rejects_missing_personal_or_passport_attributes():
    resume_hits = [
        {"text": "JAGADISH JADHAV Junior AI/ML Engineer Pune India BCA CGPA 9.19/10 worldwide salary", "similarity": 0.65}
    ]
    verdict = assess_evidence_sufficiency(
        "What is Jagadish Jadhav's date of birth and expected annual salary in his resume?",
        resume_hits,
    )
    # The person is present but the asked attributes are not: the gate must not
    # report the evidence as sufficient, and it must name what is missing so the
    # answer states it instead of guessing.
    assert verdict["state"] != "sufficient"
    assert verdict["state"] == INSUFFICIENT or any("birth" in r for r in verdict["reasons"])


def test_validate_numeric_claims_ignores_plural_page_range_references():
    from app.rag.answer_validator import validate_numeric_claims

    evidence = [{"text": "Oblonsky's household was in confusion and Anna later met Vronsky."}]
    ans = "The conflict is seen on Pages 392-393 when Vronsky meets Anna [1]."
    assert validate_numeric_claims(ans, evidence)["valid"] is True

    dracula_hits = [
        {"text": "Jonathan Harker traveled to Bistritz and Count Dracula's castle.", "similarity": 0.60}
    ]
    verdict2 = assess_evidence_sufficiency(
        "What was Count Dracula's passport number when he traveled from Transylvania to England?",
        dracula_hits,
    )
    assert verdict2["state"] == INSUFFICIENT
    assert verdict2["abstain"] is True


def test_is_abstention_recognizes_cannot_be_determined_refusals():
    draft = (
        "The date of birth is not provided in the given evidence [1]. "
        "The expected annual salary cannot be determined from the given information [2]."
    )
    assert _is_abstention(draft) is True


def test_complete_list_skips_bounded_prefix_subset_questions():
    hits = [
        {
            "text": "1. Temperance. 2. Silence. 3. Order. 4. Resolution. 5. Frugality. 6. Industry. 7. Sincerity.",
            "list_answer_cue": True,
            "query_term_coverage": 0.7,
        }
    ]
    ans = "The first five virtues are Temperance, Silence, Order, Resolution, and Frugality [1]."
    assert _complete_list_from_evidence("Name the first five of Franklin's virtues.", ans, hits) == ans


def test_sec_apparatus_chunks_are_demoted_for_acquisition_queries(monkeypatch):
    monkeypatch.setattr(reranker, "_apply_bge", lambda q, items: None)
    exhibit_chunk = {
        "id": "c_ex",
        "text": "EXHIBIT 32.01 CERTIFICATION PURSUANT TO 18 U.S.C. SECTION 1350 AS ADOPTED PURSUANT TO SECTION 906 OF THE SARBANES-OXLEY ACT OF 2002",
        "similarity": 0.62,
    }
    note_chunk = {
        "id": "c_note",
        "text": "Pursuant to the Purchase Agreement the Company will pay $130 million funded by Wells Fargo $45 million revolving facility.",
        "similarity": 0.62,
    }
    ranked = reranker.rerank("How is the acquisition financed with debt?", [exhibit_chunk, note_chunk])
    assert ranked[0]["id"] == "c_note"


def test_adjacent_context_prioritizes_dotted_financial_table_at_rank_5(monkeypatch):
    monkeypatch.setattr(
        store,
        "get_block_context",
        lambda doc_id, blk, ord_idx, max_chars=2400: (
            "Total assets . . . . $ 315,289\nTotal liabilities . . . . $ 69,252"
            if doc_id == "d_bs"
            else "Expanded narrative paragraph continuation for testing budget consumption carefully."
        ),
    )
    hits = [
        {"text": "Narrative discussion one " + ("x" * 1100), "metadata": {"document_id": "d1", "block_index": 1, "chunk_ordinal": 0, "parent_evidence_id": "p1", "chunks_in_block": 3}},
        {"text": "Narrative discussion two " + ("y" * 1100), "metadata": {"document_id": "d2", "block_index": 2, "chunk_ordinal": 0, "parent_evidence_id": "p2", "chunks_in_block": 3}},
        {"text": "Cash and cash equivalents . . . . $ 90,594", "metadata": {"document_id": "d_bs", "block_index": 54, "chunk_ordinal": 1, "parent_evidence_id": "p54", "chunks_in_block": 6}},
    ]
    _attach_adjacent_chunk_context(hits, max_chars=3000)
    assert "315,289" in str(hits[2].get("context_text") or "")
