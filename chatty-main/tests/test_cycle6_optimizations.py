"""Regression tests for Optimization Cycle 6 fixes."""

from app.rag.chat import _META_CITATION_FILLER, _attach_adjacent_chunk_context
from app.rag.citations import realign_entity_citations
from app.rag.planner import query_variants
from app.retrieval import evidence_selector, reranker, store


def test_realign_entity_citations_prunes_unrelated_doc_and_matches_explicit_page():
    sources = [
        {"text": "Company overview of PDF Solutions, Inc. software products.", "metadata": {"filename": "pdf.pdf", "source_location": "Page 7"}},
        {"text": "Jagadish Jadhav developed FastAPI services reducing API response time by 25%.", "metadata": {"filename": "resume.pdf", "source_location": "Page 2"}},
        {"text": "Don Quixote saw thirty or forty windmills on the plain on page 66.", "metadata": {"filename": "dq.pdf", "source_location": "Page 66"}},
        {"text": "Don Quixote thought the windmills were giants with long arms on page 65.", "metadata": {"filename": "dq.pdf", "source_location": "Page 65"}},
    ]
    ans1 = "He developed FastAPI services reducing average API response time by 25% [1, 2]."
    fixed1 = realign_entity_citations(ans1, sources)
    assert "[2]" in fixed1 and "[1]" not in fixed1

    ans2 = "Don Quixote thought the windmills were giants on page 65 [3]."
    fixed2 = realign_entity_citations(ans2, sources)
    assert "[4]" in fixed2 and "[3]" not in fixed2


def test_reranker_respects_pin_boost_after_bge(monkeypatch):
    monkeypatch.setattr(reranker, "_apply_bge", lambda q, items: None)
    normal = {"id": "n1", "text": "Unrelated dialogue with high baseline.", "similarity": 0.70}
    pinned = {"id": "p1", "text": "Happy families are all alike.", "similarity": 0.45, "_pin_boost": 0.45}
    ranked = reranker.rerank("Quote opening sentence", [normal, pinned])
    assert ranked[0]["id"] == "p1"
    assert "_pin_boost" not in ranked[0]


def test_evidence_selector_caps_same_page_redundancy():
    hits = [
        {"id": "a1", "text": "Franklin study notes part one " + "x" * 100, "similarity": 0.90, "metadata": {"document_id": "d1", "source_location": "Page 104"}},
        {"id": "a2", "text": "Franklin study notes part two " + "y" * 100, "similarity": 0.89, "metadata": {"document_id": "d1", "source_location": "Page 104"}},
        {"id": "a3", "text": "Franklin study notes part three " + "z" * 100, "similarity": 0.88, "metadata": {"document_id": "d1", "source_location": "Page 104"}},
        {"id": "b1", "text": "I was born in Boston, New England.", "similarity": 0.75, "metadata": {"document_id": "d1", "source_location": "Page 6"}},
        {"id": "c1", "text": "Early printing trade in Philadelphia.", "similarity": 0.72, "metadata": {"document_id": "d1", "source_location": "Page 12"}},
        {"id": "d1", "text": "Additional autobiography chapter text.", "similarity": 0.70, "metadata": {"document_id": "d1", "source_location": "Page 18"}},
    ]
    sel = evidence_selector.select_evidence("In which city was Franklin born?", hits, max_chunks=4)["hits"]
    p104_count = sum(1 for h in sel if h["metadata"]["source_location"] == "Page 104")
    assert p104_count <= 2
    assert any(h["metadata"]["source_location"] == "Page 6" for h in sel)


def test_birthplace_query_variants_and_meta_filler():
    vars_ = query_variants("In which city was Benjamin Franklin born according to his autobiography?")
    assert vars_ and vars_[0].startswith("In which city")
    assert _META_CITATION_FILLER.match("This information is derived from [1].")


def test_adjacent_page_chunks_and_dotted_table_budget(monkeypatch):
    class FakeCol:
        def get(self, **kwargs):
            return {
                "ids": ["n1", "n2"],
                "documents": ["Cash purchase price of $130 million.", "Wells Fargo revolving $45 million."],
                "metadatas": [
                    {"chunk_ordinal": 0, "block_index": 85, "source_location": "Page 85"},
                    {"chunk_ordinal": 1, "block_index": 85, "source_location": "Page 85"},
                ],
            }

    monkeypatch.setattr(store, "collection", lambda: FakeCol())
    chunks = store.get_adjacent_page_chunks("d1", 85)
    assert len(chunks) == 2
    assert "$130 million" in chunks[0]["text"]


def test_sufficiency_transition_premise_ignores_unrelated_document_year():
    from app.rag.sufficiency import INSUFFICIENT, SUFFICIENT, assess_evidence_sufficiency

    mixed_hits = [
        {
            "text": "Jagadish Jadhav Junior AI/ML Engineer at Delfine India Technologies AUG 2024 - Present.",
            "similarity": 0.68,
            "metadata": {"document_id": "doc_resume", "filename": "resume.pdf"},
        },
        {
            "text": "PDF Solutions Annual Report: fiscal year 2023 revenue and risk factors.",
            "similarity": 0.64,
            "metadata": {"document_id": "doc_10k", "filename": "PDF Solutions 2024 Annual Report.pdf"},
        },
        {
            "text": "Tools and frameworks: Python, Google Cloud Platform (GCP), FastAPI.",
            "similarity": 0.59,
            "metadata": {"document_id": "doc_resume", "filename": "resume.pdf"},
        },
    ]
    verdict = assess_evidence_sufficiency(
        "Why did Jagadish Jadhav leave Delfine India Technologies in 2023 to join Google as a Senior Staff Engineer?",
        mixed_hits,
    )
    assert verdict["state"] == INSUFFICIENT
    assert verdict["abstain"] is True

    valid_hits = [
        {
            "text": "Alice Morgan worked at Acme Robotics until leaving Acme Robotics in 2022 to join Beta Labs as Lead Scientist.",
            "similarity": 0.72,
            "metadata": {"document_id": "doc_bio", "filename": "bio.pdf"},
        }
    ]
    verdict_ok = assess_evidence_sufficiency(
        "Why did Alice Morgan leave Acme Robotics in 2022 to join Beta Labs as Lead Scientist?",
        valid_hits,
    )
    assert verdict_ok["abstain"] is False
    assert verdict_ok["state"] == SUFFICIENT


def test_validate_numeric_claims_accepts_two_decimal_million_conversion():
    from app.rag.answer_validator import validate_numeric_claims
    from app.rag.verification import enforce_claim_grounding

    evidence = [{"text": "Research and development increased from $50,736 in 2023 to $53,566 in 2024 (in thousands)."}]
    claim = "Research and development was $53.57 million in 2024 compared to $50.74 million in 2023 [1]."
    val = validate_numeric_claims(claim, evidence, question="Compare R&D across 2023 and 2024.")
    assert val["valid"] is True, val

    # Grounding filter also accepts any arbitrary document/passage once numeric claims match
    grounding = enforce_claim_grounding(
        "Compare R&D across 2023 and 2024.",
        "[1] doc.pdf (Page 1):\n" + evidence[0]["text"],
        claim,
        sources=[{"rank": 1, "filename": "doc.pdf", "source_location": "Page 1", "supporting_text": evidence[0]["text"]}],
        numeric_validation=val,
    )
    assert grounding["all_rejected"] is False
    assert grounding["filtered"] is False

    # And strictly rejects ungrounded numeric hallucinations regardless of document
    bad_claim = "Research and development was $99.99 million in 2024 [1]."
    bad_val = validate_numeric_claims(bad_claim, evidence, question="Compare R&D across 2023 and 2024.")
    assert bad_val["valid"] is False


def test_extract_pdf_page_table_rows_reconstructs_horizontal_rows():
    from app.ingestion.extractor import _extract_pdf_page_table_rows

    class FakePage:
        def get_text(self, mode="text"):
            if mode == "words":
                return [
                    (40, 100, 90, 110, "Country"), (200, 100, 230, 110, "2024"), (260, 100, 290, 110, "2023"),
                    (40, 120, 80, 130, "Japan"), (200, 120, 240, 130, "37,427"), (246, 120, 265, 130, "21%"), (285, 120, 325, 130, "10,465"),
                    (40, 135, 80, 145, "China"), (200, 135, 240, 145, "22,102"), (246, 135, 265, 145, "12%"), (285, 135, 325, 145, "26,488"),
                ]
            return "Country\n2024\n2023\nJapan\n37,427\n21%\n10,465"

    out = _extract_pdf_page_table_rows(FakePage(), "Country\n2024\n2023\nJapan\n37,427\n21%\n10,465")
    assert "Country | 2024 | 2023" in out
    assert "Japan | 37,427 21% | 10,465" in out
    assert "China | 22,102 12% | 26,488" in out


def test_placeholder_draft_triggers_evidence_recovery(monkeypatch, tmp_path):
    import app.rag.chat as chat
    from app.core import config
    from collections import OrderedDict
    import app.cache.manager as cache_manager

    monkeypatch.setattr(config.settings, "metadata_path", tmp_path)
    monkeypatch.setattr(config.settings, "cache_enabled", False)
    monkeypatch.setattr(cache_manager, "_results", OrderedDict())
    monkeypatch.setattr(cache_manager, "_embeddings", OrderedDict())

    chunks = [{
        "id": "c1",
        "text": "Japan revenue in 2024 was $37,427 thousand (21%) vs $10,465 thousand in 2023.",
        "metadata": {"document_id": "d1", "filename": "report.pdf", "source_location": "Page 82"},
        "similarity": 0.91,
    }]
    monkeypatch.setattr(chat, "search", lambda question, owner_id: list(chunks))
    monkeypatch.setattr(chat, "embed_query", lambda text: [0.0, 0.0])
    monkeypatch.setattr(chat.settings, "verify_answers", False)
    calls = []

    def fake_gen(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return "Japan revenue in 2024 was $XX million and in 2023 was $YY million [1]."
        return "Japan generated $37,427 thousand (21%) in 2024 vs $10,465 thousand in 2023 [1]."

    monkeypatch.setattr(chat, "generate", fake_gen)
    res = chat._answer_one("What was Japan revenue in 2024 and 2023?", {"d1"}, "local")
    assert res["status"] == "success"
    assert "$XX" not in res["answer"]
    assert "37,427" in res["answer"]
    assert len(calls) == 2


def test_is_abstention_recognizes_missing_evidence_and_preserves_partial():
    from app.rag.chat import _classify_draft, _is_abstention

    pure_missing = (
        "The total tuition fee in INR paid by Jagadish Jadhav for his BCA degree "
        "is missing according to the provided evidence [1]."
    )
    pure_missing_based = (
        "The total tuition fee in INR paid by Jagadish Jadhav for his BCA degree "
        "is missing based on the provided evidence [1]."
    )
    assert _is_abstention(pure_missing) is True
    assert _is_abstention(pure_missing_based) is True
    assert _classify_draft(pure_missing) == "refusal"
    assert _classify_draft(pure_missing_based) == "refusal"

    partial_mixed = (
        "Jagadish Jadhav achieved a CGPA of 9.19/10 [1]. "
        "The tuition fee is missing according to the provided evidence [1]."
    )
    assert _is_abstention(partial_mixed) is False
    assert _classify_draft(partial_mixed) == "partial"
