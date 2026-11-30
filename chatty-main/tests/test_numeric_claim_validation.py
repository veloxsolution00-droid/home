from app.rag.answer_validator import validate_numeric_claims


def test_numeric_claim_must_be_present_in_its_cited_passage():
    evidence = [
        {"text": "The invoice total is INR 12,500.00 and payment is complete."},
        {"text": "The invoice date is 2026-10-15."},
    ]
    good = validate_numeric_claims("The invoice total is INR 12,500.00 [1].", evidence)
    assert good["valid"]

    bad = validate_numeric_claims("The invoice total is INR 15,000.00 [1].", evidence)
    assert not bad["valid"]
    assert bad["unsupported_numeric_claims"][0]["number"] == "15,000.00"


def test_numeric_claim_must_cite_the_passage_that_contains_it():
    evidence = [
        {"text": "The invoice total is INR 12,500."},
        {"text": "The invoice date is 2026-10-15."},
    ]
    result = validate_numeric_claims("The invoice total is 12,500 [2].", evidence)
    assert not result["valid"]


def test_numeric_claim_can_use_same_parent_expanded_context():
    evidence = [{
        "text": "The account summary begins here.",
        "context_text": "The account summary begins here. The balance is 7500 INR.",
    }]
    result = validate_numeric_claims("The balance is 7500 INR [1].", evidence)
    assert result["valid"]


def test_numeric_claim_realigned_to_source_with_figure():
    from app.rag.citations import realign_numeric_citations
    evidence = [
        {"text": "Analytics revenue: $169.3 million (up 11%; now 94% of total revenues)."},
        {"text": "Total revenues for 2024 were $180.2 million."},
        {"text": "The company completed an acquisition in 2023."},
        {"text": "General corporate governance and board committee details."},
    ]
    # LLM cited passage 4 by mistake for a figure in passage 1
    draft = "Analytics revenue accounted for 94% of total revenues in 2024 [4]."
    realigned = realign_numeric_citations(
        draft, evidence, question="What portion of total sales did analytics account for at PDF Solutions in 2024?"
    )
    assert "[1]" in realigned
    assert "[4]" not in realigned
    assert validate_numeric_claims(realigned, evidence, question="What portion of total sales did analytics account for at PDF Solutions in 2024?")["valid"]


def test_numeric_claim_validator_reports_found_in_passages():
    evidence = [
        {"text": "The invoice total is INR 12,500."},
        {"text": "The invoice date is 2026-10-15."},
    ]
    result = validate_numeric_claims("The invoice total is 12,500 [2].", evidence)
    assert not result["valid"]
    assert result["unsupported_numeric_claims"][0]["found_in_passages"] == [1]


def test_numeric_claim_validator_ignores_hierarchical_labels_and_allows_table_emdash_zero():
    evidence = [
        {"text": "Figure 2.4 Number of new hepatitis B infections: African Region 771 000. Source: WHO (12)."},
        {"text": "Year Ended December 31, 2025 | 2024 | 2023 Shares issuable under employee stock purchase plan | 71 | 69 | —"},
    ]
    res1 = validate_numeric_claims("Figure 2.4 shows 771 000 infections in Source: WHO (12) [1].", evidence)
    assert res1["valid"]
    res2 = validate_numeric_claims("ESPP shares were 69 in 2024 and 0 in 2023 [2].", evidence)
    assert res2["valid"]


def test_numeric_claim_validator_enforces_unit_scale_and_handles_billions():
    evidence = [
        {"text": "CONSOLIDATED BALANCE SHEETS (in thousands, except par values) December 31, 2024: Total assets | $315,289."},
        {"text": "CONSOLIDATED STATEMENTS (in billions) Total revenue in 2025 was $15.2 and net cash was $4.50."},
        {"text": "Analytics segment revenue was $53.5 million in 2024."},
    ]
    assert validate_numeric_claims("In 2024, total assets were $315,289 thousand [1].", evidence)["valid"]
    assert validate_numeric_claims("In 2024, total assets were $315.3 million [1].", evidence)["valid"]
    assert not validate_numeric_claims("In 2024, total assets were $315.3 thousand [1].", evidence)["valid"]
    assert not validate_numeric_claims("In 2024, total assets were $315,289 million [1].", evidence)["valid"]

    assert validate_numeric_claims("Total revenue in 2025 was $15.2 billion [2].", evidence)["valid"]
    assert not validate_numeric_claims("Total revenue in 2025 was $15.2 million [2].", evidence)["valid"]

    assert validate_numeric_claims("Analytics segment revenue was $53.5 million in 2024 [3].", evidence)["valid"]
    assert not validate_numeric_claims("Analytics segment revenue was $53.5 billion in 2024 [3].", evidence)["valid"]
    assert not validate_numeric_claims("Analytics segment revenue was $53.5 thousand in 2024 [3].", evidence)["valid"]


def test_continuation_table_chunk_inherits_page_scale_note(monkeypatch):
    import sys, types
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.rag.chat as chat
    import app.retrieval.store as store
    from app.ingestion.chunk_metadata import extract_table_metadata

    monkeypatch.setattr(
        store,
        "get_block_context",
        lambda doc_id, blk, ord_idx, max_chars=900: (
            "CONSOLIDATED BALANCE SHEETS\n(in thousands, except par values)\nASSETS | $90,594"
            if ord_idx == 0 else None
        ),
    )
    hits = [{
        "id": "c1",
        "text": "Total liabilities | 69,252 | 61,190",
        "metadata": {
            "document_id": "d1",
            "block_index": 5,
            "chunk_ordinal": 1,
            "chunks_in_block": 2,
            "parent_evidence_id": "p1",
            "content_type": "table",
        },
    }]
    chat._attach_adjacent_chunk_context(hits, 9000)
    assert "(in thousands, except par values)" in hits[0]["context_text"]
    assert validate_numeric_claims("Total liabilities were $69,252 thousand [1].", hits)["valid"]

    tmeta = extract_table_metadata("(in millions)\nItem | 2024\nRevenue | 219", source_location="Page 4")
    assert tmeta is not None and tmeta.get("unit_scale") == "(in millions)"

