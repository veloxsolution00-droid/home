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
