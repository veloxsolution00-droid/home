"""Unit tests for structured claim extraction and provenance verification."""
from app.rag.verification import enforce_claim_grounding, extract_structured_claims


def test_extract_structured_claims_supported_factual():
    draft = "Epictetus states that opinion, aim, and desire are in our control [1]."
    sources = [
        {"evidence_id": "chunk_42", "source_location": "Page 9", "filename": "enchiridion.pdf"}
    ]
    claims = extract_structured_claims("What is in our control?", "", draft, sources=sources)

    assert len(claims) == 1
    c = claims[0]
    assert c["claim_id"] == "claim_1"
    assert c["claim_type"] == "factual"
    assert c["status"] == "supported"
    assert c["citation_refs"] == [1]
    assert c["evidence_ids"] == ["chunk_42"]
    assert c["source_locators"] == ["Page 9"]
    assert c["source_filenames"] == ["enchiridion.pdf"]


def test_extract_structured_claims_missing_citation():
    draft = "This claim has no citation at all."
    claims = extract_structured_claims("Question?", "", draft, sources=[])
    assert len(claims) == 1
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["reason"] == "missing_citation"


def test_extract_structured_claims_invalid_citation_index():
    draft = "The policy allows five days [5]."
    sources = [
        {"evidence_id": "c1", "source_location": "Page 1", "filename": "doc.pdf"}
    ]
    claims = extract_structured_claims("Question?", "", draft, sources=sources)
    assert len(claims) == 1
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["reason"] == "invalid_citation_index"


def test_extract_structured_claims_numeric_and_comparative():
    draft = (
        "Revenue was $5,000,000 in 2023 [1]. "
        "Sales were higher than operating expenses [1, 2]."
    )
    sources = [
        {"evidence_id": "c1", "source_location": "Page 1", "filename": "fin.pdf"},
        {"evidence_id": "c2", "source_location": "Page 2", "filename": "fin.pdf"},
    ]
    claims = extract_structured_claims("Financial analysis?", "", draft, sources=sources)
    assert len(claims) == 2
    assert claims[0]["claim_type"] == "numeric"
    assert claims[0]["status"] == "supported"
    assert claims[1]["claim_type"] == "comparative"
    assert claims[1]["citation_refs"] == [1, 2]
    assert len(claims[1]["evidence_ids"]) == 2


def test_extract_structured_claims_flags_unsupported_numeric_claim():
    draft = "The total cost was $999 [1]."
    sources = [{"evidence_id": "c1", "source_location": "Page 1", "filename": "inv.pdf"}]
    num_validation = {"valid": False, "unsupported_numeric_claims": [999]}
    claims = extract_structured_claims("Cost?", "", draft, sources=sources, numeric_validation=num_validation)
    assert len(claims) == 1
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["reason"] == "unsupported_numeric_claim"


def test_who_role_answer_is_rejected_when_cited_person_has_a_different_role():
    question = "Who is the Governor of the Reserve Bank of India named in the annual report?"
    cited_text = (
        "Annual Report. Shri Rohit Jain assumed office on May 4, 2026. "
        "Shri Rohit Jain sought voluntary retirement to take up the position of Deputy Governor."
    )
    draft = "The Governor named in the annual report is Shri Rohit Jain [1]."
    sources = [{"evidence_id": "page_182", "filename": "annual-report.pdf", "text": cited_text}]

    claims = extract_structured_claims(question, "", draft, sources=sources)
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["reason"] == "unsupported_role_relationship"
    assert claims[0]["role_relation_check"] == {
        "role": "governor", "entity": "Rohit Jain", "supported": False
    }

    enforced = enforce_claim_grounding(question, "", draft, sources=sources)
    assert enforced["all_rejected"] is True
    assert enforced["answer"] == ""


def test_who_role_answer_accepts_explicit_role_name_pair_and_requested_qualifier():
    question = "Who is the Governor of the Reserve Bank of India?"
    evidence = (
        "GOVERNOR\nSanjay Malhotra\nDEPUTY GOVERNORS\n"
        "Swaminathan J.\nPoonam Gupta\nShirish Chandra Murmu\nRohit Jain"
    )
    claims = extract_structured_claims(
        question,
        "",
        "The Governor is Shri Sanjay Malhotra [1].",
        sources=[{"evidence_id": "page_7", "text": evidence}],
    )
    assert claims[0]["status"] == "supported"
    assert claims[0]["role_relation_check"] == {
        "role": "governor", "entity": "Sanjay Malhotra", "supported": True
    }

    deputy_claim = extract_structured_claims(
        "Who is the Deputy Governor?",
        "",
        "Rohit Jain is the Deputy Governor [1].",
        sources=[{"evidence_id": "page_182", "text": "Rohit Jain assumed office as Deputy Governor."}],
    )
    assert deputy_claim[0]["status"] == "supported"
