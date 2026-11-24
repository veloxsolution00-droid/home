"""Unit tests for structured claim extraction and provenance verification."""
from app.rag.verification import extract_structured_claims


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
