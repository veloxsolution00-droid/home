"""Citation integrity contracts shared by answer selection and verification."""

from app.rag.citations import (
    cite_supported_uncited_sentences,
    validate_citation_references,
)


def test_filename_label_alone_does_not_satisfy_numeric_evidence_contract():
    answer = "Benjamin Franklin was born in Boston [franklin.pdf]."
    result = validate_citation_references(answer, 1, ["franklin.pdf"])

    assert result["unknown_source_labels"] == []
    assert result["references_valid"] is False
    assert result["fully_cited"] is False
    assert result["citation_present"] is False
    assert result["citation_coverage"] == 0.0
    assert result["valid"] is False


def test_filename_label_is_not_mistaken_for_a_verifier_compatible_citation():
    answer = "Benjamin Franklin was born in Boston [franklin.pdf]."
    sources = [{"text": "Benjamin Franklin was born in Boston, Massachusetts."}]

    repaired = cite_supported_uncited_sentences(answer, sources)
    result = validate_citation_references(repaired, 1, ["franklin.pdf"])

    assert "[1]" in repaired
    assert result["references_valid"] is True
    assert result["fully_cited"] is True
    assert result["valid"] is True


def test_every_factual_sentence_requires_its_own_numeric_reference():
    answer = (
        "Benjamin Franklin was born in Boston [1]. "
        "He later became a printer and inventor."
    )
    result = validate_citation_references(answer, 1, ["franklin.pdf"])

    assert result["references_valid"] is True
    assert result["fully_cited"] is False
    assert result["citation_coverage"] == 0.5
    assert len(result["uncited_sentences"]) == 1
    assert result["valid"] is False


def test_inline_legal_template_brackets_are_not_flagged_as_phantom_citations():
    answer = (
        "The LLP will be incorporated under Name INSERT LLP NAME HERE "
        "[or limited liability partnership or llp] on [ENTER DATE HERE] [1]."
    )
    result = validate_citation_references(answer, 1, ["agreement.doc"])
    assert result["phantom_labels"] == []
    assert result["references_valid"] is True
    assert result["valid"] is True

    # Short editorial / phantom source tags must still be rejected.
    bad = validate_citation_references("Franklin was born in Boston [UVAstudstaff] [1].", 1)
    assert bad["phantom_labels"] == ["UVAstudstaff"]
    assert bad["references_valid"] is False


def test_quote_sentence_split_filename_whitespace_and_partial_absence_disclaimer():
    from app.rag.citations import _sentences
    from app.rag.verification import enforce_claim_grounding

    parts = _sentences('Report X states "Meet SLA in 6 hours." However, monitoring is separate [2].')
    assert len(parts) == 2
    assert parts[0].endswith('"')
    assert not parts[1].startswith('"')

    # Filename with accidental space before .pdf must not fail document_name_mismatch or unknown_labels
    src = [{"text": "All traffic brokers through a central relay; never connect directly.", "metadata": {"filename": "26_RMM Datasheet .pdf", "page_number": 2}}]
    grounding = enforce_claim_grounding(
        "Do technicians connect directly?",
        "[1] All traffic brokers through a central relay.",
        "Technicians in 26_RMM Datasheet.pdf never connect directly [1].",
        sources=src,
    )
    assert not grounding.get("filtered")
    assert validate_citation_references("[26_RMM Datasheet.pdf] [1].", 1, ["26_RMM Datasheet .pdf"])["unknown_source_labels"] == []

    # Cited factual claim + trailing absence disclaimer stays valid; pure uncited claim still fails
    partial = "On-prem deployment is supported [1]. Minimum hardware specs are not mentioned in the provided evidence."
    assert validate_citation_references(partial, 1, ["edr.pdf"])["valid"] is True


def test_polarity_repair_catches_false_premise_and_roadmap_negation_flip():
    from app.rag.chat import _repair_polarity_contradictions

    hits_fp = [{"text": "Uses intelligent behavioral analysis rather than heuristic-only rules to stop zero-days."}]
    out_fp = _repair_polarity_contradictions(
        "Why does System X rely exclusively on heuristic-only rules?",
        "System X relies exclusively on heuristic-only rules because it inspects files [1].",
        hits_fp,
    )
    assert "incorrect" in out_fp.lower() and "rather than" in out_fp.lower()
    assert "[1]" in out_fp

    hits_rm = [{"text": "The features below are on our near-term roadmap and are not yet available in the current release. Inventory Sync - track devices."}]
    out_rm = _repair_polarity_contradictions(
        "Is Inventory Sync already released?",
        "Inventory Sync is already available in the current version [1].",
        hits_rm,
    )
    assert "not yet available" in out_rm.lower() and "roadmap" in out_rm.lower() and "[1]" in out_rm

