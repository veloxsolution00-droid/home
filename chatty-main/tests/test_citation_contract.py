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
        "System X relies exclusively on heuristic-only rules because it inspects files [1]. Therefore, System X relies on both heuristic-only rules and runtime checks [2].",
        hits_fp,
    )
    assert "incorrect" in out_fp.lower() and "rather than" in out_fp.lower()
    assert "therefore" not in out_fp.lower()
    assert "[1]" in out_fp

    hits_rm = [{"text": "The features below are on our near-term roadmap and are not yet available in the current release. Inventory Sync - track devices."}]
    out_rm = _repair_polarity_contradictions(
        "Is Inventory Sync already released?",
        "Inventory Sync is already available in the current version [1].",
        hits_rm,
    )
    assert "not yet available" in out_rm.lower() and "roadmap" in out_rm.lower() and "[1]" in out_rm


def test_partial_clause_extractive_recovery_handles_mixed_supported_and_missing_clauses():
    from app.rag.chat import _partial_clause_extractive_recovery

    hits = [{"text": "Full data sovereignty\nOn-prem or local deployment supported\nNo telemetry leaves boundary"}]
    ev = hits[0]["text"]
    out = _partial_clause_extractive_recovery(
        "What deployment options and what minimum RAM specifications are required?",
        hits,
        ev,
    )
    assert out is not None
    assert "On-prem or local deployment supported [1]." in out
    assert "not mentioned in the provided evidence" in out
    assert validate_citation_references(out, 1, ["spec.pdf"])["valid"] is True


def test_comparison_page1_diversity_and_os_acronym_matching():
    from app.retrieval.evidence_selector import select_evidence, matching_acronym_tokens

    assert "os" in matching_acronym_tokens("Supported Operating Systems across platforms")
    candidates = [
        {"id": "a1", "text": "Product A deployment guidelines", "rerank_score": 0.90, "metadata": {"document_id": "d1", "filename": "a.pdf", "source_location": "Page 1", "page_number": 1}},
        {"id": "b3", "text": "Product B body section on security policies", "rerank_score": 0.88, "metadata": {"document_id": "d2", "filename": "b.pdf", "source_location": "Page 3", "page_number": 3}},
        {"id": "b2", "text": "Product B additional features overview", "rerank_score": 0.84, "metadata": {"document_id": "d2", "filename": "b.pdf", "source_location": "Page 2", "page_number": 2}},
        {"id": "b1", "text": "Windows and Mac Multi-OS support overview", "rerank_score": 0.55, "metadata": {"document_id": "d2", "filename": "b.pdf", "source_location": "Page 1", "page_number": 1}},
    ]
    sel = select_evidence(
        "Compare supported operating systems between a.pdf and b.pdf",
        candidates,
        max_chunks=4,
        multi_document=True,
        per_document_min=2,
    )
    selected_ids = {h["id"] for h in sel["hits"]}
    assert "b1" in selected_ids
    assert validate_citation_references(
        "Product A runs on servers [1]. Specific differences on future options are not available from the provided evidence.",
        1,
        ["a.pdf"],
    )["valid"] is True


def test_sentence_split_does_not_swallow_sentence_boundary_before_filename_and_repairs_compound_negation():
    from app.rag.citations import _sentences
    from app.rag.chat import _repair_polarity_contradictions

    parts = _sentences(
        "Doc A covers visibility. The Future Provisions section in Doc B Indian Army.pdf (Page 5) lists channel control."
    )
    assert len(parts) == 2
    assert parts[0] == "Doc A covers visibility."
    assert parts[1].startswith("The Future Provisions")

    hits = [
        {"text": "The features below are on our near-term roadmap and are not yet available in the current release. Asset Sync - syncs records."},
        {"text": "Secure Relay Architecture ensures technicians and endpoints never connect directly."},
    ]
    repaired = _repair_polarity_contradictions(
        "Do technicians connect directly and is Asset Sync already released?",
        "Technicians do not connect directly to endpoints as Asset Sync is already released in the current version [1, 2].",
        hits,
    )
    assert "do not connect directly" in repaired.lower()
    assert "asset sync is not yet available" in repaired.lower()
    assert "[1]" in repaired and "[2]" in repaired

